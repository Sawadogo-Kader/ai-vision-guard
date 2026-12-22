"""ByteTrack simplifié : suivi multi-objets par détection.

Idée de ByteTrack (Zhang et al., 2022) : on ne jette pas les détections peu sûres.
  1. Les détections sûres (score >= high) sont associées aux pistes existantes.
  2. Les pistes restées sans détection essaient ensuite les détections peu sûres
     (low <= score < high) : souvent un visage flou, de profil ou en partie caché.
  3. Une détection sûre non associée démarre une nouvelle piste.
  4. Une piste sans détection devient "perdue" ; sa position est prédite par un
     filtre de Kalman, et elle est supprimée après `buffer` images.

Simplification : l'association se fait de façon gloutonne (meilleure IoU d'abord)
au lieu de l'algorithme hongrois ; pour l'IoU le résultat est quasi identique.
"""
import numpy as np


# ====================== Filtre de Kalman ======================
# État : [cx, cy, a, h, vcx, vcy, va, vh]   (centre, rapport largeur/hauteur, hauteur, vitesses)
# Modèle : vitesse constante entre deux images.

STD_POS = 1 / 20
STD_VEL = 1 / 160
F = np.eye(8)
F[:4, 4:] = np.eye(4)          # position += vitesse
H = np.eye(4, 8)               # on mesure seulement la position


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(s):
    cx, cy, a, h = s[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Kalman:
    def __init__(self, box):
        z = xyxy_to_xyah(box)
        h = z[3]
        self.mean = np.concatenate([z, np.zeros(4)])
        std = [2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h,
               10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h]
        self.cov = np.diag(np.square(std))

    def predict(self):
        h = self.mean[3]
        q = [STD_POS * h, STD_POS * h, 1e-2, STD_POS * h,
             STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h]
        self.mean = F @ self.mean
        self.cov = F @ self.cov @ F.T + np.diag(np.square(q))

    def update(self, box):
        z = xyxy_to_xyah(box)
        h = self.mean[3]
        r = [STD_POS * h, STD_POS * h, 1e-1, STD_POS * h]
        S = H @ self.cov @ H.T + np.diag(np.square(r))
        K = self.cov @ H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ (z - H @ self.mean)
        self.cov = self.cov - K @ S @ K.T

    @property
    def box(self):
        return xyah_to_xyxy(self.mean)


# ====================== Pistes ======================

class Track:
    _next_id = 1

    def __init__(self, box, score):
        self.kf = Kalman(box)
        self.score = score
        self.id = Track._next_id
        Track._next_id += 1
        self.lost = 0            # nb d'images consécutives sans détection
        self.hits = 1            # nb d'images où la piste a été vue

    def predict(self):
        if self.lost > 0:
            self.kf.mean[7] = 0  # piste perdue : on arrête de faire varier la taille
        self.kf.predict()

    def update(self, box, score):
        self.kf.update(box)
        self.score = score
        self.lost = 0
        self.hits += 1

    @property
    def box(self):
        return self.kf.box


# ====================== Association ======================

def iou_matrix(a, b):
    """IoU entre deux listes de boîtes (N, 4) et (M, 4) -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def greedy_match(iou, thr):
    """Associe en prenant toujours la paire de plus grande IoU restante.
    Retourne (paires, lignes non associées, colonnes non associées)."""
    pairs = []
    if iou.size:
        iou = iou.copy()
        while True:
            i, j = np.unravel_index(iou.argmax(), iou.shape)
            if iou[i, j] < thr:
                break
            pairs.append((i, j))
            iou[i, :] = -1
            iou[:, j] = -1
    used_r = {i for i, _ in pairs}
    used_c = {j for _, j in pairs}
    return (pairs,
            [i for i in range(iou.shape[0]) if i not in used_r],
            [j for j in range(iou.shape[1]) if j not in used_c])


# ====================== ByteTrack ======================

class ByteTrack:
    def __init__(self, high=0.3, low=0.1, match_thr=0.2, low_match_thr=0.5, buffer=30):
        self.high = high                  # score minimum pour créer une piste
        self.low = low                    # score minimum pour prolonger une piste
        self.match_thr = match_thr        # IoU minimum, 1re association
        self.low_match_thr = low_match_thr  # IoU minimum, 2e association (plus stricte)
        self.buffer = buffer              # nb d'images avant d'oublier une piste perdue
        self.tracks = []

    def update(self, boxes, scores):
        """boxes (N, 4) xyxy et scores (N,) numpy -> liste des pistes actives."""
        boxes, scores = np.asarray(boxes, dtype=float), np.asarray(scores, dtype=float)
        hi = scores >= self.high
        lo = (scores >= self.low) & ~hi
        hi_boxes, hi_scores = boxes[hi], scores[hi]
        lo_boxes, lo_scores = boxes[lo], scores[lo]

        for t in self.tracks:
            t.predict()

        # 1. Détections sûres <-> toutes les pistes (actives et perdues)
        pairs, rest_t, rest_d = greedy_match(
            iou_matrix([t.box for t in self.tracks], hi_boxes), self.match_thr)
        for i, j in pairs:
            self.tracks[i].update(hi_boxes[j], hi_scores[j])

        # 2. Pistes restantes (encore actives) <-> détections peu sûres
        remaining = [self.tracks[i] for i in rest_t if self.tracks[i].lost == 0]
        pairs2, rest2, _ = greedy_match(
            iou_matrix([t.box for t in remaining], lo_boxes), self.low_match_thr)
        for i, j in pairs2:
            remaining[i].update(lo_boxes[j], lo_scores[j])

        # 3. Pistes sans détection -> perdues
        matched = {id(self.tracks[i]) for i, _ in pairs} | {id(remaining[i]) for i, _ in pairs2}
        for t in self.tracks:
            if id(t) not in matched:
                t.lost += 1

        # 4. Détections sûres non associées -> nouvelles pistes
        for j in rest_d:
            self.tracks.append(Track(hi_boxes[j], hi_scores[j]))

        # 5. Oubli des pistes perdues depuis trop longtemps
        self.tracks = [t for t in self.tracks if t.lost <= self.buffer]
        return self.tracks
