// Décodage du modèle + règles + suivi ByteTrack, en JavaScript.
// Même logique que src/light_model.py (decode) et src/tracker.py (ByteTrack).
// Module sans dépendance au navigateur : il peut aussi tourner sous Node pour les tests.

export const STRIDE = 4;

// ---------- Préparation de l'image ----------

// Pixels RGBA (canvas) -> Float32Array (1, 3, H, W) entre 0 et 1
export function toTensorData(rgba, w, h) {
  const n = w * h;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[4 * i] / 255;
    out[n + i] = rgba[4 * i + 1] / 255;
    out[2 * n + i] = rgba[4 * i + 2] / 255;
  }
  return out;
}

// Taille d'entrée du modèle : le grand côté vaut `size`, les deux côtés multiples de 32
export function inputSize(w, h, size) {
  const s = size / Math.max(w, h);
  const r = (v) => Math.max(32, Math.round((v * s) / 32) * 32);
  return [r(w), r(h)];
}

// ---------- Décodage ----------

// Sorties du modèle -> boîtes [x1, y1, x2, y2] et scores, en pixels d'entrée du modèle
export function decode(hm, wh, off, h4, w4, thr) {
  const n = h4 * w4;
  const boxes = [];
  const scores = [];
  for (let i = 0; i < n; i++) {
    const s = hm[i];
    if (s < thr) continue;
    const y = Math.floor(i / w4);
    const x = i - y * w4;
    const cx = (x + off[i]) * STRIDE;
    const cy = (y + off[n + i]) * STRIDE;
    const w = Math.exp(wh[i]) * STRIDE;
    const h = Math.exp(wh[n + i]) * STRIDE;
    boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
    scores.push(s);
  }
  return { boxes, scores };
}

// ---------- Règles (couche symbolique) ----------

// Règle 2 : un visage n'est pas une ligne très fine
export function filterShapes(boxes, scores) {
  const b = [], s = [];
  boxes.forEach((box, i) => {
    const ratio = (box[2] - box[0]) / Math.max(box[3] - box[1], 1);
    if (ratio > 0.3 && ratio < 3) { b.push(box); s.push(scores[i]); }
  });
  return { boxes: b, scores: s };
}

// Règles 3 et 4 : élargir autour du centre, rester dans l'image
export function expandBox(box, factor, W, H) {
  const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
  const w = (box[2] - box[0]) * factor, h = (box[3] - box[1]) * factor;
  const c = (v, m) => Math.min(Math.max(v, 0), m);
  return [c(cx - w / 2, W), c(cy - h / 2, H), c(cx + w / 2, W), c(cy + h / 2, H)];
}

// ---------- Filtre de Kalman ----------
// État : centre x, centre y, rapport largeur/hauteur, hauteur, et leurs vitesses.
// Dans le modèle de ByteTrack, les 4 coordonnées sont indépendantes : le filtre 8D
// se ramène exactement à 4 petits filtres 2D (position, vitesse).

const STD_POS = 1 / 20;
const STD_VEL = 1 / 160;

function toXYAH(b) {
  const w = b[2] - b[0], h = b[3] - b[1];
  return [b[0] + w / 2, b[1] + h / 2, w / Math.max(h, 1e-6), h];
}

class Kalman {
  constructor(box) {
    const z = toXYAH(box), h = z[3];
    this.p = z.slice();                 // positions
    this.v = [0, 0, 0, 0];              // vitesses
    const sp = [2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h];
    const sv = [10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h];
    // covariance 2x2 par coordonnée : [a, b; b, c]
    this.P = sp.map((s, i) => ({ a: s * s, b: 0, c: sv[i] * sv[i] }));
  }

  predict() {
    const h = this.p[3];
    const qp = [STD_POS * h, STD_POS * h, 1e-2, STD_POS * h];
    const qv = [STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h];
    for (let i = 0; i < 4; i++) {
      const P = this.P[i];
      this.p[i] += this.v[i];
      const a = P.a + 2 * P.b + P.c + qp[i] * qp[i];
      const b = P.b + P.c;
      const c = P.c + qv[i] * qv[i];
      P.a = a; P.b = b; P.c = c;
    }
  }

  update(box) {
    const z = toXYAH(box), h = this.p[3];
    const r = [STD_POS * h, STD_POS * h, 1e-1, STD_POS * h];
    for (let i = 0; i < 4; i++) {
      const P = this.P[i];
      const S = P.a + r[i] * r[i];
      const kp = P.a / S, kv = P.b / S;
      const y = z[i] - this.p[i];
      this.p[i] += kp * y;
      this.v[i] += kv * y;
      const a = P.a - P.a * kp, b = P.b - P.a * kv, c = P.c - P.b * kv;
      P.a = a; P.b = b; P.c = c;
    }
  }

  get box() {
    const [cx, cy, a, h] = this.p, w = a * h;
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
  }
}

// ---------- ByteTrack ----------

let nextId = 1;

class Track {
  constructor(box, score) {
    this.kf = new Kalman(box);
    this.score = score;
    this.id = nextId++;
    this.lost = 0;
  }
  predict() {
    if (this.lost > 0) this.kf.v[3] = 0;   // piste perdue : la taille ne varie plus
    this.kf.predict();
  }
  update(box, score) {
    this.kf.update(box);
    this.score = score;
    this.lost = 0;
  }
  get box() { return this.kf.box; }
}

export function iou(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  const area = (x) => (x[2] - x[0]) * (x[3] - x[1]);
  return inter / (area(a) + area(b) - inter + 1e-9);
}

// Association gloutonne : la paire de meilleure IoU d'abord
function greedyMatch(rows, cols, thr) {
  const cand = [];
  for (let i = 0; i < rows.length; i++)
    for (let j = 0; j < cols.length; j++) {
      const v = iou(rows[i], cols[j]);
      if (v >= thr) cand.push([v, i, j]);
    }
  cand.sort((x, y) => y[0] - x[0]);
  const ur = new Set(), uc = new Set(), pairs = [];
  for (const [, i, j] of cand) {
    if (ur.has(i) || uc.has(j)) continue;
    ur.add(i); uc.add(j); pairs.push([i, j]);
  }
  return {
    pairs,
    restRows: rows.map((_, i) => i).filter((i) => !ur.has(i)),
    restCols: cols.map((_, j) => j).filter((j) => !uc.has(j)),
  };
}

export class ByteTrack {
  constructor({ high = 0.3, low = 0.1, matchThr = 0.2, lowMatchThr = 0.5, buffer = 30 } = {}) {
    Object.assign(this, { high, low, matchThr, lowMatchThr, buffer });
    this.tracks = [];
  }

  update(boxes, scores) {
    const hiB = [], hiS = [], loB = [], loS = [];
    boxes.forEach((b, i) => {
      if (scores[i] >= this.high) { hiB.push(b); hiS.push(scores[i]); }
      else if (scores[i] >= this.low) { loB.push(b); loS.push(scores[i]); }
    });

    for (const t of this.tracks) t.predict();

    // 1. Détections sûres <-> toutes les pistes
    const m1 = greedyMatch(this.tracks.map((t) => t.box), hiB, this.matchThr);
    const matched = new Set();
    for (const [i, j] of m1.pairs) { this.tracks[i].update(hiB[j], hiS[j]); matched.add(this.tracks[i]); }

    // 2. Pistes actives restantes <-> détections peu sûres
    const remaining = m1.restRows.map((i) => this.tracks[i]).filter((t) => t.lost === 0);
    const m2 = greedyMatch(remaining.map((t) => t.box), loB, this.lowMatchThr);
    for (const [i, j] of m2.pairs) { remaining[i].update(loB[j], loS[j]); matched.add(remaining[i]); }

    // 3. Pistes sans détection -> perdues
    for (const t of this.tracks) if (!matched.has(t)) t.lost += 1;

    // 4. Détections sûres non associées -> nouvelles pistes
    for (const j of m1.restCols) this.tracks.push(new Track(hiB[j], hiS[j]));

    // 5. Oubli des pistes perdues depuis trop longtemps
    this.tracks = this.tracks.filter((t) => t.lost <= this.buffer);
    return this.tracks;
  }

  reset() { this.tracks = []; }
}
