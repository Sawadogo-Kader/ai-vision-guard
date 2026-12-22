r"""Anonymisation d'une vidéo : détection des visages (CNN) + règles + flou.

Usage (depuis la racine du projet) :
    python src/anonymize_video.py --input ma_video.mp4
    python src/anonymize_video.py --input ma_video.mp4 --output floue.mp4 --mode pixel

Pipeline pour chaque image :
    image -> CNN (Faster R-CNN) -> boîtes + scores -> suivi ByteTrack -> règles -> flou
    \_______ perception _______/                     \______ décision (symbolique) ______/

    python src/anonymize_video.py --input ma_video.mp4 --debug   # dessine les pistes au lieu de flouter
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

from model import build_model, set_eval_resolution
from tracker import ByteTrack


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="vidéo à anonymiser")
    p.add_argument("--output", default=None, help="vidéo de sortie (défaut : <input>_anonyme.mp4)")
    p.add_argument("--ckpt", default="checkpoints/epoch_11.pt")
    p.add_argument("--size", type=int, default=1024, help="résolution (1600 = petits visages, plus lent)")
    p.add_argument("--thr", type=float, default=0.3, help="score minimum pour un nouveau visage")
    p.add_argument("--low", type=float, default=0.1,
                   help="score minimum pour prolonger un visage déjà suivi (ByteTrack)")
    p.add_argument("--expand", type=float, default=1.2, help="facteur d'élargissement des boîtes")
    p.add_argument("--keep", type=int, default=5, help="nb d'images où un visage perdu reste flouté")
    p.add_argument("--tracker", choices=["bytetrack", "memory", "none"], default="bytetrack")
    p.add_argument("--mode", choices=["blur", "pixel"], default="blur")
    p.add_argument("--debug", action="store_true", help="dessiner les pistes au lieu de flouter")
    return p.parse_args()


# ====================== 1. Perception : le CNN ======================

def load_model(ckpt_path, size, min_score, device):
    model = build_model()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    set_eval_resolution(model, size)
    model.roi_heads.score_thresh = min_score    # le modèle ne renvoie rien en dessous
    return model.to(device).eval()


@torch.inference_mode()
def detect(model, frame_bgr, device):
    """Image OpenCV (BGR) -> boîtes (N, 4) et scores (N,) sur CPU."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)            # le modèle a appris en RGB
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    with torch.autocast("cuda", dtype=torch.float16):
        out = model([tensor.to(device)])[0]
    return out["boxes"].float().cpu(), out["scores"].float().cpu()


# ====================== 2. Décision : les règles ======================

def filter_shapes(boxes, scores):
    """Règle 2 : un visage n'est pas une ligne très fine."""
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    ratio = bw / bh.clamp(min=1)
    keep = (ratio > 0.3) & (ratio < 3)
    return boxes[keep], scores[keep]


def expand_boxes(boxes, w, h, expand):
    """Règles 3 et 4 : élargir, rester dans l'image."""
    if len(boxes) == 0:
        return boxes
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]

    # Règle 3 : élargir autour du centre (menton, cheveux, oreilles)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    bw, bh = bw * expand, bh * expand
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)

    # Règle 4 : rester dans l'image
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
    return boxes


class Memory:
    """Règle 5 (temporelle) : si le CNN rate un visage sur une image,
    on continue à flouter sa dernière position pendant `keep` images.
    Stratégie conservatrice : mieux vaut flouter trop que pas assez."""

    def __init__(self, keep):
        self.keep = keep
        self.boxes = torch.zeros((0, 4))
        self.ages = torch.zeros(0, dtype=torch.int64)

    def update(self, new_boxes):
        if self.keep == 0:
            return new_boxes
        old, ages = self.boxes, self.ages + 1
        if len(old) and len(new_boxes):
            # une ancienne boîte retrouvée dans l'image actuelle est remplacée par la nouvelle
            found = box_iou(old, new_boxes).max(dim=1).values > 0.3
            old, ages = old[~found], ages[~found]
        alive = ages <= self.keep
        self.boxes = torch.cat([new_boxes, old[alive]])
        self.ages = torch.cat([torch.zeros(len(new_boxes), dtype=torch.int64), ages[alive]])
        return self.boxes


def tracks_to_blur(tracks, keep):
    """Règle 5 avec ByteTrack : flouter les visages suivis, et les visages perdus
    depuis au plus `keep` images, à leur position prédite par le filtre de Kalman."""
    kept = [t for t in tracks if t.lost <= keep]
    boxes = torch.tensor(np.array([t.box for t in kept]), dtype=torch.float32).reshape(-1, 4)
    return boxes, kept


def draw_debug(frame, boxes, tracks):
    """Mode debug : vert = visage détecté, orange = visage perdu (position prédite)."""
    for (x1, y1, x2, y2), t in zip(boxes.round().int().tolist(), tracks):
        color = (0, 200, 0) if t.lost == 0 else (0, 140, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, str(t.id), (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


# ====================== 3. Anonymisation ======================

def anonymize(frame, boxes, mode):
    for x1, y1, x2, y2 in boxes.round().int().tolist():
        roi = frame[y1:y2, x1:x2]                     # lignes (y) d'abord, puis colonnes (x)
        if roi.size == 0:
            continue
        if mode == "pixel":
            small = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
            frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1),
                                             interpolation=cv2.INTER_NEAREST)
        else:
            k = max(15, (x2 - x1) // 2) | 1           # noyau proportionnel au visage, impair
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return frame


# ====================== Programme principal ======================

def main():
    args = get_args()
    device = torch.device("cuda")
    src = Path(args.input)
    dst = Path(args.output) if args.output else src.with_name(f"{src.stem}_anonyme.mp4")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la vidéo : {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    use_bt = args.tracker == "bytetrack"
    model = load_model(args.ckpt, args.size, args.low if use_bt else args.thr, device)
    tracker = ByteTrack(high=args.thr, low=args.low) if use_bt else None
    memory = Memory(args.keep if args.tracker == "memory" else 0)
    print(f"{src.name} : {w}x{h}, {fps:.0f} img/s, {n_frames} images -> {dst}")
    print(f"Suivi : {args.tracker}")

    t0 = time.time()
    i = 0
    total_faces = 0
    ids = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes, scores = detect(model, frame, device)       # perception
        boxes, scores = filter_shapes(boxes, scores)        # règle 2

        if use_bt:                                          # règle 5 : suivi
            tracks = tracker.update(boxes.numpy(), scores.numpy())
            boxes, tracks = tracks_to_blur(tracks, args.keep)
            ids.update(t.id for t in tracks)
        else:
            boxes = memory.update(boxes)

        if args.debug and use_bt:
            frame = draw_debug(frame, boxes, tracks)
        else:
            boxes = expand_boxes(boxes, w, h, args.expand)  # règles 3 et 4
            frame = anonymize(frame, boxes, args.mode)
        writer.write(frame)

        total_faces += len(boxes)
        i += 1
        if i % 100 == 0:
            speed = i / (time.time() - t0)
            eta = (n_frames - i) / speed / 60 if n_frames > 0 else 0
            print(f"[{i}/{n_frames}] {speed:.1f} img/s | reste {eta:.1f} min")

    cap.release()
    writer.release()
    minutes = (time.time() - t0) / 60
    print(f"Terminé : {i} images en {minutes:.1f} min | "
          f"{total_faces / max(i, 1):.1f} zones floutées par image en moyenne")
    if use_bt:
        print(f"Visages différents suivis : {len(ids)}")
    print(f"Vidéo anonymisée : {dst}  (sans le son)")


if __name__ == "__main__":
    main()
