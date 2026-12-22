"""Évaluation du détecteur de visages sur WIDER_val.

Usage (depuis la racine du projet) :
    python src/evaluate.py --ckpt checkpoints/epoch_11.pt
    python src/evaluate.py --ckpt checkpoints/epoch_11.pt --limit 50   # test rapide

Métriques :
  - AP (IoU 0.5)        : note globale, combine precision et recall à tous les seuils
  - Precision / Recall  : pour quelques seuils de confiance
  - Recall par taille   : petits / moyens / grands visages
  - FPS                 : vitesse sur ce PC
Les visages marqués "invalid" dans WIDER sont ignorés : les détecter
ne compte ni comme bonne ni comme mauvaise détection.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou

from light_model import LightDetector
from model import build_model, set_eval_resolution
from parse_wider import parse_wider

# Taille d'un visage = sa hauteur en pixels
SIZES = {"petits (< 16 px)": (0, 16), "moyens (16-64 px)": (16, 64), "grands (> 64 px)": (64, 1e9)}
THRESHOLDS = [0.3, 0.5, 0.7]


class WiderVal(Dataset):
    """Images entières de WIDER_val, avec visages valides et visages à ignorer."""

    def __init__(self, root="data/raw", limit=None):
        root = Path(root)
        self.img_dir = root / "WIDER_val/images"
        self.samples = parse_wider(root / "wider_face_split/wider_face_val_bbx_gt.txt")
        if limit:
            self.samples = self.samples[:limit]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(self.img_dir / s["path"]).convert("RGB")
        valid, ignore = [], []
        for (x, y, w, h), attrs in zip(s["boxes"], s["attrs"]):
            if w <= 0 or h <= 0:
                continue
            (ignore if attrs[3] == 1 else valid).append([x, y, x + w, y + h])
        to_t = lambda b: torch.tensor(b, dtype=torch.float32).reshape(-1, 4)
        return F.to_tensor(image), to_t(valid), to_t(ignore)


def first(batch):
    return batch[0]


def match(boxes, scores, gt, ign, iou_thr=0.5):
    """Associe les détections aux vrais visages, de la plus sûre à la moins sûre.

    Retourne :
      scores   : scores triés
      status   : par détection, 1 = vrai positif, 0 = faux positif, -1 = ignorée
      gt_score : par visage, score de la détection qui l'a trouvé (0 = manqué)
    """
    order = scores.argsort(descending=True)
    boxes, scores = boxes[order], scores[order]
    status = np.zeros(len(boxes), dtype=int)
    gt_score = np.zeros(len(gt))
    if len(boxes) == 0:
        return scores.numpy(), status, gt_score

    iou_gt = box_iou(boxes, gt).numpy() if len(gt) else None
    iou_ign = box_iou(boxes, ign).numpy() if len(ign) else None
    taken = np.zeros(len(gt), dtype=bool)

    for d in range(len(boxes)):
        if iou_gt is not None:
            ious = np.where(taken, -1.0, iou_gt[d])     # un visage ne compte qu'une fois
            j = ious.argmax()
            if ious[j] >= iou_thr:
                taken[j] = True
                status[d] = 1
                gt_score[j] = scores[d]
                continue
        if iou_ign is not None and iou_ign[d].max() >= iou_thr:
            status[d] = -1                               # tombe sur un visage "invalid"
    return scores.numpy(), status, gt_score


def average_precision(scores, status, n_gt):
    """AP = aire sous la courbe precision-recall (méthode VOC, tous les points)."""
    keep = status >= 0
    scores, tp = scores[keep], status[keep]
    tp = tp[np.argsort(-scores, kind="stable")]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)

    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):              # precision rendue décroissante
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, recall, precision


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/epoch_11.pt")
    p.add_argument("--size", type=int, default=1024, help="résolution d'évaluation")
    p.add_argument("--limit", type=int, default=None, help="n'évaluer que les N premières images")
    p.add_argument("--arch", choices=["frcnn", "light"], default="frcnn",
                   help="frcnn = Faster R-CNN, light = détecteur léger (MobileNetV3)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="reports")
    return p.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda")

    # ---------- Modèle ----------
    # predict(image) -> (boxes, scores) dans les coordonnées de l'image, sur CPU
    if args.arch == "light":
        predict = LightDetector(args.ckpt, device, size=args.size, thr=0.01)
        epoch = predict.epoch
    else:
        model = build_model()
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        set_eval_resolution(model, args.size)
        model.roi_heads.score_thresh = 0.01    # garder les détections peu sûres pour la courbe
        model.to(device).eval()
        epoch = ckpt.get("epoch")

        def predict(image):
            with torch.autocast("cuda", dtype=torch.float16):
                out = model([image.to(device)])[0]
            return out["boxes"].float().cpu(), out["scores"].float().cpu()
    print(f"{args.arch} | checkpoint {args.ckpt} (epoch {epoch}) | résolution {args.size}")

    # ---------- Données ----------
    ds = WiderVal(limit=args.limit)
    loader = DataLoader(ds, batch_size=1, num_workers=args.workers, collate_fn=first)
    print(f"{len(ds)} images de validation")

    all_scores, all_status, gt_scores, gt_heights = [], [], [], []
    infer_time = 0.0
    t0 = time.time()

    # ---------- Prédictions ----------
    with torch.inference_mode():
        for i, (image, gt, ign) in enumerate(loader):
            torch.cuda.synchronize()
            t = time.time()
            boxes, scores = predict(image)
            torch.cuda.synchronize()
            infer_time += time.time() - t

            s, st, gs = match(boxes, scores, gt, ign)
            all_scores.append(s)
            all_status.append(st)
            gt_scores.append(gs)
            gt_heights.append((gt[:, 3] - gt[:, 1]).numpy())

            if (i + 1) % 200 == 0:
                eta = (time.time() - t0) / (i + 1) * (len(ds) - i - 1) / 60
                print(f"[{i + 1}/{len(ds)}] reste {eta:.0f} min")

    scores = np.concatenate(all_scores)
    status = np.concatenate(all_status)
    gt_scores = np.concatenate(gt_scores)
    gt_heights = np.concatenate(gt_heights)
    n_gt = len(gt_scores)

    # ---------- Métriques ----------
    ap, rec_curve, prec_curve = average_precision(scores, status, n_gt)
    fps = len(ds) / infer_time

    print("\n========== RÉSULTATS ==========")
    print(f"Visages à trouver : {n_gt}")
    print(f"AP (IoU 0.5)      : {ap * 100:.1f} %")
    print(f"Vitesse           : {fps:.1f} images/s sur ce GPU\n")

    results = {"checkpoint": args.ckpt, "epoch": epoch, "arch": args.arch, "size": args.size,
               "images": len(ds), "faces": n_gt, "AP50": ap, "fps": fps, "thresholds": {}}

    print(f"{'seuil':>6} | {'precision':>9} | {'recall':>6} | " + " | ".join(SIZES))
    for thr in THRESHOLDS:
        kept = scores >= thr
        tp = int(np.sum(kept & (status == 1)))
        fp = int(np.sum(kept & (status == 0)))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(n_gt, 1)
        by_size = {}
        for name, (lo, hi) in SIZES.items():
            m = (gt_heights >= lo) & (gt_heights < hi)
            by_size[name] = {"faces": int(m.sum()),
                             "recall": float((gt_scores[m] >= thr).mean()) if m.any() else None}
        results["thresholds"][str(thr)] = {"precision": precision, "recall": recall,
                                            "recall_by_size": by_size}
        sizes_txt = " | ".join(f"{(v['recall'] or 0) * 100:>{len(k)}.1f}" for k, v in by_size.items())
        print(f"{thr:>6} | {precision * 100:>8.1f}% | {recall * 100:>5.1f}% | {sizes_txt}")

    print("\nRépartition des visages : " +
          ", ".join(f"{k} {v['faces']}" for k, v in by_size.items()))

    # ---------- Sauvegarde ----------
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = ("light_" if args.arch == "light" else "") + f"{Path(args.ckpt).stem}_{args.size}px" + (f"_{args.limit}img" if args.limit else "")
    (out / f"eval_{stem}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 5))
    plt.plot(rec_curve, prec_curve)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Courbe precision-recall — {stem} (AP {ap * 100:.1f} %)")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.savefig(out / f"pr_{stem}.png", dpi=120, bbox_inches="tight")
    print(f"\nRésultats : {out}/eval_{stem}.json | courbe : {out}/pr_{stem}.png")


if __name__ == "__main__":
    main()
