"""Données d'entraînement du détecteur léger (WIDER FACE).

Augmentations : changement d'échelle aléatoire (0.4x à 2x), découpe carrée,
miroir, variations de couleur. Le changement d'échelle est important : sur la
caméra d'un téléphone, les visages sont souvent bien plus grands que dans WIDER.
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from light_model import STRIDE
from parse_wider import parse_wider


def gaussian_radius(h, w, min_overlap=0.7):
    """Rayon tel qu'un centre décalé de r cases donne encore une IoU >= min_overlap (CenterNet)."""
    b1 = h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * c1)) / 2
    b2 = 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 16 * c2)) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm, cx, cy, r):
    d = 2 * r + 1
    sigma = d / 6
    ys, xs = np.ogrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    H, W = hm.shape
    left, right = min(cx, r), min(W - cx, r + 1)
    top, bottom = min(cy, r), min(H - cy, r + 1)
    region = hm[cy - top:cy + bottom, cx - left:cx + right]
    np.maximum(region, g[r - top:r + bottom, r - left:r + right], out=region)


def make_targets(boxes, size, min_face=4):
    """Boîtes (N, 4) en pixels -> cartes cibles à la résolution 1/STRIDE."""
    S = size // STRIDE
    hm = np.zeros((S, S), np.float32)
    wh = np.zeros((2, S, S), np.float32)
    off = np.zeros((2, S, S), np.float32)
    mask = np.zeros((S, S), np.float32)
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        if max(w, h) < min_face:            # trop petit pour être appris à cette résolution
            continue
        cx, cy = (x1 + x2) / 2 / STRIDE, (y1 + y2) / 2 / STRIDE
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < S and 0 <= iy < S):
            continue
        r = max(0, int(gaussian_radius(h / STRIDE, w / STRIDE)))
        draw_gaussian(hm, ix, iy, r)
        wh[:, iy, ix] = math.log(w / STRIDE), math.log(h / STRIDE)
        off[:, iy, ix] = cx - ix, cy - iy
        mask[iy, ix] = 1
    t = torch.from_numpy
    return t(hm)[None], t(wh), t(off), t(mask)[None]


class WiderLight(Dataset):
    def __init__(self, root="data/raw", split="train", size=512):
        root = Path(root)
        self.img_dir = root / f"WIDER_{split}/images"
        self.size = size
        self.samples = []
        for img in parse_wider(root / f"wider_face_split/wider_face_{split}_bbx_gt.txt"):
            boxes = [[x, y, x + w, y + h] for (x, y, w, h), a in zip(img["boxes"], img["attrs"])
                     if a[3] == 0 and w > 0 and h > 0]
            self.samples.append((img["path"], boxes))
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.02)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, boxes = self.samples[idx]
        img = Image.open(self.img_dir / path).convert("RGB")
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        S = self.size

        # 1. Échelle aléatoire
        s = 2 ** random.uniform(-1.3, 1.0)
        W, H = img.size
        nw, nh = max(1, round(W * s)), max(1, round(H * s))
        img = img.resize((nw, nh), Image.BILINEAR)
        boxes *= [nw / W, nh / H, nw / W, nh / H]

        # 2. Découpe carrée S x S (complétée en noir si l'image est plus petite)
        left = random.randint(min(0, nw - S), max(0, nw - S))
        top = random.randint(min(0, nh - S), max(0, nh - S))
        img = img.crop((left, top, left + S, top + S))
        boxes -= [left, top, left, top]
        area0 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes.clip(0, S)
        area1 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[area1 >= 0.5 * area0]               # au moins la moitié du visage visible

        # 3. Miroir et couleurs
        if random.random() < 0.5:
            img = ImageOps.mirror(img)
            boxes[:, [0, 2]] = S - boxes[:, [2, 0]]
        img = self.jitter(img)

        return (TF.to_tensor(img),) + make_targets(boxes, S)
