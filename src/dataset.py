import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as F

from parse_wider import parse_wider


class WiderFaceDataset(Dataset):
    def __init__(self, root, split="train", crop_size=640, train=True):
        root = Path(root)
        self.img_dir = root / f"WIDER_{split}/images"
        self.crop_size = crop_size
        self.train = train
        self.samples = []
        for img in parse_wider(root / f"wider_face_split/wider_face_{split}_bbx_gt.txt"):
            boxes = []
            for (x, y, w, h), attrs in zip(img["boxes"], img["attrs"]):
                if attrs[3] == 1 or w <= 0 or h <= 0:   # invalid / taille nulle
                    continue
                boxes.append([x, y, x + w, y + h])       # -> x1, y1, x2, y2
            self.samples.append((img["path"], boxes))

    def __len__(self):
        return len(self.samples)

    def random_crop(self, image, boxes):
        W, H = image.size
        s = self.crop_size
        cw, ch = min(s, W), min(s, H)
        left = random.randint(0, W - cw)
        top = random.randint(0, H - ch)
        image = image.crop((left, top, left + cw, top + ch))
        if len(boxes) == 0:
            return image, boxes

        # on décale les boîtes dans le repère de la découpe
        b = boxes.clone()
        b[:, [0, 2]] -= left
        b[:, [1, 3]] -= top
        area_before = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        b[:, [0, 2]] = b[:, [0, 2]].clamp(0, cw)
        b[:, [1, 3]] = b[:, [1, 3]].clamp(0, ch)
        area_after = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        # on garde un visage s'il reste au moins 50 % de sa surface dans la découpe
        keep = area_after >= 0.5 * area_before
        return image, b[keep]

    def __getitem__(self, idx):
        path, boxes = self.samples[idx]
        image = Image.open(self.img_dir / path).convert("RGB")
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        if self.train:
            image, boxes = self.random_crop(image, boxes)
            if random.random() < 0.5:                     # miroir horizontal
                image = F.hflip(image)
                W = image.width
                boxes[:, [0, 2]] = W - boxes[:, [2, 0]]

        target = {"boxes": boxes,
                  "labels": torch.ones(len(boxes), dtype=torch.int64)}
        return F.to_tensor(image), target