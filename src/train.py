import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import WiderFaceDataset
from model import build_model


def collate(batch):
    return tuple(zip(*batch))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--resume", default=None, help="checkpoint .pt pour reprendre")
    return p.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # ---------- Données (avec augmentation) ----------
    ds = WiderFaceDataset("data/raw", split="train", train=True)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate,
                        num_workers=args.workers, pin_memory=True, persistent_workers=True)
    iters_per_epoch = len(loader)
    total_iters = args.epochs * iters_per_epoch

    # ---------- Modèle et optimiseur ----------
    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    # Learning rate : montée douce (warmup) puis descente en cosinus
    warmup = 500
    def lr_lambda(it):
        if it < warmup:
            return (it + 1) / warmup
        progress = (it - warmup) / max(1, total_iters - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---------- Reprise éventuelle ----------
    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Reprise à l'epoch {start_epoch}")

    # Journal CSV des pertes (pour tracer les courbes plus tard)
    log_file = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_file)

    print(f"{len(ds)} images | {iters_per_epoch} itérations/epoch | {args.epochs} epochs")

    # ---------- Boucle d'entraînement ----------
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        sums = {}
        for i, (images, targets) in enumerate(loader):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.autocast("cuda", dtype=torch.float16):
                losses = model(images, targets)
                loss = sum(losses.values())

            if not torch.isfinite(loss):           # sécurité : on saute un batch problématique
                print("Loss non finie, batch ignoré")
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()

            # Affichage toutes les 100 itérations, avec temps restant estimé
            if (i + 1) % 100 == 0:
                elapsed = time.time() - t0
                speed = (i + 1) / elapsed
                eta = (iters_per_epoch - i - 1) / speed / 60
                parts = " | ".join(f"{k.replace('loss_', '')} {v / (i + 1):.3f}" for k, v in sums.items())
                print(f"ep {epoch} [{i + 1}/{iters_per_epoch}] {parts} | "
                      f"lr {scheduler.get_last_lr()[0]:.4f} | {speed * args.batch:.1f} img/s | "
                      f"reste {eta:.0f} min")

        # ---------- Fin d'epoch : bilan et sauvegarde ----------
        n = iters_per_epoch
        avg = {k: v / n for k, v in sums.items()}
        minutes = (time.time() - t0) / 60
        print(f"=== Epoch {epoch} terminée en {minutes:.1f} min | loss totale {sum(avg.values()):.3f}")
        log.writerow([epoch, minutes] + [f"{avg[k]:.4f}" for k in sorted(avg)])
        log_file.flush()

        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "scheduler": scheduler.state_dict()}, out / f"epoch_{epoch:02d}.pt")

    log_file.close()


if __name__ == "__main__":
    main()