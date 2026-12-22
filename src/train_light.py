"""Entraînement du détecteur léger (MobileNetV3 + CenterNet) sur WIDER FACE.

Usage (depuis la racine du projet) :
    python src/train_light.py                                   # entraînement complet
    python src/train_light.py --resume checkpoints_light/last.pt
"""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from light_data import WiderLight
from light_model import LightFaceNet, compute_loss


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--size", type=int, default=512, help="taille des découpes")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="checkpoints_light")
    p.add_argument("--resume", default=None)
    p.add_argument("--max-iters", type=int, default=None, help="test rapide : arrêter après N itérations")
    return p.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    ds = WiderLight("data/raw", "train", size=args.size)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=True, persistent_workers=True, drop_last=True)
    iters_per_epoch = len(loader)
    total_iters = args.epochs * iters_per_epoch

    model = LightFaceNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    warmup = 500
    def lr_lambda(it):
        if it < warmup:
            return (it + 1) / warmup
        progress = (it - warmup) / max(1, total_iters - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Reprise à l'epoch {start_epoch}")

    log_file = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_file)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{len(ds)} images | {iters_per_epoch} itérations/epoch | {args.epochs} epochs | "
          f"{n_params:.1f} M paramètres")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        sums = {}
        n = 0
        for i, batch in enumerate(loader):
            img, hm, wh, off, mask = (t.to(device, non_blocking=True) for t in batch)
            with torch.autocast("cuda", dtype=torch.float16):
                p_hm, p_wh, p_off = model(img)
            losses = compute_loss(p_hm, p_wh, p_off, hm, wh, off, mask)
            loss = sum(losses.values())

            if not torch.isfinite(loss):
                print("Loss non finie, batch ignoré")
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1

            if (i + 1) % 100 == 0:
                speed = (i + 1) / (time.time() - t0)
                eta = (iters_per_epoch - i - 1) / speed / 60
                parts = " | ".join(f"{k} {v / n:.3f}" for k, v in sums.items())
                print(f"ep {epoch} [{i + 1}/{iters_per_epoch}] {parts} | "
                      f"lr {scheduler.get_last_lr()[0]:.5f} | {speed * args.batch:.0f} img/s | "
                      f"reste {eta:.1f} min")
            if args.max_iters and i + 1 >= args.max_iters:
                break

        avg = {k: v / max(n, 1) for k, v in sums.items()}
        minutes = (time.time() - t0) / 60
        print(f"=== Epoch {epoch} terminée en {minutes:.1f} min | loss totale {sum(avg.values()):.3f}")
        log.writerow([epoch, f"{minutes:.2f}"] + [f"{avg[k]:.4f}" for k in sorted(avg)])
        log_file.flush()

        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict()}
        torch.save(state, out / "last.pt")                       # toujours la dernière
        if (epoch + 1) % 10 == 0:
            torch.save(state, out / f"epoch_{epoch:02d}.pt")      # + une copie toutes les 10 epochs
        if args.max_iters:
            break

    log_file.close()


if __name__ == "__main__":
    main()
