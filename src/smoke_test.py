import torch
from torch.utils.data import DataLoader, Subset

from dataset import WiderFaceDataset
from model import build_model


def collate(batch):
    return tuple(zip(*batch))   # les images n'ont pas toutes la même taille


def main():
    device = torch.device("cuda")
    ds = Subset(WiderFaceDataset("data/raw", split="train", train=False), range(20))
    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate, num_workers=2)

    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")       # précision mixte : moins de mémoire

    model.train()
    for epoch in range(40):
        total = 0.0
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.autocast("cuda", dtype=torch.float16):
                losses = model(images, targets)
                loss = sum(losses.values())

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()

        mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"epoch {epoch:2d} | loss {total / len(loader):.3f} | mémoire max {mem:.2f} Go")


if __name__ == "__main__":
    main()