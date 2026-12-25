"""Fine-tune EfficientNet-B0 on the split folders and save the best checkpoint by macro-F1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from labels import CLASSES


def loaders(data: Path, batch: int, workers: int):
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.15, 0.15, 0.1, 0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tr = datasets.ImageFolder(data / "train", train_tf)
    va = datasets.ImageFolder(data / "val", eval_tf)
    te = datasets.ImageFolder(data / "test", eval_tf)
    assert tr.classes == va.classes == te.classes, (tr.classes, va.classes, te.classes)
    return (
        DataLoader(tr, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True),
        DataLoader(va, batch_size=batch, shuffle=False, num_workers=workers),
        DataLoader(te, batch_size=batch, shuffle=False, num_workers=workers),
        tr.classes,
        tr,
    )


def build_model(n_classes: int) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        ps.extend(logits.argmax(1).cpu().numpy().tolist())
        ys.extend(y.numpy().tolist())
    ys, ps = np.array(ys), np.array(ps)
    acc = float((ys == ps).mean())
    macro = float(f1_score(ys, ps, average="macro", labels=list(range(n_classes)), zero_division=0))
    return acc, macro, ys, ps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/split"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/best.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, classes, train_ds = loaders(args.data, args.batch, args.workers)

    counts = np.bincount([y for _, y in train_ds.samples], minlength=len(classes)).astype(np.float32)
    weights = torch.tensor(counts.sum() / (counts * len(classes)), dtype=torch.float32, device=device)

    model = build_model(len(classes)).to(device)
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item()
            if i % 50 == 0:
                print(f"epoch {epoch} step {i} loss {running / i:.4f}")
        sched.step()
        acc, macro, _, _ = evaluate(model, val_loader, device, len(classes))
        print(f"epoch {epoch}: val acc {acc:.4f} macro-f1 {macro:.4f}")
        if macro > best:
            best = macro
            torch.save({"model": model.state_dict(), "classes": classes, "image_size": 224}, args.out)
            print("saved", args.out, "macro-f1", round(macro, 4))

    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["model"])
    acc, macro, ys, ps = evaluate(model, test_loader, device, len(classes))
    print(f"test acc {acc:.4f} macro-f1 {macro:.4f}")
    print(classification_report(ys, ps, target_names=classes, zero_division=0, digits=3))
    Path("checkpoints/metrics.json").write_text(json.dumps({"accuracy": acc, "macro_f1": macro, "classes": classes}, indent=2))


if __name__ == "__main__":
    main()
