"""Single-image prediction: returns top-k classes with probabilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from labels import NAMES, risk_label

TF = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    from torchvision import models
    import torch.nn as nn

    classes = ckpt["classes"]
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, classes


@torch.no_grad()
def predict(image_path: str | Path, model_path: str | Path = "checkpoints/best.pt", topk: int = 3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(model_path, device)
    img = Image.open(image_path).convert("RGB")
    x = TF(img).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    order = sorted(range(len(classes)), key=lambda i: probs[i], reverse=True)[:topk]
    return [
        {"code": classes[i], "name": NAMES.get(classes[i], classes[i]), "risk": risk_label(classes[i]), "p": round(probs[i], 4)}
        for i in order
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/best.pt")
    ap.add_argument("--image", required=True)
    args = ap.parse_args()
    for row in predict(args.image, args.model):
        print(f"{row['p']:.1%}  {row['name']} ({row['risk']})")
