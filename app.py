"""Gradio web demo for skin-cancer-bot.

Upload (or take) a close-up photo of a skin lesion -> top-3 classes with
probabilities from the baseline model (frozen ResNet18 features + logistic
regression head) -> plain-language notes about the top class -> a visible
"not a diagnosis" disclaimer.

This is an educational demo, not a medical device. See docs/DISCLAIMER.md.

Run locally:
    pip install -r requirements.txt -r requirements-ui.txt
    python app.py            # http://localhost:7860
On a host (Render, Hugging Face Spaces, ...), it listens on $PORT.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from explain import static_info  # noqa: E402
from labels import NAMES, risk_label  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
HEAD_PATH = MODEL_DIR / "head.json"

DISCLAIMER = (
    "**This is an educational demo, not a diagnosis and not medical advice.** "
    "A photo cannot replace a doctor's exam. The model was trained on dermoscopic "
    "images of mostly light skin and can be wrong, especially on phone photos. "
    "If a mole is new, changing, bleeding, asymmetric or you are worried, see a doctor or dermatologist."
)

TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_embedder: nn.Module | None = None
_meta: dict | None = None
_head: dict | None = None


def _load():
    """Load the ResNet18 feature extractor (ImageNet weights) and the logistic head."""
    global _embedder, _meta, _head
    if _meta is None:
        if not HEAD_PATH.exists():
            raise FileNotFoundError(
                f"Missing {HEAD_PATH}. Train and save it (see README Web demo)."
            )
        _meta = json.loads(HEAD_PATH.read_text())
        h = _meta["head"]
        _head = {
            "classes": _meta["classes"],
            "mean": np.asarray(h["mean"], dtype=np.float32),
            "scale": np.asarray(h["scale"], dtype=np.float32),
            "coef": np.asarray(h["coef"], dtype=np.float32),
            "intercept": np.asarray(h["intercept"], dtype=np.float32),
        }
    if _embedder is None:
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        net.eval()
        _embedder = net
    return _embedder, _head, _meta


@torch.no_grad()
def embed_image(img: Image.Image) -> np.ndarray:
    embedder, _, _ = _load()
    x = TRANSFORM(img.convert("RGB")).unsqueeze(0)
    return embedder(x).numpy()[0]


def predict_image(img: Image.Image, topk: int = 3) -> list[dict]:
    """Return the top-k classes with probabilities for one PIL image."""
    feats = embed_image(img)
    _, head, _ = _load()
    z = (feats - head["mean"]) / head["scale"]
    logits = head["coef"] @ z + head["intercept"]
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    classes = head["classes"]
    order = sorted(range(len(classes)), key=lambda i: probs[i], reverse=True)[:topk]
    return [
        {
            "code": classes[i],
            "name": NAMES.get(classes[i], classes[i]),
            "risk": risk_label(classes[i]),
            "p": float(probs[i]),
        }
        for i in order
    ]


def format_prediction(preds: list[dict]) -> str:
    lines = [
        "### Top possibilities (NOT a diagnosis)",
        "",
        "| # | Possibility | Type | Probability |",
        "|---|---|---|---|",
    ]
    for i, p in enumerate(preds, 1):
        lines.append(f"| {i} | {p['name']} | {p['risk']} | {p['p'] * 100:.0f}% |")
    lines.append("")
    if preds[0]["p"] < 0.6:
        lines.append(
            "The model is not confident about the top class (under 60%). "
            "A low score does not mean the lesion is harmless."
        )
        lines.append("")
    lines.append(f"**About {preds[0]['name']}:**")
    lines.append("")
    lines.append(static_info(preds[0]["code"]))
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def run_demo(img: Image.Image | None) -> str:
    if img is None:
        return "Please upload or take a photo of a skin lesion first.\n\n" + DISCLAIMER
    preds = predict_image(img, topk=3)
    return format_prediction(preds)


def build_app():
    import gradio as gr

    with gr.Blocks(title="Skin lesion classifier (demo, NOT a diagnosis)") as demo:
        gr.Markdown(
            "# Skin lesion classifier - educational demo\n"
            "Upload a close-up photo of a skin lesion. The model returns its top-3 "
            "possibilities from a baseline trained on HAM10000 (7 classes), plus general "
            "information about the top one.\n\n" + DISCLAIMER
        )
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", sources=["upload", "webcam"], label="Photo of a skin lesion")
                btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                out = gr.Markdown()
        btn.click(fn=run_demo, inputs=image_in, outputs=out)
        gr.Markdown(DISCLAIMER)
    return demo


if __name__ == "__main__":
    demo = build_app()
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
