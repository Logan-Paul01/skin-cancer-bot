"""Baseline: train a logistic-regression head on frozen ResNet18 embeddings.

Usage:
  python src/train_head.py --manifest data/ham10000_manifest.csv --emb /tmp/emb_resnet18.npy
  # save the web demo head:
  python src/train_head.py --manifest data/ham10000_manifest.csv --emb /tmp/emb_resnet18.npy \
      --ids /tmp/emb_ids.npy --meta model/head.json
Expected manifest columns: image_id, lesion_id, dx, code, split.
Embeddings: 512-d, row-aligned with --ids (image_id list) or the manifest order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/ham10000_manifest.csv")
    ap.add_argument("--emb", default="/tmp/emb_resnet18.npy")
    ap.add_argument("--ids", default=None, help="image_id list aligned with --emb (optional; default: manifest order)")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--balanced", action="store_true", default=True)
    ap.add_argument("--save", default=None, help="optional: write the fitted sklearn pipeline (joblib) here")
    ap.add_argument("--meta", default=None, help="write the web-demo json (head weights + metrics) here, e.g. model/head.json")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    X = np.load(args.emb)
    if args.ids:
        ids = np.load(args.ids)
        idx = {k: i for i, k in enumerate(ids)}
        X = X[[idx[i] for i in df["image_id"]]]
    assert len(X) == len(df), (len(X), len(df))
    y = df["code"].values
    tr = (df["split"] == "train").values
    te = (df["split"] == "test").values

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=args.C),
    )
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    acc = float(accuracy_score(y[te], pred))
    macro = float(f1_score(y[te], pred, average="macro"))
    print("accuracy", acc)
    print("macro_f1", macro)
    print(classification_report(y[te], pred, digits=3, zero_division=0))

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.save, compress=3)
        print("saved", args.save)
    if args.meta:
        recall = recall_score(y[te], pred, labels=list(model.classes_), average=None)
        sc = model.named_steps["standardscaler"]
        lr = model.named_steps["logisticregression"]
        meta = {
            "model": "skin-cancer-bot baseline: frozen ResNet18 (ImageNet) 512-d features + class-balanced logistic regression",
            "features": "512-d avgpool output of torchvision resnet18 IMAGENET1K_V1 (fc removed)",
            "preprocess": {
                "resize": [256, 256],
                "center_crop": 224,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "classes": list(lr.classes_),
            "head": {
                "type": f"StandardScaler + LogisticRegression (class_weight=balanced, C={args.C}, max_iter=2000)",
                "mean": [round(float(v), 6) for v in sc.mean_],
                "scale": [round(float(v), 6) for v in sc.scale_],
                "coef": [[round(float(v), 6) for v in row] for row in lr.coef_],
                "intercept": [round(float(v), 6) for v in lr.intercept_],
            },
            "training_rows": int(tr.sum()),
            "test_rows": int(te.sum()),
            "metrics": {
                "accuracy": round(acc, 4),
                "macro_f1": round(macro, 4),
                "per_class_recall": {c: round(float(r), 3) for c, r in zip(lr.classes_, recall)},
            },
        }
        Path(args.meta).write_text(json.dumps(meta) + "\n")
        print("saved", args.meta)


if __name__ == "__main__":
    main()
