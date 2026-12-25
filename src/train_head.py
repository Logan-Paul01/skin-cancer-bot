"""Baseline: train a logistic-regression head on frozen ResNet18 embeddings.

Usage:
  python src/train_head.py --manifest data/ham10000_manifest.csv --emb /tmp/emb_resnet18.npy
Expected manifest columns: image_id, lesion_id, dx, code, split.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/ham10000_manifest.csv")
    ap.add_argument("--emb", default="/tmp/emb_resnet18.npy")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--balanced", action="store_true", default=True)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    X = np.load(args.emb)
    y = df["code"].values
    tr = (df["split"] == "train").values
    te = (df["split"] == "test").values

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", C=args.C),
    )
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    print("accuracy", accuracy_score(y[te], pred))
    print("macro_f1", f1_score(y[te], pred, average="macro"))
    print(classification_report(y[te], pred, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
