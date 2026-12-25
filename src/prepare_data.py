"""Build train/val/test folders from the Kaggle Skin Cancer Dataset (HAM10000 format).

Splits are grouped by lesion_id so the same lesion never lands in more than one split.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(raw: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in raw.rglob("*"):
        if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file():
            index.setdefault(p.stem, p)
    return index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/split"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csvs = list(args.raw.rglob("HAM10000_metadata*.csv"))
    if not csvs:
        raise SystemExit(f"No HAM10000_metadata*.csv under {args.raw}")
    df = pd.read_csv(csvs[0])
    images = find_images(args.raw)
    df = df[df["image_id"].isin(images)].copy()

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=args.seed)
    train_idx, temp_idx = next(gss1.split(df, groups=df["lesion_id"]))
    temp = df.iloc[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed)
    val_idx, test_idx = next(gss2.split(temp, groups=temp["lesion_id"]))

    splits = {
        "train": df.iloc[train_idx],
        "val": temp.iloc[val_idx],
        "test": temp.iloc[test_idx],
    }
    for split, part in splits.items():
        for _, row in part.iterrows():
            dst_dir = args.out / split / row["dx"]
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(images[row["image_id"]], dst_dir / images[row["image_id"]].name)
        print(split, len(part), dict(part["dx"].value_counts()))


if __name__ == "__main__":
    main()
