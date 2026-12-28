"""Build train/val/test folders from Layered-Labs/PAD-UFES-20 parquet shards.

PAD-UFES-20: 2,298 smartphone photographs of skin lesions from 1,373 patients
in Brazil, 6 classes (BCC, SCC, MEL, ACK, SEK, NEV) with clinical metadata
(Fitzpatrick skin type, age, body region, symptoms). It is a separate dataset
from HAM10000 and uses a different label set, so train a separate model head
(six classes; see src/labels_pad.py).

Download the 8 shards (data/train-0000x-of-00008.parquet, ~3.6 GB total) from
https://huggingface.co/datasets/Layered-Labs/PAD-UFES-20 into data/pad_ufes/,
then:
    python src/prepare_pad_ufes.py --parquet data/pad_ufes --out data/pad_split

Splits come from the release's patient-grouped `fold` column (no patient is in
two folds): fold 0 -> test, fold 1 -> val, folds 2-4 -> train. The manifest
keeps patient_id, lesion_uid, diagnostic and fitzpatrick for subgroup analysis;
group by `lesion_uid` (not lesion_id, which repeats across patients).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from labels_pad import PAD_CLASSES

CODE_TO_LOWER = {code: code.lower() for code in PAD_CLASSES}


def fold_to_split(fold: int) -> str:
    if fold == 0:
        return "test"
    if fold == 1:
        return "val"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/pad_ufes"))
    ap.add_argument("--out", type=Path, default=Path("data/pad_split"))
    args = ap.parse_args()

    shards = sorted(args.parquet.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no .parquet files in {args.parquet}")

    meta_cols = [
        "img_id",
        "patient_id",
        "lesion_id",
        "lesion_uid",
        "diagnostic",
        "diagnostic_name",
        "malignant",
        "biopsed",
        "fitzpatrick",
        "fold",
    ]
    frames = []
    for shard in shards:
        t = pq.read_table(shard, columns=[c for c in meta_cols if c in pq.ParquetFile(shard).schema_arrow.names])
        frames.append(t.to_pandas())
    df = pd.concat(frames, ignore_index=True)

    df["code"] = df["diagnostic"].map(CODE_TO_LOWER)
    missing = sorted(set(df["diagnostic"].dropna()) - set(PAD_CLASSES))
    if missing:
        raise SystemExit(f"unexpected diagnostic codes: {missing}")
    df = df.dropna(subset=["code", "fold"])
    df["split"] = df["fold"].astype(int).map(fold_to_split)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.csv"
    df.to_csv(manifest_path, index=False)

    by_id = df.set_index("img_id")
    wanted = set(by_id.index)
    written = 0
    for shard in shards:
        pqf = pq.ParquetFile(shard)
        for batch in pqf.iter_batches(batch_size=128, columns=["img_id", "image"]):
            for img_id, image in zip(batch.column("img_id").to_pylist(), batch.column("image").to_pylist()):
                if img_id not in wanted:
                    continue
                row = by_id.loc[img_id]
                dst = args.out / row["split"] / row["code"] / img_id
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(image["bytes"])
                written += 1

    print("wrote", written, "images to", args.out)
    print(df.groupby(["split", "code"]).size().unstack(fill_value=0))
    print("patients:", df["patient_id"].nunique(), "lesions:", df["lesion_uid"].nunique())
    print("fitzpatrick counts:", df["fitzpatrick"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
