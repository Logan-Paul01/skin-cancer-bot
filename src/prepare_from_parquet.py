"""Build train/val/test folders from HuggingFace HAM10000 parquet shards (no Kaggle token needed).

Example: download the 5 shards of marmal88/skin_cancer (train-0000x-of-00005.parquet)
into data/parquet/, then:
    python src/prepare_from_parquet.py --parquet data/parquet --out data/split
It reads the dx column, maps it to the 7 HAM10000 codes, splits by lesion_id (70/15/15)
and writes JPEGs to out/{train,val,test}/{code}/<image_id>.jpg plus out/manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

NAME_TO_CODE = {
    "actinic_keratoses": "akiec",
    "basal_cell_carcinoma": "bcc",
    "benign_keratosis-like_lesions": "bkl",
    "dermatofibroma": "df",
    "melanoma": "mel",
    "melanocytic_Nevi": "nv",
    "vascular_lesions": "vasc",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/split"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    shards = sorted(args.parquet.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no .parquet files in {args.parquet}")

    rows = []
    for shard in shards:
        t = pq.read_table(shard, columns=["image_id", "lesion_id", "dx"])
        df = t.to_pandas()
        rows.append(df)
    import pandas as pd
    df = pd.concat(rows, ignore_index=True)
    df["code"] = df["dx"].map(NAME_TO_CODE)
    df = df.dropna(subset=["code"])

    g1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=args.seed)
    tr, tmp_idx = next(g1.split(df, groups=df["lesion_id"]))
    tmp_df = df.iloc[tmp_idx]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed)
    va, te = next(g2.split(tmp_df, groups=tmp_df["lesion_id"]))
    split = pd.Series(index=df.index, dtype=object)
    split.iloc[tr] = "train"
    split.iloc[tmp_df.index[va]] = "val"
    split.iloc[tmp_df.index[te]] = "test"
    df["split"] = split

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "manifest.csv", index=False)
    wanted = set(df["image_id"])
    by_id = df.set_index("image_id")

    for shard in shards:
        pqf = pq.ParquetFile(shard)
        for batch in pqf.iter_batches(batch_size=256, columns=["image_id", "image"]):
            for image_id, image in zip(batch.column("image_id").to_pylist(), batch.column("image").to_pylist()):
                if image_id not in wanted:
                    continue
                row = by_id.loc[image_id]
                dst = args.out / row["split"] / row["code"] / f"{image_id}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(image["bytes"])
    print("wrote", len(wanted), "images to", args.out)
    print(df.groupby(["split", "code"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
