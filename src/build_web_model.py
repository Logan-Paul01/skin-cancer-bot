"""Build the web demo artifacts end to end.

Reads the 5 HAM10000 parquet shards (marmal88/skin_cancer, ~2.6 GB), makes the
same lesion-grouped 70/15/15 split as src/prepare_from_parquet.py, computes
frozen ResNet18 (ImageNet) 512-d embeddings, fits the class-balanced logistic
head (C=0.05), writes model/head.json (also copied to docs/model/head.json for
the static browser demo) and exports + int8-QDQ-quantizes the ResNet18 feature
extractor to docs/model/resnet18_features_qdq.onnx for onnxruntime-web.

Usage:
    python src/build_web_model.py --download          # fetches shards into data/parquet
    python src/build_web_model.py --parquet data/parquet

Needs: torch, torchvision (CPU is fine, ~10-15 min on 2 cores), pandas, pyarrow,
scikit-learn, numpy, Pillow, onnx, onnxruntime.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from explain import FACTS  # noqa: E402
from labels import NAMES, risk_label  # noqa: E402

BASE = "https://huggingface.co/datasets/marmal88/skin_cancer/resolve/main/data/"
SHARDS = [
    "train-00000-of-00005-7eed077f2f8e6d15.parquet",
    "train-00001-of-00005-50ba64fd20294ba8.parquet",
    "train-00002-of-00005-36c02a25cbdd5481.parquet",
    "train-00003-of-00005-27da80cf1cb2598d.parquet",
    "train-00004-of-00005-264fb0c337457a9b.parquet",
]

NAME_TO_CODE = {
    "actinic_keratoses": "akiec",
    "basal_cell_carcinoma": "bcc",
    "benign_keratosis-like_lesions": "bkl",
    "dermatofibroma": "df",
    "melanoma": "mel",
    "melanocytic_Nevi": "nv",
    "vascular_lesions": "vasc",
}


def download_shards(parquet_dir: Path) -> list[Path]:
    parquet_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for name in SHARDS:
        p = parquet_dir / name
        if not p.exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(BASE + name, p)
        out.append(p)
    return out


def build_manifest(shards: list[Path], seed: int = 42) -> pd.DataFrame:
    from sklearn.model_selection import GroupShuffleSplit

    frames = []
    for shard in shards:
        t = pq.read_table(shard, columns=["image_id", "lesion_id", "dx"])
        frames.append(t.to_pandas())
    df = pd.concat(frames, ignore_index=True)
    df["code"] = df["dx"].map(NAME_TO_CODE)
    df = df.dropna(subset=["code"]).reset_index(drop=True)
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr, tmp_idx = next(g1.split(df, groups=df["lesion_id"]))
    tmp_df = df.iloc[tmp_idx]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    va, te = next(g2.split(tmp_df, groups=tmp_df["lesion_id"]))
    split = pd.Series(index=df.index, dtype=object)
    split.iloc[tr] = "train"
    split.iloc[tmp_df.index[va]] = "val"
    split.iloc[tmp_df.index[te]] = "test"
    df["split"] = split
    return df


def compute_embeddings(shards, manifest, cache: Path, calib_n: int = 96):
    """Frozen ResNet18 avgpool features, aligned with manifest row order + calibration tensors."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        print("loaded embedding cache", cache, flush=True)
        return z["emb"], z["calib"]

    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import models, transforms

    torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 1)))
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.eval()
    tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    idx = {k: i for i, k in enumerate(manifest["image_id"])}
    X = np.zeros((len(manifest), 512), dtype=np.float32)
    seen = np.zeros(len(manifest), dtype=bool)
    train_ids = manifest.loc[manifest["split"] == "train", "image_id"]
    stride = max(1, len(train_ids) // calib_n)
    calib_ids = set(train_ids.iloc[::stride].head(calib_n))
    calib = []
    done = 0
    with torch.no_grad():
        for shard in shards:
            p = pq.ParquetFile(shard)
            for batch in p.iter_batches(batch_size=64, columns=["image_id", "image"]):
                d = batch.to_pydict()
                xs, rows, cals = [], [], []
                for iid, img in zip(d["image_id"], d["image"]):
                    if iid not in idx:
                        continue
                    im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
                    t = tf(im)
                    xs.append(t)
                    rows.append(idx[iid])
                    if iid in calib_ids:
                        cals.append(t.numpy())
                if not xs:
                    continue
                f = net(torch.stack(xs)).numpy().astype(np.float32)
                X[rows] = f
                seen[rows] = True
                calib.extend(cals)
                done += len(rows)
                print(f"embedded {done}/{len(manifest)}", flush=True)
    if not seen.all():
        raise SystemExit(f"missing embeddings for {int((~seen).sum())} manifest rows")
    calib_arr = np.stack(calib[:calib_n]) if calib else np.zeros((0, 3, 224, 224), dtype=np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, emb=X, calib=calib_arr)
    return X, calib_arr


def train_head(X, manifest, C=0.05):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = manifest["code"].values
    tr = (manifest["split"] == "train").values
    te = (manifest["split"] == "test").values
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=C))
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    acc = float(accuracy_score(y[te], pred))
    macro = float(f1_score(y[te], pred, average="macro"))
    recall = recall_score(y[te], pred, labels=list(model.classes_), average=None)
    sc = model.named_steps["standardscaler"]
    lr = model.named_steps["logisticregression"]
    classes = list(lr.classes_)
    meta = {
        "model": "skin-cancer-bot baseline: frozen ResNet18 (ImageNet) 512-d features + class-balanced logistic regression",
        "features": "512-d avgpool output of torchvision resnet18 IMAGENET1K_V1 (fc removed)",
        "preprocess": {
            "resize": [256, 256],
            "center_crop": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "classes": classes,
        "names": {c: NAMES[c] for c in classes},
        "risk": {c: risk_label(c) for c in classes},
        "head": {
            "type": f"StandardScaler + LogisticRegression (class_weight=balanced, C={C}, max_iter=2000)",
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
            "per_class_recall": {c: round(float(r), 3) for c, r in zip(classes, recall)},
        },
        "facts": {c: FACTS[c] for c in classes},
        "note": "Educational demo, NOT a diagnosis. model/head.json is the source of truth; docs/model/head.json is the copy served to the browser demo.",
    }
    print(f"test accuracy {acc:.4f} macro-F1 {macro:.4f}", flush=True)
    return model, meta


def export_and_quantize(out_onnx: Path, calib):
    """Export the ResNet18 feature extractor (512-d avgpool, fc removed) to ONNX and
    int8-QDQ quantize it with 96 calibration images (onnxruntime-web has no ConvInteger)."""
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from torchvision import models

    out_dir = out_onnx.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = out_dir / "resnet18_features_fp32.onnx"
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.eval()
    torch.onnx.export(
        net, (torch.randn(1, 3, 224, 224),), str(fp32),
        input_names=["pixel_values"], output_names=["features"], opset_version=13, do_constant_folding=True,
    )

    class Reader(CalibrationDataReader):
        def __init__(self, tensors):
            self.it = iter([{"pixel_values": t} for t in tensors])

        def get_next(self):
            return next(self.it, None)

    calib_batch = [np.asarray(c, dtype=np.float32)[None, ...] for c in calib]
    quantize_static(
        str(fp32), str(out_onnx), Reader(calib_batch),
        quant_format=QuantFormat.QDQ, per_channel=True, reduce_range=False,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
    )
    fp32.unlink(missing_ok=True)
    print("wrote", out_onnx, out_onnx.stat().st_size, "bytes", flush=True)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    f = sess.run(None, {"pixel_values": calib_batch[0]})[0]
    print("quantized model smoke test: features shape", f.shape, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=ROOT / "data" / "parquet")
    ap.add_argument("--download", action="store_true", help="download the 5 HAM10000 parquet shards if missing")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "parquet" / "resnet18_emb_cache.npz")
    ap.add_argument("--out-dir", type=Path, default=ROOT)
    ap.add_argument("--no-onnx", action="store_true")
    args = ap.parse_args()

    if args.download:
        shards = download_shards(args.parquet)
    else:
        shards = sorted(args.parquet.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet shards in {args.parquet} (use --download)")

    manifest = build_manifest(shards)
    print("manifest", len(manifest), manifest.groupby(["split", "code"]).size().unstack(fill_value=0).to_dict(), flush=True)
    X, calib = compute_embeddings(shards, manifest, args.cache)
    model, meta = train_head(X, manifest)

    out_dir: Path = args.out_dir
    (out_dir / "model").mkdir(parents=True, exist_ok=True)
    head_json = json.dumps(meta, separators=(",", ":"))
    (out_dir / "model" / "head.json").write_text(head_json)
    (out_dir / "docs" / "model").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs" / "model" / "head.json").write_text(head_json)
    print("wrote model/head.json and docs/model/head.json", flush=True)

    if not args.no_onnx:
        if len(calib) == 0:
            raise SystemExit("no calibration tensors available for ONNX quantization")
        export_and_quantize(out_dir / "docs" / "model" / "resnet18_features_qdq.onnx", calib)


if __name__ == "__main__":
    main()
