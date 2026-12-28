import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_model_artifacts():
    meta = ROOT / "model" / "head.json"
    assert meta.exists()
    info = json.loads(meta.read_text())
    assert info["classes"] == ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    h = info["head"]
    assert len(h["mean"]) == 512 and len(h["scale"]) == 512
    assert len(h["coef"]) == 7 and all(len(row) == 512 for row in h["coef"])
    assert len(h["intercept"]) == 7
    assert 0.5 <= info["metrics"]["accuracy"] <= 0.85
