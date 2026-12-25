from src.labels import CLASSES, MALIGNANT, NAMES, risk_label


def test_seven_classes():
    assert len(CLASSES) == 7
    assert set(CLASSES) == {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


def test_names_and_risk():
    for code in CLASSES:
        assert code in NAMES
        assert risk_label(code) in {"benign", "pre-cancerous", "malignant"}
    assert MALIGNANT == frozenset({"bcc", "mel"})
    assert risk_label("mel") == "malignant"
    assert risk_label("akiec") == "pre-cancerous"
    assert risk_label("nv") == "benign"
