from src.labels_pad import PAD_CLASSES, PAD_MALIGNANT, PAD_NAMES, pad_risk_label


def test_six_pad_classes():
    assert len(PAD_CLASSES) == 6
    assert set(PAD_CLASSES) == {"bcc", "scc", "mel", "ack", "sek", "nev"}


def test_pad_names_and_risk():
    for code in PAD_CLASSES:
        assert code in PAD_NAMES
        assert pad_risk_label(code) in {"benign", "pre-cancerous", "malignant"}
    assert PAD_MALIGNANT == frozenset({"bcc", "scc", "mel"})
    assert pad_risk_label("mel") == "malignant"
    assert pad_risk_label("ack") == "pre-cancerous"
    assert pad_risk_label("nev") == "benign"
