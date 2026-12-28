"""Class codes and names for the 6 PAD-UFES-20 skin lesion classes.

PAD-UFES-20 uses a different label set from HAM10000 (see src/labels.py), so it
needs its own model head: do not reuse the 7-class HAM10000 head here.
"""

PAD_CLASSES = ("bcc", "scc", "mel", "ack", "sek", "nev")

PAD_NAMES = {
    "bcc": "Basal cell carcinoma",
    "scc": "Squamous cell carcinoma",
    "mel": "Melanoma",
    "ack": "Actinic keratosis",
    "sek": "Seborrheic keratosis",
    "nev": "Melanocytic nevus (mole)",
}

PAD_MALIGNANT = frozenset({"bcc", "scc", "mel"})
PAD_PRECANCEROUS = frozenset({"ack"})


def pad_risk_label(code: str) -> str:
    if code in PAD_MALIGNANT:
        return "malignant"
    if code in PAD_PRECANCEROUS:
        return "pre-cancerous"
    return "benign"
