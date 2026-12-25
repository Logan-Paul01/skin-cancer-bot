"""Class codes and names for the 7 HAM10000 skin lesion classes."""

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")

NAMES = {
    "akiec": "Actinic keratosis / Bowen's disease",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus (mole)",
    "vasc": "Vascular lesion",
}

MALIGNANT = frozenset({"bcc", "mel"})
PRECANCEROUS = frozenset({"akiec"})


def risk_label(code: str) -> str:
    if code in MALIGNANT:
        return "malignant"
    if code in PRECANCEROUS:
        return "pre-cancerous"
    return "benign"
