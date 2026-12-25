"""Plain-language info for each class, optionally rewritten by an LLM (facts stay static).

The LLM only rewrites wording; it must not add facts, advice or treatments.
"""

from __future__ import annotations

import os
from labels import NAMES, risk_label

FACTS = {
    "akiec": {
        "what": "Actinic keratosis is a rough, scaly patch on sun-exposed skin. It is a pre-cancerous change; some of them can turn into squamous cell carcinoma if left untreated.",
        "how": "Long-term sun (UV) exposure, fairer skin, older age and a weakened immune system make them more likely.",
        "next": "A doctor usually examines it and may treat it with creams, freezing or other options, or just monitor it.",
    },
    "bcc": {
        "what": "Basal cell carcinoma is the most common type of skin cancer. It grows slowly and usually does not spread to other organs, but it can damage nearby skin if ignored.",
        "how": "Mostly long-term UV exposure (sun, sunbeds), light skin, older age or a history of sunburns.",
        "next": "See a dermatologist. It is usually removed with a minor procedure or treated with prescription creams.",
    },
    "bkl": {
        "what": "Benign keratosis-like lesions include solar lentigines, seborrheic keratoses and lichen-planus-like lesions. They are non-cancerous growths or pigment spots.",
        "how": "They often appear with age and sun exposure and are harmless.",
        "next": "Usually nothing to do. See a doctor if it changes, bleeds, itches or looks different from your other moles.",
    },
    "df": {
        "what": "Dermatofibroma is a harmless, firm bump in the skin, often on the legs or arms.",
        "how": "Often follows a minor injury like an insect bite or a cut; more common in adults.",
        "next": "Usually left alone. It can be removed if it bothers you.",
    },
    "mel": {
        "what": "Melanoma is a cancer of the pigment cells (melanocytes). It is the most serious type of skin cancer because it can spread if not caught early, but early treatment is very effective.",
        "how": "Sun exposure and sunburns, many moles or unusual moles, light skin, family history.",
        "next": "See a dermatologist promptly for a proper skin examination. Early melanomas are usually removed surgically.",
    },
    "nv": {
        "what": "A melanocytic nevus is a common mole, a benign collection of pigment cells.",
        "how": "Genetics and sun exposure; most people have some.",
        "next": "Nothing needed unless it changes in shape, colour or size, bleeds or itches; then see a doctor.",
    },
    "vasc": {
        "what": "Vascular lesions are benign growths from blood vessels, such as angiomas, angiokeratomas or pyogenic granulomas.",
        "how": "Often present from birth or appear with age or after minor injury.",
        "next": "Usually harmless; see a doctor if it bleeds or changes quickly.",
    },
}

SYSTEM = (
    "You are a clear, careful medical information writer. Reword the given facts about one skin condition for a lay reader in 4-6 short lines. "
    "Do not diagnose, do not add facts, numbers, medicine names or treatments that are not in the facts, and never say the person is fine. "
    "End with one line: this is general information, not a diagnosis - see a doctor about any real skin concern."
)


def static_info(code: str) -> str:
    f = FACTS.get(code)
    if not f:
        return "No information available for this class."
    return (
        f"{NAMES[code]} ({risk_label(code)})\n"
        f"What it is: {f['what']}\n"
        f"How it happens: {f['how']}\n"
        f"What to do: {f['next']}"
    )


def explain(code: str) -> str:
    """Static info, rewritten by the LLM when OPENAI_API_KEY is set."""
    base = static_info(code)
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return base
    try:
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        r = client.chat.completions.create(
            model=model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": base},
            ],
        )
        text = (r.choices[0].message.content or "").strip()
        return text or base
    except Exception:
        return base
