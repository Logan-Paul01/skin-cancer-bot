# Disclaimer

This project is an academic / portfolio machine-learning project. It is **not** a medical device and its output is **not** a diagnosis, medical advice or a treatment plan.

- A model trained on HAM10000 (10,015 dermoscopic images, 7 classes) cannot see the whole picture: patient history, the rest of the skin, dermoscopic detail, biopsy.
- The dataset is heavily skewed towards benign nevi; melanoma and basal cell carcinoma are the classes that matter most and are the easiest to miss.
- If a lesion is new, changing, bleeding, asymmetrical, or the person is worried, they should see a doctor or dermatologist - not rely on a bot.
- The bot must always show the confidence and top-3, never a single certain answer, and never tell someone they are fine.
- The LLM, when enabled, is only allowed to reword the static class facts; it must not add facts, doses, treatments or personal advice.
