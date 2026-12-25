# skin-cancer-bot

A dermoscopic skin-lesion classifier (7 classes, HAM10000) that sends back a plain-language explanation over Telegram.

Send the bot a photo of a skin lesion -> the model returns its top-3 predictions with probabilities -> the explainer adds what the predicted condition is, how it usually looks and what people normally do next -> the user always gets a reminder that this is not a diagnosis and a doctor should see it.

**Not a medical device.** See [docs/DISCLAIMER.md](docs/DISCLAIMER.md).

## Dataset

Kaggle: [Skin Cancer Dataset (farjanakabirsamanta)](https://www.kaggle.com/datasets/farjanakabirsamanta/skin-cancer-dataset) - 10,015 dermoscopic images, 7 classes (HAM10000):

| code | class | type |
|---|---|---|
| akiec | Actinic keratosis / Bowen's disease | pre-cancerous |
| bcc | Basal cell carcinoma | malignant |
| bkl | Benign keratosis-like lesions | benign |
| df | Dermatofibroma | benign |
| mel | Melanoma | malignant |
| nv | Melanocytic nevus | benign |
| vasc | Vascular lesion | benign |

Class counts are very uneven (nv is about 67%), so the training script uses class weights and reports macro-F1 and per-class recall, not just accuracy.

## How it works

```
photo -> preprocessing (resize/crop 224) -> EfficientNet-B0 fine-tune -> top-3 + probs
                                                         |
                                                         v
                          class facts (static) + optional LLM rewrite (OpenAI-compatible)
                                                         |
                                                         v
                                               Telegram reply + disclaimer
```

Splits are made by `lesion_id`, not by image, so multiple photos of the same lesion never sit in both train and test (no leakage).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download the dataset from Kaggle into data/raw/ (needs a Kaggle account & API token)
#    data/raw/Skin Cancer/  and  data/raw/HAM10000_metadata.csv

# 2. Build train/val/test folders split by lesion_id
python src/prepare_data.py --raw data/raw --out data/split

# 3. Train
python src/train.py --data data/split --epochs 12 --out checkpoints/best.pt

# 4. Test prediction on one image
python src/predict.py --model checkpoints/best.pt --image path/to/lesion.jpg

# 5. Run the Telegram bot
cp .env.example .env   # fill TELEGRAM_BOT_TOKEN, optionally OPENAI_API_KEY
export $(grep -v '^#' .env | xargs)
python src/bot.py
```

## Repo layout

```
src/
  labels.py        class codes, names, malignant flags
  prepare_data.py  HAM10000 metadata -> lesion-grouped train/val/test folders
  train.py         EfficientNet-B0 fine-tune with class weights + metrics
  predict.py       single-image top-3 prediction
  explain.py       plain-language info per class + optional LLM rewrite
  bot.py           Telegram bot (python-telegram-bot, polling)
docs/
  DISCLAIMER.md    medical / safety limits
```

## Model

- Backbone: EfficientNet-B0 (torchvision), ImageNet weights, 224x224
- Loss: cross-entropy with inverse-frequency class weights
- Tracked: accuracy, macro-F1, per-class recall; select best by macro-F1
- Expected on HAM10000 with a clean lesion-level split: accuracy in the 75-88% range is common but nv dominates; always read per-class recall for mel/bcc.

## Telegram bot

- `python-telegram-bot` v20+, polling mode, no webhook needed
- Photo -> resize -> predict -> explain -> reply with disclaimer
- Needs `TELEGRAM_BOT_TOKEN` from @BotFather. Do not commit tokens.
- `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL` / `OPENAI_MODEL`) turns on the LLM rewrite; without it the bot uses the built-in static descriptions.

## Roadmap
- [ ] train and save `checkpoints/best.pt`, publish metrics
- [ ] Grad-CAM heatmap in the reply (show what the model looked at)
- [ ] image quality checks (not a dermoscopic photo -> tell the user)
- [ ] deploy (Hugging Face Space / Fly.io / Railway) with a health check
- [ ] calibration (temperature scaling) and a confidence floor: below 0.6 show no class guess
