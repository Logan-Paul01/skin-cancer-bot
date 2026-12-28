# skin-cancer-bot

A dermoscopic skin-lesion classifier (7 classes, HAM10000) that sends back a plain-language explanation over Telegram.

Send the bot a photo of a skin lesion -> the model returns its top-3 predictions with probabilities -> the explainer adds what the predicted condition is, how it usually looks and what people normally do next -> the user always gets a reminder that this is not a diagnosis and a doctor should see it.

**Not a medical device.** See [docs/DISCLAIMER.md](docs/DISCLAIMER.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Status

- First baseline trained 25 Dec 2026: frozen ResNet18 embeddings + logistic-regression head. Test set (1,429 images, lesion-level split): **66.6% accuracy / 0.519 macro-F1** (class-balanced), melanoma recall 44.9%. Details in [RESULTS.md](RESULTS.md).
- The baseline head is saved in the repo (`model/head.json`) and served by a Gradio web demo (`app.py`) and a static browser demo in `docs/`, live at https://logan-paul01.github.io/skin-cancer-bot/ . Rebuilt 28 Dec 2026 from fresh ResNet18 embeddings in GitHub Actions: 66.5% accuracy / 0.518 macro-F1 (original run 66.6% / 0.519; small solver-version difference).
- That is a starting point, not a shippable model. The GPU fine-tune (EfficientNet-B0) is the next step.
- Second dataset prepared: PAD-UFES-20 (2,298 smartphone photos, 6 classes) has a loader (`src/prepare_pad_ufes.py`) and label set (`src/labels_pad.py`). See [docs/DATASETS.md](docs/DATASETS.md); Fitzpatrick17k is noted there as fairness-evaluation data.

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

No Kaggle token? The same data is on Hugging Face (`marmal88/skin_cancer`, 5 parquet shards, 9,577 images); use `src/prepare_from_parquet.py`.

Second dataset: **PAD-UFES-20** (2,298 smartphone photos, 6 classes, patient-grouped folds) - `src/prepare_pad_ufes.py` and [docs/DATASETS.md](docs/DATASETS.md). Fitzpatrick17k is noted there as fairness data.

## How it works

```
photo -> preprocessing (resize/crop 224) -> EfficientNet-B0 (fine-tune) or ResNet18 features -> top-3 + probs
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

# A. from Kaggle folders: data/raw/Skin Cancer/ + data/raw/HAM10000_metadata.csv
python src/prepare_data.py --raw data/raw --out data/split

# A2. or from Hugging Face parquet shards in data/parquet/
python src/prepare_from_parquet.py --parquet data/parquet --out data/split

# B. fine-tune (GPU recommended; ~12 epochs)
python src/train.py --data data/split --epochs 12 --out checkpoints/best.pt

# C. baseline head on frozen ResNet18 embeddings (CPU, fast)
#    (see src/train_head.py; RESULTS.md has the numbers)

# D. test prediction on one image
python src/predict.py --model checkpoints/best.pt --image path/to/lesion.jpg

# E. web demo (Gradio, CPU)
python app.py            # http://localhost:7860  (needs requirements-ui.txt)

# F. run the Telegram bot
cp .env.example .env   # fill TELEGRAM_BOT_TOKEN, optionally OPENAI_API_KEY
export $(grep -v '^#' .env | xargs)
python src/bot.py
```

## Web demo

`app.py` is a small Gradio app: upload or take a photo of a skin lesion, get the top-3 classes with probabilities, plain-language info about the top class (from `src/explain.py`, no LLM), and a visible "not a diagnosis" disclaimer.

- Model files in the repo: `model/head.json` (StandardScaler + class-balanced logistic regression weights, classes, preprocessing, metrics; ~45 KB). The image features are computed at runtime with torchvision's ImageNet ResNet18 (fc removed), so the repo does not carry the 45 MB backbone.
- Run locally: `pip install -r requirements-ui.txt` then `python app.py` (listens on `$PORT`, default 7860). CPU only; batch size 1, no Gradio queue.
- Deploy on Render: `render.yaml` defines a free Python web service with build `pip install -r requirements-ui.txt` and start `python app.py`. The free tier has 512 MB RAM, which is tight for torch + Gradio; if it is killed on boot, move to a 1 GB plan or a free Hugging Face Space (Gradio SDK, use `requirements-ui.txt` and `app.py` as the entry point).
- Static browser-only demo in `docs/`, hosted on GitHub Pages at https://logan-paul01.github.io/skin-cancer-bot/ : runs the int8-quantized ResNet18 feature extractor in onnxruntime-web and the logistic head in JavaScript; no server, photo stays in the browser. Model artifacts (`model/head.json`, `docs/model/head.json`, `docs/model/resnet18_features_qdq.onnx`) are rebuilt by `src/build_web_model.py` (GitHub Actions workflow `build-web-model.yml`).

## Repo layout

```
src/
  labels.py        class codes, names, malignant flags (HAM10000, 7 classes)
  labels_pad.py    class codes, names, risk flags (PAD-UFES-20, 6 classes)
  prepare_data.py  HAM10000 metadata -> lesion-grouped train/val/test folders
  prepare_from_parquet.py  same, from Hugging Face parquet shards (no Kaggle token)
  prepare_pad_ufes.py  PAD-UFES-20 parquet shards -> 6-class split folders
  train.py         EfficientNet-B0 fine-tune with class weights + metrics
  train_head.py    baseline head on frozen features (writes model/head.json)
  build_web_model.py  rebuilds head.json + browser ONNX model end to end
  predict.py       single-image top-3 prediction
  explain.py       plain-language info per class + optional LLM rewrite
  bot.py           Telegram bot (python-telegram-bot, polling)
app.py             Gradio web demo (upload/webcam -> top-3 + explanation)
model/             head.json (baseline head served by app.py and the browser demo)
requirements-ui.txt  CPU torch/torchvision + gradio for the web demo
render.yaml        Render web service definition for app.py
tests/
  test_labels.py   class/name checks run in CI
  test_pad_labels.py  PAD-UFES-20 class checks
  test_model_artifacts.py  model files present and sane
docs/
  DISCLAIMER.md    medical / safety limits
  DATASETS.md      HAM10000, PAD-UFES-20, Fitzpatrick17k details and loaders
  index.html, app.js, model/  static browser demo (GitHub Pages source)
```

## Model

- Backbone: EfficientNet-B0 (torchvision), ImageNet weights, 224x224 (fine-tune script); current baseline uses frozen ResNet18 features + logistic regression.
- Loss: cross-entropy with inverse-frequency class weights
- Tracked: accuracy, macro-F1, per-class recall; select best by macro-F1

## Telegram bot

- `python-telegram-bot` v20+, polling mode, no webhook needed
- Photo -> resize -> predict -> explain -> reply with disclaimer
- Needs `TELEGRAM_BOT_TOKEN` from @BotFather. Do not commit tokens.
- `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL` / `OPENAI_MODEL`) turns on the LLM rewrite; without it the bot uses the built-in static descriptions.

## Roadmap
- [ ] GPU fine-tune and publish the new metrics (replace the baseline)
- [ ] Grad-CAM heatmap in the reply (show what the model looked at)
- [ ] image quality checks (not a dermoscopic photo -> tell the user)
- [x] simple web demo (Gradio `app.py` + `render.yaml`)
- [ ] managed public hosting of the Gradio app (Render signup blocked on GitHub login; the static browser demo is live on GitHub Pages)
- [ ] calibration (temperature scaling) and a confidence floor: below 0.6 show no class guess
