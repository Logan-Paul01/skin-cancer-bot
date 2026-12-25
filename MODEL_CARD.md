# Model card

## Model: skin-cancer-bot baseline
- Task: 7-class dermoscopic image classification (HAM10000: akiec, bcc, bkl, df, mel, nv, vasc) + optional binary malignant (mel+bcc) flag
- Architecture: frozen ImageNet ResNet18 features (512-d) + logistic-regression head
- Training data: 6,682 images; validation 1,466; test 1,429 (split by lesion_id, no leakage)
- Intended use: portfolio / educational demo inside a Telegram bot; research code
- Not intended for: clinical decisions, self-diagnosis, triage, insurance or any medical use

## Performance (test set)
| setup | accuracy | macro-F1 | melanoma recall | BCC recall |
|---|---|---|---|---|
| 7-class balanced | 0.666 | 0.519 | 0.449 | 0.712 |
| 7-class unweighted | 0.741 | 0.501 | 0.323 | 0.576 |
| binary malignant, balanced | 0.770 | (sens 0.779) | - | - |

## Limitations
- HAM10000 is mostly light-skinned patients from two countries (Austria, Australia); performance on darker skin is unknown and likely worse.
- Dataset is ~67% benign nevi; a melanoma miss rate of 32-45% is too high for anything clinical.
- Images are dermoscopic; a phone photo from a Telegram user is out-of-distribution, so real chat photos will be less accurate than the test numbers.
- No calibration, no TTA, no Grad-CAM yet.

## Planned next model
EfficientNet-B0 (or ConvNeXt-Tiny) fine-tuned on GPU with augmentation, temperature scaling, confidence floor below 0.6: no class guess, Grad-CAM in the reply.

## Data and licensing
HAM10000 via Kaggle (farjanakabirsamanta/skin-cancer-dataset) and HuggingFace (marmal88/skin_cancer). Dataset license: CC BY-NC-SA 4.0 per the original HAM10000 (see the ISIC archive). Code: MIT.
