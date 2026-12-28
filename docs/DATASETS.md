# Datasets

The model in this repo is trained on **HAM10000** (7 classes, dermoscopic images). A second dataset, **PAD-UFES-20** (6 classes, smartphone photos), is prepared as a separate training set with its own loader and label set. **Fitzpatrick17k** is noted as fairness-evaluation data, not used for training yet.

## 1. HAM10000 (primary training data, 7 classes)

- **Content:** 9,577 usable images (the Kaggle release lists 10,015 rows), 7 lesion classes, two countries (Austria, Australia), dermoscopic photos.
- **Where we get it:** Hugging Face `marmal88/skin_cancer`, 5 parquet shards (`data/train-0000x-of-00005.parquet`, ~2.6 GB total). No Kaggle token needed. Kaggle copy: `farjanakabirsamanta/skin-cancer-dataset`.
- **Parquet columns:** `image` (bytes + path), `image_id`, `lesion_id`, `dx`, `dx_type`, `age`, `sex`, `localization`.
- **Loader:** `src/prepare_from_parquet.py` maps `dx` to the 7 codes, splits by `lesion_id` (70/15/15), writes JPEGs and `manifest.csv`.
- **Manifest splits:** `data/ham10000_manifest.csv` has `image_id, lesion_id, dx, code, split` with 6,682 train / 1,466 val / 1,429 test rows, grouped by `lesion_id` so the same lesion never appears in two splits.

| code | class | risk | test images |
|---|---|---|---|
| akiec | Actinic keratosis / Bowen's disease | pre-cancerous | 55 |
| bcc | Basal cell carcinoma | malignant | 59 |
| bkl | Benign keratosis-like lesion | benign | 172 |
| df | Dermatofibroma | benign | 18 |
| mel | Melanoma | malignant | 158 |
| nv | Melanocytic nevus (mole) | benign | 945 |
| vasc | Vascular lesion | benign | 22 |

- **Baseline reproduced 28 Dec 2026:** frozen ImageNet ResNet18 embeddings (512-d) + class-balanced logistic regression (`C=0.05`): **66.6% accuracy / 0.519 macro-F1** on the 1,429 test images, melanoma recall 44.9%, BCC recall 71.2%. Head saved at `model/head.json`.
- **Limitations:** mostly light-skinned patients; ~67% nevi; dermoscopic images (phone photos are out of distribution); label noise in HAM10000 is documented.
- **License:** images CC BY-NC-SA 4.0 (per original HAM10000/ISIC terms); repo code MIT.

## 2. PAD-UFES-20 (second training dataset, 6 classes)

- **Content:** 2,298 smartphone photographs of skin lesions from 1,373 patients in Brazil (2018-2019, Federal University of Espirito Santo), with typed clinical metadata: age, sex, Fitzpatrick skin type, body region, lesion diameter, symptoms (itch, grew, hurt, changed, bleed, elevation), risk factors, ancestry. Every cancer diagnosis is biopsy-proven; 1,342 of 2,298 images are biopsy-confirmed.
- **Where:** Hugging Face `Layered-Labs/PAD-UFES-20`, 8 parquet shards (`data/train-0000x-of-00008.parquet`, ~3.6 GB total, each shard under 500 MB). Original release: Mendeley Data `zr7vgbcyr2/1` (Pacheco et al., *Data in Brief* 2020).
- **Split:** the release ships a patient-grouped, diagnosis-stratified 5-fold split (`fold`, 0-4). `src/prepare_pad_ufes.py` maps **fold 0 -> test, fold 1 -> val, folds 2-4 -> train** (no patient in two splits). 460 images are in fold 0.
- **Parquet columns** (verified on shard 0, 288 rows): `image` (bytes), `img_id`, `patient_id`, `lesion_id`, `lesion_uid`, `diagnostic`, `diagnostic_name`, `malignant`, `biopsed`, `fitzpatrick`, `age`, `gender`, `region`, `diameter_1`, `diameter_2`, `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`, `smoke`, `drink`, `pesticide`, `skin_cancer_history`, `cancer_history`, `has_piped_water`, `has_sewage_system`, `background_father`, `background_mother`, `fold`, `split`.
- **Why a separate head:** PAD-UFES-20 uses a different 6-class taxonomy (no dermatofibroma, no vascular lesion, no "bkl"; ACK and SEK are separate) and phone photos instead of dermoscopy, so it needs its own 6-class model. Labels live in `src/labels_pad.py`; do not reuse the 7-class HAM head.

| code | diagnostic | class | risk | images (all folds) |
|---|---|---|---|---|
| bcc | BCC | Basal cell carcinoma | malignant | 845 |
| scc | SCC | Squamous cell carcinoma (incl. Bowen's disease) | malignant | 192 |
| mel | MEL | Melanoma | malignant | 52 |
| ack | ACK | Actinic keratosis | pre-cancerous | 730 |
| sek | SEK | Seborrheic keratosis | benign | 235 |
| nev | NEV | Melanocytic nevus | benign | 244 |

(Counts from the dataset card; shard 0 alone: BCC 113, ACK 92, SEK 27, NEV 26, SCC 23, MEL 7.)

Usage:

```bash
# download the 8 shards into data/pad_ufes/ (huggingface-cli or curl the resolve URLs)
python src/prepare_pad_ufes.py --parquet data/pad_ufes --out data/pad_split
```

Prints split-by-class counts, writes `data/pad_split/manifest.csv` (keeping `patient_id`, `lesion_uid`, `malignant`, `biopsed`, `fitzpatrick`, `fold`) and `data/pad_split/{train,val,test}/{code}/<img_id>.png`. A baseline head on the same ResNet18 features can be trained with `src/train_head.py` pointed at that manifest; intended as a separate model, not mixed with HAM10000.

- **Caveats:**
  - Skin tone is skewed: of 1,494 images with a recorded Fitzpatrick type, 1,421 are types 1-3, 10 are type V and 1 is type VI; none of the 52 melanomas is type V/VI. Do not use it to claim dark-skin performance.
  - Fitzpatrick/metadata is missing for 804 images (447 ACK, 188 SEK, 169 NEV, none biopsied), so a model trained with metadata can learn that shortcut.
  - `lesion_id` alone is not unique (250 IDs repeat across patients); group by `lesion_uid`.
  - Heavy class imbalance: 845 BCC vs 52 melanoma.
- **License:** CC BY 4.0 (original and this repackaging).

## 3. Fitzpatrick17k (fairness evaluation, not training yet)

- **Content:** 16,577 clinical dermatology images from two online atlases (DermaAmin 12,672; Atlas Dermatologico 3,905), 114 skin conditions (each 53-653 images), each labeled with Fitzpatrick skin type 1-6 (565 not determined). Includes 3-way (malignant / benign / non-neoplastic) and 9-way groupings; a leakage-free "Fitzpatrick17k-C" split exists in the Hugging Face mirror `Layered-Labs/Fitzpatrick17k`.
- **Where:** `github.com/mattgroh/fitzpatrick17k` (paper: Groh et al., CVPR 2021 Workshop, "Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology With the Fitzpatrick 17k Dataset").
- **Planned use:** subgroup fairness audit (accuracy and melanoma/BCC recall by Fitzpatrick type), and possibly supplementary training after mapping its conditions onto the 7 HAM classes. It is not used in the current model.
- **Caveats:** labels come from atlases rather than pathology reports, there are image-quality problems, and it is clinical/atlas photography rather than dermoscopy.
- **License:** CC BY-NC-SA 3.0.
