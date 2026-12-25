# Results (first baseline, 25 Dec 2026)

Method: frozen ImageNet ResNet18 embeddings (512-d, 224 px center crop) for all 9,577 HAM10000 images, splits by lesion_id (6,682 train / 1,466 val / 1,429 test), then a logistic-regression head. No fine-tuning yet.

## 7-class, class-balanced head (C=0.05)
- Accuracy 66.6%, macro-F1 0.519 on test (1,429 images)
- Per-class recall: akiec 0.491, bcc 0.712, bkl 0.512, df 0.556, mel 0.449, nv 0.737, vasc 0.773
- Melanoma recall 44.9%, BCC recall 71.2%

## 7-class, unweighted head (C=0.01)
- Accuracy 74.1%, macro-F1 0.501
- Per-class recall: akiec 0.364, bcc 0.576, bkl 0.442, df 0.111, mel 0.323, nv 0.916, vasc 0.455

## Binary malignant (mel+bcc) vs rest, balanced head
- Accuracy 77.0%, sensitivity 77.9%, precision 37.6% for malignant

## Reading
- A frozen ResNet18 head is a baseline, not the model we want to ship. It hits 74% accuracy mostly by leaning on nv (67% of data); melanoma recall at 32-45% is far too low to be useful.
- Next: fine-tune EfficientNet-B0 / ConvNeXt on the same lesion-level split with augmentation, then temperature scaling and a confidence floor. Needs a GPU run (Colab / Kaggle GPU), not a 2-core CPU box.
- Not a medical device. See docs/DISCLAIMER.md.
