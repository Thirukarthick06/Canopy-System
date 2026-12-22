# Image Module

Current implementation · [backend/image/speciesnet_inference.py](../backend/image/speciesnet_inference.py) · [Final documentation](../docs/README.md)

### Archived planning notes


> **Species classification from field-captured images**

---

## Purpose

This module processes field-captured images (plants, animals, insects, fungi) to classify and identify species present in the image.

## Responsible Team Member

**Hema**

## Expected Contents

```
image/
├── dataset/
│   ├── raw/          # Original image files (JPG, PNG, TIFF, WEBP) — gitignored
│   ├── processed/    # Preprocessed images (resized, augmented) — gitignored
│   └── metadata/     # Image metadata (EXIF, labels, geolocation) — tracked
├── notebooks/        # Exploratory analysis, EDA, experiments
├── src/
│   ├── preprocessing/  # Image loading, resizing, augmentation
│   ├── training/       # Model training scripts
│   ├── inference/      # Inference pipeline for species prediction
│   └── evaluation/     # Accuracy, precision, recall metrics
├── models/           # Trained model artifacts — gitignored
└── outputs/          # Training logs, predictions — gitignored
```

## Model Output Contract

Each image model inference returns:

- **Species predictions** — Top-K predicted species labels
- **Confidence scores** — Probability for each prediction
- **256-dimensional embeddings** — Image embedding vector for downstream fusion
- **Image metadata** — Resolution, capture conditions, geolocation

## Current Status

**Phase 1 — Repository Setup**

- [x] Directory structure created
- [x] README documentation
- [x] Interface specification defined (see `shared/interfaces/`)
- [ ] Dataset preparation
- [ ] Model architecture design
- [ ] Training pipeline implementation

---

*Questions or issues? See the [main README](../README.md) for project overview.*
