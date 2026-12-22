# Audio Module

Current implementation · [backend/audio/perch_inference.py](../backend/audio/perch_inference.py) · [Final documentation](../docs/README.md)

### Archived planning notes


> **Species identification from environmental audio recordings**

---

## Purpose

This module processes environmental audio recordings (bird calls, insect sounds, mammal vocalizations, amphibian calls) to identify and classify species present in the recording.

## Responsible Team Member

**Thiru**

## Expected Contents

```
audio/
├── dataset/
│   ├── raw/          # Original audio files (WAV, MP3, FLAC, OGG) — gitignored
│   ├── processed/    # Preprocessed audio (spectrograms, embeddings) — gitignored
│   └── metadata/     # Recording metadata (CSV, JSON) — tracked
├── notebooks/        # Exploratory analysis, EDA, experiments
├── src/
│   ├── preprocessing/  # Audio loading, filtering, augmentation
│   ├── training/       # Model training scripts
│   ├── inference/      # Inference pipeline for species prediction
│   └── evaluation/     # Accuracy, precision, recall metrics
├── models/           # Trained model artifacts — gitignored
└── outputs/          # Training logs, predictions — gitignored
```

## Model Output Contract

Each audio model inference returns:

- **Species predictions** — Top-K predicted species labels
- **Confidence scores** — Probability for each prediction
- **256-dimensional embeddings** — Audio embedding vector for downstream fusion
- **Recording metadata** — Duration, sample rate, recording conditions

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
