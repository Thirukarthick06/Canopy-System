# Unknown Species Detection Module

Current implementation · [training/discover.py](../training/discover.py) · [Final documentation](../docs/README.md)

### Archived planning notes


> **Novelty scoring, clustering, and detection of unknown species**

---

## Purpose

This module identifies organisms in field recordings (audio or image) that do not match any known reference in the training database. It computes novelty scores, clusters unknown observations, and flags potential new or rare species for expert review.

## Responsible Team Member

**Varun**

## Expected Contents

```
unknown/
├── dataset/
│   ├── raw/          # Reference & field observation data — gitignored
│   ├── processed/    # Processed embeddings & features — gitignored
│   └── metadata/     # Reference labels, field metadata — tracked
├── notebooks/        # Exploratory analysis, EDA, experiments
├── src/
│   ├── preprocessing/  # Data preparation & normalization
│   ├── embeddings/     # Feature extraction for known/unknown comparison
│   ├── clustering/     # Clustering algorithms for unknown grouping
│   ├── detection/      # Novelty scoring & anomaly detection
│   └── evaluation/     # Precision, recall, F1 for unknown detection
├── models/           # Trained model artifacts — gitignored
└── outputs/          # Training logs, predictions — gitignored
```

## Model Output Contract

Each unknown detection inference returns:

- **Novelty scores** — Confidence that the observation is unknown/novel
- **Cluster IDs** — Assigned cluster for grouping similar unknowns
- **Anomaly information** — Details about why the observation is flagged as anomalous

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
