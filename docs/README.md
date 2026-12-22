# Canopy documentation

Start with the [demo](../DEMO_GUIDE.md), [final findings](../results/FINAL_HACKATHON_REPORT.md), [recognition evaluation](../results/FINAL_CORE_ML_REPORT.md) and [Ghost Population methodology](../results/GHOST_POPULATION_REPORT.md).

## Assets and reproducibility

- Run `setup.ps1` for the tested environment. It uses scripts/lab.txt with scripts/locked.txt. The root requirements.txt is from the original proposal.
- For the full demo, copy models/audio/custom, models/image/custom and both corresponding discovery directories from the team's trusted final deliverables ZIP into models. Only load trusted model binaries. The ZIP excludes foundation weights and raw datasets.
- Upload your own recordings and images for inference. Gallery media and local examples require the original paths in the [audio](../results/phase_2b/audio.json) and [image](../results/phase_2b/image.json) manifests. Local personal diagnostics are excluded. Verify hashes before reuse and follow individual licences. See the [dataset report](../results/PHASE_2B_3A_REPORT.md).
- Ghost views use committed results. To regenerate them, place the six original CSVs in data/ghost_population/raw. Keep reference_occupancy.csv limited to CAL sites. Rebuilding overwrites generated tables.
- Adaption Adaptive Data produced [review examples](../results/final/adaption_review.csv). The service reads six reviewed notes offline. The optional online utility is separate and can consume credits. Never commit a credential or share a browser profile.

## Run checks

From the repository root after setup, with the appropriate local data and models in place, run these PowerShell commands.

```powershell
. ./scripts/env.ps1
& $python -m training.core_check
& $python -m backend.ghost.occupancy
& $python -m backend.ghost.plan
& $python -m backend.ghost.check
& $python -m training.smoke --api-only
```

The smoke server uses port 8021. Full browser checks use `training.smoke --browser` and require Chrome, playwright-core in .cache/node_modules, local gallery media and the sample fixtures listed in the root README.

## API

With the app running, open /docs on the same host for schemas. POST multipart uploads to /api/predict/audio or /api/predict/image. GET /api/discovery/clusters?kind=audio and /api/discovery/observations?kind=image for precomputed queues. POST /api/evidence/correlate for verified observations. Survey endpoints under /api/ghost include summary, occupancy, trends, priorities, verification-plan and data-quality.

## Archived documentation plan
# Documentation

> **System architecture, dataset documentation, and setup guides**

---

## Purpose

This directory contains all project documentation, organized by topic.

## Contents

```
docs/
├── architecture/       # System architecture diagrams & design docs
├── datasets/           # Dataset descriptions, sources, and usage guides
└── setup/              # Local setup, environment configuration, and troubleshooting
```

## Key Documents

- **Architecture:** High-level system design, module interactions, data flow diagrams.
- **Datasets:** Information about data sources, collection methods, licensing, and access instructions.
- **Setup:** Step-by-step guides for setting up the development environment.

## Current Status

**Phase 1 — Repository Setup**

- [x] Directory structure created
- [x] README documentation
- [ ] Architecture documentation
- [ ] Dataset documentation
- [ ] Setup guides

---

*Questions or issues? See the [main README](../README.md) for project overview.*
