# CanopyNet

> **Multimodal AI System for Biodiversity Discovery and Unknown Species Recognition**

---

## Problem Statement

Biodiversity monitoring at scale faces critical challenges:

- **Species identification at scale:** Traditional taxonomy cannot keep pace with the rate of species discovery and extinction.
- **Unknown species recognition:** Field observations frequently capture organisms that do not match any known reference in existing databases.
- **Multimodal data integration:** Biodiversity data comes in diverse forms — audio recordings, images, and structured metadata — that must be unified for accurate analysis.
- **Resource constraints:** Field researchers and conservation organizations need accessible, automated tools for species classification and discovery.

CanopyNet addresses these challenges by building a unified, multimodal AI system that classifies known species, detects unknown organisms, and clusters novel biodiversity findings.

---

## Project Objectives

1. **Audio Recognition:** Build a model that identifies species from environmental audio recordings (bird calls, insect sounds, mammal vocalizations).
2. **Image Recognition:** Build a model that classifies species from field-captured images (plants, animals, insects).
3. **Unknown Species Detection:** Detect and cluster organisms that do not match any known reference, flagging potential new species or rare observations.
4. **Multimodal Fusion:** Combine audio, image, and metadata signals for robust, cross-validated species classification.
5. **Adaption Labs Integration:** Leverage external biodiversity knowledge bases and adaptive learning systems for continuous improvement.

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        CanopyNet                            │
│                                                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────┐ │
│  │  Audio   │  │  Image   │  │  Unknown │  │  Integration│ │
│  │  Module  │  │  Module  │  │  Module  │  │   Module   │ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └─────┬──────┘ │
│       │             │             │               │        │
│       └─────────────┴─────────────┴───────────────┘        │
│                           │                                │
│              ┌────────────▼────────────┐                   │
│              │    Adaption Labs        │                   │
│              │   (Knowledge Base)      │                   │
│              └─────────────────────────┘                   │
│                                                             │
│  Shared: Schemas | Label Mappings | Interfaces             │
└─────────────────────────────────────────────────────────────┘
```

---

## Team Members & Responsibilities

| Member   | Module        | Responsibility                                              |
|----------|---------------|-------------------------------------------------------------|
| **Thiru**   | `audio/`      | Audio recognition model — species identification from recordings |
| **Arjjun**  | `integration/` | Multimodal fusion, metadata handling, Adaption Labs integration |
| **Hema**    | `image/`      | Image recognition model — species classification from field images |
| **Varun**   | `unknown/`    | Unknown species detection, novelty scoring, and clustering  |

---

## Repository Structure

```
CanopyNet/
├── audio/                  # Audio recognition module (Thiru)
│   ├── dataset/            # Audio datasets (raw, processed, metadata)
│   ├── notebooks/          # Exploratory analysis & experiments
│   ├── src/                # Source code (preprocessing, training, inference, evaluation)
│   ├── models/             # Trained model artifacts (gitignored)
│   ├── outputs/            # Training outputs (gitignored)
│   └── README.md
│
├── image/                  # Image recognition module (Hema)
│   ├── dataset/            # Image datasets (raw, processed, metadata)
│   ├── notebooks/          # Exploratory analysis & experiments
│   ├── src/                # Source code (preprocessing, training, inference, evaluation)
│   ├── models/             # Trained model artifacts (gitignored)
│   ├── outputs/            # Training outputs (gitignored)
│   └── README.md
│
├── unknown/                # Unknown species detection (Varun)
│   ├── dataset/            # Reference & field datasets
│   ├── notebooks/          # Exploratory analysis & experiments
│   ├── src/                # Source code (preprocessing, embeddings, clustering, detection, evaluation)
│   ├── models/             # Trained model artifacts (gitignored)
│   ├── outputs/            # Training outputs (gitignored)
│   └── README.md
│
├── integration/            # Multimodal fusion (Arjjun)
│   ├── dataset/            # Fusion training datasets
│   ├── src/                # Source code (fusion, metadata, inference, evaluation)
│   ├── models/             # Trained model artifacts (gitignored)
│   ├── tests/              # Integration tests
│   └── README.md
│
├── adaption/               # Adaption Labs integration
│   ├── datasets/           # External knowledge base data
│   ├── training/           # Adaptive learning modules
│   ├── evaluation/         # Performance tracking
│   ├── checkpoints/        # Model checkpoints (gitignored)
│   └── README.md
│
├── shared/                 # Shared resources
│   ├── schemas/            # Data schemas & contracts
│   ├── label-mappings/     # Species label mappings
│   ├── interfaces/         # Model interface specifications
│   └── README.md
│
├── docs/                   # Documentation
│   ├── architecture/       # System architecture docs
│   ├── datasets/           # Dataset documentation
│   ├── setup/              # Setup & configuration guides
│   └── README.md
│
├── scripts/                # Utility & automation scripts
│   └── README.md
│
├── .gitignore              # Git ignore rules
├── LICENSE                 # Project license
└── requirements.txt        # Python dependencies
```

---

## ⚠️ Dataset & Model Weight Warning

> **CRITICAL: Do NOT commit datasets or model weights to this repository.**
>
> - **Datasets** (audio files, images, video files, raw/processed data) must be stored externally (e.g., cloud storage, S3, GCS) and referenced via configuration.
> - **Model checkpoints** (`.pt`, `.pth`, `.ckpt`, `.onnx`, `.h5`, `.safetensors`) must be stored in a separate model artifact registry (e.g., MLflow, Hugging Face Hub, S3).
> - **Credentials** (API keys, tokens, environment variables) must NEVER be committed. Use `.env` files listed in `.gitignore`.
>
> Violating this rule will cause repository bloat, security risks, and CI/CD failures.

---

## Dataset Management Instructions

1. **External Storage:** Large datasets should be stored in cloud storage (S3, GCS, Azure Blob) or a dedicated data lake.
2. **Local Development:** For local development, use symbolic links or mount points to reference external datasets.
3. **Metadata Only:** This repository stores only dataset metadata, schemas, and label mappings — not the raw data itself.
4. **Data Versioning:** Use DVC (Data Version Control) or similar tools for dataset versioning if needed.

---

## Local Setup Instructions

### Prerequisites

- Python 3.10+
- Git
- GitHub CLI (optional, for repository management)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Thirukarthick06/Canopy-System.git
cd Canopy-System

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Set up environment variables
cp .env.example .env  # Edit with your local credentials
```

---

## Development Workflow

### Branching Strategy

- **`main`** — Stable, shared branch. All team branches merge here.
- **`thiru`** — Audio recognition development.
- **`arjjun`** — Multimodal fusion & Adaption Labs integration.
- **`hema`** — Image recognition development.
- **`varun`** — Unknown species detection & clustering.

### Workflow

1. Pull latest `main`: `git pull origin main`
2. Create feature branch from your team branch: `git checkout <team-branch>`
3. Make changes, commit with clear messages.
4. Open a Pull Request to `main` for review.
5. Resolve review feedback, then merge.

### Commit Message Convention

```
<type>: <description>

Types: feat, fix, docs, chore, refactor, test
```

---

## Current Phase

**Phase 1 — Repository Setup** ✅

- [x] Repository structure created
- [x] README files for all modules
- [x] `.gitignore` configured (datasets, models, credentials excluded)
- [x] Shared model interface specifications defined
- [x] Git initialized with initial commit
- [x] Team branches created (`thiru`, `arjjun`, `hema`, `varun`)
- [x] All branches pushed to remote

**Upcoming — Phase 2:** Dataset preparation, model architecture design, and training pipeline development.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

*CanopyNet — Decoding biodiversity, one signal at a time.*
