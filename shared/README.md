# Shared Resources

Current implementation · [backend/embeddings.py](../backend/embeddings.py) · [Final documentation](../docs/README.md)

### Archived planning notes


> **Common schemas, label mappings, and interface specifications**

---

## Purpose

This directory contains shared resources used across all modules (audio, image, unknown, integration). These define the contracts and conventions that all team members must follow.

## Contents

```
shared/
├── schemas/            # Data schemas (JSON Schema, Protobuf, etc.)
├── label-mappings/     # Species label mappings & taxonomic hierarchies
└── interfaces/         # Model interface specifications (output contracts)
```

## Key Resources

- **Schemas:** Define the structure of data passed between modules.
- **Label Mappings:** Standardized species labels and taxonomic classifications used across all modules.
- **Interfaces:** Document the expected input/output contracts for each module's model.

## Current Status

**Phase 1 — Repository Setup**

- [x] Directory structure created
- [x] README documentation
- [x] Interface specifications defined (see `shared/interfaces/`)
- [ ] Label mappings populated
- [ ] Schemas finalized

---

*Questions or issues? See the [main README](../README.md) for project overview.*
