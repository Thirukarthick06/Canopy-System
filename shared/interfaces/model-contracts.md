# CanopyNet — Model Output Contracts

> **Interface specifications for all modules. No model implementations — contracts only.**

---

## Overview

Each module in CanopyNet exposes a standardized output format. These contracts define the structure, fields, and data types that every module MUST return. This ensures seamless integration during the fusion phase.

---

## 1. Audio Module Output Contract

**Module:** `audio/`  
**Responsible:** Thiru

### Inference Response Schema

```json
{
  "module": "audio",
  "request_id": "string (UUID)",
  "timestamp": "ISO 8601 datetime",
  "predictions": [
    {
      "species_label": "string",
      "confidence": "float (0.0 - 1.0)",
      "rank": "integer"
    }
  ],
  "embeddings": {
    "vector": "array of 256 floats",
    "dimension": 256,
    "normalization": "L2-normalized"
  },
  "recording_metadata": {
    "duration_seconds": "float",
    "sample_rate_hz": "integer",
    "channels": "integer",
    "recording_conditions": "object (optional)",
    "source_file": "string"
  },
  "processing_time_ms": "integer"
}
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `predictions` | Array | Top-K predicted species, sorted by confidence (descending) |
| `predictions[].species_label` | String | Species name or taxonomic label |
| `predictions[].confidence` | Float | Confidence score (0.0 = no confidence, 1.0 = certain) |
| `predictions[].rank` | Integer | Rank position (1 = highest confidence) |
| `embeddings.vector` | Array[Float256] | 256-dimensional audio embedding |
| `embeddings.dimension` | Integer | Must always be 256 |
| `recording_metadata` | Object | Technical metadata about the recording |

---

## 2. Image Module Output Contract

**Module:** `image/`  
**Responsible:** Hema

### Inference Response Schema

```json
{
  "module": "image",
  "request_id": "string (UUID)",
  "timestamp": "ISO 8601 datetime",
  "predictions": [
    {
      "species_label": "string",
      "confidence": "float (0.0 - 1.0)",
      "rank": "integer"
    }
  ],
  "embeddings": {
    "vector": "array of 256 floats",
    "dimension": 256,
    "normalization": "L2-normalized"
  },
  "image_metadata": {
    "width": "integer",
    "height": "integer",
    "format": "string",
    "capture_conditions": "object (optional)",
    "geolocation": {
      "latitude": "float (nullable)",
      "longitude": "float (nullable)",
      "elevation": "float (nullable)"
    },
    "source_file": "string"
  },
  "processing_time_ms": "integer"
}
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `predictions` | Array | Top-K predicted species, sorted by confidence (descending) |
| `predictions[].species_label` | String | Species name or taxonomic label |
| `predictions[].confidence` | Float | Confidence score (0.0 = no confidence, 1.0 = certain) |
| `predictions[].rank` | Integer | Rank position (1 = highest confidence) |
| `embeddings.vector` | Array | 256-dimensional image embedding |
| `embeddings.dimension` | Integer | Must always be 256 |
| `image_metadata` | Object | Technical and contextual metadata about the image |

---

## 3. Unknown Detection Module Output Contract

**Module:** `unknown/`  
**Responsible:** Varun

### Inference Response Schema

```json
{
  "module": "unknown",
  "request_id": "string (UUID)",
  "timestamp": "ISO 8601 datetime",
  "novelty_scores": {
    "is_unknown": "boolean",
    "novelty_score": "float (0.0 - 1.0)",
    "confidence": "float (0.0 - 1.0)"
  },
  "cluster_id": "string or null",
  "anomaly_info": {
    "anomaly_type": "string (e.g., 'novel_species', 'rare_variant', 'data_quality')",
    "anomaly_details": "string (human-readable explanation)",
    "supporting_evidence": "object (optional)"
  },
  "processing_time_ms": "integer"
}
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `novelty_scores.is_unknown` | Boolean | Whether the observation is classified as unknown |
| `novelty_scores.novelty_score` | Float | How novel the observation is (0.0 = known, 1.0 = highly novel) |
| `novelty_scores.confidence` | Float | Confidence in the novelty assessment |
| `cluster_id` | String or null | Cluster assignment for grouping similar unknowns (null if not clustered) |
| `anomaly_info.anomaly_type` | String | Category of anomaly detected |
| `anomaly_info.anomaly_details` | String | Human-readable explanation of the anomaly |

---

## 4. Integration Module Output Contract

**Module:** `integration/`  
**Responsible:** Arjjun

### Inference Response Schema

```json
{
  "module": "integration",
  "request_id": "string (UUID)",
  "timestamp": "ISO 8601 datetime",
  "combined_predictions": [
    {
      "species_label": "string",
      "confidence": "float (0.0 - 1.0)",
      "rank": "integer",
      "modalities": ["audio", "image"]
    }
  ],
  "modality_availability": {
    "audio": "boolean",
    "image": "boolean"
  },
  "fusion_confidence": {
    "overall": "float (0.0 - 1.0)",
    "audio_contribution": "float (0.0 - 1.0, if audio available)",
    "image_contribution": "float (0.0 - 1.0, if image available)"
  },
  "final_classification": {
    "species_label": "string",
    "confidence": "float (0.0 - 1.0)",
    "supporting_modalities": ["string"],
    "uncertainty_notes": "string (optional)"
  },
  "processing_time_ms": "integer"
}
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `combined_predictions` | Array | Fusion of audio + image predictions, sorted by combined confidence |
| `combined_predictions[].modalities` | Array[String] | Which modalities support this prediction |
| `modality_availability` | Object | Which modalities were available for this inference |
| `fusion_confidence.overall` | Float | Overall confidence of the fused prediction |
| `fusion_confidence.audio_contribution` | Float | Weight of audio in the fusion (if available) |
| `fusion_confidence.image_contribution` | Float | Weight of image in the fusion (if available) |
| `final_classification` | Object | Best-guess classification with supporting evidence |

---

## Common Conventions

1. **All timestamps** must be ISO 8601 format.
2. **All confidence scores** must be floats between 0.0 and 1.0.
3. **All embeddings** must be 256-dimensional and L2-normalized.
4. **All request IDs** must be UUIDs (v4).
5. **All modules** must include `processing_time_ms` for performance monitoring.
6. **Unknown module** must always return a boolean `is_unknown` flag.
7. **Integration module** must always report `modality_availability`.

---

*These are interface specifications only. Model implementations are not yet developed (Phase 1 — Repository Setup).*
