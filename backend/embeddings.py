"""Offline feature cache. Uploads stay transient unless a caller opts in here."""
from pathlib import Path
import json
import hashlib
from time import perf_counter
from uuid import uuid4

import numpy as np
import psutil

CONFIG = {
    "audio": dict(model="perch_v2", version="cpu/1", rate=32000, samples=160000,
                  mono="mean", resampling="polyphase", pad="right-zero", stride=160000,
                  layer="embedding", dimension=1536),
    "image": dict(model="speciesnet", version="4.0.3a/1", package="5.0.6",
                  detector="md_v5a.0.1", threshold=.20, crop="official-480", orientation="EXIF",
                  geofence=False, layer="SpeciesNet/efficientnetv2-m/avg_pool/Mean_Squeeze__3825",
                  dimension=1280),
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cached(kind, path, load_model, *, original=None, label=None, degradation="original",
           sample_id=None, boxes=None, refresh=False):
    """Return metadata, native unnormalized vectors and whether inference was skipped.

    For fixed-box controls use original crop IDs in input order. No detector or
    ensemble is run on these controls and no detections are inferred from them.
    """
    config = CONFIG[kind]
    source = Path(original or path)
    content = digest(path)
    spec = dict(schema=1, config=config, input_hash=content,
                source_hash=digest(source) if original else content,
                degradation=degradation, fixed_boxes=boxes)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    folder = Path("data/embeddings") / config["model"]
    folder.mkdir(parents=True, exist_ok=True)
    meta, binary = folder / (key + ".json"), folder / (key + ".npy")
    context = dict(sample_id=sample_id or source.stem, source=str(source), ground_truth=label)
    if not refresh and meta.exists() and binary.exists():
        record = json.loads(meta.read_text())
        if record["checksum"] == digest(binary):
            return {**record, **context}, np.load(binary, allow_pickle=False), True

    model = load_model()
    start = perf_counter()
    if boxes is None:
        result, vectors = model.extract(Path(path))
    else:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            vectors = model.fixed_features(ImageOps.exif_transpose(im).convert("RGB"), boxes)
        result = dict(regions=[dict(crop_id=i, bbox=b) for i,b in enumerate(boxes)])
    elapsed = perf_counter() - start
    count = len(result["windows" if kind=="audio" else "regions"])
    if vectors.shape != (count, config["dimension"]) or vectors.dtype != np.float32:
        raise ValueError(f"Unexpected features {vectors.shape}, {vectors.dtype}")
    if not np.isfinite(vectors).all() or (vectors.std(axis=1)==0).any():
        raise ValueError("Nonfinite or constant features")
    temp = folder / (uuid4().hex + ".npy")
    np.save(temp, vectors, allow_pickle=False)
    record = dict(**spec, **context, key=key, checksum=digest(temp), count=count,
                  status="extracted" if count else "no animal crop",
                  dtype=str(vectors.dtype), shape=list(vectors.shape), result=result,
                  extraction_s=elapsed, rss_mib=psutil.Process().memory_info().rss/2**20)
    temp_meta = temp.with_suffix(".json")
    temp_meta.write_text(json.dumps(record, allow_nan=False, indent=2))
    temp.replace(binary)
    temp_meta.replace(meta)
    return record, vectors, False
