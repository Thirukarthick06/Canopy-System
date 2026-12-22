"""Offline replay check. Requires the completed pilot and its .npy/JSON cache."""
import csv
import json
from pathlib import Path
import numpy as np

from backend.embeddings import CONFIG, digest
from scripts import pilot


def read(kind, name):
    with Path(f"results/pilot_{kind}_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def never_load():
    raise AssertionError("Expected a cache hit, check input, version or preprocessing")


def require_cache(kind, path, load_model, **kwargs):
    result = original_cached(kind, path, never_load, **kwargs)
    assert result[-1]
    return result


original_cached = pilot.cached
for kind in ("audio","image"):
    before = [read(kind,f) for f in ("samples","pairs","neighbors")]
    pilot.cached = require_cache
    try:
        pilot.run(kind)
    finally:
        pilot.cached = original_cached
    after = [read(kind,f) for f in ("samples","pairs","neighbors")]
    assert before == after, "Repeated pilot produced different CSV rows"
    samples, pairs, ranks = after
    clean = [r for r in samples if r["effect"]=="original" and r["split"]!="tracks_control"]
    assert len(clean)==24 and len(pairs)==276 and sum(int(r["same"]) for r in pairs)==60
    refs = {r["observation"]:r for r in clean if r["split"]=="reference"}
    queries = {r["observation"]:r for r in clean if r["split"]=="query"}
    assert len(refs)==16 and len(queries)==8 and not refs.keys() & queries.keys()
    for r in ranks:
        query = queries[r["query"]]
        ref = refs[r["reference"]]
        assert query["group"]!=ref["group"] and query["source_hash"]!=ref["source_hash"]
        assert int(r["same"]) == (query["label"]==ref["label"])
    for r in samples:
        folder = Path("data/embeddings") / CONFIG[kind]["model"]
        meta = json.loads((folder/(r["key"]+".json")).read_text())
        path = folder/(r["key"]+".npy")
        assert digest(path)==meta["checksum"]
        data = np.load(path,allow_pickle=False)
        assert data.shape==(int(r["count"]),CONFIG[kind]["dimension"])
        assert data.dtype==np.float32 and np.isfinite(data).all()
        assert np.all(data.std(axis=1)>0)
        if kind=="image" and r["mode"]=="native":
            for region in meta["result"]["regions"]:
                assert "bbox" in region and "prediction" in region and "confidence" in region
    print("PASS",kind,len(samples),"cache hits",len(ranks),"retrieved neighbors")
