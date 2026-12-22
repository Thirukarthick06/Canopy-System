"""Verify the pilot from cache, with no network or Perch loading."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import numpy as np
import soundfile as sf
from backend.embeddings import digest, CONFIG
from scripts import mammal_audio as exp


def read(name):
    with (exp.OUT/f"mammal_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    source=read("sources")
    original=[s for s in source if s["kind"]!="manual"]
    assert len({s["group"] for s in original})==len(original)
    assert len({s["sha256"] for s in source})==len(source)
    decoded=set()
    for s in source:
        x,sr=sf.read(s["source"],dtype="float32",always_2d=True)
        assert digest(s["source"])==s["sha256"]
        decoded.add((sr,hashlib.sha256(x.mean(axis=1).tobytes()).hexdigest()))
    assert len(decoded)==len(source)
    directory=Path("data/embeddings/perch_v2")
    degraded=read("robustness")
    for s in source+degraded:
        key=s["key"]
        m=json.loads((directory/(key+".json")).read_text())
        path=directory/(key+".npy")
        assert m["config"]==CONFIG["audio"] and digest(path)==m["checksum"]
        x=np.load(path,allow_pickle=False)
        assert x.shape==(len(m["result"]["windows"]),1536)
        assert x.dtype==np.float32 and np.isfinite(x).all() and np.all(x.std(axis=1)>0)
    refs={s["observation"] for s in original if s["split"]=="ref"}
    queries={s["observation"] for s in original if s["split"]=="query"}
    assert not refs&queries
    for table in (read("retrieval"),degraded):
        for s in table:
            assert s["observation"] in queries
            assert all(s["ref"+str(i)] in refs for i in [1,2,3])
        for mode in {r["effect"] for r in table}:
            assert Counter(r["observation"] for r in table if r["effect"]==mode)==Counter(queries)
    print("PASS",len(source),"distinct recordings,",len(degraded),"variants,",len(refs),"refs,",len(queries),"queries")


if __name__=="__main__":
    main()
