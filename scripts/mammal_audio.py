"""Frozen Perch mammal pilot. Run from the project root with -m scripts.mammal_audio."""
import csv
from functools import lru_cache
from itertools import combinations, groupby
import json
from math import comb
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
from scipy import signal
from backend.embeddings import cached, digest
from backend.main import roots
from scripts.pilot import unit, variants, SEED
from scripts.mammal_collect import EXCLUDE

ROOT = Path("data/mammals")
OUT = Path("results")


def save(name,rows):
    with (OUT/f"mammal_{name}.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def sources():
    rows=[]
    credit=(ROOT/"ESC_LICENSE.txt").read_text(encoding="utf8").splitlines()
    for p in sorted(ROOT.glob("*.json")):
        r=json.loads(p.read_text())
        if r["observation"] in EXCLUDE:
            continue
        r["source"]=str(ROOT/r["source"])
        assert digest(r["source"])==r["sha256"]
        if r["kind"]=="environment":
            r["attribution"]=next(line for line in credit if "["+p.stem.rsplit("-",1)[0]+".ogg]" in line)
            r["license"]="ESC-10 CC BY 3.0"
        rows.append(r)
    for p in sorted(Path("data/pilot/audio").glob("*/*.json")):
        r=json.loads(p.read_text())
        r["kind"]="bird"
        rows.append(r)
    assert len({str(r["group"]) for r in rows})==len(rows)
    assert len({digest(r["source"]) for r in rows})==len(rows)
    rng=np.random.default_rng(SEED)
    for name,g in groupby(sorted(rows,key=lambda r:r["label"]),key=lambda r:r["label"]):
        group=list(g)
        if group[0]["kind"]=="mammal":
            assert 6<=len(group)<=10
            rng.shuffle(group)
            for i,r in enumerate(group):
                r["split"]="ref" if i<round(len(group)*2/3) else "query"
        else:
            for r in group:
                r["split"]="control" if r["kind"]!="extra" else "diagnostic_ref"
    manual=list(Path(".codex-attachments/036d6fd1-8b10-4f19-8ca1-37305c6a71fb").glob("*/*.mp3"))
    manual += [Path("D:/dataset")/f for f in ["dragon-studio-deer-grunt-472371.mp3",
               "freesound_community-jelenie-deer-69860.mp3"]]
    for p in sorted(manual):
        if p.exists():
            rows.append(dict(kind="manual",label="",source=str(p),observation=p.stem,
                             group="manual",split="diagnostic",license="user provided"))
    return rows


@lru_cache(maxsize=1)
def load():
    if "--offline" in sys.argv:
        raise AssertionError("Expected a cache hit")
    from backend.audio.perch_inference import Model
    return Model(roots["audio"])


def measure(s,path,effect="original"):
    rec,x,hit=cached("audio",path,load,original=s["source"],label=s["label"] or None,
                     sample_id=s["observation"],degradation=effect)
    assert x.shape==(len(rec["result"]["windows"]),1536) and np.isfinite(x).all()
    v=unit(unit(x).mean(axis=0))
    pred=rec["result"]["top"]
    row=dict(**s)
    row.update(effect=effect,key=rec["key"],sha256=rec["source_hash"],duration=rec["result"]["duration"],
               windows=len(x),extraction_s=rec["extraction_s"],rss_mib=rec["rss_mib"],
               native=pred[0]["label"],peak=pred[0]["peak"],native_top5=" | ".join(p["label"] for p in pred))
    print(s["observation"],effect,len(x),"hit" if hit else "computed",flush=True)
    return row,v


def extract():
    rows=sources()
    samples=[]
    for s in rows:
        row,_=measure(s,Path(s["source"]))
        samples.append(row)
    save("sources",samples)


def experimental(path,obs):
    """Isolate the effect of preprocessing by keeping window boundaries identical."""
    from math import gcd
    samples,sr=sf.read(path,dtype="float32",always_2d=True)
    factor=gcd(sr,32000)
    x=signal.resample_poly(samples.mean(axis=1),32000//factor,sr//factor)
    frames=np.pad(x,(0,-len(x)%160000)).reshape(-1,160000)
    centered=frames-frames.mean(axis=1,keepdims=True)
    norm=.25*centered/np.maximum(np.abs(centered).max(axis=1,keepdims=True),1e-10)
    _,_,z=signal.stft(x,32000,nperseg=1024,noverlap=768)
    mag=np.abs(z)
    floor=np.percentile(mag,15,axis=1,keepdims=True)
    gain=np.maximum(.5,1-floor/np.maximum(mag,1e-10))
    _,clean=signal.istft(z*gain,32000,nperseg=1024,noverlap=768)
    tmp=Path(".cache")/f"mammal-{obs}.wav"
    try:
        for effect,y in [("peak025",norm.reshape(-1)[:len(x)]),("spectral15",clean[:len(x)])]:
            # Avoid timestamped PEAK chunks changing content-based cache keys.
            from scipy.io import wavfile
            wavfile.write(tmp,32000,y.astype(np.float32))
            yield effect,tmp
    finally:
        tmp.unlink(missing_ok=True)


def nearest(row,v,refs):
    eligible=[(float(v@u),ref) for ref,u in refs if row["group"]!=ref["group"]
              and row["sha256"]!=ref["sha256"] and row["observation"]!=ref["observation"]]
    eligible.sort(reverse=True,key=lambda pair:pair[0])
    result=dict(observation=row["observation"],label=row["label"],effect=row["effect"],
                native=row["native"],peak=row["peak"],references=len(eligible))
    for rank,(cos,r) in enumerate(eligible[:3],1):
        result.update({f"ref{rank}":r["observation"],f"species{rank}":r["label"],f"cos{rank}":cos})
    if row["kind"]=="mammal":
        n=len(eligible)
        k=sum(r["label"]==row["label"] for _,r in eligible)
        assert k and n==len(refs)
        result.update(r1=int(result["species1"]==row["label"]),
                      r3=int(any(r["label"]==row["label"] for _,r in eligible[:3])),
                      native_match=int(row["native"]==row["label"]),
                      native5=int(row["label"] in row["native_top5"].split(" | ")),
                      chance1=k/n,chance3=1-comb(n-k,3)/comb(n,3))
    return result


def summarize(records,scope):
    misses=[r for r in records if not r["native_match"]]
    return dict(scope=scope,n=len(records),**{k:sum(r[k] for r in records) for k in
                ["r1","r3","native_match","native5"]},misses=len(misses),
                recovered1=sum(r["r1"] for r in misses),recovered3=sum(r["r3"] for r in misses),
                chance1=np.mean([r["chance1"] for r in records]),chance3=np.mean([r["chance3"] for r in records]),
                similarity=np.mean([r.get("similarity",1) for r in records]))


def evaluate():
    originals=[measure(s,Path(s["source"])) for s in sources()]
    save("sources",[r for r,_ in originals])
    primary=[(r,v) for r,v in originals if r["kind"] in ("mammal","bird","environment")]
    refs=[(r,v) for r,v in originals if r["split"]=="ref"]
    queries=[(r,v) for r,v in originals if r["split"]=="query"]
    extras=[(r,v) for r,v in originals if r["split"]=="diagnostic_ref"]
    pairs=[]
    for (a,x),(b,y) in combinations(primary,2):
        kinds=sorted([a["kind"],b["kind"]])
        relation="-".join(kinds)
        if kinds[0]==kinds[1]:
            relation+="-same" if a["label"]==b["label"] else "-different"
        pairs.append(dict(first=a["observation"],second=b["observation"],species1=a["label"],
                          species2=b["label"],relation=relation,cosine=float(x@y)))
    save("pairs",pairs)
    separation=[]
    for relation in sorted(set(p["relation"] for p in pairs)):
        vals=[p["cosine"] for p in pairs if p["relation"]==relation]
        separation.append(dict(relation=relation,n=len(vals),mean=np.mean(vals),sd=np.std(vals),median=np.median(vals)))
    save("separation",separation)
    clean=[nearest(r,v,refs) for r,v in queries]
    save("retrieval",clean)
    controls=[(r,v) for r,v in primary if r["kind"]!="mammal"]
    save("distractors",[nearest(r,v,refs+controls) for r,v in queries])
    diagnostics=[]
    for r,v in originals:
        if r["kind"]=="manual":
            detail=nearest(r,v,refs+extras)
            for species in sorted({a["label"] for a,_ in refs+extras}):
                detail[species]=max(float(v@u) for a,u in refs+extras if a["label"]==species)
            diagnostics.append(detail)
    save("diagnostics",diagnostics)
    stats=[summarize(clean,"original")]
    for label in sorted({r["label"] for r in clean}):
        stats.append(summarize([r for r in clean if r["label"]==label],label))
    save("summary",stats)
    print(stats[0],flush=True)
    changes=[]
    from itertools import chain
    for r,v in queries:
        path=Path(r["source"])
        obs=r["observation"]
        for name,file in chain(variants("audio",path,obs),experimental(path,obs)):
            m,u=measure(r,file,name)
            info=nearest(m,u,refs)
            info.update(similarity=float(v@u),key=m["key"],extraction_s=m["extraction_s"])
            changes.append(info)
    save("robustness",changes)
    for name in sorted(set(r["effect"] for r in changes)):
        stats.append(summarize([r for r in changes if r["effect"]==name],name))
    save("summary",stats)


if __name__=="__main__":
    extract() if "--extract" in sys.argv else evaluate()
