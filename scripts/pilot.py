"""Run from project root with python -m scripts.pilot audio (or image)."""
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

from backend.embeddings import cached, digest
from backend.main import roots

SEED = 1247


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError("Zero vector")
    return v / norm


def variants(kind, path, obs):
    """Mirror UI gains and occlusion geometry with deterministic CPU encoders."""
    if kind == "audio":
        samples, sr = sf.read(path, dtype="float32", always_2d=True)
        factor = gcd(sr,32000)
        x = resample_poly(samples.mean(axis=1),32000//factor,sr//factor)
        noise = np.random.default_rng(SEED+obs).uniform(-1,1,len(x))
        noise *= np.linalg.norm(x)/np.linalg.norm(noise)
        dest = Path(".cache") / f"pilot-{obs}.wav"
        for snr in [10,5,0]:
            y = x + noise * 10**(-snr/20)
            sf.write(dest,y/max(1,np.max(np.abs(y))),32000,subtype="PCM_16")
            yield f"white_{snr}dB_seed{SEED}", dest
    else:
        with Image.open(path) as f:
            image = ImageOps.exif_transpose(f).convert("RGB")
        covered = image.copy()
        w,h = image.size
        ImageDraw.Draw(covered).rectangle((.33*w,.33*h,.67*w,.67*h),fill="black")
        dest = Path(".cache") / f"pilot-{obs}.png"
        for name,img in [("dim_45",ImageEnhance.Brightness(image).enhance(.45)),
                         ("occlusion_34",covered), ("blur_3px", image.filter(ImageFilter.GaussianBlur(3)))]:
            img.save(dest)
            yield name,dest
    dest.unlink(missing_ok=True)


def iou(a,b):
    x,y,w,h = a
    u,v,s,t = b
    area = max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return area/(w*h+s*t-area)


def write(kind, name, rows):
    with Path(f"results/pilot_{kind}_{name}.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def run(kind, refresh_controls=False):
    @lru_cache(maxsize=1)
    def load():
        if kind=="audio":
            from backend.audio.perch_inference import Model
        else:
            from backend.image.speciesnet_inference import Model
        return Model(roots[kind])

    samples = [json.loads(p.read_text()) for p in sorted(Path("data/pilot",kind).glob("*/*.json"))]
    assert len(samples)>=20
    assert len({s["group"] for s in samples})==len(samples)
    assert len({digest(s["source"]) for s in samples})==len(samples)
    rows, vectors = [], {}
    for s in samples:
        path, obs = Path(s["source"]), s["observation"]
        if obs in (416468868,420107415):
            s["split"] = "tracks_control"
        box, clean = None, None

        def measure(mode, effect, file):
            nonlocal box, clean
            truth = None if s["split"]=="tracks_control" else s["label"]
            meta,x,hit = cached(kind, file, load, original=path, sample_id=obs, label=truth,
                                refresh=s["split"]=="tracks_control" and refresh_controls,
                                degradation=effect, boxes=[box] if mode=="fixed" else None)
            row = dict(**s, mode=mode, effect=effect, key=meta["key"], source_hash=meta["source_hash"],
                       count=len(x), extraction_s=meta["extraction_s"], rss_mib=meta["rss_mib"],
                       status=meta["status"], native="", raw_leader="", overlap="", cosine="")
            rows.append(row)
            print(obs, mode, effect, x.shape, "cached" if hit else "inferred",flush=True)
            if not len(x):
                return
            pred = meta["result"]
            if kind=="audio":
                v = unit(unit(x).mean(axis=0))
                row["native"] = pred["top"][0]["label"]
                row["raw_leader"] = pred["raw_candidates"][0]["label"]
            elif mode=="fixed":
                v = unit(x[0])
            else:
                regions = pred["regions"]
                if effect=="original":
                    idx = max(range(len(x)), key=lambda i:regions[i]["confidence"])
                    box = regions[idx]["bbox"]
                else:
                    overlaps = [iou(box,r["bbox"]) for r in regions]
                    idx = int(np.argmax(overlaps))
                    row["overlap"] = overlaps[idx]
                    if overlaps[idx]<.5:
                        row["status"]="no matching box"
                        return
                region = regions[idx]
                row["crop_id"]=region["crop_id"]
                final = region["prediction"] or {}
                row["native"]=final.get("scientific") or final.get("common","")
                row["ensemble_common"]=final.get("common","")
                row["raw_leader"]=region["top"][0]["scientific"]
                v = unit(x[idx])
            if effect=="original":
                clean = v
            else:
                row["cosine"] = float(clean@v)
            vectors[(obs,mode,effect)] = v

        measure("native","original",path)
        if clean is not None and s["split"]=="query":
            for effect,file in variants(kind,path,obs):
                measure("native",effect,file)
                if kind=="image":
                    measure("fixed",effect,file)

    def vec(r):
        return vectors.get((r["observation"],r["mode"],r["effect"]))
    originals = [r for r in rows if r["effect"]=="original" and vec(r) is not None
                 and r["split"] in ("reference","query")]
    refs = [r for r in originals if r["split"]=="reference"]
    pairs = [dict(first=a["observation"],second=b["observation"],same=int(a["label"]==b["label"]),
                  cosine=float(vec(a)@vec(b))) for a,b in combinations(originals,2)]
    ranking = []
    for q in rows:
        if q["split"]!="query" or vec(q) is None:
            continue
        eligible = [r for r in refs if r["group"]!=q["group"] and r["source_hash"]!=q["source_hash"]]
        assert any(r["label"]==q["label"] for r in eligible)
        hits = sorted(eligible,key=lambda r:float(vec(q)@vec(r)),reverse=True)[:3]
        same = [int(h["label"]==q["label"]) for h in hits]
        q.update(recall1=same[0], recall3=max(same), same_fraction3=sum(same)/3)
        for rank,r in enumerate(hits,1):
            ranking.append(dict(query=q["observation"],mode=q["mode"],effect=q["effect"],
                                reference=r["observation"],rank=rank,same=same[rank-1],cosine=float(vec(q)@vec(r))))
    write(kind,"samples",rows)
    write(kind,"pairs",pairs)
    write(kind,"neighbors",ranking)
    for same in [1,0]:
        values=[p["cosine"] for p in pairs if p["same"]==same]
        print("same" if same else "different",len(values),np.mean(values),np.std(values),np.median(values))
    for mode,effect in sorted({(r["mode"],r["effect"]) for r in rows}):
        group=[r for r in rows if r["mode"]==mode and r["effect"]==effect and "recall1" in r]
        if group:
            print(mode,effect,len(group),{k:round(float(np.mean([r[k] for r in group])),4)
                  for k in ("cosine","recall1","recall3","same_fraction3","extraction_s","rss_mib") if group[0][k]!=""})
    plot(kind,originals,np.stack([vec(r) for r in originals]))


def plot(kind,rows,x):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    u,s,_ = np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    pts = u[:,:2]*s[:2]
    explained = s**2/(s**2).sum()
    fig,ax = plt.subplots(figsize=(8,5))
    for label in sorted(set(r["label"] for r in rows)):
        mask = [r["label"]==label for r in rows]
        ax.scatter(*pts[mask].T,label=label,s=55,alpha=.8)
    ax.set(title=f"{kind.title()}   /   original observations (n={len(rows)})",
           xlabel=f"PC1 ({explained[0]:.1%})",ylabel=f"PC2 ({explained[1]:.1%})")
    ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(1,1))
    fig.tight_layout()
    fig.savefig(f"results/pilot_{kind}_pca.png",dpi=150)


if __name__=="__main__":
    run(sys.argv[1], "--refresh-controls" in sys.argv)
