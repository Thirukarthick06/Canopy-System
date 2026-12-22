"""Compare cached direct SavedModel scores with Google's Hoplite v2 TF preset."""
import json
from pathlib import Path

import numpy as np
from backend.audio.perch_inference import Model, WINDOW
from backend.main import roots
from scripts.pilot import write


def hoplite_frames(x):
    # google-research/perch-hoplite: zoo_interface.py frame_audio + normalize_audio.
    if len(x)<WINDOW:
        delta = WINDOW-len(x)
        x = np.pad(x,(delta//2,delta-delta//2))
    frames = x[:len(x)//WINDOW*WINDOW].reshape(-1,WINDOW)
    centered = frames - frames.mean(axis=-1,keepdims=True)
    peak = np.abs(centered).max(axis=-1,keepdims=True)
    return .25*np.divide(centered,peak,out=np.zeros_like(centered),where=peak>0)


def main():
    model = Model(roots["audio"])
    rows = []
    for p in sorted(Path("data/embeddings/perch_v2").glob("*.json")):
        record = json.loads(p.read_text())
        if record["degradation"]!="original":
            continue
        path = Path(record["source"])
        if not path.exists():
            continue
        x,_ = model.decode(path)
        frames = hoplite_frames(x)
        logits = np.stack([model.run(inputs=f[None,:])["label"].numpy()[0] for f in frames])
        adjusted = .97*logits-10
        peak = adjusted.max(axis=0)
        best = model.species[np.argsort(-peak[model.species])[:5]]
        direct = record["result"]
        for rank,(i,legacy,raw) in enumerate(zip(best,direct["top"],direct["raw_candidates"]),1):
            rows.append(dict(sample=record["sample_id"], label=record["ground_truth"],rank=rank,
                             lab_windows=len(direct["windows"]),hoplite_windows=len(frames),
                             softmax_label=legacy["label"],softmax_peak=legacy["peak"],
                             direct_label=raw["label"],direct_logit=raw["logit"],
                             same_input_affine=.97*raw["logit"]-10,
                             hoplite_label=model.labels[i],hoplite_logit=float(peak[i])))
    write("audio","scoring",rows)


if __name__=="__main__":
    main()
