"""Real CPU checks, run as python -m scripts.check_features audio|image."""
import sys
from pathlib import Path
import json
import numpy as np
from backend.embeddings import cached
from backend.main import roots

kind = sys.argv[1]
if kind == "audio":
    from backend.audio.perch_inference import Model
    paths = [Path("samples/audio/bird.ogg")]
    paths += [p for p in (Path("D:/dataset/dragon-studio-deer-grunt-472371.mp3"),
                          Path("D:/dataset/freesound_community-jelenie-deer-69860.mp3")) if p.exists()]
else:
    from backend.image.speciesnet_inference import Model
    from PIL import Image
    pair, blank = Path(".cache/pair.webp"), Path(".cache/blank.png")
    dog = Path("samples/images/dog.jpg")
    im = Image.open(dog).convert("RGB")
    im.thumbnail((700,700))
    two = Image.new("RGB", (2*im.width, im.height))
    two.paste(im)
    two.paste(im,(im.width,0))
    two.save(pair)
    Image.new("RGB",(640,480),"gray").save(blank)
    paths = [pair, dog, blank]

model = Model(roots[kind])
def no_load():
    raise AssertionError("Cache miss")

for i, path in enumerate(paths):
    meta, x, hit = cached(kind, path, lambda:model, refresh=True)
    check, y, hit = cached(kind, path, no_load)
    assert hit and np.array_equal(x,y) and meta==check
    r = meta["result"]
    print(path, x.shape, x.dtype, meta["extraction_s"], meta["rss_mib"], "cache hit", hit)
    if i == 0:
        assert len(x)==2 and not np.array_equal(x[0],x[1])
        repeat, z = model.extract(path)
        print("repeat max difference",np.abs(z-x).max(), "row cosine",x[0]@x[1]/np.prod(np.linalg.norm(x,axis=1)))
        np.testing.assert_allclose(x,z,rtol=1e-5,atol=1e-6)
    if kind=="image":
        native = model.predict(path)
        assert native["regions"]==r["regions"]
        assert len(x)==[2,1,0][i]
        if i == 0:
            fixed = model.fixed_features(Image.open(path).convert("RGB"),[b["bbox"] for b in r["regions"]])
            np.testing.assert_allclose(x,fixed,rtol=1e-5,atol=1e-6)
        print("unhooked parity passed")
    else:
        print(r["top"][:2],r["raw_candidates"][:2])
        for p in r["top"]:
            assert p["appearances"]==sum(p["label"] in [q["label"] for q in w["top"]] for w in r["windows"])
            assert p["peak"]>=p["mean"]>=0
        if "jelenie" in path.name:
            assert [p["appearances"] for p in r["top"][:2]]==[2,5]
            deer = r["top"][1]
            shown = sum(p["score"] for w in r["windows"] for p in w["top"] if p["label"]==deer["label"])
            assert deer["mean"]>shown/6
print("PASS",kind)
