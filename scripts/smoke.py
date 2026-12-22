"""Exercise the live server using small local samples. Run after start.ps1."""
from pathlib import Path
from io import BytesIO
import json
import requests
from PIL import Image
import soundfile as sf

import os
base = "http://127.0.0.1:" + os.getenv("CANOPY_SMOKE_PORT","8000")
output = Path(os.getenv("CANOPY_SMOKE_DIR","results"))
output.mkdir(parents=True,exist_ok=True)
assert requests.get(base + "/api/health").json()["status"] == "ok"
assert "Canopy" in requests.get(base).text


def post(kind, name, blob, expected=200):
    response = requests.post(base + "/api/predict/" + kind, files={"file": (name, blob)}, timeout=910)
    assert response.status_code == expected, response.text[:500]
    if expected != 200:
        print(name, response.status_code, response.text)
        return
    data = response.json()
    (output / (name + ".json")).write_text(json.dumps(data, indent=2))
    if os.getenv("CANOPY_CHECK_CUSTOM"):
        for item in ([data] if kind=="audio" else data['regions']):
            assert item['custom'] and 'disagreement' in item
            assert all(0<=p['score']<=1 for p in item['custom'])
        if kind=="audio":assert 0<=data['biological']<=1
    print(name, {k: round(v, 3) for k,v in data.items() if isinstance(v, float)}, flush=True)
    return data


audio = Path("samples/audio/bird.ogg")
signal, rate = sf.read(audio)
for fmt, duration in [("wav", 2), ("flac", 11), ("mp3", 5), ("ogg", None)]:
    buf = BytesIO()
    if duration:
        import numpy as np
        mono = signal if signal.ndim == 1 else signal.mean(axis=1)
        stereo = np.repeat(np.resize(mono, rate * duration)[:, None], 2, axis=1)
        sf.write(buf, stereo, rate, format=fmt)
    result = post("audio", "sample."+fmt, buf.getvalue() if duration else audio.read_bytes())
    assert len(result["windows"]) == int((result["duration"] + 4.99999)//5)
    assert len(result["top"]) == len(result["events"]) == 5
    assert result["top"][0]["score"] == max(w["top"][0]["score"] for w in result["windows"])
    print(result["top"][0])
post("audio", "bad.wav", b"broken", 422)
dog = Path("samples/images/dog.jpg")
im = Image.open(dog).convert("RGB")
im.thumbnail((700, 700))
pair = Image.new("RGB", (2 * im.width, im.height))
pair.paste(im)
pair.paste(im, (im.width, 0))
for name, image in [("dog.jpg", None), ("pair.webp", pair), ("blank.png", Image.new("RGB", (640,480), "gray"))]:
    buf = BytesIO()
    if image:
        image.save(buf, format=name.split(".")[1])
    regions = post("image", name, buf.getvalue() if image else dog.read_bytes())["regions"]
    print(name, len(regions), [r["prediction"] for r in regions])
    if name == "blank.png":
        assert not regions
    else:
        assert regions and len(regions[0]["bbox"]) == 4 and len(regions[0]["top"]) == 5
post("image", "bad.jpg", b"broken", 422)
wild = Path("samples/images/armadillo.jpg")
if wild.exists():
    result = post("image", wild.name, wild.read_bytes())
    assert result["regions"] and result["regions"][0]["top"]
post("image", "bad.txt", b"broken", 415)
post("audio", audio.name, audio.read_bytes())
assert not list(Path("uploads").iterdir())
print("Smoke tests passed")
