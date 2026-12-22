"""Optional small iNaturalist pilot. Never replaces an existing selection."""
import json
import time
from pathlib import Path
from urllib.parse import urlsplit
import requests
import soundfile as sf
from PIL import Image

root = Path("data/pilot")
root.mkdir(parents=True, exist_ok=True)
species = {"audio": ["Turdus migratorius", "Cardinalis cardinalis", "Cyanocitta cristata", "Corvus brachyrhynchos"],
           "image": ["Odocoileus virginianus", "Procyon lotor", "Sciurus carolinensis", "Vulpes vulpes"]}
session = requests.Session()
session.headers.update({"User-Agent": "CanopyLocalPilot/1.0"})
for kind, taxa in species.items():
    media = "sound" if kind == "audio" else "photo"
    used = set()
    for taxon in taxa:
        out = root / kind / taxon.replace(" ", "_")
        out.mkdir(parents=True, exist_ok=True)
        rows = [json.loads(x.read_text()) for x in out.glob("*.json")]
        used.update(r["group"] for r in rows)
        # Keep manually reviewed tracks-only observations as controls.
        controls = {416468868, 420107415}
        target = 6 + sum(r["observation"] in controls for r in rows)
        if len(rows) >= target:
            continue
        try:
            time.sleep(1.2)
            res = session.get("https://api.inaturalist.org/v1/observations", params={
                "taxon_name": taxon, "quality_grade": "research", "per_page": 150 if kind=="audio" else 80,
                "rank": "species", "order_by": "observed_on" if len(rows)>=7 else "id",
                media+"_license": "cc0,cc-by", "d2": "2025-12-31"}, timeout=60)
            res.raise_for_status()
            observations = res.json()["results"]
        except Exception as e:
            print(taxon, e)
            continue
        for obs in observations:
            group = obs["user"]["id"]
            if group in used or obs["taxon"]["name"] != taxon or not obs[media+"s"]:
                continue
            item = obs[media+"s"][0]
            if item["license_code"] not in ("cc0", "cc-by"):
                continue
            url = item["file_url"] if kind == "audio" else item["url"].replace("/square.", "/medium.")
            suffix = Path(urlsplit(url).path).suffix.lower()
            if suffix not in ((".wav", ".mp3", ".flac", ".ogg") if kind=="audio" else (".jpg",".jpeg",".png")):
                continue
            path = out / (str(obs["id"]) + suffix)
            try:
                with session.get(url, stream=True, timeout=20) as r:
                    r.raise_for_status()
                    if int(r.headers.get("Content-Length", 0)) > 8000000:
                        continue
                    blob = r.raw.read(8000001)
                if len(blob)>8000000:
                    continue
                path.write_bytes(blob)
                if kind=="audio":
                    if not 2 <= sf.info(path).duration <= 60:
                        path.unlink()
                        continue
                else:
                    with Image.open(path) as im:
                        im.verify()
            except Exception as e:
                print(str(e)[:120])
                path.unlink(missing_ok=True)
                continue
            refs = sum(r["split"]=="reference" and r["observation"] not in controls for r in rows)
            row = dict(source=str(path), label=taxon, group=group, observation=obs["id"],
                       url=url, license=item["license_code"], attribution=item["attribution"],
                       date=obs["observed_on"], split="reference" if refs<4 else "query")
            path.with_suffix(".json").write_text(json.dumps(row))
            used.add(group)
            rows.append(row)
            print(taxon,len(rows),path)
            if len(rows)==target:
                break
