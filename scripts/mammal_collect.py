"""Select small licensed samples, one observation per contributor, before inference."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit
import requests
import soundfile as sf
from backend.embeddings import digest

ROOT = Path("data/mammals")
ROOT.mkdir(parents=True, exist_ok=True)
USED = {json.loads(p.read_text())["group"] for p in Path("data/pilot/audio").glob("*/*json")}
BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
TAXA = {"Cervus elaphus":9,"Canis lupus":9,"Vulpes vulpes":9,"Canis latrans":9,
        "Sciurus carolinensis":9,"Tamiasciurus hudsonicus":9,
        "Panthera leo":2,"Elephas maximus":1,"Loxodonta africana":1}
EXCLUDE = {408662328}  # Observation notes cite an automated prediction.


def sound(row):
    dest = ROOT / row["source"]
    if dest.exists() and dest.with_suffix(".json").exists():
        return True
    try:
        with requests.get(row["url"], stream=True, timeout=30) as r:
            r.raise_for_status()
            if int(r.headers.get("Content-Length",0)) > 12000000:
                return False
            buf = r.raw.read(12000001)
        if len(buf)>12000000:
            return False
        dest.write_bytes(buf)
        info = sf.info(dest)
        if not 1.5 <= info.duration <= 90 or not 8000 <= info.samplerate <= 192000:
            dest.unlink()
            return False
        row.update(duration=info.duration,sha256=digest(dest))
        dest.with_suffix(".json").write_text(json.dumps(row,indent=2))
        return True
    except Exception as e:
        print(dest,str(e)[:100],flush=True)
        return False


def candidates(taxon):
    file = Path(".cache")/(taxon+".json")
    if not file.exists():
        sleep(1.2)
        r=requests.get("https://api.inaturalist.org/v1/observations",params=dict(
            taxon_name=taxon,quality_grade="research",sound_license="cc0,cc-by,cc-by-sa",
            per_page=100,order_by="id"),timeout=55)
        r.raise_for_status()
        file.write_bytes(r.content)
    for o in json.loads(file.read_bytes())["results"]:
        if o["id"] in EXCLUDE:
            continue
        if " ".join(o["taxon"]["name"].split()[:2])!=taxon or o["quality_grade"]!="research":
            continue
        for item in o["sounds"]:
            url=item.get("file_url") or ""
            ext=Path(urlsplit(url).path).suffix.lower()
            if ext not in (".wav",".mp3",".ogg",".flac") or item["license_code"] not in ("cc0","cc-by","cc-by-sa"):
                continue
            yield dict(label=taxon,source=str(o["id"])+ext,group=o["user"]["id"],
                       observation=o["id"],media=item["id"],url=url,license=item["license_code"],
                       attribution=item["attribution"],date=o["observed_on"],kind="mammal" if TAXA[taxon]>2 else "extra")
            break


def noise():
    meta=Path(".cache/esc50.csv")
    for file,remote in [(meta,"meta/esc50.csv"),(ROOT/"ESC_LICENSE.txt","LICENSE")]:
        if not file.exists():
            r=requests.get(BASE+remote,timeout=45)
            r.raise_for_status()
            file.write_bytes(r.content)
    for k in ("rain","sea_waves","crackling_fire"):
        used=set()
        for r in csv.DictReader(meta.read_text().splitlines()):
            if r["category"]!=k or r["esc10"]!="True" or r["src_file"] in used:
                continue
            name=r["filename"]
            if sound(dict(label=k,source=name,group="freesound-"+r["src_file"],observation=name,
                          url=BASE+"audio/"+name,license="CC BY",kind="environment",
                          attribution="ESC-10 / see ESC_LICENSE.txt, Freesound "+r["src_file"])):
                used.add(r["src_file"])
            if len(used)==4:
                break
        print(k,len(used),flush=True)


def donkey():
    """Single independent Wikimedia diagnostic reference, outside the main split."""
    url=("https://upload.wikimedia.org/wikipedia/commons/2/25/"
         "157763_felix-blume_a-donkey-is-braying-in-his-enclosure-in-south-of-france.wav")
    return sound(dict(label="Equus asinus",source="donkey157763.wav",group="Freesound-FelixBlume",
                      observation="Commons-36086627",media=157763,url=url,license="CC0",kind="extra",
                      attribution="Felix Blume, CAL120513T01, 2012, France"))


def collect():
    existing=[json.loads(p.read_text()) for p in ROOT.glob("*.json")]
    USED.update(r["group"] for r in existing)
    with ThreadPoolExecutor(5) as pool:
        env=pool.submit(noise)
        for taxon,n in TAXA.items():
            count=sum(r["label"]==taxon and r["observation"] not in EXCLUDE for r in existing)
            rows=iter(candidates(taxon))
            while count<n:
                batch=[]
                for row in rows:
                    if row["group"] in USED:
                        continue
                    USED.add(row["group"])
                    batch.append(row)
                    if len(batch)==n-count:
                        break
                if not batch:
                    break
                count+=sum(pool.map(sound,batch))
            print(taxon,count,flush=True)
        env.result()
    donkey()


if __name__=="__main__":
    collect()
