"""Download official versioned Kaggle bundles to D in one copy."""
import subprocess
import tarfile
import csv
import json
import hashlib
from pathlib import Path

for dest, handle in [
    ("models/audio/perch_v2", "google/bird-vocalization-classifier/TensorFlow2/perch_v2_cpu/1"),
    ("models/image/speciesnet", "google/speciesnet/pyTorch/v4.0.3a/1"),
]:
    target = Path(dest)
    manifest = target / ".files"
    def verified():
        if not manifest.exists():
            return False
        files = manifest.read_text().splitlines()
        return bool(files) and all((target / name).is_file() and (target / name).stat().st_size == int(size)
                                   for size, name in (line.split(" ", 1) for line in files))

    if not verified():
        archive = Path(".cache") / (target.name + ".tar.gz")
        if not archive.exists():
            tmp = archive.with_suffix(".part")
            subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "-o", str(tmp),
                            f"https://api.kaggle.com/v1/models/{handle}/download"], check=True)
            tmp.replace(archive)
        with tarfile.open(archive) as bundle:
            bundle.extractall(target, filter="data")
            manifest.write_text("\n".join(f"{m.size} {m.name}" for m in bundle if m.isfile()))
        archive.unlink()
    if not verified():
        raise RuntimeError(f"Incomplete model in {target}")
    print(target, "files verified")

# SpeciesNet 5 sanitizes the full detector URL for its local filename.
root = Path("models/image/speciesnet")
url = json.loads((root / "info.json").read_text())["detector"]
detector = root / url.replace(":", "_").replace("/", "_")
def valid_detector(path):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == "fe3e90e4b1955821ab7c1f88b446dc0c8cb25e109fdd1872916a55305294a5ef"

if not valid_detector(detector):
    temp = Path(".cache/detector.tmp")
    subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "-o", str(temp), url], check=True)
    if not valid_detector(temp):
        raise RuntimeError("Unexpected MegaDetector checksum")
    temp.replace(detector)

names = Path("models/audio/perch_v2/common.csv")
if not names.exists():
    source = Path(".cache/ebird.csv")
    if not source.exists():
        subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "-o", str(source.with_suffix(".tmp")),
                        "https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=csv&version=2021&cat=species"], check=True)
        source.with_suffix(".tmp").replace(source)
    with source.open(encoding="utf-8-sig") as f:
        pairs = [(row["SPECIES_CODE"], row["COMMON_NAME"]) for row in csv.DictReader(f)]
    if len(pairs) < 10000:
        raise RuntimeError("Incomplete eBird taxonomy")
    with names.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(pairs)
