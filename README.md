# Canopy | Wildlife recognition and ecological monitoring

**Ooty Hacks 2026 · Team OTY196 · The Ghost Population**

Canopy helps field teams distinguish declining wildlife activity from declining sensor reliability. It combines local audio and image analysis with a separate occupancy model for the organizer's synthetic surveys.

[Four-minute demo](DEMO_GUIDE.md) · [Final report](results/FINAL_HACKATHON_REPORT.md) · [Field plan](results/ghost_population/field_verification_plan.csv) · [Documentation](docs/README.md)

## Run locally

On Windows, install uv and ensure curl.exe is on PATH. From the repository root in PowerShell, run setup once for a new checkout.

```powershell
.\setup.ps1
.\start.ps1
```

On the prepared demo computer only the second command is needed. Open the printed loopback URL. The default is http://127.0.0.1:8000/ and occupied ports are skipped. Stop with Ctrl+C.

Setup downloads the Python environment and frozen foundation models. The repository includes precomputed survey results, evaluation summaries and offline Adaption guidance. The custom heads, class prototypes, raw media, organizer inputs and embedding caches are excluded from Git. See [asset requirements](docs/README.md) before running the complete demo. No API key is required to serve the dashboard.

## Explore the four views

| View | What to inspect |
|---|---|
| Wildlife recognition | Perch v2 audio windows, SpeciesNet animal crops, native and local candidates, activity and uncertainty |
| Unknown discovery | Separate audio and image PCA views, HDBSCAN membership, outliers and review priorities |
| Ghost Population | Raw detections versus corrected occupancy, site heatmaps, joint loss and uncertainty |
| Field verification | 25 visits costing 30 units, including 11 northern, 6 central and 8 southern sites |

## What the evaluation showed

Across five whole-site CAL folds the temporal model achieved **0.0635 Brier score** versus **0.2550** for any detection. There are no BLIND labels. The 4,800 estimates describe presence and cannot establish animal counts.

Unfamiliar recall was 24/34 for audio and 90/117 for images. Known examples also triggered false alarms. Each modality produced one broad cluster with weak species agreement. Treat clusters as review queues. Cross-modal demonstration pairs use simulated site and time metadata.

## Implementation notes

## Prediction reliability and frozen features

See the [Phase 1B and 2A report](results/PHASE_1B_2A_REPORT.md) for measured results, sources, limitations and replay instructions. The recording candidates retain the Phase 1 peak ranking. Each candidate includes a mean over **every** window, top-five frequency and strongest interval. Raw peak logits are available for comparison. These rankings cannot establish simultaneous presence. Species calibration is pending for both models.

Use the offline extractor from the repository root after running `. .\scripts\env.ps1` in PowerShell. For example, run the following Python code with the project interpreter.

```python
from pathlib import Path
from backend.audio.perch_inference import Model
from backend.embeddings import cached
from backend.main import roots

record, vectors, hit = cached("audio", Path("samples/audio/bird.ogg"),
                              lambda: Model(roots["audio"]))
print(record["result"]["windows"][0]["start"], vectors.shape, hit)
```

For images import `Model` from `backend.image.speciesnet_inference`, use `"image"` for both keys and read `record["result"]["regions"]`. Each row corresponds to its window or retained animal region in list order. A blank image produces zero rows. For batches, pass a lazy singleton factory as in `scripts/pilot.py`. For direct extraction without persistence, use `model.extract(path)` to get predictions and a float32 array. Browser uploads remain temporary. Local cache metadata can contain source paths and labels. Keep it private.

## Start

```powershell
cd D:\OotyHacks\Canopy-System
.\start.ps1
```

Open the URL printed by the launcher. Stop with Ctrl+C. For the installation on this PC see [SETUP_REPORT.md](SETUP_REPORT.md).

For a fresh checkout, install **uv** and have **curl.exe** available on PATH. In the project folder run `.\setup.ps1` before starting. Setup downloads Python 3.11 if needed, creates `.venv`, installs the tested package versions and checks the model files. Internet access is required for missing downloads. Keep `.cache/UV_PYTHON_INSTALL_DIR` because it holds the interpreter. Settings in `scripts/env.ps1` put temporary files and caches under this project. The lab uses `scripts/lab.txt` and `scripts/locked.txt`. The repository's earlier requirements file is unrelated to this setup.

## Try it

Choose Audio Analysis or Image Analysis and drop a file or use Browse files. Select Analyse, then expand any window or region for detail. Replace accepts another file. History lasts until refresh or Clear history. Uploaded files are removed after each request. Smoke tests write local JSON under `results/`.

- **Audio** accepts WAV, MP3, FLAC and OGG up to 10 minutes, 8–192 kHz and eight channels. Browser playback depends on codec availability. The backend averages channels, resamples to 32 kHz and runs non-overlapping five-second windows with zero padding at the end. Timestamps exclude padding.
- **Image** accepts JPG, JPEG, PNG and WebP up to 24 megapixels. The decoder applies EXIF orientation. Toggle the green overlay to inspect the original. Every displayed box is an animal detection scoring at least 0.20. The official crop classifier provides per-region results when available. Its top five may differ from the final ensemble decision, which can select a broader taxon. With no qualifying animal box the UI shows no species.
- **Both** accept up to 64 MiB per file. One worker stays resident. Changing input type reloads the corresponding model on the next analysis. Ready means installed and available for loading. Loading covers processing too.
- **Robustness Testing** runs in the browser. Analyse the original, choose a setting, click Preview setting and analyse again to compare the leading predictions. Select Original and preview to reset. Audio previews use up to two minutes, browser decoding, mono 32 kHz PCM16 and optional −12 dB volume or RMS-scaled white noise or a looped recording at 20, 10, 5, 0 or −5 dB SNR. A common gain prevents clipping. White noise changes on each preview. Image options include dimming, blur, quarter dimensions, centre occlusion and contrast reduction. Synthetic outputs leave source files unchanged.

## Scores and sources

[Perch](https://github.com/google-research/perch) runs the TensorFlow SavedModel from [Kaggle CPU release 1](https://www.kaggle.com/models/google/bird-vocalization-classifier/TensorFlow2/perch_v2_cpu/1) in `models/audio/perch_v2`. The UI displays the native raw logit and a softmax score over all 14,795 classes for each window. Each recording score is that label's maximum window score, paired with the logit from the winning window. These scores are uncalibrated and recording scores need not sum to one. The pinned label file uses spaces in scientific names and single tokens or underscores for sound events. Both groups are ranked separately after softmax. Common names come from matching the supplied eBird codes to [Cornell's 2021 taxonomy](https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=csv&version=2021&cat=species). Unmatched labels keep the scientific name.

[SpeciesNet](https://github.com/google/cameratrapai) uses the [v4.0.3a crop bundle](https://www.kaggle.com/models/google/speciesnet/PyTorch/v4.0.3a/1) and the [MegaDetector file specified by its configuration](https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.1.pt). Both live in `models/image/speciesnet` with the original metadata. The detector filename is the URL sanitized by the package. Geofencing is disabled. Detection confidence measures the region's animal score. Classifier scores describe the crop. The final ensemble score reflects the package's decision.

## Diagnostics

- For missing files run `.\setup.ps1` again. If a model download was interrupted and extraction fails, remove only the affected incomplete archive under `.cache` and retry. Check access to Kaggle, GitHub, PyPI and eBird.
- Allow time for the first load after switching models. If a worker exits, close memory-intensive applications, restart and try a smaller file. For decoding errors, try PCM WAV or RGB JPEG.
- If port 8000 is occupied, check whether Canopy is already running. Use [health](http://127.0.0.1:8000/api/health), [model status](http://127.0.0.1:8000/api/models/status) or [API docs](http://127.0.0.1:8000/docs). POST a multipart field named `file` to `/api/predict/audio` or `/api/predict/image`.
- With the server running, execute `.\.venv\Scripts\python.exe scripts\smoke.py` in a second PowerShell window. Samples and model files are ignored by Git. For another checkout, save the [Perch test clip](https://raw.githubusercontent.com/google-research/perch/main/chirp/tests/testdata/21100_36_48.ogg) as `samples/audio/bird.ogg`, the [PyTorch photo](https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg) as `samples/images/dog.jpg` and the optional [University of Minnesota camera-trap example](https://raw.githubusercontent.com/google/cameratrapai/main/images/sample_image_oct.jpg) as `samples/images/armadillo.jpg`.
