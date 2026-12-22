# Canopy Phase 1 setup report

Verified locally on Windows on 20 December 2026, branch `varun`. [Open the lab](http://127.0.0.1:8000/). The startup command is `.\start.ps1` from `D:\OotyHacks\Canopy-System`.

## Environment

D had 91.35 GiB free before installation. The Python launcher found Python 3.13.7 and uv-managed 3.14.0. The project uses CPython 3.11.15 in a D-drive virtual environment. The RTX 3050 reported 4,096 MiB VRAM, driver 591.44 and CUDA driver capability 13.1. Both models ran on CPU with CUDA hidden. No GPU execution or toolkit installation was attempted.

TensorFlow 2.20.0, PyTorch 2.8.0, torchvision 0.23.0, SpeciesNet 5.0.6, NumPy 2.1.3, ONNX 1.17.0, protobuf 5.29.6, SciPy 1.17.1, SoundFile 0.13.1, Pillow 13.0.0, FastAPI 0.168.3 and Uvicorn 0.58.0 shared one environment. See [resolved versions](scripts/locked.txt). The dependency check passed for all 124 packages. Model workers are isolated to release RAM between model types. No unresolved package conflicts were observed.

## Files on D

| Download | Archive bytes | Extracted bytes | Path |
|---|---:|---:|---|
| [Perch v2 CPU 1](https://www.kaggle.com/models/google/bird-vocalization-classifier/TensorFlow2/perch_v2_cpu/1) | 379,635,836 | 410,277,452 | `D:\OotyHacks\Canopy-System\models\audio\perch_v2` |
| [SpeciesNet v4.0.3a release 1](https://www.kaggle.com/models/google/speciesnet/PyTorch/v4.0.3a/1) | 209,008,825 | 231,272,287 | `D:\OotyHacks\Canopy-System\models\image\speciesnet` |
| [MegaDetector v5a.0.1](https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.1.pt) | Direct file | 280,767,041 | `D:\OotyHacks\Canopy-System\models\image\speciesnet\https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt` |

The classifier file `always_crop_99710272_22x8_v12_epoch_00148.pt` accounts for 224,393,837 bytes of the image bundle. The detector URL comes from its original info.json. One copy is present. Total model directory sizes including manifests and supplemental common names are 410,588,709 bytes for audio and 512,039,560 for images. The Kaggle API reported CPU 1 as equivalent to Perch v2 GPU 2. Direct public downloads preserved the original files. Initial slow transfers were retried with byte ranges. Setup rechecked local manifests and detector checksum without fetching weights again.

## Final API smoke run

Times in seconds. Processing includes file handling, switching, worker startup, loading and inference after multipart parsing. Audio inference measures TensorFlow calls. Image inference includes the native detector, crop classifier and ensemble pipeline. RSS is the worker's resident memory after prediction, excluding the browser and server. It is a snapshot, not a peak measurement.

| Input | Load | Preprocess | Inference | Processing | RSS MiB |
|---|---:|---:|---:|---:|---:|
| 2 s stereo WAV | 8.967 | 0.011 | 1.943 | 13.089 | 1381 |
| 11 s stereo FLAC | 0 | 0.020 | 1.179 | 1.206 | 1379 |
| 5 s stereo MP3 | 0 | 0.014 | 0.397 | 0.416 | 1363 |
| 10 s OGG | 0 | 0.017 | 0.792 | 0.813 | 1381 |
| Dog JPEG | 9.852 | 0.186 | 3.661 | 15.571 | 1916 |
| Two dogs WebP | 0 | 0.099 | 2.348 | 2.451 | 1958 |
| Blank PNG | 0 | 0.005 | 2.772 | 2.780 | 2321 |
| Armadillo JPEG | 0 | 0.050 | 3.008 | 3.060 | 2434 |
| OGG after switching back | 9.523 | 0.026 | 2.362 | 13.985 | 1381 |

## Findings and limits

- The SavedModel signature confirmed float32 input of 160,000 samples and 14,795 logits. The [model card](https://www.kaggle.com/models/google/bird-vocalization-classifier/TensorFlow2/perch_v2/2) specifies five seconds at 32 kHz. The test OGG was mono 16 kHz. Both asset columns matched the output width. There are 14,597 scientific labels and 198 sound events under the pinned naming convention. Cornell codes provided 9,705 common names.
- Short padding, three windows for 11 seconds, peak aggregation, consecutive calls and model switching passed. The original OGG returned Maned Duck (*Chenonetta jubata*) with peak softmax 0.17984 and raw logit 9.619. Its actual species was not independently verified.
- One dog box had detection score 0.9291. The classifier ranked domestic dog at 0.6113 and the ensemble chose genus *Canis* at 0.9911. Two copies yielded two boxes and distinct crop scores. The blank returned zero. The [camera-trap example](https://github.com/google/cameratrapai#animal-picture) yielded giant armadillo (*Priodontes maximus*) with detection 0.9656 and classification 0.9994. That sample already contains printed annotations. Only the live overlay can be hidden.
- Corrupt WAV and JPEG returned 422, unsupported extension returned 415, and uploads were empty after testing. Windows denied access to an initial sandbox-created temporary directory. Per-request folders now use random names and inherit project permissions. The server ran under the user's Windows account.
- Chrome checked both uploads, loading indicators, scores, overlay toggle, history clearing, invalid image handling, narrow layout, all preview modes and side-by-side results for white noise at 20 dB and Gaussian blur. Other SNR values were not individually benchmarked. Screenshots and API responses remain under `results/`.
- The first SpeciesNet load took 66.5 seconds during initial testing. Later loads were faster. No memory crash occurred in these runs. The 20% display threshold can hide low-confidence animals. These small samples test functionality only. Field accuracy, long-running stability and GPU performance remain unmeasured.
