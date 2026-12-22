# Canopy · Phase 1B and 2A

Local CPU evaluation on branch `varun`, 21 December 2026. The evaluation used the existing Python environment and local model files. No training, weight updates, alternate encoders, hackathon test data or remote Git actions were involved.

## Decision

**Keep both frozen models and proceed to dataset preparation.** Both interfaces returned genuine internal features and reproducible predictions. The clean nearest-neighbor test found the right species first for 6 of 8 bird recordings and 8 of 8 mammal images. This supports further development on labelled data. It establishes neither field accuracy nor reliable classification of previously unseen taxa.

| Question | Evidence and recommendation |
|---|---|
| Are Perch features suitable for preliminary downstream work? | Yes for this bird pilot. The average within-species cosine exceeded the between-species cosine by 0.102. Mammal audio and mixed-species recordings still need their own benchmark. |
| Are SpeciesNet features accessible and useful? | Yes. The frozen pooled vector is accessible before the dense classifier. The corresponding cosine difference was 0.284. |
| Do features retain information when native predictions miss? | Sometimes. The correct species appeared among the three nearest references in both clean audio disagreements, first in one. There were no clean image query disagreements from which to estimate recovery. Degraded image results below give limited evidence. |
| How stable are the representations? | Brightness reduction had little effect. Audio similarity fell as noise increased. Blur reduced image similarity and central occlusion disrupted detection. |
| Keep both models? | Yes, with separate feature spaces, independent evaluation and preserved native outputs. |
| Need a separate image discovery encoder? | No present evidence justifies adding one. This pilot did not evaluate novel-species discovery. |
| Ready for dataset preparation and lightweight classifiers? | Ready for data preparation and technically ready to prototype after approval. Build independent field splits first. The current pilot is too small for model selection or confidence calibration. No classifier has been trained. |

## Perch scoring and temporal evidence

The [Perch paper, species classification loss](https://arxiv.org/pdf/2508.04665#page=4) describes softmax cross-entropy. When a training example has k target classes each receives 1/k target mass. Multiple targets are supported during training, but a single softmax distributes a shared unit of mass. The [Google model card and example](https://www.kaggle.com/models/google/bird-vocalization-classifier/TensorFlow2/perch_v2/2) and the [Perch project](https://github.com/google-research/perch) distinguish the raw output from downstream scoring. The direct model returns logits. A high score for one label can suppress another in the same window. No validated independent presence probabilities or general detection thresholds were found. A plain sigmoid on the raw outputs is unsupported here and was not applied.

The [Hoplite CPU preset](https://github.com/google-research/perch-hoplite/blob/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/zoo/model_configs.py) specifies slope 0.97 and intercept −10. The [TensorFlow wrapper](https://github.com/google-research/perch-hoplite/blob/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/zoo/taxonomy_model_tf.py) returns adjusted logits. The [framing code](https://github.com/google-research/perch-hoplite/blob/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/zoo/zoo_interface.py) centres short input, takes full frames for longer input, subtracts the frame mean and normalizes peak magnitude to 0.25. The comparison script reproduces those operations with NumPy and the local SavedModel, using zeros for silent frames. It does not require installing Hoplite.

| Recording scoring method | Top species agrees with focal label | Leader changed from baseline |
|---|---:|---:|
| Legacy maximum window softmax across 14,795 classes | 16/24 | 0 |
| Maximum direct logit, same lab windows | 16/24 | 3 |
| Hoplite-style normalized frames and maximum adjusted logit | 16/24 | 4 |

Applying 0.97 × logit − 10 to identical inputs preserves the raw-logit order. Softmax preserves within-window order but its denominator varies across windows. The full Hoplite comparison also changes the frames and gain. There is no measured gain in focal-label agreement. See [rank-by-rank scores](pilot_audio_scoring.csv) for the 24 labelled recordings plus three diagnostics. Each row compares the same rank, which can correspond to different species.

The lab retains the original non-overlapping 5 s windows, zero-padded last window and maximum softmax ranking. Its five recording candidates now report peak, full-window arithmetic mean, appearance count, occurrence ratio and strongest interval. All windows receive equal weight, including partial windows. A class outside a window's top five still contributes its actual score. The logit beside the softmax peak belongs to that winning window. Maximum raw logits have a separate ranking. The 14,597 scientific names and 198 single-token sound events are separated using the pinned label-file convention after scoring the shared head. Events such as breathing are acoustic context, not species identifications. This naming convention needs review for future releases.

| User recording and candidate | Peak | Mean | Top-five frequency | Peak interval |
|---|---:|---:|---:|---|
| Short grunt · *Pelobates fuscus* | 0.830% | 0.830% | 1/1 | 0–2.04 s |
| Mixed · *Apus apus* | 38.451% | 9.015% | 2/6 | 5–10 s |
| Mixed · *Cervus elaphus* | 7.787% | 3.705% | 5/6 | 0–5 s |

The alternative preset led with *Hyla versicolor* on the short grunt. Both direct and alternative methods ranked swift and deer first and second on the mixed clip. Hoplite framing retained five complete windows there, versus six in the lab. Neither establishes concurrent vocalizations. These files were diagnostic only. The interface warns about uncertainty for both modalities, shows multiple audio candidates and retains broader image ensemble decisions. The existing 0.20 animal-box display cutoff is separate from species calibration. No new confidence threshold was fitted.

## Extraction and validation

### Perch v2 CPU release 1

The local model had one exported callable signature, `serving_default`. All tensors were float32. B denotes the variable batch dimension.

| Tensor | Shape | Use |
|---|---|---|
| inputs | B × 160000 | Mono 32 kHz waveform |
| embedding | B × 1536 | Native pooled vector saved per window |
| spatial_embedding | B × 16 × 4 × 1536 | Not cached |
| spectrogram | B × 500 × 128 | Not cached |
| label | B × 14795 | Raw predictions only |

The audio wrapper averages channels, applies polyphase resampling and returns the native embedding and label tensors from one forward call per window. It uses the exported inference signature with no optimization or gradient updates. Each row aligns to the corresponding window's actual start and end. The short and mixed deer clips returned 1 × 1536 and 6 × 1536 respectively.

### SpeciesNet v4.0.3a with package 5.0.6

The [official package](https://github.com/google/cameratrapai) loads a serialized PyTorch FX GraphModule with ONNX-converted operations via `torch.load`. The installed artifact is not TorchScript. Inspection found no public feature API or separate backbone feature method. The EfficientNetV2-M graph ends in global average pooling, squeeze, `SpeciesNet/dense/MatMul` and `SpeciesNet/dense/BiasAdd` for 2,498 labels. A temporary read-only forward hook on **`SpeciesNet/efficientnetv2-m/avg_pool/Mean_Squeeze__3825`** captures the 1,280 floats going into that matrix multiplication. The graph remains in evaluation mode with gradients disabled. The hook is removed even on failure. This exact module name and weight layout are version-specific.

The wrapper applies EXIF orientation and RGB conversion. MegaDetector v5a.0.1 supplies normalized xywh boxes. The official crop path uses integer pixel bounds, CHW float conversion, 480 × 480 resize without antialiasing, then HWC uint8 input with rescaling inside the graph. The single-thread pipeline classifies eligible detections in order, including nonanimals. We check feature count against all classified detections before selecting animal boxes at the lab's existing 0.20 threshold. Each retained row carries its crop index, box, detection score, raw top five and official ensemble decision in the aligned metadata. A no-crop image has an explicit empty (0, 1280) matrix and status.

### CPU measurements

| Original pilot sample | Audio | Image |
|---|---:|---:|
| Sources | 24 | 24 |
| Native rows | 99 windows | 31 animal regions |
| Mean extraction per source | 1.603 s | 3.401 s |
| Median extraction per source | 1.492 s | 2.961 s |
| Mean inference inside extraction | 1.574 s | 3.380 s |
| Process RSS range | 1,371–1,388 MiB | 1,911–2,520 MiB |
| Minimum within-vector standard deviation | 0.0613 | 0.2333 |

Times include preprocessing, inference and feature collection, excluding model construction, degradation and cache I/O. Audio averaged 0.389 s per window including shared work. Image extraction includes detection and classification of every eligible crop. Fixed-box controls took 0.36–0.44 s on average per condition. These are local runs with variable background load. RSS is sampled after extraction, not peak allocation or hook overhead.

All cached arrays passed float32, shape, finite and nonconstant checks. Each modality had 24 distinct original feature-array checksums. Uncached repeat passes on the 10 s OGG and two-dog WebP gave maximum absolute differences of zero. The OGG's two windows had cosine 0.717. The two nearly identical dog crops had cosine 0.992. Hooked and unhooked detection and prediction records matched exactly on the dog, two-dog and blank cases. Feeding the same two boxes back through official preprocessing reproduced the corresponding feature rows within tolerance.

## Pilot design

The local sample directories lacked enough independently labelled examples. We collected small CC0 and CC BY media from [iNaturalist research-grade observations](https://www.inaturalist.org/pages/help#quality). The sample CSVs include attribution, licence, URL, observation ID, contributor group, date, hash and split. The focal observation taxon supplies the label. No predicted labels were used as truth. These community labels were not independently verified by an expert and do not exhaust all sounds in a clip.

- Audio species were *Cardinalis cardinalis*, *Corvus brachyrhynchos*, *Cyanocitta cristata* and *Turdus migratorius*.
- Image species were *Odocoileus virginianus*, *Procyon lotor*, *Sciurus carolinensis* and *Vulpes vulpes*.
- We visually reviewed images. Two additional raccoon observations, 416468868 and 420107415, showed only tracks. They were retained as controls and replaced with animal observations before final analysis. One yielded no crop and one yielded an apparent detection despite no visible animal. Both are excluded from retrieval and pair statistics. One fox camera-trap image has a pre-existing graphic overlay. Mixed backgrounds, darkness, partial animals and contributor bias remain.
- Each modality used six independent observation IDs per species, four clean references and two held-out queries. All original file hashes and contributor IDs within each modality were distinct. No reference was an augmented copy, another window or another crop of a query. Undocumented shared capture sessions and possible overlap with foundation-model pretraining cannot be ruled out.
- The audio representation is the unit-normalized mean of unit-normalized window vectors. Images use the highest-detection-confidence animal crop for each original observation to avoid counting multiple boxes as independent samples. All native per-crop vectors are retained. This proxy may select the wrong animal in mixed scenes.
- Cosines use normalized copies within each modality. Recall@K means the fraction of queries with at least one same-species reference among the first K. The first-neighbor same-species rate equals Recall@1. The additional top-three fraction is the proportion of all three returned slots occupied by the query species. Eight queries mean one change moves recall by 12.5 percentage points.

## A. Species separation

All unordered clean-source pairs were used for this descriptive analysis. Pairs sharing observations are statistically dependent.

| Space | Same species, 60 pairs, mean ± SD | Different species, 216 pairs, mean ± SD | Same / different median |
|---|---:|---:|---:|
| Perch | 0.270 ± 0.157 | 0.168 ± 0.103 | 0.244 / 0.159 |
| SpeciesNet | 0.517 ± 0.140 | 0.233 ± 0.081 | 0.521 / 0.235 |

There is useful separation in both spaces with considerable audio overlap. The sampled species sets differ. These numbers cannot rank the two encoders against each other.

## B and C. Stability and held-out retrieval

Noise was uniform white noise, RMS-scaled after mono resampling with NumPy seed 1247 plus observation ID. The same noise direction was reused at all SNRs, with common gain against clipping and PCM16 encoding. Image controls used 45% brightness, a black centre rectangle 34% of width and height, and a 3 px Gaussian blur. Python mirrors the browser's gain and occlusion conventions for reproducible offline processing. The lab's interactive blur is 5 px. Only queries were modified.

| Audio | Mean cosine to original | Recall@1 | Recall@3 | Same fraction in top three |
|---|---:|---:|---:|---:|
| Original | — | 6/8 | 8/8 | 41.7% |
| 10 dB | 0.768 | 5/8 | 7/8 | 33.3% |
| 5 dB | 0.648 | 6/8 | 6/8 | 33.3% |
| 0 dB | 0.542 | 6/8 | 6/8 | 33.3% |

Audio similarity declined monotonically. The changing nearest neighbors on eight clips do not establish a monotonic recall curve. On clean observation 337730528 the native leader was *Pheucticus ludovicianus*, but the nearest recording matched the labelled *Turdus migratorius*. On 329641717 the labelled crow was retrieved within three, though the leading prediction was a squirrel. Other species might also be audible.

For images we reran detection on the degraded source, choosing the box with highest intersection over union against the selected clean box. An IoU below 0.50 counts as a failed spatial match. This is a pairing rule, not a species threshold. Fixed controls reuse the exact clean box on degraded pixels with the official crop path. Live re-detection similarities and neighbor fractions cover matched crops only. Both recall columns count failed matches as misses over all eight queries.

| Images | Matched | Mean cosine | Recall@1 | Recall@3 | Same fraction in top three when matched |
|---|---:|---:|---:|---:|---:|
| Original | 8/8 | — | 8/8 | 8/8 | 100% |
| Dim, re-detect | 8/8 | 0.970 | 8/8 | 8/8 | 100% |
| Dim, fixed | 8/8 | 0.971 | 8/8 | 8/8 | 100% |
| Occlusion, re-detect | 4/8 | 0.781 | 4/8 | 4/8 | 83.3% |
| Occlusion, fixed | 8/8 | 0.766 | 7/8 | 8/8 | 79.2% |
| Blur, re-detect | 7/8 | 0.594 | 6/8 | 7/8 | 90.5% |
| Blur, fixed | 8/8 | 0.568 | 7/8 | 8/8 | 91.7% |

All four occlusion failures were spatial mismatches. One blurred image produced no crop. Mean IoU among matches was 0.994 for dimming, 0.646 for occlusion and 0.868 for blur. On those same matched subsets the fixed-box cosines were 0.971, 0.789 and 0.614 respectively. Occlusion damaged region matching, while blur also changed features within a fixed crop. The clean ensemble returned exact focal names for 21/24 images, including 8/8 queries. Under blur the ensemble backed off to *Sciurus* on 416686150 while retrieval still found the labelled squirrel first. A broader taxon is not a wrong species claim. In the blurred raccoon case 417759900 the ensemble returned animal and the nearest reference missed. Retrieval cannot be assumed to correct all disagreements.

## D. PCA

[Audio PCA](pilot_audio_pca.png) shows overlapping groups. The first two axes explain 20.1% of variance. [Image PCA](pilot_image_pca.png) shows more distinct groups in this pilot and explains 29.3%. Each scatter uses centred original vectors and observation labels. PCA was used only for display. Retrieval used full dimensions.

## Regression, cache and reproduction

The existing smoke suite passed twice with live CPU inference, including WAV, MP3, OGG, FLAC, dog, two animals, blank, armadillo, model switching and temporary cleanup. Bad audio and image uploads returned 422 and an unsupported extension returned 415. Headless Chrome passed both upload paths, loading indicators, temporal results, all preview modes, overlays, original versus modified comparisons, history clearing, invalid image handling and narrow layout. A sandbox loopback timeout required restarting the test server under the Windows user account.

The offline cache stores original float32 NPY arrays and aligned JSON under `data/embeddings/perch_v2` and `data/embeddings/speciesnet`. Its key includes SHA-256 of original and actual input, pinned model and preprocessing settings, schema, degradation and fixed boxes. Metadata includes sample, source, optional truth, timings and array checksum. Fixed controls have no inferred detection or ensemble result. Uploads remain temporary and are never automatically persisted. Change the config or refresh the cache if model files are replaced in place. Replay with model construction forbidden verified **48 audio and 74 image cache hits** and reproduced the sample, pair and neighbor rows exactly.

From the project root in PowerShell, using the local pilot already on D, run the following.

```powershell
. .\scripts\env.ps1
& $python -m scripts.check_features audio
& $python -m scripts.check_features image
& $python -m scripts.pilot audio
& $python -m scripts.pilot image
& $python -m scripts.compare_perch
& $python -m scripts.verify_pilot
& $python -m scripts.pilot_summary
```

For the application run `.\start.ps1`, open [Canopy](http://127.0.0.1:8000), then run `.\.venv\Scripts\python.exe scripts\smoke.py` in another console. The collector is optional. Its API results can change over time. The CSVs and local source files define this specific run.

### Files

- Updated `backend/audio/perch_inference.py`, `backend/image/speciesnet_inference.py`, `frontend/lab.js`, `.gitignore` and `README.md`. Existing Phase 1 changes were preserved.
- Added `backend/embeddings.py`, `scripts/check_features.py`, `scripts/collect_pilot.py`, `scripts/compare_perch.py`, `scripts/pilot.py`, `scripts/verify_pilot.py` and `scripts/pilot_summary.py`.
- Added this report, two PCA plots, [retrieval summary](pilot_summary.csv), [scoring comparison](pilot_audio_scoring.csv), [audio samples](pilot_audio_samples.csv), [audio pairs](pilot_audio_pairs.csv), [audio neighbors](pilot_audio_neighbors.csv), [image samples](pilot_image_samples.csv), [image pairs](pilot_image_pairs.csv) and [image neighbors](pilot_image_neighbors.csv). Raw media, cached vectors and logs stay local and ignored.

## Next architecture and blockers

Keep the existing isolated CPU workers, a frozen extractor per modality, versioned original features and separate evaluation manifests. Preserve the native classification and detection outputs as auditable baselines. For the next dataset, group by recording session, camera, contributor and site before augmentation. Collect focal and background species annotations with timing, true negatives, mammal calls, and difficult near-neighbor taxa. Validate box matching and calibration on independent field data. No feature-access blocker remains. The primary limitations are the small and geographically narrow sample, incomplete audio labels, possible pretraining overlap and detector sensitivity. Wait for approval before fitting any model.
