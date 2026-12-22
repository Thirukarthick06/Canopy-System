# Canopy — Dataset preparation and lightweight baselines

## Decision

Keep the frozen encoders and native predictions available. The selected custom audio MLP did worse on the internal test split than Perch restricted to the same 15 species. A more diverse independent validation set is the next priority. These results measure a small internal benchmark, with possible foundation-model pretraining overlap. No held-out species were scored or used for model selection.

## Dataset and split

| Original files | Train | Validation | Internal test | Unknown validation | Unknown test | Reserve |
|---|---:|---:|---:|---:|---:|---:|
| Audio focal species | 314 | 68 | 68 | 28 | 34 | 43 |
| Environmental audio | 154 | 33 | 33 | 0 | 0 | 0 |
| Camera animals and held-out wildlife | 587 | 126 | 118 | 87 | 117 | 0 |
| Empty camera scenes | 0 | 55 | 55 | 0 | 0 | 0 |

Of 689 new audio files with accepted headers, one training frog clip failed full decoding and was excluded. Two more download candidates had invalid headers. Some MP3s reported recoverable frame errors. The 775 original audio entries include 87 pilot sources. Of those, 60 known and 12 environmental clips went to training and 15 went to reserve. Earlier image pilots had observation labels without verified animal boxes and remain diagnostic, as do personal examples. No exact file duplicate or decoded audio duplicate was admitted across splits. Matching hashes cannot exclude every edited repost.

- **Known audio** includes coyote, red fox, eastern gray squirrel and American red squirrel (143), seven bird species (207), three amphibians (79) and one katydid (21). Wolf, red deer, mantled howler, California sea lion, black-capped chickadee and greater anglewing lacked sufficient independent material. Full names and per-class splits are in [audio audit](phase_2b/audio_audit.json).
- **Known images** cover Virginia opossum, northern raccoon, bobcat, domestic cat, domestic dog and coyote. We downloaded 992 camera frames, including 42 multi-box known frames and 110 labelled empty scenes. One cat training download failed. We sampled one frame per sequence, kept camera locations disjoint and excluded mixed-category annotations. All boxes are normalized xywh. There was no deliberate balancing by lighting or distance.
- **Reserved holdouts** include northern mockingbird for audio validation and Steller's jay and Fowler's toad for audio testing. Images include American bison (76) for validation and plains zebra (77) for testing, plus broad camera categories skunk (11) and rabbit (40) respectively. The latter two lack exact species labels. Seven of 160 downloaded iNaturalist photos were excluded for contributor overlap. Bos bison observations are recorded as Bison bison. Holdouts remain outside model fitting, augmentation and any future training pool.
- **Groups** use one iNaturalist contributor per accepted observation, one ESC Freesound source per clip and separate camera locations. The audio split was stratified before augmentation, with old pilot clips assigned to training or reserve. The image split used disjoint site pools with class quotas. Seed 1247. Audio and image groups were checked for contributor overlap. Site and background overlap in public recordings cannot be ruled out.

### Sources and use

[Audio](phase_2b/audio.json), [image](phase_2b/image.json) and [inventory](phase_2b/inventory.json) manifests record actual selections. [iNaturalist](https://www.inaturalist.org/) research-grade focal labels use CC0, CC BY and CC BY-SA media with attribution per row. These are observation labels and do not establish uninterrupted calls or absence of other species. The [ESC-50](https://github.com/karolpiczak/ESC-50#license) environmental set includes 81 ESC-10 clips under CC BY 3.0 and 139 other clips under CC BY-NC 3.0. Respect the noncommercial restriction. The nine categories are rain, waves, fire, wind, thunderstorm, engine, vacuum cleaner, washing machine and train. Animal categories were excluded. Incidental background calls cannot be ruled out. The activity model can learn differences between recording sources.

[Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps/) uses CDLA Permissive 1.0. Credit Sara Beery, Grant Van Horn and Pietro Perona, *Recognition in Terra Incognita*, ECCV 2018. We used the full-resolution image collection and published boxes, with our own site split. No official hackathon test data was used.

## Method

- Perch v2 CPU yielded 1,536 features per five-second window. Each recording uses a unit-normalized mean of unit window vectors. No window labels were assigned. The cache contains 2,220 original windows and 871 variant windows, with native outputs and times. All 670 eligible originals and 199 variants succeeded, with 72 original cache hits and ten additional replay checks. One variant per selected recording used seeded white noise (10, 5 or 0 dB), 0.1 gain, environmental interference or bird interference (5 dB). Same-split parent IDs are in the [audio variant manifest](phase_2b/audio_aug.json). Biological mixtures stayed out of species training and metrics.
- MegaDetector localized animals at the existing 0.20 detection threshold. SpeciesNet 4.0.3a produced 1,280 pooled features per retained crop. We matched annotations to detections one-to-one by descending IoU, minimum 0.50. Only matched crops receive supervised labels. No synthetic features replace misses. End-to-end scores count each annotated animal once, including missed and poorly localized animals. Unmatched extra detections are outside the classification denominator. Empty controls separately measure false detections. [Image variants](phase_2b/image_aug.json) use 45% brightness, 3-pixel blur, a centered 34% occlusion or quarter width and height.
- Logistic regression used class balancing, unit features and validation selection between C = 1 and 10. PyTorch MLPs used 256 and 128 hidden units, ReLU, 20% dropout, inverse-frequency cross-entropy, AdamW at 0.001, batch 32, 25 epochs maximum and patience five. Each model was also trained with limited degradation. We selected by mean clean and degraded validation macro F1 on valid features with a 0.01 preference for logistic regression. Saved probability outputs were checked against reloads. No test-based reselection.
- Native unrestricted scores use peak softmax across Perch windows or raw SpeciesNet crop classifier scores. SpeciesNet ensemble decisions are preserved separately in cached native results. Restricted rankings filter the same forward-pass scores by exact scientific names before taking top candidates. All known classes have native matches. Nearest uses the first three distinct species in cosine order against clean training embeddings. All heads see the same eligible test inputs. Accuracy, macro precision, recall, F1, weighted F1, top three, per-species metrics and sparse confusion matrices are in [audio metrics](phase_3a/audio_metrics.json) and [image metrics](phase_3a/image_metrics.json). Each truth row lists predicted counts, including outside labels and misses.

## Audio results

| Method | Validation F1 clean / degraded | Test F1 clean / degraded | Correct clean / 68 | Correct degraded / 63 |
|---|---|---|---:|---:|
| Native unrestricted | .855 / .814 | .833 / .799 | 52 | 45 |
| Native restricted | .930 / .913 | .887 / .863 | 60 | 55 |
| Nearest | .853 / .800 | .779 / .643 | 53 | 42 |
| Logistic | .944 / .862 | .867 / .838 | 59 | 53 |
| MLP, selected | .968 / .877 | .798 / .755 | 54 | 50 |
| Logistic with variants | .944 / .854 | .881 / .851 | 60 | 54 |
| MLP with variants | .968 / .841 | .838 / .801 | 57 | 53 |

The MLP won validation but generalized less well. Augmented logistic regression was the strongest custom audio head on this test, tying restricted Perch on clean accuracy and trailing by one degraded result. Both heads improved on degraded test F1 with augmented training, while validation did not support that gain. Degraded audio omits five biological mixtures, so the clean and degraded denominators differ.

Selected clean accuracy by group was 15/22 mammals, 27/31 birds, 10/12 amphibians and 2/3 insects. On degraded clips it was 11/17, 27/31, 10/12 and 2/3 respectively. The five test bird-over-mammal mixtures ranked the mammal first in all cases. This does not establish simultaneous identification.

The balanced binary logistic model used 314 biological and 154 environmental training examples. Clean biological recall was 68/68 on validation and 68/68 on test. Both environmental sets gave 1/33 false positives (3.0%). Recall fell to 17/20 on validation mixtures and 10/17 on test mixtures with 5 dB environmental interference. It took 0.018 seconds to fit and saved to 13,167 bytes. This score cannot identify unknown species.

See [individual predictions](phase_3a/audio_predictions.json) and [fit times and model sizes](phase_3a/audio_training.json). Clean logistic regression took 0.22 seconds and the clean MLP 4.89 seconds including framework warm-up. Their single-input head times averaged 0.15 and 0.24 ms respectively, excluding encoding.

## Image results

All 941 originals and 362 variants completed without extractor errors. The original images produced 913 crops, with 864 matches among 875 annotated animals. Nine known images had no detection. The variants produced 371 crops, with 42 missed boxes and 23 known images without detections. There were no prior image cache hits on this new dataset. Ten replay checks passed. See [image audit](phase_2b/image_audit.json) for the split by label.

| Method | Validation F1 on matched crops, clean / degraded | Test end-to-end F1 clean / degraded | Correct clean / 122 | Correct degraded / 122 |
|---|---|---|---:|---:|
| Native unrestricted | .987 / .894 | .895 / .818 | 106 | 89 |
| Native restricted | 1.000 / .942 | .895 / .826 | 108 | 95 |
| Nearest | .984 / .928 | .886 / .842 | 107 | 96 |
| Logistic | .993 / .937 | .885 / .864 | 107 | 99 |
| MLP | .993 / .919 | .901 / .849 | 109 | 97 |
| Logistic with variants, selected | .993 / .937 | .876 / .864 | 106 | 99 |
| MLP with variants | .993 / .936 | .869 / .864 | 105 | 99 |

The selected logistic head recognized 106/119 matched clean crops (89.1%) and 99/107 matched degraded crops (92.5%). Including misses gives 106/122 (86.9%) and 99/122 (81.1%) across the same 118 source images. The apparently higher conditional accuracy on degraded crops reflects a different subset of animals surviving detection. Detector or localization misses rose from 3 to 15. The degraded misses comprised seven occluded, five blurred, three darkened and zero quarter-resolution examples. Empty scenes triggered animal detections on 6/55 validation and 1/55 test images. Empty controls have no supervised animal class.

The clean-trained MLP had the highest clean test F1. The selected augmented logistic model gained four correct degraded results over restricted SpeciesNet but lost two on clean data. Clean-trained logistic regression also got 99 degraded animals correct. There is no clear image benefit from augmented training. Small test groups share camera sites, so individual animals cannot be assumed statistically independent.

The selected image model trained on 720 matched examples including variants in 0.113 seconds, used 62,807 bytes and averaged 0.104 ms per crop. Clean logistic regression and MLP took 0.091 and 2.525 seconds to fit. See [image predictions](phase_3a/image_predictions.json) and [training details](phase_3a/image_training.json). Head times exclude file decoding, encoder inference and model loading. Training durations include validation search or early stopping. Raw prediction files retain encoder times per input, repeated for annotations from the same image.

## Architecture recommendation

Keep the two feature spaces separate. Use the selected custom heads for comparison and keep native results visible. Neither modality demonstrates a consistent gain over a restricted pretrained head. The clean audio MLP and augmented image logistic model remain selected by validation, even where another model scored better on the test set. Gather more independent mammals, environmental mixtures and difficult camera sites. Reassess model selection across grouped validation folds and keep a fresh final test set.

The frozen pipeline is operational. **Defer Phase 3B training** until the unlabelled pool, held-out exclusions, licence constraints and evaluation protocol are reviewed. No self-supervised training, fine-tuning, open-set decisions or additional encoders were used.

## Regression and local use

The original HTTP smoke suite ran on an isolated loopback server with additional custom-output assertions. WAV, FLAC, MP3 and OGG requests passed. Dog, two-animal WebP, blank PNG, armadillo and a switch back to audio passed. Bad audio and image bytes returned 422 and a text upload returned 415. A headless Chrome run checked both upload tabs, native and custom rendering, activity and temporal evidence, boxes and the visibility toggle. The test server shut down after the checks.

The joint inventory has 1,920 admitted originals including reserves and holdouts. Source groups, original hashes, split membership, variant ancestry, held-out separation and model reloads passed checks. Cache records own the raw per-window or per-crop predictions and features. The per-recording audio vectors and crop matches live under data/embeddings/baseline. Each prediction file includes cache keys. The native and custom UI outputs share one encoder call per input. The closed-set model always ranks its available species and cannot establish presence or novelty.

From the repository root with the existing local media and environments, use the saved manifests for replay. The collection scripts make new selections from changing public sources. Regenerating manifests can change membership. The training commands below replace local custom models, so retain a copy first when comparing runs.

~~~powershell
. ./scripts/env.ps1
foreach ($kind in 'audio','image') {
    & $python -m training.extract $kind --all
    & $python -m training.audit $kind
    & $python -m training.train $kind
}
& $python -m training.smoke --browser
~~~

Browser verification uses the existing cached Playwright Core and Chrome. For the API suite alone omit the browser flag. Run `.\start.ps1` and open [Canopy](http://127.0.0.1:8000/). The selected heads and fit metadata live under models/audio/custom and models/image/custom. Raw data, feature arrays and model binaries are local and ignored by Git.
