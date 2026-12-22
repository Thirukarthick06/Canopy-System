# Canopy · final hackathon implementation

**Decision.** Retain frozen wildlife features, route unfamiliar evidence to human review and investigate survey reliability alongside occupancy. The strongest measurable improvement was in occupancy inference on held-out CAL sites. Unknown clusters did not reliably recover biological species.

## Recognition and discovery

The FastAPI lab decodes each input once per analysis. Isolated CPU workers switch between Perch v2 (1,536D, unit mean over five-second windows) and MegaDetector plus SpeciesNet 4.0.3a (1,280D per animal region). The original closed-set audio MLP, activity logistic head and augmented image logistic head remain separate from native outputs. Inference reuses the same features. Inputs are temporary. Offline test galleries are precomputed and do not store uploads.

The [dataset report](PHASE_2B_3A_REPORT.md) and [manifests](phase_2b/) document iNaturalist observation-level audio, ESC-50 environmental recordings and Caltech Camera Traps boxes plus held-out images. The known benchmark uses 450 audio recordings across 15 taxa and 831 camera images across six. Environmental controls, empty frames, reserves and held species are disjoint from species training. ESC-50 noncommercial conditions apply. No additional foundation weights or large new datasets were collected.

Twenty epochs of source-aware contrastive training used 60 audio pairs and 107 matched crop pairs. The 256 → 128 adapters improved paired cosine similarity from .787 to .841 for audio and .801 to .867 for images. Average clean and degraded validation macro F1 with logistic probes favored the original features (.903 vs .780 audio, .965 vs .962 image). Frozen features therefore drive prototypes, decisions and clustering. Both adapters and probes remain available for inspection.

| Clean internal test | Audio | Images |
|---|---:|---:|
| Known correct including rejections | 41/68 (60.3%) | 96/122 (78.7%) |
| Known accepted | 45/68 | 103/122 |
| Known falsely flagged unfamiliar | 20/68 | 14/122 |
| Unfamiliar recall | 24/34 (70.6%) | 90/117 (76.9%) |
| Unfamiliar precision | 53.3% | 86.5% |
| Unfamiliar F1 | .608 | .814 |
| AUROC, scorable inputs | .838 | .919 |

Class-specific cosine thresholds use known and unfamiliar validation data only. Classifier agreement is required for acceptance. Activity and localization evidence can trigger abstention. One of 33 environmental clips was flagged as biological and five were uncertain. Held images use the strongest detected region as a proxy for the frame, with missing crops counted against recall. A native external candidate is a suggestion outside local coverage.

HDBSCAN produced one broad cluster per modality (36 of 45 audio candidates and 102 of 104 images). Adjusted Rand indices on retained held-out examples were −.057 and −.032. Neither cluster is evidence of a new species. Gallery priority combines distance, quality, disagreement and recurrence. See [core report](FINAL_CORE_ML_REPORT.md) and [raw results](final/) for variance, calibration, activity, separation, outliers and clustering metrics.

## Evidence and Adaption

Verified uploads can be compared in the current browser session at the same site within 15 minutes. Each score is weighted by its own activity or detector confidence. An agreement uses the mean of the two products. Disagreement priority uses their minimum. Only accepted species are compared as strong candidates. The two embedding spaces remain separate. Different taxa can co-occur.

No verified cross-modal wildlife pairs were available. The three demonstration pairs use real outputs with explicitly synthetic site/time. The first pair agrees on coyote although its image is labelled dog. The second has coyote and dog predictions. The last has two coyote labels. These are diagnostic illustrations. No synthetic Ghost ID maps to these taxa.

One authenticated [Adaption Adaptive Data](https://docs.adaptionlabs.ai/runbooks/adaptive-data-app-walkthrough/) job succeeded using the official Python SDK 0.21.0. Ten generic text prompt/completion pairs were submitted. The pre-run estimate was one credit. Actual billing was not independently measured. Ten enhanced completions were downloaded. Six reviewed recommendations are stored in [the offline guidance library](final/adaption.json) with an export digest. The dashboard chooses guidance for weak evidence, environmental signals, clusters, modal conflict, likely loss and observation bias. No raw media, site identifiers or ground truth were sent. This workflow adapts review text. It does not generate observations, fit ecological parameters or make a live model call on each result. Local rule text is the fallback. Organizer acceptance of this usage remains for the judges to decide.

## Ghost Population

The supplied participant PDF specifies CAL-only development, offline processing, budget 30 and two sites per region. Data are organizer-supplied synthetic surveys. After exact deduplication and normalization 51,992 of 57,600 sensor reports were eligible. Zero effort and missing outcomes contribute no evidence. Logistic detection and false-positive models condition on the known state during CAL fitting. A two-state forward-backward model combines repeated report likelihoods with habitat-dependent initial occupancy, persistence and colonization. Endpoint loss uses the joint posterior. Uncertainty combines state entropy with 20 whole-site bootstrap refits.

Five-fold grouped CAL Brier scores were .2550 for any detection, .2073 habitat only, .0907 independent correction and .0635 temporal inference. Temporal ROC-AUC was .973 and F1 .913. Joint loss ROC-AUC was .945. No BLIND labels were used. The 4,800 predictions cover 2,400 CAL and 2,400 BLIND cells. The latter yield 332.9, 328.8, 301.7 and 281.7 expected occupied site-species combinations. These are not animal counts. BLIND accuracy is unavailable.

Across BLIND pairs, 86 probable losses and 25 apparent declines warrant different follow-up. SITE-026 / SP02 had a 1.4% loss estimate despite falling reports. SITE-088 / SP03 had 99.4% estimated loss with comparable sensitivity. NORTH had the highest final mean uncertainty and CENTRAL the largest estimated drop. SOUTH saw raw reports increase while estimated false positives also rose. Sensor likelihoods are aligned by site, species and wave within this dataset only. There were 339 conflicting directional comparisons.

[Field plan](ghost_population/field_verification_plan.csv) · 30/30 units, 14 BLIND and 11 CAL sites. Site IDs below omit the SITE- prefix.

- NORTH (11) · 002, 004, 015, 026, 047, 055, 062, 064, 077, 114, 115
- CENTRAL (6) · 018, 040, 041, 080, 084, 105
- SOUTH (8) · 009, 023, 031, 068, 081, 088, 096, 099

The MILP and feasible greedy baseline tied at 10.4569 utility. Alternative weights retained 24 sites. This heuristic reflects conservation-weighted loss, uncertainty, trend disagreement, potential information and weak coverage. See [Ghost Population report](GHOST_POPULATION_REPORT.md) for thresholds, assumptions, [quality audit](ghost_population/data_quality_report.json), [model validation](ghost_population/validation.json) and [complete occupancy](ghost_population/occupancy_predictions.csv).

## Verification and operation

- Adapter reloads, disjoint splits, prototypes, abstentions, cluster membership and held counts passed. No classifier retraining occurs at startup.
- Duplicate and missing-value tests, withheld-site perturbation, exhaustive hidden-state path comparisons, complete keys, probability bounds, real costs and regional constraints passed.
- The original HTTP checks passed audio formats, image switching, two detections, blank frames and invalid uploads. API checks covered filtering, media, invalid parameters and missing or incompatible evidence. Chrome with external page requests blocked passed four views, mobile width checks, spectrogram, box toggle, all five live examples, synthetic comparisons and offline guidance.
- The app requires retained project assets including media for examples, model binaries and generated results. From PowerShell run `cd D:\OotyHacks\Canopy-System` then `.\start.ps1`. Use the printed loopback URL. Port 8000 is preferred and occupied ports are skipped. Follow the [demo guide](../DEMO_GUIDE.md).

Offline reconstruction from the prepared files uses `. ./scripts/env.ps1` and `& $python -m MODULE`. Run training.held_features separately with audio and image, training.contrast, training.discover separately with audio and image, training.core_report and training.core_check. Then run backend.ghost.occupancy, backend.ghost.plan and backend.ghost.check. Run training.smoke with --browser using installed Chrome and the cached Playwright dependency. No online Adaption rerun is required. Preserve the current artifacts before repeating training.

Main limitations include few unfamiliar validation species, uncertain crop-to-observation labels, noisy background calls, small contrastive sets, clustering dominated by single broad groups, retrospective inference, incomplete parameter uncertainty and possible correlation among repeated visits. Use these outputs for prioritization and field verification.
