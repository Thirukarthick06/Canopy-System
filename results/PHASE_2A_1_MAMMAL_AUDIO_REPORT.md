# Phase 2A.1 — Mammalian audio validation

**Option B — Retain frozen Perch provisionally.** The nearest reference matched 14 of 17 mammal queries, including seven of eight native top-label misses. Adding bird and environmental references reduced that to 9 of 17. Prioritize independent field recordings of the target mammals and competing bird calls before deciding whether an additional encoder is worthwhile. No training or encoder changes were made.

## Evidence and split

The [source manifest](mammal_sources.csv) records observation IDs, links, attribution, licences, source groups, hashes, split, native outputs and cache keys. The main set contains 51 [iNaturalist](https://www.inaturalist.org/) research-grade recordings from separate contributors (38 CC BY, 11 CC0, two CC BY-SA). Five species have nine recordings each and red deer has six. Limited independent licensed material prevented a balanced test of lion, leopard, elephant and donkey. The results cannot establish performance for those species.

We reused 24 bird recordings across four species and added 12 [ESC-10 sounds](https://github.com/karolpiczak/ESC-50#license) under CC BY 3.0, four each of rain, sea waves and crackling fire. Four single references and seven personal examples were reserved for diagnostics. No test-set data were used.

The seeded split (1247) assigned two thirds per mammal species to references (34) and one third to queries (17). No shared contributor groups or duplicate files crossed splits. Observation labels may omit secondary calls. Different contributors could still capture similar locations or animals.

Each five-second window uses native mono 32 kHz preprocessing. We cached 269 float32 vectors of length 1536 for the 51 primary recordings, with timestamps and native predictions. Each recording vector is the unit-normalized mean of unit-normalized window vectors. CPU extraction took 95.2 seconds summed across the primary set (median 1.63 seconds per recording, excluding startup and cache I/O).

## Separation and retrieval

Mean cosine similarity was **0.308** for same-species mammal pairs (195) and **0.126** across mammal species (1,080), a gap of **0.182**. Mammal–bird averaged 0.114 (1,224), mammal–environment 0.069 (612) and bird–environment 0.059 (288). Pairs share recordings. Low group means can conceal strong individual matches. See [pairs](mammal_pairs.csv) and [distributions](mammal_separation.csv).

Recall@k counts queries with at least one matching species among the first k recordings by cosine. Native agreement uses the legacy maximum window softmax ranking. The native model searches 14,795 labels while retrieval here has six possible species. These are diagnostic results from one split, not estimates of general classification accuracy.

| Species | References | Native first | Recall@1 | Recall@3 |
|---|---:|---:|---:|---:|
| Coyote | 6 | 3/3 | 2/3 | 3/3 |
| Gray wolf | 6 | 0/3 | 3/3 | 3/3 |
| Red deer | 4 | 1/2 | 1/2 | 1/2 |
| Eastern gray squirrel | 6 | 2/3 | 3/3 | 3/3 |
| American red squirrel | 6 | 2/3 | 2/3 | 3/3 |
| Red fox | 6 | 1/3 | 3/3 | 3/3 |
| Total | 34 | 9/17 (53%) | 14/17 (82%) | 16/17 (94%) |

Random ranking without replacement gives expected Recall@1 of 17.0% and Recall@3 of 43.7%, averaged over actual query class sizes. Native top five included the label for 13/17 queries. Retrieval recovered 7/8 native first-place misses but lost two native hits. Coyote matched wolf and red squirrel matched gray squirrel, both recovered within three. One deer matched coyote and missed the top three. See [query results](mammal_retrieval.csv).

With all 36 controls added to the gallery, Recall@1 fell to 9/17 (53%) and Recall@3 stayed at 16/17 (94%). All five new first-place errors matched American crow recordings. This [stress test](mammal_distractors.csv) shows why a mammal-only gallery overstates reliability in a mixed soundscape.

## Robustness

Only queries changed. References stayed clean. Each condition used the same 17 queries and the existing seeded white-noise utility used the same noise realization across SNRs for each recording.

| Query condition | Mean cosine to original | Recall@1 | Recall@3 |
|---|---:|---:|---:|
| Original | 1.000 | 14/17 (82%) | 16/17 (94%) |
| 10 dB | 0.813 | 8/17 (47%) | 11/17 (65%) |
| 5 dB | 0.711 | 6/17 (35%) | 10/17 (59%) |
| 0 dB | 0.585 | 7/17 (41%) | 10/17 (59%) |
| Window centering and peak 0.25 | 0.961 | 11/17 (65%) | 16/17 (94%) |
| Spectral reduction | 0.958 | 12/17 (71%) | 16/17 (94%) |

Even at 10 dB, a relatively high mean cosine did not preserve nearest-neighbor ordering. One additional hit at 0 versus 5 dB is too little evidence for a reversal. White noise cannot represent all field conditions. The Hoplite-style variant retained native window boundaries. Spectral reduction subtracted the per-bin 15th percentile magnitude with a gain floor of 0.5. Both variants ran separately on originals. Neither improved clean first-place retrieval. Keep native preprocessing. See [variants](mammal_robustness.csv) and [counts](mammal_summary.csv).

## Personal recordings

[Diagnostic results](mammal_diagnostics.csv) used 34 mammal references plus one each for lion, Asian elephant, African bush elephant and [donkey by Félix Blume](https://commons.wikimedia.org/?curid=36086627). These examples lack verified ground truth and the gallery is imbalanced.

| File cue | Native first | Nearest reference |
|---|---|---|
| Deer grunt | Pelobates fuscus | Red deer |
| Mixed deer and bird | Common swift | Donkey, red deer second |
| Pixalphantom lion | Leopard | Red deer |
| Pwlpl lion | Lion | Red deer |
| Donkey | Whiskered tern | Donkey |
| Elephant | Red deer | Donkey, African bush elephant third |
| Frog | Pseudacris regilla | Donkey, no frog reference available |

The grunt and donkey matches support further evaluation. Both lion examples failed retrieval, including one correct-looking native result. A single recording mean cannot establish which calls overlap. The frog illustrates that the closest available reference may be irrelevant.

## Reproduction and next decision

From the project root with the local inputs retained, run in PowerShell

~~~powershell
. ./scripts/env.ps1
& $python -m scripts.mammal_audio --offline
& $python -m scripts.verify_mammals
~~~

The collector is scripts/mammal_collect.py. The manifest fixes the measured sample set since public search results can change. Remove the offline flag to compute missing cache entries. Audio and raw vectors remain local. Next, expand target-species coverage and repeat with site-separated recordings, bird competition and realistic field noise. Keep Phase 2B gated on approval.
