# Final core ML evaluation

Both modalities retain frozen encoder features. The 128D projections improved paired cosine stability. They did not improve mean clean and degraded validation macro F1 with matched logistic heads. Existing application heads remain unchanged.

NT-Xent used temperature 0.1, AdamW at 0.001, 20 epochs and seed 1247. One train-only pair per original per epoch was shuffled into balanced batches up to 48 pairs. Both views share the original ID and matched annotation index. Unmatched crops and mixed-species clips were excluded. Adapters have one 256-unit ReLU hidden layer and unit-normalized output. Checkpoints reload with matching outputs. Class labels were used only for subsequent probes, never in contrastive loss.

## Audio
60 train pairs across 60 sources. Final mean coordinate variance 0.00739, centroid norm 0.238. No sign of constant vectors.

| Space | Validation F1 clean / degraded | Test F1 clean / degraded | Paired cosine | Same / different cosine |
|---|---|---|---|---|
| frozen | 0.944 / 0.862 | 0.867 / 0.838 | 0.787 | 0.332 / 0.149 |
| ssl | 0.811 / 0.749 | 0.796 / 0.651 | 0.841 | 0.396 / 0.030 |

Clean biological recall changed from 68/68 to 64/68 with SSL. On 5 dB environmental mixtures it changed from 10/17 to 11/17. Both flagged 1/33 environmental controls.

Known recognition 41/68 (60.3%), acceptance 45/68 (66.2%), false unfamiliar 20/68 (29.4%). Unfamiliar recall 24/34 (70.6%), precision 53.3%, F1 0.608. AUROC 0.838 on 102 scorable known and held examples.

Environmental biological false positives 1/33. Uncertain decisions are abstentions.

HDBSCAN produced 1 groups among 45 unfamiliar candidates. On 24 held examples retained as candidates, ARI -0.057096247960848286, NMI 0.029111327926158777, assigned purity 0.782608695652174, outlier fraction 0.041666666666666664.

## Image
107 train pairs across 107 sources. Final mean coordinate variance 0.00771, centroid norm 0.123. No sign of constant vectors.

| Space | Validation F1 clean / degraded | Test F1 clean / degraded | Paired cosine | Same / different cosine |
|---|---|---|---|---|
| frozen | 0.993 / 0.937 | 0.896 / 0.925 | 0.801 | 0.584 / 0.290 |
| ssl | 1.000 / 0.924 | 0.876 / 0.881 | 0.867 | 0.416 / 0.090 |

Known recognition 96/122 (78.7%), acceptance 103/122 (84.4%), false unfamiliar 14/122 (11.5%). Unfamiliar recall 90/117 (76.9%), precision 86.5%, F1 0.814. AUROC 0.919 on 236 scorable known and held examples.

Empty scene false detections in the baseline audit were 1/55 test images. No crop means insufficient evidence. Held-out photos use the highest-confidence crop as a proxy for the image label, including broad rabbit labels. Known images count each annotated box including misses. No detection on a held image counts against recall.

HDBSCAN produced 1 groups among 104 unfamiliar candidates. On 90 held examples retained as candidates, ARI -0.03233977324771706, NMI 0.01472479875958866, assigned purity 0.8295454545454546, outlier fraction 0.022222222222222223.

## Decision rules and limits
Class prototypes average normalized train rows. The threshold averages the 10th percentile true-class validation similarity and the 90th percentile strongest unfamiliar validation similarity for that prototype (pooled maxima for fewer than five examples). Classifier agreement is required to accept. AUROC uses negative similarity margin. Unknown-test labels are reserved for evaluation. Threshold estimates are fragile with few species.

Heuristic review rules use detection or activity 0.45 for unfamiliar calls. Low audio activity below 0.35 with margin below −0.05 is environmental only below 0.18 activity and below 0.5 classifier confidence. Other weak cases abstain. Native external suggestions remain unverified. No score proves novelty.

Separate Euclidean HDBSCAN runs on unit vectors use minimum size three and two neighbors. Purity excludes outliers. ARI and NMI include the outlier code. Labels enter scoring after fitting. Compactness is mean centroid cosine and membership is a density indicator. PCA is for inspection only. High purity can reflect class imbalance, particularly with only two held-out categories. Review priorities add distance times quality (0.55), disagreement (0.20), unfamiliar status (0.25) and a repeat bonus capped at 0.20. These scores are not probabilities.

Raw metrics, decisions, thresholds and candidate memberships are in results/final and models/{audio,image}/discovery.