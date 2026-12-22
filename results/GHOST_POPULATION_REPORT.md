# The Ghost Population

## Decision brief

Prioritize NORTH for observation uncertainty and CENTRAL for possible loss. In SOUTH, higher reported activity coincides with higher false-positive estimates. Verify before concluding recovery. The data are supplied synthetic detector outputs. Neither Perch nor SpeciesNet produced them.

| Region | Raw W0 → W3 | Mean detection given presence | Mean false positive | Corrected occupancy | W3 entropy in bits |
|---|---|---|---|---|---:|
| NORTH | .165 → .092 | .278 → .155 | .038 → .051 | .513 → .444 | .459 |
| CENTRAL | .175 → .118 | .281 → .208 | .038 → .055 | .546 → .436 | .342 |
| SOUTH | .173 → .197 | .287 → .308 | .038 → .093 | .538 → .512 | .294 |

These averages weight each site-species cell equally. The [regional table](ghost_population/regional_trends.csv) includes CAL, BLIND and pooled summaries. Use a single scope and species when summing expected occupied sites. The ALL rows count expected occupied site-species combinations. They are not animal abundance estimates.

## Data quality

The [audit](ghost_population/data_quality_report.json) records normalized values, missingness, invalid fields and duplicate classes. Exact duplicates accounted for 104 of 5,864 surveys, 1,037 of 58,637 detector rows and 12 of 492 habitat rows. There were no remaining conflicting keys. The fallback excludes conflicting surveys and masks conflicting detector or habitat measurements. Authoritative identity conflicts abort the run. Joins enforce cardinality.

Of 5,760 unique surveys, 443 had zero effort, 57 lacked duration and 34 reported negative or excessive active time. Another 268 active survey-species opportunities lacked reported outcomes. Only 51,992 of 57,600 contributed likelihood. Missing reports and inactive visits contribute no evidence. Invalid indices (110 condition and 15 habitat values), 455 invalid detector scores and 135 negative event counts were masked. The supplied reports remain distinct from detector scores and counts. No cell lacks all evidence. Survey-level provenance is local in data/ghost_population/survey_history.csv.

The site file does not specify split membership. Complete reference coverage identifies 60 CAL sites with 40 labels each. Another 60 have none. Each region contains 20 of each. The [prediction table](ghost_population/occupancy_predictions.csv) has 4,800 distinct keys (120 sites × 10 species × four waves) and no true occupancy column. Its CAL rows use a full CAL fit and are not independent validation predictions.

## Inference and evaluation

Five region-stratified folds hold out 12 complete CAL sites each. Every fit estimates numeric means, scaling and missingness effects only from its eligible training rows. Protocol categories are fixed. L2 logistic regressions (C 0.15) separately estimate detection when present and false positives when absent. Predictors include modality, species and sensor interactions, suitability, time of day, firmware, active duration, active fraction, rain, obstruction and noise. Reports are targets. Current scores and counts never enter the predictors. Conditional probabilities are clipped to [.001,.999].

A pooled ecological model uses region, species, elevation, initial canopy and isolation and wave-specific habitat. Separate initial, persistence and colonization regressions use W0 and consecutive CAL pairs, with habitat changes for transitions. No prior BLIND occupancy is supplied. Binary report log-likelihood ratios are summed by cell. Each outer training set reserves 12 sites internally to choose a likelihood power among 0.5, 0.75 and 1 by Brier score. Two outer folds used 0.75, three used 1. The final CAL-only selection used 1. Residual within-site dependence is possible.

Scaled two-state forward-backward inference gives retrospective smoothed occupancy. Propagating both starting-state rows through all transitions and emissions gives joint W0-present/W3-absent loss and W0-absent/W3-present gain. They can include intermediate reversals. Transition columns are model probabilities conditional on previous state. W0 transitions are undefined. The endpoint fields repeat on each wave for convenience. Use [one row per pair](ghost_population/local_loss_predictions.csv) for aggregation.

| CAL prediction | Brier ↓ | Log loss ↓ | ROC-AUC | AP | Accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Any valid detection | .2550 | 9.1911 | .746 | .665 | .745 | .783 |
| Habitat only | .2073 | .6033 | .739 | .715 | .683 | .675 |
| Independent detection correction | .0907 | .2909 | .946 | .953 | .870 | .865 |
| Temporal smoothing | .0635 | .2076 | .973 | .976 | .914 | .913 |
| Joint loss, 600 pairs | .0655 | .2139 | .945 | .801 | .910 | .716 |
| Detection given presence | .1666 | .5077 | .720 | .480 | .764 | .310 |
| False positive given absence | .0487 | .1969 | .664 | .103 | .948 | .000 |

Accuracy and F1 use 0.5. The naive binary predictions incur extreme log loss on errors. False positives are rare, so the zero F1 at 0.5 underscores why these estimates are used in a likelihood. In the middle temporal calibration bin, mean probability was .504 and observed prevalence .556 (108 cells). False-positive Brier scores were .035 and .080 on audio F1 and F2 firmware, and .038 and .080 on camera F1 and F2. These associations cannot isolate firmware causality. See [calibration and sensor metrics](ghost_population/validation.json), [out-of-fold occupancy](ghost_population/cal_oof.csv) and [loss validation](ghost_population/cal_loss_oof.csv).

BLIND expected occupied site-species combinations are 332.9, 328.8, 301.7 and 281.7. No BLIND accuracy can be measured. Among 600 BLIND pairs, 86 were flagged for probable loss, 45 for recovery, 25 for apparent decline, 11 for apparent increase, 240 for stable endpoints and 193 remained inconclusive.

## Sensor comparison

For each site, species and wave, the dashboard partitions the same observation log likelihood ratio by modality. Positive values support presence. A contribution of at least +1 or at most −1 is a heuristic directional signal. Of 4,800 histories, 661 had both modalities supporting presence, 583 had both favoring absence, 339 had conflicting directional evidence and 3,217 were weak or mixed. The comparison adds no second likelihood term. This is wave-level alignment, not proof of simultaneous events.

## Interpretation and verification

Review flags are heuristic. Loss or gain ≥ .70 takes precedence. Apparent shifts require a raw move of at least .15 and detection reliability moving the same way by at least .035, corresponding transition risk ≤ .25 and corrected movement at most .10 in that direction. Stable endpoints require loss plus gain below .15, absolute change below .10 and W3 entropy below .50. Remaining cases are inconclusive. No flag establishes causation.

- SITE-026, SP02 (BLIND NORTH) dropped from 50% to 11.1% reported. Detection sensitivity halved. Corrected presence stayed at 98.6% in W3, with only 1.4% joint loss.
- SITE-088, SP03 (BLIND SOUTH) fell from 36.4% reported to zero with sensitivity near .30 in both waves. The joint loss estimate was 99.4%, with bootstrap 5th–95th percentiles 99.0–99.7%. Repeat in the field.
- SITE-096, SP05 (BLIND SOUTH) rose from 33.3% to 54.5% reported while corrected occupancy remained near one.

Entropy describes uncertainty about state. Twenty whole-CAL-site bootstrap refits provide parameter variation at fixed likelihood power. Percentiles are exploratory, not coverage guarantees. Verification utility uses min–max normalized site means of conservation-weighted loss (40%), W3 entropy (20%), absolute raw versus corrected change gap (15%), hypothetical W3 information gain (15%) and unavailable W3 opportunities (10%). Information gain assumes an independent verification test with sensitivity .90 and false-positive rate .02. These are planning assumptions. Entropy and information overlap. Utility is not a probability.

The [binary MILP plan](ghost_population/field_verification_plan.csv) spent 30/30 on 25 unique sites (14 BLIND, 11 CAL). NORTH has 11, CENTRAL 6 and SOUTH 8. Utility 10.4569 tied the feasible greedy strategy starting with two cheapest sites per region and adding by utility per cost. Increasing uncertainty and information weights to 30% and 20% and reducing risk to 25% retained 24 sites. See [all priorities](ghost_population/investigation_priorities.csv) and [comparison](ghost_population/optimization.json).

Checks passed for duplicates, missing evidence, held-site label perturbation, grid completeness, probabilities, actual costs and regional constraints. An exhaustive sum over 16 state paths on sampled histories matched the smoother and joint endpoint probabilities. Reproduce from the project root with the project interpreter using modules backend.ghost.occupancy, backend.ghost.plan and backend.ghost.check in that order.
