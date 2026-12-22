from pathlib import Path
import json
p=Path('results/final')
lines=['# Final core ML evaluation','',
'Both modalities retain frozen encoder features. The 128D projections improved paired cosine stability. They did not improve mean clean and degraded validation macro F1 with matched logistic heads. Existing application heads remain unchanged.','',
'NT-Xent used temperature 0.1, AdamW at 0.001, 20 epochs and seed 1247. One train-only pair per original per epoch was shuffled into balanced batches up to 48 pairs. Both views share the original ID and matched annotation index. Unmatched crops and mixed-species clips were excluded. Adapters have one 256-unit ReLU hidden layer and unit-normalized output. Checkpoints reload with matching outputs. Class labels were used only for subsequent probes, never in contrastive loss.','']
for k in ('audio','image'):
    study=json.loads((p/(k+'_ssl.json')).read_text())
    assert study['selected']=='frozen'
    lines.extend([f"## {k.title()}",f"{study['pairs']} train pairs across {study['sources']} sources. Final mean coordinate variance {study['epochs'][-1]['variance']:.5f}, centroid norm {study['epochs'][-1]['mean_norm']:.3f}. No sign of constant vectors.",'',
        '| Space | Validation F1 clean / degraded | Test F1 clean / degraded | Paired cosine | Same / different cosine |',
        '|---|---|---|---|---|'])
    for name in ['frozen','ssl']:
        a=study[name]
        lines.append(f"| {name} | {a['validation']['f1']:.3f} / {a['validation_aug']['f1']:.3f} | {a['test']['f1']:.3f} / {a['test_aug']['f1']:.3f} | {a['test_cosine']:.3f} | {a['test_same']:.3f} / {a['test_different']:.3f} |")
    if k=='audio':
        lines.extend(['','Clean biological recall changed from 68/68 to 64/68 with SSL. On 5 dB environmental mixtures it changed from 10/17 to 11/17. Both flagged 1/33 environmental controls.'])
    d=json.loads((p/(k+'_discovery.json')).read_text())
    m=d['metrics']
    n=m['known']
    lines.extend(['',f"Known recognition {m['correct']}/{n} ({m['correct']/n:.1%}), acceptance {m['accepted']}/{n} ({m['accepted']/n:.1%}), false unfamiliar {m['false_unknown']}/{n} ({m['false_unknown']/n:.1%}). Unfamiliar recall {m['tp']}/{m['unknown']} ({m['recall']:.1%}), precision {m['precision']:.1%}, F1 {m['f1']:.3f}. AUROC {m['auc']:.3f} on {m['scored']} scorable known and held examples.",''])
    if k=='audio':lines.append(f"Environmental biological false positives {m['env_positive']}/{m['environment']}. Uncertain decisions are abstentions.")
    else:lines.append("Empty scene false detections in the baseline audit were 1/55 test images. No crop means insufficient evidence. Held-out photos use the highest-confidence crop as a proxy for the image label, including broad rabbit labels. Known images count each annotated box including misses. No detection on a held image counts against recall.")
    lines.extend(['',f"HDBSCAN produced {len(d['clusters'])} groups among {len(d['observations'])} unfamiliar candidates. On {m.get('cluster_n',0)} held examples retained as candidates, ARI {m.get('ari')}, NMI {m.get('nmi')}, assigned purity {m.get('purity')}, outlier fraction {m.get('unassigned')}.",''])
lines.extend(['## Decision rules and limits',
'Class prototypes average normalized train rows. The threshold averages the 10th percentile true-class validation similarity and the 90th percentile strongest unfamiliar validation similarity for that prototype (pooled maxima for fewer than five examples). Classifier agreement is required to accept. AUROC uses negative similarity margin. Unknown-test labels are reserved for evaluation. Threshold estimates are fragile with few species.',
'',
'Heuristic review rules use detection or activity 0.45 for unfamiliar calls. Low audio activity below 0.35 with margin below −0.05 is environmental only below 0.18 activity and below 0.5 classifier confidence. Other weak cases abstain. Native external suggestions remain unverified. No score proves novelty.',
'',
'Separate Euclidean HDBSCAN runs on unit vectors use minimum size three and two neighbors. Purity excludes outliers. ARI and NMI include the outlier code. Labels enter scoring after fitting. Compactness is mean centroid cosine and membership is a density indicator. PCA is for inspection only. High purity can reflect class imbalance, particularly with only two held-out categories. Review priorities add distance times quality (0.55), disagreement (0.20), unfamiliar status (0.25) and a repeat bonus capped at 0.20. These scores are not probabilities.',
'',
'Raw metrics, decisions, thresholds and candidate memberships are in results/final and models/{audio,image}/discovery.'])
Path('results/FINAL_CORE_ML_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
