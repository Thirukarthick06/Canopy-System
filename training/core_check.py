import json
from pathlib import Path
import numpy as np
from backend.discovery import apply,decide
for kind in ['audio','image']:
    cfg=json.loads(Path(f'models/{kind}/discovery/config.json').read_text())
    mat=np.array(cfg['prototypes'])
    np.testing.assert_allclose(np.linalg.norm(mat,axis=1),1,atol=1e-5)
    manifest=json.loads(Path(f'results/phase_2b/{kind}.json').read_text())
    train={r['label'] for r in manifest if r['status']=='known' and r['split']=='train'}
    val,test=[{r['label'] for r in manifest if r['split']=='unknown_'+s} for s in ['validation','test']]
    assert set(cfg['labels'])==train and not(train&val or train&test or val&test)
    assert decide(cfg,mat[0],cfg['labels'][0],.99,.99)['state']=='known'
    if kind=='image':
        result={'regions':[]}
        apply(kind,result,np.empty((0,1280)))
        assert result['open_set']['state']=='uncertain'
        assert decide(cfg,-mat[0],cfg['labels'][0],.2,.25)['state']=='uncertain'
    else:
        assert decide(cfg,mat[0],cfg['labels'][0],.99,.01)['state']=='uncertain'
    details=json.loads(Path(f'results/final/{kind}_discovery.json').read_text())
    decisions=json.loads(Path(f'results/final/{kind}_decisions.json').read_text())
    assert all(r['state']=='unfamiliar' and -1<=r['cluster'] for r in details['observations'])
    assert sum(r['state']=='unfamiliar' for r in decisions)==len(details['observations'])
    assert sum(r['status']=='held' for r in decisions)==sum(r['split']=='unknown_test' for r in manifest)
    print(kind,'PASS')
