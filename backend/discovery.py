"""Offline decisions relative to the local gallery only."""
from pathlib import Path
import json
import numpy as np
from backend.custom import unit

def space(x,config):
    if config.get('projection'):
        for weight,bias in config['projection']:
            x=x@np.asarray(weight).T+np.asarray(bias)
            if len(bias)==256:x=np.maximum(x,0)
    return unit(x)

def decide(cfg,x,leader,prob,quality,native=None):
    scores=space(x,cfg)@np.asarray(cfg['prototypes']).T
    j=int(scores.argmax())
    closest=cfg['labels'][j]
    peak=float(scores[j])
    cut=cfg['thresholds'][j]
    margin=peak-cut
    agree=leader==closest
    audio=cfg['kind']=='audio'
    reasons=[]
    if not audio and quality<.45:
        state='uncertain'
        reasons.append('Weak localization')
    elif audio and quality<.35 and margin<-.05:
        state='environment' if quality<.18 and prob<.5 else 'uncertain'
        reasons.append('Weak activity and prototype support')
    elif margin>=0 and agree:
        state='known'
    elif margin<0 and quality>=.45:
        state='unfamiliar'
        reasons.append('Below local acceptance threshold')
    else:
        state='uncertain'
    if not agree:reasons.append('Classifier and prototype disagree')
    if audio and quality<.5:reasons.append('Low activity score')
    if state=='known' and audio and quality<.35:state='uncertain'
    factors=dict(distance=round(.55*max(0,1-peak)*quality,4),disagreement=.2*int(not agree),unfamiliar=.25*int(state=='unfamiliar'))
    return dict(state=state,closest=closest,similarity=peak,threshold=cut,quality=quality,
        reasons=reasons,external=native if native and native not in cfg['labels'] else None,
        priority=sum(factors.values()),factors=factors)

def apply(kind,result,features):
    path=Path('models',kind,'discovery','config.json')
    if not path.exists():return
    cfg=json.loads(path.read_text())
    if kind=='image' and not len(features):
        result['open_set']={'state':'uncertain','reasons':['No detection does not establish absence']}
        return
    x=unit(features)
    if kind=='audio':x=unit(x.mean(0,keepdims=True))
    for row,v in zip([result] if kind=='audio' else result['regions'],x,strict=True):
        custom=row['custom'][0]
        row['open_set']=decide(cfg,v,custom['label'],custom['score'],result.get('biological',row.get('confidence')),
            row['top'][0]['scientific'] if row['top'] else None)
