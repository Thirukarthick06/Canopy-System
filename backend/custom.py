"""Closed-set models on frozen features. No thresholds or unknown decisions."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np

def unit(x):
    lengths=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(lengths).all() or (lengths==0).any():
        raise ValueError('Invalid embedding')
    return x/lengths

def mlp(dim,n):
    from torch import nn
    return nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Dropout(.2),
                         nn.Linear(256,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,n))

def probabilities(model,x):
    if hasattr(model,'predict_proba'):
        return model.predict_proba(x)
    import torch
    with torch.inference_mode():
        return model(torch.from_numpy(x.astype(np.float32))).softmax(1).numpy()

def restore(path,dim,n):
    if path.suffix=='.pt':
        import torch
        model=mlp(dim,n)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return model.eval()
    import joblib
    return joblib.load(path)

@lru_cache(maxsize=2)
def bundle(kind):
    folder=Path('models',kind,'custom')
    metadata=json.loads((folder/'metadata.json').read_text())
    labels=metadata['classes']
    return labels,restore(folder/metadata['selected'],metadata['dimension'],len(labels)),(
        restore(folder/'biological_classifier.joblib',1536,2) if kind=='audio' else None)

def attach(kind,result,features):
    if not len(features) or not Path('models',kind,'custom','metadata.json').exists():return
    labels,model,bio=bundle(kind)
    x=unit(features)
    if kind=='audio':x=unit(x.mean(axis=0,keepdims=True))
    for item,p in zip([result] if kind=='audio' else result['regions'],probabilities(model,x),strict=True):
        item['custom']=[dict(label=labels[j],score=float(p[j])) for j in np.argsort(-p)[:5]]
        if item['top']:
            item['disagreement']=item['custom'][0]['label']!=item['top'][0]['scientific']
    if bio is not None:
        result['biological']=float(bio.predict_proba(x)[0,1])
