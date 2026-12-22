"""Resume extraction from frozen manifests. Keep a separate recording/crop index."""
from pathlib import Path
import sys,json,traceback
from functools import lru_cache
import numpy as np
from scripts.pilot import unit,iou
from backend.embeddings import cached,digest
from backend.main import roots

out=Path('data/embeddings/baseline')
out.mkdir(parents=True,exist_ok=True)

@lru_cache(maxsize=1)
def load(kind,labels):
    if kind=='audio':
        from backend.audio.perch_inference import Model
        m=Model(roots[kind])
        m.benchmark_labels=labels
    else:
        from backend.image.speciesnet_inference import Model
        m=Model(roots[kind])
        cl=m.pipeline.classifier
        mapping={' '.join(v.split(';')[4:6]).capitalize():i for i,v in cl.labels.items()}
        ids=[mapping[s] for s in labels]
        def capture(module,args,logits):
            for row in logits.detach().cpu().numpy():
                m.ranks.append([labels[j] for j in np.argsort(-row[ids])])
        m.net.register_forward_hook(capture)
        original=m.extract
        def extract(path):
            m.ranks=[]
            result,x=original(path)
            for region in result['regions']:
                region['restricted']=m.ranks[region['crop_id']]
            return result,x
        m.extract=extract
    return m

def run(kind,rows):
    labels=tuple(sorted({r['label'] for r in json.loads(Path('results/phase_2b',kind+'.json').read_text()) if r['status']=='known'}))
    for j,r in enumerate(rows):
        if r['split'] not in ('train','validation','test'):continue
        path=Path(r['source'])
        try:
            assert digest(path)==r['sha256']
            rec,x,hit=cached(kind,path,lambda:load(kind,labels),original=r.get('original'),
                sample_id=r['id'],degradation=r['effect'],label=r['label'])
            result=rec['result']
            if kind=='audio':
                v=unit(unit(x).mean(axis=0))
                np.save(out/(rec['key']+'.npy'),v)
                candidates=[result]
                matches=[0]
            else:
                candidates=result['regions']
                # Greedy one-to-one matching. No labels on unmatched detector boxes.
                pairs=sorted([(iou(a,b['bbox']),i,k) for i,a in enumerate(r['boxes']) for k,b in enumerate(candidates)],reverse=True)
                matches=[None]*len(r['boxes'])
                for score,i,k in pairs:
                    if score>=.5 and matches[i] is None and k not in matches:matches[i]=k
            info=dict(id=r['id'],key=rec['key'],hit=hit,count=len(x),matches=matches,
                      extraction_s=rec['extraction_s'],native_s=result['inference_s'])
            dest=out/(r['id']+'.json')
            if dest.exists() and json.loads(dest.read_text())['key']==rec['key']:continue
            dest.write_text(json.dumps(info))
            print(j,r['id'],len(x),matches,flush=True)
        except Exception:
            traceback.print_exc()
            print('FAILED',r['id'],flush=True)

if __name__=='__main__':
    kind=sys.argv[1]
    for suffix in (['','_aug'] if '--all' in sys.argv else ['_aug'] if '--aug' in sys.argv else ['']):
        run(kind,json.loads(Path('results/phase_2b',kind+suffix+'.json').read_text()))
