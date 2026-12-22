"""Check source groups, hashes, variant parents, index and holdouts."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import soundfile as sf
from PIL import Image
from training.datasets import out,validate
from backend.embeddings import digest,CONFIG,cached
index=Path('data/embeddings/baseline')

def audit(kind):
    rows=json.loads((out/(kind+'.json')).read_text())
    validate(rows)
    src={r['id']:r for r in rows}
    seen={}
    content={}
    count=Counter()
    groups=defaultdict(Counter)
    for r in rows+json.loads((out/(kind+'_aug.json')).read_text()):
        file=Path(r['source'])
        assert r['sha256']==digest(file) and r['license'] and r['url']
        assert seen.setdefault(r['sha256'],r['split'])==r['split']
        if r['effect']=='original':
            groups[r['label']][r['split']]+=1
            if kind=='audio':
                samples,sr=sf.read(file,dtype='float32')
                assert np.isfinite(samples).all()
                h=hashlib.sha256(samples.tobytes()).hexdigest()
                assert content.setdefault(h,r['split'])==r['split'],r['id']
            else:
                with Image.open(file) as im: im.verify()
        else:
            for parent in r['parents']:
                assert src[parent]['status'] in ('known','environment') and src[parent]['split']==r['split']
        if r['split'] not in ('train','validation','test'):continue
        mode='clean' if r['effect']=='original' else 'aug'
        p=index/(r['id']+'.json')
        if not p.exists():
            count['missing']+=1
            continue
        a=json.loads(p.read_text())
        if count[mode+'_processed']<5:
            def unavailable():
                raise AssertionError('Unexpected encoder load during cache replay')
            rec,vectors,hit=cached(kind,file,unavailable,original=r.get('original'),degradation=r['effect'])
            assert hit and rec['key']==a['key'] and vectors.shape==(a['count'],CONFIG[kind]['dimension'])
            count['replay_hits']+=1
        count[mode+'_processed']+=1
        count[mode+'_vectors']+=a['count']
        count[mode+'_hits']+=int(a['hit'])
        count[mode+'_missed_boxes']+=a['matches'].count(None)
        if r['status']=='known' and not a['count']:count[mode+'_no_detection']+=1
        if kind=='audio':
            raw=np.load(index.parent/'perch_v2'/(a['key']+'.npy'))
            v=np.load(index/(a['key']+'.npy'))
            u=(raw/np.linalg.norm(raw,axis=1,keepdims=True)).mean(axis=0)
            np.testing.assert_allclose(v,u/np.linalg.norm(u),atol=1e-6)
    print(dict(count))
    (out/(kind+'_audit.json')).write_text(json.dumps(dict(summary=count,splits=groups),indent=1))
    assert not count['missing']

def inventory():
    # Individual input manifests above carry the complete training provenance.
    rows=[]
    for base in ['data/pilot','data/mammals','data/raw','samples','.codex-attachments','D:/dataset']:
        for path in Path(base).rglob('*'):
            if path.suffix.lower() not in ('.mp3','.wav','.flac','.ogg','.jpg','.jpeg','.png','.webp'):continue
            rows.append(dict(path=str(path),hash=digest(path),bytes=path.stat().st_size))
    used={}
    for k in ['image','audio']:
        for r in json.loads((out/(k+'.json')).read_text()):
            used[r['sha256']]=r['split']
    for row in rows:row['use']=used.get(row['hash'],'diagnostic or excluded')
    (out/'inventory.json').write_text(json.dumps(rows,indent=1))
    print(Counter(r['use'] for r in rows))

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='inventory':inventory()
        else:audit(k)
