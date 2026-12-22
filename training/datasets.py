"""Build deterministic manifests before any transformations."""
import json,sys,random
from collections import defaultdict,Counter
from pathlib import Path
from backend.embeddings import digest
from training.collect import groups
out=Path('results/phase_2b')
out.mkdir(exist_ok=True,parents=True)

def rows(kind):
    original=[]
    if kind=='audio':
        for f in [*Path('data/mammals').glob('*.json'),*Path('data/pilot/audio').rglob('*.json')]:
            r=json.loads(f.read_text())
            if r.get('kind')=='extra' or r['observation']==408662328:continue
            if f.parent.name=='mammals':
                r['source']=str(f.parent/r['source'])
                if r['kind']=='environment':
                    r['license']='ESC-10 CC BY 3.0'
                    r['attribution']=next(x for x in Path('data/mammals/ESC_LICENSE.txt').read_text(encoding='utf8').splitlines() if '['+f.stem.rsplit('-',1)[0]+'.ogg]' in x)
            r.setdefault('kind','bird')
            r['pilot']=True
            original.append(r)
    for f in sorted(Path('data/raw',kind).glob('*.json')):
        r=json.loads(f.read_text())
        if kind=='audio':r['source']=str(f.parent/r['source'])
        original.append(r)
    excluded=set()
    if kind=='image' and (out/'audio.json').exists():
        excluded={r['group'] for r in json.loads((out/'audio.json').read_text())}
    seen=set()
    common={}
    bylabel=defaultdict(list)
    for r in original:
        if r['group'] in excluded:continue
        h=digest(r['source'])
        assert h==r.get('sha256',h)
        if h in seen: continue
        seen.add(h)
        r.update(sha256=h,id=kind+'-'+str(r['observation']),modality=kind,effect='original')
        if kind=='image':
            r.update(dataset=r.get('dataset','Caltech Camera Traps'),reliability='research grade focal observation' if r.get('dataset') else 'camera annotation',status='empty' if r['kind']=='empty' else 'held' if r['split'].startswith('unknown') else 'known')
        else:
            env=r['kind']=='environment'
            r.update(dataset='ESC-50' if env else 'iNaturalist',reliability='clip category' if env else 'research grade focal observation',
                status='environment' if env else 'held' if r['kind'].startswith('unknown') else 'known')
            if env:r['common']=r['label']
            else:
                f=Path('.cache',r['label']+'.json')
                if f.exists() and r['label'] not in common:
                    taxa=json.loads(f.read_bytes())['results']
                    common[r['label']]=next((o['taxon'].get('preferred_common_name','') for o in taxa if o['taxon']['name']==r['label']),'')
                r['common']=common.get(r['label'],'')
            if r['status']=='held':
                r['split']=r['kind']
                r['kind']='bird' if r['label'].startswith(('Mimus','Cyanocitta')) else 'amphibian'
        bylabel[r['label']].append(r)
    rng=random.Random(1247)
    for label,items in sorted(bylabel.items()):
        if items[0].get('dataset')!='iNaturalist' or kind=='audio':rng.shuffle(items)
        if kind=='audio' and items[0]['status']!='held':
            items.sort(key=lambda x:x.get('pilot',False))
            n=max(2,round(len(items)*.15))
            for j,r in enumerate(items):
                r['split']='test' if j<n else 'validation' if j<2*n else 'train'
                if len(items)<12 or any(x.get('pilot') for x in items[:2*n]):
                    r.update(split='reserve',status='reserve')
        for r in items:
            r['category']='environmental' if r['kind'] in ('empty','environment') else 'biological'
            r['scientific']=label if ' ' in label and r['category']=='biological' else ''
            r.setdefault('session',str(r['observation']))
        yield from items

def validate(a):
    assert len({r['id'] for r in a})==len(a)
    assert len({r['sha256'] for r in a})==len(a)
    for field in ['group','session','observation']:
        seen={}
        for r in a:
            if field in r:assert seen.setdefault(r[field],r['split'])==r['split'],r
    known={r['label'] for r in a if r['status']=='known'}
    for s in ['train','validation','test']:
        assert {r['label'] for r in a if r['split']==s and r['status']=='known'}==known
    u,v=[{r['label'] for r in a if r['split']==s} for s in ['unknown_validation','unknown_test']]
    assert not (u&v or known&(u|v))
    print(Counter((r['status'],r['split']) for r in a))

if __name__=='__main__':
    kind=sys.argv[1]
    a=list(rows(kind))
    validate(a)
    extra=[r for r in a if kind=='image' and r['dataset']=='iNaturalist']
    a=[r for r in a if r not in extra]
    random.Random(1247).shuffle(a)
    a.extend(extra)
    if kind=='audio' and (out/'excluded.json').exists():
        excluded=json.loads((out/'excluded.json').read_text())
        a=[r for r in a if r['sha256'] not in excluded]
        validate(a)
    (out/(kind+'.json')).write_text(json.dumps(a,indent=1))
