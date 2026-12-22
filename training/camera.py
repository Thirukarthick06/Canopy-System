"""One frame per sequence, disjoint camera sites, normalized COCO xywh."""
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,random,zipfile,requests
from PIL import Image
from backend.embeddings import digest
root=Path('data/raw/image')
names={1:'Didelphis virginiana',3:'Procyon lotor',6:'Lynx rufus',9:'Canis latrans',16:'Felis catus',8:'Canis familiaris',10:'rabbit',7:'skunk',30:'empty'}
def plan():
    d=json.load(open('.cache/caltech_bboxes_20200316.json'))
    cats={x['id']:x['name'] for x in d['categories']}
    boxes=defaultdict(list)
    for a in d['annotations']: boxes[a['image_id']].append(a)
    with zipfile.ZipFile('.cache/cct.zip') as z: full=json.load(z.open(z.namelist()[0]))
    blank={a['image_id'] for a in full['annotations'] if a['category_id']==30 and a['image_id'] not in boxes}
    frames=d['images']+[x for x in full['images'] if x['id'] in blank]
    rng=random.Random(1247)
    sites=sorted({x['location'] for x in frames})
    rng.shuffle(sites)
    split=dict(zip(sites,['unknown_validation']*9+['unknown_test']*9+['validation']*20+['test']*20+['train']*len(sites)))
    rng.shuffle(frames)
    counts=Counter()
    seen=set()
    rows=[]
    for x in frames:
        i=x['id']
        ann=boxes[i]
        ids={a['category_id'] for a in ann} or {30}
        if len(ids)!=1 or x['seq_id'] in seen: continue
        c=ids.pop()
        if c not in names or (c==30 and i not in blank):continue
        s=split[x['location']]
        if c in (7,10):
            if s!=('unknown_validation' if c==7 else 'unknown_test'):continue
            n=110
        elif s.startswith('unknown'):continue
        elif c==30:
            if s=='train':continue
            n=55
        else:n=98 if s=='train' else 21
        if counts[c,s]>=n:continue
        counts[c,s]+=1
        seen.add(x['seq_id'])
        b=[[v/[x['width'],x['height']][j%2] for j,v in enumerate(a['bbox'])] for a in ann]
        rows.append(dict(observation=i,group='cct-'+x['location'],session=x['seq_id'],date=x['date_captured'],
            attribution=x['rights_holder'],license='CDLA Permissive 1.0',split=s,kind='empty' if c==30 else 'mammal',
            label=names[c],common=cats[c],boxes=b,source=str(root/x['file_name']),
            url='https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/'+x['file_name']))
    print(counts,flush=True)
    return rows

def fetch(r):
    p=Path(r['source'])
    if p.exists() and p.with_suffix('.json').exists():return True
    try:
        resp=requests.get(r['url'],timeout=40)
        resp.raise_for_status()
        p.write_bytes(resp.content)
        with Image.open(p) as im: im.load()
        r['sha256']=digest(p)
        p.with_suffix('.json').write_text(json.dumps(r))
        return True
    except Exception as e:print(p,str(e)[:100],flush=True);return False

if __name__=='__main__':
    root.mkdir(exist_ok=True,parents=True)
    rows=plan()
    Path('.cache/cct_plan.json').write_text(json.dumps(rows))
    with ThreadPoolExecutor(8) as pool: print(sum(pool.map(fetch,rows)))
