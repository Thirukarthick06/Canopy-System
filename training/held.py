"""Separate research-grade image observations for future species holdouts."""
import json,time,requests
from training.camera import root,fetch,ThreadPoolExecutor
from pathlib import Path

def collect():
    used={json.loads(p.read_text())['group'] for p in Path('data/pilot/image').rglob('*.json')}
    existing=[json.loads(p.read_text()) for p in root.glob('inat-*.json')]
    used.update(r['group'] for r in existing)
    for name,split in [('Bison bison','unknown_validation'),('Equus quagga','unknown_test')]:
        saved=[r for r in existing if r['label']==name]
        if len(saved)>=80:continue
        for page in range(1,11):
            p=Path('.cache',f'held-{name}-{page}.json')
            if not p.exists():
                time.sleep(2)
                res=requests.get('https://api.inaturalist.org/v1/observations',params=dict(
                    taxon_name=name,quality_grade='research',photo_license='cc-by,cc0',per_page=100,
                    order_by='id',page=page),timeout=50)
                res.raise_for_status()
                p.write_bytes(res.content)
            batch=[]
            for o in json.loads(p.read_bytes())['results']:
                g=o['user']['id']
                accepted={name,'Bos bison'} if name=='Bison bison' else {name}
                if g in used or ' '.join(o['taxon']['name'].split()[:2]) not in accepted:continue
                item=next((i for i in o['photos'] if i['license_code'] in ('cc-by','cc0')),None)
                if not item:continue
                url=item['url'].replace('/square.','/medium.')
                if not url.lower().split('?')[0].endswith(('.jpg','.jpeg')):continue
                used.add(g)
                batch.append(dict(dataset='iNaturalist',observation=o['id'],group=g,date=o['observed_on'],
                    attribution=item['attribution'],license=item['license_code'],split=split,kind='mammal',
                    label=name,common=o['taxon'].get('preferred_common_name',''),boxes=[],
                    source=str(root/('inat-'+str(o['id'])+'.jpg')),url=url))
                if len(batch)+len(saved)>=80:break
            with ThreadPoolExecutor(5) as pool:saved.extend(r for r,ok in zip(batch,pool.map(fetch,batch)) if ok)
            if len(saved)>=80:break
        print(name,len(saved),flush=True)

if __name__=='__main__':collect()
