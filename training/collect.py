"""Selective audio downloads. Reuse phase 2A metadata and download checks."""
from scripts import mammal_collect as mc
from pathlib import Path
import csv,json,requests,time
from concurrent.futures import ThreadPoolExecutor

groups={
'mammal':'Canis latrans|Canis lupus|Vulpes vulpes|Sciurus carolinensis|Tamiasciurus hudsonicus|Cervus elaphus|Zalophus californianus|Alouatta palliata',
'bird':'Cardinalis cardinalis|Turdus migratorius|Corvus brachyrhynchos|Cyanocitta cristata|Zenaida macroura|Bubo virginianus|Strix varia|Poecile atricapillus',
'amphibian':'Pseudacris crucifer|Lithobates catesbeianus|Anaxyrus americanus',
'insect':'Microcentrum rhombifolium|Pterophylla camellifolia',
'unknown_validation':'Mimus polyglottos|Hyla versicolor',
'unknown_test':'Cyanocitta stelleri|Anaxyrus fowleri'}
raw=Path('data/raw/audio')
def collect():
    raw.mkdir(parents=True,exist_ok=True)
    mc.ROOT=raw
    old=[json.loads(p.read_text()) for base in ['data/mammals','data/pilot/audio',raw] for p in Path(base).rglob('*.json')]
    used={r['group'] for r in old}
    ids={r['observation'] for r in old}
    def take(rows,n):
        with ThreadPoolExecutor(5) as pool:
            while rows and n>0:
                batch,rows=rows[:n],rows[n:]
                n-=sum(pool.map(mc.sound,batch))
        print('missing',n,flush=True)
    credits=Path('data/mammals/ESC_LICENSE.txt').read_text(encoding='utf8').splitlines()
    rows=[]
    for r in csv.DictReader(open('.cache/esc50.csv')):
        name=r['filename']
        group='freesound-'+r['src_file']
        if r['category'] not in ['rain','sea_waves','crackling_fire','wind','thunderstorm','engine','vacuum_cleaner','washing_machine','train'] or group in used: continue
        credit=next((x for x in credits if '['+name[:-7]+'.ogg]' in x),'')
        if not credit: credit=next((x for x in credits if '['+name.rsplit('-',1)[0]+'.ogg]' in x),'')
        if not credit: continue
        used.add(group)
        rows.append(dict(label=r['category'],source=name,group=group,observation=name,url=mc.BASE+'audio/'+name,license='CC BY 3.0' if r['esc10']=='True' else 'ESC-50 CC BY-NC 3.0',kind='environment',attribution=credit))
    print('noise',len(rows),flush=True)
    take(rows,220-sum(r['kind']=='environment' for r in old if 'kind' in r))
    for k,taxa in groups.items():
        for t in taxa.split('|'):
            mc.TAXA[t]=40
            try:
                rows=[]
                need=(40 if k in ['bird','mammal'] else 28)-sum(r['label']==t for r in old)
                if need<=0:continue
                for r in more(t,need):
                    if r['group'] in used or r['observation'] in ids: continue
                    used.add(r['group'])
                    r['kind']=k
                    rows.append(r)
                print(t,len(rows),flush=True)
                take(rows,(40 if k in ['bird','mammal'] else 28)-sum(r['label']==t for r in old))
            except Exception as e: print(t,e,flush=True)

def more(t,need):
    import urllib.parse
    for page in range(2,7):
        p=Path('.cache')/f'{t}-{page}.json'
        if not p.exists():
            time.sleep(1.5)
            resp=requests.get('https://api.inaturalist.org/v1/observations',params=dict(
                taxon_name=t,quality_grade='research',sound_license='cc0,cc-by,cc-by-sa',
                per_page=100,order_by='id',page=page),timeout=50)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        obs=json.loads(p.read_bytes())['results']
        for o in obs:
            if ' '.join(o['taxon']['name'].split()[:2])!=t or o['id'] in mc.EXCLUDE:continue
            for m in o['sounds']:
                url=m.get('file_url') or ''
                ext=Path(urllib.parse.urlsplit(url).path).suffix.lower()
                if ext not in ('.mp3','.wav','.ogg','.flac') or m['license_code'] not in ('cc0','cc-by','cc-by-sa'):continue
                yield dict(label=t,source=str(o['id'])+ext,group=o['user']['id'],observation=o['id'],
                    media=m['id'],url=url,license=m['license_code'],attribution=m['attribution'],date=o['observed_on'])
                break
        if len(obs)<100:return

if __name__=='__main__': collect()
