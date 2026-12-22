"""Read-only local evidence API. No web service or retraining dependency."""
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from typing import Literal
import csv,json
from fastapi import APIRouter,HTTPException,Query,Body
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,AwareDatetime

router=APIRouter(prefix='/api')
ghost=Path('results/ghost_population')
final=Path('results/final')
Kind=Literal['audio','image']
Region=Literal['NORTH','CENTRAL','SOUTH']
Split=Literal['CAL','BLIND']

@lru_cache(maxsize=36)
def read(path):
    if not path.is_file():raise HTTPException(503,'Run the offline preparation step for '+path.name)
    if path.suffix=='.json':return json.loads(path.read_text(encoding='utf8'))
    def parse(v):
        if not v:return None
        if v in ('True','False'):return v=='True'
        try:return float(v)
        except ValueError:return v
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [{k:parse(v) for k,v in r.items()} for r in csv.DictReader(f)]

def filtered(rows,**filters):
    return [r for r in rows if all(v is None or r[k]==v for k,v in filters.items())]

@router.get('/ghost/summary')
def summary():
    return dict(regions=read(ghost/'regional_trends.csv'),validation=read(ghost/'validation.json'),
                source='Organizer synthetic surveys · retrospective smoothing')

@router.get('/ghost/data-quality')
def quality():return read(ghost/'data_quality_report.json')

@router.get('/ghost/verification-plan')
def verification():
    return dict(plan=read(ghost/'field_verification_plan.csv'),budget=30,**read(ghost/'optimization.json'))

@router.get('/ghost/priorities')
def priorities(region:Region|None=None,split:Split|None=None):
    return filtered(read(ghost/'investigation_priorities.csv'),region=region,split=split)

site_pattern=r'^SITE-(00[1-9]|0[1-9][0-9]|1[01][0-9]|120)$'
species_pattern=r'^SP(0[1-9]|10)$'
@router.get('/ghost/trends')
def trends(region:Region|None=None,split:Split|None=None,site_id:str|None=Query(None,pattern=site_pattern),
           species_id:str|None=Query(None,pattern=species_pattern)):
    return filtered(read(ghost/'local_loss_predictions.csv'),region=region,split=split,site_id=site_id,species_id=species_id)

@router.get('/ghost/occupancy')
def occupancy(region:Region|None=None,split:Split|None=None,site_id:str|None=Query(None,pattern=site_pattern),
              species_id:str|None=Query(None,pattern=species_pattern),wave:Literal['W0','W1','W2','W3']|None=None):
    return filtered(read(ghost/'occupancy_predictions.csv'),region=region,split=split,site_id=site_id,species_id=species_id,wave=wave)

@router.get('/guidance')
def guidance():
    if (final/'adaption.json').exists():return read(final/'adaption.json')
    return dict(provider='Local rules',notes=dict(loss='Repeat independent surveys before confirming absence.',
        bias='Inspect uptime and sensor reliability.',cluster='Check for repeated backgrounds and noise.',
        uncertain='Gather more evidence.',conflict='Check timing and possible co-occurrence.',environment='Repeat under quieter conditions.'))

@lru_cache(maxsize=2)
def inventory(kind):
    return {r['id']:r for r in read(Path('results/phase_2b',kind+'.json')) if r['split'] in ('test','unknown_test')}

@router.get('/discovery/clusters')
def clusters(kind:Kind):
    d=read(final/(kind+'_discovery.json'))
    return dict(metrics=d['metrics'],clusters=d['clusters'])

@router.get('/discovery/observations')
def observations(kind:Kind,state:Literal['unfamiliar','uncertain','known','environment']='unfamiliar'):
    rows=[]
    for r in read(final/(kind+'_decisions.json')):
        if r['state']!=state:continue
        src=inventory(kind)[r['id']]
        rows.append({**{k:v for k,v in r.items() if k not in ('truth','status')},
                    'credit':src['attribution'],'license':src['license'],'url':src['url']})
    return sorted(rows,key=lambda r:-r.get('priority',0))

@router.get('/discovery/media/{kind}/{sample}')
def media(kind:Kind,sample:str):
    item=inventory(kind).get(sample)
    if not item:raise HTTPException(404,'No such evaluation sample')
    p=Path(item['source']).resolve()
    if not p.is_relative_to(Path('data').resolve()) or not p.is_file():raise HTTPException(404,'Media unavailable locally')
    return FileResponse(p)

class Evidence(BaseModel):
    kind:Kind
    site:str=Field(min_length=1,max_length=100)
    verified:bool
    when:AwareDatetime
    species:str=Field(min_length=3,max_length=120)
    quality:float=Field(ge=0,le=1)
    score:float=Field(ge=0,le=1)
    state:Literal['known','unfamiliar','uncertain','environment']

def correlate(rows):
    if len(rows)!=2 or rows[0].kind==rows[1].kind:return {'status':'missing modality'}
    a,b=rows
    if not all(x.verified and x.site.strip() for x in rows) or a.site.strip()!=b.site.strip():
        return {'status':'no verified shared site'}
    delta=abs((a.when-b.when).total_seconds())
    if delta>900:return {'status':'outside 15-minute window'}
    if any(x.species.upper().startswith('SP0') or x.species.upper()=='SP10' for x in rows):
        raise HTTPException(422,'Ghost identifiers cannot be mapped to wildlife species')
    weights=[round(x.quality*x.score,4) for x in rows]
    same=a.species.casefold().strip()==b.species.casefold().strip()
    strong=all(x.state=='known' for x in rows)
    state=('corroboration' if same else 'different candidates') if strong else 'insufficient species evidence'
    return dict(status=state,interval_seconds=delta,weights=weights,
        support=sum(weights)/2 if same and strong else None,priority=min(weights) if strong and not same else 0,
        evidence=[x.model_dump(mode='json') for x in rows],note='Quality × classifier score is heuristic. Different taxa can co-occur.')

@router.post('/evidence/correlate')
def evidence(rows:list[Evidence]=Body(...,max_length=2)):
    return correlate(rows)

@router.get('/evidence/demo')
def demo():
    choices={}
    for kind in ['audio','image']:
        choices[kind]={}
        head=read(Path('results/phase_3a',kind+'_training.json'))['selected'].split('.')[0]
        preds={(r['id'],r['crop']):r for r in read(Path('results/phase_3a',kind+'_predictions.json')) if r['effect']=='original'}
        for r in read(final/(kind+'_decisions.json')):
            if r['state']!='known':continue
            pred=preds.get((r['id'],r['crop']))
            if not pred:continue
            s=r['closest']
            choices[kind].setdefault(s,[]).append((r['id'],Evidence(kind=kind,site='DEMO ONLY',verified=True,
                when='2000-01-01T00:00:00Z',species=s,quality=r['quality'],score=pred[head+'_score'],state='known')))
    shared=sorted(choices['audio'].keys()&choices['image'].keys())
    if not shared:return []
    shared=shared[0]
    other=next(s for s in choices['image'] if s!=shared)
    a=choices['audio'][shared][0]
    comparisons=choices['image'][shared][:1]+choices['image'][other][:1]
    # One additional illustrative case from the existing labelled evaluation,
    # never used for fitting or for selecting a recognition threshold.
    for item in choices['image'][shared]:
        if inventory('image')[item[0]]['label']==shared and item[0]!=comparisons[0][0]:
            comparisons.append(item)
            break
    return [dict(synthetic=True,ids=[a[0],b[0]],source_labels=[inventory('audio')[a[0]]['label'],inventory('image')[b[0]]['label']],
                 **correlate([a[1],b[1]])) for b in comparisons]
