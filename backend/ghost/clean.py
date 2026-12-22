"""Ghost observations are supplied synthetic data, never predictions from the wildlife models."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT=Path('data/ghost_population/raw')
OUT=Path('results/ghost_population')
OUT.mkdir(exist_ok=True,parents=True)
KEY=['site_id','species_id','wave']
HAB=['canopy_fraction','fragmentation','disturbance_index','water_availability']
COND=['noise_index','rain_index','obstruction_index']
def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item()),encoding='utf8')

def table(name,keys,numeric,unit,audit):
    frame=pd.read_csv(ROOT/(name+'.csv'),dtype=str)
    report=audit[name]=dict(original=len(frame),exact_duplicates=int(frame.duplicated().sum()),missing={},invalid={},normalized={})
    frame=frame.drop_duplicates().copy()
    for c in frame:
        old=frame[c]
        text=old.str.strip().str.upper().replace('',np.nan)
        if c=='wave':text=text.str.replace(r'^WAVE[ _-]*','W',regex=True)
        if c=='reported_detection':text=text.replace({'FALSE':'0','TRUE':'1'})
        report['normalized'][c]=int(old.ne(text).sum())
        if c in numeric:
            x=pd.to_numeric(text,errors='coerce').astype(float)
            bad=~np.isfinite(x)
            if c in unit:bad|=~x.between(0,1)
            if c in ['occupied','reported_detection']:bad|=~x.isin([0,1])
            if c=='event_count':bad|=(x<0)|(x%1!=0)
            report['invalid'][c]=int((bad&text.notna()).sum())
            frame[c]=x.mask(bad)
        else:frame[c]=text
        report['missing'][c]=int(text.isna().sum())
    before=len(frame)
    frame=frame.drop_duplicates().copy()
    report['normalized_duplicates']=before-len(frame)
    conflicts=frame.duplicated(keys,keep=False)
    report['conflicting_rows']=int(conflicts.sum())
    report['conflicting_keys']=frame.loc[conflicts,keys].drop_duplicates().to_dict('records')
    if conflicts.any():
        # Conflicting measurements provide no evidence. Keep only keys for habitat/detector conflicts.
        if name in ('habitat_by_wave','detector_outputs'):
            frame.loc[conflicts,numeric]=np.nan
            frame=frame.drop_duplicates(keys)
        elif name=='surveys':frame=frame.loc[~conflicts]
        else:raise ValueError('Conflicting authoritative keys in '+name)
    assert not frame[keys].isna().any().any()
    report['clean']=len(frame)
    return frame

def build():
    audit={}
    def read(name,keys,numeric,unit=()):return table(name,keys,numeric,unit,audit)
    sites=read('sites',['site_id'],['elevation_m','initial_canopy','initial_isolation','audit_cost'],['initial_canopy','initial_isolation'])
    species=read('species',['species_id'],['audio_suitability','camera_suitability','conservation_weight'],['audio_suitability','camera_suitability'])
    ref=read('reference_occupancy',KEY,['occupied'])
    h=read('habitat_by_wave',['site_id','wave'],HAB,HAB)
    s=read('surveys',['survey_id'],['active_minutes','scheduled_minutes','replicate']+COND,COND)
    d=read('detector_outputs',['survey_id','species_id'],['reported_detection','model_score','event_count'],['model_score'])
    assert len(sites)==120 and len(species)==10 and len(ref)==2400 and ref.occupied.notna().all()
    assert set(ref.site_id)<=set(sites.site_id) and ref.groupby('site_id').size().eq(40).all()
    sites['split']=np.where(sites.site_id.isin(ref.site_id),'CAL','BLIND')
    audit['coverage']=sites.groupby(['region','split']).size().unstack().to_dict()
    w=pd.DataFrame({'wave':['W0','W1','W2','W3']})
    g=sites.merge(species,how='cross').merge(w,how='cross').sort_values(KEY)
    g=g.merge(h,on=['site_id','wave'],how='left',validate='m:1').merge(ref,on=KEY,how='left',validate='1:1')
    assert g.occupied.notna().equals(g.split.eq('CAL')) and len(g)==4800 and not g.duplicated(KEY).any()
    g['cell']=np.arange(len(g))
    g['habitat_missing']=g[HAB].isna().sum(axis=1)
    for name in HAB:g['change_'+name]=g.groupby(KEY[:2])[name].diff()
    invalid=(s.active_minutes<0)|(s.active_minutes>s.scheduled_minutes)|(s.scheduled_minutes<=0)
    audit['duration']=dict(invalid=int(invalid.sum()),missing=int(s.active_minutes.isna().sum()),zero=int(s.active_minutes.eq(0).sum()))
    s.loc[invalid,'active_minutes']=np.nan
    assert set(s.modality)=={'AUDIO','CAMERA'} and set(s.firmware)=={'F1','F2'}
    o=s.merge(species[['species_id']],how='cross').merge(d,on=['survey_id','species_id'],how='left',validate='1:1')
    audit['orphan_detectors']=len(d)-len(d.merge(s[['survey_id']],on='survey_id',validate='m:1'))
    o=o.merge(g[KEY+['cell','region','split','audio_suitability','camera_suitability','guild']],on=KEY,how='left',validate='m:1')
    assert o.cell.notna().all() and len(o)==len(s)*10
    o['valid']=o.active_minutes.gt(0)&o.reported_detection.notna()
    o['y']=o.reported_detection.where(o.valid)
    o['effort']=o.active_minutes.where(o.valid,0)
    o['condition_missing']=o[COND].isna().sum(axis=1)
    o['suitability']=np.where(o.modality.eq('AUDIO'),o.audio_suitability,o.camera_suitability)
    audit['observations']=dict(total=len(o),used=int(o.valid.sum()),excluded=int((~o.valid).sum()),
        inactive_reports_ignored=int((~o.valid&o.reported_detection.notna()).sum()),
        positive_effort_missing_detection=int((o.active_minutes.gt(0)&o.reported_detection.isna()).sum()))
    for m,part in [('all',o),('audio',o[o.modality=='AUDIO']),('camera',o[o.modality=='CAMERA'])]:
        part=part.assign(score=part.model_score.where(part.valid),events=part.event_count.where(part.valid),
                         f2=part.firmware.eq('F2').astype(float))
        agg=part.groupby('cell').agg(opportunities=('valid','sum'),effort=('effort','sum'),raw_rate=('y','mean'),
            reported=('y',lambda x:x.sum(min_count=1)),mean_score=('score','mean'),events=('events',lambda x:x.sum(min_count=1)),
            missing_conditions=('condition_missing','sum'),f2_share=('f2','mean'),noise=('noise_index','mean'),
            rain=('rain_index','mean'),obstruction=('obstruction_index','mean'))
        g=g.join(agg.add_prefix('' if m=='all' else m+'_'),on='cell',validate='1:1')
    audit['no_evidence_cells']=int(g.opportunities.eq(0).sum())
    dump('data_quality_report.json',audit)
    return g,o
