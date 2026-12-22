"""Explicit operator-only Adaptive Data workflow. The offline web server never calls it."""
from pathlib import Path
import json,csv,sys,os
base=Path('.cache/canopy_review')
base.mkdir(exist_ok=True)
state=base/'state.json'
instructions={
'uncertain':'A wildlife observation has insufficient evidence. Check sensor operation, inspect the original and collect a second observation. Do not infer absence.',
'disagreement':'The local classifier disagrees with the closest prototype. Review both alternatives and compare the original with independently labelled examples.',
'cluster':'Several unfamiliar observations have similar features. Check for repeated duplicates, shared noise and habitat effects before expert review. Do not declare a new species.',
'unfamiliar':'A biological signal falls outside local prototype support. Check reference coverage and seek independent confirmation. This may be a known species missing locally.',
'known':'The local classifier and prototype agree. Check the native ranking and the underlying signal before accepting the local identification.',
'environment':'Activity evidence and species similarity are weak. Inspect the sound for masked calls and repeat during a quieter period.',
'occlusion':'The camera has weak localization evidence. Inspect the whole frame, check obstructions and obtain additional views.',
'loss':'The occupancy model suggests local loss. Repeat visits under comparable effort and verify habitat changes independently. This is not proof of extinction.',
'bias':'Raw detections decrease while estimated reliability also drops. Check sensor uptime and firmware before inferring ecological change.',
'conflict':'Two modalities at a verified site and time propose different taxa. Check synchronization and consider co-occurrence before assigning a shared identity.'}
data=base/'review.csv'
if not data.exists():
    with data.open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['prompt','completion'])
        for key,text in instructions.items():
            w.writerow([f'Case {key}. {text.split(".")[0]}. Provide one concise field verification recommendation without claiming certainty.',text])
def main():
    sys.path.insert(0,'.cache/adapt-sdk')
    from adaption import Adaption
    c=Adaption(api_key=Path('.cache/adaption.key').read_text(encoding='utf-8-sig').strip(),max_retries=0,timeout=60)
    s=json.loads(state.read_text()) if state.exists() else {}
    def save():state.write_text(json.dumps(s))
    if 'dataset' not in s:
        if 'upload_attempt' in s or sys.argv[1]!='estimate':raise RuntimeError('check upload status')
        s['upload_attempt']=True
        save()
        uploaded=c.datasets.upload_file(data,name='Canopy field review guidance')
        s['dataset']=uploaded.dataset_id
        save()
    dataset=s['dataset']
    status=c.datasets.get_status(dataset)
    print(status.status,status.row_count,flush=True)
    options=dict(column_mapping={'prompt':'prompt','completion':'completion'},
        brand_controls=dict(length='concise',blueprint='Return a practical field note under 55 words. Preserve uncertainty. No invented facts, numbers, sites, animal names, or external links.'),
        recipe_specification=dict(recipes=dict(prompt_rephrase=False,deduplication=False,reasoning_traces=False)))
    if sys.argv[1]=='estimate':
        estimate=c.datasets.adapt(dataset,estimate=True,**options)
        s['credits']=estimate.estimated_credits_consumed
        print('estimated credits',s['credits'])
        save()
    elif sys.argv[1]=='run':
        if s.get('attempt') or not 0<=s['credits']<=10:raise RuntimeError('run blocked')
        s['attempt']=True
        save()
        job=c.datasets.adapt(dataset,estimate=False,**options)
        s['launched']=bool(job.run_id or job.dataset_id)
        save()
        print('run accepted',s['launched'])
    elif sys.argv[1]=='download' and status.status=='succeeded':
        result=c.datasets.download(dataset,file_format='csv')
        result.write_to_file(base/'adapted.csv')
if __name__=='__main__':
    try:main()
    except Exception as error:
        print(type(error).__name__,getattr(error,'status_code',None))
        sys.exit(1)
