"""Inference only. Never assign a focal photo label to individual detections."""
from training.extract import load,cached,Path,json
import sys
kind=sys.argv[1]
rows=json.loads(Path(f'results/phase_2b/{kind}.json').read_text())
for r in rows:
    if r['status']!='held':continue
    try:
        rec,x,hit=cached(kind,Path(r['source']),lambda:load(kind,tuple(sorted({a['label'] for a in rows if a['status']=='known'}))),sample_id=r['id'])
        print(r['id'],rec['key'],len(x),flush=True)
    except Exception as exc: print('FAILED',r['id'],exc,flush=True)
