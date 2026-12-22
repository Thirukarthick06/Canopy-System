"""Build an offline library from reviewed results. No credentials required."""
from pathlib import Path
import csv,json,hashlib
base=Path('.cache/canopy_review')
output=base/'adapted.csv'
state=json.loads((base/'state.json').read_text())
assert state['launched']
reviews={}
for row in csv.DictReader(output.open(encoding='utf-8-sig')):
    key=row['prompt'].split('.')[0].split()[1]
    # Only include reviewed texts appropriate for the displayed contexts.
    if key in ('loss','bias','cluster','uncertain','conflict','environment'):
        reviews[key]=row['enhanced_completion']
assert len(reviews)==6 and all(reviews.values())
Path('results/final/adaption_review.csv').write_bytes(output.read_bytes())
Path('results/final/adaption.json').write_text(json.dumps(dict(provider='Adaption Adaptive Data',
    estimate=state['credits'],sdk='0.21.0',sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    notes=reviews),indent=2))
