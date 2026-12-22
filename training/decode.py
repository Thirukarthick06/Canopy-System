"""Verify complete audio streams before admitting them to split manifests."""
import soundfile as sf
import numpy as np
from pathlib import Path
import json,hashlib
from training.datasets import out
from collections import Counter

def check():
    failures=json.loads((out/'excluded.json').read_text()) if (out/'excluded.json').exists() else {}
    seen={}
    for row in json.loads((out/'audio.json').read_text()):
        try:
            samples,sr=sf.read(row['source'],dtype='float32')
            if not np.isfinite(samples).all() or samples.std()==0 or len(samples)<sr:
                raise ValueError('invalid samples')
            h=hashlib.sha256(samples.tobytes()).hexdigest()
            if h in seen: raise ValueError('duplicate of '+seen[h])
            seen[h]=row['id']
        except Exception as e:
            failures[row['sha256']]=dict(reason=str(e),id=row['id'],split=row['split'],label=row['label'])
    print(len(seen),failures,flush=True)
    (out/'excluded.json').write_text(json.dumps(failures,indent=1))
if __name__=='__main__':check()
