"""Split-local diagnostic and training variants. Keep every constituent ID."""
import json,sys
import numpy as np
from scipy.signal import resample_poly
from math import gcd
import soundfile as sf
from PIL import Image
from backend.embeddings import digest
from scripts.pilot import variants,SEED
from training.datasets import out,Path

def read(path):
    x,s=sf.read(path,dtype='float32',always_2d=True)
    g=gcd(32000,s)
    return resample_poly(x.mean(1),32000//g,s//g)

def build(kind):
    items=json.loads((out/(kind+'.json')).read_text())
    dest=Path('data/augmented',kind)
    dest.mkdir(parents=True,exist_ok=True)
    changes=[]
    for split in ['train','validation','test']:
        pool=[r for r in items if r['split']==split]
        noise=[r for r in pool if r['status']=='environment']
        birds=[r for r in pool if r['kind']=='bird']
        known=[r for r in pool if r['status']=='known']
        for j,r in enumerate(known):
            if split=='train' and j%5:continue
            path=Path(r['source'])
            seed=int(r['sha256'][:7],16)
            p=dest/(r['id']+('.wav' if kind=='audio' else '.png'))
            effect=None
            partner=None
            n=j%4 if split!='train' else (j//5)%4
            if kind=='image' and n==3:
                effect='quarter_resolution'
                with Image.open(path) as im:im.resize((im.width//4,im.height//4)).save(p)
            elif kind=='audio' and j%6 in (3,4,5):
                x=read(path)
                if j%6==3:
                    effect='gain_0.1'
                    y=x*.1
                else:
                    mixed=j%6==5 and r['kind']=='mammal'
                    partner=(birds if mixed else noise)[j%len(birds if mixed else noise)]
                    effect='bird_5dB' if mixed else 'environment_5dB'
                    z=np.resize(read(partner['source']),len(x))
                    y=x+z*np.linalg.norm(x)/max(np.linalg.norm(z),1e-8)*10**(-5/20)
                sf.write(p,y/max(1,abs(y).max()),32000,subtype='PCM_16')
            else:
                import shutil
                for idx,(name,temp) in enumerate(variants(kind,path,seed)):
                    if idx==(j%6 if kind=='audio' else n):
                        effect=name
                        shutil.copyfile(temp,p)
            a=dict(r,id=r['id']+'-aug',original=str(path),source=str(p),effect=effect,seed=seed+SEED,
                   parents=[r['id']],sha256=digest(p))
            if partner:
                a['parents'].append(partner['id'])
                a['interference']=partner['label']
                if effect.startswith('bird'):
                    a.update(status='mixed',label=r['label']+' + '+partner['label'])
            changes.append(a)
    (out/(kind+'_aug.json')).write_text(json.dumps(changes,indent=1))
    print(len(changes))

if __name__=='__main__':build(sys.argv[1])
