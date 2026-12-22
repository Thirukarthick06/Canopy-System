"""CPU closed-set baselines. Run once the feature index is complete."""
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import json,sys
import joblib,numpy as np,torch,sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_recall_fscore_support
from threadpoolctl import threadpool_limits
from backend.embeddings import CONFIG,digest
from backend.custom import mlp,restore,probabilities,unit
from training.datasets import validate,out
from training.extract import out as index

SEED=1247
torch.set_num_threads(3)
def save(p,obj):
    p.write_text(json.dumps(obj,indent=1,allow_nan=False))

def examples(kind,items):
    folder=index.parent/CONFIG[kind]['model']
    for r in items:
        if r['split'] not in ('train','validation','test'):continue
        path=index/(r['id']+'.json')
        if not path.exists():raise RuntimeError('Missing '+str(path))
        record=json.loads(path.read_text())
        key=record['key']
        meta=json.loads((folder/(key+'.json')).read_text())
        assert meta['input_hash']==r['sha256'] and meta['config']==CONFIG[kind]
        assert digest(folder/(key+'.npy'))==meta['checksum']
        result=meta['result']
        audio=kind=='audio'
        x=np.load(index/(key+'.npy'))[None,:] if audio else np.load(folder/(key+'.npy'))
        assert np.isfinite(x).all()
        def make(i,k):
            a=dict(id=r['id'],annotation=i,crop=k,y=r['label'],group=r['kind'],split=r['split'],
                   effect=r['effect'],status=r['status'],encoder_s=record['native_s'],cache=key)
            if k is None:return dict(a,x=None,native=[],restricted=[])
            item=result if audio else result['regions'][k]
            native=[p['scientific'] for p in item['top']]
            if r['split']!='train' and r['status']=='known':
                assert 'restricted' in item,r['id']
            return dict(a,x=unit(x[k]),native=native,restricted=item.get('restricted',[]))
        if r['status']=='empty':
            yield dict(make(None,None),detections=len(x))
        else:
            for i,k in enumerate(record['matches']):yield make(i,k)

def matrix(rows):
    return np.stack([r['x'] for r in rows])

def logistic(x,y,c=1):
    return LogisticRegression(C=c,class_weight='balanced',max_iter=600,random_state=SEED).fit(x,y)

def fit_mlp(x,y,v,vy,classes):
    torch.manual_seed(SEED)
    model=mlp(x.shape[1],len(classes))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    xt=torch.from_numpy(x)
    yt=torch.tensor([classes.index(s) for s in y])
    loss=torch.nn.CrossEntropyLoss(weight=1/torch.bincount(yt).float())
    best=-1
    for epoch in range(25):
        model.train()
        for idx in torch.randperm(len(y)).split(32):
            optimizer.zero_grad()
            loss(model(xt[idx]),yt[idx]).backward()
            optimizer.step()
        model.eval()
        guess=np.array(classes)[probabilities(model,v).argmax(1)]
        score=f1_score(vy,guess,average='macro',labels=classes,zero_division=0)
        if score>best:
            best=score
            state={k:t.clone() for k,t in model.state_dict().items()}
            picked=epoch
        elif epoch-picked>=5:break
    model.load_state_dict(state)
    return model.eval(),picked+1

def metrics(rows,name,labels):
    truth=[r['y'] for r in rows]
    preds=[(r[name] or ['miss'])[0] for r in rows]
    p,r,f,s=precision_recall_fscore_support(truth,preds,labels=labels,zero_division=0)
    return dict(n=len(rows),accuracy=float(np.mean(np.equal(truth,preds))),
                top3=float(np.mean([a['y'] in a[name][:3] for a in rows])),
                macro_precision=float(p.mean()),macro_recall=float(r.mean()),macro_f1=float(f.mean()),
                weighted_f1=float(np.average(f,weights=s)),
                species={l:dict(precision=float(p[i]),recall=float(r[i]),f1=float(f[i]),support=int(s[i]),
                         confusion=Counter(g for y,g in zip(truth,preds) if y==l)) for i,l in enumerate(labels)})

def train(kind):
    folder=Path('models',kind,'custom')
    folder.mkdir(parents=True,exist_ok=True)
    results=Path('results/phase_3a')
    results.mkdir(exist_ok=True,parents=True)
    manifest=out/(kind+'.json')
    source=json.loads(manifest.read_text())
    validate(source)
    changes=json.loads((out/(kind+'_aug.json')).read_text())
    lookup={r['id']:r for r in source}
    for a in changes:
        assert all(lookup[k]['split']==a['split'] and lookup[k]['status'] in ('known','environment') for k in a['parents'])
    data=list(examples(kind,source+changes))
    known=[r for r in data if r['status']=='known']
    valid=[r for r in known if r['x'] is not None]
    classes=sorted({r['y'] for r in known})
    sets={}
    for split in ('train','validation','test'):
        for aug in (False,True):
            sets[split,aug]=[r for r in valid if r['split']==split and (r['effect']!='original')==aug]
    clean=sets['train',False]
    val=sets['validation',False]
    assert set(classes)=={r['y'] for r in clean}
    targets=[r for r in data if r['split']!='train' and r['x'] is not None]
    x=matrix(targets)
    v=matrix(val)
    vy=[r['y'] for r in val]
    info=dict(config=CONFIG[kind],classes=classes,dimension=x.shape[1],seed=SEED,
              split_sha256=digest(manifest),variants_sha256=digest(out/(kind+'_aug.json')),
              normalization='unit rows, audio unit mean',torch=torch.__version__,sklearn=sklearn.__version__,fits={})
    methods=['native','restricted','nearest']
    for a in data:
        if a['x'] is None:a['nearest']=[]
    tick=perf_counter()
    neighbors=(x@matrix(clean).T).argsort(axis=1)[:,::-1]
    info['nearest_batch_ms_each']=(perf_counter()-tick)*1000/len(x)
    for row,js in zip(targets,neighbors):
        row['nearest']=list(dict.fromkeys(clean[i]['y'] for i in js))[:3]
    for aug in (False,True):
        training=clean+(sets['train',True] if aug else [])
        tx=matrix(training)
        y=[r['y'] for r in training]
        for head in ('logistic_regression','mlp'):
            name=head+('_aug' if aug else '')
            methods.append(name)
            t=perf_counter()
            if head=='mlp':
                model,param=fit_mlp(tx,y,v,vy,classes)
                file=folder/(name+'.pt')
            else:
                models=[logistic(tx,y,c) for c in (1,10)]
                model=max(models,key=lambda m:f1_score(vy,m.predict(v),labels=classes,average='macro',zero_division=0))
                param=model.C
                file=folder/(name+'.joblib')
                assert list(model.classes_)==classes
            duration=perf_counter()-t
            if head=='mlp':torch.save(model.state_dict(),file)
            else:joblib.dump(model,file)
            probs=probabilities(model,x)
            loaded=restore(file,x.shape[1],len(classes))
            np.testing.assert_allclose(probs,probabilities(loaded,x),rtol=1e-6,atol=1e-7)
            start=perf_counter()
            for sample in x[:100]:probabilities(loaded,sample[None,:])
            ms=(perf_counter()-start)*1000/len(x[:100])
            for row,p in zip(targets,probs):
                row[name]=[classes[i] for i in np.argsort(-p)[:3]]
                row[name+'_score']=float(p.max())
            for row in known:
                if row['x'] is None:row[name]=[]
            info['fits'][name]=dict(filename=file.name,bytes=file.stat().st_size,train_s=duration,
                ms=ms,n=len(y),epoch_or_C=param)
    # Choose on validation only, with a one-point simplicity preference.
    def criterion(name):
        return np.mean([metrics(sets['validation',aug],name,classes)['macro_f1'] for aug in (False,True)])
    choice=max(info['fits'],key=lambda m:criterion(m)+.01*m.startswith('logistic'))
    info['selected']=info['fits'][choice]['filename']
    scores={}
    for split in ('validation','test'):
        for aug in (False,True):
            prefix=split+('_degraded' if aug else '_clean')
            rows=[r for r in known if r['split']==split and (r['effect']!='original')==aug]
            assert all(set(r['restricted'])==set(classes)&set(r['restricted']) for r in rows)
            groups={'all':rows}
            if kind=='image':groups['detected']=sets[split,aug]
            else:
                for g in sorted({r['group'] for r in rows}):groups[g]=[r for r in rows if r['group']==g]
            for group,subset in groups.items():
                ls=classes if group in ('all','detected') else sorted({r['y'] for r in subset})
                scores[prefix+'_'+group]={m:metrics(subset,m,ls) for m in methods}
    info['supported']=sorted(set(s for r in val for s in r['restricted']))
    if kind=='audio':
        train=[r for r in data if r['split']=='train' and r['effect']=='original' and r['status'] in ('known','environment')]
        start=perf_counter()
        b=logistic(matrix(train),[int(r['status']=='known') for r in train])
        bio=folder/'biological_classifier.joblib'
        info['activity_train_s']=perf_counter()-start
        joblib.dump(b,bio)
        info['activity_bytes']=bio.stat().st_size
        np.testing.assert_allclose(b.predict_proba(x),joblib.load(bio).predict_proba(x))
        for row,p in zip(targets,b.predict_proba(x)):row['bio']=float(p[1])
        for split in ('validation','test'):
            subset=[r for r in targets if r['split']==split]
            for g in ['environment','original','environment_5dB','bird_5dB']:
                rows=[r for r in subset if (r['status']=='environment' if g=='environment' else r['status']!='environment' and r['effect']==g)]
                scores[split+'_activity_'+g]=dict(n=len(rows),positive=sum(r['bio']>=.5 for r in rows))
    else:
        scores['empty']={s:Counter('false_detection' if r['detections'] else 'clear' for r in data if r['status']=='empty' and r['split']==s) for s in ['validation','test']}
    info['metrics']={s:{k:v['macro_f1'] for k,v in d.items()} for s,d in scores.items() if s.endswith(('_all','_detected'))}
    save(results/(kind+'_metrics.json'),scores)
    save(results/(kind+'_predictions.json'),[{k:v for k,v in a.items() if k!='x'} for a in data if a['split']!='train'])
    save(results/(kind+'_training.json'),info)
    save(folder/'metadata.json',info)
    print(info['selected'],info['metrics'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):train(sys.argv[1])
