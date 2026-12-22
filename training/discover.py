"""Fit on known train, calibrate on validation, then evaluate and cluster test candidates."""
from training.contrast import records,results
from training.train import *
from backend.custom import bundle
from backend.discovery import decide
from backend.embeddings import cached
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,roc_auc_score
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

def held(kind,r):
    def offline():raise RuntimeError('Missing cache '+r['id'])
    m,x,_=cached(kind,Path(r['source']),offline)
    item=m['result']
    if kind=='audio':
        v=unit(unit(x).mean(0))
        q=None
    elif not len(x):return dict(id=r['id'],x=None,y=r['label'],status=r['status'])
    else:
        j=max(range(len(x)),key=lambda i:item['regions'][i]['confidence'])
        v=unit(x[j])
        item=item['regions'][j]
        q=item['confidence']
    return dict(id=r['id'],x=v,y=r['label'],status=r['status'],quality=q,native=[a['scientific'] for a in item['top']])

def analyze(kind):
    raw,data=records(kind)
    assert json.loads((results/(kind+'_ssl.json')).read_text())['selected']=='frozen'
    labels,model,bio=bundle(kind)
    clean=[r for r in data if r['effect']=='original' and r['status']=='known']
    if kind=='image':
        for r in clean:
            if r['x'] is not None:
                meta=json.loads(Path('data/embeddings/speciesnet',r['cache']+'.json').read_text())
                r['quality']=meta['result']['regions'][r['crop']]['confidence']
    def subset(split):return [r for r in clean if r['split']==split and r['x'] is not None]
    train=subset('train')
    prototypes=unit(np.stack([matrix([r for r in train if r['y']==s]).mean(0) for s in labels]))
    validation=[held(kind,r) for r in raw if r['split']=='unknown_validation']
    negatives=matrix([r for r in validation if r['x'] is not None])@prototypes.T
    pos=matrix(subset('validation'))@prototypes.T
    cuts=[]
    dist={}
    for j,label in enumerate(labels):
        a=pos[[r['y']==label for r in subset('validation')],j]
        b=negatives[:,j]
        # Balance true class coverage against strongest competing unfamiliar samples.
        high=b[negatives.argmax(1)==j]
        if len(high)<5:high=negatives.max(1)
        t=float((np.quantile(a,.10)+np.quantile(high,.90))/2)
        cuts.append(t)
        dist[label]=dict(known=a.tolist(),unknown=b.tolist())
    cfg=dict(kind=kind,labels=labels,prototypes=prototypes.tolist(),thresholds=cuts)
    folder=Path('models',kind,'discovery')
    save(folder/'config.json',cfg)
    save(results/(kind+'_calibration.json'),dist)
    test=[r for r in clean if r['split']=='test']
    test.extend(held(kind,r) for r in raw if r['split']=='unknown_test')
    test.extend(r for r in data if r['split']=='test' and r['status']=='environment' and r['effect']=='original')
    rows=[]
    vectors=[]
    candidates=[]
    for r in test:
        info=dict(id=r['id'],crop=r.get('crop'),status=r['status'],truth=r['y'])
        if r['x'] is None:
            rows.append(dict(info,state='uncertain',reason='unmatched or undetected'))
            continue
        x=r['x'][None,:]
        p=probabilities(model,x)[0]
        q=float(bio.predict_proba(x)[0,1]) if bio else r['quality']
        d=decide(cfg,x[0],labels[p.argmax()],float(p.max()),q,r['native'][0] if r['native'] else None)
        row=dict(info,**d)
        rows.append(row)
        if d['state']=='unfamiliar':
            candidates.append(row)
            vectors.append(x[0])
    known=[r for r in rows if r['status']=='known']
    unknown=[r for r in rows if r['status']=='held']
    env=[r for r in rows if r['status']=='environment']
    tp=sum(r['state']=='unfamiliar' for r in unknown)
    scored=[r for r in known+unknown if 'similarity' in r]
    metrics=dict(known=len(known),unknown=len(unknown),environment=len(env),
        correct=sum(r['state']=='known' and r['closest']==r['truth'] for r in known),
        accepted=sum(r['state']=='known' for r in known),tp=tp,
        false_unknown=sum(r['state']=='unfamiliar' for r in known),
        env_positive=sum(r['state'] in ('known','unfamiliar') for r in env),
        states={s:Counter(r['state'] for r in rows if r['status']==s) for s in ['held','known','environment']},
        recall=tp/len(unknown),precision=tp/max(1,len(candidates)),f1=2*tp/(len(unknown)+len(candidates)),
        auc=float(roc_auc_score([r['status']=='held' for r in scored],[r['threshold']-r['similarity'] for r in scored])),scored=len(scored))
    clusters=[]
    if len(vectors)>=4:
        x=np.stack(vectors)
        fit=HDBSCAN(min_cluster_size=3,min_samples=2,allow_single_cluster=True).fit(x)
        ids=fit.labels_
        coords=PCA(2,random_state=SEED).fit_transform(x)
        for i,r in enumerate(candidates):
            r.update(cluster=int(ids[i]),xy=coords[i].tolist(),membership=float(fit.probabilities_[i]))
        for c in sorted(set(ids)-{-1}):
            ix=np.flatnonzero(ids==c)
            center=unit(x[ix].mean(0))
            cos=x[ix]@center
            near=prototypes@center
            members=[candidates[i] for i in ix]
            for r in members:
                r['factors']['repeat']=min(.2,len(ix)/50)
                r['priority']=sum(r['factors'].values())
            clusters.append(dict(cluster=int(c),size=len(ix),compactness=float(cos.mean()),
                membership=float(fit.probabilities_[ix].mean()),closest=labels[near.argmax()],
                distance=float(1-near.max()),representative=members[cos.argmax()]['id'],
                explanation='Repeated unfamiliar evidence warrants manual review. Background, poor quality or an existing species may explain this group.'))
        # Labels enter only after the unsupervised fit.
        idx=[i for i,r in enumerate(candidates) if r['status']=='held']
        truth=[candidates[i]['truth'] for i in idx]
        pred=ids[idx]
        assigned=sum(pred>=0)
        purity=sum(max(Counter(t for t,j in zip(truth,pred) if j==c).values()) for c in set(pred)-{-1})
        metrics.update(cluster_n=len(idx),ari=adjusted_rand_score(truth,pred) if len(idx)>1 else None,
            nmi=normalized_mutual_info_score(truth,pred) if len(idx)>1 else None,
            purity=float(purity/assigned) if assigned else None,unassigned=float(np.mean(pred<0)) if idx else None)
    save(results/(kind+'_decisions.json'),rows)
    save(results/(kind+'_discovery.json'),dict(metrics=metrics,clusters=clusters,observations=candidates))
    print(metrics,flush=True)

if __name__=='__main__':
    with threadpool_limits(2):analyze(sys.argv[1])
