"""Paired augmentation contrastive study on train features only."""
from training.train import *
from itertools import combinations
from backend.custom import bundle
from torch import nn
from torch.nn import functional as F

results=Path('results/final')
results.mkdir(exist_ok=True,parents=True)
def records(kind):
    rows=sum([json.loads((out/(kind+s+'.json')).read_text()) for s in ('','_aug')],[])
    return rows,list(examples(kind,rows))
def pairs(rows):
    clean={(r['id'],r['annotation']):r for r in rows if r['effect']=='original'}
    return [(clean[(r['id'][:-4],r['annotation'])],r) for r in rows if r['effect']!='original'
            and (r['id'][:-4],r['annotation']) in clean]
def run(kind):
    raw,data=records(kind)
    folder=Path('models',kind,'discovery')
    folder.mkdir(exist_ok=True)
    data=[r for r in data if r['x'] is not None and r['status'] in ('known','environment')]
    train=[r for r in data if r['split']=='train' and r['status']=='known']
    clean=[r for r in train if r['effect']=='original']
    both=pairs(train)
    assert all(a['split']==b['split']=='train' for a,b in both)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    dim=clean[0]['x'].size
    net=nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,128))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    history=[]
    def transform(x):return F.normalize(net(torch.tensor(x,dtype=torch.float32)),dim=1)
    for epoch in range(20):
        chosen={both[i][0]['id']:both[i] for i in rng.permutation(len(both))}
        losses=[]
        for indices in np.array_split(rng.permutation(len(chosen)),int(np.ceil(len(chosen)/48))):
            batch=[list(chosen.values())[i] for i in indices]
            z=transform(matrix([r for side in zip(*batch) for r in side]))
            logits=z@z.T/.1
            logits.fill_diagonal_(-1e8)
            loss=F.cross_entropy(logits,(torch.arange(len(z))+len(batch))%len(z))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            z=transform(matrix(clean))
            history.append(dict(loss=float(np.mean(losses)),variance=float(z.var(0).mean()),mean_norm=float(z.mean(0).norm())))
        torch.save(net.state_dict(),folder/'adapter.pt')
    check=nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,128))
    check.load_state_dict(torch.load(folder/'adapter.pt',weights_only=True))
    assert torch.allclose(net(torch.tensor(matrix(clean))),check(torch.tensor(matrix(clean))))
    study=dict(pairs=len(both),sources=len(chosen),epochs=history)
    for name in ['frozen','ssl']:
        def X(rows):
            x=matrix(rows)
            return x if name=='frozen' else transform(x).detach().numpy()
        model=logistic(X(clean),[r['y'] for r in clean])
        joblib.dump(model,folder/(name+'.joblib'))
        report={}
        for split in ('validation','test'):
            sub=[r for r in data if r['split']==split and r['status']=='known']
            for aug in [False,True]:
                part=[r for r in sub if (r['effect']!='original')==aug]
                pred=model.predict(X(part))
                truth=[r['y'] for r in part]
                report[split+('_aug' if aug else '')]=dict(n=len(part),accuracy=float(np.mean(pred==truth)),f1=float(f1_score(truth,pred,average='macro')))
            p=pairs(sub)
            report[split+'_cosine']=float((X([a for a,b in p])*X([b for a,b in p])).sum(1).mean())
            part=[r for r in sub if r['effect']=='original']
            sims=X(part)@X(part).T
            for same in [True,False]:
                report[split+('_same' if same else '_different')]=float(np.mean([sims[i,j] for i,j in combinations(range(len(part)),2)
                    if part[i]['id']!=part[j]['id'] and (part[i]['y']==part[j]['y'])==same]))
        if kind=='audio':
            b=[r for r in data if r['split']=='train' and r['effect']=='original']
            bio=logistic(X(b),[int(r['status']=='known') for r in b])
            joblib.dump(bio,folder/(name+'_bio.joblib'))
            for mode in ['environment_5dB','original','environment']:
                subset=[r for r in data if r['split']=='test' and (r['status']=='environment' if mode=='environment' else r['status']=='known' and r['effect']==mode)]
                report['activity_'+mode]=[int(bio.predict(X(subset)).sum()),len(subset)]
        study[name]=report
    def score(n):return sum(study[n][s]['f1'] for s in ['validation','validation_aug'])
    study['selected']='ssl' if score('ssl')>score('frozen') and history[-1]['variance']>1e-5 else 'frozen'
    save(results/(kind+'_ssl.json'),study)
    print(kind,study['selected'],flush=True)

if __name__=='__main__':
    with threadpool_limits(2):
        for k in ('audio','image'):run(k)
