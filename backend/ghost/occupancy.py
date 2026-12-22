"""Pooled dynamic occupancy from whole-site CAL fits. No online dependencies."""
from backend.ghost.clean import *
from scipy.special import expit,logit,xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,f1_score
from threadpoolctl import threadpool_limits
from collections import Counter

def design(frame,columns,cats):
    # Categorical levels are protocol constants. Fit means/scales only inside each fit.
    return np.column_stack([frame[columns].to_numpy(float),pd.get_dummies(frame[cats],dtype=float).to_numpy(float)])

def predict(x,y,w):
    idx=(w>0)&np.isfinite(y)
    assert idx.any() and np.isin(y[idx],[0,1]).all()
    mu=np.average(np.where(np.isnan(x[idx]),0,x[idx]),axis=0,weights=w[idx])
    mu/=np.maximum(.001,np.average(np.isfinite(x[idx]),axis=0,weights=w[idx]))
    miss=np.isnan(x)
    values=np.where(miss,mu,x)-mu
    scale=np.maximum(.1,np.sqrt(np.average(values[idx]**2,axis=0,weights=w[idx])))
    z=np.column_stack([values/scale,miss.astype(float)])
    model=LogisticRegression(C=.15,max_iter=300)
    model.fit(z[idx],y[idx],sample_weight=w[idx])
    return model.predict_proba(z)[:,1].clip(.001,.999)

def smooth(initial,persist,colon,llr):
    """Scaled forward/backward. Joint endpoints retain the starting state axis."""
    n=len(initial)
    transition=np.zeros((n,3,2,2))
    transition[:,:,:,1]=np.stack([colon,persist],axis=-1)
    transition[:,:,:,0]=1-transition[:,:,:,1]
    logs=np.stack([np.zeros_like(llr),llr],axis=-1)
    emission=np.exp(logs-logs.max(axis=2,keepdims=True))
    a=np.zeros_like(emission)
    a[:,0]=np.stack([1-initial,initial],axis=-1)*emission[:,0]
    a[:,0]/=a[:,0].sum(1,keepdims=True)
    joint=np.eye(2)[None,:,:]*a[:,0,:,None]
    for t in range(1,4):
        joint=(joint@transition[:,t-1])*emission[:,t,None,:]
        joint/=joint.sum((1,2),keepdims=True)
        a[:,t]=joint.sum(1)
    b=np.ones_like(a)
    for t in reversed(range(3)):
        b[:,t]=np.einsum('nij,nj->ni',transition[:,t],b[:,t+1]*emission[:,t+1])
        b[:,t]/=b[:,t].sum(1,keepdims=True)
    posterior=a*b
    posterior/=posterior.sum(2,keepdims=True)
    assert np.allclose(posterior[:,0],joint.sum(2)) and np.allclose(posterior[:,3],joint.sum(1))
    return posterior[:,:,1],joint[:,1,0],joint[:,0,1]

def entropy(x):return -(xlogy(x,x)+xlogy(1-x,1-x))/np.log(2)

def metrics(y,p):
    bins=[]
    for b in range(5):
        i=np.minimum((p*5).astype(int),4)==b
        if i.any():bins.append(dict(n=int(i.sum()),predicted=p[i].mean(),actual=y[i].mean()))
    return dict(n=len(y),brier=brier_score_loss(y,p),logloss=log_loss(y,p,labels=[0,1]),
        auc=roc_auc_score(y,p) if len(set(y))>1 else None,ap=average_precision_score(y,p) if y.sum() else None,
        accuracy=float(np.mean((p>=.5)==y)),f1=f1_score(y,p>=.5,zero_division=0),calibration=bins)

class Histories:
    def __init__(self,g,o):
        self.g=g
        self.o=o
        self.ix=o.cell.to_numpy(int)
        self.z=g.occupied.to_numpy(float)
        self.prev=g.groupby(KEY[:2]).occupied.shift().to_numpy(float)
        self.y=o.y.to_numpy(float)
        self.eligible=o.valid.to_numpy(bool)
        self.first=g.wave.eq('W0').to_numpy()
        env=HAB+['elevation_m','initial_canopy','initial_isolation']
        cats=['species_id','region']
        self.habitat=design(g,env,cats)
        self.change=design(g,env+['change_'+h for h in HAB],cats)
        a=o.modality.eq('AUDIO')
        r=o.assign(duration=np.log1p(o.active_minutes),fraction=o.active_minutes/o.scheduled_minutes,
             audio_noise=a*o.noise_index,camera_block=(~a)*o.obstruction_index,
             audio_rain=a*o.rain_index,firmware_audio=a&o.firmware.eq('F2'),
             taxon_sensor=o.species_id+'-'+o.modality)
        self.observation=design(r,COND+['duration','fraction','suitability','audio_noise','camera_block','audio_rain','firmware_audio'],
            ['modality','species_id','taxon_sensor','firmware','time_of_day'])
    def fit(self,sites):
        w=self.g.site_id.map(Counter(sites)).to_numpy(float)
        assert np.isfinite(self.z[w>0]).all()
        p,q=[predict(self.observation,self.y,w[self.ix]*(self.z[self.ix]==value)*self.eligible) for value in (1,0)]
        prior=predict(self.habitat,self.z,w)
        initial=predict(self.habitat,self.z,w*self.first)[self.first]
        persist,colon=[predict(self.change,self.z,w*(self.prev==value)).reshape(-1,4)[:,1:] for value in (1,0)]
        y=self.y
        evidence=np.where(self.eligible,y*np.log(p/q)+(1-y)*np.log((1-p)/(1-q)),0.)
        llr=np.bincount(self.ix,weights=evidence,minlength=len(w))
        return dict(p=p,q=q,prior=prior,llr=llr,initial=initial,persist=persist,colon=colon)

def infer(m,temp):
    return smooth(m['initial'],m['persist'],m['colon'],temp*m['llr'].reshape(-1,4))

def select(hist,sites):
    # Nested calibration split by whole site, never including the outer evaluation sites.
    chosen=np.random.default_rng(730).permutation(sites)
    valid=hist.g.site_id.isin(chosen[:12]).to_numpy()
    m=hist.fit(chosen[12:])
    return min([1.,.75,.5],key=lambda t:np.mean((hist.z[valid]-infer(m,t)[0].ravel()[valid])**2))

def validate(hist):
    g,o=hist.g,hist.o
    sites=g.loc[g.split=='CAL',['site_id','region']].drop_duplicates()
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=128)
    summary={}
    tables=[]
    conditional=[]
    losses=[]
    for fold,(train,test) in enumerate(cv.split(sites,sites.region)):
        a,b=sites.site_id.to_numpy()[train],sites.site_id.to_numpy()[test]
        assert not set(a)&set(b)
        temp=select(hist,a)
        m=hist.fit(a)
        mask=g.site_id.isin(b).to_numpy()
        block=g.loc[mask,KEY+['occupied','opportunities']].copy()
        block['fold']=fold
        block['temperature']=temp
        block['naive']=np.where(block.opportunities>0,(g.reported[mask]>0).astype(float),.5)
        block['habitat']=m['prior'][mask]
        block['corrected']=expit(logit(m['prior'][mask])+temp*m['llr'][mask])
        sm,loss,_=infer(m,temp)
        block['temporal']=sm.ravel()[mask]
        tables.append(block)
        ends=block[block.wave=='W0'][KEY[:2]].copy()
        z=block.occupied.to_numpy().reshape(-1,4)
        ends['loss']=z[:,0]*(1-z[:,3])
        ends['prediction']=loss[mask[::4]]
        losses.append(ends)
        obs=mask[hist.ix]&hist.eligible
        det=o.loc[obs,['site_id','modality','firmware','y']].copy()
        det['state']=hist.z[hist.ix[obs]]
        det['estimate']=np.where(det.state==1,m['p'][obs],m['q'][obs])
        conditional.append(det)
        print('CAL fold',fold,temp,flush=True)
    df=pd.concat(tables)
    assert len(df)==2400 and df.groupby('site_id').fold.nunique().eq(1).all()
    df.to_csv(OUT/'cal_oof.csv',index=False)
    summary['occupancy']={name:metrics(df.occupied.to_numpy(),df[name].to_numpy()) for name in ['naive','habitat','corrected','temporal']}
    loss=pd.concat(losses)
    loss.to_csv(OUT/'cal_loss_oof.csv',index=False)
    summary['loss']=metrics(loss.loss.to_numpy(),loss.prediction.to_numpy())
    survey=pd.concat(conditional)
    for state,name in [(1,'detection'),(0,'false_positive')]:
        subset=survey[survey.state==state]
        summary[name]=metrics(subset.y.to_numpy(),subset.estimate.to_numpy())
        summary[name]['by_sensor']={m+' '+f:metrics(part.y.to_numpy(),part.estimate.to_numpy()) for (m,f),part in subset.groupby(['modality','firmware'])}
    dump('validation.json',summary)
    return sites.site_id.to_numpy()

def execute():
    g,o=build()
    h=Histories(g,o)
    sites=validate(h)
    temp=select(h,sites)
    m=h.fit(sites)
    posterior,loss,gain=infer(m,temp)
    g['presence']=posterior.ravel()
    g['entropy']=entropy(g.presence.to_numpy())
    g['habitat_prior']=m['prior']
    g['log_evidence']=m['llr']*temp
    g['persistence']=np.column_stack([np.full(len(loss),np.nan),m['persist']]).ravel()
    g['colonization']=np.column_stack([np.full(len(loss),np.nan),m['colon']]).ravel()
    for col in ('p','q'):
        o[col]=np.where(h.eligible,m[col],np.nan)
        g[col]=o.groupby('cell')[col].mean().reindex(g.cell).to_numpy()
    # Partition the existing likelihood, never add the same observations twice.
    o['log_evidence']=temp*(o.y*np.log(o.p/o.q)+(1-o.y)*np.log((1-o.p)/(1-o.q)))
    sensors=o.groupby(['cell','modality']).log_evidence.sum(min_count=1).unstack()
    audio=g['audio_log_evidence']=sensors.AUDIO
    camera=g['camera_log_evidence']=sensors.CAMERA
    np.testing.assert_allclose(sensors.sum(axis=1),g.log_evidence,atol=1e-8)
    g['sensor_evidence']=np.select([audio.isna()|camera.isna(),(audio>=1)&(camera>=1),
        (audio<=-1)&(camera<=-1),((audio>=1)&(camera<=-1))|((camera>=1)&(audio<=-1))],
        ['missing modality','both support presence','both favor absence','conflicting evidence'],default='weak or mixed')
    o.to_csv('data/ghost_population/survey_history.csv',index=False)
    g['loss']=np.repeat(loss,4)
    g['gain']=np.repeat(gain,4)
    rng=np.random.default_rng(381)
    samples=[]
    for i in range(20):
        boot=h.fit(rng.choice(sites,len(sites),replace=True))
        post,l,_=infer(boot,temp)
        samples.append(np.column_stack([post.ravel(),np.repeat(l,4)]))
        if i%5==4:
            np.save('.cache/ghost_bootstrap.npy',samples)
            print('site bootstrap',i+1,flush=True)
    for j,col in enumerate(['presence','loss']):
        g[col+'_sd']=np.std(samples,axis=0,ddof=1)[:,j]
        for name,fraction in [('lo',.05),('hi',.95)]:g[col+'_'+name]=np.quantile(samples,fraction,axis=0)[:,j]
    g['temperature']=temp
    g.drop(columns=['occupied','cell']).to_csv(OUT/'occupancy_predictions.csv',index=False)
    print('Final likelihood power',temp)
if __name__=='__main__':
    with threadpool_limits(1):execute()
