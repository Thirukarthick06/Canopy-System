"""Site and regional summaries plus exact resource allocation."""
from backend.ghost.occupancy import OUT,entropy,pd,np,dump
from scipy.optimize import milp,Bounds,LinearConstraint
REGIONS=['NORTH','CENTRAL','SOUTH']
def optimize(s,utility):
    c=s.audit_cost.to_numpy()
    a=np.stack([c]+[(s.region==r).to_numpy(float) for r in REGIONS])
    res=milp(-utility,integrality=np.ones(len(s)),bounds=Bounds(0,1),
        constraints=LinearConstraint(a,[-np.inf,2,2,2],[30,np.inf,np.inf,np.inf]),options={'mip_rel_gap':0})
    assert res.success,res.message
    order=np.argsort(-utility/c)
    chosen=[]
    for r in REGIONS:
        # Minimum-cost seed guarantees regional feasibility on this dataset.
        chosen+=sorted([i for i in order if s.region.iat[i]==r],key=lambda i:c[i])[:2]
    for i in order:
        if i not in chosen and c[chosen].sum()+c[i]<=30:chosen.append(i)
    def check(x):
        plan=s.iloc[x]
        assert plan.audit_cost.sum()<=30 and plan.site_id.is_unique and all((plan.region==r).sum()>=2 for r in REGIONS)
        return dict(sites=plan.site_id.tolist(),total=float(utility[x].sum()),cost=int(plan.audit_cost.sum()),
                    regions=plan.region.value_counts().to_dict())
    best=check(np.flatnonzero(res.x>.5))
    greedy=check(chosen)
    assert best['total']>=greedy['total']-1e-7
    return best,greedy

def classify(t):
    raw=t.raw_change
    shift=t.reliability_change
    return np.select([t.loss>=.7,t.gain>=.7,
        (raw<=-.15)&(shift<=-.035)&(t.loss<=.25)&(t.change>=-.10),
        (raw>=.15)&(shift>=.035)&(t.gain<=.25)&(t.change<=.1),
        (t.loss+t.gain<.15)&(abs(t.change)<.1)&(t.entropy_3<.5)],
        ['probable loss','probable recovery','apparent decline','apparent increase','stable endpoints'],default='inconclusive')

def run():
    d=pd.read_csv(OUT/'occupancy_predictions.csv')
    keys=['site_id','species_id','region','split','audit_cost','conservation_weight','guild']
    cols=['raw_rate','presence','p','q','effort','opportunities','entropy']
    ends=[d.loc[d.wave=='W'+str(i),keys+cols].rename(columns={c:f'{c}_{i}' for c in cols}) for i in (0,3)]
    t=ends[0].merge(ends[1],on=keys,validate='1:1')
    t=t.merge(d.loc[d.wave=='W0',keys+['loss','gain','loss_lo','loss_hi','loss_sd']],on=keys,validate='1:1')
    t['change']=t.presence_3-t.presence_0
    t['raw_change']=t.raw_rate_3-t.raw_rate_0
    t['reliability_change']=t.p_3-t.p_0
    t['observation_shift']=t.presence_0*t.reliability_change+(1-t.presence_0)*(t.q_3-t.q_0)
    t['trend']=classify(t)
    t['weighted_loss']=t.loss*t.conservation_weight
    t['discrepancy']=abs(t.raw_change-t.change)
    t['weak']=1-t.opportunities_3/12
    # Hypothetical field check, sensitivity .90 and false-positive rate .02.
    z=t.presence_3
    t['information']=entropy(.90*z+.02*(1-z))-z*entropy(.90)-(1-z)*entropy(.02)
    t.to_csv(OUT/'local_loss_predictions.csv',index=False)
    regional=[]
    for scope in ['all','CAL','BLIND']:
        sub=d if scope=='all' else d[d.split==scope]
        for by in [['region','species_id','wave'],['region','wave']]:
            a=sub.groupby(by).agg(raw_rate=('raw_rate','mean'),effort=('effort','mean'),p=('p','mean'),q=('q','mean'),
                presence=('presence','mean'),expected_occupied=('presence','sum'),entropy=('entropy','mean'),
                expected_losses=('loss','sum'),expected_gains=('gain','sum'),cells=('site_id','size')).reset_index()
            if 'species_id' not in a:a['species_id']='ALL'
            a['split']=scope
            regional.append(a)
    pd.concat(regional).to_csv(OUT/'regional_trends.csv',index=False)
    s=t.groupby(['site_id','region','split','audit_cost']).agg(risk=('weighted_loss','mean'),
        uncertainty=('entropy_3','mean'),disagreement=('discrepancy','mean'),information=('information','mean'),
        weak=('weak','mean'),losses=('loss','sum')).reset_index()
    top=t.loc[t.groupby('site_id').weighted_loss.idxmax()].set_index('site_id')
    s['priority_species']=s.site_id.map(top.species_id)
    s['top_loss']=s.site_id.map(top.loss)
    factors=['risk','uncertainty','disagreement','information','weak']
    norm=(s[factors]-s[factors].min())/(s[factors].max()-s[factors].min()).replace(0,1)
    weights=np.array([.4,.2,.15,.15,.1])
    s['utility']=norm.to_numpy()@weights
    for col,w in zip(factors,weights):s[col+'_contribution']=norm[col]*w
    s['reason']=s.apply(lambda r:f"{r.priority_species} loss {r.top_loss:.0%}, W3 entropy {r.uncertainty:.2f}, missing opportunities {r.weak:.0%}. Largest contribution: "+max(factors,key=lambda x:r[x+'_contribution']),axis=1)
    best,greedy=optimize(s,s.utility.to_numpy())
    sensitivity,_=optimize(s,norm.to_numpy()@np.array([.25,.3,.15,.2,.1]))
    s['selected']=s.site_id.isin(best['sites'])
    s['greedy']=s.site_id.isin(greedy['sites'])
    s=s.sort_values('utility',ascending=False)
    s.to_csv(OUT/'investigation_priorities.csv',index=False)
    s[s.selected].to_csv(OUT/'field_verification_plan.csv',index=False)
    dump('optimization.json',dict(optimized=best,greedy=greedy,sensitivity=sensitivity,weights=dict(zip(factors,weights))))
    print(best,greedy,t.trend.value_counts())
if __name__=='__main__':run()
