"""Independent exhaustive path check, leakage sentinel and artifact checks."""
from itertools import product
from backend.ghost.occupancy import *
def test():
    g,o=build()
    assert len(o)==57600 and o.loc[o.active_minutes.fillna(0)<=0,'y'].isna().all()
    assert o.loc[o.reported_detection.isna(),'y'].isna().all()
    report=json.loads((OUT/'data_quality_report.json').read_text())
    for k,n in [('detector_outputs',1037),('surveys',104),('habitat_by_wave',12)]:
        assert report[k]['exact_duplicates']==n and report[k]['conflicting_rows']==0
    sites=g[g.split=='CAL'].site_id.unique()[:45]
    h=Histories(g,o)
    m=h.fit(sites)
    # Permute the withheld outcomes and ensure even transitions cannot see them.
    changed=g.copy()
    hold=(g.split=='CAL')&~g.site_id.isin(sites)
    changed.loc[hold,'occupied']=1-g.loc[hold,'occupied']
    other=Histories(changed,o).fit(sites)
    for name in m:np.testing.assert_allclose(m[name],other[name])
    post,loss,gain=infer(m,.75)
    for i in range(0,len(post),23):
        z=np.array(list(product([0,1],repeat=4)))
        mass=np.where(z[:,0],m['initial'][i],1-m['initial'][i])
        for j in range(3):
            p=np.where(z[:,j],m['persist'][i,j],m['colon'][i,j])
            mass*=np.where(z[:,j+1],p,1-p)
        mass*=np.exp(.75*(z@m['llr'].reshape(-1,4)[i]))
        mass/=mass.sum()
        np.testing.assert_allclose(mass@z,post[i])
        np.testing.assert_allclose(mass@(z[:,0]*(1-z[:,3])),loss[i])
        np.testing.assert_allclose(mass@((1-z[:,0])*z[:,3]),gain[i])
    d=pd.read_csv(OUT/'occupancy_predictions.csv')
    t=pd.read_csv(OUT/'local_loss_predictions.csv')
    assert len(d)==4800 and len(t)==1200 and not d.duplicated(KEY).any() and 'occupied' not in d
    assert d.groupby('split').size().to_dict()=={'BLIND':2400,'CAL':2400}
    for c in ['presence','loss','gain','p','q','entropy','presence_lo','presence_hi','loss_lo','loss_hi']:
        assert d[c].between(0,1).all(),c
    for c in ['persistence','colonization']:assert d.loc[d.wave!='W0',c].between(0,1).all()
    np.testing.assert_allclose(t.gain-t.loss,t.change,atol=1e-10)
    plan=pd.read_csv(OUT/'field_verification_plan.csv')
    assert plan.site_id.is_unique and plan.audit_cost.sum()<=30
    assert plan.groupby('region').size().reindex(['NORTH','CENTRAL','SOUTH']).ge(2).all()
    costs=pd.read_csv(ROOT/'sites.csv').set_index('site_id').audit_cost
    assert costs.loc[plan.site_id].sum()==plan.audit_cost.sum()
    print('PASS duplication, missingness, site leakage, exact endpoints, probabilities, budget and regions')
if __name__=='__main__':
    with threadpool_limits(1):test()
