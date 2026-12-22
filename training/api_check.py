"""Exercise local read APIs without loading any foundation encoder."""
import requests
def run(base='http://127.0.0.1:8021/api/'):
    def get(path):
        res=requests.get(base+path,timeout=30)
        assert res.status_code==200,(path,res.text[:100])
        return res.json()
    assert len(get('ghost/occupancy'))==4800
    assert len(get('ghost/occupancy?region=NORTH&split=CAL&wave=W0&species_id=SP01'))==20
    assert len(get('ghost/trends'))==1200 and len(get('ghost/priorities'))==120
    assert len(get('ghost/verification-plan')['plan'])==25
    assert get('ghost/data-quality')['observations']['used']==51992
    assert get('ghost/summary')['validation']['occupancy']['temporal']['n']==2400
    for path in ['ghost/occupancy?region=BAD','ghost/trends?species_id=SP00','ghost/occupancy?wave=W4','discovery/clusters?kind=other']:
        assert requests.get(base+path).status_code==422
    for k in ['audio','image']:
        one=get('discovery/observations?kind='+k)[0]
        assert requests.get(base+'discovery/media/'+k+'/'+one['id']).ok
        assert get('discovery/clusters?kind='+k)['clusters']
    demo=get('evidence/demo')
    assert [d['status'] for d in demo]==['corroboration','different candidates','corroboration']
    rows=demo[0]['evidence']
    def match(rows):
        return requests.post(base+'evidence/correlate',json=rows,timeout=10).json()['status']
    assert match(rows[:1])=='missing modality'
    assert match(rows)=='corroboration'
    rows[0]['verified']=False
    assert match(rows)=='no verified shared site'
    rows[0]['verified']=True
    rows[0]['when']='2000-02-01T00:00:00Z'
    assert match(rows)=='outside 15-minute window'
    print('PASS API coverage, filtering, media, invalid inputs, evidence boundaries')
if __name__=='__main__':run()
