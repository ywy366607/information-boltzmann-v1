"""Reuse V21.34's independent trajectory auditor without modifying old files."""
from discover import *
import importlib.util,gzip,collections
spec=importlib.util.spec_from_file_location('historical_witness',HERE.parent/'v2134_generated_credit/witness.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
old.Growth=Body

def run(schedule,mode,material):
    paths=None if material=='history' else {'contract':HERE.parent/'v2134_generated_credit/sources/organization.md','history':HERE.parent/'v2134_generated_credit/sources/organization_discussion.txt'}
    r,t=old.run(mode,schedule,steps=24,paths=paths);r['material']=material;return r,t

def compare(a,c,d):
    assert len(a['rows'])==len(c['rows'])==len(d['rows']);err=0.;fees=collections.Counter();p=collections.Counter();first=None
    for x,y,z in zip(a['rows'],c['rows'],d['rows']):
        for v in (y,z):
            for k in ('ticket','request','reply'):assert x[k]==v[k]
            for k in ('grad','theta_before','theta_after'):err=max(err,float(np.max(np.abs(np.array(json.loads(x['credit'][k]))-np.array(json.loads(v['credit'][k]))))))
            err=max(err,float(np.max(np.abs(np.array(x['pred'])-np.array(v['pred'])))));assert x['credit']['reason']==v['credit']['reason'];assert x['refine']['work']==v['refine']['work']
        assert x['report']['wallet']==y['report']['wallet'];assert x['growth']==y['growth'];assert x['report']['compiler']['rule']==y['report']['compiler']['rule'];assert z['report']['compiler']['rule'] is None
        if x['growth']['reason']=='compiler_certified':assert first is None;first=x['ticket'];assert x['growth']['inspect']==FEE
        for name,v in [('auto',x),('cut',y),('cold',z)]:p[name]=max(p[name],v['refine']['slot_bytes'])
    assert err<3e-11 and first is not None
    for name,t in [('auto',a),('cut',c),('cold',d)]:
        for x in t['ledger']:
            if x['kind']!='grant':fees[name]-=x['delta']
    assert fees['auto']==fees['cut']==fees['cold']+FEE
    return dict(max_difference=err,origin=first,peak_slot_bytes=dict(p),cost=dict(fees),products={k:t['rows'][-1]['report']['compiler']['products'] for k,t in [('auto',a),('cut',c),('cold',d)]})

if __name__=='__main__':
    torch.set_num_threads(1);out=[];comparisons={}
    for material in ('history','new'):
        for schedule in ('sequential','reverse'):
            traces={}
            for mode in ('auto','cut','cold'):
                r,t=run(schedule,mode,material);out.append(r);traces[mode]=t
                with gzip.GzipFile(filename=str(HERE/f'{material}_{schedule}_{mode}.json.gz'),mode='wb',mtime=0) as f:f.write(pack(t).encode())
                print(material,schedule,mode,r['cost'],r['body']['compiler'],max(r['errors'].values()),flush=True)
            comparisons[material+'_'+schedule]=compare(*[traces[x] for x in ('auto','cut','cold')])
    (HERE/'summary.json').write_text(json.dumps(out,indent=2));(HERE/'comparison.json').write_text(json.dumps(comparisons,indent=2));print(comparisons)
