"""Paired exact-structure comparisons and integer replay of saved fees."""
import json,gzip,collections
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
from growth import P,U,SAFE,CAP

def load(name):return json.load(gzip.open(HERE/(name+'.json.gz')))
def paired(a,b):
    a,b=load(a),load(b);err=0.;n=0
    for x,y in zip(a['rows'],b['rows']):
        assert x['ticket']==y['ticket'] and x['request']==y['request'] and x['reply']==y['reply'];assert x['credit']['reason']==y['credit']['reason'];assert x['report']['wallet']==y['report']['wallet'];assert x['refine']['work']==y['refine']['work'];assert x['growth']['reason']==y['growth']['reason'];assert x['growth'].get('work')==y['growth'].get('work')
        for k in ('pred',):err=max(err,float(np.max(np.abs(np.array(x[k])-np.array(y[k])))))
        for k in ('grad','theta_before','theta_after'):err=max(err,float(np.max(np.abs(np.array(json.loads(x['credit'][k]))-np.array(json.loads(y['credit'][k]))))))
        n+=1
    assert len(a['rows'])==len(b['rows']) and err<3e-11;assert a['ledger']==b['ledger'];return dict(receipts=n,max_numeric_difference=err,slot_peak_a=max(x['refine']['slot_bytes'] for x in a['rows']),slot_peak_b=max(x['refine']['slot_bytes'] for x in b['rows']))

def bill(name):
    t=load(name);rows=t['rows'];by={x['ticket']:x for x in rows};held={};bal=CAP;known=set();front=0;counts=collections.Counter();slot_peak=0
    for x in t['ledger']:
        k,ticket,d=x['kind'],x['ticket'],x['delta'];bal+=d
        if k=='reserve':
            row=by[ticket];q=row['request'];rank=2 if name.endswith(('full','shared_full')) else 1;extra=rank+int(q['version']>(1 if 'reverse' in name else 0));# shadow exists after first actual successful receipt (one for sequential, pair for reverse)
            if 'reverse' in name:extra=rank+int(q['version']>0)
            assert -d==P.BASE+P.BYTE*q['n']+extra+P.reserve(q['n'])*(1+rank),(name,ticket,d,extra);held[ticket]=-d
        elif k=='refund':
            row=by[ticket];q=row['request'];rank=2 if name.endswith(('full','shared_full')) else 1;n=len(bytes.fromhex(row['reply']['data']));assert held.pop(ticket)>0;assert d==P.BYTE*(q['n']-n)+P.reserve(q['n'])*(1+rank)-row['refine']['actual'];seq=int(ticket.split(':')[-1]);prev_active=sorted(j for j in known if j>front);known.add(seq);active=sorted(j for j in known if j>front);runs=lambda a:sum(i==0 or v!=a[i-1]+1 for i,v in enumerate(a));nrun=runs(active);merge=runs(prev_active)+1-nrun;assert row['refine']['work']==2*n+merge+nrun;counts.update(local=n,compose=n+merge,apply=nrun)
            while front+1 in known:front+=1
            assert row['refine']['front']==front;remaining=sorted(j for j in known if j>front);size=(5128 if name.endswith('shared_full') else 2048*(1+rank))*runs(remaining);assert row['refine']['slot_bytes']==size;slot_peak=max(slot_peak,size)
        elif k=='edit':assert -d==by[ticket]['credit']['edit_fee']
        elif k.startswith('local_'):assert d<0
        else:assert k=='grant' and d>=0
        assert SAFE<=bal and bal+sum(held.values())<=CAP
    assert not held and front==len(rows);assert bal==rows[-1]['report']['wallet'];return dict(counts,slot_peak=slot_peak,receipts=len(rows))
if __name__=='__main__':
    out={};ops={};
    for s in ('sequential','reverse'):
        out[s+'_full']=paired(s+'_full',s+'_shared_full');out[s+'_replay']=paired(s+'_local',s+'_dense');out['new_'+s+'_full']=paired('new_'+s+'_full','new_'+s+'_shared_full')
    for f in sorted(HERE.glob('*.json.gz')):ops[f.name[:-8]]=bill(f.name[:-8])
    for k,v in ops.items():
        if k.endswith('shared_full'):v['batched_matrix_products']=7*v['compose']+4*v['apply']
        elif k.endswith('full'):v['batched_matrix_products']=10*v['compose']+5*v['apply']
    (HERE/'comparison.json').write_text(json.dumps(dict(paired=out,operations=ops),indent=2));print(json.dumps(out,indent=2));print('all',len(ops),'saved ledgers checked')
