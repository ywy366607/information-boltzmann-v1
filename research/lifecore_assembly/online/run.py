from online import Online,P,HERE
from collections import Counter
import tempfile,json,sys
from pathlib import Path
import numpy as np

def run(policy,schedule,grant,steps=16):
    with tempfile.TemporaryDirectory() as d:
        bp=Path(d)/'body';pp=Path(d)/'port';b=Online(bp);b.init(policy);p=P.Port(pp)
        files={'contract':HERE.parent/'research/v219_closure/FINAL_CONTRACT.zh.md','history':HERE.parent/'research/v2128_live_economy/README.zh.md'}
        raw={s:f.read_bytes() for s,f in files.items()};offset={s:0 for s in files}
        for s,f in files.items():p.register(s,f)
        dup=0;reopens=0;receipts=[]
        def issue(s):
            t=b.issue(s,8);b.dispatch(p,t);return t
        def settle(t):
            nonlocal dup
            x=p.receipt(t);q=json.loads(x['request']);e=json.loads(x['reply']);data=bytes.fromhex(e['data']);s=q['source']
            assert q['offset']==offset[s] and data==raw[s][offset[s]:offset[s]+q['n']];offset[s]+=len(data)
            assert b.commit(p,t);snap=b.report();assert not b.commit(p,t) and b.report()==snap;dup+=1;receipts.append((t,q,e))
        for i in range(steps):
            b.grant(grant)
            if schedule=='reverse':
                a,z=[issue(s) for s in files];settle(z);b.c.close();p.c.close();b=Online(bp);p=P.Port(pp);reopens+=1;settle(a)
            else:
                for s in files:settle(issue(s))
                b.c.close();p.c.close();b=Online(bp);p=P.Port(pp);reopens+=1
        ledger=[dict(x) for x in b.c.execute('SELECT * FROM ledger ORDER BY seq')];bal=P.CAP;held={};costs=Counter();minimum=bal
        for x in ledger:
            k,t,d=x['kind'],x['ticket'],x['delta'];bal+=d;minimum=min(bal,minimum)
            if k=='reserve':assert t not in held;held[t]=-d;costs['interaction']-=d
            elif k=='refund':assert t in held;del held[t];costs['interaction']-=d
            elif k!='grant':costs[k]-=d
            assert P.SAFE<=bal and bal+sum(held.values())<=P.CAP
        assert not held and bal==b.state()[0]['wallet']
        credit=[dict(x) for x in b.c.execute('SELECT * FROM credit ORDER BY settle_version')];post=[dict(x,detail=json.loads(x['detail'])) for x in b.c.execute('SELECT * FROM postuse')]
        # Reconcile payment and evidence identity; reject double settlement.
        obs=[x for x in post if x['status']=='observed'];assert len({x['edit'] for x in obs})==len(obs)
        assert costs['post-scan']==sum(x['detail'].get('scan',0) for x in post)
        assert costs['post-build']==sum(x['detail'].get('fee',0) for x in post)
        for x in obs:assert x['edit']<=x['detail']['cut'] and any(r['settle_version']==x['edit'] and r['reason']=='edit' for r in credit)
        result=dict(policy=policy,schedule=schedule,grant=grant,receipts=len(receipts),bytes=sum(offset.values()),reopens=reopens,duplicates=dup,cost=sum(costs.values()),costs=dict(costs),minwallet=minimum,post=dict(Counter(x['status'] for x in post)),edits=dict(Counter(x['reason'] for x in credit)),gain=sum(x['detail']['gain'] for x in obs),positive=sum(x['detail']['gain']>0 for x in obs),guards=sum(x['detail']['full'] for x in obs),kept=sum(x['detail']['kept'] for x in obs),parents=sum(x['detail']['parents'] for x in obs),nll=float(np.mean([x[0] for x in b.c.execute('SELECT loss FROM events WHERE loss IS NOT NULL')])),theta=b.medium()[1].tolist())
        b.c.close();p.c.close();return result,dict(credit=credit,post=post,receipts=receipts,ledger=ledger)

if __name__=='__main__':
    P.torch.set_num_threads(1);out=[]
    for schedule in ('sequential','reverse'):
        for grant in (512,256):
            for policy in ('base','sham','feedback'):
                s,t=run(policy,schedule,grant);out.append(dict(summary=s,trace=t));print(json.dumps(s),flush=True)
    Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2))
