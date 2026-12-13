"""Independent finite replay of each paid reader and policy decision."""
from online import HERE,P,T
from assembly import cold_reference
from collections import Counter
import json
import numpy as np

def audit(data):
    total=Counter();maxerr=0.
    for f in data:
        s=f['summary'];tr=f['trace'];credit=tr['credit'];by={c['ticket']:c for c in credit};post={x['reader']:x for x in tr['post']};theta={0:np.zeros(2)};known=[];values=[];eligible=0;seen=set()
        for t,q,e in tr['receipts']:
            c=by[t];v=c['settle_version'];cut=q['version'];assert v==len(known)+1
            theta[v]=np.array(json.loads(c['theta_after']));np.testing.assert_array_equal(theta[v-1],json.loads(c['theta_before']))
            if c['reason']=='edit':np.testing.assert_allclose(theta[v],np.clip(theta[v-1]-P.RATE*np.clip(json.loads(c['grad']),-1,1),-P.BOUND,P.BOUND),atol=1e-14,rtol=0)
            else:np.testing.assert_array_equal(theta[v],theta[v-1])
            if t in post and post[t]['status']=='observed':
                x=post[t];d=x['detail'];edit=x['edit'];assert edit not in seen and d['cut']==cut;seen.add(edit)
                rows=sorted(known[:cut],key=T.num);assert len(rows)==cut and any(T.issued(r)>=edit and T.data(r) for r in rows)
                if len(d['edits'])==2:assert not any(T.issued(r)>=d['edits'][1] and T.data(r) for r in rows)
                delta=theta[edit]-theta[edit-1];base,_=cold_reference(rows,[(edit,delta)],(0,));alt,_=cold_reference(rows,[(edit,delta)],(1,));byte=bytes.fromhex(e['data'])[0]
                factual=T.loss(T.logit(base,q),byte);gain=T.loss(T.logit(alt,q),byte)-factual;err=abs(gain-d['gain']);maxerr=max(maxerr,err);assert err<3e-11
                value=float(np.clip(gain/max(float(np.linalg.norm(delta)),.001),-1,1));assert abs(value-d['value'])<3e-10;values.append(d['value']);total['paid_observed']+=1
                total['full_conditions']+=d['full'];total['retained_conditions']+=d['kept'];total['parent_compositions']+=d['parents']
            if e['data'] and cut==v-1:
                eligible+=1;blocked=s['policy']=='feedback' and bool(values) and sum(values)/(4+len(values))<=0 and eligible%P.LAG!=0
                assert (c['reason']=='postgate')==blocked;total['gate_checks']+=1;total['feedback_blocks']+=blocked
            elif e['data']:assert c['reason']=='stale';total['stale_checks']+=1
            known.append(dict(ticket=t,request=q,reply=e,frozen=dict(theta=json.dumps(theta[cut].tolist()))))
        total['flows']+=1;total['receipts']+=len(known);total['reopens']+=s['reopens'];total['duplicates']+=s['duplicates']
    for schedule in ('sequential','reverse'):
        for grant in (512,256):
            xs={f['summary']['policy']:f for f in data if f['summary']['schedule']==schedule and f['summary']['grant']==grant}
            for a in ('base','sham','feedback'):assert xs[a]['trace']['receipts']==xs['base']['trace']['receipts']
            assert xs['base']['trace']['credit']==xs['sham']['trace']['credit']
            total['same_world_pairs']+=1
    return dict(totals=dict(total),max_gain_error=maxerr)

if __name__=='__main__':
    out=audit(json.loads((HERE/'results.json').read_text()));(HERE/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
