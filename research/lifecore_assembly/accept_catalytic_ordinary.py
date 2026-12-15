"""Nonvacuous single-origin causal lesion on the inherited ordinary life.
No forced extra read, donor production, adaptive grant, or policy replacement.
Use actual start rights and exact native build consumers, not birth counts.
"""
import sys,json,sqlite3,subprocess,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.unified_body import unified_body_type
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam
from scripts.witness.lifecore_kernel import checkpoint_material as cm

PIN='ed09cfc9dec2b07f3ee5c05747f44633167f1f83'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
grant=int(sys.argv[2]);schedule=sys.argv[3];shared=bool(int(sys.argv[4]))
root,hashes=unpack(out/'pinned')
rt=unified_body_type(root,share_joint_words=shared)
B,Port,U,A=rt;P=U.P;P.torch.set_num_threads(1)
origin='use:30'
original=B.starts
def dig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def normalized(v):
    if isinstance(v,dict):
        return {k:normalized(x) for k,x in v.items() if k not in ('id','request_hash')}
    if isinstance(v,list):return [normalized(x) for x in v]
    return v
def save(result):
    (out/'result.json').write_text(json.dumps(result,indent=2,default=str))
result=dict(pin=PIN,grant=grant,schedule=schedule,shared=shared,origin=origin,arms={})
for cut in (False,True):
    name='lesion' if cut else 'intact'
    accesses=[]
    def starts(self,front):
        choices=original(self,front)
        a=cm.raw(self,U) if any(k[0]=='archive' for k in choices) else None
        if a and a['origin']==origin and ('archive',a['front']) in choices:
            # Read-only instrumentation, not part of the online policy.
            accesses.append(dict(cut=front,parent_front=a['front'],
                wallet=int(self.state()[0]['wallet']),product=a['digest'],
                receipt_count=self.c.execute("SELECT COUNT(*) FROM ticket WHERE settled_version IS NOT NULL").fetchone()[0],
                paid=int(self.c.execute("SELECT COALESCE(SUM(fee),0) FROM lease").fetchone()[0]),
                publication=a['receipt_seq'],removed=cut))
            if cut:
                return {k:v for k,v in choices.items() if k!=('archive',a['front'])}
        return choices
    B.starts=starts
    wd=out/name;wd.mkdir()
    try:
        summary=run_phase4_exam(rt,wd,schedule,grant,'unified_full','factored',steps=38)
    finally:B.starts=original
    db=sqlite3.connect((wd/'body').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        contacts=[]
        for q,e in db.execute("SELECT request,reply FROM ticket ORDER BY rowid"):
            contacts.append([normalized(json.loads(q)),normalized(json.loads(e))])
        duties=[dict(id=i,source=s,front=f,status=st,reply=normalized(json.loads(r)) if r else None)
                for i,s,f,st,r in db.execute("SELECT id,source,front,status,reply FROM obligation ORDER BY rowid")]
        fees=Counter()
        actual=[]
        build_records=[]
        fronts={a['parent_front'] for a in accesses}
        for kind,fee,detail in db.execute("SELECT kind,fee,detail FROM lease ORDER BY seq"):
            fees[kind]+=fee
            if kind=='post-build':
                d=json.loads(detail)
                row=db.execute("SELECT request FROM ticket WHERE id=?",(d.get('reader'),)).fetchone()
                q=json.loads(row[0]) if row else {}
                rec=dict(cut=q.get('version'),reader=d.get('reader','').split(':')[-1],
                         fee=fee,route=d.get('route'),start=d.get('start'),edit=d.get('edit'),
                         joint=d.get('joint'),applied=d.get('applied'))
                build_records.append(rec)
                if rec['route']=='archive' and rec['start'] in fronts:actual.append(rec)
        losses=[float(r[0]) for r in db.execute("SELECT loss FROM byte_losses ORDER BY rowid")]
        wallet=int(db.execute("SELECT wallet FROM body WHERE id=1").fetchone()[0])
        grants=int(db.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0])
        credits=[dict(version=v,reason=r,theta=json.loads(t)) for v,r,t in db.execute(
                 "SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version")]
        result['arms'][name]=dict(summary=summary,accesses=accesses,actual_consumptions=actual,
           builds=build_records,fees=dict(fees),contacts=contacts,duties=duties,losses=losses,
           wallet=wallet,grants=grants,credits=credits)
    finally:db.close()
    save(result)
a,b=result['arms']['intact'],result['arms']['lesion']
same_contacts=a['contacts']==b['contacts']
def compare_duties():
    if len(a['duties'])!=len(b['duties']):return False,None
    error=0.
    for x,y in zip(a['duties'],b['duties']):
        if any(x[k]!=y[k] for k in ('id','source','front','status')) or x['status']!='done':return False,None
        for k in ('prob','dlogit'):
            error=max(error,float(np.max(np.abs(np.array(x['reply'][k])-np.array(y['reply'][k])),initial=0)))
    return error<3e-11,error
same_duties,duty_error=compare_duties()
loss_error=(float(np.max(np.abs(np.array(a['losses'])-np.array(b['losses'])),initial=0))
            if len(a['losses'])==len(b['losses']) else None)
delta=b['summary']['cost']-a['summary']['cost']
first_same=bool(a['accesses'] and b['accesses'] and
    {k:v for k,v in a['accesses'][0].items() if k!='removed'}==
    {k:v for k,v in b['accesses'][0].items() if k!='removed'})
same_quality=same_contacts and same_duties and loss_error is not None and loss_error<3e-11
result['comparison']=dict(cost_intact=a['summary']['cost'],cost_lesion=b['summary']['cost'],
  savings=delta,first_eligible_cut_equal=first_same,actual_consumptions=len(a['actual_consumptions']),
  removed_candidates=len(b['accesses']),lesion_consumptions=len(b['actual_consumptions']),
  same_contacts=same_contacts,same_duties=same_duties,duty_error=duty_error,loss_error=loss_error,
  same_quality=same_quality,wallet_delta=a['wallet']-b['wallet'],grant_delta=b['grants']-a['grants'],
  economic_pass=bool(delta>0 and first_same and a['actual_consumptions'] and b['accesses']
                    and not b['actual_consumptions'] and same_quality),
  fee_deltas={k:b['fees'].get(k,0)-a['fees'].get(k,0) for k in set(a['fees'])|set(b['fees'])})
save(result)
print(json.dumps(result['comparison'],sort_keys=True),flush=True)
for k,x in result['arms'].items():
    print(json.dumps(dict(arm=k,summary=x['summary'],accesses=x['accesses'],
                         actual_consumptions=x['actual_consumptions'])),flush=True)
