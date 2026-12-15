"""Test-only continuous life audit. Reuse original Phase4 real-file exam and its oracle."""
import json, hashlib, subprocess, traceback, sys
import sqlite3
from pathlib import Path
from unittest.mock import patch
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.unified_body import unified_body_type
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam, reconcile_v6
PIN = '22d74130b89d0ad48315810bf34ad6d7ac53df13'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
shared = '--shared' in sys.argv
root, hashes=unpack(out/'pinned')
rt=unified_body_type(root,share_joint_words=shared)
B,Port,U,A=rt
import witness_use as W
assert W.DEMANDS=={3:'contract',9:'history',10:'contract',30:'history',35:'contract'}
def hashrows(b,q):
    return hashlib.sha256(json.dumps([dict(x) for x in b.c.execute(q)],sort_keys=True,default=lambda x:x.hex()).encode()).hexdigest()
def snap(b):
    r,s=b.state();m,theta,j,Q=b.medium()
    return dict(version=int(r['version']),wallet=int(r['wallet']),state=hashlib.sha256(s.tobytes()).hexdigest(),jet=hashlib.sha256(j.tobytes()).hexdigest(),theta=theta.tolist(),history=hashrows(b,'SELECT id,request,reply,settled_version FROM ticket ORDER BY rowid'),credit=hashrows(b,'SELECT * FROM credit ORDER BY rowid'),ledger=hashrows(b,'SELECT * FROM ledger ORDER BY seq'),archive=b.archive_info())
class FixedClock(Exception): pass
class UnfundedEntrance(Exception): pass
def arm(label,lesion,grant):
    path=out/label;path.mkdir()
    starts,grant_fn,fulfill,issue_fn=B.starts,B.grant,B.fulfill,B.issue
    cuts=[];duties=[]
    def start(b,cut):
        ss=starts(b,cut);a=b.archive_info()
        if a and a['origin']=='use:30' and ('archive',a['front']) in ss:
            cuts.append(dict(cut=cut,front=a['front'],removed=lesion))
            if lesion:
                ss=dict(ss);ss.pop(('archive',a['front']))
        return ss
    def fixed(b,n):
        if b.c.execute("SELECT COUNT(*) FROM ledger WHERE kind='grant'").fetchone()[0]>=38:
            raise FixedClock('extra grant forbidden at fixed 38-clock horizon')
        return grant_fn(b,n)
    def issue(b,source,n,*a,**kw):
        # Report a genuinely pending sealed duty as a blocked entrance, not
        # an arbitrary programming failure. Do not alter the production rule.
        try: return issue_fn(b,source,n,*a,**kw)
        except sqlite3.IntegrityError as e:
            if 'pending protected use' in str(e) and b.c.execute("SELECT 1 FROM obligation WHERE status='pending'").fetchone():
                raise UnfundedEntrance(str(e)) from e
            raise
    def use(b,uid,*a,**kw):
        before=snap(b)
        req=b.c.execute('SELECT * FROM obligation WHERE id=?',(uid,)).fetchone()
        quote=b.plan_use(req)
        r=fulfill(b,uid,*a,**kw);after=snap(b)
        duties.append(dict(uid=uid,status=r[0],quote=quote,before=before,after=after))
        if r[0]=='done':
            assert fulfill(b,uid,*a,**kw)==r and snap(b)==after
        return r
    z=dict(label=label,grant=grant,status='completed',duties=duties,cuts=cuts)
    with patch.object(B,'starts',start),patch.object(B,'grant',fixed),patch.object(B,'fulfill',use),patch.object(B,'issue',issue):
        try: z['exam']=run_phase4_exam(rt,path,'reverse',grant,'unified_full','factored',steps=38)
        except (FixedClock,UnfundedEntrance) as e: z.update(status='fixed_clock_incomplete',error=str(e))
        except Exception: z.update(status='error',error=traceback.format_exc())
    if (path/'body').exists():
        try:
            b=B(path/'body')
            try:
                z['final']=snap(b)
                z['receipts']=b.c.execute('SELECT COUNT(*) FROM events').fetchone()[0]
                z['pending']=[dict(x) for x in b.c.execute("SELECT id,front FROM obligation WHERE status='pending'")]
                z['duty_plans']=len(b.continuations('duty_plan'))
                z['archive_table']=bool(b.c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive'").fetchone())
                z['leases']=[dict(kind=x['kind'],fee=x['fee'],version=x['version'],detail=json.loads(x['detail'])) for x in b.c.execute("SELECT * FROM lease WHERE kind IN ('use','archive','post-build','plan-cert','plan-replay') ORDER BY seq")]
                z['actual_archive_consumption']=[dict(reader=x['reader'],cut=x['cut'],edit=x['edit'],gain=x['gain'],detail=json.loads(x['detail'])) for x in b.c.execute("SELECT * FROM evidence WHERE route='archive' AND status='observed' ORDER BY seq")]
                z['native_compute']=[dict(x) for x in b.c.execute('SELECT stage,COUNT(*) AS calls,SUM(total_products) AS products FROM native_compute_log GROUP BY stage')]
                z['accounting']=reconcile_v6(b,U.P)
            finally: b.close()
        except Exception: z['audit_error']=traceback.format_exc()
    return z
result=dict(pin=PIN,hashes=hashes,shared=shared,arms=[])
for g in (256,512,768,1024,1536):
    for lesion in (False,True):
        z=arm(f'g{g}-'+('lesion' if lesion else 'intact'),lesion,g)
        result['arms'].append(z)
        (out/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,default=str))
        print(json.dumps({k:z.get(k) for k in ('label','status','receipts','pending','duty_plans','archive_table','exam','accounting','error','audit_error')},default=str),flush=True)
    a,b=result['arms'][-2:]
    def first(z,uid): return next((x for x in z['duties'] if x['uid']==uid),None)
    def births(z): return {x['detail']['id']:x['detail']['front'] for x in z.get('leases',[]) if x['kind']=='archive'}
    def uses(z,uid):
        f=births(z).get(uid)
        return [x for x in z.get('actual_archive_consumption',[]) if f is not None and x['detail'].get('start')==f]
    aa,bb=first(a,'use:30'),first(b,'use:30')
    cmp=dict(grant=g,prefix_identical=bool(aa and bb and aa==bb),births=[births(a),births(b)],parent_actual_uses=[len(uses(a,'use:30')),len(uses(b,'use:30'))],child_actual_uses=[len(uses(a,'use:35')),len(uses(b,'use:35'))])
    cmp['renewal_witness']=bool(cmp['prefix_identical'] and cmp['parent_actual_uses'][0]>0 and cmp['parent_actual_uses'][1]==0 and 'use:35' in births(a) and 'use:35' not in births(b) and cmp['child_actual_uses'][0]>0 and a['status']=='completed' and b['status']!='error' and not a.get('audit_error') and not b.get('audit_error'))
    result.setdefault('comparisons',[]).append(cmp)
    (out/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,default=str))
    print(json.dumps(cmp),flush=True)
sys.exit(int(any(z['status']=='error' or z.get('audit_error') for z in result['arms'])))
