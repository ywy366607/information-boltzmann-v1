"""Resume the actual Phase4 database into the existing future-use schedule.
Test only: no runtime changes, no substitute for the missing bilingual corpus.
Use the Phase4 original two files and preserve their source identities.
At each fixed 12-clock block boundary, ordinary read + paid original readout.
"""
import sys,json,hashlib,traceback,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.unified_body import unified_body_type
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam,reconcile_v6
from scripts.witness.lifecore_kernel.future_use_study import schedule,cold_curve,SOURCES
PIN='f9a549edecfea9184805a821a836994a2aeafdef'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
mode=sys.argv[2];grant=int(sys.argv[3]); intervention=sys.argv[4]; carrier=sys.argv[5] if len(sys.argv)>5 else 'factored'
active_grant=int(sys.argv[6]) if len(sys.argv)>6 else 360
shared=intervention in ('shared','shared-crosscut')
crosscut=intervention in ('crosscut','shared-crosscut')
root,hashes=unpack(out/'pinned')
rt=unified_body_type(root,share_joint_words=shared)
B,Port,U,A=rt
P=U.P;P.torch.set_num_threads(1)
import witness_use as W
path=out/'life';path.mkdir()
result=dict(pin=PIN,mode=mode,grant=grant,source_map=dict(zip(SOURCES,('contract','history'))),schedule_seed=35,scope='original phase4 files; existing future-use schedule mapped to these same two sources, not original bilingual corpus',records=[],duties=[],regenerations=[],intervention=intervention,carrier=carrier,active_grant=active_grant,shared_words=shared,crosscut=crosscut,status='started')
b=p=None
def save(): (out/'result.json').write_text(json.dumps(result,indent=2,default=str))
def snapshot():
    r,s=b.state();m,th,j,Q=b.medium()
    def rows(q):
        return hashlib.sha256(json.dumps([dict(x) for x in b.c.execute(q)],sort_keys=True,default=lambda x:x.hex()).encode()).hexdigest()
    return dict(version=int(r['version']),wallet=int(r['wallet']),state=hashlib.sha256(s.tobytes()).hexdigest(),jet=hashlib.sha256(j.tobytes()).hexdigest(),theta=th.tolist(),basis=Q.tolist(),history=rows('SELECT id,request,reply,settled_version FROM ticket ORDER BY rowid'),credit=rows('SELECT * FROM credit ORDER BY rowid'),ledger=rows('SELECT * FROM ledger ORDER BY seq'),archive=b.archive_info())
err=0.
def close(a,z):
    global err
    d=float(np.max(np.abs(np.asarray(a)-np.asarray(z)),initial=0));err=max(err,d);assert d<3e-11,d
def known():
    return {int(x['id'].split(':')[-1]):(json.loads(x['request']),bytes.fromhex(json.loads(x['reply'])['data']),np.array(json.loads(x['theta']))) for x in b.c.execute("SELECT ticket.id,ticket.request,ticket.reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.settled_version IS NOT NULL")}
def oracle():
    S,J=W.A.oracle(known(),np.eye(2))
    close(S,b.state()[1]);close(np.einsum('hkij,kr->hrij',J,b.medium()[3]),b.medium()[2])
    return S,J
def reopen():
    global b,p
    a=snapshot();f=b.future()
    b.close();p.c.close();b,p=B(path/'body'),Port(path/'port')
    assert snapshot()==a and b.future()==f
    result['reopens']=result.get('reopens',0)+1
def deliver(t):
    b.dispatch(p,t);assert b.commit(p,t)
    a=snapshot();assert not b.commit(p,t) and snapshot()==a
    q=json.loads(b.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()[0])
    data=known()[int(t.split(':')[-1])][1]
    assert data==raw[q['source']][q['offset']:q['offset']+len(data)]
    oracle()
    result['new_receipts']=result.get('new_receipts',0)+1
    return len(data)
try:
    result['prefix']=run_phase4_exam(rt,path,'reverse',grant,'unified_full',carrier,steps=38)
    assert result['prefix']['uses']=='5/5' and result['prefix']['wait_grants']==0
    b,p=B(path/'body'),Port(path/'port')
    raw={'contract':(W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md').read_bytes(),'history':(W.HERE.parent/'v2128_live_economy/README.zh.md').read_bytes()}
    result['inputs']={k:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in raw.items()}
    result['prefix_snapshot']=snapshot();assert result['prefix_snapshot']['version']==76
    oracle()
    # Cut ONLY the derivative-checkpoint -> later credit-start edge after
    # the original prefix. Recovery, regeneration and other starts remain.
    cuts=[]
    if crosscut:
        original_starts=B.starts
        def cut_starts(self,cut):
            choices=original_starts(self,cut)
            removed=[k for k in choices if k[0]=='archive']
            if removed:cuts.append(dict(cut=cut,removed=[list(k) for k in removed]))
            return {k:v for k,v in choices.items() if k[0]!='archive'}
        B.starts=cut_starts
    srcs=('contract','history');mapping=dict(zip(SOURCES,srcs))
    curves={};counts=Counter()
    for i,(cap,goal,n) in enumerate(schedule(35),1):
        goal=mapping[goal];p.world_cap(cap);b.grant(active_grant)
        src=srcs[(i-1)%2]
        # Only a sealed, public front and the original next-action upper
        # contact count are used. This is an explicit controlled production
        # experiment, NOT an installed policy or future-arrival forecast.
        a=b.archive_info();front=int(b.state()[0]['version'])
        # Opportunity arm has no externally supplied expiry clock: offer
        # the paid history comparison at every admissible sealed frontier.
        if (intervention!='none' and a and a['usable'] and front>a['front']
                and (intervention=='opportunity' or front+3>a['front']+U.LEASE)):
            from scripts.witness.lifecore_kernel import checkpoint_material as cm
            before=snapshot()
            counts_before=[b.c.execute("SELECT COUNT(*) FROM "+tbl).fetchone()[0] for tbl in ('obligation','ticket','credit','evidence','future_receipt')]
            keep=int(P.reserve(8))
            st,info=b.regenerate_checkpoint(keep=keep,cut=intervention=='cut',
                first_use='history' if intervention in ('history','opportunity') else None)
            after=snapshot()
            counts_after=[b.c.execute("SELECT COUNT(*) FROM "+tbl).fetchone()[0] for tbl in ('obligation','ticket','credit','evidence','future_receipt')]
            assert counts_before==counts_after
            assert all(before[k]==after[k] for k in ('version','state','jet','theta','basis','history','credit'))
            if st=='done':
                assert before['wallet']-after['wallet']==info.get('paid_now',info['fee'])
                assert info['parent_product'] is not None or info['start']==0
                S,J=oracle();o=cm.archive_row(b,front,U)
                close(P.read(o['S'],U.SHAPE),S);close(P.read(o['J'],U.JSHAPE),J[:,0:1])
                assert o['origin']==info['id'] and o['front']==front
                assert b.regenerate_checkpoint(keep=keep,cut=intervention=='cut')[0]=='unchanged'
                assert snapshot()==after
                reopen()
                assert cm.archive_row(b,front,U)['origin']==info['id']
            elif st=='budget':
                assert before==after
            elif st=='skip':
                assert intervention in ('history','opportunity')
                assert before['archive']==after['archive']
                assert before['wallet']-after['wallet']==info['planning_fee']
            elif st=='unchanged':
                assert before==after
            else:
                raise AssertionError(('unexpected regeneration status',st))
            result['regenerations'].append(dict(clock=i,status=st,info=info,before=before,after=after,keep=keep))
        t=b.issue(src,8);b.open_future(t,sources=srcs,reuse=mode)
        deliver(t);f=b.future()
        assert f is not None
        old,grad,new,reason=b.c.execute('SELECT theta_before,grad,theta_after,reason FROM credit WHERE ticket=?',(t,)).fetchone()
        old,grad,new=(np.array(json.loads(x)) for x in (old,grad,new))
        other=np.clip(old-P.RATE*np.clip(grad,-1,1),-P.BOUND,P.BOUND)
        close(new,other if f['edit'] else old)
        assert (reason=='edit')==f['edit']
        state=b.state()[1].copy()
        if i in (1,16,32,48): reopen()
        if f['stage']=='early':deliver(b.issue(*f['request']))
        if b.reveal_future(t,goal,n)=='late':deliver(b.issue(*b.future()['request']))
        assert b.reveal_future(t,goal,n)=='done' and b.future() is None
        rec=json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?',(t,)).fetchone()[0])
        curve,e=cold_curve(b,P,rec,state,[old,other]);err=max(err,e)
        prog=rec.get('program') or {}
        counts['completed']+=bool(rec['complete']);counts['funded']+=bool(prog.get('funded'))
        counts['late_refused_wallet']+=prog.get('late_refused')=='wallet_below_leaf_need'
        counts['p1_rejected_after_fee']+=prog.get('refine',{}).get('status')=='p1_rejected_after_fee'
        counts['checked']+=len(f.get('checked',()))
        counts['hits']+=len(f.get('hits',()))
        if curve:curves[t]=list(map(float,curve))
        for ori,idxs,fee,first,total in f.get('checked',()):
            assert ori in curves
            close(first,curves[ori][0]);close(total,sum(curves[ori]))
        for idx,ori in f.get('hits',()):
            assert ori in curves
        result['records'].append(dict(clock=i,seed=t,cap=cap,goal=[goal,n],record=rec,curve=list(map(float,curve)),wallet=int(b.state()[0]['wallet'])))
        result['counts']=dict(counts);result['max_error']=err
        if i%12==0:
            # Fixed external schedule, not adaptive rescue or additional grant
            # chosen after observing the outcome.
            b.grant(active_grant)
            before_count=b.c.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
            ordinary=b.issue(srcs[(i//12)%2],8);deliver(ordinary)
            after_count=b.c.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
            uid=f'block-duty:{i}';assert b.submit(uid,src)=='pending'
            req=b.c.execute('SELECT * FROM obligation WHERE id=?',(uid,)).fetchone()
            quote=b.plan_use(req);before=snapshot()
            st,reply=b.fulfill(uid);after=snapshot()
            result['duties'].append(dict(clock=i,ordinary=ordinary,new_evidence=after_count-before_count,uid=uid,quote=quote,status=st,before=before,after=after))
            if st!='done':
                result['status']='blocked_duty';break
            S,J=oracle()
            close(reply['prob'],P.predict(S,src,req['prev']))
            close(reply['dlogit'],P.dlogit(J,src,req['prev']))
            assert b.fulfill(uid)==('done',reply) and snapshot()==after
            reopen()
        save()
    else:
        result['status']='completed'
        assert len(result['records'])==48 and len(result['duties'])==4
        assert not counts['late_refused_wallet']
except Exception:
    result['status']='error';result['error']=traceback.format_exc()
finally:
    if b is not None:
        try:
            result['final']=snapshot()
            result['accounting']=reconcile_v6(b,P)
            result['ordinary_evidence']=b.c.execute('SELECT COUNT(*) FROM evidence').fetchone()[0]
            result['future_receipts']=b.c.execute('SELECT COUNT(*) FROM future_receipt').fetchone()[0]
            result['cut_access']=cuts
            result['credit_routes']=[dict(row) for row in b.c.execute(
                "SELECT reader,edit,cut,route,status,gain,shapley_gain,joint_partner FROM evidence ORDER BY seq")]
            result['paid_builds']=[dict(fee=int(x[0]),detail=json.loads(x[1])) for x in b.c.execute(
                "SELECT fee,detail FROM lease WHERE kind='post-build' ORDER BY seq")]
            result['quality']=dict(byte_losses=[dict(x) for x in b.c.execute("SELECT * FROM byte_losses ORDER BY rowid")])
            result['duty_replies']=[dict(x) for x in b.c.execute("SELECT id,source,front,status,reply FROM obligation ORDER BY rowid")]
            result['duty_plans']=len(b.continuations('duty_plan'))
            result['archive_table']=bool(b.c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive'").fetchone())
            result['pending']=[dict(x) for x in b.c.execute("SELECT id,front FROM obligation WHERE status='pending'")]
            result['max_error']=err
        except Exception:result['audit_error']=traceback.format_exc()
        finally:b.close();p.c.close()
    save()
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','duties','regenerations','quality','credit_routes','paid_builds','duty_replies')},default=str),flush=True)
print(json.dumps(dict(regenerations=[dict(clock=z['clock'],status=z['status'],info=z['info'],wallet_before=z['before']['wallet'],wallet_after=z['after']['wallet']) for z in result['regenerations']], duties=[dict(clock=z['clock'],status=z['status'],quote=z['quote'],wallet_before=z['before']['wallet']) for z in result['duties']])),flush=True)
sys.exit(int(result['status']!='completed' or bool(result.get('audit_error'))))
