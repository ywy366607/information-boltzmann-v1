"""Native proof-product consumption: current endpoint reuse versus prior common-clash body."""
import ast, hashlib, itertools, json, random, sqlite3, subprocess, sys
from pathlib import Path
import scripts.witness.lifecore_kernel.unified_body as native
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter

BASE='37a90adce4e0cd7d1ebfd82374ad8f4ef14864e2'
PIN='2e61221ab41e7f132b80e9f2cf061acf58a8b131'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
path='scripts/witness/lifecore_kernel/unified_body.py'
old=subprocess.check_output(['git','show',BASE+':'+path],text=True)
new=Path(path).read_text()
name='intersect_guard_certificates'
# The previous native function is the full cold reference. The new
# compiler's fresh-cell argument has no effect in that arm.
tree=ast.parse(old)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
ns={}
exec(compile(ast.Module(body=[node],type_ignores=[]),'<pinned baseline>','exec'),native.__dict__,ns)
baseline=ns[name];candidate=getattr(native,name)
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
schedule=sys.argv[2];steps=int(sys.argv[3]);grant=int(sys.argv[4])
def compare_local():
    from fractions import Fraction as F
    from scripts.witness.lifecore_kernel.metered_material import certify_public_tree_metered
    stats=dict(cases=0,strict_work_savings=0,baseline_work=0,candidate_work=0,fallback_cases=0)
    cells=((1,0,0),(1,0,1))
    guard=((0,1),(1,0))
    protected={(0,0,0),(0,0,1)}
    def menu(x,y):
        def build(b):
            w0=F(b,1000);w1=1-w0
            apply=[];skip=[]
            for src,w,val in [('a',w0,x),('b',w1,y)]:
                if w:
                    apply.append([src,w,F(val),20,4,None])
                    skip.append([src,w,F(0),16,0,None])
            return {'apply':apply,'skip':skip}
        return build
    for b,x,y in itertools.product((0,125,333,500,625,999,1000),(-4,-1,0),(-3,-1,0)):
        for mode in ('fresh','version','menu','missing'):
            infos={};fresh={}
            for c,xx in zip(cells,(x,y)):
                m=menu(xx,-1)
                cert=certify_public_tree_metered(m,('apply','skip'),b,16,'ev:1','cell:'+str(c))
                infos[c]=dict(cert=cert,menu_fn=m)
                fresh[c]=(cert,m,16,'ev:1')
            ev='ev:2' if mode=='version' else 'ev:1'
            if mode=='menu':
                infos[cells[0]]['menu_fn']=menu(100,100)
            if mode=='missing':
                fresh={}
            m0,m1=ComputeMeter(10000),ComputeMeter(10000)
            args=(guard,infos,protected,set(),b,16,ev)
            a=baseline(*args,meter=m0,dims=(2,1,2))
            z=candidate(*args,meter=m1,dims=(2,1,2),_fresh_cells=fresh)
            assert a==z,(b,x,y,mode,a,z)
            assert m1.spent<=m0.spent
            if mode in ('version','missing'):
                assert m0.spent==m1.spent
                stats['fallback_cases']+=1
            stats['cases']+=1
            stats['strict_work_savings']+=m1.spent<m0.spent
            stats['baseline_work']+=m0.spent
            stats['candidate_work']+=m1.spent
    return stats
result=dict(base=BASE,pin=PIN,schedule=schedule,steps=steps,grant=grant,local=compare_local(),arms={})
root,_=unpack(out/'archive')
rt=native.unified_body_type(root,share_joint_words=True,overlap_checkpoint_leases=True)
B,Port,U,A=rt
U.P.torch.set_num_threads(1)
import witness_use as W
original_demands=dict(W.DEMANDS)
sources=[original_demands[k] for k in sorted(original_demands)[-2:]]
W.DEMANDS={**original_demands,**{i:sources[j%len(sources)] for j,i in enumerate(range(40,steps+1,5))}}
orig_compile=B._compile_policies_entry
def rows(c,sql,args=()):
    return [list(x) for x in c.execute(sql,args)]
def save():
    (out/'result.json').write_text(json.dumps(result,indent=2,default=str))
for label,fn in [('baseline',baseline),('common',candidate)]:
    events=[];compiles=[]
    def traced(guard,refuted_certs,admitted_ids,unknown_ids,belief_b,safe_floor,ev_ver,
               meter=None,dims=(2,3,2),*,_fresh_cells=None):
        start=meter.spent if meter else 0
        rec=dict(cells=len(refuted_certs),fresh=len(_fresh_cells or {}))
        try:
            kwargs=dict(meter=meter,dims=dims)
            if label=='common':
                kwargs['_fresh_cells']=_fresh_cells
            ans=fn(guard,refuted_certs,admitted_ids,unknown_ids,belief_b,safe_floor,ev_ver,**kwargs)
            rec['complete']=True
            return ans
        finally:
            rec.update(work=(meter.spent-start) if meter else 0,complete=rec.get('complete',False))
            events.append(rec)
    def compile_entry(self,t,cut,belief_b,tail):
        sql="SELECT reader,edit,cut,status,seq FROM evidence ORDER BY seq"
        before=rows(self.c,sql)
        try:return orig_compile(self,t,cut,belief_b,tail)
        finally:
            after=rows(self.c,sql)
            assert before==after,'internal method production cannot append an observation'
            compiles.append(dict(ticket=t,observations=sum(r[3]=='observed' for r in before)))
    setattr(native,name,traced);B._compile_policies_entry=compile_entry
    wd=out/label;wd.mkdir()
    try:
        sm=run_phase4_exam(rt,wd,schedule,grant,'unified_full','factored',
                           steps=steps,reinvest_from=53,offers=2)
    finally:
        setattr(native,name,candidate);B._compile_policies_entry=orig_compile
    with sqlite3.connect((wd/'body').resolve().as_uri()+'?mode=ro',uri=True) as db:
        trace=dict(contacts=rows(db,'SELECT request,reply FROM ticket ORDER BY rowid'),
            losses=rows(db,'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq'),
            credits=rows(db,'SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version'),
            duties=rows(db,'SELECT id,source,front,status,reply FROM obligation ORDER BY rowid'),
            evidence=rows(db,'SELECT reader,edit,edit_applied,cut,status,gain,shapley_gain,joint_partner,joint_gamma,value FROM evidence ORDER BY seq'))
        observed=rows(db,"SELECT reader,edit,cut,joint_partner FROM evidence WHERE status='observed' ORDER BY seq")
        settled={r[0] for r in db.execute('SELECT id FROM ticket WHERE settled_version IS NOT NULL')}
        assert all(r[0] in settled for r in observed)
        fee=rows(db,'SELECT kind,COUNT(*),COALESCE(SUM(fee),0) FROM lease GROUP BY kind ORDER BY kind')
        ledger=rows(db,'SELECT kind,COALESCE(SUM(delta),0) FROM ledger GROUP BY kind ORDER BY kind')
    result['arms'][label]=dict(summary=sm,trace=trace,fee=fee,ledger=ledger,events=events,
        compiles=compiles,observed_rows=len(observed),distinct_reader_count=len({r[0] for r in observed}),
        distinct_reader_edit_cut=len({tuple(r[:3]) for r in observed}),joint_rows=sum(r[3] is not None for r in observed))
    save()
a,b=(result['arms'][k] for k in ('baseline','common'))
same={k:a['trace'][k]==b['trace'][k] for k in a['trace']}
fees=lambda z:{k:v for k,n,v in z['fee']}
fa,fb=fees(a),fees(b)
ls=lambda z:dict(z['ledger'])
la,lb=ls(a),ls(b)
saving=a['summary']['cost']-b['summary']['cost']
assert saving==sum(lb.get(k,0)-la.get(k,0) for k in la.keys()|lb.keys() if k!='grant')
summary=dict(schedule=schedule,steps=steps,grant=grant,local=result['local'],
    whole_equal=same,costs=[a['summary']['cost'],b['summary']['cost']],whole_saved=saving,
    fee_savings={k:fa.get(k,0)-fb.get(k,0) for k in sorted(fa.keys()|fb.keys())},
    duties=[a['summary']['uses'],b['summary']['uses']],wait=[a['summary']['wait_grants'],b['summary']['wait_grants']],
    nll=[a['summary']['full_byte_nll'],b['summary']['full_byte_nll']],
    work=[sum(e['work'] for e in z['events']) for z in (a,b)],
    intersection_calls=[len(z['events']) for z in (a,b)],
    observation_counts=[[z['observed_rows'],z['distinct_reader_count'],z['distinct_reader_edit_cut'],z['joint_rows']] for z in (a,b)],
    compiles=[len(z['compiles']) for z in (a,b)],
    matched_whole_positive=all(same.values()) and saving>0 and not(a['summary']['wait_grants'] or b['summary']['wait_grants']))
result['comparison']=summary;save();print(json.dumps(summary,sort_keys=True),flush=True)
