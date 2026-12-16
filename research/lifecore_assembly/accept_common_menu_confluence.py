"""Two exact versions of the same native factory; compare current paid menu quotient."""
import json, sqlite3, subprocess, sys, types
from pathlib import Path
import scripts.witness.lifecore_kernel.unified_body as native
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam
BASE='2e61221ab41e7f132b80e9f2cf061acf58a8b131'
PIN='8e31fce6d63bad001771c08b7e84b5d8bed9f1bc'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
path='scripts/witness/lifecore_kernel/unified_body.py'
old=subprocess.check_output(['git','show',BASE+':'+path],text=True)
previous=types.ModuleType(native.__package__+'._historical_common_endpoint')
previous.__package__=native.__package__
previous.__file__=str(Path(path).resolve())
sys.modules[previous.__name__]=previous
exec(compile(old,path,'exec'),previous.__dict__)
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
schedule=sys.argv[2];steps=int(sys.argv[3]);grant=int(sys.argv[4])
root,_=unpack(out/'archive')
# Register the original archive module paths before importing its exam.
native.unified_body_type(root,share_joint_words=True,overlap_checkpoint_leases=True)
import witness_use as W
original_demands=dict(W.DEMANDS)
sources=[original_demands[k] for k in sorted(original_demands)[-2:]]
W.DEMANDS={**original_demands,**{i:sources[j%len(sources)] for j,i in enumerate(range(40,steps+1,5))}}
def rows(c,sql,args=()):
    return [list(x) for x in c.execute(sql,args)]
result=dict(base=BASE,pin=PIN,schedule=schedule,steps=steps,grant=grant,arms={})
def save():
    (out/'result.json').write_text(json.dumps(result,indent=2,default=str))

def fixture(B,P,module,wd,mode):
    # Isolated compiler unit fixture, never fed into an actual life stream.
    b=B(wd)
    calls=[]
    orig=module.certify_public_tree_metered
    def count(*args,**kwargs):
        calls.append(args[5]);return orig(*args,**kwargs)
    module.certify_public_tree_metered=count
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        s0,s1=b.source_alphabet()[:2]
        b.c.execute('BEGIN IMMEDIATE')
        for cell,pc in enumerate(('init','ascii')):
            for j in range(4):
                src=(s0,s1)[j%2]
                if mode=='anchor' and cell==1:
                    src=s0
                val=-.125 if src==s0 else -.25
                if mode=='anchor' and src==s1:
                    val=0.0
                if mode=='value' and cell==1:
                    val=-.5
                b.c.execute("INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f'fixture:{cell}:{j}',cell*2+j//2+1,1,0,1,'cold','observed',val,val,val,s0,pc,'d0_pos',src,'init',333,'{}'))
        b._compile_policies_entry('fixture:compiler',0,1000 if mode=='anchor' else 333,module.Stock(0,P.SAFE))
        b.c.commit()
        b.material.mark_committed_burns()
        policies=[o.content() for o in b.continuations('edit_policy')]
        fees=rows(b.c,"SELECT kind,fee,detail FROM lease WHERE kind='cond-compile' ORDER BY seq")
        return dict(calls=len(calls),policies=policies,fees=fees)
    finally:
        module.certify_public_tree_metered=orig
        b.close()

for label,module in [('baseline',previous),('common',native)]:
    rt=module.unified_body_type(root,share_joint_words=True,overlap_checkpoint_leases=True)
    B,Port,U,A=rt
    U.P.torch.set_num_threads(1)
    fixtures={k:fixture(B,U.P,module,out/(label+'-'+k),k) for k in ('same','value','anchor')}
    events=[];compiles=[]
    orig_cert=module.certify_public_tree_metered
    orig_compile=B._compile_policies_entry
    def traced(*args,**kwargs):
        meter=kwargs.get('meter')
        start=meter.spent if meter else 0
        try:
            return orig_cert(*args,**kwargs)
        finally:
            events.append(dict(context=args[5],work=(meter.spent-start) if meter else 0))
    def compile_entry(self,t,cut,belief_b,tail):
        sql="SELECT reader,edit,cut,status,seq FROM evidence ORDER BY seq"
        before=rows(self.c,sql)
        start=len(events)
        try:
            return orig_compile(self,t,cut,belief_b,tail)
        finally:
            assert before==rows(self.c,sql),'internal method production cannot append evidence'
            compiles.append(dict(ticket=t,solves=len(events)-start))
    module.certify_public_tree_metered=traced
    B._compile_policies_entry=compile_entry
    wd=out/label;wd.mkdir()
    try:
        sm=run_phase4_exam(rt,wd,schedule,grant,'unified_full','factored',
                          steps=steps,reinvest_from=53,offers=2)
    finally:
        module.certify_public_tree_metered=orig_cert
        B._compile_policies_entry=orig_compile
    with sqlite3.connect((wd/'body').resolve().as_uri()+'?mode=ro',uri=True) as db:
        trace=dict(contacts=rows(db,'SELECT request,reply FROM ticket ORDER BY rowid'),
            losses=rows(db,'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq'),
            credits=rows(db,'SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version'),
            duties=rows(db,'SELECT id,source,front,status,reply FROM obligation ORDER BY rowid'),
            evidence=rows(db,'SELECT reader,edit,edit_applied,cut,status,gain,shapley_gain,joint_partner,joint_gamma,value FROM evidence ORDER BY seq'))
        observed=rows(db,"SELECT reader,edit,cut,joint_partner FROM evidence WHERE status='observed' ORDER BY seq")
        settled={r[0] for r in db.execute('SELECT id FROM ticket WHERE settled_version IS NOT NULL')}
        assert all(r[0] in settled for r in observed)
        fees=rows(db,'SELECT kind,COUNT(*),COALESCE(SUM(fee),0) FROM lease GROUP BY kind ORDER BY kind')
        ledger=rows(db,'SELECT kind,COALESCE(SUM(delta),0) FROM ledger GROUP BY kind ORDER BY kind')
    result['arms'][label]=dict(summary=sm,trace=trace,fee=fees,ledger=ledger,events=events,compiles=compiles,
        fixtures=fixtures,observation_counts=[len(observed),len({r[0] for r in observed}),len({tuple(r[:3]) for r in observed}),sum(r[3] is not None for r in observed)])
    save()
a,b=(result['arms'][k] for k in ('baseline','common'))
local={}
for k in ('same','value','anchor'):
    x,y=a['fixtures'][k],b['fixtures'][k]
    assert x['policies']==y['policies'],k
    assert x['calls']==2 and y['calls']==(1 if k=='same' else 2),(k,x['calls'],y['calls'])
    local[k]=dict(calls=[x['calls'],y['calls']],policies=len(x['policies']),fees=[sum(r[1] for r in z['fees']) for z in (x,y)])
same={k:a['trace'][k]==b['trace'][k] for k in a['trace']}
fa,fb=({k:v for k,n,v in z['fee']} for z in (a,b))
la,lb=(dict(z['ledger']) for z in (a,b))
saving=a['summary']['cost']-b['summary']['cost']
assert saving==sum(lb.get(k,0)-la.get(k,0) for k in la.keys()|lb.keys() if k!='grant')
summary=dict(schedule=schedule,steps=steps,grant=grant,local=local,whole_equal=same,
    costs=[a['summary']['cost'],b['summary']['cost']],whole_saved=saving,
    fee_savings={k:fa.get(k,0)-fb.get(k,0) for k in sorted(fa.keys()|fb.keys())},
    duties=[a['summary']['uses'],b['summary']['uses']],wait=[a['summary']['wait_grants'],b['summary']['wait_grants']],
    nll=[a['summary']['full_byte_nll'],b['summary']['full_byte_nll']],
    certificate_solves=[len(z['events']) for z in (a,b)],
    certificate_work=[sum(e['work'] for e in z['events']) for z in (a,b)],
    observation_counts=[z['observation_counts'] for z in (a,b)],
    matched_whole_positive=all(same.values()) and saving>0 and not(a['summary']['wait_grants'] or b['summary']['wait_grants']))
result['comparison']=summary;save();print(json.dumps(summary,sort_keys=True),flush=True)
