"""Compare the existing explicit checkpoint contract with shared paid first-use in actual fulfilled readouts."""
import json, sqlite3, subprocess, sys, types
from pathlib import Path
import scripts.witness.lifecore_kernel.unified_body as native
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam
BASE='1bc19ffcdf969640fe92d25c27bba4f44557c6ab'
PIN='1bc19ffcdf969640fe92d25c27bba4f44557c6ab'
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

local={}
for label in ('baseline','common'):
    rt=native.unified_body_type(root,share_joint_words=True,overlap_checkpoint_leases=True)
    B,Port,U,A=rt
    U.P.torch.set_num_threads(1)
    events=[];compiles=[]
    orig_fulfill=B.fulfill
    def fulfill(self,uid,*args,**kwargs):
        if label=='common':
            kwargs['first_use']='history'
        return orig_fulfill(self,uid,*args,**kwargs)
    B.fulfill=fulfill
    wd=out/label;wd.mkdir()
    try:
        sm=run_phase4_exam(rt,wd,schedule,grant,'unified_full','factored',
                          steps=steps,reinvest_from=53,offers=2)
    finally:
        B.fulfill=orig_fulfill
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
        events=rows(db,"SELECT fee,detail FROM lease WHERE kind='regen' AND json_extract(detail,'$.recovery_paid')=1 ORDER BY seq")
        compiles=rows(db,"SELECT fee,detail FROM lease WHERE kind='archive' ORDER BY seq")
    result['arms'][label]=dict(summary=sm,trace=trace,fee=fees,ledger=ledger,events=events,compiles=compiles,
        observation_counts=[len(observed),len({r[0] for r in observed}),len({tuple(r[:3]) for r in observed}),sum(r[3] is not None for r in observed)])
    save()
a,b=(result['arms'][k] for k in ('baseline','common'))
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
    real_readout_quotes=[len(z['events']) for z in (a,b)],
    paid_quote_fees=[sum(e[0] for e in z['events']) for z in (a,b)],
    publications=[len(z['compiles']) for z in (a,b)],
    quote_details=b['events'],
    observation_counts=[z['observation_counts'] for z in (a,b)],
    matched_whole_positive=all(same.values()) and saving>0 and not(a['summary']['wait_grants'] or b['summary']['wait_grants']))
result['comparison']=summary;save();print(json.dumps(summary,sort_keys=True),flush=True)
