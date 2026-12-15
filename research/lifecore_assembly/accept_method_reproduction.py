"""Native LC20 method reuse ablation, a bounded LC18/21 bridge.

Deny only the first eligible prior-clash hotstart in the existing compiler.
The same evidence, guards, payment rules, unknown protection and cold path stay.
No self-modification, extra training reward or hypothetical free computation.
"""
import hashlib, json, re, sqlite3, subprocess, sys
from pathlib import Path
import scripts.witness.lifecore_kernel.unified_body as native
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam

PIN = 'c04a8c7682779b82d2027014414032d66894be98'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
steps=int(sys.argv[2]);schedule=sys.argv[3]
root,_=unpack(out/'pinned')
rt=native.unified_body_type(root,share_joint_words=True,overlap_checkpoint_leases=True)
B,Port,U,A=rt
U.P.torch.set_num_threads(1)
import witness_use as W
original_demands=dict(W.DEMANDS)
sources=[original_demands[k] for k in sorted(original_demands)[-2:]]
W.DEMANDS={**original_demands,**{i:sources[j%len(sources)] for j,i in enumerate(range(40,steps+1,5))}}

def rows(c,sql,args=()):
    return [list(x) for x in c.execute(sql,args)]

def prefix(b):
    main=b.c;burn=b.burn_journal.c
    ids={sid:f'{name}:<burn-seq:{seq}>' for seq,sid,name in burn.execute(
        'SELECT seq,step_id,step_name FROM compute_burn ORDER BY seq')
        if re.fullmatch(re.escape(name)+r':[0-9a-f]{12}',sid)}
    raw='\n'.join(main.iterdump())+'\n-- BURN --\n'+'\n'.join(burn.iterdump())
    assert len(set(ids.values()))==len(ids) and not any(v in raw for v in ids.values())
    if ids:
        pattern=re.compile('|'.join(re.escape(k) for k in sorted(ids,key=len,reverse=True)))
        raw=pattern.sub(lambda m:ids[m.group(0)],raw)
    return hashlib.sha256(raw.encode()).hexdigest()

def identity(o):
    return dict(key=o.key,digest=native.digest(o.content()),origin=o.origin,
        clashes=o.payload.get('rejected_clashes',[]),cert=o.payload.get('cert'),
        action=o.payload.get('action'),consumes=o.payload.get('consumes',[]))

def wallet(b):return int(b.state()[0]['wallet'])
def seq(b):return int(b.c.execute('SELECT COALESCE(MAX(seq),0) FROM lease').fetchone()[0])
def policies(b):return [identity(o) for o in b.continuations('edit_policy')]
def semantic(p):
    return sorted((x['key'],x['action'],json.dumps(x['cert'],sort_keys=True)) for x in p)

orig_discover=native.discover_metered_with_clash_hotstart_v6
orig_compile=B._compile_policies_entry
orig_admit=B.admit_edit
result=dict(pin=PIN,steps=steps,schedule=schedule,arms={})
def save(): (out/'result.json').write_text(json.dumps(result,indent=2,default=str))

for lesion in (False,True):
    name='lesion' if lesion else 'intact'
    audit=dict(cut=None,compiles=[],admissions=[])
    ctx={}
    def discover(refuted_cells,admitted_cells,unknown_cells,meter,prior_clashes=None,dims=(2,3,2)):
        eligible=bool(prior_clashes and refuted_cells and (admitted_cells or unknown_cells))
        # First eligible hotstart, selected before outcome in both arms.
        if not eligible or audit['cut'] is not None:
            return orig_discover(refuted_cells,admitted_cells,unknown_cells,meter,prior_clashes,dims)
        b=ctx['body'];t=ctx['ticket']
        record=dict(ticket=t,prefix=prefix(b),wallet=wallet(b),prior_clashes=prior_clashes,
            parents=policies(b),refuted=sorted(refuted_cells),admitted=sorted(admitted_cells),
            unknown=sorted(unknown_cells),dims=dims,meter_before=meter.spent,
            removed=lesion,output=None)
        audit['cut']=record
        try:
            val=orig_discover(refuted_cells,admitted_cells,unknown_cells,meter,
                              [] if lesion else prior_clashes,dims)
            record['output']=val
            return val
        except native.BudgetExhausted:
            record['exhausted']=True
            raise
        finally:
            record['work']=meter.spent-record['meter_before']
            record['by_op']=dict(meter.by_op)

    def compile_entry(self,t,cut,belief,tail):
        before=seq(self);w0=wallet(self)
        ctx.update(body=self,ticket=t)
        try: answer=orig_compile(self,t,cut,belief,tail)
        finally: ctx.clear()
        if audit['cut'] is not None:
            current=policies(self)
            leases=rows(self.c,'SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq',(before,))
            audit['compiles'].append(dict(ticket=t,front=cut,before_wallet=w0,after_wallet=wallet(self),
                policies=current,leases=leases,evidence_version=self._evidence_version_digest()))
        return answer

    def admit_entry(self,t,eligible):
        answer=orig_admit(self,t,eligible)
        audit['admissions'].append([t,eligible,bool(answer)])
        return answer

    native.discover_metered_with_clash_hotstart_v6=discover
    B._compile_policies_entry=compile_entry
    B.admit_edit=admit_entry
    wd=out/name;wd.mkdir()
    try:
        sm=run_phase4_exam(rt,wd,schedule,4096,'unified_full','factored',
                           steps=steps,reinvest_from=53,offers=2)
    finally:
        native.discover_metered_with_clash_hotstart_v6=orig_discover
        B._compile_policies_entry=orig_compile
        B.admit_edit=orig_admit
    with sqlite3.connect((wd/'body').resolve().as_uri()+'?mode=ro',uri=True) as db:
        trace=dict(contacts=rows(db,'SELECT request,reply FROM ticket ORDER BY rowid'),
                   losses=rows(db,'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq'),
                   credits=rows(db,'SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version'),
                   duties=rows(db,'SELECT id,source,front,status,reply FROM obligation ORDER BY rowid'),
                   evidence=rows(db,'SELECT reader,edit,edit_applied,cut,status,gain,shapley_gain,joint_partner,joint_gamma,value FROM evidence ORDER BY seq'))
    result['arms'][name]=dict(summary=sm,audit=audit,trace=trace)
    save()

a,b=(result['arms'][x] for x in ('intact','lesion'))
x,y=(z['audit']['cut'] for z in (a,b))
matched=bool(x and y and all(x[k]==y[k] for k in ('ticket','prefix','wallet','prior_clashes','parents','refuted','admitted','unknown','dims','meter_before')))
ac=next((z for z in a['audit']['compiles'] if x and z['ticket']==x['ticket']),None)
bc=next((z for z in b['audit']['compiles'] if y and z['ticket']==y['ticket']),None)
same_guards=bool(x and y and x['output'] is not None and y['output'] is not None and x['output'][0]==y['output'][0])
same_policy=bool(ac and bc and semantic(ac['policies'])==semantic(bc['policies']))
def fee(c):return c['before_wallet']-c['after_wallet'] if c else None
work_gap=y['work']-x['work'] if x and y else None
cash_gap=fee(bc)-fee(ac) if ac and bc else None
whole={k:a['trace'][k]==b['trace'][k] for k in a['trace']}
same_admit=a['audit']['admissions']==b['audit']['admissions']
summary=dict(prefix_equal=matched,eligible_cut=bool(x and y),same_guards=same_guards,
    same_policy_certificates=same_policy,work_saved=work_gap,cash_saved=cash_gap,
    local_positive=bool(matched and same_guards and same_policy and cash_gap is not None and cash_gap>0),
    whole_equal=whole,same_admissions=same_admit,whole_saved=b['summary']['cost']-a['summary']['cost'],
    no_wait=not(a['summary']['wait_grants'] or b['summary']['wait_grants']),
    all_duties=all(z['summary']['uses']==f'{len(W.DEMANDS)}/{len(W.DEMANDS)}' for z in (a,b)),
    intact=x,lesion=y,compiler_fee_intact=fee(ac),compiler_fee_lesion=fee(bc),
    scope='One actual compiler hotstart ablation; no claim of improved learning or continuous economic closure.')
result['comparison']=summary;save()
print(json.dumps(summary,sort_keys=True,default=str),flush=True)
