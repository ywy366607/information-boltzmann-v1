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
# These are settlement-ordered native edges from CI 49567284248.
target_arg=sys.argv[4] if len(sys.argv)>4 else 'first'
repeated=target_arg.endswith('-lineage')
admission_only=target_arg.endswith('-admission')
target=target_arg.removesuffix('-lineage').removesuffix('-admission')
assert not (repeated or admission_only) or target!='first'
edge_targets={
    '115':('body:115','body:117','policy:0=1_1=2_2=0:500:562'),
    '130':('body:130','body:134','policy:1=2_2=0:250:500'),
}
assert target=='first' or (target in edge_targets and schedule=='reverse')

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
result=dict(pin=PIN,steps=steps,schedule=schedule,target=target_arg,arms={})
def save(): (out/'result.json').write_text(json.dumps(result,indent=2,default=str))

for lesion in (False,True):
    name='lesion' if lesion else 'intact'
    audit=dict(cut=None,compiles=[],admissions=[],root=None,root_evidence=None,root_lease=None,selected_policy_calls=[],edges=[],reached=[],grant_flow=[],admission_cut=None)
    ctx={}
    reached=set()
    def discover(refuted_cells,admitted_cells,unknown_cells,meter,prior_clashes=None,dims=(2,3,2)):
        eligible=bool(prior_clashes and refuted_cells and (admitted_cells or unknown_cells))
        # First eligible hotstart, selected before outcome in both arms.
        if not eligible or (audit['cut'] is not None and not repeated):
            return orig_discover(refuted_cells,admitted_cells,unknown_cells,meter,prior_clashes,dims)
        b=ctx['body'];t=ctx['ticket']
        resident=policies(b)
        # Filter only proof material from the specified paid product, by
        # exact within-pair identity. Preserve other parents' contributions,
        # including duplicate witnesses; leave residency, policy admission,
        # guards and current evidence unchanged.
        removed=list(prior_clashes)
        retained=[]
        if target!='first':
            origin,consumer,key=edge_targets[target]
            if audit['cut'] is None:
                if t!=consumer:
                    return orig_discover(refuted_cells,admitted_cells,unknown_cells,meter,prior_clashes,dims)
                assert audit['root'] is not None, 'target birth missing'
                matches=[p for p in resident if p['key']==key and p['origin']==origin
                         and p['digest']==audit['root']['digest']]
                assert len(matches)==1, 'exact root is not resident at consumer'
            else:
                # Only actual products downstream of the fixed root in this
                # arm, identified from publication order, not ticket number.
                # This is a dynamic policy intervention, not independent
                # per-edge counterfactuals after the first cut.
                matches=[p for p in resident if p['digest'] in reached and p['clashes']]
                if not matches:
                    return orig_discover(refuted_cells,admitted_cells,unknown_cells,meter,prior_clashes,dims)
            assert [cl for p in resident for cl in p['clashes']]==list(prior_clashes), 'native compiler inputs changed'
            removed=[cl for p in matches for cl in p['clashes']]
            retained=[cl for p in resident if p not in matches for cl in p['clashes']]
            assert removed
        record=dict(ticket=t,prefix=prefix(b) if audit['cut'] is None else None,wallet=wallet(b),prior_clashes=prior_clashes,
            removed_clashes=removed,retained_clashes=retained,
            parents=policies(b),refuted=sorted(refuted_cells),admitted=sorted(admitted_cells),
            unknown=sorted(unknown_cells),dims=dims,meter_before=meter.spent,
            removed=lesion and not admission_only,output=None)
        if audit['cut'] is None:audit['cut']=record
        audit['edges'].append(record)
        try:
            val=orig_discover(refuted_cells,admitted_cells,unknown_cells,meter,
                              retained if lesion and not admission_only else prior_clashes,dims)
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
        current=policies(self)
        leases=rows(self.c,'SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq',(before,))
        if target!='first':
            origin,consumer,key=edge_targets[target]
            if t==origin:
                born=[p for p in current if p['origin']==origin and p['key']==key]
                assert len(born)==1
                audit['root']=born[0]
                reached.add(born[0]['digest'])
                audit['root_evidence']=rows(self.c,"SELECT seq,edit,edit_applied,status,route,gain,shapley_gain FROM evidence WHERE reader=? ORDER BY seq",(t,))
                audit['root_lease']=leases
                assert any(z[3]=='observed' and z[4]=='org' for z in audit['root_evidence'])
                assert any(z[1]=='cond-compile' and z[2]>0 and not json.loads(z[3]).get('aborted') for z in leases)
        if audit['cut'] is not None:
            # Mark actual products of a targeted compilation in each arm.
            # A cold rebuilt product is still in the intervention cohort;
            # no claim that its native provenance proves actual consumption.
            selected=bool(audit['edges'] and audit['edges'][-1]['ticket']==t)
            for p in current:
                if p['origin']==t and (selected or any(q['digest'] in reached for q in p['consumes'])):
                    reached.add(p['digest'])
            audit['reached']=sorted(reached)
            audit['compiles'].append(dict(ticket=t,front=cut,before_wallet=w0,after_wallet=wallet(self),
                policies=current,leases=leases,evidence_version=self._evidence_version_digest()))
        return answer

    def admit_entry(self,t,eligible):
        if audit['cut'] is None:
            answer=orig_admit(self,t,eligible)
        else:
            # Observe the actual selected valid policy, not every resident
            # certificate. Capture identity at call time before replacement.
            original=self.material.consume_artifacts
            queries=[]
            def observe(*args,**kwargs):
                val=original(*args,**kwargs)
                role=args[0] if args else kwargs.get('role')
                if role=='edit_policy' and val['valid']:
                    obj,ok=val['valid'][0]
                    policy=identity(obj)
                    queries.append(dict(policy=policy,admitted=bool(ok),
                        expected=kwargs.get('expected_evidence_version')))
                    if (admission_only and audit['admission_cut'] is None and bool(ok)
                        and policy['action']=='skip' and policy['digest'] in reached
                        and audit['root'] and policy['digest']!=audit['root']['digest']):
                        request=self.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()
                        audit['admission_cut']=dict(ticket=t,prefix=prefix(self),wallet=wallet(self),
                            request=json.loads(request[0]) if request else None,
                            policy=policy,valid=[identity(p) for p,_ in val['valid']],
                            expected=kwargs.get('expected_evidence_version'),removed=lesion)
                        if lesion:
                            return dict(val,valid=[(p,ok) for p,ok in val['valid']
                                if native.digest(p.content())!=policy['digest']])
                return val
            self.material.consume_artifacts=observe
            try:
                answer=orig_admit(self,t,eligible)
            finally:
                del self.material.consume_artifacts
            if audit['admission_cut'] and audit['admission_cut']['ticket']==t:
                audit['admission_cut']['decision']=bool(answer)
            for q in queries:
                if q['admitted'] and not answer and q['policy']['action']=='skip':
                    audit['selected_policy_calls'].append(dict(ticket=t,**q))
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
        ledger=rows(db,'SELECT kind,COUNT(*),COALESCE(SUM(delta),0) FROM ledger GROUP BY kind ORDER BY kind')
        fees=rows(db,'SELECT kind,COUNT(*),COALESCE(SUM(fee),0) FROM lease GROUP BY kind ORDER BY kind')
        lease_events=rows(db,'SELECT seq,kind,fee,detail FROM lease ORDER BY seq')
    result['arms'][name]=dict(summary=sm,audit=audit,trace=trace,ledger=ledger,fees=fees,lease_events=lease_events)
    save()

a,b=(result['arms'][x] for x in ('intact','lesion'))
x,y=(z['audit']['cut'] for z in (a,b))
matched=bool(x and y and all(x[k]==y[k] for k in ('ticket','prefix','wallet','prior_clashes','parents','refuted','admitted','unknown','dims','meter_before','removed_clashes','retained_clashes')))
ac=next((z for z in a['audit']['compiles'] if x and z['ticket']==x['ticket']),None)
bc=next((z for z in b['audit']['compiles'] if y and z['ticket']==y['ticket']),None)
same_guards=bool(x and y and x['output'] is not None and y['output'] is not None and x['output'][0]==y['output'][0])
same_policy=bool(ac and bc and semantic(ac['policies'])==semantic(bc['policies']))
same_root=bool(target=='first' or (a['audit']['root'] and a['audit']['root']==b['audit']['root']))
root_reference=bool(target!='first' and ac and a['audit']['root'] and any(
    q['key']==a['audit']['root']['key'] and q['digest']==a['audit']['root']['digest']
    for p in ac['policies'] if p['origin']==x['ticket'] for q in p['consumes']))
# The original compiler's broad consumes list is unchanged in both arms:
# it is not by itself a causal witness. The exact solver input removal is.

def fee(c):return c['before_wallet']-c['after_wallet'] if c else None
work_gap=y['work']-x['work'] if x and y else None
cash_gap=fee(bc)-fee(ac) if ac and bc else None
whole={k:a['trace'][k]==b['trace'][k] for k in a['trace']}
same_admit=a['audit']['admissions']==b['audit']['admissions']
def lineage(arm,cut_record,comp):
    if not cut_record or not comp:
        return dict(children=[],descendants=[],actual_skip_calls=[])
    children=[p for p in comp['policies'] if p['origin']==cut_record['ticket']]
    reached={p['digest'] for p in children}
    descendants=[]
    # compiles are appended in settlement/execution order, not ticket order.
    for c in arm['audit']['compiles']:
        for p in c['policies']:
            if p['origin']==c['ticket'] and p['digest'] not in reached and any(q['digest'] in reached for q in p['consumes']):
                reached.add(p['digest'])
                descendants.append(dict(ticket=c['ticket'],key=p['key'],digest=p['digest']))
    selected=[q for q in arm['audit']['selected_policy_calls'] if q['policy']['digest'] in reached]
    return dict(children=children,descendants=descendants,actual_skip_calls=selected)
def delta_by_kind(table,sign=1):
    aa={k:(n,v) for k,n,v in a[table]}
    bb={k:(n,v) for k,n,v in b[table]}
    return {k:dict(intact=aa.get(k,(0,0))[1],lesion=bb.get(k,(0,0))[1],
                   saved=sign*(bb.get(k,(0,0))[1]-aa.get(k,(0,0))[1]))
            for k in sorted(aa.keys()|bb.keys())}
ledger_delta=delta_by_kind('ledger',-1)
lease_delta=delta_by_kind('fees')
def group_events(z):
    grouped={}
    for n,k,f,d in z['lease_events']:
        obj=json.loads(d)
        # exclude random transaction ids; group by real execution identity
        id=(k,obj.get('ticket'),obj.get('reader'),obj.get('cut'),obj.get('step'))
        v=grouped.setdefault(id,[0,0,0])
        v[0]+=f;v[1]+=obj.get('spent_units',0);v[2]+=1
    return grouped
ga,gb=group_events(a),group_events(b)
event_deltas=[dict(identity=k,intact=ga.get(k,[0,0,0]),lesion=gb.get(k,[0,0,0]))
              for k in sorted(ga.keys()|gb.keys(),key=str) if ga.get(k,[0,0,0])!=gb.get(k,[0,0,0])]
assert sum(v['saved'] for k,v in ledger_delta.items() if k!='grant')==b['summary']['cost']-a['summary']['cost']
edge_a={z['ticket']:z for z in a['audit']['edges']}
edge_b={z['ticket']:z for z in b['audit']['edges']}
paired_edges=[]
for t in edge_a:
    if t not in edge_b:continue
    u,v=edge_a[t],edge_b[t]
    same_inputs=all(u[k]==v[k] for k in ('refuted','admitted','unknown','dims','prior_clashes','removed_clashes','retained_clashes'))
    same_output=u['output'] is not None and v['output'] is not None and u['output'][0]==v['output'][0]
    paired_edges.append(dict(ticket=t,same_solver_inputs=same_inputs,same_guards=same_output,
        intact_work=u['work'],lesion_work=v['work'],work_saved=v['work']-u['work']))
summary=dict(prefix_equal=matched,same_root=same_root,root_reference=root_reference,eligible_cut=bool(x and y),same_guards=same_guards,
    same_policy_certificates=same_policy,work_saved=work_gap,cash_saved=cash_gap,
    local_positive=bool(matched and same_root and (target=='first' or root_reference) and same_guards and same_policy and cash_gap is not None and cash_gap>0),
    whole_equal=whole,same_admissions=same_admit,whole_saved=b['summary']['cost']-a['summary']['cost'],
    no_wait=not(a['summary']['wait_grants'] or b['summary']['wait_grants']),
    all_duties=all(z['summary']['uses']==f'{len(W.DEMANDS)}/{len(W.DEMANDS)}' for z in (a,b)),
    intact=x,lesion=y,compiler_fee_intact=fee(ac),compiler_fee_lesion=fee(bc),
    repeated_lineage=repeated,edge_counts=[len(edge_a),len(edge_b)],paired_edges=paired_edges,
    ledger_delta=ledger_delta,lease_delta=lease_delta,event_deltas=event_deltas,
    matched_whole_positive=bool(matched and all(whole.values()) and same_admit and b['summary']['cost']>a['summary']['cost'] and not(a['summary']['wait_grants'] or b['summary']['wait_grants'])),
    lineage_intact=lineage(a,x,ac),lineage_lesion=lineage(b,y,bc),
    root_intact=a['audit']['root'],root_lesion=b['audit']['root'],
    root_evidence_intact=a['audit']['root_evidence'],root_evidence_lesion=b['audit']['root_evidence'],
    scope='Exact first-edge cut, or dynamic descendant proof-input denial throughout the same run. Later comparisons are not separately randomized. Child/descendant skip calls are observed, not independently causal. Native provenance references may remain in lesion. No claim of improved learning or lifetime economic closure.')
# Inspect actual downstream charges and aborted work, not merely fee sums.
summary['post_build_differences']=[]
for z in event_deltas:
    if z['identity'][0]!='post-build':continue
    detail=[]
    for arm in (a,b):
        detail.append([dict(fee=f,**json.loads(d)) for _,k,f,d in arm['lease_events']
            if k=='post-build' and (k,json.loads(d).get('ticket'),json.loads(d).get('reader'),json.loads(d).get('cut'),json.loads(d).get('step'))==tuple(z['identity'])])
    summary['post_build_differences'].append(dict(identity=z['identity'],intact=detail[0],lesion=detail[1]))
u,v=a['audit']['admission_cut'],b['audit']['admission_cut']
summary['admission_only']=admission_only
summary['admission_cut_intact']=u
summary['admission_cut_lesion']=v
summary['admission_prefix_equal']=bool(u and v and all(u[k]==v[k] for k in
    ('ticket','prefix','wallet','request','policy','valid','expected')))
summary['actual_admission_effect']=bool(summary['admission_prefix_equal'] and not u['decision'] and v['decision'])
summary['full_byte_nll']={k:result['arms'][k]['summary']['full_byte_nll'] for k in ('intact','lesion')}
summary['total_read_bytes']={k:result['arms'][k]['summary']['total_read_bytes'] for k in ('intact','lesion')}
result['comparison']=summary;save()
print(json.dumps(summary,sort_keys=True,default=str),flush=True)
