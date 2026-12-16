import sys, json, sqlite3, hashlib, subprocess, re, inspect, textwrap
from pathlib import Path
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.unified_body import unified_body_type
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam

PIN = '7f00a4008efae72ae4016c3b5d7f48fb0c221693'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip() == PIN
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
target, steps = sys.argv[2], int(sys.argv[3])
pulse_extra=int(sys.argv[4])
world_phase=sys.argv[5] if len(sys.argv)>5 else 'after'
assert world_phase in ('after','before','split')
assert world_phase=='after' or pulse_extra==0
pulse_clock={'107':53,'114':55,'128':60,'135':62}[target]
assert pulse_extra in (0,2,4,6)
# Preregistered from CI 49550904285, job 152564612448.
targets = {
    '107': ('body:107','body:108','alt:101:0',106,538,'acf148fce84314337fa840f917722f1c51164cb27dbfc6646ac43781e4216355'),
    '114': ('body:114','body:115','alt:107:0',113,574,'948abfc2f46f7396995c8f53f90ae00e3a99d885f3e309a48098d8d3df10d702'),
    '128': ('body:128','body:130','alt:114:0',127,643,'3a8f4b5d643189a6f2391620d4881d2e6c4017f9a8fabdb0b4d1fdf2b8e7b32a'),
    '135': ('body:135','body:137','alt:118:1',134,672,'6df2eb1971d90d258c7d65dbd1c509a6a35867127939fe6610ef26a426dd78d1'),
}
birth_ticket, reader, key, front, reference_receipt, reference_digest = targets[target]
root, hashes = unpack(out/'pinned')
rt = unified_body_type(root,share_joint_words=True)
B, Port, U, A = rt
U.P.torch.set_num_threads(1)
import witness_use as W
original_demands = dict(W.DEMANDS)
sources = [original_demands[k] for k in sorted(original_demands)[-2:]]
W.DEMANDS = {**original_demands, **{i:sources[j%len(sources)] for j,i in enumerate(range(40,steps+1,5))}}
orig_cont, orig_credit, orig_grant = B.continuations, B.postuse_credit, B.grant
orig_overlap = B._overlap_checkpoint_leases
orig_admit, orig_compile = B.admit_edit, B._compile_policies_entry

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def pack(x):
    return json.dumps(x,sort_keys=True,default=str)

def rows(c, sql, args=()):
    return [list(x) for x in c.execute(sql,args)]

def canonical_dump(main, burn):
    # Alpha-rename only registered generated compute transaction IDs.
    # The same bijection is applied to both DBs, preserving all references,
    # operation names, sequence, charge/status, content and all other data.
    idmap = {}
    for seq,sid,name in burn.execute('SELECT seq,step_id,step_name FROM compute_burn ORDER BY seq'):
        if re.fullmatch(re.escape(name)+r':[0-9a-f]{12}',sid):
            idmap[sid] = f'{name}:<burn-seq:{seq}>'
    assert len(set(idmap.values()))==len(idmap)
    raw = '\n'.join(main.iterdump())+'\n-- BURN JOURNAL --\n'+'\n'.join(burn.iterdump())
    assert not any(v in raw for v in idmap.values())
    if not idmap:return raw
    pattern = re.compile('|'.join(re.escape(k) for k in sorted(idmap,key=len,reverse=True)))
    return pattern.sub(lambda m:idmap[m.group(0)],raw)

def full_prefix(b):
    return digest(canonical_dump(b.c,b.burn_journal.c))

def normalization_selftest():
    def make(ids,swap=False,fee=4):
        m, j = sqlite3.connect(':memory:'), sqlite3.connect(':memory:')
        m.execute('CREATE TABLE lease(seq INTEGER PRIMARY KEY, detail TEXT, fee INTEGER)')
        j.execute('CREATE TABLE compute_burn(seq INTEGER PRIMARY KEY,step_id TEXT,step_name TEXT)')
        for i,sid in enumerate(ids,1):
            j.execute('INSERT INTO compute_burn VALUES(?,?,?)',(i,sid,'proof'))
            m.execute('INSERT INTO lease VALUES(?,?,?)',(i,pack(dict(step_id=ids[2-i] if swap else sid)),fee))
        result=canonical_dump(m,j)
        m.close();j.close()
        return result
    ids=['proof:0123456789ab','proof:1123456789ab']
    renamed=['proof:2123456789ab','proof:3123456789ab']
    assert make(ids)==make(renamed)
    assert make(ids)!=make(renamed,swap=True)
    assert make(ids)!=make(renamed,fee=5)

normalization_selftest()

# Only the offline exam gets a preregistered additional opportunity
# block on the known consumption clock, after both original offers.
# No change to the native body, source data, grants, prices, or rights.
# Snapshot public/factual state at every offer before policy executes.
import scripts.witness.lifecore_kernel.phase6_cumulative_study as exam_module
source=textwrap.dedent(inspect.getsource(run_phase4_exam))
old='for slot in range(offers):'
new=f'for slot in range(offers+({pulse_extra} if i=={pulse_clock} else 0)):'
assert source.count(old)==1
source=source.replace(old,new)
# Change only the external opportunity clock, after the preregistered
# historical root/consumer clock. Same number of slots, same source
# rule, fixed grant schedule and native admission. At a pre-grant offer
# the current round's mandatory reads have not happened: reserve their
# public source span too. No new reserve or internal policy is installed.
if world_phase!='after':
    before_count='offers' if world_phase=='before' else 'min(1,offers)'
    old_loop="        for i in range(1, steps + 1):\n            b.grant(grant)"
    new_loop=("        for i in range(1, steps + 1):\n"
              +f"            if offers and i >= reinvest_from and i > {pulse_clock}:\n"
              +f"                for slot in range({before_count}):\n"
              +"                    reinvestment.append(optional_contact(i,slot,before_grant=True))\n"
              +"            b.grant(grant)")
    assert source.count(old_loop)==1
    source=source.replace(old_loop,new_loop)
    assert source.count(new)==1
    source=source.replace(new, f'for slot in range(({before_count} if i>{pulse_clock} else 0),offers):')
    old_sig='def optional_contact(clock, slot):'
    assert source.count(old_sig)==1
    source=source.replace(old_sig,'def optional_contact(clock, slot, *, before_grant=False):')
    old_span='available = len(raw[src])-offsets[src]-8*(steps-clock)'
    assert source.count(old_span)==1
    source=source.replace(old_span,'available = len(raw[src])-offsets[src]-8*(steps-clock+int(before_grant))')
    old_entry='offset=offsets[src],min_reserve=hold(N_BLOCK))'
    assert source.count(old_entry)==1
    source=source.replace(old_entry,"offset=offsets[src],min_reserve=hold(N_BLOCK),offer_phase='before' if before_grant else 'after')")
marker="        if b.c.execute(\"SELECT 1 FROM obligation WHERE status='pending'\").fetchone():"
instrumentation=(
    "        entry['factual_core'] = dict(state=sha256(b.state()[1].tobytes()).hexdigest(),"
    "theta=b.medium()[1].tolist(),jet=sha256(b.medium()[2].tobytes()).hexdigest(),"
    "contacts=sha256(json.dumps(received,sort_keys=True,default=str).encode()).hexdigest(),"
    "credit=sha256(json.dumps([list(r) for r in b.c.execute('SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version')]).encode()).hexdigest())\n"
    "        entry['alt_keys_before']=sorted(alt_products())\n")
assert source.count(marker)==1
source=source.replace(marker,instrumentation+marker)
exec(compile(source,'<public-opportunity-probe>','exec'),exam_module.__dict__)
run_phase4_exam=exam_module.run_phase4_exam

def org_identity(o):
    return dict(key=o.key,origin=o.origin,front=int(o.payload['front']),
                digest=digest(o.content()))

def fees_at(b):
    return int(b.c.execute('SELECT COALESCE(MAX(seq),0) FROM lease').fetchone()[0])

def wallet(b):
    return int(b.state()[0]['wallet'])

def save(r):
    (out/'result.json').write_text(json.dumps(r,indent=2,default=str))

result = dict(pin=PIN, target=target, steps=steps, reference_run=49550904285,
              reference_receipt=reference_receipt,reference_digest=reference_digest,pulse_clock=pulse_clock,pulse_extra=pulse_extra,world_phase=world_phase,arms={})
for name in ('intact','lesion','method_only'):
    cut = name=='lesion'
    method_only = name=='method_only'
    cohort=set()
    audit = dict(route_candidates=[],entry=None,exit=None,grants=[],method_compiles=[],method_admissions=[],method_target=None,method_intervention=None,policy_births=[])
    B._overlap_checkpoint_leases = True

    def traced_cont(self, role=None):
        orgs = orig_cont(self,role)
        caller = sys._getframe(1)
        # Only the actual route lookup. Do not change target selection,
        # residency, active rights, pruning, publication, or audit reads.
        if role != 'alt_state' or caller.f_code.co_name != 'postuse_credit' or caller.f_locals.get('t') != reader:
            return orgs
        matches = [o for o in orgs if o.key==key and o.origin==birth_ticket
                   and int(o.payload['front'])==front]
        if not matches:
            return orgs
        assert len(matches)==1
        o = matches[0]
        identity = org_identity(o)
        expected = (result['arms']['intact']['audit']['route_candidates'][0]['identity']
                    if cut and result['arms']['intact']['audit']['route_candidates'] else None)
        remove = bool(cut and expected == identity)
        audit['route_candidates'].append(dict(identity=identity,
            selected_edit=caller.f_locals.get('v'),selected_applied=caller.f_locals.get('is_applied'),
            prefix=full_prefix(self),wallet=wallet(self),removed=remove))
        return [x for x in orgs if x is not o] if remove else orgs

    def traced_credit(self,t,q,data,p):
        if t != reader:
            return orig_credit(self,t,q,data,p)
        assert audit['entry'] is None
        seq = fees_at(self)
        audit['entry'] = dict(wallet=wallet(self),lease_seq=seq,prefix=full_prefix(self))
        answer = orig_credit(self,t,q,data,p)
        lease = rows(self.c,'SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq',(seq,))
        ev = rows(self.c,"SELECT edit,edit_applied,cut,status,gain,shapley_gain,joint_partner,joint_gamma,value,route FROM evidence WHERE reader=? ORDER BY rowid",(t,))
        successor = next((o for o in orig_cont(self,'alt_state') if o.key==key),None)
        audit['exit'] = dict(wallet=wallet(self),lease=lease,evidence=ev,
             successor=org_identity(successor) if successor else None,
             consumes=successor.payload.get('consumes',[]) if successor else [])
        return answer

    def traced_grant(self,n):
        before=wallet(self)
        front=int(self.state()[0]['version'])
        g0=int(self.c.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0])
        answer=orig_grant(self,n)
        g1=int(self.c.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0])
        audit['grants'].append(dict(front=front,offered=n,accepted=g1-g0,before=before,after=wallet(self)))
        return answer

    def policy_identity(o):
        return dict(key=o.key,digest=digest(o.content()),origin=o.origin,
             action=o.payload.get('action'),certificate=o.payload.get('cert'),
             consumes=o.payload.get('consumes',[]))

    def traced_compile(self,t,cut,belief_b,tail):
        before={o.key:policy_identity(o) for o in orig_cont(self,'edit_policy')}
        seq=fees_at(self)
        answer=orig_compile(self,t,cut,belief_b,tail)
        after={o.key:policy_identity(o) for o in orig_cont(self,'edit_policy')}
        new=[p for p in after.values() if p['origin']==t and
             (p['key'] not in before or p['digest']!=before[p['key']]['digest'])]
        fee_rows=rows(self.c,"SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq",(seq,))
        for p in new:
            if t==reader or any(q['digest'] in cohort for q in p['consumes']):
                cohort.add(p['digest'])
                audit['policy_births'].append(dict(ticket=t,policy=p,
                    lease=[x for x in fee_rows if x[1]=='cond-compile']))
        if int(t.split(':')[-1])>=int(reader.split(':')[-1]):
            audit['method_compiles'].append(dict(ticket=t,front=cut,belief=belief_b,
                evidence_version=self._evidence_version_digest(),
                evidence=rows(self.c,"SELECT seq,edit,edit_applied,status,shapley_gain FROM evidence WHERE reader=? ORDER BY seq",(t,)),
                fees=rows(self.c,"SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq",(seq,)),
                before=list(before.values()),after=list(after.values())))
        return answer

    def traced_admit(self,t,eligible):
        # Observe the native material consumer's returned candidates.
        # No extra policy evaluation, forced decision, or modification.
        consume=self.material.consume_artifacts
        queries=[]
        def observed_consume(*args,**kwargs):
            result=consume(*args,**kwargs)
            role=args[0] if args else kwargs.get('role')
            if role=='edit_policy':
                valid=[dict(policy=policy_identity(o),admitted=ok) for o,ok in result['valid']]
                context=args[2] if len(args)>2 else kwargs.get('context')
                expected=kwargs.get('expected_evidence_version')
                queries.append(dict(context=context,expected=expected,valid=valid,
                   stale=[policy_identity(o) for o in result['stale']]))
                if valid and valid[0]['admitted'] and valid[0]['policy']['action']=='skip':
                    p=valid[0]['policy']
                    target_record=(globals()['result']['arms'].get('intact',{}).get('audit',{}).get('method_target')
                                   if method_only else None)
                    is_candidate=(name=='intact' and audit['method_target'] is None and
                                  p['digest'] in cohort)
                    is_target=(method_only and audit['method_intervention'] is None and
                               target_record is not None and t==target_record['ticket'] and
                               p==target_record['policy'])
                    if is_candidate or is_target:
                        rq=self.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()
                        record=dict(ticket=t,policy=p,valid=valid,context=context,expected=expected,
                            request=json.loads(rq[0]) if rq else None,prefix=full_prefix(self),wallet=wallet(self))
                        if is_candidate:
                            audit['method_target']=record
                        elif record==target_record:
                            # Experimental denial of exactly the selected, currently
                            # valid artifact. All remaining native choices survive.
                            audit['method_intervention']=dict(record=record)
                            result=dict(result)
                            result['valid']=[(o,ok) for o,ok in result['valid']
                                             if digest(o.content())!=p['digest']]
                            result['consumes']=[x for x in result['consumes'] if x['digest']!=p['digest']]
                        else:
                            audit['method_intervention']=dict(record=record,prefix_mismatch=True)
            return result
        self.material.consume_artifacts=observed_consume
        try:
            answer=orig_admit(self,t,eligible)
        finally:
            del self.material.consume_artifacts
        for label in ('method_target','method_intervention'):
            rec=audit[label]
            if rec is not None:
                target_t=rec.get('ticket',rec.get('record',{}).get('ticket'))
                if target_t==t:
                    audit[label+'_decision']=bool(answer)
        if int(t.split(':')[-1])>=int(reader.split(':')[-1]):
            request=self.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()
            audit['method_admissions'].append(dict(ticket=t,eligible=eligible,
                 request=json.loads(request[0]) if request else None,admit=bool(answer),
                 queries=queries,wallet=wallet(self)))
        return answer

    B.continuations, B.postuse_credit, B.grant = traced_cont, traced_credit, traced_grant
    B.admit_edit, B._compile_policies_entry = traced_admit, traced_compile
    wd = out/name; wd.mkdir()
    try:
        sm = run_phase4_exam(rt,wd,'reverse',4096,'unified_full','factored',
                            steps=steps,reinvest_from=53,offers=2)
    finally:
        B.continuations, B.postuse_credit, B.grant = orig_cont, orig_credit, orig_grant
        B.admit_edit, B._compile_policies_entry = orig_admit, orig_compile
        B._overlap_checkpoint_leases = orig_overlap
    with sqlite3.connect((wd/'body').resolve().as_uri()+'?mode=ro',uri=True) as db:
        ledger=rows(db,'SELECT kind,COALESCE(SUM(delta),0) FROM ledger GROUP BY kind ORDER BY kind')
        lease=rows(db,'SELECT kind,COUNT(*),COALESCE(SUM(fee),0) FROM lease GROUP BY kind ORDER BY kind')
        trace = dict(contacts=rows(db,'SELECT request,reply FROM ticket ORDER BY rowid'),
                     duties=rows(db,'SELECT id,source,front,status,reply FROM obligation ORDER BY rowid'),
                     credits=rows(db,'SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version'),
                     losses=rows(db,'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq'),
                     grants=rows(db,"SELECT delta FROM ledger WHERE kind='grant' ORDER BY rowid"))
    result['arms'][name] = dict(summary=sm,audit=audit,trace=trace,ledger=ledger,lease=lease)
    save(result)

a,b = result['arms']['intact'],result['arms']['lesion']
aa,bb = a['audit'],b['audit']
roots = [x for x in a['summary']['optional_birth_receipts'] if x['ticket']==birth_ticket and x['key']==key and x['front']==front]
uses = [x for x in a['summary']['optional_descendant_uses'] if x['ticket']==reader and x['root'] in roots]
ca,cb = aa['route_candidates'],bb['route_candidates']
identity_ok = bool(len(roots)==len(uses)==len(ca)==len(cb)==1
    and ca[0]['identity']==cb[0]['identity']
    and ca[0]['identity']['digest']==roots[0]['digest']==uses[0]['parent_digest']
    and aa['entry']==bb['entry'] and ca[0]['prefix']==cb[0]['prefix']
    and not ca[0]['removed'] and cb[0]['removed'])
def semantic_evidence(z):
    return [x[:-1] for x in z['exit']['evidence']] if z['exit'] else []
def sem_equal(x,y):
    if not x or len(x)!=len(y): return False
    for u,v in zip(x,y):
        for i,(p,q) in enumerate(zip(u,v)):
            if i in (4,5,7,8) and p is not None and q is not None:
                if abs(p-q)>3e-11:return False
            elif p!=q:return False
    return all(x[3]=='observed' for x in x)

local_quality = sem_equal(semantic_evidence(aa),semantic_evidence(bb))
local_cost = lambda z: z['entry']['wallet']-z['exit']['wallet'] if z['entry'] and z['exit'] else None
local_a,local_b = local_cost(aa),local_cost(bb)
local_saving = local_b-local_a if local_a is not None and local_b is not None else None
birth_fee = roots[0]['fee'] if len(roots)==1 else None
exact_successor = bool(uses and uses[0].get('successor_digest') and aa['exit']
    and aa['exit']['successor'] and aa['exit']['successor']['digest']==uses[0]['successor_digest']
    and any(x.get('key')==key and x.get('digest')==uses[0]['parent_digest'] for x in aa['exit']['consumes']))
cold_observed = bool(bb['exit'] and any(x[3]=='observed' and x[-1]!='org' for x in bb['exit']['evidence'])
    and not any(x[-1]=='org' for x in bb['exit']['evidence']))
same = {k:a['trace'][k]==b['trace'][k] for k in ('contacts','duties','credits','losses')}
total_saving = b['summary']['cost']-a['summary']['cost']
no_wait = not(a['summary']['wait_grants'] or b['summary']['wait_grants'])
all_duties = all(z['summary']['uses']==f'{len(W.DEMANDS)}/{len(W.DEMANDS)}' for z in (a,b))
local_net = local_saving-birth_fee if local_saving is not None and birth_fee is not None else None
# Different future histories are open-life results, never matched-quality economics.
# A local debit advantage does not establish lifetime rent or Tier3.
compare = dict(identity_and_prefix_equal=identity_ok, reference_digest_equal=bool(roots and roots[0]['digest']==reference_digest),
    exact_successor=exact_successor, cold_observed=cold_observed, same_local_evidence=local_quality,
    local_cost_intact=local_a,local_cost_lesion=local_b,local_saving=local_saving,
    original_paid_birth_fee=birth_fee,local_saving_less_birth_fee=local_net,
    local_positive_witness=bool(identity_ok and exact_successor and cold_observed and local_quality and local_net is not None and local_net>0),
    whole_trace_equal=same,whole_saving=total_saving,
    matched_whole_positive=bool(identity_ok and exact_successor and cold_observed and local_quality and all(same.values()) and no_wait and all_duties and total_saving>0),
    no_wait=no_wait,all_duties=all_duties,
    further_optional_births={z:len(result['arms'][z]['summary']['optional_birth_receipts']) for z in ('intact','lesion')},
    further_optional_uses={z:len(result['arms'][z]['summary']['optional_descendant_uses']) for z in ('intact','lesion')},
    note='Exact one-edge denial after paid birth. Both arms retain all other catalysts. Physical rent, generalization and multi-generation net closure remain separate.')
# Audit whether an extra saving survives the next grant cap and
# reaches actual subsequent reading/production. No change to grants.
grant_carry=[]
for x,y in zip(aa['grants'],bb['grants']):
    if (x['front'],x['offered'])!=(y['front'],y['offered']):break
    pre=x['before']-y['before'];post=x['after']-y['after']
    absorbed=y['accepted']-x['accepted']
    assert pre-post==absorbed
    grant_carry.append(dict(front=x['front'],before_gap=pre,after_gap=post,absorbed=absorbed))
offers_a={(z['clock'],z['slot']):z for z in a['summary']['reinvestment']}
offers_b={(z['clock'],z['slot']):z for z in b['summary']['reinvestment']}
offer_diffs=[]
for k in sorted(offers_a.keys() & offers_b.keys()):
    x,y=offers_a[k],offers_b[k]
    sig=lambda z:tuple(z.get(p) for p in ('source','front','offset','status','bytes','paid_births','observed'))
    if sig(x)!=sig(y):
        offer_diffs.append(dict(clock=k[0],slot=k[1],intact=x,lesion=y,
             same_public_cut=all(x.get(p)==y.get(p) for p in ('source','front','offset'))))
# Birth counts include cold rebuilds: not independent new knowledge.
# No assertion of causal reinvestment from these observational counts.
compare['grant_carry']=grant_carry
compare['first_offer_difference']=offer_diffs[0] if offer_diffs else None
compare['offer_difference_count']=len(offer_diffs)
compare['birth_fee_accounting']='direct paid publication only, not full discovery/physical cost'
pulse=[]
for k in sorted(offers_a.keys() & offers_b.keys()):
    if k[0]!=pulse_clock or k[1]<2:continue
    x,y=offers_a[k],offers_b[k]
    same_public=all(x.get(p)==y.get(p) for p in ('source','front','offset','min_reserve','tail'))
    same_core=x['factual_core']==y['factual_core']
    # This gate uses the actual native minimum and tail, not a
    # manually chosen new birth price or a hypothetical quote.
    required=x.get('min_reserve',0)+x.get('tail',0)
    strict_gate=bool(identity_ok and local_quality and local_saving>0 and same_public and same_core
        and x['status']=='done' and y['status']=='budget'
        and y['before']<required<=x['before'])
    prior=set(x['alt_keys_before']) | set(y['alt_keys_before'])
    new_roots=[z for z in a['summary']['optional_birth_receipts']
               if z['ticket']==x.get('ticket') and z['key'] not in prior]
    later_uses=[z for z in a['summary']['optional_descendant_uses'] if z['root'] in new_roots]
    pulse.append(dict(clock=k[0],slot=k[1],same_public_cut=same_public,same_factual_core=same_core,
         strict_resource_gate=strict_gate,required=required,intact=x,lesion=y,
         distinct_paid_roots=new_roots,later_paid_uses=later_uses,
         gate_and_distinct_birth=bool(strict_gate and new_roots),
         gate_birth_and_later_use=bool(strict_gate and new_roots and later_uses)))
compare['pulse_clock']=pulse_clock
compare['pulse_extra']=pulse_extra
compare['pulse_results']=pulse
compare['resource_birth_candidate']=any(z['gate_and_distinct_birth'] for z in pulse)
compare['resource_birth_and_use_candidate']=any(z['gate_birth_and_later_use'] for z in pulse)
compare['boundary']='Same factual core is not identity of all resident organizations; resource gate is directly observed but full mediation requires separate control. Pulse selection is exploratory, not held-out.'
# LC18→LC20→LC21: evidence and policy production/consumption in
# exactly the same native run. A newly published policy must be
# valid, selected, and actually return skip to count as a use.
method={}
for name,z in (('intact',aa),('lesion',bb)):
    births=[p for c in z['method_compiles'] if c['ticket']==reader
            for p in c['after'] if p['origin']==reader]
    identities={(p['key'],p['digest']) for p in births}
    uses=[]
    for call in z['method_admissions']:
        if call['admit']:continue
        for q in call['queries']:
            if not q['valid']:continue
            p=q['valid'][0]['policy']
            if q['valid'][0]['admitted'] and p['action']=='skip' and (p['key'],p['digest']) in identities:
                uses.append(dict(ticket=call['ticket'],policy=p,request=call['request']))
    method[name]=dict(births=births,actual_direct_uses=uses,
        compile_at_edge=[c for c in z['method_compiles'] if c['ticket']==reader],
        later_admission_count=len(z['method_admissions']))
by_b={z['ticket']:z for z in bb['method_admissions']}
divergences=[]
for x in aa['method_admissions']:
    y=by_b.get(x['ticket'])
    if y and x['request']==y['request'] and x['admit']!=y['admit']:
        divergences.append(dict(ticket=x['ticket'],intact=x,lesion=y))
compare['method_lineage']=method
compare['same_request_admission_differences']=divergences
compare['method_boundary']='Exact direct policy uses only. Admission divergences after trajectory separation are descriptive; no RSI or independent policy causal effect asserted.'
# Both exact-edge interventions now use the same intact life and same body pin.
# The recorded consumes ancestry is provenance, not proof that every edge
# has an independent marginal effect. Only selected exact cuts are causal.
c=result['arms']['method_only'];cc=c['audit']
target_record=aa['method_target'];intervention=cc['method_intervention']
matched_method=bool(target_record and intervention and not intervention.get('prefix_mismatch')
                    and target_record==intervention['record'])
decision_changed=bool(matched_method and aa.get('method_target_decision') is False
                     and cc.get('method_intervention_decision') is True)
def economic(other):
    la,lb=dict(a['ledger']),dict(other['ledger'])
    saving=other['summary']['cost']-a['summary']['cost']
    split={k:la.get(k,0)-lb.get(k,0) for k in la.keys()|lb.keys() if k!='grant'}
    assert sum(split.values())==saving
    return dict(saving=saving,fee_components=split,
        accepted_grant_gap=other['summary']['accepted_grants']-a['summary']['accepted_grants'],
        wallet_advantage=a['summary']['final_wallet']-other['summary']['final_wallet'],
        full_trace_equal={k:a['trace'][k]==other['trace'][k] for k in ('contacts','duties','credits','losses')},
        nll=[a['summary']['full_byte_nll'],other['summary']['full_byte_nll']],
        bytes=[a['summary']['total_read_bytes'],other['summary']['total_read_bytes']],
        duties=[a['summary']['uses'],other['summary']['uses']],
        waits=[a['summary']['wait_grants'],other['summary']['wait_grants']])
ek=economic(b);em=economic(c)
for e in (ek,em):assert e['saving']==e['accepted_grant_gap']+e['wallet_advantage']
# Inspect actual committed credit, not only the admission return value.
actual_credit={}
if target_record:
    for label in ('intact','lesion','method_only'):
        with sqlite3.connect((out/label/'body').resolve().as_uri()+'?mode=ro',uri=True) as db:
            actual_credit[label]=rows(db,
                'SELECT settle_version,reason,theta_before,theta_after FROM credit WHERE ticket=? ORDER BY settle_version',
                (target_record['ticket'],))
# Look for the already-existing public optional opportunities after the
# historical root. No extra grants, no modified native opportunity price.
# A matched factual core is weaker than an identical complete body.
resource_gates=[]
for k in sorted(offers_a.keys() & offers_b.keys()):
    if k[0]<pulse_clock:continue
    x,y=offers_a[k],offers_b[k]
    if not all(x.get(p)==y.get(p) for p in ('source','front','offset','min_reserve','tail')):continue
    if x['factual_core']!=y['factual_core']:continue
    required=x.get('min_reserve',0)+x.get('tail',0)
    if not (x['status']=='done' and y['status']=='budget' and y['before']<required<=x['before']):continue
    prior=set(x['alt_keys_before'])|set(y['alt_keys_before'])
    born=[z for z in a['summary']['optional_birth_receipts']
          if z['ticket']==x.get('ticket') and z['key'] not in prior]
    later=[z for z in a['summary']['optional_descendant_uses'] if z['root'] in born]
    resource_gates.append(dict(clock=k[0],slot=k[1],need=required,wallets=[x['before'],y['before']],
        bytes=[x.get('bytes'),y.get('bytes')],births=born,actual_later_uses=later))
# Verify the public opportunity contract for every completed life, even
# when the native admission says no. No selection on profitable runs.
world_audit={}
for label,arm in result['arms'].items():
    sm=arm['summary'];offers_list=sm['reinvestment']
    if pulse_extra==0:
        expected={(i,j) for i in range(53,steps+1) for j in range(2)}
        assert len(offers_list)==len(expected)
        assert {(z['clock'],z['slot']) for z in offers_list}==expected
    assert sm['offered_grants']==steps*4096
    if world_phase!='after':
        for z in offers_list:
            before=(z['clock']>pulse_clock and (world_phase=='before' or z['slot']==0))
            assert z['offer_phase']==('before' if before else 'after')
    statuses={}
    for z in offers_list:
        k=z['status'];statuses[k]=statuses.get(k,0)+1
    world_audit[label]=dict(offered_grants=sm['offered_grants'],
        accepted_grants=sm['accepted_grants'],final_wallet=sm['final_wallet'],
        offers=len(offers_list),status_counts=statuses,
        before_grant_offers=sum(z.get('offer_phase')=='before' for z in offers_list),
        duties=sm['uses'],wait_grants=sm['wait_grants'])
compare['world_contract']=dict(phase=world_phase,changed_after_clock=pulse_clock,
    opportunity_count_verified=True,offered_grant_total_verified=True,arms=world_audit,
    same_world_within_pair=True,
    scope='Timing-only public-world intervention; exploratory historical roots, not held-out. Native stock, fees, mandatory obligations, and opportunity selection remain unchanged.')
compare['joint_native_chain']=dict(knowledge_prefix_equal=identity_ok,knowledge_local_same_evidence=local_quality,
    knowledge_local_saving=local_saving,method_target=target_record,
    method_intervention=intervention,method_prefix_equal=matched_method,
    actual_method_decision_changed=decision_changed,actual_committed_credit=actual_credit,
    matched_factual_resource_gates=resource_gates,
    root_policy_births=[p for p in aa['policy_births'] if p['ticket']==reader],
    descendant_policy_birth_count=len(aa['policy_births']),
    knowledge_economy=ek,method_economy=em,
    resource_birth_and_use_candidate=compare['resource_birth_and_use_candidate'],
    strict_original_offer_birth_and_use_candidate=bool(identity_ok and local_quality and local_saving is not None and local_saving>0 and any(g['births'] and g['actual_later_uses'] for g in resource_gates)),
    boundary='Two single-edge interventions from one intact reference. Declared ancestry is not proof of each intermediate marginal effect. Different outcomes are not matched economics. No autonomous sustainability claim.')
result['comparison']=compare
save(result)
print(json.dumps(dict(target=target,steps=steps,world_phase=world_phase,world_contract=compare['world_contract'],identity_and_prefix_equal=identity_ok,
    exact_successor=exact_successor,knowledge_local_saving=local_saving,
    local_evidence_equal=local_quality,matched_whole_positive=compare['matched_whole_positive'],
    chain=compare['joint_native_chain']),sort_keys=True),flush=True)
