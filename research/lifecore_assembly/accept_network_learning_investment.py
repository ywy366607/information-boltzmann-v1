"""Nonvacuous single-origin causal lesion on the inherited ordinary life.
No forced extra read, donor production, adaptive grant, or policy replacement.
Use actual start rights and exact native build consumers, not birth counts.
"""
import sys,json,sqlite3,subprocess,hashlib,inspect,textwrap,re
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.unified_body import unified_body_type
from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam
from scripts.witness.lifecore_kernel import checkpoint_material as cm

PIN='7f00a4008efae72ae4016c3b5d7f48fb0c221693'
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
grant=int(sys.argv[2]);schedule=sys.argv[3];shared=bool(int(sys.argv[4]))
root,hashes=unpack(out/'pinned')
rt=unified_body_type(root,share_joint_words=shared)
B,Port,U,A=rt;P=U.P;P.torch.set_num_threads(1)
origin=sys.argv[5] if len(sys.argv)>5 else 'use:30'
steps=int(sys.argv[6]) if len(sys.argv)>6 else 38
lesion=sys.argv[7] if len(sys.argv)>7 else 'credit'
assert lesion in ('credit','publication','recovery','overlap','thinning','overlap-older','overlap-all','overlap-publication')
density=float(sys.argv[8]) if len(sys.argv)>8 else 1.0
seed=int(sys.argv[9]) if len(sys.argv)>9 else 0
assert 0<=density<=1
reinvest_from=int(sys.argv[10]) if len(sys.argv)>10 else 53
offers=int(sys.argv[11]) if len(sys.argv)>11 else 0
duty_interval=int(sys.argv[12]) if len(sys.argv)>12 else 5
assert duty_interval in (3,5,10)
import witness_use as W
original_demands=dict(W.DEMANDS)
# Explicit experimental extension, fixed before either arm runs. The
# runtime never receives the future table; the external exam submits duties.
if steps>38:
    sources=[original_demands[k] for k in sorted(original_demands)[-2:]]
    W.DEMANDS={**original_demands, **{i:sources[j%len(sources)]
              for j,i in enumerate(range(40,steps+1,duty_interval))}}
# Read-only observation of each offered public cut; no future information
# or new economic rule flows back into the body.
import scripts.witness.lifecore_kernel.phase6_cumulative_study as exam
source=textwrap.dedent(inspect.getsource(run_phase4_exam))
marker="        if b.c.execute(\"SELECT 1 FROM obligation WHERE status='pending'\").fetchone():"
instrument=("        entry['factual_core']=dict(state=sha256(b.state()[1].tobytes()).hexdigest(),"
            "theta=b.medium()[1].tolist(),jet=sha256(b.medium()[2].tobytes()).hexdigest(),"
            "contacts=sha256(json.dumps(received,sort_keys=True,default=str).encode()).hexdigest(),"
            "credit=sha256(json.dumps([list(r) for r in b.c.execute('SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version')]).encode()).hexdigest())\n"
            "        entry['alt_keys_before']=sorted(alt_products())\n"
            "        entry['full_prefix']=_closure_prefix(b)\n"
            "        if _closure_offer_cut(entry):\n"
            "            entry.update(status='experimental-omission',after=w0);return entry\n")
assert source.count(marker)==1
exec(compile(source.replace(marker,instrument+marker),'<observed-world-offers>','exec'),exam.__dict__)
run_phase4_exam=exam.run_phase4_exam
original=B.starts
original_grant=B.grant
original_fulfill=B.fulfill
original_condense=cm.condense
original_bind=B._bind_use
original_cont=B.continuations
original_credit=B.postuse_credit
original_compile=B._compile_policies_entry
original_admit=B.admit_edit
def dig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def normalized(v):
    if isinstance(v,dict):
        return {k:normalized(x) for k,x in v.items() if k not in ('id','request_hash')}
    if isinstance(v,list):return [normalized(x) for x in v]
    return v
def canonical_prefix(b):
    # Remove only generated burn transaction labels, preserving their
    # relational identities and every other committed/provisional byte.
    ids={sid:f'{name}:<burn-seq:{seq}>' for seq,sid,name in b.burn_journal.c.execute(
        'SELECT seq,step_id,step_name FROM compute_burn ORDER BY seq')
        if re.fullmatch(re.escape(name)+r':[0-9a-f]{12}',sid)}
    raw='\n'.join(b.c.iterdump())+'\n-- BURN --\n'+'\n'.join(b.burn_journal.c.iterdump())
    assert len(set(ids.values()))==len(ids) and not any(v in raw for v in ids.values())
    if ids:
        pat=re.compile('|'.join(re.escape(k) for k in sorted(ids,key=len,reverse=True)))
        raw=pat.sub(lambda m:ids[m.group(0)],raw)
    return hashlib.sha256(raw.encode()).hexdigest()
def product_id(o):
    return dict(key=o.key,origin=o.origin,front=o.payload.get('front'),
                digest=hashlib.sha256(o.content().encode()).hexdigest())
def rows(c,sql,args=()):
    return [list(r) for r in c.execute(sql,args)]
def gates(a,b):
    xa={(z['clock'],z['slot']):z for z in a['summary']['reinvestment']}
    xb={(z['clock'],z['slot']):z for z in b['summary']['reinvestment']}
    out=[]
    for k in sorted(xa.keys()&xb.keys()):
        x,y=xa[k],xb[k]
        if not all(x.get(p)==y.get(p) for p in ('source','front','offset','min_reserve','tail')):continue
        if x['factual_core']!=y['factual_core']:continue
        need=x.get('min_reserve',0)+x.get('tail',0)
        if not (x['status']=='done' and y['status']=='budget' and y['before']<need<=x['before']):continue
        prior=set(x['alt_keys_before'])|set(y['alt_keys_before'])
        born=[z for z in a['summary']['optional_birth_receipts']
              if z['ticket']==x.get('ticket') and z['key'] not in prior]
        used=[z for z in a['summary']['optional_descendant_uses'] if z['root'] in born]
        out.append(dict(clock=k[0],slot=k[1],need=need,wallets=[x['before'],y['before']],
                        bytes=x['bytes'],births=born,actual_later_uses=used))
    return out
def choose_followup(a,b):
    # Discovery of the first actual gate->born->consumed product is a
    # prospective *within-run* selection rule. Not held-out generalization.
    for gate in gates(a,b):
        for use in gate['actual_later_uses']:
            r=use['root']
            matches=[x for x in a['route_audit'] if x['ticket']==use['ticket']
                     and x['product']['digest']==use['parent_digest']
                     and x['product']['key']==r['key']]
            if len(matches)==1:
                return dict(gate=gate,use=use,record=matches[0])
    return None
def choose_method(arm,follow):
    if not follow:return None
    consumer=follow['use']['ticket']
    roots=[p for p in arm['method_births'] if p['ticket']==consumer and p['fee']]
    cohort={p['policy']['digest'] for p in roots}
    for p in arm['method_births']:
        if any(z['digest'] in cohort for z in p['consumes']):
            cohort.add(p['policy']['digest'])
    return next((p for p in arm['method_uses'] if p['policy']['digest'] in cohort),None)
def save(result):
    (out/'result.json').write_text(json.dumps(result,indent=2,default=str))
result=dict(pin=PIN,grant=grant,schedule=schedule,shared=shared,origin=origin,steps=steps,external_demands=W.DEMANDS,lesion=lesion,density=density,seed=seed,reinvest_from=reinvest_from,offers=offers,duty_interval=duty_interval,arms={})
for name in ('intact','lesion','descendant_cut','birth_cut','method_cut','acquisition_cut'):
    cut=name=='lesion'
    follow=choose_followup(result['arms']['intact'],result['arms']['lesion']) if name not in ('intact','lesion') else None
    if name not in ('intact','lesion') and follow is None:break
    method_target=choose_method(result['arms']['intact'],follow) if name=='method_cut' else None
    if name=='method_cut' and method_target is None:continue
    method_interventions=[];offer_interventions=[]
    birth_audit=[]; birth_interventions=[]
    def offer_cut(entry):
        if name!='acquisition_cut' or follow is None:return False
        g=follow['gate']
        if (entry['clock'],entry['slot'])!=(g['clock'],g['slot']):return False
        ref=next(z for z in result['arms']['intact']['summary']['reinvestment']
                 if (z['clock'],z['slot'])==(g['clock'],g['slot']))
        fields=('clock','slot','source','front','offset','before','min_reserve','factual_core','alt_keys_before','full_prefix')
        same=all(entry[k]==ref[k] for k in fields)
        offer_interventions.append(dict(clock=g['clock'],slot=g['slot'],prefix_equal=same,
            reference={k:ref[k] for k in fields},actual={k:entry[k] for k in fields}))
        return same
    exam._closure_prefix=canonical_prefix
    exam._closure_offer_cut=offer_cut
    route_audit=[]; credit_audit=[]; method_births=[]; method_uses=[]; interventions=[]
    observed_root_tickets=set()
    accesses=[]; grants_trace=[]; births=[]; publication_access=[]; recovery_access=[]
    # No runtime policy change except the predeclared experimental switch.
    B._overlap_checkpoint_leases=(lesion=='overlap' and not cut) or lesion.startswith('overlap-')
    older_access=[]; older_offers=[]
    original_older=cm.older_inert_seed
    def traced_older(body,front,inert,current,rows,U0,meter):
        a=original_older(body,front,inert,current,rows,U0,meter)
        if a is not None:
            remove=cut and lesion in ('overlap-older','overlap-all') and (origin=='all' or a['origin']==origin)
            event=dict(cut=front,start=a['front'],origin=a['origin'],receipt=a['receipt_seq'])
            older_offers.append(dict(event,removed=remove))
            if remove:return None
            older_access.append(event)
        return a
    cm.older_inert_seed=traced_older
    def traced_grant(self,n):
        before=int(self.state()[0]['wallet'])
        front=int(self.state()[0]['version'])
        g0=int(self.c.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0])
        answer=original_grant(self,n)
        g1=int(self.c.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0])
        grants_trace.append(dict(front=front,offered=n,accepted=g1-g0,before=before,
                                 after=int(self.state()[0]['wallet']),resident_bytes=self.material.payload_bytes(cm.KIND)))
        return answer
    def traced_fulfill(self,uid,*args,**kwargs):
        prior=cm.raw(self,U)
        before=int(self.state()[0]['wallet'])
        reply=original_fulfill(self,uid,*args,**kwargs)
        child=cm.raw(self,U)
        if child and (prior is None or child['receipt_seq']!=prior['receipt_seq']):
            rec=json.loads(self.c.execute("SELECT detail FROM lease WHERE seq=?",
                                         (child['receipt_seq'],)).fetchone()[0])
            births.append(dict(id=uid,front=child['front'],receipt=child['receipt_seq'],
                digest=child['digest'],parent=rec.get('parent_product'),work=rec['work'],
                before=before,after=int(self.state()[0]['wallet'])))
        return reply
    def condense(body,front,S,alpha,uid,work,start,parent,generation,tail,U0,**kw):
        # Cut only the optional publication, AFTER the real external
        # readout has been produced and the obligation settled.
        if lesion in ('publication','overlap-publication') and uid==origin:
            assert generation=='use'
            rr=body.c.execute("SELECT status,reply FROM obligation WHERE id=?",(uid,)).fetchone()
            assert rr['status']=='done' and rr['reply'] is not None
            before=int(body.state()[0]['wallet'])
            admitted=before>=tail.cash+U0.ARCHIVE
            publication_access.append(dict(id=uid,front=front,before=before,tail=tail.cash,
                admitted=admitted,work=work,product=U0.sha(U0.array(S)+U0.array(alpha)),
                parent=kw.get('parent_edge'),removed=cut and admitted))
            if cut:
                return False
        return original_condense(body,front,S,alpha,uid,work,start,parent,generation,tail,U0,**kw)
    def bind(self,req,cut=False):
        work,start,src,seed=original_bind(self,req,cut)
        # plan_use and fulfill share the same bound input; cut neither
        # the producer's existence nor its use by credit generation.
        if lesion=='recovery' and src==origin and start:
            recovery_access.append(dict(front=req['front'],source=src,work=work,
                parent_receipt=seed['receipt_seq'],removed=name=='lesion'))
            if name=='lesion':
                return original_bind(self,req,True)
        return work,start,src,seed
    def starts(self,front):
        choices=original(self,front)
        a=cm.raw(self,U) if any(k[0]=='archive' for k in choices) else None
        if a and (origin=='all' or a['origin']==origin) and ('archive',a['front']) in choices:
            # Read-only instrumentation, not part of the online policy.
            remove = cut and (lesion in ('credit','overlap-all') or (lesion=='thinning' and
                int(hashlib.sha256(f'{seed}:{a["origin"]}:{front}'.encode()).hexdigest()[:16],16)/2**64>=density))
            accesses.append(dict(cut=front,parent_front=a['front'],origin=a['origin'],
                wallet=int(self.state()[0]['wallet']),product=a['digest'],
                receipt_count=self.c.execute("SELECT COUNT(*) FROM ticket WHERE settled_version IS NOT NULL").fetchone()[0],
                paid=int(self.c.execute("SELECT COALESCE(SUM(fee),0) FROM lease").fetchone()[0]),
                publication=a['receipt_seq'],removed=remove))
            if remove:
                return {k:v for k,v in choices.items() if k!=('archive',a['front'])}
        return choices
    def traced_cont(self,role=None):
        orgs=original_cont(self,role)
        caller=sys._getframe(1)
        if role!='alt_state' or caller.f_code.co_name!='postuse_credit' or 'v' not in caller.f_locals:
            return orgs
        t=caller.f_locals.get('t')
        key=f"alt:{caller.f_locals['v']}:{caller.f_locals['is_applied']}"
        for o in orgs:
            if o.key!=key:continue
            p=product_id(o)
            record=dict(ticket=t,product=p,prefix=canonical_prefix(self),
                        wallet=int(self.state()[0]['wallet']))
            route_audit.append(record)
            if name=='descendant_cut' and follow is not None and t==follow['record']['ticket'] and p==follow['record']['product']:
                same=record==follow['record']
                interventions.append(dict(record=record,prefix_equal=same))
                if same:
                    return [z for z in orgs if z is not o]
            break
        return orgs
    def traced_credit(self,t,q,data,p):
        w0=int(self.state()[0]['wallet'])
        seq=int(self.c.execute('SELECT COALESCE(MAX(seq),0) FROM lease').fetchone()[0])
        produce=self.material.produce_metered_irreversible
        def observe_birth(*args,**kwargs):
            if args[0]!='birth_alt_state':
                return produce(*args,**kwargs)
            d=kwargs['detail']
            if d.get('reader')!=t:raise AssertionError('birth reader mismatch')
            rec=dict(ticket=t,detail=dict(d),prefix=canonical_prefix(self),
                wallet=int(self.state()[0]['wallet']),tail=args[6].cash,
                rights=args[4],uses_rights=args[2],quote=args[7],tariff=args[8])
            rec['affordable']=(rec['wallet']-rec['tail']>=rec['quote']
                and (rec['rights']&rec['uses_rights'])==rec['uses_rights'])
            birth_audit.append(rec)
            if name=='birth_cut' and follow:
                root=follow['use']['root']
                if t==root['ticket'] and f"alt:{d['edit']}:{d['applied']}"==root['key'] and d['front']==root['front']:
                    ref=[z for z in result['arms']['intact']['birth_audit']
                         if z['ticket']==t and z['detail']==rec['detail']]
                    same=(len(ref)==1 and ref[0]==rec and rec['affordable'])
                    birth_interventions.append(dict(record=rec,prefix_equal=same))
                    if same:
                        from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter
                        # Offline publication omission, before any work/debit.
                        # The external read and its already paid verification,
                        # evidence and all other legal producers are preserved.
                        return False,None,ComputeMeter(0,reserve_fallback=0),0
            return produce(*args,**kwargs)
        self.material.produce_metered_irreversible=observe_birth
        try:answer=original_credit(self,t,q,data,p)
        finally:del self.material.produce_metered_irreversible
        ev=rows(self.c,"SELECT edit,edit_applied,cut,status,gain,shapley_gain,joint_partner,joint_gamma,value,route FROM evidence WHERE reader=? ORDER BY seq",(t,))
        credit_audit.append(dict(ticket=t,evidence=ev,wallet_before=w0,
            wallet_after=int(self.state()[0]['wallet']),
            leases=rows(self.c,'SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq',(seq,))))
        return answer
    def traced_compile(self,t,cut,belief,tail):
        seq=int(self.c.execute('SELECT COALESCE(MAX(seq),0) FROM lease').fetchone()[0])
        old={o.key:product_id(o) for o in original_cont(self,'edit_policy')}
        before=rows(self.c,'SELECT seq,reader,edit,cut,status FROM evidence ORDER BY seq')
        answer=original_compile(self,t,cut,belief,tail)
        assert before==rows(self.c,'SELECT seq,reader,edit,cut,status FROM evidence ORDER BY seq')
        fee=rows(self.c,"SELECT seq,fee FROM lease WHERE seq>? AND kind='cond-compile' ORDER BY seq",(seq,))
        for o in original_cont(self,'edit_policy'):
            p=product_id(o)
            if p['origin']==t and p!=old.get(p['key']):
                method_births.append(dict(ticket=t,policy=p,fee=fee,
                    consumes=o.payload.get('consumes',[]),
                    evidence=rows(self.c,"SELECT seq,status,shapley_gain FROM evidence WHERE reader=? ORDER BY seq",(t,))))
        return answer
    def traced_admit(self,t,eligible):
        consume=self.material.consume_artifacts
        candidates=[]
        def read(*args,**kwargs):
            answer=consume(*args,**kwargs)
            role=args[0] if args else kwargs.get('role')
            if role=='edit_policy' and answer['valid']:
                o,ok=answer['valid'][0]
                if ok and o.payload.get('action')=='skip':
                    q=self.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()
                    record=dict(ticket=t,policy=product_id(o),prefix=canonical_prefix(self),
                        wallet=int(self.state()[0]['wallet']),eligible=eligible,
                        request=json.loads(q[0]) if q else None,
                        context=args[2] if len(args)>2 else kwargs.get('context'),
                        expected=kwargs.get('expected_evidence_version'),
                        valid=[dict(policy=product_id(p),admitted=ad) for p,ad in answer['valid']])
                    candidates.append(record)
                    if method_target is not None and t==method_target['ticket'] and record['policy']==method_target['policy']:
                        same=record==method_target
                        method_interventions.append(dict(record=record,prefix_equal=same))
                        if same:
                            answer=dict(answer)
                            answer['valid']=[(p,ad) for p,ad in answer['valid'] if product_id(p)!=record['policy']]
                            answer['consumes']=[p for p in answer['consumes'] if p['digest']!=record['policy']['digest']]
            return answer
        self.material.consume_artifacts=read
        try:answer=original_admit(self,t,eligible)
        finally:del self.material.consume_artifacts
        if not answer:method_uses.extend(candidates)
        for z in method_interventions:
            if z['record']['ticket']==t:z['actual_admit']=bool(answer)
        return answer
    B.starts=starts;B.grant=traced_grant;B.fulfill=traced_fulfill;B._bind_use=bind;cm.condense=condense
    B.continuations=traced_cont;B.postuse_credit=traced_credit;B._compile_policies_entry=traced_compile;B.admit_edit=traced_admit
    wd=out/name;wd.mkdir()
    try:
        summary=run_phase4_exam(rt,wd,schedule,grant,'unified_full','factored',steps=steps,
                                reinvest_from=reinvest_from,offers=offers)
    finally:
        B.starts=original;B.grant=original_grant;B.fulfill=original_fulfill;B._bind_use=original_bind;cm.condense=original_condense;cm.older_inert_seed=original_older
        B.continuations=original_cont;B.postuse_credit=original_credit;B._compile_policies_entry=original_compile;B.admit_edit=original_admit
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
        candidate_inputs=accesses+[dict(cut=z['cut'],parent_front=z['start'],origin=z['origin'],publication=z['receipt'],removed=False) for z in older_access]
        fronts={a['parent_front'] for a in candidate_inputs}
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
                if rec['route']=='archive' and rec['start'] in fronts:
                    candidates=[a for a in candidate_inputs if a['cut']==rec['cut'] and a['parent_front']==rec['start'] and not a['removed']]
                    if candidates:
                        assert len({a['publication'] for a in candidates})==1
                        actual.append(dict(rec,origin=candidates[0]['origin'],parent_receipt=candidates[0]['publication']))
        # sqlite3.connect uses tuple rows here; preserve the exact selected
        # columns explicitly rather than treating a tuple as key/value pairs.
        byte_records=[dict(source=source,byte_offset=offset,byte_val=value,loss=loss)
                      for source,offset,value,loss in db.execute(
            "SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq")]
        losses=[float(x['loss']) for x in byte_records]
        delays=[]
        for q,settled in db.execute("SELECT request,settled_version FROM ticket ORDER BY settled_version"):
            req=json.loads(q)
            delays.append(int(settled)-int(req['version']))
        delay_counts=Counter(delays)
        world=dict(rounds=summary['world_rounds'],issue_to_settle=dict(sorted(delay_counts.items())),
                   stale_fraction=sum(v for k,v in delay_counts.items() if k>1)/max(1,len(delays)),
                   mandatory_demand_rounds=sorted(W.DEMANDS),
                   actual_paid_publications=len(births),
                   actual_checkpoint_uses=len(actual),
                   offered_groups=len({(x['origin'],x['cut']) for x in accesses}),
                   budget_evidence=dict(db.execute("SELECT status,COUNT(*) FROM evidence GROUP BY status")),
                   accepted_grants=sum(x['accepted'] for x in grants_trace),
                   offered_grants=sum(x['offered'] for x in grants_trace))
        world['unused_offered_grant']=world['offered_grants']-world['accepted_grants']
        wallet=int(db.execute("SELECT wallet FROM body WHERE id=1").fetchone()[0])
        grants=int(db.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0])
        credits=[dict(version=v,reason=r,theta=json.loads(t)) for v,r,t in db.execute(
                 "SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version")]
        result['arms'][name]=dict(summary=summary,accesses=accesses,actual_consumptions=actual,
           builds=build_records,fees=dict(fees),contacts=contacts,duties=duties,losses=losses,
           wallet=wallet,grants=grants,credits=credits,grants_trace=grants_trace,births=births,
           world=world,byte_records=byte_records,
           publication_access=publication_access,recovery_access=recovery_access,older_access=older_access,older_offers=older_offers,
           route_audit=route_audit,credit_audit=credit_audit,method_births=method_births,method_uses=method_uses,interventions=interventions,
           committed_credit=rows(db,'SELECT ticket,settle_version,reason,theta_before,theta_after FROM credit ORDER BY settle_version'),
           ledger=rows(db,'SELECT kind,COALESCE(SUM(delta),0) FROM ledger GROUP BY kind ORDER BY kind'),
           birth_audit=birth_audit,birth_interventions=birth_interventions,
           method_interventions=method_interventions,offer_interventions=offer_interventions)
    finally:db.close()
    # Fixed separate capability challenge after the measured horizon, before
    # any further grant. Both arms receive the same request, not a forecast.
    # Its cost is NOT silently included in the original matched-life result.
    if not offers and lesion=='thinning' and density==0 and steps==53 and grant==4096:
        body=B(wd/'body')
        try:
            before=int(body.state()[0]['wallet'])
            g0=body.c.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0]
            old=cm.raw(body,U)
            st,info=body.regenerate_checkpoint()
            after=int(body.state()[0]['wallet'])
            child=cm.raw(body,U)
            g1=body.c.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE kind='grant'").fetchone()[0]
            assert g0==g1
            if st=='done':
                assert before-after==info['fee'] and child['receipt_seq']!=old['receipt_seq']
                assert cm.authentic(body,child,U)
            elif st=='budget':
                assert before==after and child['receipt_seq']==old['receipt_seq']
            else:
                assert st=='unchanged' and before==after
            result['arms'][name]['terminal_challenge']=dict(status=st,info=info,
                 before=before,after=after,old_digest=old['digest'],
                 new_digest=child['digest'],old_origin=old['origin'],
                 new_origin=child['origin'],grant_change=g1-g0)
        finally:body.close()
    save(result)
a,b=result['arms']['intact'],result['arms']['lesion']
def by_offset(arm):
    out={}
    for x in arm['byte_records']:
        k=x['source'],x['byte_offset']
        assert k not in out
        out[k]=x
    return out
xa,xb=by_offset(a),by_offset(b)
common=sorted(xa.keys()&xb.keys())
assert all(xa[k]['byte_val']==xb[k]['byte_val'] for k in common)
result['world_response']=dict(intact=a['world'],lesion=b['world'],
    common_source_offsets=len(common),
    common_offset_nll_intact=float(np.mean([xa[k]['loss'] for k in common])) if common else None,
    common_offset_nll_lesion=float(np.mean([xb[k]['loss'] for k in common])) if common else None,
    only_intact_offsets=len(xa.keys()-xb.keys()),only_lesion_offsets=len(xb.keys()-xa.keys()),
    note='descriptive prequential comparison; differing histories are not matched training or held-out evaluation')
print(json.dumps(dict(world_response=result['world_response']),sort_keys=True),flush=True)
if offers:
    def reinvest_stats(z):
        sm=z['summary']; rows=sm['reinvestment']
        done=[x for x in rows if x['status']=='done']
        readers={x['ticket'].split(':')[-1] for x in done}
        return dict(prefix=sm['prefix_at_open'],offers=len(rows),admitted=len(done),
                    bytes=sum(x['bytes'] for x in done),
                    statuses=dict(Counter(x['status'] for x in rows)),
                    actual_fees=sum(x.get('fee',0) for x in rows),
                    new_product_events=sum(len(x.get('new_keys',[])) for x in done),
                    changed_product_events=sum(len(x.get('changed_keys',[])) for x in done),
                    observed=sum(x.get('observed',0) for x in done),
                    paid_births=sum(x.get('paid_births',0) for x in done),
                    exact_resident_optional_births=len(sm['optional_birth_receipts']),
                    actual_descendant_uses=len(sm['optional_descendant_uses']),
                    descendant_uses_in_mandatory_contacts=sum(not x['optional'] for x in sm['optional_descendant_uses']),
                    consumed_optional_roots=len({x['root']['receipt'] for x in sm['optional_descendant_uses']}),
                    catalytic_calls_in_extra_contacts=sum(x['reader'] in readers for x in z['actual_consumptions']),
                    total_bytes=sm['total_read_bytes'],cost=sm['cost'],
                    offered_grants=sm['offered_grants'],accepted_grants=z['grants'],
                    wallet=z['wallet'],wait_grants=sm['wait_grants'],duties=sm['uses'])
    ia,ib=reinvest_stats(a),reinvest_stats(b)
    aa0,bb0=ia['prefix'],ib['prefix']
    prefix_equal=bool(aa0 and bb0 and all(aa0[k]==bb0[k] for k in
                     ('clock','front','bytes','theta','state_digest','credit_digest')))
    def status_key(x):
        return (x['clock'],x['slot'],x['source'],x['front'],x['offset'],x['status'],x.get('bytes'))
    divergent=next(((x,y) for x,y in zip(a['summary']['reinvestment'],b['summary']['reinvestment'])
                    if status_key(x)!=status_key(y)),None)
    result['open_generation']=dict(intact=ia,lesion=ib,prefix_equal=prefix_equal,
         first_divergent_offer=divergent,
         extra_bytes_difference=ia['bytes']-ib['bytes'],
         note='different histories after first extra choice; throughput/capability, not matched-output cost proof')
    print(json.dumps(dict(open_generation=result['open_generation']),sort_keys=True),flush=True)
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
access_key={'credit':'accesses','publication':'publication_access','recovery':'recovery_access','overlap':'accesses','thinning':'accesses','overlap-older':'older_offers','overlap-all':'accesses','overlap-publication':'publication_access'}[lesion]
aa,bb=a[access_key],b[access_key]
first_same=bool(aa and bb and
    {k:v for k,v in aa[0].items() if k!='removed'}==
    {k:v for k,v in bb[0].items() if k!='removed'})
same_quality=same_contacts and same_duties and loss_error is not None and loss_error<3e-11
# Directly audit how much of the cost difference survives the grant cap.
# At each aligned grant, before/after wallet gap and accepted grant delta
# are measured rather than assuming a saving remains available for birth.
carry=[]
for x,y in zip(a['grants_trace'],b['grants_trace']):
    if (x['front'],x['offered'])!=(y['front'],y['offered']):break
    pre=x['before']-y['before'];post=x['after']-y['after']
    absorb=y['accepted']-x['accepted']
    assert pre-post==absorb
    carry.append(dict(front=x['front'],pre=pre,post=post,absorbed=absorb))
assert delta==(b['grants']-a['grants'])+(a['wallet']-b['wallet'])
origin_counts=Counter(x['origin'] for x in a['actual_consumptions'])
birth_intact={x['id']:x for x in a['births']};birth_lesion={x['id']:x for x in b['births']}
result['carry']=carry
def graph_metrics(arm):
    # Actual publication identities, never edges inferred from chronology.
    nodes={x['receipt']:x for x in arm['births']}
    depth={};edges=[];roots=0
    for seq,x in sorted(nodes.items()):
        parent=(x['parent'] or {}).get('receipt_seq')
        if parent is None:
            roots+=1;depth[seq]=0
        else:
            assert parent in nodes and parent<seq
            assert nodes[parent]['front']<=x['front']
            assert nodes[parent]['digest']==x['parent']['digest']
            depth[seq]=depth[parent]+1
            edges.append((parent,seq))
    for event in arm['actual_consumptions']:
        assert event['parent_receipt'] in nodes
        assert nodes[event['parent_receipt']]['front']==event['start']
    offered={(z['origin'],z['cut']) for z in arm['accesses']}
    retained={(z['origin'],z['cut']) for z in arm['accesses'] if not z['removed']}
    return dict(publications=len(nodes),roots=roots,direct_generation_edges=len(edges),
         longest_generation_chain=max(depth.values(),default=0),
         actual_cross_use_events=len(arm['actual_consumptions']),
         actual_cross_use_origins=len({z['origin'] for z in arm['actual_consumptions']}),
         offered_groups=len(offered),retained_groups=len(retained),
         realized_permission_density=len(retained)/len(offered) if offered else None,
         # Nilpotent chronological INSTANCE graph. Not a reproduction matrix.
         instance_genealogy_spectral_radius=0)
graph_a=graph_metrics(a);graph_b=graph_metrics(b)
result['graph']={'intact':graph_a,'lesion':graph_b}
challenge_a=a.get('terminal_challenge');challenge_b=b.get('terminal_challenge')
resource_birth_witness=False
if challenge_a and challenge_b:
    ca,cb=challenge_a,challenge_b
    same_quote=all(ca['info'].get(k)==cb['info'].get(k) for k in ('front','work','need','fee','prefix_work'))
    resource_birth_witness=bool(same_quality and a['credits']==b['credits']
        and same_quote and ca['old_digest']==cb['old_digest']
        and ca['status']=='done' and cb['status']=='budget'
        and cb['before']<ca['info']['need']<=ca['before']
        and ca['grant_change']==cb['grant_change']==0)
active_removals=sum(x['removed'] for x in bb)
older_removals=sum(x['removed'] for x in b['older_offers'])
# A selected older seed is not necessarily a paid successful build.
old_consumed=[z for z in a['builds'] if z['route']=='archive' and
              any((x['cut'],x['start'])==(z['cut'],z['start']) for x in a['older_access'])]
if lesion=='overlap':
    nonvacuous=bool(old_consumed)
    first_same=bool(a['births'] and b['births'] and a['births'][0]==b['births'][0])
elif lesion=='thinning':
    nonvacuous=bool(active_removals)
elif lesion in ('credit','overlap-all'):
    nonvacuous=bool(a['actual_consumptions'] and active_removals and not b['actual_consumptions'])
elif lesion=='overlap-older':
    nonvacuous=bool(old_consumed and older_removals and not b['older_access'])
elif lesion in ('publication','overlap-publication'):
    nonvacuous=bool(active_removals and origin in birth_intact and origin not in birth_lesion)
else:
    # At least one actual child publication of the intact parent must
    # lose that exact recovery input. Mere quote access is insufficient.
    ia=[z for z in a['births'] if (z['parent'] or {}).get('origin')==origin]
    lb={z['id']:z for z in b['births']}
    nonvacuous=bool(active_removals and any(z['id'] in lb and
                    (lb[z['id']]['parent'] or {}).get('origin')!=origin for z in ia))
result['comparison']=dict(cost_intact=a['summary']['cost'],cost_lesion=b['summary']['cost'],
  savings=delta,first_eligible_cut_equal=first_same,actual_consumptions=len(a['actual_consumptions']),
  removed_candidates=len(b['accesses']),lesion_consumptions=len(b['actual_consumptions']),
  active_removals=active_removals,nonvacuous=nonvacuous,lesion=lesion,density=density,seed=seed,
  old_paid_build_candidates=len(old_consumed),old_selected=len(a['older_access']),older_removals=older_removals,
  old_selected_lesion=len(b['older_access']),
  publication_count_intact=len(a['births']),publication_count_lesion=len(b['births']),
  peak_resident_payload_intact=max((z['resident_bytes'] for z in a['grants_trace']),default=0),
  peak_resident_payload_lesion=max((z['resident_bytes'] for z in b['grants_trace']),default=0),
  same_contacts=same_contacts,same_duties=same_duties,duty_error=duty_error,loss_error=loss_error,
  same_quality=same_quality,same_credits=a['credits']==b['credits'],
  graph_intact=graph_a,graph_lesion=graph_b,
  same_credit_and_output_quality=bool(same_quality and a['credits']==b['credits']),
  terminal_resource_birth_witness=resource_birth_witness,
  terminal_challenges=[challenge_a,challenge_b],
  cost_per_contact_intact=a['summary']['cost']/len(a['contacts']),
  cost_per_contact_lesion=b['summary']['cost']/len(b['contacts']),
  matched_grants=len(carry),actual_origin_counts=dict(origin_counts),
  intact_births=len(a['births']),lesion_births=len(b['births']),
  intact_only_births=sorted(set(birth_intact)-set(birth_lesion)),
  descendant_actual_origins=sorted(o for o in origin_counts if o!='use:30'),
  no_wait_grants=not(a['summary']['wait_grants'] or b['summary']['wait_grants']),
  wallet_delta=a['wallet']-b['wallet'],grant_delta=b['grants']-a['grants'],
  economic_pass=bool(delta>0 and first_same and nonvacuous and same_quality
                    and a['credits']==b['credits']
                    and not(a['summary']['wait_grants'] or b['summary']['wait_grants'])),
  fee_deltas={k:b['fees'].get(k,0)-a['fees'].get(k,0) for k in set(a['fees'])|set(b['fees'])})
# A separately matched follow-up tests the *newly born* product's use,
# rather than assuming its production count or provenance proves value.
selected=choose_followup(a,b)
third=result['arms'].get('descendant_cut')
gate_list=gates(a,b) if offers else []
chain=dict(gates=gate_list,selected=selected,descendant_test=None)
if selected and third:
    t=selected['use']['ticket']
    ia=[x for x in a['credit_audit'] if x['ticket']==t]
    ic=[x for x in third['credit_audit'] if x['ticket']==t]
    matched=bool(len(third['interventions'])==1 and third['interventions'][0]['prefix_equal'])
    def same_ev(x,y):
        if not x or len(x)!=len(y):return False
        for u,v in zip(x,y):
            if u[3]!='observed' or v[3]!='observed':return False
            for k,(p,q) in enumerate(zip(u[:-1],v[:-1])):
                if k in (4,5,7,8) and p is not None and q is not None:
                    if abs(p-q)>3e-11:return False
                elif p!=q:return False
        return True
    full_saved=third['summary']['cost']-a['summary']['cost']
    assert full_saved==third['grants']-a['grants']+a['wallet']-third['wallet']
    la,lc=dict(a['ledger']),dict(third['ledger'])
    by_fee={k:la.get(k,0)-lc.get(k,0) for k in la.keys()|lc.keys() if k!='grant'}
    assert sum(by_fee.values())==full_saved
    local_saved=None
    local_equal=False
    if len(ia)==len(ic)==1:
        x,y=ia[0],ic[0]
        local_saved=(y['wallet_before']-y['wallet_after'])-(x['wallet_before']-x['wallet_after'])
        local_equal=same_ev(x['evidence'],y['evidence'])
    roots=[p for p in a['method_births'] if p['ticket']==t and p['fee']]
    cohort={p['policy']['digest'] for p in roots}
    for p in a['method_births']:
        if any(z['digest'] in cohort for z in p['consumes']):cohort.add(p['policy']['digest'])
    used=[p for p in a['method_uses'] if p['policy']['digest'] in cohort]
    credits={x[0]:x for x in a['committed_credit']}
    actual_skip=[dict(use=p,committed_credit=credits[p['ticket']]) for p in used if p['ticket'] in credits]
    chain['descendant_test']=dict(matched_prefix=matched,local_equal=local_equal,
         local_saved=local_saved,full_saved=full_saved,fee_components=by_fee,
         same_contacts=a['contacts']==third['contacts'],same_credits=a['credits']==third['credits'],
         same_duties=a['duties']==third['duties'],same_losses=a['losses']==third['losses'],
         nll=[a['summary']['full_byte_nll'],third['summary']['full_byte_nll']],
         actual_paid_root_methods=roots,declared_method_cohort=len(cohort),
         actual_later_method_uses=actual_skip,
         scope='First actual eligible new root use denied only at matched prefix. Method provenance and actual admission are observed; separate method intervention required for causal improvement.')
# Independent publication-value contrast: identical paid acquisition up
# to the birth decision, omit only that prospective publication and fee.
fourth=result['arms'].get('birth_cut')
chain['publication_value']=None
if selected and fourth:
    t=selected['use']['root']['ticket']
    use_t=selected['use']['ticket']
    matched=bool(len(fourth['birth_interventions'])==1 and fourth['birth_interventions'][0]['prefix_equal'])
    birth_seen=any(z['ticket']==t and z['key']==selected['use']['root']['key']
                  for z in fourth['summary']['optional_birth_receipts'])
    saving=fourth['summary']['cost']-a['summary']['cost']
    la,lf=dict(a['ledger']),dict(fourth['ledger'])
    fees={k:la.get(k,0)-lf.get(k,0) for k in la.keys()|lf.keys() if k!='grant'}
    assert sum(fees.values())==saving
    assert saving==fourth['grants']-a['grants']+a['wallet']-fourth['wallet']
    same=dict(contacts=a['contacts']==fourth['contacts'],
        credits=a['credits']==fourth['credits'],duties=a['duties']==fourth['duties'],
        losses=a['losses']==fourth['losses'])
    def audit(arm,t):
        return next((z for z in arm['credit_audit'] if z['ticket']==t),None)
    # Preserve the exact real observation; internal birth is not evidence.
    bx,by=audit(a,t),audit(fourth,t)
    root_evidence_equal=bool(bx and by and bx['evidence']==by['evidence'])
    chain['publication_value']=dict(matched_birth_prefix=matched,birth_absent=not birth_seen,
        same_root_observed_evidence=root_evidence_equal,root=t,consumer=use_t,
        full_saved=saving,fee_components=fees,same=same,
        nll=[a['summary']['full_byte_nll'],fourth['summary']['full_byte_nll']],
        bytes=[a['summary']['total_read_bytes'],fourth['summary']['total_read_bytes']],
        accepted_grant_gap=fourth['grants']-a['grants'],wallet_gap=a['wallet']-fourth['wallet'],
        duties=[a['summary']['uses'],fourth['summary']['uses']],
        wait=[a['summary']['wait_grants'],fourth['summary']['wait_grants']],
        matched_net_publication_positive=bool(matched and not birth_seen and root_evidence_equal
            and all(same.values()) and saving>0 and not(a['summary']['wait_grants'] or fourth['summary']['wait_grants'])),
        boundary='Both arms pay the real acquisition and verification. Includes the saved publication fee in the control; does not establish net value of the whole extra acquisition against no contact.')
# Complete acquisition and method value are different causal questions.
# A missing contact changes history; compare common offsets descriptively,
# not as matched-quality efficiency or held-out performance.
def full_contrast(other):
    la,lo=dict(a['ledger']),dict(other['ledger'])
    saving=other['summary']['cost']-a['summary']['cost']
    delta={k:la.get(k,0)-lo.get(k,0) for k in la.keys()|lo.keys() if k!='grant'}
    assert sum(delta.values())==saving
    assert saving==other['grants']-a['grants']+a['wallet']-other['wallet']
    xx,yy=by_offset(a),by_offset(other)
    common=sorted(xx.keys()&yy.keys())
    assert all(xx[k]['byte_val']==yy[k]['byte_val'] for k in common)
    return dict(full_saved=saving,fee_components=delta,
        same={k:a[k]==other[k] for k in ('contacts','credits','duties','losses')},
        nll=[a['summary']['full_byte_nll'],other['summary']['full_byte_nll']],
        common_offsets=len(common),common_offset_nll=[float(np.mean([z[k]['loss'] for k in common])) if common else None for z in (xx,yy)],
        unique_offsets=[len(xx.keys()-yy.keys()),len(yy.keys()-xx.keys())],
        bytes=[a['summary']['total_read_bytes'],other['summary']['total_read_bytes']],
        duties=[a['summary']['uses'],other['summary']['uses']],
        waits=[a['summary']['wait_grants'],other['summary']['wait_grants']],
        offered_grants=[a['summary']['offered_grants'],other['summary']['offered_grants']],
        accepted_grant_gap=other['grants']-a['grants'],wallet_gap=a['wallet']-other['wallet'],
        actual_optional_births=[len(z['summary']['optional_birth_receipts']) for z in (a,other)],
        actual_optional_uses=[len(z['summary']['optional_descendant_uses']) for z in (a,other)])
chain['method_value']=None;chain['acquisition_value']=None
if selected and 'method_cut' in result['arms']:
    mt=choose_method(a,selected);m=result['arms']['method_cut']
    matched=bool(len(m['method_interventions'])==1 and m['method_interventions'][0]['prefix_equal'])
    t=mt['ticket']
    actual_credit={label:[z for z in arm['committed_credit'] if z[0]==t] for label,arm in result['arms'].items()}
    chain['method_value']=dict(target=mt,matched_prefix=matched,
        admission_changed=bool(matched and m['method_interventions'][0].get('actual_admit')),
        committed_credit=actual_credit,economy=full_contrast(m),
        boundary='One exact selected descendant admission; other valid policies remain. Different losses are open-life outcomes, not matched-quality savings.')
if selected and 'acquisition_cut' in result['arms']:
    q=result['arms']['acquisition_cut']
    matched=bool(len(q['offer_interventions'])==1 and q['offer_interventions'][0]['prefix_equal'])
    omitted=[z for z in q['summary']['reinvestment'] if z['status']=='experimental-omission']
    chain['acquisition_value']=dict(matched_offer_prefix=matched,omitted=len(omitted),
        economy=full_contrast(q),
        boundary='Same intact network and paid history at first extra offered contact; omit only that contact before any native plan or fee. Subsequent native actions, obligations, and same offered grant schedule unchanged. No matched-quality conclusion from unequal exposures.')
# Does the root method itself require the new artifact? Same identity in
# an intervention is a negative witness, not evidence of causal birth.
if selected:
    t=selected['use']['ticket']
    chain['root_method_identity_by_arm']={label:[p['policy'] for p in z['method_births'] if p['ticket']==t and p['fee']]
                                          for label,z in result['arms'].items()}
result['network_birth_chain']=chain
save(result)
print(json.dumps(dict(network_birth_chain=chain),sort_keys=True),flush=True)
print(json.dumps(result['comparison'],sort_keys=True),flush=True)
for k,x in result['arms'].items():
    print(json.dumps(dict(arm=k,summary=x['summary'],accesses=x['accesses'],
                         actual_consumptions=x['actual_consumptions'],births=x['births'],
                         publication_access=x['publication_access'],recovery_access=x['recovery_access'],older_access=x['older_access'],older_offers=x['older_offers'])),flush=True)
