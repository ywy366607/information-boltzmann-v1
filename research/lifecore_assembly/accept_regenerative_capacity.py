"""Joint native material admission and rent-aware ordinary formation versus historical independent material rules."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from scripts.witness.lifecore_kernel import unified_body as ub, future_use as fu

from scripts.witness.lifecore_kernel.reachable_renewal_study import signature, run_phase4_exam, unpack, unified_body_type
from scripts.witness.lifecore_kernel.unified_material import digest


def life(runtime, folder, arm, schedule='reverse', steps=83, target=None):
    Body, Port, U, A = runtime
    prefix, decisions, revision_prefix = {}, {}, {}
    rebind = ub.rebind_terminal_edit_certificate
    denied, transfers = [], []
    choose_parent = ub.terminal_edit_parent
    ctx = {}
    last = None
    def parent(candidates, b, *, extra_anchor, local=None, meter=None):
        nonlocal last
        ctx['ordinal'] += 1
        last = None
        if arm == 'local':
            candidates = tuple(c for c in candidates if c == local)
        selected = choose_parent(candidates, b, extra_anchor=extra_anchor, local=local, meter=meter)
        if selected is not None and selected != local:
            event = dict(ticket=ctx['ticket'], cut=ctx['cut'], ordinal=ctx['ordinal'],
                         prefix=ctx['prefix'], belief=b, extra_anchor=extra_anchor,
                         donor=digest(selected[0].content()), receipt=selected[1],
                         candidates=[digest(c[0].content()) for c in candidates],
                         spent=meter.spent, quota=meter.quota)
            if arm == 'one' and target is not None and (event['ticket'],event['ordinal'])==(target['ticket'],target['ordinal']):
                assert event==target, (event,target)
                denied.append(event)
                return None
            last=event
        return selected
    def bind(*args, **kwargs):
        result=rebind(*args, **kwargs)
        if result is not None and last is not None:
            transfers.append(last)
        return result
    class Exam(Body):
        renewal = True
        common_refinement = True
        common_material_admission = arm!='independent'
        rent_aware_formation = arm=='joint'

        def _update_edit_policies_metered(self,t,cut,belief_b,tail):
            ctx.update(ticket=t,cut=cut,ordinal=0,
                       prefix=signature(self,('ticket','credit','body','organization','medium','evidence','obligation')))
            return super()._update_edit_policies_metered(t,cut,belief_b,tail)

        def admit_edit(self,t,eligible):
            original=self.material.consume_artifacts
            selected=[]
            def consume(*args,**kwargs):
                result=original(*args,**kwargs)
                if result['valid']:
                    selected.append(digest(result['valid'][0][0].content()))
                return result
            with patch.object(self.material,'consume_artifacts',consume):
                chosen=super().admit_edit(t,eligible)
            if not chosen and selected:
                decisions[t]=selected[:1]
            return chosen

    folder.mkdir(parents=True)
    original_solve = fu.solve_renewal_cut
    calls = []
    def solve(*args, **kwargs):
        if args and isinstance(args[0],fu.NativeCut):
            before = kwargs['meter'].spent
            kwargs['allow_fold'] = True
            answer = original_solve(*args, **kwargs)
            calls.append(dict(work=kwargs['meter'].spent-before,action=answer['action'],
                              values={k:str(v) for k,v in answer['values'].items()}))
            return answer
        return original_solve(*args, **kwargs)
    payload = ub.shared_policy_clash_payload
    compact = ub.compact_stale_policy_parents
    with (patch.object(ub,'compact_stale_policy_parents',
                       (lambda retained,keys:(retained,[])) if arm=='replicated' else compact),
          patch.object(ub,'shared_policy_clash_payload',
                       (lambda clashes,index:clashes) if arm=='replicated' else payload),
          patch.object(ub,'solve_renewal_cut',solve), patch.object(fu,'solve_renewal_cut',solve),
          patch.object(ub,'terminal_edit_parent',parent),
          patch.object(ub,'rebind_terminal_edit_certificate',bind)):
        result = run_phase4_exam((Exam,Port,U,A),folder,schedule,4096,'unified_full','factored',steps,
                                 reinvest_from=53,offers=2)
    body = Exam(folder/'body')
    try:
        assert not result['wait_grants'] and result['uses'].split('/')[0] == result['uses'].split('/')[1]
        choices, changes, last, publications, proof_reuse = Counter(), [], {}, {}, []
        partial_products, descendants, edges, partial_receipts = set(), set(), [], set()
        transferred_products, transferred_descendants = set(), set()
        compile_fee = compile_work = rent_paid = 0
        compact_saved_bytes, common_carriers, common_births = 0, 0, 0
        regeneration_releases = []
        capacity_releases=[]
        refinement_receipts=[]
        material_birth_quotes=[]
        for seq, fee, text in body.c.execute('SELECT seq,fee,detail FROM lease ORDER BY seq'):
            d = json.loads(text)
            if d.get('step') in ('post_overlap_bind','native_renewal'):
                refinement_receipts.append(dict(d,seq=seq,fee=fee))
                if 'material_rent' in d:
                    material_birth_quotes.append(dict(d,seq=seq,fee=fee))
            if not d.get('aborted'):
                for edge in d.get('capacity_regeneration_releases',[]):
                    assert publications[edge['released']]==edge['receipt']
                    assert publications[edge['regenerable_from']]==edge['parent_receipt']
                    assert edge['receipt']<seq and edge['parent_receipt']<seq
                    capacity_releases.append(dict(edge,seq=seq))
            if d.get('step')=='post_scan':
                # A non-aborted scan paid its whole header including rent.
                if not d.get('aborted'):
                    rent_paid += int(d.get('rent',0))
            if d.get('step')=='compile_edit_policy':
                if not d.get('aborted') and 'clash_material' in d:
                    material=d['clash_material']
                    compact_saved_bytes+=material['replicated_bytes']-material['bytes']
                    common_carriers+=material['carriers']
                    common_births+=int(material['witnesses']>0)
                    if arm=='joint':
                        assert material['carriers']<=1
                    if arm=='replicated':
                        assert material['replicated_bytes']==material['bytes']
                if not d.get('aborted'):
                    for release in d.get('regenerable_release',[]):
                        assert publications[release['released']]==release['receipt']
                        assert publications[release['regenerable_from']]==release['parent_receipt']
                        assert release['released'] in d.get('retired',[])
                        assert release['regenerable_from'] in {x['digest'] for x in d.get('retained_stale',[])}
                        regeneration_releases.append(dict(seq=seq,**release))
                compile_fee += fee
                compile_work += d.get('spent_units',0)
                if d.get('partial') and not d.get('aborted') and not d.get('capacity_denied'):
                    choices['partial_compile'] += 1
                    partial_receipts.add(seq)
                    partial_products.update(d.get('published',[]))
                    assert d.get('published')
                for edge in d.get('proof_parent_edges',[]):
                    assert edge['child'] in d.get('published',[])
                    if any(b['transferred'] for b in edge['bindings']):
                        transferred_products.add(edge['child'])
                    for parent in edge['parents']:
                        root = parent['digest']
                        assert root in publications and publications[root] < seq, (seq,parent)
                        if root in partial_products or root in descendants:
                            descendants.add(edge['child'])
                        if root in transferred_products or root in transferred_descendants:
                            transferred_descendants.add(edge['child'])
                        edges.append(dict(child=edge['child'],parent=root,parent_seq=publications[root],seq=seq))

            if d.get('aborted'):
                choices['abort:' + d['step']] += 1
                continue
            if d.get('step') == 'native_renewal':
                choices[d['role'] + ':' + str(d.get('action','unsupported'))] += 1
            if d.get('phase') == 'first_use_quote':
                choices['archive:' + str(d.get('native_menu',{}).get('action','unsupported'))] += 1
            for proof in d.get('proof_reuse', []):
                proof_reuse.append(dict(seq=seq, fee=fee, ticket=d.get('ticket'), **proof))
            for key in d.get('published',[]):
                publications[key] = seq
            for cell in d.get('renewal',[]):
                key = tuple(cell['cell'])
                if last.get(key) != cell['action']:
                    changes.append(dict(seq=seq, ticket=d['ticket'], fee=fee, before=last.get(key),
                                        published=d['published'], retired=d['retired'], **cell))
                last[key] = cell['action']
        actual, transfer_adoptions = [], 0
        for t, ids in decisions.items():
            credit = body.c.execute('SELECT settle_version,reason FROM credit WHERE ticket=?',(t,)).fetchone()
            if credit and credit[1]=='postgate':
                actual.append([t,credit[0], [publications.get(k) for k in ids]])
                transfer_adoptions += int(any(k in transferred_products or k in transferred_descendants for k in ids))
        root = dict(body.c.execute("SELECT ticket,settle_version,reason,theta_before,theta_after FROM credit WHERE ticket='body:110'").fetchone())
        root['observations'] = [list(r) for r in body.c.execute('SELECT reader,status,shapley_gain FROM evidence WHERE edit=?',(root['settle_version'],))]
        result = {k:result[k] for k in ('uses','cost','wait_grants','full_byte_nll','total_read_bytes','offered_grants',
                  'accepted_grants','final_wallet','edits','org_hits','joint_observed','shadow_observed','optional_descendant_uses')}
        revision = [list(r) for r in body.c.execute(
            "SELECT ticket,settle_version,reason,theta_before,theta_after FROM credit "
            "WHERE ticket IN ('body:50','body:49','body:52') ORDER BY settle_version")]
        next_uses = [list(r) for r in body.c.execute(
            "SELECT e.reader,e.edit,e.shapley_gain,l.seq,l.fee FROM evidence e JOIN lease l "
            "ON json_extract(l.detail,'$.reader')=e.reader AND json_extract(l.detail,'$.edit')=e.edit "
            "WHERE e.status='observed' AND l.kind='cond-birth' AND e.edit IN (49,51)")]
        catalytic = dict(partial_receipts=len(partial_receipts), partial_products=len(partial_products),
                         descendant_products=len(descendants), proof_edges=len(edges),
                         actual_partial_adoptions=sum(any(p in partial_receipts or p in {publications[d] for d in descendants}
                                                          for p in row[2]) for row in actual),
                         compile_fee=compile_fee,compile_work=compile_work,edges=edges,
                         direct_nonlocal_rebinds=len(transfers),
                         transferred_products=len(transferred_products),
                         transferred_descendants=len(transferred_descendants),
                         exact_selected_transfer_adoptions=transfer_adoptions,
                         compact_saved_bytes=compact_saved_bytes, common_carriers=common_carriers,
                         common_births=common_births, completed_scan_rent=rent_paid,
                         final_resident_bytes=body.material.payload_bytes('continuation'),
                         redundant_stale_releases=len(regeneration_releases),capacity_releases=len(capacity_releases))
        return dict(**result, choices=choices, revisions=changes, adopted=actual, root=root, prefix=prefix,
                    catalytic=catalytic, regeneration_releases=regeneration_releases,capacity_releases=capacity_releases,
                    refinement_receipts=refinement_receipts,material_birth_quotes=material_birth_quotes,
                    revision_prefix=revision_prefix, revision_credit=revision, next_births=next_uses,
                    proof_reuse=proof_reuse, denied_proof=denied, transfers=transfers, native_calls=calls,
                    tables=signature(body,('ticket','credit','byte_losses','obligation','medium')))
    finally:
        body.close()


def study(path):
    root, _ = unpack(path/'pin')
    runtime = unified_body_type(root, share_joint_words=True, overlap_checkpoint_leases=True)
    runtime[2].P.torch.set_num_threads(1)
    import witness_use as W
    sources = [W.DEMANDS[k] for k in sorted(W.DEMANDS)[-2:]]
    W.DEMANDS.update({i:sources[j%2] for j,i in enumerate(range(40,84,5))})
    results, contrasts = {}, {}
    for schedule in ('reverse','sequential'):
        full=life(runtime,path/(schedule+'_joint'),'joint',schedule)
        results[schedule+'_joint']=full
        for control in ('structure','independent'):
            replicated=life(runtime,path/(schedule+'_'+control),control,schedule)
            results[schedule+'_'+control]=replicated
            saved=replicated['cost']-full['cost']
            assert saved==replicated['accepted_grants']-full['accepted_grants']+full['final_wallet']-replicated['final_wallet']
            contrasts[schedule+'_'+control]=dict(saved=saved,
                exact={k:full['tables'][k]==replicated['tables'][k] for k in full['tables']},
                nll=[full['full_byte_nll'],replicated['full_byte_nll']],
                bytes=[full['total_read_bytes'],replicated['total_read_bytes']],
                wallets=[full['final_wallet'],replicated['final_wallet']],
                refinement_fee=[sum(x['fee'] for x in r['refinement_receipts']) for r in (full,replicated)],
                overlap_calls=[sum(x['step']=='post_overlap_bind' for x in r['refinement_receipts']) for r in (full,replicated)],
                comparison_calls=[sum(x['step']=='native_renewal' for x in r['refinement_receipts']) for r in (full,replicated)],
                actual_rent_quotes=[len(r['material_birth_quotes']) for r in (full,replicated)])
    results['contrasts']=contrasts
    return results


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        print(json.dumps(study(Path(folder)),indent=2))
