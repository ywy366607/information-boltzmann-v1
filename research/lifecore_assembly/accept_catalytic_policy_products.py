"""Autocatalytic policy production: paid exact partial products and their real later proof consumers."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from scripts.witness.lifecore_kernel import unified_body as ub, future_use as fu

from scripts.witness.lifecore_kernel.reachable_renewal_study import signature, run_phase4_exam, unpack, unified_body_type
from scripts.witness.lifecore_kernel.unified_material import digest


def life(runtime, folder, arm, schedule='reverse', steps=83):
    Body, Port, U, A = runtime
    prefix, decisions, revision_prefix = {}, {}, {}
    rebind = ub.rebind_terminal_edit_certificate
    denied = []
    original_units = ub.complete_policy_units
    def units(*args, **kwargs):
        if arm == 'atomic':
            if kwargs.get('partial'):
                raise ub.BudgetExhausted('atomic compiler cannot keep a partial product')
            kwargs['allow_partial'] = False
        return original_units(*args, **kwargs)
    def cold(*args, **kwargs):
        result = rebind(*args, **kwargs)
        if result is not None:
            denied.append(dict(context=result['context_tag'], version=result['evidence_version']))
        return None
    class Exam(Body):
        renewal = True

        def _method_distribution(self, rows, cell, src):
            # Both arms buy the same bounded binding; only the historical
            # sample projection differs. Governance downstream may diverge.
            selected = rows[:1] if arm == 'latest' else rows
            return super()._method_distribution(selected, cell, src)

        def admit_edit(self, t, eligible):
            if t == 'body:110':
                prefix.update(signature(self, ('ticket','credit','body','organization','medium','evidence','obligation')))
            chosen = super().admit_edit(t, eligible)
            if not chosen:
                _, src, pc, direction, b, _ = self._current_commit_ctx
                ctx = dict(role='edit_policy', source=src, prev_cls=pc, edit_dir=direction, belief=b)
                decisions[t] = [digest(o.content()) for o in self._current_policies() if o.matches(o.model,ctx)]
            return True if arm == 'cut' and t == 'body:110' else chosen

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
    with (patch.object(ub,'solve_renewal_cut',solve), patch.object(fu,'solve_renewal_cut',solve),
          patch.object(ub,'complete_policy_units',units),
          patch.object(ub,'rebind_terminal_edit_certificate',cold if arm=='deny_proof' else rebind)):
        result = run_phase4_exam((Exam,Port,U,A),folder,schedule,4096,'unified_full','factored',steps,
                                 reinvest_from=53,offers=2)
    body = Exam(folder/'body')
    try:
        assert not result['wait_grants'] and result['uses'].split('/')[0] == result['uses'].split('/')[1]
        choices, changes, last, publications, proof_reuse = Counter(), [], {}, {}, []
        partial_products, descendants, edges, partial_receipts = set(), set(), [], set()
        compile_fee = compile_work = 0
        for seq, fee, text in body.c.execute('SELECT seq,fee,detail FROM lease ORDER BY seq'):
            d = json.loads(text)
            if d.get('step')=='compile_edit_policy':
                compile_fee += fee
                compile_work += d.get('spent_units',0)
                if d.get('partial') and not d.get('aborted'):
                    choices['partial_compile'] += 1
                    partial_receipts.add(seq)
                    partial_products.update(d.get('published',[]))
                    assert d.get('published')
                for edge in d.get('proof_parent_edges',[]):
                    assert edge['child'] in d.get('published',[])
                    for parent in edge['parents']:
                        root = parent['digest']
                        assert root in publications and publications[root] < seq, (seq,parent)
                        if root in partial_products or root in descendants:
                            descendants.add(edge['child'])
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
        actual = []
        for t, ids in decisions.items():
            credit = body.c.execute('SELECT settle_version,reason FROM credit WHERE ticket=?',(t,)).fetchone()
            if credit and credit[1]=='postgate':
                actual.append([t,credit[0], [publications.get(k) for k in ids]])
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
                         compile_fee=compile_fee,compile_work=compile_work,edges=edges)
        return dict(**result, choices=choices, revisions=changes, adopted=actual, root=root, prefix=prefix,
                    catalytic=catalytic,
                    revision_prefix=revision_prefix, revision_credit=revision, next_births=next_uses,
                    proof_reuse=proof_reuse, denied_proof=denied, native_calls=calls,
                    tables=signature(body,('ticket','credit','byte_losses','obligation','medium')))
    finally:
        body.close()


def study(path):
    root, _ = unpack(path/'pin')
    runtime = unified_body_type(root, share_joint_words=True)
    runtime[2].P.torch.set_num_threads(1)
    import witness_use as W
    sources = [W.DEMANDS[k] for k in sorted(W.DEMANDS)[-2:]]
    W.DEMANDS.update({i:sources[j%2] for j,i in enumerate(range(40,84,5))})
    results = {}
    for schedule in ('reverse','sequential'):
        for arm in ('joint','atomic','deny_proof'):
            key=schedule+'_'+arm
            results[key]=life(runtime,path/key,arm,schedule)
    contrasts={}
    for schedule in ('reverse','sequential'):
        full=results[schedule+'_joint']
        for arm in ('atomic','deny_proof'):
            control=results[schedule+'_'+arm]
            saved=control['cost']-full['cost']
            assert saved==control['accepted_grants']-full['accepted_grants']+full['final_wallet']-control['final_wallet']
            contrasts[schedule+'_'+arm]=dict(saved=saved,
                exact={k:full['tables'][k]==control['tables'][k] for k in full['tables']},
                nll=[full['full_byte_nll'],control['full_byte_nll']],
                bytes=[full['total_read_bytes'],control['total_read_bytes']],
                wallets=[full['final_wallet'],control['final_wallet']])
        assert not results[schedule+'_atomic']['catalytic']['partial_products']
        assert not results[schedule+'_deny_proof']['catalytic']['proof_edges']
    results['contrasts']=contrasts
    return results


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        print(json.dumps(study(Path(folder)),indent=2))
