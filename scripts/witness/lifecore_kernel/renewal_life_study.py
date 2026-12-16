"""83-round matched method cut and open opportunities, on the same native body."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .reachable_renewal_study import signature, run_phase4_exam, unpack, unified_body_type
from .unified_material import digest


def life(runtime, folder, arm, schedule='reverse', steps=83):
    Body, Port, U, A = runtime
    prefix, decisions, revision_prefix = {}, {}, {}
    class Exam(Body):
        renewal = arm in ('joint', 'prior')

        def _method_sample(self, cell, src):
            row = super()._method_sample(cell, src)
            if self._current_commit_ctx[0] == 'body:50' and row and row[1] == 'body:47':
                revision_prefix.update(signature(self, ('ticket','credit','body','organization','medium','evidence','obligation')))
                if arm == 'prior':
                    # Only the method renewal sees the preceding settled reader.
                    return self.c.execute(
                        "SELECT e.seq,e.reader,e.edit,c.ticket,c.reason,e.shapley_gain FROM evidence e "
                        "JOIN credit c ON c.settle_version=e.edit WHERE e.status='observed' AND e.seq<? "
                        "AND e.edit_source=? AND e.edit_prev_cls=? AND e.edit_dir=? AND e.reader_source=? "
                        "AND (e.edit_applied=1 OR c.reason='postgate') ORDER BY e.seq DESC LIMIT 1",
                        (row[0], *cell, src)).fetchone()
            return row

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
    result = run_phase4_exam((Exam,Port,U,A),folder,schedule,4096,'unified_full','factored',steps,
                             reinvest_from=53,offers=2)
    body = Exam(folder/'body')
    try:
        assert not result['wait_grants'] and result['uses'].split('/')[0] == result['uses'].split('/')[1]
        choices, changes, last, publications = Counter(), [], {}, {}
        for seq, fee, text in body.c.execute('SELECT seq,fee,detail FROM lease ORDER BY seq'):
            d = json.loads(text)
            if d.get('aborted'):
                choices['abort:' + d['step']] += 1
                continue
            if d.get('step') == 'native_renewal':
                choices[d['role'] + ':' + str(d.get('action','unsupported'))] += 1
            if d.get('phase') == 'first_use_quote':
                choices['archive:' + str(d.get('native_menu',{}).get('action','unsupported'))] += 1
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
        return dict(**result, choices=choices, revisions=changes, adopted=actual, root=root, prefix=prefix,
                    revision_prefix=revision_prefix, revision_credit=revision, next_births=next_uses,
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
    for arm, schedule in [('joint','reverse'),('prior','reverse'),('original','reverse'),('cut','reverse'),('joint','sequential'),('original','sequential')]:
        key = schedule + '_' + arm
        results[key] = life(runtime,path/key,arm,schedule)
        (path/(key+'.json')).write_text(json.dumps(results[key],indent=2), encoding='utf8')
    live, prior = results['reverse_joint'], results['reverse_prior']
    assert live['revision_prefix'] and live['revision_prefix'] == prior['revision_prefix']
    a,b = results['reverse_original'], results['reverse_cut']
    assert a['prefix'] == b['prefix'] and a['root']['theta_after'] != b['root']['theta_after']
    for schedule in ('reverse','sequential'):
        baseline = results[schedule+'_original']
        for key,r in results.items():
            if key.startswith(schedule):
                assert r['cost']-baseline['cost']==r['accepted_grants']-baseline['accepted_grants']+baseline['final_wallet']-r['final_wallet']
    return results


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        print(json.dumps(study(Path(folder)), indent=2))
