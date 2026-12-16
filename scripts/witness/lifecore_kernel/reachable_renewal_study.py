"""python -m scripts.witness.lifecore_kernel.reachable_renewal_study"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import checkpoint_material as cm
from .assembly_audit import unpack
from .phase6_cumulative_study import run_phase4_exam, reconcile_v6
from .strict_budget_partition import ComputeMeter
from .unified_body import unified_body_type


def signature(body, tables):
    return {t: sha256(repr(list(map(tuple, body.c.execute(f'SELECT * FROM {t} ORDER BY rowid')))).encode()).hexdigest()
            for t in tables}


def consumers(body, U):
    row = body.c.execute("SELECT seq FROM lease WHERE kind='archive' AND json_extract(detail,'$.id')='regen:20'").fetchone()
    if not row:
        return dict(paid=0, observed=0)
    end = body.c.execute('SELECT MAX(seq) FROM lease').fetchone()[0]
    meter = ComputeMeter(3 * end + 10)
    sample = cm.settled_checkpoint_successors(body, row[0], end, U, meter, limit=end-row[0])
    assert sample['complete']
    paid = body.c.execute("SELECT count(*) FROM lease WHERE kind='post-build' AND json_extract(detail,'$.parent_product.receipt_seq')=?", (row[0],)).fetchone()[0]
    builds = [x for x in sample['word'] if x['kind'] == 'post-build']
    return dict(paid=paid, observed=len(builds), receipts=[x['seq'] for x in builds], offline_work=meter.spent)


def run(runtime, folder, schedule, arm):
    Body, Port, U, A = runtime
    snapshot, decisions, policies, admitted = {}, [], [], []
    class Exam(Body):
        def fulfill(self, uid, **kwargs):
            if uid not in ('use:9', 'use:10'):
                return super().fulfill(uid, **kwargs)
            result = super().fulfill(uid, first_use=[(None, 1)], **kwargs)
            assert result[0] == 'done'
            law = None if uid == 'use:9' else ('history' if arm == 'A' else 'settled')
            status, info = self.regenerate_checkpoint(first_use=law)
            decisions.append([uid, status, info.get('first_use_net')])
            return result

        def postuse_credit(self, t, q, data, p):
            if t == 'body:53':
                snapshot.update(signature(self, ('ticket','credit','byte_losses','obligation','body','organization','medium','evidence')))
            return super().postuse_credit(t, q, data, p)

        def _choose_joint(self, ticket, *args):
            if ticket != 'body:53' or arm not in ('B', 'E'):
                return super()._choose_joint(ticket, *args)
            if arm == 'B':
                return False
            self.renewal = True
            try:
                return super()._choose_joint(ticket, *args)
            finally:
                self.renewal = False

        def _policy_gain(self, ticket, gain, shapley_gain):
            return gain if arm == 'D' and ticket == 'body:53' else shapley_gain

        def _compile_policies_entry(self, t, *args):
            super()._compile_policies_entry(t, *args)
            policies.append((t, [(o.key, o.payload['cert']) for o in self._current_policies()]))

        def admit_edit(self, t, eligible):
            result = super().admit_edit(t, eligible)
            admitted.append((t, result))
            return result

    folder.mkdir(parents=True)
    result = run_phase4_exam((Exam, Port, U, A), folder, schedule, 2048, 'unified_full', 'factored')
    body = Body(folder / 'body')
    try:
        tables = signature(body, ('ticket','credit','byte_losses','obligation','medium','evidence','organization'))
        event = body.c.execute("SELECT * FROM evidence WHERE reader='body:53'").fetchone()
        receipts = [dict(seq=r[0], fee=r[1], **json.loads(r[2])) for r in body.c.execute(
            "SELECT seq,fee,detail FROM lease WHERE json_extract(detail,'$.ticket')='body:53' OR json_extract(detail,'$.reader')='body:53'")]
        for row in receipts:
            row.pop('step_id', None)
        fin = reconcile_v6(body, U.P)
        assert result['uses'] == '5/5' and not result['wait_grants']
        return dict(cost=result['cost'], nll=result['full_byte_nll'], joint=result['joint_observed'],
                    uses=result['uses'], accepted=fin['grants'], offered=36*2048, wallet=fin['wallet'],
                    prefix=snapshot, tables=tables, decisions=decisions, consumers=consumers(body,U),
                    evidence=dict(event) if event else None, receipts=receipts,
                    policies=policies, admitted=admitted)
    finally:
        body.close()


def study(path):
    root, _ = unpack(path / 'pin')
    runtime = unified_body_type(root, share_joint_words=True, overlap_checkpoint_leases=True)
    runtime[2].P.torch.set_num_threads(1)
    arms = {k: run(runtime, path/k, 'sequential', k) for k in 'ABCDE'}
    arms['reverse'] = run(runtime, path/'reverse', 'reverse', 'C')
    c = arms['C']
    assert all(arms[k]['prefix'] == c['prefix'] for k in 'BDE')
    assert all(arms[k]['prefix'][t] == c['prefix'][t] for k in 'ABDE' for t in ('ticket','credit','byte_losses','obligation'))
    assert [json.loads(arms[k]['evidence']['detail'])['fee'] for k in 'ABCD'] == [884,544,1499,1499]
    assert c['evidence']['joint_gamma'] == arms['D']['evidence']['joint_gamma']
    assert c['evidence']['shapley_gain'] != arms['D']['evidence']['shapley_gain']
    for a in arms.values():
        a['changed_tables'] = [k for k in a['tables'] if a['tables'][k] != c['tables'][k]]
        for key in ('policies','admitted'):
            a[key + '_changed'] = [t for t, v in a[key] if dict(c[key]).get(t) != v]
        assert c['cost'] - a['cost'] == c['accepted'] - a['accepted'] + a['wallet'] - c['wallet']
    for a in arms.values():
        del a['policies'], a['admitted']
    return arms


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        print(json.dumps(study(Path(folder)), indent=2))
