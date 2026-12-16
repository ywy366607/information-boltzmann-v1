"""Run with python -m scripts.witness.lifecore_kernel.settled_checkpoint_study."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import checkpoint_material as cm
from .assembly_audit import unpack
from .phase6_cumulative_study import run_phase4_exam
from .unified_body import unified_body_type


def compare(runtime, path, schedule):
    Body, Port, U, A = runtime
    project = cm.joint_continuation_projection
    cases, traces = {}, []

    def duty_only(plan, *args):
        # Same proof, debit and feasibility. Remove only the contribution
        # of non-duty terms to the final valuation in this exam arm.
        value, meta = project(plan, *args)
        (_, keep, publish), = plan.branches
        removed = sum(a.phase.debit - b.phase.debit
                      for (_, a), (_, b) in zip(keep, publish, strict=True) if a.name != 'use')
        return value - removed, dict(meta, removed=removed, gross_joint_value=str(value - removed))

    for arm in ('settled', 'duty_only', 'history'):
        decision = {}

        class Exam(Body):
            def fulfill(self, uid, **kwargs):
                # Public opportunities, identical in all three arms.
                if uid not in ('use:9', 'use:10'):
                    return super().fulfill(uid, **kwargs)
                result = super().fulfill(uid, first_use=[(None, 1)], **kwargs)
                assert result[0] == 'done'
                if uid == 'use:9':
                    assert self.regenerate_checkpoint()[0] == 'done'
                else:
                    with patch.object(cm, 'joint_continuation_projection',
                                      duty_only if arm == 'duty_only' else project):
                        status, info = self.regenerate_checkpoint(
                            first_use='history' if arm == 'history' else 'settled')
                    decision.update(status=status, quote=info)
                return result

        folder = path / schedule / arm
        folder.mkdir(parents=True)
        result = run_phase4_exam((Exam, Port, U, A), folder, schedule, 2048, 'unified_full', 'factored')
        assert result['uses'] == '5/5' and not result['wait_grants']
        body = Body(folder / 'body')
        try:
            traces.append([list(map(tuple, body.c.execute(f'SELECT * FROM {t} ORDER BY rowid')))
                           for t in ('ticket', 'credit', 'byte_losses', 'obligation')])
            uses = body.c.execute("SELECT count(*) FROM lease WHERE kind='post-build' "
                                  "AND json_extract(detail,'$.parent_product.origin')='regen:20'").fetchone()[0]
            cases[arm] = dict(decision=decision, builds_from_new_product=uses, **result)
        finally:
            body.close()
    assert traces[0] == traces[1] == traces[2]
    full, cut = [cases[a]['decision'] for a in ('settled', 'duty_only')]
    assert full['status'] == 'done' and cut['status'] == cases['history']['decision']['status'] == 'skip'
    assert full['quote']['planning_fee'] == cut['quote']['planning_fee']
    assert full['quote']['settled_word'] == cut['quote']['settled_word']
    assert cases['settled']['builds_from_new_product'] > 0
    return dict(cases=cases, exact=['ticket', 'credit', 'byte_losses', 'obligation'],
                saving={arm: cases[arm]['cost'] - cases['settled']['cost'] for arm in ('history', 'duty_only')})


def study():
    with TemporaryDirectory() as folder:
        path = Path(folder)
        root, _ = unpack(path / 'pinned')
        runtime = unified_body_type(root, share_joint_words=True, overlap_checkpoint_leases=True)
        return {s: compare(runtime, path, s) for s in ('reverse', 'sequential')}


if __name__ == '__main__':
    print(json.dumps(study(), indent=2))
