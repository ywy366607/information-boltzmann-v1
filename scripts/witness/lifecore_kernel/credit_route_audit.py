"""LC09/21 route-coverage audit, not a new learning policy.

Run from repo root:
python -m scripts.witness.lifecore_kernel.credit_route_audit /tmp/credit_routes.json

Original drivers, same Body class, no modification of decisions, fees or evidence.
SQL counts and timings are shadow instrumentation, not body budget work.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import future_use_study as fs, phase6_cumulative_study as ps


def study(output):
    rows = []
    def publish(*, complete, blocked_mode=None):
        output.parent.mkdir(parents=True, exist_ok=True)
        pending = output.with_name(output.name + '.partial-write')
        pending.write_text(json.dumps(dict(base='af105f1e929569a88989b32f5c6e415d8947728e',
                                           shadow_only=True, complete=complete, blocked_mode=blocked_mode,
                                           rows=rows), indent=2)+'\n', encoding='utf-8')
        pending.replace(output)

    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root, _ = fs.unpack(tmp / 'unpack')
        rt = fs.unified_body_type(root)
        Body = rt[0]
        rt[2].P.torch.set_num_threads(1)
        original = Body.postuse_credit
        for mode in ('phase4', 'never', 'renewal_once', 'renewal'):
            counts = Counter()
            statuses = Counter()
            def trace(self, t, q, data, p):
                f = self.future()
                route = 'ordinary' if f is None else 'future:' + f['stage']
                before = self.c.execute(
                    'SELECT COALESCE(MAX(seq), 0) FROM evidence WHERE reader=?', (t,)
                ).fetchone()[0]
                result = original(self, t, q, data, p)
                after = self.c.execute(
                    'SELECT status FROM evidence WHERE reader=? AND seq>? ORDER BY seq', (t, before)
                ).fetchall()
                counts[route + ':receipts'] += 1
                counts[route + ':nonempty'] += int(bool(data))
                counts[route + ':new_evidence_rows'] += len(after)
                for row in after:
                    statuses[route + ':' + str(row[0])] += 1
                return result
            with patch.object(Body, 'postuse_credit', trace):
                if mode == 'phase4':
                    wd = tmp / 'phase4'; wd.mkdir()
                    res = ps.run_phase4_exam(rt, wd, 'sequential', 512, 'unified_full', 'factored')
                    score = {k:res[k] for k in ('uses','edits','cost','org_hits','joint_observed','nonadditive_joint')}
                else:
                    try:
                        res = fs.run(rt, 35, mode, grant=360)
                    except FileNotFoundError:
                        publish(complete=False, blocked_mode=mode)
                        raise
                    score = {k:res[k] for k in ('realized_score','cost','counts','parameter_schedule','stream')}
            row = dict(mode=mode, receipts=dict(counts), evidence_status=dict(statuses), outcome=score)
            rows.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    publish(complete=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    study(parser.parse_args().output)
