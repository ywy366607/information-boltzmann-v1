"""R-001 ledger replay check (world review 12-25; CPU, seconds).

A scripted body from the pinned world answers the delegated tasks (so verdicts include done and
wrong, which MengLi-N has not produced yet). ``Received`` sees only the observed bytes and the
scripted body's raw acts, exactly as the body would. Its rows are then compared, task by task,
with the examiner's obligation records: status (overdue <-> expired), delivery not before the
close, and the attributed action id equal to the examiner's.

Usage: python r001_replay.py OUT [--seed 7] [--ticks 400] [--body always_yes|always_no]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mengli_n.a2_life as a2  # noqa: E402  (puts the pinned world on the path)
from mengli_n.received import Received  # noqa: E402
from mengli_n.ways import Ways  # noqa: E402
from scripts.exam.a2 import scripted_bodies as sb  # noqa: E402

STATUS = {'done': 'done', 'wrong': 'wrong', 'overdue': 'expired'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--ticks', type=int, default=400)
    ap.add_argument('--body', default='always_yes')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    ledger, membrane, world = a2.make_world(out, seed=a.seed)
    body = {'always_yes': sb.AlwaysYesBody, 'always_no': sb.AlwaysNoBody}[a.body]()
    rec, rows = Received(), []
    ways = Ways()  # the body's own confirmation reader: participants come from it (integrator ②)
    ways.enter_world(f'replay:seed{a.seed}')
    chain = {}
    for t in range(a.ticks):
        events = world.events(t)
        obs, deferred = membrane.compose(t, events, world.fill)
        held = {id(e) for e in deferred}
        delivered = [e for e in events if id(e) not in held]
        world.on_delivered(t, delivered)
        world.defer(deferred)
        body.observe(t, delivered)
        ways.observe(t, obs)
        rec.observe(t, obs)
        for r in rec.take():
            rows.append(r)
            chain[r['task_id']] = ways.participants(r['action_id']) if r['action_id'] else []
        raw = body.act(t)
        rec.issue(t, raw)
        act = membrane.submit(t, raw, {})
        if act is not None:
            world.on_action(t, act)
    closes = {r.det['task_id']: (r.tick, r.det.get('status'), r.det.get('action_id'))
              for r in ledger.records if r.kind == 'obligation_close'}
    got = {r['task_id']: r for r in rows}
    problems = []
    for task, (tick, status, aid) in sorted(closes.items()):
        r = got.get(task)
        if r is None:
            if tick < a.ticks - 5:  # a notice due after the run ends is pending, not lost
                problems.append(f'{task}: closed {status} at {tick}, never received')
            continue
        if r['status'] != STATUS.get(status):
            problems.append(f'{task}: examiner {status}, received {r["status"]}')
        if r['closed'] < tick:
            problems.append(f'{task}: received at {r["closed"]} before the close at {tick}')
        if r['status'] in ('done', 'wrong') and not any(role == 'issue' for _, role in chain[task]):
            problems.append(f'{task}: no proven issue participant on her chain')
        if r['action_id'] != aid:
            problems.append(f'{task}: examiner act {aid}, attributed {r["action_id"]} ({r.get("why")})')
    extra = sorted(set(got) - set(closes))
    problems += [f'{t}: received a verdict the examiner never closed' for t in extra]
    from collections import Counter
    summary = {'seed': a.seed, 'body': a.body, 'ticks': a.ticks, 'closes': len(closes), 'received': len(rows),
               'statuses': dict(Counter(r['status'] for r in rows)),
               'attributed': sum(r['action_id'] is not None for r in rows),
               'proven_issue': sum(any(x == 'issue' for _, x in chain[r['task_id']]) for r in rows),
               'delay': dict(Counter(r['closed'] - closes[r['task_id']][0] for r in rows if r['task_id'] in closes)),
               'pending_end': len(rec.outstanding()), 'unread': rec.unread, 'problems': problems}
    ledger.close()
    (out / 'replay.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'problems'}, ensure_ascii=False))
    print('problems:', len(problems), *problems[:10], sep='\n  ')


if __name__ == '__main__':
    main()
