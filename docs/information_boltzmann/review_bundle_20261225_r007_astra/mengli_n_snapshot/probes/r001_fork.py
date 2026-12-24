"""R-001 verification: credit must not depend on an outcome before it reaches her.

From one checkpoint of an A2 life, branches differ only in what the world does with verdicts:
  none           unchanged
  delay:K        every verdict notice is delivered K ticks later (the examiner still closes the
                 obligation at grading time)
  flipdelay:K    the same delay, and every verdict is swapped (expired/wrong <-> done) in both the
                 examiner's close record and the notice text
The world source is not edited: the probe wraps two world methods in its own process.

Pass (new code): ``delay`` vs ``flipdelay`` are bit-identical (out bytes, full body digest) up to the
tick before the first delayed notice reaches her, and differ from that tick on, with the value
readout moving in opposite directions. Old code (reads the examiner's close record) is run the
same way to show the check has teeth: it diverges at grading time, before delivery.

Usage: python r001_fork.py OUT LABEL --src TREE [--seed 7] [--at 60] [--ticks 40] [--k 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
BODY_KW = dict(small=True, device='cuda', ways=True, credit=True, k=1, max_output=48, notes=True)
FLIP = {'overdue': 'done', 'wrong': 'done', 'done': 'wrong'}
TEXT = {'expired': 'done', 'wrong': 'done', 'done': 'wrong'}


def patch_world(mode: str) -> None:
    import scripts.exam.a2.tasks as tasks
    from scripts.exam.membrane import Membrane
    kind, _, k = mode.partition(':')
    if kind == 'none':
        return
    k = int(k)
    orig_queue, orig_close = tasks.TaskManager._queue_notice, Membrane.close_obligation

    def queue(self, due, source, text, meta):
        if meta.get('settle') is not None:
            due += k
            if kind == 'flipdelay':
                head, word = text.rsplit(' ', 1)
                text = f'{head} {TEXT[word.rstrip(".")]}.'
                meta = dict(meta, settle=FLIP.get(meta['settle'], meta['settle']))  # world-consistent
        return orig_queue(self, due, source, text, meta)

    def close(self, tick, task_id, status, **det):
        return orig_close(self, tick, task_id, FLIP.get(status, status) if kind == 'flipdelay' else status, **det)

    tasks.TaskManager._queue_notice = queue
    if kind == 'flipdelay':
        Membrane.close_obligation = close


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('label')
    ap.add_argument('--src', required=True)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--at', type=int, default=60)
    ap.add_argument('--ticks', type=int, default=40)
    ap.add_argument('--mode', default='none')
    ap.add_argument('--parent', help='existing parent life (with checkpoints/t{at}) to fork from')
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import torch
    from mengli_n.a2_life import fork, live
    from mengli_n.body import MengLiN
    torch.use_deterministic_algorithms(True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parent = Path(a.parent) if a.parent else out / f'{a.label}_parent'
    if not a.parent:
        live(MengLiN(seed=a.seed, **BODY_KW), parent, ticks=a.at, seed=a.seed, log_every=0,
             checkpoint_every=a.at)
        print('parent done', flush=True)
        return
    patch_world(a.mode)
    point = parent / 'checkpoints' / f't{a.at}'
    child = out / f'{a.label}_{a.mode.replace(":", "")}'
    fork(parent, point, child)
    (child / 'intervention.json').write_text(json.dumps({'probe': 'r001_fork', 'mode': a.mode, 'at': a.at,
                                                         'wraps': ['TaskManager._queue_notice', 'Membrane.close_obligation']}),
                                             encoding='utf-8')
    body = MengLiN(seed=a.seed, **BODY_KW)
    rows = []

    def on_tick(t, obs, raw, act, wall):
        feats = [e['feature'] for e in body.changes.values()]
        with torch.no_grad():
            v = float(body.value(torch.stack(feats).to(body.device)).mean()) if feats else 0.0
        rows.append({'t': t, 'out': hashlib.sha256(raw).hexdigest()[:16], 'full': body.state_digest(),
                     'v': v, 'verdict': any(w in obs for w in (b' done.', b' wrong.', b' expired.'))})

    live(body, child, ticks=a.ticks, seed=a.seed, log_every=0, on_tick=on_tick, resume_from=point)
    (out / f'{a.label}_{a.mode.replace(":", "")}.json').write_text(json.dumps(
        {'src': a.src, 'mode': a.mode, 'rows': rows, 'unattributed': body.unattributed}), encoding='utf-8')
    print(a.label, a.mode, 'done', len(rows), flush=True)


if __name__ == '__main__':
    main()
