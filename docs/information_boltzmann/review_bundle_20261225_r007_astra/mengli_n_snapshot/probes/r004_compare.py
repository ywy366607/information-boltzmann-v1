"""Tick-by-tick comparison for behaviour-invariant refactors (R-004/R-016, platform spec 12-25).

    python probes/r004_compare.py OUT_DIR LABEL [--ticks 300] [--seeds 7 11] [--resume-at 150]

Runs the small CPU body through an A2 life and writes ``OUT_DIR/<LABEL>_s<seed>.json``: for every
tick the sha256 of her output bytes and the trunk digest (the pre-R-004 ``state_digest`` scope),
the full digest when the body has one, and the semantic ledger (kind, tick, det; wall-clock
measurements left out). With ``--resume-at T`` a second life is checkpointed at T, restored into a
fresh body and continued; its per-tick records after T are written next to the straight ones.
Compare two labels with ``--compare A B``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

DEVICE = os.environ.get('R004_DEVICE', 'cuda')
if DEVICE == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BODY_KW = dict(small=True, device=DEVICE, ways=True, credit=True, k=1, max_output=48, notes=True)


def trunk_digest(body) -> str:
    return body.trunk_digest() if hasattr(body, 'trunk_digest') else body.state_digest()


def full_digest(body):
    return body.state_digest() if hasattr(body, 'trunk_digest') else None


def run_life(out: Path, seed: int, ticks: int, *, checkpoint_at: int = 0, resume_from=None, start_body=None):
    import torch
    from mengli_n.a2_life import live
    from mengli_n.body import MengLiN
    from scripts.exam.ledger import Ledger
    torch.use_deterministic_algorithms(True)
    body = start_body or MengLiN(seed=seed, **BODY_KW)
    rows = []

    def on_tick(t, obs, raw, act, wall):
        rows.append({'t': t, 'out': hashlib.sha256(raw).hexdigest()[:16], 'trunk': trunk_digest(body),
                     'full': full_digest(body)})

    kw = dict(ticks=ticks, seed=seed, log_every=0, on_tick=on_tick)
    if checkpoint_at:
        kw.update(checkpoint_every=checkpoint_at)
    if resume_from is not None:
        kw.update(resume_from=resume_from)
    live(body, out, **kw)
    led = Ledger(Path(out) / 'ledger', read_only=True)
    sem = [[r.kind, r.tick, json.dumps(r.det, sort_keys=True, ensure_ascii=False)] for r in led.records]
    return rows, sem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('label', nargs='?')
    ap.add_argument('--ticks', type=int, default=300)
    ap.add_argument('--seeds', type=int, nargs='+', default=[7, 11])
    ap.add_argument('--resume-at', type=int, default=0)
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--drop', nargs='*', default=[], help='ledger kinds left out of the comparison (new records)')
    a = ap.parse_args()
    out = Path(a.out)
    if a.compare:
        return compare(out, *a.compare, a.seeds, set(a.drop))
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        life = out / f'{a.label}_s{seed}'
        if life.exists():
            raise FileExistsError(life)
        rows, sem = run_life(life / 'straight', seed, a.ticks)
        rec = {'seed': seed, 'ticks': a.ticks, 'rows': rows, 'ledger': sem}
        if a.resume_at:
            from mengli_n.a2_life import fork
            from mengli_n.body import MengLiN
            run_life(life / 'parent', seed, a.resume_at, checkpoint_at=a.resume_at)
            point = life / 'parent' / 'checkpoints' / f't{a.resume_at}'
            fork(life / 'parent', point, life / 'child')
            child_body = MengLiN(seed=seed, **BODY_KW)
            rows2, sem2 = run_life(life / 'child', seed, a.ticks - a.resume_at, resume_from=point,
                                   start_body=child_body)
            rec['resumed'] = {'at': a.resume_at, 'rows': rows2, 'ledger': sem2}
        (out / f'{a.label}_s{seed}.json').write_text(json.dumps(rec), encoding='utf-8')
        print(seed, 'done', len(rows), 'ticks', flush=True)


def compare(out: Path, a: str, b: str, seeds, drop=frozenset()):
    ok = True
    for seed in seeds:
        A = json.loads((out / f'{a}_s{seed}.json').read_text(encoding='utf-8'))
        B = json.loads((out / f'{b}_s{seed}.json').read_text(encoding='utf-8'))
        for R in (A, B):
            R['ledger'] = [x for x in R['ledger'] if x[0] not in drop]
            if R.get('resumed'):
                R['resumed']['ledger'] = [x for x in R['resumed']['ledger'] if x[0] not in drop]
        for key in ('out', 'trunk'):
            bad = [ra['t'] for ra, rb in zip(A['rows'], B['rows']) if ra[key] != rb[key]]
            print(f'seed {seed} {key}: {len(A["rows"])} vs {len(B["rows"])} ticks, first mismatch {bad[:1]}')
            ok &= not bad and len(A['rows']) == len(B['rows'])
        same = A['ledger'] == B['ledger']
        print(f'seed {seed} ledger: {len(A["ledger"])} vs {len(B["ledger"])} records, identical={same}')
        ok &= same
        for side, R in ((a, A), (b, B)):
            r = R.get('resumed')
            if r is None:
                continue
            straight = {row['t']: row for row in R['rows']}
            for key in ('out', 'trunk', 'full'):
                bad = [row['t'] for row in r['rows'] if row[key] != straight[row['t']][key]]
                print(f'seed {seed} {side} resumed@{r["at"]} {key}: first mismatch {bad[:1]} of {len(r["rows"])}')
                ok &= not bad
            tail = [x for x in R['ledger'] if x[1] >= r['at']]
            tail_r = [x for x in r['ledger'] if x[1] >= r['at']]
            print(f'seed {seed} {side} resumed ledger tail identical={tail == tail_r}')
            ok &= tail == tail_r
    print('ALL IDENTICAL' if ok else 'MISMATCH')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
