"""R-016 after the R-004 refactor: per-tick cost of the four sites G7 measured, against life length
N = 10^2..10^5 (CPU, synthetic histories, median of 5). Indexes are built the way a life builds
them (``_reindex`` after the history, as ``load`` does). Prints the log-log slope per site.

    python probes/r016_scaling.py
"""
import math
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from mengli_n.a2_life import Services  # noqa: E402
from mengli_n.notes import Notes  # noqa: E402
from mengli_n.ways import Ways  # noqa: E402
from scripts.exam.ledger import Ledger  # noqa: E402

SIZES = (100, 1000, 10000, 100000)
WINDOW = 80


def timeit(fn, reps=5):
    fn(); fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def notes_fixture(n, rng):
    w = Ways()
    notes = Notes(w, slots=32, width=256)
    for i in range(n):
        live = i >= n - 32
        notes.records[i] = {'id': i, 'slot': (i - (n - 32)) if live else None, 'settle_at': [5, 9] if live else [],
                            'credit_ticks': [i], 'anchors': None, 'gains': []}
    notes.slot_of = [i for i in range(max(0, n - 32), n)] + [None] * max(0, 32 - n)
    return notes


def ways_fixture(n, rng):
    w = Ways()
    w.lines, w.recalled = [], []
    for i in range(n):
        w.issued[f'a2/A{i}'] = i
        kind = 'reopen' if rng.random() < 0.2 else 'act'
        w.uses.append({'use_id': i, 'kind': kind, 'issued_tick': i, 'status': 'done', 'bytes': b'x',
                       'continuation': None, 'next': None})
    w._reindex()
    return w


class _M:
    def __init__(self, ledger):
        self.ledger = ledger
        self.notes = []

    def note(self, *a, **k):
        pass


def services_fixture(n, tmp):
    led = Ledger(Path(tmp) / f'l{n}')
    for t in range(n):
        led.append('action' if t % 2 else 'obs', t, {'blob': 'x'})
    svc = Services(_M(led))
    svc.membrane_tick = n
    svc._fold()  # the first read of a life folds once
    return svc, led


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(max(y, 1e-6)) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    rng = random.Random(20261225)
    rows = {k: [] for k in ('notes due+pending', 'ways.propose', 'keep over changes', 'read act (per tick)')}
    with tempfile.TemporaryDirectory(dir='E:/mengli-runs/mengli_n/pytest_tmp') as tmp:
        for n in SIZES:
            notes = notes_fixture(n, rng)
            rows['notes due+pending'].append(timeit(lambda: (notes.due(7), notes.pending_ticks())))
            w = ways_fixture(n, rng)
            rows['ways.propose'].append(timeit(lambda: w.propose(lambda _b: 0.0)))
            changes = range(max(0, n - 20 * WINDOW), n)
            rows['keep over changes'].append(timeit(lambda: [t for t in changes if not w.keeps(t)]))
            svc, led = services_fixture(n, tmp)
            state = {'t': n}

            def tick():  # one new tick of records, then one read-back
                led.append('action', state['t'], {'blob': 'x'})
                state['t'] += 1
                svc._fold().get(('action', state['t'] - 1))
            rows['read act (per tick)'].append(timeit(tick))
            led.close()
    print('site'.ljust(24), ' '.join(f'N={n:>6}' for n in SIZES), ' slope')
    for k, ys in rows.items():
        print(k.ljust(24), ' '.join(f'{y:8.4f}' for y in ys), f'{slope(SIZES, ys):6.3f}')


if __name__ == '__main__':
    main()
