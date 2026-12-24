"""Continuous CPU operator diagnostic; expires after core review. No archive."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from plastic import ALPHA, D, H, admit, align, dst, features, fit, mse, rotations, sample, src, write


def stream(seed, coords, transport, coef, budget):
    rng = np.random.default_rng(30000 + seed)
    n = 96
    key, val = coords
    a, initial, _, keys, _, hit = sample(rng, n, coords, budget)
    donors = keys @ key[dst, None].swapaxes(-1, -2) @ key[src, None]
    switched = np.roll(hit.reshape(H, H-1, n), 1, axis=1).reshape(hit.shape)
    left, right = transport

    def gate(f):
        return np.clip(f @ coef, 0, 1)[..., None]

    prefix = features(a, initial, transport)
    frozen = gate(prefix)
    ema = prefix[..., 1]
    states = dict.fromkeys('NABCO', initial)
    no_receipt = initial
    rows = []
    for t in range(24):
        peer = switched if 8 <= t < 16 else hit
        i = (t+3) % D
        q = keys[..., i:i+1, :]
        k = donors[..., i:i+1, :]
        values = rng.normal(size=(H, n, 2, 1, D)) / np.sqrt(D)
        x = values[src, :, 0] @ val[src, None]
        y = np.where(peer[..., None, None], values[src, :, 0], values[src, :, 1]) @ val[dst, None]
        next_a = write(a, k, x, budget)
        patch = left @ (next_a - ALPHA*a) @ right
        gates = {'N': 0., 'A': frozen, 'B': gate(np.stack([np.ones_like(ema), ema, ema**2], -1)),
                 'C': gate(features(a, states['C'], transport)), 'O': peer[..., None, None]}
        cut = gate(features(a, no_receipt, transport))
        # Identical C state, only the gate misses the last local correction.
        fork = admit(ALPHA*states['C'] + cut*patch, budget)
        proposed = {arm: admit(ALPHA*s + gates[arm]*patch, budget) for arm, s in states.items()}
        row = {arm: mse(q @ s, y) for arm, s in proposed.items()}
        row.update(cut=mse(q @ fork, y), gate_change=float(abs(gates['C']-cut).mean()),
                   peer=float(gates['C'][peer].mean()), other=float(gates['C'][~peer].mean()))
        rows.append(row)
        # Publish current recipient observations only after all predictions.
        states = {arm: write(s, q, y, budget) for arm, s in proposed.items()}
        no_receipt = ALPHA*proposed['C']
        # The two SVD factors have a joint sign ambiguity; use both.
        z = (q @ left @ k.swapaxes(-1, -2)) * (x @ right)
        similarity = (z*y).sum(-1) / np.sqrt((z*z).sum(-1)*(y*y).sum(-1) + 1e-20)
        ema = .75*ema + .25*similarity[..., 0]
        a = ALPHA*next_a
    return rows


def run(seed):
    rng = np.random.default_rng(seed)
    coords = rotations(rng, (2, H))
    transport = align(*sample(rng, 1024, coords, 2.)[:2])
    coef, _ = fit(sample(rng, 512, coords, 2.), transport)
    return {b: stream(seed, coords, transport, coef, b) for b in (2, 1, 4)}


if __name__ == '__main__':
    start = process_time()
    runs = {s: run(int(s)) for s in sys.argv[2:]}
    if sys.argv[1] != '-':
        with Path(sys.argv[1]).open('x') as f:
            json.dump(runs, f, allow_nan=False)
    for b in (2, 1, 4):
        metrics = list(next(iter(runs.values()))[b][0])
        table = np.array([[list(row.values()) for row in r[b]] for r in runs.values()])
        print('budget', b, *metrics)
        for lo, hi in [(0,24), (0,8), (8,9), (9,10), (12,16), (16,17), (17,18), (20,24)]:
            scores = table[:, lo:hi].mean(1)
            print(lo+1, hi, scores.mean(0).round(6), 'C<cut', sum(scores[:,3]<scores[:,5]))
        print('C min/median/max', np.quantile(table[:,:,3].mean(1), [0,.5,1]))
    print('CPU seconds', process_time()-start)
