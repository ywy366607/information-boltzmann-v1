"""CPU projection diagnostic. Expires after core review. No body or archive."""
import json
import sys
from time import process_time
import numpy as np
from plastic import ALPHA, BETA, D, H, admit, mse, rotations, tr, write


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def gate(x):
    v = unit(x)
    return np.maximum(v[:, 1:] @ tr(v[:, :1]), 0)**2


def run(seed, world, order='ABA', gap=16):
    rng = np.random.default_rng(seed)
    n = 192
    a, b = rotations(rng, (2, n, H))
    coords = {'A': a, 'B': b, 'C': rotations(np.random.default_rng(seed+80000), (n, H))}
    first = coords[order[0]]
    state = np.zeros_like(first)
    for _ in range(16):
        z = unit(rng.normal(size=(n, H, 1, D)))
        state = write(state, z @ first, z + .15*rng.normal(size=z.shape), 2.)
    frozen = state
    arms = dict.fromkeys(('none', 'raw', 'fixed', 'dynamic', 'oracle'), state)
    rows = []
    for label in ''.join(c * (gap if i == 1 else 16) for i, c in enumerate(order)):
        r = coords[label]
        z = unit(rng.normal(size=(n, H, 1, D)))
        noise = .15*rng.normal(size=z.shape)
        peer = rng.integers(3, size=n)
        idx = np.arange(n), peer+1
        if world != 'independent':
            z[idx] = z[:, 0]
            if world == 'shared_noise':
                noise[idx] = noise[:, 0]
        x, y = z @ r, z + noise
        test = unit(rng.normal(size=(n, H-1, 1, D)))
        query = test @ r[:, 1:]
        pred = x @ arms['dynamic']
        gates = dict(none=0., raw=gate(x), fixed=gate(x @ frozen), dynamic=gate(pred),
                     oracle=(np.arange(3)==peer[:, None])[..., None, None] * (world!='independent'))
        row = {'before': mse(query @ arms['dynamic'][:, 1:], test)}
        for name, base in list(arms.items()) + [('cut', arms['dynamic']), ('skip', arms['dynamic'])]:
            g = gates[{'cut':'fixed', 'skip':'none'}.get(name, name)]
            prior = ALPHA*base[:, 1:]
            k = x[:, 1:]
            s = admit(prior + BETA*g*(tr(k) @ (y[:, :1] - k @ prior)), 2.)
            row[name] = mse(query @ s, test)
            if name == 'dynamic':
                row['same'] = mse(k @ s, y[:, 1:])
            if name in arms:
                updated = np.concatenate((ALPHA*base[:, :1], s), axis=1)
                arms[name] = write(updated, x, y, 2.)
        if world != 'independent':
            for name, v in [('project', pred), ('freeze', x @ frozen), ('input', x)]:
                # Rank with signed cosine before clipping to avoid ties at zero.
                c = unit(v)
                row[name] = float(((c[:, 1:] @ tr(c[:, :1]))[:, :, 0, 0].argmax(1)==peer).mean())
        rows.append(row)
    return rows


if __name__ == '__main__':
    start = process_time()
    results = {}
    for world in ('main', 'shared_noise', 'independent'):
        runs = {seed: run(int(seed), world) for seed in sys.argv[2:]}
        results[world] = runs
        keys = list(next(iter(runs.values()))[0])
        a = np.array([[list(row.values()) for row in run_rows] for run_rows in runs.values()])
        print(world, *keys)
        for lo, hi in [(0,48), (0,16), (16,17), (24,32), (32,33), (40,48)]:
            m = a[:,lo:hi].mean(1)
            d = m[:,keys.index('dynamic')]
            print(lo+1, hi, m.mean(0).round(6), 'wins vs fixed/cut/skip',
                  [int((d<m[:,keys.index(k)]).sum()) for k in ('fixed','cut','skip')])
        print('dynamic min/median/max', np.quantile(a[:,:,keys.index('dynamic')].mean(1), [0,.5,1]))
    if sys.argv[1] != '-':
        with open(sys.argv[1], 'x') as f:
            json.dump(results, f, allow_nan=False)
    print('CPU seconds', process_time()-start)
