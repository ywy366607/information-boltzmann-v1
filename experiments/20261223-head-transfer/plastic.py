"""CPU diagnostic of c6acc16b GDN after projection. Expires at core review.
No archive, training stream or body. Axes: directed edge, case, key, value.
Each donor has three receivers in the same case. Only the scorer knows partners.
"""
import json
from time import perf_counter, process_time
import numpy as np

H = D = 4
ALPHA, BETA = .96, .75
src, dst = np.where(~np.eye(H, dtype=bool))


def tr(x):
    return x.swapaxes(-1, -2)


def admit(p, budget):
    # gated_deltanet.py:55-73: the scale is per entry, not per matrix.
    m = abs(p)
    den = np.maximum(m.sum(-1, keepdims=True), m.sum(-2, keepdims=True))
    return p * (budget / np.maximum(den, budget))


def write(s, k, v, budget):
    prior = ALPHA * s
    return admit(prior + BETA * tr(k) @ (v - k @ prior), budget)


def rotations(rng, shape):
    q, r = np.linalg.qr(rng.normal(size=(*shape, D, D)))
    return q * np.sign(r.diagonal(axis1=-2, axis2=-1))[..., None, :]


def sample(rng, n, coords, budget, world='pair'):
    # In each donor's case the two nonpartners share a second random map.
    key, val = coords
    basis = rotations(rng, (H, n))
    maps = rng.normal(size=(H, n, H, D, D)) / np.sqrt(D)
    partner = rng.integers(3, size=(H, n))
    hit = partner[src] == np.arange(len(src))[:, None] % 3
    a = maps[src, :, 0]
    b = np.where(hit[..., None, None], a, maps[src, :, 1])
    if world == 'independent':
        b = maps[src, :, np.arange(len(src)) % 3 + 1]
        hit[:] = False
    q, k = basis[src] @ key[src, None], basis[src] @ key[dst, None]
    x, y = a @ val[src, None], b @ val[dst, None]
    if world == 'switch':
        # Same public prefix AND donor observation. Only recipient truth changes.
        newhit = (partner[src] + 1) % 3 == np.arange(len(src))[:, None] % 3
        y[..., -1, :] = (np.where(newhit[..., None, None], a, maps[src, :, 1])
                         @ val[dst, None])[..., -1, :]
        hit = newhit
    sa = sb = np.zeros_like(k)
    for i in range(D - 1):
        sa = write(sa, q[..., i:i+1, :], x[..., i:i+1, :], budget)
        sb = write(sb, k[..., i:i+1, :], y[..., i:i+1, :], budget)
    updated = write(sa, q[..., -1:, :], x[..., -1:, :], budget)
    return sa, sb, updated - ALPHA * sa, k, y, hit


def align(a, b):
    # Leading Kronecker factors of the cross moment, then orthogonal polar factors.
    cross = np.einsum('enij,enkl->eikjl', b, a, optimize=True).reshape(-1, D*D, D*D)
    u, _, vh = np.linalg.svd(cross)

    def polar(w):
        l, _, r = np.linalg.svd(w.reshape(-1, D, D))
        return (l @ r)[:, None]
    return polar(u[..., 0]), tr(polar(vh[:, 0]))


def features(a, b, transport):
    l, r = transport
    t = l @ a @ r
    axis = (-2, -1)
    sim = (t*b).sum(axis) / np.sqrt((t*t).sum(axis) * (b*b).sum(axis) + 1e-20)
    return np.stack([np.ones_like(sim), sim, sim**2], -1)


def fit(data, transport):
    # Fit the gain on pre-admission prediction error, never on partner labels.
    a, b, delta, k, y, _ = data
    l, r = transport
    q = k[..., -1:, :]
    change = (q @ l @ delta @ r).squeeze(-2)
    residual = (y[..., -1:, :] - q @ (ALPHA*b)).squeeze(-2)
    f = features(a, b, transport)
    design = change[..., None] * f[..., None, :]
    design = design.reshape(len(src), -1, 3)
    gram = tr(design) @ design
    rhs = tr(design) @ residual.reshape(len(src), -1, 1)
    return np.linalg.solve(gram, rhs), rhs[:, :1] / gram[:, :1, :1]


def mse(pred, ref):
    return float(((pred-ref)**2).mean())


def evaluate(data, transport, gains, coords, budget):
    a, b, delta, k, y, hit = data
    l, r = transport
    coef, fixed = gains
    key, val = coords
    prior = ALPHA*b
    q, target = k[..., -1:, :], y[..., -1:, :]
    patch = l @ delta @ r
    gate = np.clip(features(a, b, transport) @ coef, 0, 1)[..., None]
    oracle = (tr(key[dst, None]) @ key[src, None] @ delta
              @ tr(val[src, None]) @ val[dst, None])
    arms = {'A': prior, 'B': prior, 'C': admit(prior + fixed[..., None]*patch, budget),
            'D': admit(prior + gate*patch, budget),
            'E': admit(prior + np.roll(gate, 1, axis=1)*patch, budget),
            'O': admit(prior + hit[..., None, None]*oracle, budget)}
    report = {}
    for arm, state in arms.items():
        # B borrows exactly the D computation for this read, with no persistence.
        live = q @ (arms['D'] if arm == 'B' else state)
        pred = q @ state
        row = dict(live=mse(live, target), cut=mse(pred, target),
                   old=mse(k[..., :-1, :] @ state, y[..., :-1, :]),
                   other=mse(pred[~hit], target[~hit]))
        if hit.any():
            row['peer'] = mse(pred[hit], target[hit])
        curve = []
        for sign in (1, -1):
            s = state
            for _ in range(3):
                s = write(s, q, sign*target, budget)
                curve.append(mse(q @ s, sign*target))
        row.update(learn=curve[:3], reverse=curve[3:],
                   old_after=mse(k[..., :-1, :] @ s, y[..., :-1, :]))
        report[arm] = row
    report['info'] = dict(gate=float(gate.mean()), fixed=float(fixed.mean()),
                          clipped=float((arms['D'] != prior + gate*patch).any((-2,-1)).mean()))
    return report


def run(seed):
    rng = np.random.default_rng(seed)
    coords = rotations(rng, (2, H))
    start = process_time()
    transport = align(*sample(rng, 1024, coords, 2.)[:2])
    gains = fit(sample(rng, 512, coords, 2.), transport)
    fit_time = process_time() - start
    result = {}
    for world, budget in [('pair', 2.), ('independent', 2.), ('switch', 2.),
                          ('tight', 1.), ('loose', 4.)]:
        data = sample(np.random.default_rng(10000+seed), 256, coords, budget, world)
        result[world] = evaluate(data, transport, gains, coords, budget)
    # Paired inference cost per 3 directed edges, no data generation or scoring.
    a, b, delta, k, _, _ = data
    l, r = transport
    times = {}
    for arm in ('A', 'C', 'D'):
        start = perf_counter()
        for _ in range(64):
            state = ALPHA*b
            if arm != 'A':
                g = gains[1] if arm == 'C' else np.clip(features(a, b, transport) @ gains[0], 0, 1)
                state = admit(state + g[..., None]*(l @ delta @ r), budget)
            _ = k[..., -1:, :] @ state
        times[arm] = (perf_counter()-start)*1e6/(64*H*256)
    return dict(seed=seed, fit_s=fit_time, wall_us=times, results=result)


if __name__ == '__main__':
    import sys
    from pathlib import Path
    output = Path(sys.argv[1])
    output.mkdir()
    start = process_time()
    rows = [run(int(seed)) for seed in sys.argv[2:]]
    with (output / 'plastic.json').open('x') as f:
        json.dump(rows, f, allow_nan=False, indent=2)
    print('CPU seconds', process_time()-start, 'bytes', (output / 'plastic.json').stat().st_size)
    for w in rows[0]['results']:
        for arm in 'ABCDEO':
            metrics = [r['results'][w][arm] for r in rows]
            print(w, arm, {k: np.mean([m[k] for m in metrics], axis=0).round(6).tolist() for k in metrics[0]})
    for field in ('cut', 'peer'):
        for arm in 'ACDEO':
            v = [r['results']['pair'][arm][field] for r in rows]
            print(field, arm, 'min/median/mean/max', np.round([min(v), np.median(v), np.mean(v), max(v)], 6))
    print('wall us', {a: np.mean([r['wall_us'][a] for r in rows]) for a in 'ACD'})
