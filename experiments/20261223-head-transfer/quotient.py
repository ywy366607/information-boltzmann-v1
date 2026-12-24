"""CPU-only diagnostic, not a body. Expires at review. Run: python -B quotient.py NEW_DIR
12 paired seeds, 700 steps, one thread. Does removing the simplex constraint close
most of the gap on the held sector? Compare the same effective-map penalty in all arms.
Then test a reusable write metric on novel rules; no test loss controls any update.
Budget: 3 min, 1.5 GB RAM, <10 MB disk, no GPU. No parameter search.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def sector(seed):
    # Same draws and split as Downloads/dynamic_quotient.py:21-25.
    torch.manual_seed(seed)
    w = torch.linalg.qr(torch.randn(6, 6)).Q[:, :3]

    def data(n, held):
        c = nn.functional.normalize(torch.randn(n, 3))
        c = c[(c[:, 0] > .55) == held]
        x = torch.randn(len(c), 6)
        return x, c, (x * (c @ w.T)).sum(-1)

    x, c, y = data(10000, False)
    xt, ct, yt = data(5000, True)
    batches = torch.randint(len(x), (700, 96), generator=torch.Generator().manual_seed(8000 + seed))
    for mode in ('simplex', 'signed', 'dynamic'):
        torch.manual_seed(seed + 100)
        p = nn.Parameter(torch.randn(3, 6) * .2)
        gen = nn.Linear(3, 18, bias=False)
        route = nn.Linear(3, 3)
        params = [p, *route.parameters()] + ([gen.weight] if mode == 'dynamic' else [])
        opt = torch.optim.Adam(params, lr=.015)

        def direction(ctx):
            scores = route(ctx)
            if mode == 'signed':
                return scores @ p
            weights = scores.softmax(-1)
            if mode == 'simplex':
                return weights @ p
            heads = p + gen(ctx).reshape(-1, 3, 6)
            return (weights[:, :, None] * heads).sum(1)

        start = time.perf_counter()
        for idx in batches:
            eff = direction(c[idx])
            loss = ((x[idx] * eff).sum(-1) - y[idx]).square().mean() + .003 * eff.square().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = ((xt * direction(ct)).sum(-1) - yt).square().mean().item()
        yield dict(seed=seed, arm=mode, mse=err, params=sum(t.numel() for t in params),
                   seconds=time.perf_counter() - start)


def stream(seed, change):
    # Each task changes the full answer matrix. Only its input subspace may persist.
    rng = np.random.default_rng(30000 + seed)
    def rotation(d):
        return np.linalg.qr(rng.normal(size=(d, d)))[0]

    def draw(n, held):
        c = rng.normal(size=(256, 3))
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        c = c[(c[:, 0] > .55) == held][:n]
        x = rng.normal(size=(len(c), 6))
        return (x[:, :, None] * c[:, None, :]).reshape(len(c), 18)

    eye = np.eye(6)
    basis = rotation(6)[:, :3]
    # All arms get one common cold start. No true bases are passed except to oracle.
    arms = ('cold', 'frozen', 'reuse', 'misaligned', 'oracle')
    metrics = {a: eye for a in arms}
    for task in range(17):
        other = rotation(6)
        if task and change == 'drift':
            basis = np.linalg.qr(basis + .12 * other[:, :3])[0]
        if task and change == 'reset':
            basis = other[:, :3]
        w = (basis @ rotation(3)).reshape(-1)
        train, test = draw(18, False), draw(32, True)
        y, ref = train @ w, test @ w
        if task:
            metrics['oracle'] = basis @ basis.T + .01 * eye
        for arm in arms:
            start = time.perf_counter()
            # One scalar observation per write; minimum metric-norm interpolation.
            # RLS consumes only the prefix. Test curves never select a checkpoint.
            cov = np.kron(metrics[arm], np.eye(3))
            est = np.zeros(18)
            curve = []
            for key, value in zip(train, y):
                k = cov @ key
                gain = k / (1.e-10 + key @ k)
                est += gain * (value - key @ est)
                cov -= np.outer(gain, k)
                curve.append(float(np.mean((test @ est - ref) ** 2)))
                # Only 12 observations carry over; six more are diagnostic continuations.
                if len(curve) == 12:
                    saved = est.reshape(6, 3).copy()
            if arm in ('reuse', 'misaligned') or (arm == 'frozen' and not task):
                m = saved @ saved.T + .01 * eye
                metrics[arm] = np.roll(m, (1, 1), axis=(0, 1)) if arm == 'misaligned' else m
            yield dict(seed=seed, world=change, task=task, arm=arm, mse=curve,
                       seconds=time.perf_counter() - start)


if __name__ == '__main__':
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    out.mkdir()
    rows = [row for seed in range(12) for row in sector(seed)]
    (out / 'sector.json').write_text(json.dumps(rows, indent=2))
    for arm in ('simplex', 'signed', 'dynamic'):
        m = [r['mse'] for r in rows if r['arm'] == arm]
        print(arm, 'min/median/mean/max', min(m), np.median(m), np.mean(m), max(m))
    rows = [r for world in ('shared', 'drift', 'reset') for s in range(12) for r in stream(s, world)]
    (out / 'stream.json').write_text(json.dumps(rows))
    for world in ('shared', 'drift', 'reset'):
        for arm in ('cold', 'frozen', 'reuse', 'misaligned', 'oracle'):
            m = np.array([r['mse'] for r in rows if r['task'] and r['world'] == world and r['arm'] == arm])
            print(world, arm, 'MSE@9/12/15/18', m.mean(0)[[8, 11, 14, 17]],
                  'mean counts to .1/.01 (19=miss)',
                  [np.where(m < t, np.arange(1, 19), 19).min(1).mean() for t in (.1, .01)])
