"""CPU operator diagnostic only; expires at the end of this review. No body imports.

Question: can three receivers learn L @ S @ R from later local prediction errors,
without seeing the source demonstrations, rotations, or paired keys? Then freeze L,R
and try unseen rules, including a single correction rather than a whole state.
Report all seeds, no selection or capability gate. 1 CPU thread, <1.5 GB, 3 min,
<10 MB output. Run: python -B probe.py NEW_OUTPUT.json
"""
import json
import sys
import time
from pathlib import Path

import torch

D, H, STEPS, BATCH = 8, 3, 192, 16


def unit(x):
    return torch.nn.functional.normalize(x, dim=-2)


def source(w, x, key, value):
    # 96 sequential delta writes per task; simultaneous tasks are independent.
    s = torch.zeros_like(w)
    k, v = key @ x, value @ (w @ x)
    for a, b in zip(k.split(1, -1), v.split(1, -1)):
        s += 0.5 * (b - s @ a) @ a.mT
    return s


def fit(initial, states, queries, outcomes):
    # Only the transmitted state, receiver-local queries and their later outcomes.
    left, right = [v.clone().requires_grad_() for v in initial]
    for s, q, y in zip(states.split(BATCH), queries.split(BATCH, 1), outcomes.split(BATCH, 1)):
        err = (left @ s @ right) @ q - y
        loss = err.square().mean(dim=(1, 2, 3)).sum()
        dl, dr = torch.autograd.grad(loss, (left, right))
        with torch.no_grad():
            left -= 0.5 * dl
            right -= 0.5 * dr
    return left.detach(), right.detach()


def mse(x):
    return x.square().mean().item()


def run(seed):
    g = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape, generator=g)

    key, val = torch.linalg.qr(rand(2, H + 1, 1, D, D)).Q
    k0, kr = key[0], key[1:]
    v0, vr = val[0], val[1:]
    init = torch.linalg.qr(rand(2, H, 1, D, D)).Q
    n = STEPS * BATCH
    w = rand(n, D, D)
    train = source(w, unit(rand(n, D, 96)), k0, v0)
    x = unit(rand(n, D, 4))  # independent of the source demonstration inputs
    q, y = kr @ x, vr @ (w @ x)
    left, right = fit(init, train, q, y)
    bad_l, bad_r = fit(init, train.roll(1, 0), q, y)

    # Freeze before drawing 64 fresh rules. Only transmit a state, then cut.
    m = 64
    w = rand(m, D, D)
    s = source(w, unit(rand(m, D, 96)), k0, v0)
    recv = left @ s @ right
    oracle_l, oracle_r = vr @ v0.mT, k0 @ kr.mT
    memories = {'no_write': torch.zeros_like(recv), 'copy': s, 'shuffled_train': bad_l @ s @ bad_r,
                'wrong_source': left @ s.roll(1, 0) @ right, 'learned': recv,
                'oracle': oracle_l @ s @ oracle_r}
    x = unit(rand(m, D, 32))
    predictions = {name: state @ (kr @ x) for name, state in memories.items()}
    predictions['changed_key_frame'] = recv @ (kr.roll(1, 0) @ x)
    target = vr @ (w @ x)
    scores = {name: mse(pred - target) for name, pred in predictions.items()}

    # Separate fork: an overwrite at one random key. Send ONLY its rank-one
    # change through the frozen map. Test the new answer and orthogonal spill.
    basis = torch.linalg.qr(rand(m, D, D)).Q
    u, rest = basis[:, :, :1], basis[:, :, 1:]
    answer = rand(m, D, 1)
    a = k0 @ u
    patch = (v0 @ answer - s @ a) @ a.mT
    revised = recv + left @ patch @ right
    after = revised @ (kr @ u)
    scores.update(stale=mse(recv @ (kr @ u) - vr @ answer),
                  revised=mse(after - vr @ answer),
                  orthogonal_change=mse((revised - recv) @ (kr @ rest)),
                  oracle_revised=mse((oracle_l @ (s + patch) @ oracle_r) @ (kr @ u) - vr @ answer))
    return scores


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    start = time.perf_counter()
    rows = [dict(seed=i, **run(i)) for i in range(8)]
    for name in list(rows[0])[1:]:
        vals = [r[name] for r in rows]
        print(f'{name:20} min={min(vals):.6g} mean={sum(vals)/len(vals):.6g} max={max(vals):.6g}')
    elapsed = time.perf_counter() - start
    print('seconds', elapsed)
    with Path(sys.argv[1]).open('x', encoding='utf-8') as out:
        json.dump(dict(torch=torch.__version__, seconds=elapsed, rows=rows), out, indent=2)
