"""Round 3 of the linear mechanism study (experiment, expires 2027-01-31).

Changes from GPT round 2 (see check.py for why):
* novelty is no longer a full-dimensional nudge below the accuracy threshold. Each family is the mean
  of its parents plus an innovation built from a few *shared parts* (a pool of K primitive directions,
  reused across families), with norm above the threshold, so it must really be learned;
* a control world keeps GPT's full-dimensional innovation at the same norm;
* bodies differ only in how past products enter the next learning (estimator and threshold fixed):
    scratch    prior 0
    implicit   prior = last learned value (sequential fine-tuning)
    E0 given   prior = mean of the true parents' learned values (GPT's reuse body)
    E1 cand    true parents hidden among 4 candidates; the body fits candidate weights on the same samples
    E3 library no relations given; the body regresses on the span of everything it has learned so far
    E3 random  same as E3 but the library is replaced by random vectors (routing cut)
* costs: samples to reach the threshold (paid contacts); compute is reported separately
  (size of the library the body searched); slope of log(cost) against position k.
"""
import sys

import numpy as np

P = [[], [], [], [0], [0], [1], [2], [3, 4], [3, 5], [6], [7, 8], [9]]
N, d, K = 12, 64, 24
GRID = [0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
THR = .025
noise = np.array([.10, .03, .05, .09, .07, .04, .06, .08, .05, .04, .09, .06])


def world(seed, eps, kind='parts'):
    """kind: fulldim = GPT-style innovation in all 64 directions; parts = innovation from a pool of K
    shared primitive directions; wholes = innovation is a mix of two earlier non-parent families
    (the world recombines products at the grain a body stores them)."""
    r = np.random.default_rng(seed)
    prim = np.linalg.qr(r.normal(size=(d, K)))[0].T          # K orthonormal parts
    w = []
    for i, p in enumerate(P):
        others = [j for j in range(i) if j not in p]
        if kind == 'parts' or (kind == 'wholes' and (not p or len(others) < 2)):
            idx = r.choice(K, size=3 if not p else 2, replace=False)
            z = r.normal(size=len(idx)) @ prim[idx]
        elif kind == 'wholes':
            idx = r.choice(others, size=2, replace=False)
            z = r.normal(size=2) @ np.array([w[j] for j in idx])
        elif kind.startswith('wholes_eta'):
            # reusable share (mix of earlier families) plus persistent fresh novelty eta (world review 12-22:
            # plain 'wholes' is a rank-3 closed world, so its slope only measures covering it)
            eta = float(kind.split('_eta')[1])
            fresh = r.normal(size=d); fresh /= np.linalg.norm(fresh)
            if p and len(others) >= 2:
                idx = r.choice(others, size=2, replace=False)
                reuse = r.normal(size=2) @ np.array([w[j] for j in idx]); reuse /= np.linalg.norm(reuse)
            else:
                reuse = fresh if p else r.normal(size=d)
                reuse /= np.linalg.norm(reuse)
            z = np.sqrt(1 - eta ** 2) * reuse + eta * fresh
        else:
            z = r.normal(size=d)
        z /= np.linalg.norm(z)
        w.append(z if not p else sum(w[j] for j in p) / len(p) + eps * z)
    X = r.normal(size=(N, 256, d))
    Y = np.einsum('nid,nd->ni', X, w) + r.normal(size=(N, 256)) * noise[:, None]
    return np.array(w), X, Y


def ridge(A, y, lam=.1):
    n, m = A.shape
    if n < m:
        return A.T @ np.linalg.solve(A @ A.T + lam * np.eye(n), y)
    return np.linalg.solve(A.T @ A + lam * np.eye(m), A.T @ y)


def fit(X, y, n, prior, B=None):
    """B: d x m matrix of reusable directions. First fit weights on span(B) (m unknowns), then the
    residual in full space, both from the same n samples."""
    a, t = X[:n], y[:n]
    base = prior.copy()
    if B is not None and B.shape[1]:
        c = ridge(a @ B, t - a @ prior, lam=.01)
        base = base + B @ c
    return base + ridge(a, t - a @ base)


def learn(w, X, y, prior, B=None, span_first=False):
    """span_first: at each budget first try the hypothesis restricted to span(B) (closure first),
    then the full residual fit on the same samples."""
    for n in GRID:
        if not n:
            v = prior.copy()
        else:
            if span_first and B is not None and B.shape[1]:
                a, t = X[:n], y[:n]
                v = prior + B @ ridge(a @ B, t - a @ prior, lam=.01)
                if np.sum((v - w) ** 2) <= THR:
                    return n, v
            v = fit(X, y, n, prior, B)
        if np.sum((v - w) ** 2) <= THR:
            return n, v
    return 256, v


def order(mode, r):
    if mode == 'A':
        return list(r.permutation(N))
    out = []
    while len(out) < N:
        avail = [i for i in range(N) if i not in out and set(P[i]) <= set(out)]
        out.append(min(avail, key=lambda i: (len(P[i]), noise[i], i)))
    return out


def life(body, mode, eps, kind, seed):
    w, X, Y = world(seed, eps, kind)
    r = np.random.default_rng(seed + 7)
    mem, last, costs, search = {}, None, [], []
    for i in order(mode, r):
        prior, B = np.zeros(d), None
        if body == 'implicit' and last is not None:
            prior = mem[last]
        elif body == 'E0':
            p = [j for j in P[i] if j in mem]
            prior = sum((mem[j] for j in p), np.zeros(d)) / max(1, len(P[i]))
        elif body == 'E1':
            others = [j for j in mem if j not in P[i]]
            cand = [j for j in P[i] if j in mem] + list(r.choice(others, size=min(len(others), 4 - len(P[i])), replace=False)) if mem else []
            B = np.array([mem[j] for j in cand]).T if cand else None
        elif body in ('E3', 'E3span'):
            B = np.array(list(mem.values())).T if mem else None
        elif body == 'E0span':
            p = [j for j in P[i] if j in mem]
            B = np.array([mem[j] for j in p]).T if p else None
        elif body in ('E3rand', 'E3spanrand'):
            B = r.normal(size=(d, len(mem))) / np.sqrt(d) if mem else None
        c, v = learn(w[i], X[i], Y[i], prior, B, span_first=body.endswith('span') or body == 'E3spanrand')
        mem[i], last = v, i
        costs.append(c)
        search.append(0 if B is None else B.shape[1])
    return np.array(costs), np.array(search)


def slope(costs):
    k = np.arange(len(costs))
    return np.polyfit(k, np.log(costs + 1), 1)[0]


if __name__ == '__main__':
    seeds = range(100, 132)
    bodies = ['scratch', 'implicit', 'E0', 'E0span', 'E3', 'E3span', 'E3spanrand']
    print('world   eps  order body        total  first6   last6   slope  search')
    for kind in ('fulldim', 'parts', 'wholes'):
        for eps in (.3,):
            for mode in ('C', 'A'):
                for body in bodies:
                    cs = [life(body, mode, eps, kind, s) for s in seeds]
                    C = np.array([c for c, _ in cs])
                    S = np.array([s for _, s in cs])
                    print(f"{kind:<7} {eps:<4} {mode:<5} {body:<10}"
                          f"{C.sum(1).mean():7.1f} {C[:, :6].sum(1).mean():7.1f} {C[:, 6:].sum(1).mean():7.1f}"
                          f" {np.mean([slope(c) for c in C]):7.3f} {S.sum(1).mean():7.1f}", flush=True)
