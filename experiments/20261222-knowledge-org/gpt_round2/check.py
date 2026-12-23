"""Review of GPT's round-2 linear world (ccpt_round2.py; same world, estimator and threshold).
Adds: (1) an implicit-transfer arm = start from the last learned task (sequential fine-tuning);
(2) a sweep of the innovation size eps (GPT used 0.12, whose squared norm 0.0144 is below the
accuracy threshold 0.025, so a child can pass with zero samples if its parents are known);
(3) the share of children that need zero samples.  Orders: A random, C dependency."""
import numpy as np

P = [[], [], [], [0], [0], [1], [2], [3, 4], [3, 5], [6], [7, 8], [9]]
N, d = 12, 64
budgets = [4, 8, 16, 32, 64, 128, 256]
thr = .025
noise = np.array([.10, .03, .05, .09, .07, .04, .06, .08, .05, .04, .09, .06])


def world(seed, eps):
    r = np.random.default_rng(seed)
    w = []
    for i, p in enumerate(P):
        z = r.normal(size=d); z /= np.linalg.norm(z)
        w.append(z if not p else sum(w[j] for j in p) / len(p) + eps * z)
    X = r.normal(size=(N, 256, d))
    Y = np.einsum('nid,nd->ni', X, w) + r.normal(size=(N, 256)) * noise[:, None]
    return np.array(w), X, Y


def fit(X, y, prior, n):
    a = X[:n]
    if n < d:
        return prior + a.T @ np.linalg.solve(a @ a.T + np.eye(n) * .1, y[:n] - a @ prior)
    return prior + np.linalg.solve(a.T @ a + np.eye(d) * .1, a.T @ (y[:n] - a @ prior))


def learn(w, X, y, prior):
    for n in [0] + budgets:
        v = fit(X, y, prior, n) if n else prior.copy()
        if np.sum((v - w) ** 2) <= thr:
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


def run(body, mode, eps, seeds=range(100, 132)):
    tot, child, zero = [], [], []
    for seed in seeds:
        w, X, Y = world(seed, eps)
        r = np.random.default_rng(seed)
        mem, last, cost = {}, None, 0
        for i in order(mode, r):
            p = [j for j in P[i] if j in mem]
            if body == 'shuffled' and p:
                p = list(r.choice(list(mem), size=len(p), replace=False))
            if body in ('reuse', 'shuffled'):
                prior = sum((mem[j] for j in p), np.zeros(d)) / max(1, len(P[i]))
            elif body == 'implicit':
                prior = mem[last] if last is not None else np.zeros(d)
            else:
                prior = np.zeros(d)
            c, v = learn(w[i], X[i], Y[i], prior)
            mem[i], last, cost = v, i, cost + c
            if P[i]:
                child.append(c); zero.append(c == 0)
        tot.append(cost)
    return np.mean(tot), np.mean(child), np.mean(zero)


print('eps  body      A_total  C_total  C_child  C_child_zero_share')
for eps in (.12, .2, .3, .5):
    for body in ('scratch', 'implicit', 'reuse', 'shuffled'):
        a = run(body, 'A', eps)
        c = run(body, 'C', eps)
        print(f'{eps:<4} {body:<9} {a[0]:8.1f} {c[0]:8.1f} {c[1]:8.2f} {c[2]:8.2f}', flush=True)
