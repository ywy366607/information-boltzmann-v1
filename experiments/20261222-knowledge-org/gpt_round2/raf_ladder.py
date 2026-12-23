"""Measured catalysis networks of the three linear worlds, and their maximal RAF (experiment, expires 2027-01-31).

For every family j: cold cost c_j (from nothing). For every other family i (and every pair {i, k}):
cost of j when the body may use only i's cold-learned value (closure-first, same estimator as ladder.py
E3). i catalyses j when that cost is at most 0.9 * c_j. A pair is kept as an AND-catalyst only when
neither member alone qualifies. Readouts per world kind: catalytic out-degree (single catalysts;
counting AND members), share of families in the maximal RAF, compared with the E3 cost slope from
ladder_v2.txt.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ladder import N, d, learn, world          # noqa: E402
from raf import learning_network, max_raf, outdegree  # noqa: E402

MARGIN = .9


def network(kind, seed, eps=.3):
    w, X, Y = world(seed, eps, kind)
    cold = [learn(w[j], X[j], Y[j], np.zeros(d)) for j in range(N)]
    vals = [v for _, v in cold]
    cat, single = {}, {}
    for j in range(N):
        cj = cold[j][0]
        single[j] = [i for i in range(N) if i != j and
                     learn(w[j], X[j], Y[j], np.zeros(d), vals[i][:, None], span_first=True)[0] <= MARGIN * cj]
        pairs = []
        for i, k in combinations([x for x in range(N) if x != j and x not in single[j]], 2):
            B = np.stack([vals[i], vals[k]], 1)
            if learn(w[j], X[j], Y[j], np.zeros(d), B, span_first=True)[0] <= MARGIN * cj:
                pairs.append(frozenset([i, k]))
        cat[j] = [frozenset([i]) for i in single[j]] + pairs
    f1 = sum(len(v) for v in single.values()) / N
    raf = max_raf(learning_network(cat), {'experience'})
    return f1, outdegree(cat), len(raf) / N


if __name__ == '__main__':
    print('world    f_single  f_with_AND  RAF_share  (32 worlds, eps 0.3)')
    for kind in ('fulldim', 'parts', 'wholes'):
        rows = np.array([network(kind, s) for s in range(100, 132)])
        print(f'{kind:<8} {rows[:, 0].mean():8.2f} {rows[:, 1].mean():10.2f} {rows[:, 2].mean():10.2f}'
              f'   RAF>0 in {int((rows[:, 2] > 0).sum())}/32', flush=True)
