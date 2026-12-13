"""Compare the archived V and GOB solvers on the same public programs.

V21.4 keeps hidden mass joint. V21.9 sees only the public tree induced by
the V21.4 filter. GOB-13 runs the original, independently grouped dual.
No state, probability or fee in these checks is fed into a live body.
"""
from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import runpy

import numpy as np


def _reference(root: Path, version: str, file: str):
    paths = list((root / "解压" / version).glob(f"*/research/*/{file}.py"))
    if len(paths) != 1:
        raise ValueError(paths)
    return runpy.run_path(str(paths[0]))


def _unit(values):
    # Treat each binary64 as a dyadic. Place the rounding remainder on the
    # largest cell, preserving the support. This avoids any decimal rounding.
    exact = [F.from_float(float(x)) for x in values]
    correction = 1 - sum(exact)
    i = int(np.argmax(values))
    exact[i] += correction
    if min(exact) < 0 or exact[i] <= 0 or abs(correction) > F(1, 10**12):
        raise ArithmeticError("non-stochastic input")
    return exact, abs(correction)


def _kernel(m, body, ports):
    """Apply the V21.4 hidden-state contract to GOB C/D word pairs and z."""
    joint = body.models
    size = body.r
    pairs = [(g.C.word, g.D.word) for g in joint]
    group = {key: i for i, key in enumerate(dict.fromkeys(pairs))}
    states = list(range(len(joint)*size))
    q = [group[pairs[x//size]]*size + x % size for x in states]
    change = F(0)
    data = {}
    for a in ports:
        data[a] = []
        for x in states:
            i, j = divmod(x, size)
            row = joint[i].nodes[a].L[:, j].reshape(-1)
            p, delta = _unit(row)
            change = max(change, delta)
            data[a].append(tuple((k//size, w, i*size + k % size)
                                 for k, w in enumerate(p) if w))
    reduced = m["marked_quotient"](states, ports, lambda a: data[a].__getitem__, q.__getitem__)
    # Check the converse on full mass, not by a hidden-world policy.
    for a in ports:
        for mark in (0, 1):
            for x in states:
                pushed = m["push"](((x, F(1)),), data[a].__getitem__, mark)
                lhs = m["marginal"](pushed, q.__getitem__)
                rhs = m["push"](((q[x], F(1)),), reduced(a), mark)
                if lhs != rhs:
                    raise AssertionError((x, a, mark))
    return q, reduced, change


def compare(root: Path, ref, body, priors, ports) -> dict:
    m = _reference(root, "V21.4", "measure")
    c = _reference(root, "V21.9", "contract")
    q, kernel, correction = _kernel(m, body, ports)
    costs = {a: int(ref.COST[a]) for a in ports}
    reward = int(ref.REWARD)
    if any(costs[a] != ref.COST[a] for a in costs) or ref.REWARD != reward:
        raise ValueError("reference costs changed")
    terminal = {(a, y): tuple(sum(p for e, p, _ in kernel(a)(i) if e == y)
                               for i in range(max(q)+1)) for a in ports for y in (0, 1)}
    roots = []
    for i, b in enumerate(priors):
        prob, eps = _unit(b.ravel())
        correction = max(correction, eps)
        mu = m["marginal"](tuple(enumerate(prob)), q.__getitem__)
        target = i % 2
        # Public node IDs are paths of public marks, never hidden candidates.
        rows = [{"end": ((("stop", 0, 0), F(1), 0),)}]
        labels = [("done",)]

        def build(belief, depth):
            index = len(rows)
            row = {}
            rows.append(row)
            labels.append(("remaining", depth))
            for a in ports:
                z = sum(w * terminal[a, target][x] for x, w in belief)
                row["goal", a] = tuple(((y, reward * int(y == target) - costs[a], costs[a]),
                                        z if y == target else 1 - z, 0)
                                       for y in (0, 1) if (z if y == target else 1 - z))
                if depth:
                    branches = m["branches"](belief, kernel(a))
                    if dict((y, p) for y, p, _ in branches).get(target, 0) != z:
                        raise AssertionError("mark and posterior disagree")
                    row["probe", a] = tuple(((y, -costs[a], costs[a]), p, build(next_b, depth-1))
                                             for y, p, next_b in branches)
            return index

        root_id = build(mu, 2)
        partition, sizes = c["refine"](rows, labels)
        reduced, _ = c["quotient"](rows, labels, partition)
        full_v = c["dp"](rows, 3, F(1))[0][-1][root_id]
        quotient_v = c["dp"](reduced, 3, F(1))[0][-1][partition[root_id]]

        @lru_cache(None)
        def evaluate(node, tree):
            kind, a, *children = tree
            return sum(p * (mark[1] + (evaluate(j, children[mark[0]]) if kind == "probe" else 0))
                       for mark, p, j in rows[node][kind, a])

        cache = ref.EffectCache(64, "second")
        cache.start(body.models)
        programs = ref.trees(ports, target, 2)
        v = [evaluate(root_id, tree) for tree in programs]
        dual = [ref.tree_value(b, body.models, tree, cache)[0] for tree in programs]
        error = float(max(abs(float(x) - y) for x, y in zip(v, dual)))
        if (max(v) != full_v or full_v != quotient_v or error > 1e-10
                or v[int(np.argmax(dual))] != full_v):
            raise AssertionError("archived optimal public policies disagree")
        roots.append(dict(programs=len(programs), nodes=len(rows), partitions=sizes,
                          value=float(full_v), max_dual_error=error))
    return dict(public_roots=roots, hidden_entries=len(q), quotient_entries=max(q)+1,
                basis_mark_checks=len(q)*2*len(ports), largest_dyadic_adjustment=float(correction),
                checked_programs=sum(r["programs"] for r in roots),
                optimal_choices_verified=len(roots), max_dual_error=max(r["max_dual_error"] for r in roots))
