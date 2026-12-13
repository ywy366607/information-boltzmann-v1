"""Exact covers of the public programs in GOB-13's archived tree witness."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .audit import archive_imports
from .effect_crosswalk import _kernel, _reference, _unit


_PORTS = (2, 3)
_SEEDS = (11, 22, 33)


def _values(measure, kernel, terminal, belief, target, programs, costs, reward):
    """Build the public receipt tree with the original exact V21.4 filter."""
    rows = []

    def build(mu, depth):
        i = len(rows)
        rows.append(None)
        goals = {}
        probes = {}
        for action in _PORTS:
            if depth:
                results = measure["branches"](mu, kernel(action))
                goals[action] = reward * sum(p for mark, p, _ in results if mark == target) - costs[action]
                probes[action] = tuple((mark, p, build(child, depth - 1))
                                       for mark, p, child in results)
            else:
                p = sum(w * terminal[action, target][x] for x, w in mu)
                goals[action] = reward * p - costs[action]
        rows[i] = goals, probes
        return i

    start = build(belief, 2)

    @lru_cache(None)
    def evaluate(i, tree):
        kind, action, *children = tree
        goals, probes = rows[i]
        if kind == "goal":
            assert children == [target]
            return goals[action]
        return sum(p * evaluate(j, children[mark]) for mark, p, j in probes[action]) - costs[action]

    return [evaluate(start, program) for program in programs]


def _table(root, ref, archived):
    measure = _reference(root, "V21.4", "measure")
    rng = np.random.default_rng(741)
    programs = {target: ref.trees(_PORTS, target, 2) for target in (0, 1)}
    tables = {target: [] for target in programs}
    disclosure = []
    costs = {action: Fraction(float(ref.COST[action])) for action in _PORTS}
    reward = Fraction(float(ref.REWARD))
    correction = Fraction(0)
    for seed in _SEEDS:
        body = ref.ReopenBody(ref.load(seed), "linked")
        body.birth_closure()
        models = np.array([model.Q for model in body.models])
        q, kernel, change = _kernel(measure, body, _PORTS)
        correction = max(correction, change)
        terminal = {(a, y): tuple(sum(p for e, p, _ in kernel(a)(i) if e == y)
                                 for i in range(max(q) + 1))
                    for a in _PORTS for y in (0, 1)}
        for index in range(4):
            target = index % 2
            prior = ref.norm(rng.random(body.b.shape))
            masses, change = _unit(prior.ravel())
            correction = max(correction, change)
            belief = measure["marginal"](tuple(enumerate(masses)), q.__getitem__)
            expected = _values(measure, kernel, terminal, belief, target, programs[target], costs, reward)
            actual = [ref.forward(prior, models, tree) for tree in programs[target]]
            historical = archived[seed, index]
            error = max(abs(float(a) - b) for a, b in zip(expected, actual))
            if (error > 1e-10 or abs(max(actual) - historical["best"]) > 1e-10
                    or historical["programs"] != len(expected)):
                raise AssertionError("public program values differ from the archived witness")
            best = max(expected)
            tables[target].append(dict(seed=seed, prior_index=index, best=best,
                                       regrets=[best - v for v in expected],
                                       floats=[float(v) for v in actual], error=float(error)))
            # Hold the same public prior fixed. Reuse the archive's other
            # target to test a later disclosure, with no new world or data.
            other = 1 - target
            extra = _values(measure, kernel, terminal, belief, other, programs[other], costs, reward)
            mirror = [ref.forward(prior, models, tree) for tree in programs[other]]
            delta = max(abs(float(a) - b) for a, b in zip(extra, mirror))
            if delta > 1e-10:
                raise AssertionError("mismatched alternate-target values")
            by_target = {target: expected, other: extra}
            choices = []
            for y in range(2):
                scores = by_target[y]
                optimum = max(scores)
                winning = [j for j, v in enumerate(scores) if v == optimum]
                choices.append(winning)
            disclosure.append(dict(seed=seed, prior_index=index, historical_target=target,
                                   optimal_sets=choices, extra_error=float(delta),
                                   goal_C_value=[str(by_target[y][0]) for y in range(2)]))
    return programs, tables, correction, disclosure


def _disclosure(rows, programs):
    """Select a code before the goal. Each code must serve both possible goals."""
    target_masks = []
    full = (1 << len(rows)) - 1
    for y in (0, 1):
        by_program = {}
        for i, row in enumerate(rows):
            for j in row["optimal_sets"][y]:
                by_program[j] = by_program.get(j, 0) | (1 << i)
        target_masks.append(by_program)

    def solve(masks):
        best = {0: []}
        for program, mask in masks.items():
            for m, path in list(best.items()):
                if (m | mask) not in best or len(path) + 1 < len(best[m | mask]):
                    best[m | mask] = path + [program]
        return [{"index": j, "mask": masks[j]} for j in best[full]]

    late = {(i, j): a & b for i, a in target_masks[0].items()
            for j, b in target_masks[1].items() if a & b}
    return dict(
        scope="The archived priors, each evaluated under both existing goals. "
              "The goal is public at execution. Only its timing at encoding varies.",
        original_rows=len(rows), additional_values=len(rows) * len(programs[0]),
        per_known_goal=[solve(ms) for ms in target_masks], goal_revealed_after_cut=solve(late),
        distinct_goal_C_readings=[len({r["goal_C_value"][y] for r in rows}) for y in (0, 1)],
        used={y: {j: programs[y][j] for j in ms} for y, ms in enumerate(target_masks)},
        entries=rows, max_extra_error=max(r["extra_error"] for r in rows))


def _cover_at(regrets, threshold):
    full = (1 << len(regrets)) - 1
    candidates = {}
    for j, column in enumerate(zip(*regrets)):
        support = sum(1 << i for i, loss in enumerate(column) if loss <= threshold)
        if support:
            candidates.setdefault(support, j)
    best = {0: ()}
    for support, program in candidates.items():
        for mask, cover in tuple(best.items()):
            result = mask | support
            path = (*cover, program)
            current = best.get(result)
            if current is None or (len(path), path) < (len(current), current):
                best[result] = path
    return best.get(full)


def _frontier(regrets, programs):
    thresholds = sorted({e for row in regrets for e in row})
    cover_at = lru_cache(None)(lambda i: _cover_at(regrets, thresholds[i]))
    out = []
    for limit in range(1, len(regrets) + 1):
        lo, hi = 0, len(thresholds) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            cover = cover_at(mid)
            if cover is not None and len(cover) <= limit:
                hi = mid
            else:
                lo = mid + 1
        cover = cover_at(lo)
        assert cover and len(cover) <= limit
        if lo:
            previous = cover_at(lo - 1)
            assert previous is None or len(previous) > limit
        assignment = [min(cover, key=lambda j: (row[j], j)) for row in regrets]
        achieved = max(row[j] for row, j in zip(regrets, assignment))
        assert achieved == thresholds[lo]
        out.append(dict(program_budget=limit, programs_used=len(cover), epsilon=str(achieved),
                        epsilon_float=float(achieved), program_indices=list(cover),
                        programs=[programs[j] for j in cover], assignment=assignment,
                        assignment_regrets=[str(row[j]) for row, j in zip(regrets, assignment)]))
    return out


def _pairwise_gap(regrets, programs):
    """Find a threshold where every pair can share a program but the triple cannot."""
    def common(rows):
        return min((max(column), j) for j, column in enumerate(zip(*(regrets[i] for i in rows))))

    pairs = {pair: common(pair) for pair in combinations(range(len(regrets)), 2)}
    gaps = []
    for triple in combinations(range(len(regrets)), 3):
        pair_programs = {pair: pairs[pair] for pair in combinations(triple, 2)}
        threshold = max(loss for loss, _ in pair_programs.values())
        all_loss, all_program = common(triple)
        if threshold < all_loss:
            gaps.append((all_loss - threshold, triple, threshold, all_loss, all_program, pair_programs))
    if not gaps:
        return dict(count=0)
    _, triple, threshold, all_loss, all_program, pair_programs = max(gaps, key=lambda x: x[0])
    return dict(count=len(gaps), entrance_indices=list(triple), pairwise_threshold=str(threshold),
                triple_threshold=str(all_loss), best_triple_program=programs[all_program],
                pair_witnesses=[dict(entrance_indices=list(pair), program=programs[j], regret=str(loss))
                                for pair, (loss, j) in pair_programs.items()])


def run_program_cover(root: Path, *, include_table: bool = False) -> dict:
    """Evaluate both GOB-13 targets separately on their six archived entrances.

    The encoding selects a public program once at entry. Subsequent branches use
    only its public receipts. Each exact table treats the reference's binary64
    kernels and priors as dyadics, with the V/GOB crosswalk's stochastic repair.
    """
    folder = root / "合卷/GOB-13-dual-effect-confluence"
    archive = json.loads((folder / "tree_witness.json").read_text(encoding="utf8"))
    archived = {(x["seed"], x["i"]): x for x in archive["rows"]}
    with archive_imports(folder, folder / "inherited"):
        ref = import_module("tree_witness")
        programs, tables, correction, disclosure = _table(root, ref, archived)
    results = []
    for target, rows in tables.items():
        regrets = [row["regrets"] for row in rows]
        assert len(rows) == 6 and len(programs[target]) == 202
        result = dict(target=target, entrance_count=len(rows), program_count=len(programs[target]),
                      entrances=[dict(seed=row["seed"], prior_index=row["prior_index"],
                                      optimal_value=str(row["best"]), optimal_value_float=float(row["best"]))
                                 for row in rows],
                      max_value_error=max(row["error"] for row in rows),
                      minimax=_frontier(regrets, programs[target]),
                      pairwise_without_common=_pairwise_gap(regrets, programs[target]))
        if include_table:
            result.update(programs=programs[target], floats=[row["floats"] for row in rows],
                          exact_regrets=[[str(v) for v in row] for row in regrets])
        results.append(result)
    assert sum(row["entrance_count"] * row["program_count"] for row in results) == archive["programs"]
    return dict(targets=results, disclosure=_disclosure(disclosure, programs),
                largest_dyadic_adjustment=float(correction),
                largest_dyadic_adjustment_exact=str(correction),
                max_value_error=max(row["max_value_error"] for row in results))
