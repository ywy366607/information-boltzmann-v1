"""Exact support-safe recovery frontiers for the archived V21.2 kernel."""
from __future__ import annotations

import json
import runpy
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import prod
from pathlib import Path
from typing import Callable

import numpy as np

from .conditional_effects import Frame, Reading


Vector = tuple[Fraction, ...]
Space = tuple[Vector, ...]
State = tuple[tuple[tuple[int, Fraction], ...], ...]
Tree = tuple[str, tuple[tuple[int, "Tree"], ...]] | None
PathKey = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Witness:
    fee: int
    nodes: int
    tree: Tree


def _span(columns: Space) -> Space:
    """Canonical exact row-reduced basis for the span of column vectors."""
    rows: dict[int, Vector] = {}
    for column in columns:
        vector = list(column)
        for pivot, row in sorted(rows.items()):
            if vector[pivot]:
                vector = [x - vector[pivot] * y for x, y in zip(vector, row)]
        pivot = next((i for i, x in enumerate(vector) if x), None)
        if pivot is None:
            continue
        row = tuple(x / vector[pivot] for x in vector)
        for index, old in rows.items():
            if old[pivot]:
                rows[index] = tuple(x - old[pivot] * y for x, y in zip(old, row))
        rows[pivot] = row
    return tuple(row for _, row in sorted(rows.items()))


def _constant(joint: tuple[Vector, ...]) -> bool:
    posteriors = {tuple(x / sum(row) for x in row) for row in joint if any(row)}
    return len(posteriors) == 1


def _better(candidate: Witness, previous: Witness | None) -> bool:
    return previous is None or (candidate.nodes, candidate.fee) < (
        previous.nodes, previous.fee
    )


def _wire(tree: Tree) -> dict | str:
    if tree is None:
        return "stop"
    action, children = tree
    return {"action": action, "on": {str(mark): _wire(child) for mark, child in children}}


def _audit_world(world: str, module: dict, archived: dict) -> tuple[list[dict], dict | None]:
    actions, fees = module["A"], module["C"]
    kernel: Callable = module["kernel"]
    target: Callable = module["target"]
    initial: State = tuple(((state, Fraction(1)),) for state, _ in module["initial"](world))
    labels = sorted({target(state, "full") for row in initial for state, _ in row})
    n = len(initial)
    ones = (Fraction(1),) * n
    zero = Fraction(0)

    @lru_cache(maxsize=None)
    def steps(state: State, action: str) -> tuple[tuple[int, State], ...]:
        branches: dict[int, list[dict[int, Fraction]]] = {}
        for i, row in enumerate(state):
            for origin, mass in row:
                transitions = kernel(world, origin, action)
                if not transitions:
                    return ()
                for mark, probability, destination in transitions:
                    if not probability:
                        continue
                    if destination == 4:
                        return ()
                    branch = branches.setdefault(mark, [{} for _ in range(n)])
                    branch[i][destination] = (
                        branch[i].get(destination, zero) + mass * probability
                    )
        return tuple(
            (mark, tuple(tuple(sorted(row.items())) for row in branch))
            for mark, branch in sorted(branches.items())
        )

    @lru_cache(maxsize=None)
    def leaf(state: State) -> tuple[Vector, ...]:
        return tuple(
            tuple(
                sum((mass for destination, mass in row
                     if target(destination, "full") == label), zero)
                for label in labels
            )
            for row in state
        )

    @lru_cache(maxsize=None)
    def join(left: Space, right: Space) -> Space:
        if left == right:
            return left
        return _span(left + right)

    @lru_cache(maxsize=None)
    def programs(state: State, budget: int, predict_mass: bool) -> tuple[dict[Space, Witness], int]:
        joint = leaf(state)
        columns = () if not predict_mass and _constant(joint) else tuple(zip(*joint))
        result = {_span((ones, *columns)): Witness(0, 0, None)}
        count = 1
        for action in actions:
            fee = fees[action]
            if fee > budget:
                continue
            branches = steps(state, action)
            if not branches:
                continue
            continuations = [
                (mark, *programs(child, budget - fee, predict_mass))
                for mark, child in branches
            ]
            count += prod(subcount for _, _, subcount in continuations)
            # Each child contributes a row space. Equal partial unions have
            # exactly the same possible unions with later siblings.
            combined: dict[Space, Witness] = {(): Witness(fee, 1, (action, ()))}
            for mark, choices, _ in continuations:
                extended: dict[Space, Witness] = {}
                for space, partial in combined.items():
                    for child_space, child in choices.items():
                        union = join(space, child_space)
                        assert partial.tree is not None
                        candidate = Witness(
                            max(partial.fee, fee + child.fee),
                            partial.nodes + child.nodes,
                            (action, (*partial.tree[1], (mark, child.tree))),
                        )
                        if _better(candidate, extended.get(union)):
                            extended[union] = candidate
                combined = extended
            for space, candidate in combined.items():
                if _better(candidate, result.get(space)):
                    result[space] = candidate
        return result, count

    def leaves(tree: Tree, state: State, path: PathKey = ()) -> dict[PathKey, tuple[Vector, ...]]:
        if tree is None:
            return {path: leaf(state)}
        action, children = tree
        successors = dict(steps(state, action))
        return {
            key: matrix
            for mark, child in children
            for key, matrix in leaves(child, successors[mark], (*path, (action, mark))).items()
        }

    def check(witness: Witness, dimension: int, predict_mass: bool) -> tuple[Frame, dict, float]:
        terminal = leaves(witness.tree, initial)
        readings = {}
        for path, matrix in terminal.items():
            joint = np.asarray([(sum(row), *row) for row in matrix], dtype=object)
            readings[path] = Reading(joint, predict_mass=predict_mass)
        frame = Frame.compile(readings)
        if frame.basis.shape[1] - 1 != dimension:
            raise AssertionError((world, witness.tree, predict_mass, dimension, frame.basis.shape))
        error = 0.0
        priors = (np.ones(n), np.arange(1, n + 1), np.arange(n, 0, -1))
        for weights in priors:
            encoded = frame.encode(weights)
            for path, reading in readings.items():
                joint = weights @ reading.joint.astype(float)
                actual = frame.on_mark(encoded, path)
                error = max(error, float(np.max(np.abs(actual - joint[1:] / joint[0]))))
                if path not in frame.constants:
                    expected = joint / weights.sum()
                    error = max(error, float(np.max(np.abs(frame.forecast(encoded, path) - expected))))
        if error > 1e-10:
            raise AssertionError((world, witness.tree, predict_mass, error))
        return frame, readings, error

    def denied_forecast(frame: Frame, reading: dict, tree: Tree) -> dict | None:
        for path, request in reading.items():
            mass = request.joint[:, 0]
            low, high = int(np.argmin(mass)), int(np.argmax(mass))
            if path not in frame.constants or mass[low] == mass[high]:
                continue
            first = [Fraction(1, n)] * n
            second = first.copy()
            second[low] -= Fraction(1, 2 * n)
            second[high] += Fraction(1, 2 * n)
            left, right = (frame.encode(np.array(prior, dtype=float)) for prior in (first, second))
            np.testing.assert_array_equal(left, right)
            for state in (left, right):
                try:
                    frame.forecast(state, path)
                except ValueError as exc:
                    if str(exc) != "arrival-only branch has no certified forecast":
                        raise
                else:
                    raise AssertionError("arrival-only evidence exposed a pre-arrival forecast")
            return {
                "world": world,
                "tree": _wire(tree),
                "path": path,
                "prior": [[str(x) for x in prior] for prior in (first, second)],
                "event_mass": [str(sum(p * m for p, m in zip(prior, mass))) for prior in (first, second)],
                "posterior": frame.on_mark(left, path).tolist(),
            }
        return None

    frontier, counterexample = [], None
    for budget in range(4):
        entry: dict = {"budget": budget, "archived_robust_fee": archived[world, budget]}
        for name, predict_mass in (("arrival", False), ("prior", True)):
            families, count = programs(initial, budget, predict_mass)
            space, witness = min(
                families.items(), key=lambda item: (len(item[0]), item[1].nodes, item[1].fee)
            )
            dimensions = len(space) - 1
            frame, readings, error = check(witness, dimensions, predict_mass)
            entry[name] = {
                "dimensions": dimensions,
                "fee": witness.fee,
                "distinct_spaces": len(families),
                "tree": _wire(witness.tree),
                "max_numeric_error": error,
            }
            if "safe_trees" in entry and count != entry["safe_trees"]:
                raise AssertionError("both contracts must enumerate the same legal programs")
            entry["safe_trees"] = count
            if name == "arrival":
                recovered = next((v for v in range(budget + 1)
                                  if any(len(s) == 1 for s in programs(initial, v, False)[0])),
                                 None)
                if recovered != entry["archived_robust_fee"]:
                    raise AssertionError((world, budget, recovered, entry["archived_robust_fee"]))
                if dimensions == 0 and counterexample is None:
                    counterexample = denied_forecast(frame, readings, witness.tree)
        frontier.append(entry)
    return frontier, counterexample


def run_recovery(root: Path) -> dict:
    """Audit archived full-label recovery for worst-case fees 0 through 3."""
    archive = (
        root / "解压" / "V21.2" / "MengLi-V21.2-active-recovery-delta"
        / "research" / "v212_recovery"
    )
    module = runpy.run_path(str(archive / "recovery.py"))
    summary = json.loads((archive / "summary.json").read_text(encoding="utf-8"))
    archived = {
        (row["world"], row["wallet"] - row["reserve"]): row["robust"][0]
        for row in summary["frontier"] if row["target"] == "full"
    }
    worlds = {}
    counterexample = None
    for world in dict.fromkeys(world for world, _ in archived):
        worlds[world], example = _audit_world(world, module, archived)
        counterexample = counterexample or example
    if len(worlds) != 6 or counterexample is None:
        raise AssertionError("incomplete archived recovery audit")
    return {
        "worlds": worlds,
        "counterexample": counterexample,
        "checked_witnesses": sum(2 * len(points) for points in worlds.values()),
    }
