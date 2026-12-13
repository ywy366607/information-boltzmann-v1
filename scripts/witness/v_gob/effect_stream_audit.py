"""Replay fixed GOB-13 lives in a positive, closed predictive quotient."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

import numpy as np

from .conditional_effects import refine


_TOL = 1e-10


class _Kernels:
    def __init__(self, matrices: list[np.ndarray], costs: np.ndarray, reward: float):
        # Axes are action, public mark, word class, source, successor.
        self.marked = np.stack(matrices).transpose(1, 2, 0, 3, 4)
        self.marginal = self.marked.sum(axis=1)
        if self.marked.min() < 0 or np.max(abs(self.marginal.sum(axis=-1) - 1)) > _TOL:
            raise ValueError("invalid marked kernel")
        self.costs = costs[:len(self.marked)]
        self.reward = reward
        self.goal = reward * self.marked.sum(axis=-1) - self.costs[:, None, None, None]

    def forecast(self, b: np.ndarray, action: int) -> np.ndarray:
        return np.einsum("gi,egij->e", b, self.marked[action])

    def advance(self, b: np.ndarray, action: int, mark: int | None) -> np.ndarray:
        kernel = self.marginal[action] if mark is None else self.marked[action, mark]
        mass = np.einsum("gi,gij->gj", b, kernel)
        support = mass.sum()
        if not np.isfinite(support) or support <= 0:
            raise ValueError("receipt outside the support of the active quotient")
        return mass / support

    def plan(self, b: np.ndarray, target: int, budget: float) -> tuple:
        leaf = self.goal[:, target]
        direct = np.einsum("gi,agi->a", b, leaf)
        actions = range(len(direct))
        values = {(None, a, a): direct[a] for a in actions}
        action = int(direct.argmax())
        best = (None, action, action)
        value = float(direct[action])
        for probe, cost in enumerate(self.costs):
            if cost > budget:
                continue
            branch = np.einsum("gi,egij->egj", b, self.marked[probe])
            scores = np.einsum("egi,agi->ea", branch, leaf)
            outcomes = scores.argmax(axis=1)
            pair = scores[0, :, None] + scores[1, None, :] - cost
            values.update({(probe, a, c): pair[a, c] for a in actions for c in actions})
            candidate = float(pair[tuple(outcomes)])
            if candidate > value + 1e-12:
                best = (probe, int(outcomes[0]), int(outcomes[1]))
                value = candidate
        return best, values

    def verify_intervals(self, values: dict, certificate: dict, program: list) -> float:
        programs = [tuple(p) for p in certificate["programs"]]
        assert list(values) == programs
        prefix = np.array(certificate["scores"])
        rest = certificate["remaining"]
        lo = np.array([-max(self.costs[a], self.costs[c]) - (0 if p is None else self.costs[p])
                       for p, a, c in programs])
        hi = np.array([self.reward - min(self.costs[a], self.costs[c]) - (0 if p is None else self.costs[p])
                       for p, a, c in programs])
        exact = np.array(list(values.values()))
        lower, upper = prefix + rest * lo, prefix + rest * hi
        assert np.all(exact >= lower - _TOL) and np.all(exact <= upper + _TOL)
        chosen = programs.index(tuple(program[1:]))
        assert abs(program[0] - lower[chosen]) < _TOL
        assert float(exact.max() - exact[chosen]) <= _TOL
        return float(exact[chosen] - lower[chosen])


def _compile(ref, seed: int) -> tuple[_Kernels, _Kernels, np.ndarray, np.ndarray]:
    base = ref.load(seed)
    initial = [np.stack([*base, ref.compose(base, c)]) for c in ref.CWORDS]
    labels = []
    lifted = []
    for c, prefix in zip(ref.CWORDS, initial):
        for closure in ref.CLOSURES:
            words = c, closure.apply(c)
            candidate = np.concatenate((prefix, ref.compose(base, words[1])[None]))
            labels.append(words)
            lifted.append(candidate)
    # This contract ends at fixed marked continuations. Open edits supply
    # additional successor columns to the same refinement operation.
    columns = refine(labels, np.stack(lifted))
    closed = [lifted[columns.index(group)] for group in range(max(columns) + 1)]
    birth = np.zeros((len(initial), len(closed)))
    np.add.at(birth, (np.repeat(np.arange(len(initial)), len(ref.CLOSURES)), np.array(columns)),
              1 / len(ref.CLOSURES))
    np.testing.assert_allclose(birth.sum(axis=1), 1, rtol=0, atol=_TOL)
    for c, prefix in enumerate(initial):
        for group in np.flatnonzero(birth[c]):
            np.testing.assert_array_equal(closed[group][:len(prefix)], prefix)
    return (_Kernels(initial, ref.COST, ref.REWARD), _Kernels(closed, ref.COST, ref.REWARD),
            birth, np.array(columns))


@dataclass
class _Issue:
    kernels: _Kernels
    action: int
    mark: int | None = None

    def advance(self, b: np.ndarray) -> np.ndarray:
        return self.kernels.advance(b, self.action, self.mark)


@dataclass(frozen=True)
class _Birth:
    weights: np.ndarray

    def advance(self, b: np.ndarray) -> np.ndarray:
        return self.weights.T @ b


class _Timeline:
    def __init__(self, initial: _Kernels):
        self.kernels = initial
        shape = initial.marked.shape[2:4]
        self.base = np.full(shape, 1 / np.prod(shape))
        self.b = self.base
        self.rows = deque()
        self.pending: dict[int, _Issue] = {}
        self.issued = self.cross_birth = self.peak_rows = 0

    def issue(self, slot: int, action: int) -> np.ndarray:
        if slot != self.issued:
            raise AssertionError("nonsequential issue identity")
        prediction = self.kernels.forecast(self.b, action)
        row = _Issue(self.kernels, action)
        self.pending[slot] = row
        self.rows.append(row)
        self.b = row.advance(self.b)
        self.issued += 1
        self.peak_rows = max(self.peak_rows, len(self.rows))
        return prediction

    def birth(self, kernels: _Kernels, weights: np.ndarray) -> None:
        row = _Birth(weights)
        self.b = row.advance(self.b)
        self.kernels = kernels
        if self.rows:
            self.rows.append(row)
            self.peak_rows = max(self.peak_rows, len(self.rows))
        else:
            self.base = self.b

    def settle(self, slot: int, mark: int) -> None:
        row = self.pending.pop(slot)
        self.cross_birth += int(row.kernels is not self.kernels)
        row.mark = mark
        while self.rows:
            front = self.rows[0]
            if isinstance(front, _Issue) and front.mark is None:
                break
            self.base = self.rows.popleft().advance(self.base)
        self.b = self.base
        for front in self.rows:
            self.b = front.advance(self.b)


def _run_trace(trace: dict, compiled: tuple) -> dict:
    initial, closed, birth, columns = compiled
    timeline = _Timeline(initial)
    horizon = trace["T"]
    budget = 60.0
    max_prediction_error = max_value_shortfall = 0.0
    plans = probes = intervals = 0
    assert len(trace["rows"]) == horizon
    for t, row in enumerate(trace["rows"]):
        assert row["t"] == t and row["proposal"] is None
        for slot, mark in row["settled"]:
            timeline.settle(slot, mark)
        if t == horizon // 6:
            timeline.birth(closed, birth)
        program = row["program"]
        assert (program is not None) == (t >= 2 * horizon // 3)
        expected = None
        if program is not None:
            choice, values = closed.plan(timeline.b, row["target"], budget)
            assert choice == tuple(program[1:]), (t, choice, program)
            shortfall = closed.verify_intervals(values, row["plan_certificate"], program)
            max_value_shortfall = max(max_value_shortfall, shortfall)
            plans += 1
            intervals += len(values)
            probe, result0, result1 = choice
            expected = result0 if probe is None else probe
            assert len(row["events"]) == 1 + int(probe is not None)
            if probe is not None:
                budget -= closed.costs[probe]
                probes += 1
        for i, event in enumerate(row["events"]):
            if expected is not None:
                assert expected == event["a"]
                assert event["immediate"] == (i == 0 and len(row["events"]) == 2)
            prediction = timeline.issue(event["slot"], event["a"])
            error = float(np.max(abs(prediction - event["p"])))
            assert error < _TOL, (t, event["slot"], error)
            max_prediction_error = max(max_prediction_error, error)
            if event["immediate"]:
                mark = event["e"]
                timeline.settle(event["slot"], mark)
                if program is not None:
                    expected = (result0, result1)[mark]
    for slot, mark in trace["tail"]:
        timeline.settle(slot, mark)
    assert timeline.issued == trace["commits"] and not timeline.pending and not timeline.rows
    expected = np.zeros_like(timeline.b)
    np.add.at(expected, columns, trace["final"])
    final_error = float(np.max(abs(timeline.b - expected)))
    assert final_error < _TOL
    return dict(world=trace["world"], seed=trace["seed"], predictions=timeline.issued,
                public_choices=plans, immediate_probes=probes, cross_birth_receipts=timeline.cross_birth,
                public_program_intervals=intervals,
                peak_timeline_rows=timeline.peak_rows, max_prediction_error=max_prediction_error,
                final_joint_error=final_error, max_plan_value_above_archive_lower=max_value_shortfall)


def run_streams(folder: Path, ref) -> dict:
    """Use fixed linked histories and verify forecasts, public plans, and late settlement."""
    if not __debug__:
        raise RuntimeError("audit requires enabled assertions")
    banks = {seed: _compile(ref, seed) for seed in (11, 22, 33)}
    before, after, birth, columns = banks[11]
    assert before.marked.shape[2:4] == (8, 8) and after.marked.shape[2:4] == (46, 8)
    traces = []
    for world in ref.WORLDS:
        with gzip.open(folder / f"{world}_second64.json.gz", "rt", encoding="utf8") as stream:
            linked = [x for x in json.load(stream) if x["mode"] == "linked"]
        assert len(linked) == 6
        traces.extend(_run_trace(x, banks[x["train"]]) for x in linked)
    assert len(traces) == 24
    assert sum(row["cross_birth_receipts"] for row in traces) > 0
    total = ("predictions", "public_choices", "immediate_probes", "cross_birth_receipts",
             "public_program_intervals")
    peaks = ("peak_timeline_rows", "max_prediction_error", "final_joint_error",
             "max_plan_value_above_archive_lower")
    return dict(streams=len(traces), states_before=list(before.marked.shape[2:4]),
                states_after=list(after.marked.shape[2:4]), archive_word_pairs=len(columns),
                birth_nonzero=int(np.count_nonzero(birth)),
                **{key: sum(row[key] for row in traces) for key in total},
                **{key: max(row[key] for row in traces) for key in peaks}, traces=traces)
