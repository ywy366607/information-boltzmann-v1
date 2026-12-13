"""Audit the ordered edit contracts in archived GOB-13 shadow trials."""

from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import dataclass, replace
from fractions import Fraction
import gzip
import json
from pathlib import Path
from runpy import run_path

import numpy as np

from .conditional_effects import refine


@dataclass(frozen=True)
class _Pullback:
    table: np.ndarray
    signatures: tuple


class _HistoricalContract:
    def __init__(self, source: dict):
        self.signature, self.canon = source["signature"], source["canon"]
        self.reads = self.rows = self.checks = 0

    def pull(self, blocks: np.ndarray, successor: tuple[int, ...]) -> _Pullback:
        """Group raw edit rows independently by V21.9's sparse signature sum."""
        total, n, m = blocks.shape
        if len(successor) != total * m:
            raise ValueError("successor does not match edit")
        table = np.zeros((total * n, max(successor) + 1))
        signatures = []
        for c, block in enumerate(blocks):
            for j in range(m):
                table[c * n:(c + 1) * n, successor[c * m + j]] += block[:, j]
            for i, row in enumerate(block):
                # Adapt only the signature's grouping and exact mass sum. The
                # outer key and empty mark are placeholders for a structural
                # row. Rectangular selection is neither a public action nor an
                # observed mark, and never enters contract.validate.
                edges = [((), Fraction(float(row[j])), c * m + j) for j in np.flatnonzero(row)]
                grouped = self.signature({None: edges}, successor)[0][1]
                expected = table[c * n + i]
                assert len(grouped) == np.count_nonzero(expected)
                assert all(abs(float(mass) - expected[j]) < 1e-15 for _, mass, j in grouped)
                signatures.append(grouped)
        self.reads += 1
        self.rows += len(table)
        return _Pullback(table, tuple(signatures))

    def refine(self, labels: tuple, *readings: _Pullback) -> tuple[int, ...]:
        current = refine(labels, *(r.table for r in readings))
        historical = self.canon((label, tuple(r.signatures[i] for r in readings))
                                for i, label in enumerate(labels))
        assert current == historical, "V21.9 and direct transport separate different fibres"
        self.checks += 1
        return current


@dataclass(frozen=True)
class _Trial:
    start: int
    adopt: bool
    before: tuple
    union: tuple
    candidate: tuple
    expand: np.ndarray
    shared: np.ndarray
    select_parent: np.ndarray
    select_shadow: np.ndarray


def _expected_trial(linked: tuple, old: tuple, new: tuple, archived: dict, rho: float) -> _Trial:
    """Independent small matrices for cross-checking the captured archive edits."""
    l, n, k = len(linked[0]), len(linked[0]) + len(old), len(new)
    m = n + k
    expand = np.zeros((n, l + k))
    shared = np.zeros((n, m))
    for j in range(n):
        if j < l:
            expand[j, j] = 1 - rho
        expand[j, l:] = (rho if j < l else 1) / k
        shared[j, j] = 1 - rho / 2 if j < l else .5
        shared[j, n:] = (rho / 2 if j < l else .5) / k

    # SharedFork treats these coefficients as a conditional reading, independent
    # of the likelihood of the archived receipts. Lifecycle keeps the same read.
    wp = np.array([1 / (1 - rho / 2)] * l + [2.] * len(old))
    ws = np.array([(1 - rho) / (1 - rho / 2)] * l + [2.] * k)
    parent, shadow = np.zeros((m, n)), np.zeros((m, l + k))
    parent[np.arange(n), np.arange(n)] = wp / wp.max()
    shadow[[*range(l), *range(n, m)], np.arange(l + k)] = ws / ws.max()

    def words(first, second=()):
        return tuple((i, d) for i, base in enumerate(linked) for d in base + first + second)

    adopt = archived["gain"] > 2. and archived["D"] >= 4
    assert adopt == archived["accept"]
    return _Trial(archived["start"], adopt, words(old), words(old, new), words(new),
                  expand, shared, parent, shadow)


def _capture_type(ref):
    class _CapturingBody(ref.ReopenBody):
        def advance(self, b, row):
            if isinstance(row, ref.BlockEdit):
                self.captured = row
            return super().advance(b, row)

    return _CapturingBody


def _archived_trial(ref, body, archived: dict, expected: _Trial, aliases: dict):
    c_index = {word: i for i, word in enumerate(ref.CWORDS)}
    proposal = archived["proposal"]
    candidate = body.fork()
    nodes = [candidate.arena.get(tuple(proposal["word"]))]
    if proposal["scratch"] is not None:
        kernel = ref.frozen(np.asarray(proposal["scratch"], dtype=np.float64))
        mass = kernel.sum(0)
        mass.flags.writeable = False
        nodes.append(ref.Node(("scratch", candidate.version), kernel, mass))
    candidate.expand(nodes)
    expand = candidate.captured
    life = ref.Lifecycle(body, candidate)
    shared = life.g.captured

    def select(branch):
        trial = copy(life)
        trial.g = life.g.fork()
        chosen = trial.select(branch)
        return chosen, chosen.captured

    parent, read_parent = select(0)
    shadow, read_shadow = select(1)

    def labels(models):
        out = []
        for model in models:
            d = model.D.word
            if d[0] == "scratch":
                kernel = model.D.L.tobytes()
                d = aliases.get(kernel, kernel)
            out.append((c_index[model.C.word], d))
        return tuple(out)

    archive = dict(expand=(expand, expected.before, expected.candidate),
                   shared=(shared, expected.before, expected.union),
                   select_parent=(read_parent, expected.union, expected.before),
                   select_shadow=(read_shadow, expected.union, expected.candidate))
    matrices = {}
    for name, (edit, before, after) in archive.items():
        assert labels(edit.before) == before and labels(edit.after) == after
        independent = np.broadcast_to(getattr(expected, name), edit.T.shape)
        np.testing.assert_array_equal(edit.T, independent)
        matrices[name] = edit.T
    return replace(expected, **matrices), shadow if expected.adopt else parent


def _describe(key: tuple, cwords: tuple) -> dict:
    i, d = key
    return dict(c=list(cwords[i]), d=list(d) if isinstance(d, tuple) else "fitted_kernel")


def _measure(labels: tuple, readings: tuple[_Pullback, ...], contract: _HistoricalContract
             ) -> tuple[int, int, tuple | None]:
    old, new = contract.canon(labels), contract.refine(labels, *readings)
    groups = {}
    for i, (before, after) in enumerate(zip(old, new)):
        groups.setdefault(before, {}).setdefault(after, i)
    splits = sum(len(v) > 1 for v in groups.values())
    extra = len(set(new)) - len(groups)
    witness = None
    if splits:
        pair = next(v for v in groups.values() if len(v) > 1)
        first, second = list(pair.values())[:2]
        output = next(i for i, reading in enumerate(readings)
                      if not np.array_equal(reading.table[first], reading.table[second]))
        table = readings[output].table
        column = int(np.argmax(abs(table[first] - table[second])))
        witness = first, second, output, column, table[first, column], table[second, column]
    return splits, extra, witness


def _record(store: dict, name: str, labels: tuple, readings: tuple, targets: tuple,
            trace: dict, trial: _Trial, cwords: tuple, contract: _HistoricalContract) -> None:
    stats = store.setdefault(name, dict(edits=0, failed=0, split_fibres=0, extra_classes=0))
    stats["edits"] += 1
    splits, extra, witness = _measure(labels, readings, contract)
    if witness is None:
        return
    stats["failed"] += 1
    stats["split_fibres"] += splits
    stats["extra_classes"] += extra
    if "first_witness" not in stats:
        a, b, output, column, x, y = witness
        target = targets[output]
        stats["first_witness"] = dict(
            world=trace["world"], seed=trace["seed"], start=trial.start,
            pair=_describe(labels[a], cwords), slots=[a, b],
            local_slots=[a % (len(labels) // len(cwords)), b % (len(labels) // len(cwords))],
            target=_describe(tuple(dict.fromkeys(target))[column], cwords),
            choice_index=output, transported_mass=[float(x), float(y)],
        )


def _audit_trace(trace: dict, linked: tuple, aliases: dict, ref, body, stats: dict,
                 contract: _HistoricalContract) -> dict:
    trials = []
    old = ()
    for archived in trace["trials"]:
        proposal = archived["proposal"]
        new = (tuple(proposal["word"]),)
        if proposal["scratch"] is not None:
            kernel = np.asarray(proposal["scratch"], dtype=np.float64).tobytes()
            new += (aliases.get(kernel, kernel),)
        expected = _expected_trial(linked, old, new, archived, ref.RHO)
        trial, body = _archived_trial(ref, body, archived, expected, aliases)
        parent, shadow = contract.canon(trial.before), contract.canon(trial.candidate)
        f = contract.pull(trial.shared, contract.canon(trial.union))
        e = contract.pull(trial.expand, shadow)
        p = contract.pull(trial.select_parent, parent)
        s = contract.pull(trial.select_shadow, shadow)
        args = trace, trial, ref.CWORDS, contract
        _record(stats, "candidate_expand", trial.before, (e,), (trial.candidate,), *args)
        _record(stats, "shared_fork", trial.before, (f,), (trial.union,), *args)
        _record(stats, "read_parent", trial.union, (p,), (trial.before,), *args)
        _record(stats, "read_shadow", trial.union, (s,), (trial.candidate,), *args)
        _record(stats, "two_public_futures", trial.union, (p, s),
                (trial.before, trial.candidate), *args)
        if trial.adopt:
            _record(stats, "selected_shadow", trial.union, (s,), (trial.candidate,), *args)
            old = new
        else:
            _record(stats, "selected_parent", trial.union, (p,), (trial.before,), *args)
        trials.append(trial)

    # Carry the next trial's retained distinctions backwards on the actual
    # branch, while protecting both declared reads at every historical fork.
    needed = None
    extra = Counter()
    peak = 0
    for trial in reversed(trials):
        parent = needed if needed is not None and not trial.adopt else contract.canon(trial.before)
        shadow = needed if needed is not None and trial.adopt else contract.canon(trial.candidate)
        p = contract.pull(trial.select_parent, parent)
        s = contract.pull(trial.select_shadow, shadow)
        fork = contract.refine(trial.union, p, s)
        f = contract.pull(trial.shared, fork)
        e = contract.pull(trial.expand, shadow)
        needed = contract.refine(trial.before, f, e)
        # This is a positive state quotient: each refined row selects the same
        # transport, and its marked kernels are still determined by its word pair.
        assert contract.refine(fork, p, s) == fork and contract.refine(needed, f, e) == needed
        extra["before"] += len(set(needed)) - len(set(trial.before))
        extra["fork"] += len(set(fork)) - len(set(trial.union))
        peak = max(peak, len(set(fork)))
    return dict(trials=len(trials), accepts=sum(t.adopt for t in trials),
                archived_gob_matrices=4 * len(trials),
                added_classes_before=extra["before"], added_classes_at_forks=extra["fork"],
                peak_refined_fork_classes=peak)


def run_edits(folder: Path, ref) -> dict:
    """Test factorization of the archived edits without running a life stream."""
    linked = tuple(tuple(f.apply(c) for f in ref.CLOSURES) for c in ref.CWORDS)
    aliases = {}
    birth_bodies = {}
    body_type = _capture_type(ref)
    for seed in (11, 22, 33):
        base = ref.load(seed)
        aliases[seed] = {ref.compose(base, w).tobytes(): w for w in ref.WORDS_OPEN}
        body = body_type(base, "linked")
        body.birth_closure()
        birth_bodies[seed] = body
    modes = ("shadow_word", "shadow_both")
    contract_path = (folder.parents[1] / "解压/V21.9/MengLi-V21.9-theory-closure-delta"
                     / "research/v219_closure/contract.py")
    original_contract = run_path(str(contract_path))
    contracts = {mode: _HistoricalContract(original_contract) for mode in modes}
    tests = {mode: {} for mode in modes}
    traces = {mode: [] for mode in modes}
    for world in ref.WORLDS:
        with gzip.open(folder / f"{world}_second64.json.gz", "rt", encoding="utf8") as stream:
            for trace in json.load(stream):
                mode = trace["mode"]
                if mode in tests:
                    seed = trace["train"]
                    body = birth_bodies[seed].fork()
                    traces[mode].append(_audit_trace(trace, linked, aliases[trace["train"]],
                                                      ref, body, tests[mode], contracts[mode]))
    out = {}
    for mode, records in traces.items():
        assert len(records) == 24 and sum(row["trials"] for row in records) == 96
        fields = ("trials", "accepts", "added_classes_before", "added_classes_at_forks",
                  "archived_gob_matrices")
        contract = contracts[mode]
        out[mode] = dict(streams=len(records), **{key: sum(row[key] for row in records)
                                                 for key in fields}, operations=tests[mode],
                         v21_signature_reads=contract.reads, v21_signature_rows=contract.rows,
                         v21_equivalence_checks=contract.checks,
                         peak_refined_fork_classes=max(row["peak_refined_fork_classes"] for row in records))
    return out
