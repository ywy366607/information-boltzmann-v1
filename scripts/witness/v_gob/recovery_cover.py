"""Exact single-program support covers for the six archived V21.2 worlds."""
from __future__ import annotations

import json
import runpy
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path


Tree = int | tuple[str, tuple[tuple[int, "Tree"], ...]]
Transitions = dict[int, int]
HORIZON = 4


def _wire(tree: Tree) -> dict:
    if isinstance(tree, int):
        return {"stop": tree}
    action, followers = tree
    return {"action": action, "on": {str(mark): _wire(child) for mark, child in followers}}


def _bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _maximal(candidates: dict[int, Tree]) -> dict[int, Tree]:
    kept: dict[int, Tree] = {}
    for mask in sorted(candidates, key=lambda x: (-x.bit_count(), x)):
        if not any(mask & parent == mask for parent in kept):
            kept[mask] = candidates[mask]
    return dict(sorted(kept.items()))


def _cover(full: int, masks: tuple[int, ...]) -> dict | None:
    @lru_cache(maxsize=None)
    def solve(needed: int) -> tuple[int, ...] | None:
        if not needed:
            return ()
        first = needed & -needed
        candidates = []
        for mask in masks:
            if mask & first:
                rest = solve(needed & ~mask)
                if rest is not None:
                    candidates.append(tuple(sorted((mask, *rest))))
        return min(candidates, key=lambda plan: (len(plan), plan), default=None)

    chosen = solve(full)
    if chosen is None:
        return None
    cells, assigned = [], 0
    for mask in chosen:
        cells.append(mask & ~assigned)
        assigned |= mask
    return {"count": len(chosen), "masks": chosen, "entry_cells": cells}


def _world_cover(world: str, raw: dict, saved: dict) -> dict:
    physical = [state for state, _ in raw["initial"](world)]
    positions = {state: 1 << index for index, state in enumerate(physical)}
    full = (1 << len(physical)) - 1
    targets = {positions[x]: raw["target"](x, "full") for x in physical}
    fees = raw["C"]
    kernel = raw["kernel"]
    table: dict[str, dict[int, Transitions]] = {}
    for action in raw["A"]:
        rows = {}
        for state in physical:
            row: Transitions = {}
            for mark, probability, destination in kernel(world, state, action):
                if not probability:
                    continue
                if destination == 4:
                    break
                row[mark] = row.get(mark, 0) | positions[destination]
            else:
                if row:
                    rows[positions[state]] = row
        if rows:
            table[action] = rows

    stop: dict[int, int] = {}
    for bit, label in targets.items():
        stop[label] = stop.get(label, 0) | bit
    terminal = {mask: label for label, mask in stop.items()}

    @lru_cache(maxsize=None)
    def antichain(budget: int, horizon: int) -> dict[int, Tree]:
        """Backward extension of the downward-closed family of valid supports."""
        candidates: dict[int, Tree] = terminal.copy()
        if not horizon:
            return candidates
        for action, rows in table.items():
            if fees[action] > budget:
                continue
            children = antichain(budget - fees[action], horizon - 1)
            marks = sorted({mark for row in rows.values() for mark in row})
            options = []
            for mark in marks:
                options.append([
                    (sum(bit for bit, row in rows.items() if not row.get(mark, 0) & ~accepted), child)
                    for accepted, child in children.items()
                ])
            # A single child per mark must work for all states that can produce
            # that mark. Different hidden causes of the mark do not get separate plans.
            for selected in product(*options):
                accepted = full
                for good, _ in selected:
                    accepted &= good
                if accepted and accepted not in candidates:
                    candidates[accepted] = (action, tuple(
                        (mark, child) for mark, (_, child) in zip(marks, selected)
                    ))
        return _maximal(candidates)

    def replay(mask: int, tree: Tree, horizon: int) -> tuple[int, Tree]:
        """Independently propagate the original kernel over the supplied public tree."""
        if isinstance(tree, int):
            if any(targets[bit] != tree for bit in _bits(mask)):
                raise AssertionError((world, mask, tree, "ambiguous stop"))
            return 0, tree
        if not horizon:
            raise AssertionError((world, mask, "plan exceeds the horizon"))
        action, followers = tree
        revealed = dict(followers)
        branches: Transitions = {}
        for index, x in enumerate(physical):
            if not mask & (1 << index):
                continue
            original_row = kernel(world, x, action)
            if not original_row:
                raise AssertionError((world, x, action, "illegal"))
            for mark, probability, y in original_row:
                if probability:
                    if y == 4 or mark not in revealed:
                        raise AssertionError((world, x, action, mark, "invalid transition"))
                    branches[mark] = branches.get(mark, 0) | positions[y]
        child_trees = []
        worst = fees[action]
        for mark, successor in sorted(branches.items()):
            cost, child = replay(successor, revealed[mark], horizon - 1)
            child_trees.append((mark, child))
            worst = max(worst, fees[action] + cost)
        return worst, (action, tuple(child_trees))

    original = raw["Solver"](world, "full", reserve=1)
    beliefs = {
        mask: tuple((x, Fraction(1, mask.bit_count())) for i, x in enumerate(physical)
                    if mask & (1 << i))
        for mask in range(1, full + 1)
    }
    points = []
    first_fee: dict[int, int] = {}
    for budget in range(5):
        maximal = antichain(budget, HORIZON)
        family = {
            mask for mask in range(1, full + 1)
            if any(mask & biggest == mask for biggest in maximal)
        }
        for mask, belief in beliefs.items():
            if mask in family:
                first_fee.setdefault(mask, budget)
            source_fee, _ = original.robust(belief, budget + original.reserve, HORIZON)
            if source_fee != (first_fee.get(mask) if mask in family else None):
                raise AssertionError((world, mask, budget, source_fee, first_fee.get(mask)))
        if saved[world, budget] != (first_fee.get(full) if full in family else None):
            raise AssertionError((world, budget, "archived complete entrance differs"))

        witnesses = []
        for mask, tree in maximal.items():
            minimum = first_fee[mask]
            early = antichain(minimum, HORIZON)
            parent = next(s for s in early if mask & s == mask)
            fee, trimmed = replay(mask, early.get(mask, early[parent]), HORIZON)
            if fee != minimum:
                raise AssertionError((world, mask, fee, minimum, tree))
            witnesses.append({"mask": mask, "fee": fee, "tree": _wire(trimmed)})

        obstacles = [
            mask for mask in range(1, full + 1)
            if mask not in family and all(not (mask ^ bit) or (mask ^ bit) in family for bit in _bits(mask))
        ]
        pair_not_triple = []
        for obstacle in obstacles:
            if obstacle.bit_count() != 3:
                continue
            pairs = [obstacle ^ bit for bit in _bits(obstacle)]
            pair_not_triple.append({
                "mask": obstacle,
                "pairs": [
                    {"mask": pair, "plan_mask": next(big for big in maximal if pair & big == pair)}
                    for pair in sorted(pairs)
                ],
            })
        points.append({
            "budget": budget,
            "horizon": HORIZON,
            "feasible_masks": sorted(family),
            "maximal": witnesses,
            "full_cover": _cover(full, tuple(maximal)),
            "minimal_obstacles": obstacles,
            "pairwise_but_not_joint": pair_not_triple,
            "archived_full_fee": saved[world, budget],
        })
    return {
        "labels": physical,
        "targets": [targets[positions[x]] for x in physical],
        "points": points,
        "checked_supports": 5 * full,
    }


def run_recovery_cover(root: Path) -> dict:
    """Compile every maximal compatible entrance support, using the archived laws."""
    archive = (
        root / "解压" / "V21.2" / "MengLi-V21.2-active-recovery-delta"
        / "research" / "v212_recovery"
    )
    raw = runpy.run_path(str(archive / "recovery.py"))
    summary = json.loads((archive / "summary.json").read_text(encoding="utf-8"))
    saved = {
        (row["world"], row["wallet"] - row["reserve"]): row["robust"][0]
        for row in summary["frontier"] if row["target"] == "full"
    }
    worlds = {w: _world_cover(w, raw, saved) for w, _ in dict.fromkeys(
        (world, 0) for world, _ in saved
    )}
    if len(worlds) != 6:
        raise AssertionError("expected the six archived recovery worlds")
    return {
        "worlds": worlds,
        "checked_supports": sum(world["checked_supports"] for world in worlds.values()),
        "scope": (
            "The cover counts plans after a one-time entrance-class signal. "
            "It does not supply that signal or observe hidden states during a plan."
        ),
    }
