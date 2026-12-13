"""Minimum online control states for paid recovery in archived V21.2."""
from __future__ import annotations

import runpy
from fractions import Fraction
from pathlib import Path


PREFIX = ("group", "left", "right")


def _step(source: dict, world: str, state: int, action: str) -> tuple[int, int]:
    row = source["kernel"](world, state, action)
    if len(row) != 1:
        raise AssertionError((world, state, action, "expected one actual branch"))
    mark, probability, successor = row[0]
    if probability != Fraction(1) or successor == 4:
        raise AssertionError((world, state, action, "unsupported or unsafe"))
    return mark, successor


def _replay(source: dict, world: str, control: dict, entry: int, start: int, budget: int) -> dict:
    state, node, fee = start, entry, 0
    events, visited = [], []
    while True:
        visited.append(node)
        op = control[node]
        if "stop" in op:
            correct = source["target"](state, "full")
            if op["stop"] != correct:
                raise AssertionError((world, start, op["stop"], correct))
            return {
                "start": start,
                "signal": entry,
                "events": events,
                "visited": visited,
                "fee": fee,
                "final": state,
                "stop": correct,
            }
        action = op["probe"]
        fee += source["C"][action]
        if fee > budget:
            raise AssertionError((world, start, fee, budget))
        mark, state = _step(source, world, state, action)
        events.append([action, mark])
        node = op["on"][str(mark)]


def _branch_tree(source: dict) -> dict:
    solver = source["Solver"]("branch", "full", reserve=1)
    nodes = {}

    def compile_node(belief: tuple, wallet: int, horizon: int) -> int:
        node = len(nodes)
        nodes[node] = {}
        fee, action = solver.robust(belief, wallet, horizon)
        if fee is None:
            raise AssertionError("archived branch has no complete public tree")
        if action == "stop":
            labels = {source["target"](x, "full") for x, _ in belief}
            if len(labels) != 1:
                raise AssertionError("ambiguous branch stop")
            nodes[node] = {"stop": labels.pop()}
        else:
            nodes[node] = {
                "probe": action,
                "on": {
                    str(mark): compile_node(child, wallet - source["C"][action], horizon - 1)
                    for mark, _, child in solver.branches(belief, action)
                },
            }
        return node

    compile_node(source["initial"]("branch"), 3, 2)
    return nodes


def _prefixes(source: dict) -> list[tuple[tuple[int, ...], int]]:
    entrances = []
    for x, _ in source["initial"]("branch"):
        state, marks = x, []
        for action in PREFIX:
            mark, state = _step(source, "branch", state, action)
            marks.append(mark)
        entrances.append((tuple(marks), state))
    if len({marks for marks, _ in entrances}) != 4:
        raise AssertionError("the public prefix does not separate all four entrances")
    return entrances


def _cut(nodes: dict, signals: int) -> tuple[int, ...]:
    # Start from the shallowest public plan frontier and expose a probe's
    # two possible successors as separate entrance choices.
    frontier = [0]
    while len(frontier) < signals:
        probe = next(node for node in frontier if "probe" in nodes[node])
        frontier.remove(probe)
        children = tuple(nodes[probe]["on"].values())
        if len(children) != 2:
            raise AssertionError("the archived branch should split in two")
        frontier.extend(children)
    return tuple(frontier)


def _branch_machine(source: dict, nodes: dict, signals: int, budget: int) -> dict:
    cut = _cut(nodes, signals)
    entrance, replays = [], []
    for marks, state in _prefixes(source):
        observed = dict(zip(PREFIX, marks))
        node = 0
        while node not in cut:
            op = nodes[node]
            node = op["on"][str(observed[op["probe"]])]
        entrance.append({"marks": list(marks), "signal": node})
        replays.append(_replay(source, "branch", nodes, node, state, budget))
    reachable = {node for replay in replays for node in replay["visited"]}
    stops = {nodes[node]["stop"] for node in reachable if "stop" in nodes[node]}
    if stops != {0, 1, 2, 3} or len(reachable) != 8 - signals:
        raise AssertionError((signals, budget, reachable, stops))
    return {
        "entry": entrance,
        "control": {node: nodes[node] for node in sorted(reachable)},
        "replays": replays,
        "worst_fee": max(replay["fee"] for replay in replays),
    }


def run_online_branch(root: Path) -> dict:
    """Find the exact entrance-memory / later-probe frontier of the branch witness."""
    source = runpy.run_path(str(
        root / "解压" / "V21.2" / "MengLi-V21.2-active-recovery-delta"
        / "research" / "v212_recovery" / "recovery.py"
    ))
    nodes = _branch_tree(source)
    points = []
    for signals in range(1, 5):
        for budget in range(3):
            limit = signals * 2**budget
            feasible = limit >= 4
            points.append({
                "signals": signals,
                "budget": budget,
                "possible_labels_bound": limit,
                "minimum_control_states": 8 - signals if feasible else None,
                "machine": _branch_machine(source, nodes, signals, budget) if feasible else None,
            })

    renew = {0: {"probe": "sync", "on": {"0": 1}}, 1: {"stop": 0}}
    renew_replays = [
        _replay(source, "renew", renew, 0, x, 2) for x, _ in source["initial"]("renew")
    ]
    if any(row["events"] != [["sync", 0]] or row["final"] != 0 for row in renew_replays):
        raise AssertionError("the sync transcript should be identical for all old labels")
    return {
        "branch": {
            "prefix_actions": PREFIX,
            "points": points,
            "state_lower_bound": {
                "terminal_states": 4,
                "probe_states": "at least 4 - signals",
                "reason": "Every reachable non-entry state needs an edge; each probe has at most two.",
            },
        },
        "renew": {
            "signals": 1,
            "budget": 2,
            "entry": 0,
            "prefix_actions": (),
            "minimum_control_states": 2,
            "control": renew,
            "replays": renew_replays,
            "old_labels_after_mark": [row["start"] for row in renew_replays],
            "uniform_old_label_guess_probability": "1/4",
        },
    }
