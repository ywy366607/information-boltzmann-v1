"""Reproduce the public memory cut on the archived V21.2 exact kernel.

Run from the repository root. Optional --lean checks both imported pairs
in a temporary build directory with the project's existing mathlib.
"""
from __future__ import annotations

import argparse
import json
import os
from fractions import Fraction
from itertools import product
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "lean/纯粹数学模型/解压/V21.2/MengLi-V21.2-active-recovery-delta"
          / "research/v212_recovery/recovery.py")


def minimal(values: list) -> tuple[int, tuple[int, ...]]:
    """Enumerate signals. A common decoder must work on each entire fibre."""
    for width in range(1, len(values) + 1):
        for signal in product(range(width), repeat=len(values)):
            if len(set(zip(signal, values))) == len(set(signal)):
                return width, signal
    raise AssertionError("identity encoding missing")


def check_cut() -> dict:
    raw = runpy.run_path(str(SOURCE))
    solver = raw["Solver"]("unknown", "full", reserve=1)
    prior = raw["initial"]("unknown")
    # Fees below are spendable amounts, plus a protected reserve of one.
    assert solver.robust(prior, 4, 4)[0] == 3
    assert solver.robust(prior, 3, 3)[0] is None

    def distribution(belief):
        return tuple(sum(p for x, p in belief if raw["target"](x, "full") == i)
                     for i in range(4))

    assert distribution(prior) == (Fraction(1, 4),) * 4
    for _, _, sub in solver.branches(prior, "cal"):
        assert distribution(sub) == distribution(prior)
        assert solver.robust(sub, 3, 3)[0] == 2

    rows = {}
    # Enumerate all safe successful first and second queries, including repeats.
    def walk(belief, spend, path):
        if solver.goal(belief):
            raise AssertionError("unexpected earlier solution")
        feasible = []
        for a in raw["A"]:
            if not solver.legal(belief, spend + 1, a):
                continue
            next_fee = spend - raw["C"][a]
            branches = solver.branches(belief, a)
            if all(solver.robust(sub, next_fee + 1, next_fee)[0] is not None
                   for _, _, sub in branches):
                feasible.append(a)
        if spend == 1:
            action, = feasible
            assert {q for q, _ in path} == {"cal", "group"}
            decoder = {}
            for mark, _, sub in solver.branches(belief, action):
                assert solver.goal(sub)
                decoder[mark] = solver.terminal(sub)[1]
            assert set(decoder) == {0, 1}
            rows[path] = (action, (decoder[0], decoder[1]))
            return
        for a in feasible:
            for mark, _, sub in solver.branches(belief, a):
                walk(sub, spend - raw["C"][a], path + ((a, mark),))

    walk(prior, 3, ())
    per_entry = []
    for g, m in product(range(2), repeat=2):
        x = (("group", g), ("cal", m))
        action, decoder = rows[x]
        assert rows[x[::-1]] == rows[x]
        assert action == ("left", "right")[g ^ m]
        assert decoder == (2*g, 2*g + 1)
        per_entry.append((action, decoder))
    assert len(rows) == 8
    sizes = {
        "choose_only": minimal([a for a, _ in per_entry]),
        "retain_until_choice": minimal(per_entry),
        "retain_after_choice": minimal([p for _, p in per_entry]),
        "also_report_mode_after_choice": minimal(
            [(p, m) for (_, p), (_, m) in zip(per_entry, product(range(2), repeat=2))]
        ),
    }
    assert [v[0] for v in sizes.values()] == [2, 4, 2, 4]
    return {"public_inputs": "group,cal in 00 01 10 11 order", "action_and_decoder": per_entry,
            "minimal_signals": sizes, "guess_before_and_after_cal": "1/4",
            "fee_root": 3, "fee_after_cal": 2}


def check_lean() -> None:
    project = ROOT / "lean/CGBAxioms"
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        (build / "reviews").mkdir()
        env = os.environ.copy()
        base = subprocess.check_output(
            ["lake", "env", sys.executable, "-X", "utf8", "-c",
             "import os; print(os.environ['LEAN_PATH'])"], cwd=project, encoding="utf-8")
        env["LEAN_PATH"] = os.pathsep.join([str(build), base.strip()])
        for name in ("PaidContinuation", "PublicContinuationCover",
                     "ContinuationCut", "ContinuationQuotient"):
            subprocess.run(["lean", "-o", str(build / "reviews" / (name + ".olean")),
                            "reviews/" + name + ".lean"], cwd=project, env=env, check=True)
        probe = build / "Check.lean"
        probe.write_text("""import reviews.ContinuationCut
import reviews.ContinuationQuotient
open MengLi.PaidContinuation
#print axioms issued_iff
#print axioms move_earlier
#print axioms keep_choice
#print axioms move_later_iff
#print axioms forced_read
#print axioms CGB.ContinuationQuotient.Exact.online_iff
""", encoding="utf-8")
        output = subprocess.check_output(["lean", str(probe)], cwd=project, env=env, encoding="utf-8")
        if "sorryAx" in output:
            raise AssertionError(output)
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check_cut(), indent=2))
    if args.lean:
        check_lean()
