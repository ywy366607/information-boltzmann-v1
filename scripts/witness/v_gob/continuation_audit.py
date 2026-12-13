"""Sufficient records for paid continuations, using only archived public kernels.

Run from repository root with python -B -m scripts.witness.v_gob.continuation_audit
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
from pathlib import Path
import runpy

from .check_continuation_lean import ORIGINAL, REVIEWS
from .catalytic_reuse import run_tickets
from .inheritance import ROOT, GOB, digest
from .online_branch import PREFIX, _prefixes, run_online_branch
from .program_cover import run_program_cover
from .recovery_cover import run_recovery_cover

REPO = ROOT.parents[1]
V212 = ROOT / "解压/V21.2/MengLi-V21.2-active-recovery-delta/research/v212_recovery"
OUT = REPO / "results/published/v_gob_continuation_20261212.json"


def spread(words, mask):
    """Coordinates which would have to be erased to conflate the entire set."""
    return sum(1 << j for j, col in enumerate(zip(*words))
               if len({v for i, v in enumerate(col) if mask >> i & 1}) > 1)


def fibers(words, erased):
    groups = {}
    for i, word in enumerate(words):
        obs = tuple(None if erased >> j & 1 else v for j, v in enumerate(word))
        groups[obs] = groups.get(obs, 0) | (1 << i)
    return sorted(groups.values())


def audit_code(words, points):
    """Compare the obstruction bound with direct decoding after every loss."""
    cols = len(words[0])
    differences = {s: spread(words, s).bit_count() for s in range(1, 1 << len(words))}
    cases = [fibers(words, mask) for mask in range(1 << cols)]
    by_budget = []
    for item in points:
        allowed = set(item["feasible_masks"])
        forbidden = set(differences) - allowed
        minimum = min((differences[u] for u in forbidden), default=None)
        small = item["minimal_obstacles"]
        if min((differences[u] for u in small), default=None) != minimum:
            raise AssertionError("minimal obstruction lost a required distinction")
        fail = []
        for mask, cells in enumerate(cases):
            bad = [cell for cell in cells if cell not in allowed]
            predicted = any(spread(words, u) & ~mask == 0 for u in small)
            if bool(bad) != predicted:
                raise AssertionError((words, item["budget"], mask, cells))
            if bad:
                fail.append({"erase": mask, "bad_cells": bad})
        if minimum != min((x["erase"].bit_count() for x in fail), default=None):
            raise AssertionError("erasure and common-plan criteria disagree")
        by_budget.append({"fee_limit": item["budget"], "distance": minimum,
                          "failing_masks": fail})
    return by_budget


def compare_encodings(branch):
    """Re-encode the very same acquired answers. No hidden input to a plan."""
    source = runpy.run_path(str(V212 / "recovery.py"))
    rows = _prefixes(source)
    if [x for marks, x in rows] != branch["labels"]:
        raise AssertionError("source order changed")
    words = [marks for marks, _ in rows]
    recoded = [(g, g, left if g == 0 else right) for g, left, right in words]
    points = branch["points"][:2]
    encodings = {name: {"code": table, "checks": audit_code(table, points)}
                 for name, table in [("direct", words), ("recoded", recoded)]}
    # Nonconstant binary functions on the four distinguishable public prefixes.
    # Complementing any column or permuting columns preserves the mask contract.
    classes = Counter()
    columns = range(1, 1 << (len(words) - 1))
    for masks in combinations_with_replacement(columns, 3):
        table = [tuple(m >> i & 1 for m in masks) for i in range(len(words))]
        result = audit_code(table, points)
        classes[tuple(t["distance"] for t in result)] += 1
    return dict(prefix=PREFIX, prepaid=sum(source["C"][a] for a in PREFIX),
                remaining=1, reserve=1, encodings=encodings,
                column_multisets=sum(classes.values()),
                joint_histogram=[{"d0": d[0], "d1": d[1], "count": count}
                                 for d, count in sorted(classes.items())],
                scope="Same three paid public answers. Every one of the eight known masks. "
                      "The count factors out column order and bit complements, excludes constants, "
                      "and includes noninjective records. No extra environment episodes.")


def changes(world):
    """Check the inclusion theorem and surface newly solved obstructions."""
    pairs = []
    for lo, hi in zip(world["points"], world["points"][1:]):
        a, b = (set(row["feasible_masks"]) for row in (lo, hi))
        # The maximal sets are reached by actual public plans.
        def simulates(first, second):
            return all(any(p["mask"] & q["mask"] == p["mask"] for q in second["maximal"])
                       for p in first["maximal"])
        if not (a <= b and simulates(lo, hi)) or (b <= a) != simulates(hi, lo):
            raise AssertionError("failed comparison of available continuations")
        gains = sorted(set(lo["minimal_obstacles"]) & b)
        if bool(gains) != (a < b):
            raise AssertionError("a strict improvement must free a minimal obstruction")
        pairs.append(dict(from_fee=lo["budget"], to_fee=hi["budget"],
                          new_supports=len(b - a), released_minimal=gains))
    return pairs


def fingerprints():
    files = [ORIGINAL, *REVIEWS, V212 / "recovery.py", V212 / "summary.json",
             V212 / "test_recovery.py", GOB / "tree_witness.json", GOB / "provenance13.json",
             *GOB.rglob("*.py"),
             *((GOB / "inherited") / f"result_{seed}.json" for seed in (11, 22, 33)),
             *Path(__file__).parent.glob("*.py")]
    for ver, name in (("21.0", "relation"), ("21.3", "relation_growth"),
                      ("21.4", "measure"), ("21.5", "value"), ("21.8", "synthesis"),
                      ("21.27", "recovery_common"), ("21.27", "common")):
        path, = (ROOT / "解压" / ("V" + ver)).glob("*/research/*/" + name + ".py")
        files.append(path)
    files.extend(path.with_name(name) for name in
                 ("recovery.json", "test_common.py", "audit_common.py", "scarce.json.gz", "rich.json.gz"))
    for name in ("test_synthesis.py", "audit_synthesis.py"):
        files.extend((ROOT / "解压/V21.8").glob("*/research/*/" + name))
    return {p.relative_to(REPO).as_posix(): digest(p) for p in sorted(files)}


def main():
    from .menu_span import run_menu_span

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    evidence = fingerprints()
    recovery = run_recovery_cover(ROOT)
    for world in recovery["worlds"].values():
        world["changes"] = changes(world)
    encoding = compare_encodings(recovery["worlds"]["branch"])
    online = run_online_branch(ROOT)
    gob = run_program_cover(ROOT)
    span = run_menu_span(ROOT)
    tickets = run_tickets(ROOT)
    if evidence != fingerprints():
        raise RuntimeError("a dependency changed during the comparison")
    payload = dict(sources=evidence, recovery=recovery, erasure=encoding, online=online,
                   public_programs=gob, readings=span, recurrence=tickets)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("supports", recovery["checked_supports"], "code classes", encoding["joint_histogram"])
    print("historical max error", gob["max_value_error"], "other target", gob["disclosure"]["max_extra_error"])
    print(args.output, args.output.stat().st_size, digest(args.output))


if __name__ == "__main__":
    main()
