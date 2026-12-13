"""Regression of the cross-contract claims, independent of a trained carrier."""
from itertools import combinations
import json

import pytest

from scripts.witness.v_gob.continuation_audit import OUT, fingerprints, fibers, spread, ROOT
from scripts.witness.v_gob.menu_span import run_menu_span
from scripts.witness.v_gob.online_branch import run_online_branch
from scripts.witness.v_gob.recovery_cover import run_recovery_cover


@pytest.fixture(scope="module")
def report():
    return json.loads(OUT.read_text("utf-8"))


def test_archived_evidence_still_matches(report):
    # Later studies add siblings to v_gob. Verify every file in this snapshot.
    current = fingerprints()
    assert report["sources"] == {path: current[path] for path in report["sources"]}


def test_minimum_cover_and_inclusion(report):
    data = run_recovery_cover(ROOT)
    assert data["checked_supports"] == 2850
    for world, record in data["worlds"].items():
        full = (1 << len(record["labels"])) - 1
        for point in record["points"]:
            stored = report["recovery"]["worlds"][world]["points"][point["budget"]]
            assert json.loads(json.dumps(point)) == stored
            plans = [s["mask"] for s in point["maximal"]]
            k = point["full_cover"]["count"]
            for n in (k - 1, k):
                assert any(all(any(m & (1 << i) for m in group)
                               for i in range(full.bit_length()))
                           for group in combinations(plans, n)) == (n == k)


def test_pairwise_is_insufficient_and_unchanged_count_can_hide_growth(report):
    worlds = report["recovery"]["worlds"]
    branch = worlds["branch"]["points"][1]
    assert branch["minimal_obstacles"] == [7, 11, 13, 14]
    assert all(u in branch["feasible_masks"] for u in (3, 5, 6))
    assert 7 not in branch["feasible_masks"]
    unknown = worlds["unknown"]["points"]
    assert [unknown[i]["full_cover"]["count"] for i in (1, 2)] == [2, 2]
    assert len(set(unknown[2]["feasible_masks"]) - set(unknown[1]["feasible_masks"])) == 90
    assert 18 in worlds["opaque"]["points"][-1]["minimal_obstacles"]
    assert 18 in unknown[1]["feasible_masks"]


def test_equal_static_distance_can_hide_different_repair(report):
    variants = report["erasure"]["encodings"]
    direct, recoded = [variants[k]["code"] for k in ("direct", "recoded")]
    assert fibers(direct, 3) == [7, 8]
    assert fibers(recoded, 3) == [5, 10]
    for code in direct, recoded:
        for mask in range(8):
            for u in range(1, 16):
                assert any(u & block == u for block in fibers(code, mask)) == (spread(code, u) & ~mask == 0)
    assert [[p["distance"] for p in x["checks"]] for x in variants.values()] == [[1, 2], [1, 3]]
    assert sum(c["count"] for c in report["erasure"]["joint_histogram"]) == 84


def test_cut_is_not_online_control_memory(report):
    online = json.loads(json.dumps(run_online_branch(ROOT)))
    assert online == report["online"]
    for case in online["branch"]["points"]:
        r, b = case["signals"], case["budget"]
        if not case["machine"]:
            assert r * 2**b < 4
            continue
        machine = case["machine"]
        assert len(machine["control"]) == 8 - r
        assert len(set(row["signal"] for row in machine["entry"])) == r
        for row in machine["replays"]:
            node = row["signal"]
            for action, answer in row["events"]:
                op = machine["control"][str(node)]
                assert action == op["probe"]
                node = op["on"][str(answer)]
            assert machine["control"][str(node)]["stop"] == row["start"]
    assert online["renew"]["minimum_control_states"] == 2


def test_reading_completeness(report):
    span = run_menu_span(ROOT)
    stored = report["readings"]
    for key in ("max_price_error", "max_identity_error"):
        assert max(span["single_leaf_changes"].pop(key),
                   stored["single_leaf_changes"][key]) < 1e-12
    reference = json.loads(json.dumps(stored))
    for key in ("max_price_error", "max_identity_error"):
        del reference["single_leaf_changes"][key]
    assert json.loads(json.dumps(span)) == reference
    assert span["combined"]["rank_by_horizon"] == [2, 8, 32]
    assert span["listed_directions_span_common_nullspace"]
    assert span["common_blind_directions"]["supplemented_rank"] == 42
    assert span["single_leaf_changes"]["rank_path"] == list(range(32, 43))
    assert span["single_leaf_changes"]["price_pairs"] == 120
    assert [w["recovered"] for w in span["combined"]["words_by_length"]] == [1, 4, 0, 0]


def test_public_choice_does_not_require_exact_prices(report):
    data = report["public_programs"]
    assert data["max_value_error"] < 1e-12
    for case in data["targets"]:
        assert case["minimax"][0]["epsilon_float"] > 0
        assert case["minimax"][1]["epsilon"] == "0"
    dual = data["disclosure"]
    assert dual["distinct_goal_C_readings"] == [12, 12]
    assert len(dual["goal_revealed_after_cut"]) == 2
    for i, row in enumerate(dual["entries"]):
        match, = [x for x in dual["goal_revealed_after_cut"] if x["mask"] >> i & 1]
        assert all([j] == row["optimal_sets"][y] for y, j in enumerate(match["index"]))


def test_one_use_enters_the_base_recurrent_region(report):
    graphs = report["recurrence"]["pairs"]
    assert all(p["same_unlimited_region_as_archive"] for p in graphs)
    point, = [x for x in graphs if (x["grant"], x["dwell"]) == (6, 3)]
    assert [x["boundary"] for x in point["layers"]] == [667, 683, 683]
    bridge = point["bridge"]
    assert bridge["reached"] == bridge["extra_nodes"] == 35
    assert bridge["boundary_reached"] == 16 and not bridge["boundary_beyond_first_task"]
    assert bridge["ranked_combined_states"] == 2090
    entries = bridge["policy"]
    for rec in entries.values():
        assert rec["successors"]
        if rec["total_uses_here"]:
            assert rec["total_uses_here"] == 1
            assert rec["verified_truths"] == 8
            assert all(str(s) not in entries for s in rec["successors"])
        else:
            assert all(entries.get(str(s), {"step": 0})["step"] < rec["step"] for s in rec["successors"])
