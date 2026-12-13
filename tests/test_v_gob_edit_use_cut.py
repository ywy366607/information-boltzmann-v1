"""Archived tests for version eligibility, cut location and matched assignment."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.witness.edit_use_cut import issued_batches, report, revalue, direct
from scripts.witness.use_time import compile_relation, SHIFTS
from scripts.witness.use_time_report import module


@pytest.fixture(scope="module")
def result():
    return report()


def test_pending_keeps_its_issued_parameters():
    groups = list(issued_batches(module("V21.35")/"history_reverse_auto.json.gz"))
    src, next_batch, observed = groups[1:4]
    assert [b.ticket for b in groups[:4]] == ["body:2", "body:4", "body:6", "body:8"]
    assert not np.array_equal(src.before, src.after)
    for packet in src.packets:
        np.testing.assert_array_equal(packet.theta, src.before)
    for packet in next_batch.packets:
        np.testing.assert_array_equal(packet.theta, src.after)
    law = compile_relation((1,-1,0))
    before = revalue([], next_batch.k, next_batch.logits, SHIFTS, law)
    np.testing.assert_array_equal(before, np.broadcast_to(next_batch.logits, before.shape))
    after = revalue(next_batch.packets, observed.k, observed.logits, SHIFTS, law)
    assert np.max(np.abs(after[0]-after[-1])) > 1e-8
    for value, shift in zip(after, SHIFTS):
        expected = direct(next_batch.state, next_batch.packets, observed.k, shift)
        np.testing.assert_allclose(value, expected, atol=3e-11, rtol=0)


def test_compare_like_for_like_without_stale_or_duplicate_sources(result):
    for stream in result["cases"]:
        pairs = stream["comparisons"]
        assert len(set(r["source"] for r in pairs)) == len(pairs)
        for item in pairs:
            assert item["donors"] == sum(r["port"] == item["port"] for r in pairs)-1
            assert int(item["source"].split(":")[1]) < item["first_write"][0]
            assert int(item["first_read"].split(":")[1]) > item["first_write"][1]
    s = result["summary"]
    assert (s["count"], s["next_pairs"], s["first_read_pairs"]) == (140,136,132)
    assert s["swapped_evaluations"] == 2776 and s["next_max_change"] == 0


def test_archived_contrast(result):
    saved = json.loads((Path(__file__).resolve().parents[1] /
                        "results/published/v_gob_edit_cut_20261212.json").read_bytes())
    for path, row in result["streams"].items():
        target = saved["streams"][path]
        assert row["forward_max_error"] < 3e-11
        for field, value in row["gains"].items():
            assert abs(target["gains"][field]-value) < 3e-11
        assert row["gains"]["native"] > row["gains"]["swapped"]
        assert row["gains"]["beta"] > row["gains"]["swapped_beta"]
        assert row["gains"]["replace_alpha"] < row["gains"]["alpha"] < 0
    s = result["summary"]
    assert s["same_direction"] == 132 and s["sign_flips"] == 23
    assert s["gains"]["alpha"] == pytest.approx(s["gains"]["size_matched"])
