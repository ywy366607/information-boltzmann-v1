"""Numerical and representation contracts for the V / GOB cross-check."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from scripts.witness.v_gob.conditional_effects import Frame, Reading, refine
from scripts.witness.v_gob.walk_current import WalkCurrent


def test_conditional_value_can_survive_without_a_forecast():
    joint = np.array([[1, 0.25], [0.5, 0.125], [0, 0]])
    after = Frame.compile({"receipt": Reading(joint, False)})
    before = Frame.compile({"receipt": Reading(joint)})
    assert after.basis.shape[1] == 1
    assert before.basis.shape[1] == 2
    for b in (np.array([1, 2, 3]), np.array([3, 2, 1])):
        state = after.encode(b)
        np.testing.assert_array_equal(after.on_mark(state, "receipt"), [0.25])
        with pytest.raises(ValueError, match="arrival-only"):
            after.forecast(state, "receipt")
        np.testing.assert_allclose(before.forecast(before.encode(b), "receipt"), b @ joint / b.sum())


def test_late_contradiction_separates_two_memories_and_requires_evidence():
    old = Frame.compile({"event": Reading(np.array([[1, 1], [0, 0]]), False)})
    new = Frame.compile({"event": Reading(np.array([[1.1, 1], [0.1, 0]]), False)})
    edit = old.transfer(new)
    assert edit.missing.shape == (2, 1)
    for k in (1, 9):
        b = np.array([k, 10 - k])
        s = old.encode(b)
        with pytest.raises(ValueError, match="recover"):
            edit.apply(s)
        upgraded = edit.apply(s, b @ edit.missing)
        np.testing.assert_allclose(new.on_mark(upgraded, "event"), [k / (k + 1)])
        restored = new.transfer(old).apply(upgraded)
        np.testing.assert_allclose(restored, s)


def test_rare_branch_is_not_rounded_out_of_support():
    rare = np.array([[1e-45, 0], [1e-45, 1e-45], [0, 0]])
    frame = Frame.compile({"m": Reading(rare, False)})
    assert frame.basis.shape[1] == 3
    np.testing.assert_allclose(frame.on_mark(frame.encode(np.array([1, 3, 1])), "m"), [0.75])
    with pytest.raises(ValueError):
        Frame.compile({"m": Reading(np.array([[0, 1], [1, 0]]))})


def test_open_current_and_dual_read_survive_repeated_rebasing():
    # Directed loops, opposite and parallel edges, and every unfinished prefix.
    current = WalkCurrent(0)
    dense = Counter()
    for i, (mark, y) in enumerate(list(product((0, 1), range(4))) * 4):
        key = (current.cursor, mark, y if i % 3 else current.cursor)
        dense[key] += 1
        current.advance(mark, key[2])
        current.rebase(lambda e: ((e[0] + i) % 4, e))
        assert current.counts() == dense
        for edge in dense:
            assert current.read(lambda e: int(e == edge)) == dense[edge]
        assert set(current.surplus).isdisjoint(current.tree)
        assert len(current.tree) == len(current.vertices) - 1


def test_count_projection_deliberately_loses_noncommuting_order():
    first, second = WalkCurrent(0), WalkCurrent(0)
    a = np.array([[1.0, 0], [0.5, 0.5]])
    b = np.array([[0.5, 0.5], [0, 1.0]])
    for mark in ("a", "b"):
        first.advance(mark, 0)
    for mark in ("b", "a"):
        second.advance(mark, 0)
    assert first.counts() == second.counts()
    assert not np.allclose(a @ b, b @ a)


def test_edit_can_separate_equal_predictors_and_a_common_future_can_merge_again():
    names = ("same", "same", "same", "other")
    readings = np.ones((4, 1))
    keep = np.array([[1, 0], [1, 0], [0, 1], [1, 0]])
    assert refine(names, readings) == (0, 0, 0, 1)
    assert refine(names, readings, keep) == (0, 0, 1, 2)
    assert refine(names, readings, keep @ np.ones((2, 1))) == (0, 0, 0, 1)
    with pytest.raises(ValueError):
        refine(names, keep[:3])
