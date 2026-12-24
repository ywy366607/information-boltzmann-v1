"""Fixes of 12-25 (ledger 25-30), CPU only: a released choice's late verdict is recorded as
censored. (The combination-grid and need tests went with those paths, R007 design 1.)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mengli_n import ways as W  # noqa: E402


def test_a_verdict_for_a_released_choice_is_censored_not_a_missing_participant():
    class FakeWays:
        def participants(self, aid):
            return [(5, 'act')]
    unattributed = {}
    out = list(W.chain_credit({'task_id': 't1', 'action_id': 'a1', 'status': 'done'}, FakeWays(), {}, set(), unattributed))
    assert out == [] and unattributed['t1'].startswith('censored: choice 5 released before verdict done')
