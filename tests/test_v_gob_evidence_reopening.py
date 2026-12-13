import numpy as np

from scripts.witness.v_gob.evidence_reopening import Evidence, weight, world
from scripts.witness.v_gob.niche import schedule


def test_only_competing_hypotheses_restore_the_fatigue_effect():
    assert weight(.5, -1, -2) == weight(.5, 2, 1) == 0
    assert weight(.5, 1, 0) == 1  # a tie chooses fallback
    assert weight(0, 1, -1) == weight(1, 1, -1) == 0
    assert 0 < weight(.1, 1, -1) < 1


def test_cut_changes_gate_prediction_not_belief_or_hazard_learning():
    live, cut = Evidence(421), Evidence(421, 7)
    for t, match in ((3, True), (7, False), (11, None)):
        live.t = cut.t = t
        assert live.predict(1, .5, match) == cut.predict(1, .5, match)
        np.testing.assert_array_equal(live.states[1], cut.states[1])
        np.testing.assert_array_equal(live.weights[1], cut.weights[1])
    assert cut.shadow_p > float(live.weights[1] @ live.states[1])
    assert live.shadow_p is None


def test_stable_and_silent_worlds_expose_the_same_stream_without_hold():
    assert list(schedule(441, world('stable'), set())) == list(schedule(441, world('silent'), set()))
