import numpy as np
import pytest

from scripts.witness.v_gob.priced_reopening import receipt_value


def test_receipt_value_recovers_the_different_winner_only():
    q, w, h = np.array([.5]), np.array([1.]), np.array([0.])
    assert receipt_value(q, w, h, 1., -1., horizon=1) == .25
    assert receipt_value(q, w, h, 0., -1.) == 0
    assert receipt_value(np.array([1.]), w, h, 1., -1.) == 0


def test_joint_mass_matches_separate_posterior_forecasts():
    q, w, h = np.array([.1,.8]), np.array([.6,.4]), np.array([.02,.21])
    high, low = 4200., -1800.
    expected = 0.
    for k in range(1,9):
        decay = (1-2*h)**k
        p_hit = w @ ((1+q)/2)
        forecast = lambda p: max(0.,low+(high-low)*p)
        hit = (w @ ((1+q)/2*(1-decay)/2+q*decay))/p_hit
        miss = (w @ ((1-q)/2*(1-decay)/2))/(1-p_hit)
        passive = w @ (.5+(q-.5)*decay)
        expected += p_hit*forecast(hit)+(1-p_hit)*forecast(miss)-forecast(passive)
    assert receipt_value(q, w, h, high, low) == pytest.approx(expected)
