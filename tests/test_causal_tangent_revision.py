import pytest
from types import SimpleNamespace

import torch

from scripts.ib_local.causal_medium import CausalMedium
from scripts.ib_local.causal_tangent_revision import revise


@pytest.mark.parametrize(
    ("slope", "limited", "conflict", "step"),
    [(1 / 8, True, 0., 1.), (0., False, 1., 0.), (2., False, 0., 1 / 2)],
)
def test_revision_distinguishes_radius_from_unabsorbable_evidence(slope, limited, conflict, step):
    residual = torch.tensor([-1.], dtype=torch.float64)
    protected = torch.tensor([[1., 0.]], dtype=torch.float64)
    evidence = torch.tensor([[1., slope]], dtype=torch.float64)
    result = revise(residual, evidence, protected, radius=1., diagnostic_scale=2.,
                    fit_tolerance=1e-10)
    assert result.diagnostic_limited is limited
    assert result.conflict == pytest.approx(conflict)
    assert result.step.tolist() == pytest.approx([0., step])


def test_multiple_feasible_steps_use_the_original_nonlinear_protection_budget():
    def protected(_prefix, _target, state):
        return state[0] + state[1].square()

    def evidence(state):
        return (state[1] - 1.).square()

    medium = SimpleNamespace(state=torch.zeros(2, dtype=torch.float64),
                             _continuation_loss=protected)
    initial = medium.state.clone()
    _, audit = CausalMedium.revise_likelihood(
        medium, evidence, [(b"context", b"answer")], radius=0.5, steps=2,
        diagnostic_scale=2., noise_floor=0., fit_tolerance=1e-9, drift_budget=0.15,
    )
    assert audit["accepted_steps"] == 2
    assert audit["trial"] < audit["before"]
    assert float(protected(b"", b"", medium.state)) == pytest.approx(0.375**2)
    assert audit["protected_drift"] <= 0.15
    assert (medium.state - initial).norm() <= 0.5
