import pytest
import torch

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
