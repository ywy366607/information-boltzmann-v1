"""Bounded least-squares evidence revision in the shared body's tangent space."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TangentRevision:
    step: torch.Tensor
    evidence_loss: float
    protected_loss: float
    free_loss: float
    diagnostic_limited: bool
    conflict: float


def _factor(jacobian, residual, tolerance):
    u, scales, vh = torch.linalg.svd(jacobian, full_matrices=False)
    scales = torch.where(scales > tolerance, scales, 0)
    return scales, u.mT @ residual, vh


def _fit(jacobian, residual, radius, factor):
    """Solve the local quadratic trust region, including rank deficiency."""
    scales, coefficients, vh = factor
    square = scales.square()
    safe_scales = torch.where(scales > 0, scales, 1)
    minimum_norm = torch.where(scales > 0, coefficients / safe_scales, 0)
    limited = bool(minimum_norm.norm() > radius)
    if limited:
        numerator = scales * coefficients
        hi = numerator.norm() / radius
        lo = hi.new_zeros(())
        for _ in range(32):
            trial = (lo + hi) / 2
            outside = (numerator / (square + trial)).norm() > radius
            lo, hi = torch.where(outside, trial, lo), torch.where(outside, hi, trial)
        minimum_norm = numerator / (square + hi)
    step = -(vh.mT @ minimum_norm)
    return step, (residual + jacobian @ step).square().mean().item(), limited


@torch.no_grad()
def revise(residual, evidence_jacobian, protected_jacobian, *,
           radius, diagnostic_scale, fit_tolerance, noise_floor=0.):
    """Minimize a linearized evidence residual, subject to protected readings.

    Conflict is certified only when both enlarged solves reach stationary
    least-squares minima and the unprotected model can explain the evidence.
    The returned step stays inside the smaller write ball in all cases.
    """
    evidence = evidence_jacobian.double()
    residual = residual.double().flatten()
    if (evidence.ndim != 2 or evidence.shape[0] != residual.numel()
            or evidence.shape[1] < 1 or not residual.numel()):
        raise ValueError("one nonempty Jacobian row per evidence residual")
    if (protected_jacobian.ndim != 2 or protected_jacobian.shape[1] != evidence.shape[1]
            or not radius > 0 or not diagnostic_scale > 1
            or not fit_tolerance >= 0 or not noise_floor >= 0):
        raise ValueError("invalid protection or diagnostic budget")
    if protected_jacobian.numel():
        _, scales, vh = torch.linalg.svd(protected_jacobian.double(), full_matrices=False)
        tolerance = scales.max() * max(protected_jacobian.shape) * torch.finfo(scales.dtype).eps
        normals = vh[scales > tolerance]
        projected = evidence - (evidence @ normals.mT) @ normals
    else:
        projected = evidence
    tolerance = evidence.norm() * max(evidence.shape) * torch.finfo(evidence.dtype).eps
    protected_factor = _factor(projected, residual, tolerance)
    step, loss, _ = _fit(projected, residual, radius, protected_factor)
    large = radius * diagnostic_scale
    _, protected_loss, protected_limited = _fit(projected, residual, large, protected_factor)
    _, free_loss, free_limited = _fit(evidence, residual, large, _factor(evidence, residual, tolerance))
    limited = protected_limited or free_limited
    conflict = (max(0., protected_loss - max(free_loss, noise_floor))
                if not limited and free_loss <= noise_floor + fit_tolerance else 0.)
    return TangentRevision(step.to(evidence_jacobian), loss, protected_loss, free_loss,
                           limited, conflict)
