"""Evidence writes in the native GDN's admitted association coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WriteScope:
    route: torch.Tensor
    rank: torch.Tensor
    free_fraction: torch.Tensor
    available: torch.Tensor


def write_scope(query: torch.Tensor, keep: torch.Tensor) -> WriteScope:
    """Unit response at query [heads, key], zero on protected [rows, heads, key]."""
    query = query.double()
    keys = keep.double().transpose(0, 1)
    if keys.size(1):
        _, singular, vh = torch.linalg.svd(keys, full_matrices=False)
        tolerance = singular[:, :1] * max(keys.shape[1:]) * torch.finfo(keep.dtype).eps
        active = singular > tolerance
        basis = vh * active.unsqueeze(-1)
        free = query - ((basis @ query.unsqueeze(-1)).transpose(-1, -2) @ basis).squeeze(-2)
        rank = active.sum(-1)
    else:
        free = query
        rank = torch.zeros(query.size(0), device=query.device, dtype=torch.long)
    leverage = (free * query).sum(-1)
    fraction = leverage / query.square().sum(-1).clamp_min(1e-30)
    # Near zero, a unit response amplifies finite-precision key errors.
    available = fraction > torch.finfo(keep.dtype).eps ** .5
    denominator = torch.where(available, leverage, 1)
    return WriteScope(free / denominator.unsqueeze(-1) * available.unsqueeze(-1),
                      rank, fraction, available)


def max_content(matrix: torch.Tensor) -> torch.Tensor:
    absolute = matrix.abs()
    return torch.maximum(absolute.sum(-1).amax(), absolute.sum(-2).amax())


def admitted_write(matrix: torch.Tensor, change: torch.Tensor, budget: float) -> torch.Tensor | None:
    """Apply the exact edit only inside capacity. Global retraction could affect other reads."""
    candidate = matrix + change.to(matrix)
    if not torch.isfinite(candidate).all():
        return None
    if budget and max_content(candidate) > budget:
        return None
    return candidate
