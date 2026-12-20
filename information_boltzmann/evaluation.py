"""Shared language evaluation contracts for Information Boltzmann."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def field_energy_statistics(field: torch.Tensor) -> dict[str, float]:
    """Parseval DC/spatial split on a uniform periodic grid, without an FFT.

    Energy is site-averaged and summed over content channels. Each sample's
    spatial mean is computed separately; no batch averaging erases structure.
    """
    if field.ndim != 5:
        raise ValueError("Expected [B,X,Y,Z,D] kinetic field")
    center = field.mean(dim=(1, 2, 3), keepdim=True)
    total = 0.5 * field.square().sum(-1).mean()
    dc = 0.5 * center.square().sum(-1).mean()
    spatial = 0.5 * (field - center).square().sum(-1).mean()
    denominator = total.clamp_min(torch.finfo(field.dtype).tiny)
    values = torch.stack((total, dc, spatial, dc / denominator,
                          spatial / denominator)).cpu().tolist()
    return dict(zip(("field_energy", "dc_energy", "spatial_energy",
                     "dc_share", "spatial_share"), values))


@dataclass(frozen=True)
class WarmSiteSpec:
    """Fixed local contexts initialized from one mature-state regime."""

    site_starts: tuple[int, ...] = (8192, 12288, 16384, 20480)
    warm_in_tokens: int = 256
    score_tokens: int = 128

    def __post_init__(self) -> None:
        if not self.site_starts:
            raise ValueError("Warm-site evaluation requires at least one site")
        if any(start < 0 for start in self.site_starts):
            raise ValueError("site starts must be non-negative")
        if len(set(self.site_starts)) != len(self.site_starts):
            raise ValueError("site starts must be unique")
        if self.warm_in_tokens < 1:
            raise ValueError("Warm-site evaluation requires positive warm-in")
        if self.score_tokens < 1:
            raise ValueError("site score_tokens must be positive")

    @property
    def required_tokens_per_site(self) -> int:
        return self.warm_in_tokens + self.score_tokens + 1


@torch.no_grad()
def evaluate_never_reset_stream(model, test_in: np.ndarray, test_lbl: np.ndarray,
                                mature_state: torch.Tensor, horizons: List[int], batch_size: int = 32) -> Dict[int, Dict[str, float]]:
    model.eval()
    results = {}
    device = mature_state.device

    for k in horizons:
        state = mature_state.detach().clone()
        if state.shape[0] != batch_size:
            state = state[0:1].expand(batch_size, -1, -1, -1).clone()

        total_cells = 0
        correct_cells = 0
        exact_matches = 0
        losses = []

        for s in range(0, len(test_in), batch_size):
            e = min(s + batch_size, len(test_in))
            b = e - s
            inp_b = torch.as_tensor(test_in[s:e], dtype=torch.long, device=device)
            lbl_b = torch.as_tensor(test_lbl[s:e], dtype=torch.long, device=device)

            state_next, logits, _ = model.forward_stream_step(state[:b], inp_b, k_step=k)
            loss = F.cross_entropy(logits.view(-1, 11), lbl_b.view(-1)).item()
            losses.append(loss)
            preds = torch.argmax(logits, dim=-1)
            correct_cells += (preds == lbl_b).sum().item()
            total_cells += b * 81
            exact_matches += ((preds == lbl_b).sum(dim=-1) == 81).sum().item()

            state[:b] = state_next.detach()

        results[k] = {
            "cell_accuracy": correct_cells / total_cells,
            "exact_accuracy": exact_matches / len(test_in),
            "mean_loss": float(np.mean(losses))
        }

    return results


def compute_field_diagnostics(field: torch.Tensor) -> dict[str, float]:
    f32 = field.float()
    fft = torch.fft.fftn(f32, dim=(1, 2))
    power = torch.abs(fft) ** 2
    power_spatial = torch.mean(power, dim=(0, 3))

    kx = torch.fft.fftfreq(9, d=1.0, device=field.device)
    ky = torch.fft.fftfreq(9, d=1.0, device=field.device)
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    R = torch.sqrt(KX**2 + KY**2)

    total_p = torch.sum(power_spatial) + 1e-12
    e_dc = float((power_spatial[0, 0] / total_p).item())
    e_low = float((torch.sum(power_spatial[(R > 0) & (R <= 0.25)]) / total_p).item())
    e_mid = float((torch.sum(power_spatial[(R > 0.25) & (R <= 0.45)]) / total_p).item())
    e_high = float((torch.sum(power_spatial[R > 0.45]) / total_p).item())

    p_norm = (power_spatial / total_p).clamp(min=1e-12)
    s_spec = float((-torch.sum(p_norm * torch.log(p_norm))).item())
    norm_val = float(torch.mean(torch.linalg.vector_norm(f32, dim=(1, 2, 3))).item())

    return {
        "E_DC": e_dc,
        "E_low": e_low,
        "E_mid": e_mid,
        "E_high": e_high,
        "S_spec": s_spec,
        "field_norm": norm_val
    }
