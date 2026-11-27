"""Closed-Loop Continual Plasticity Dynamics optimizer (CGB-CPD v1).

Implements the first closed-loop plasticity contract in `CGB_OPTIMIZER_UPGRADE_GUIDE_20261126.md`:
  1. Same-weight directional coherence gate `k = clip((S - N) / S, 0, 1)` where
     `S = mean(m^2)` and `N = sum w_j^2 r_j^2` track identical EMA weights `beta1`.
     Single-observation empty start abstains (`S == N => k = 0`), persistent
     coherent evidence reopens cleanly, and `S_1 - N_1 = 2*beta*(1-beta)*<m_0, g_1>_b`
     holds identically on migration from AdamW / BudgetedAdamW.
  2. Fast gradient scale `s = sqrt(max(E_hat, mean(m_hat^2)))` decoupled from
     slow scale-invariant simplex shape `h` (`mean(h) == 1` per tile), with explicit
     zero-energy preservation and shape credibility `r^2 / (r^2 + tau * E_hat_prev)`.
  3. Bounded execution denominator `r_tilde = clip(s * sqrt(h), s / R_band, R_band * s)`
     so `100 -> 1` magnitude drops recover full bounded direction rapidly once gate opens.
  4. Positive-floor 2x2 balanced allocation `a_min <= A_i <= 2 - a_min` (`phi` clamped
     to `[-(1 - a_min), +(1 - a_min)]`) and integer local clock (`cpd_obs_count`).
"""
from __future__ import annotations

import math
from typing import Callable

import torch

from information_boltzmann.budgeted_adamw import BudgetedAdamW, balanced_cells, tiled, untiled

DEFAULT_MU0 = 0.02
DEFAULT_TAU = 0.05
DEFAULT_R_BAND = 4.0
DEFAULT_A_MIN = 0.25


def _block_mean(x: torch.Tensor, tile_size: int, matrix: bool) -> torch.Tensor:
    if matrix:
        return tiled(x, tile_size).mean((2, 3, 4, 5))
    return x.mean()


def _expand_block(val: torch.Tensor, ref: torch.Tensor, tile_size: int, matrix: bool) -> torch.Tensor:
    if not matrix:
        return val
    return val.repeat_interleave(tile_size, 0).repeat_interleave(tile_size, 1)


def _normalize_shape_from_v(v: torch.Tensor, tile_size: int, matrix: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw Adam second-moment `v` into `(V_0 = mean_block(v), simplex h = v / V_0)`."""
    v0 = _block_mean(v, tile_size, matrix).detach().clone()
    v0_exp = _expand_block(v0, v, tile_size, matrix)
    h = torch.where(v0_exp > 0, v / v0_exp.clamp_min(torch.finfo(v.dtype).tiny), torch.ones_like(v))
    # Enforce exact unit simplex mean per block.
    h_mean = _block_mean(h, tile_size, matrix)
    h_mean_exp = _expand_block(h_mean, h, tile_size, matrix)
    h = torch.where(h_mean_exp > 0, h / h_mean_exp.clamp_min(torch.finfo(h.dtype).tiny), torch.ones_like(h))
    return v0, h.detach().clone()


def _init_cpd_state_for_param(p: torch.Tensor, state: dict, group: dict) -> None:
    tile_size = int(group.get('tile_size', 64))
    a_min = float(group.get('a_min', DEFAULT_A_MIN))
    beta1 = float(group['betas'][0])
    matrix = p.ndim == 2 and p.shape[0] % tile_size == 0 and p.shape[1] % tile_size == 0
    shape = (p.shape[0] // tile_size, p.shape[1] // tile_size) if matrix else ()

    if not state:
        state.update(
            step=torch.tensor(0.0),
            exp_avg=torch.zeros_like(p),
            exp_avg_sq=torch.ones_like(p),
        )
        m_step = 0
    else:
        step_t = state.get('step')
        m_step = int(step_t.item()) if torch.is_tensor(step_t) else int(step_t or 0)

    if 'cpd_self_energy' in state and 'cpd_v0_scale' in state:
        return

    # Migrate raw `v` -> `(cpd_v0_scale, h)` only once.
    if 'cpd_v0_scale' not in state:
        v_raw = state['exp_avg_sq'].float() if state['exp_avg_sq'].dtype != p.dtype else state['exp_avg_sq']
        v0, h = _normalize_shape_from_v(v_raw.to(device=p.device, dtype=p.dtype), tile_size, matrix)
        state['exp_avg_sq'] = h
        state['cpd_v0_scale'] = v0

    m0 = state['exp_avg']
    n0 = _block_mean(m0.square(), tile_size, matrix).detach().clone()
    state['cpd_self_energy'] = n0

    if 'budget_energy' in state:
        b_cnt = int(state.get('budget_count', 0))
        e0 = state['budget_energy'].to(device=p.device, dtype=p.dtype).detach().clone()
        b_e = (1.0 - (beta1 ** b_cnt)) if b_cnt > 0 else 0.0
    else:
        e0 = torch.zeros(shape, device=p.device, dtype=p.dtype)
        b_e = 0.0

    max_phi = max(0.0, 1.0 - a_min)
    if 'budget_phase' in state:
        phi0 = state['budget_phase'].to(device=p.device, dtype=p.dtype).clamp(-max_phi, max_phi).detach().clone()
    else:
        phi0 = torch.zeros(shape, device=p.device, dtype=p.dtype)

    gate0 = (
        state['budget_gate'].to(device=p.device, dtype=p.dtype).detach().clone()
        if 'budget_gate' in state
        else torch.ones(shape, device=p.device, dtype=p.dtype)
    )

    state['cpd_fast_energy'] = e0
    state['cpd_phase'] = phi0
    state['cpd_gate'] = gate0
    state['cpd_denom_ratio'] = torch.ones(shape, device=p.device, dtype=p.dtype)
    state['cpd_m_mass'] = float((1.0 - (beta1 ** m_step)) if m_step > 0 else 0.0)
    state['cpd_e_mass'] = float(b_e)
    state['cpd_obs_count'] = int(m_step)

    for legacy_key in ('budget_energy', 'budget_phase', 'budget_gate', 'budget_prior_rms', 'budget_count'):
        state.pop(legacy_key, None)


class ClosedLoopPlasticityAdamW(torch.optim.AdamW):
    """CGB-CPD v1 optimizer: same-weight coherence + fast scale / slow simplex shape + group budgets."""

    cpd_schema = 3

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        tile_size: int = 64,
        allocation: bool = True,
        cooling: bool = True,
        fused: bool = True,
        mu0: float = DEFAULT_MU0,
        tau: float = DEFAULT_TAU,
        r_band: float = DEFAULT_R_BAND,
        a_min: float = DEFAULT_A_MIN,
    ):
        if type(tile_size) is not int or tile_size < 2 or tile_size % 2:
            raise ValueError('tile_size must be a positive even layout size')
        if not 0.0 < betas[0] < 1.0:
            raise ValueError('CGB-CPD requires 0 < beta1 < 1')
        if not 0.0 < mu0 <= 1.0 or tau <= 0.0 or r_band < 1.0 or not (0.0 < a_min <= 1.0):
            raise ValueError('invalid CGB-CPD hyperparameter bounds')
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, foreach=False)
        settings = dict(
            cpd_schema=3,
            tile_size=int(tile_size),
            allocation=bool(allocation),
            cooling=bool(cooling),
            cpd_fused=bool(fused),
            mu0=float(mu0),
            tau=float(tau),
            r_band=float(r_band),
            a_min=float(a_min),
            group_budget=1.0,
        )
        self.defaults.update(settings)
        for group in self.param_groups:
            group.update(settings)
        self._param_budgets: dict[torch.Tensor, float] = {}

    def set_param_budget(self, param: torch.Tensor, budget: float) -> None:
        self._param_budgets[param] = float(budget)

    def get_param_budget(self, param: torch.Tensor, default: float = 1.0) -> float:
        return float(self._param_budgets.get(param, default))

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if not hasattr(self, '_param_budgets'):
            self._param_budgets = {}

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if any(group.get(k, False) for k in ('amsgrad', 'maximize', 'capturable', 'differentiable')):
                raise ValueError('CGB-CPD requires dense non-amsgrad parameter semantics')
            beta1 = float(group['betas'][0])
            size = int(group.get('tile_size', 64))
            allocation = bool(group.get('allocation', True))
            cooling = bool(group.get('cooling', True))
            mu0 = float(group.get('mu0', DEFAULT_MU0))
            tau = float(group.get('tau', DEFAULT_TAU))
            r_band = float(group.get('r_band', DEFAULT_R_BAND))
            a_min = float(group.get('a_min', DEFAULT_A_MIN))
            max_phi = max(0.0, 1.0 - a_min)
            wd = float(group['weight_decay'])
            eps = float(group['eps'])
            base_group_budget = float(group.get('group_budget', 1.0))

            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse or p.dtype not in (torch.float32, torch.float64):
                    raise ValueError('CGB-CPD requires dense FP32/FP64 parameters')

                state = self.state[p]
                _init_cpd_state_for_param(p, state, group)

                matrix = p.ndim == 2 and p.shape[0] % size == 0 and p.shape[1] % size == 0
                obs_next = int(state['cpd_obs_count']) + 1
                bm_prev = float(state['cpd_m_mass'])
                be_prev = float(state['cpd_e_mass'])
                bm_new = beta1 * bm_prev + (1.0 - beta1)
                be_new = beta1 * be_prev + (1.0 - beta1)

                eff_lr = float(group['lr']) * float(self._param_budgets.get(p, base_group_budget))
                can_fuse = (
                    bool(group.get('cpd_fused', True))
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and p.is_contiguous()
                    and g.is_contiguous()
                    and (matrix or p.numel() <= 4096)
                )
                if can_fuse:
                    from information_boltzmann.cgb_cpd_fused import fused_step
                    fused_step(
                        p,
                        g,
                        state,
                        beta1=beta1,
                        inv_bm_new=1.0 / bm_new,
                        inv_be_new=1.0 / be_new,
                        inv_be_prev=(1.0 / be_prev if be_prev > 0.0 else 0.0),
                        lr=eff_lr,
                        decay=wd,
                        eps=eps,
                        tile_size=size,
                        matrix=matrix,
                        allocation=allocation,
                        cooling=cooling,
                        mu0=mu0,
                        tau=tau,
                        r_band=r_band,
                        a_min=a_min,
                    )
                    state['cpd_m_mass'] = bm_new
                    state['cpd_e_mass'] = be_new
                    state['cpd_obs_count'] = obs_next
                    state['step'].fill_(float(obs_next))
                    continue

                tiny = torch.finfo(p.dtype).tiny
                dims = (2, 3, 4, 5)
                r2 = _block_mean(g.square(), size, matrix)

                m = state['exp_avg']
                m.lerp_(g, 1.0 - beta1)
                n_self = state['cpd_self_energy']
                n_self.mul_(beta1 * beta1).add_(r2, alpha=(1.0 - beta1) ** 2)

                e_fast = state['cpd_fast_energy']
                e_prev_hat = (e_fast / be_prev) if be_prev > 0.0 else torch.zeros_like(e_fast)
                e_fast.lerp_(r2, 1.0 - beta1)

                s_coh = _block_mean(m.square(), size, matrix)
                if cooling:
                    gate = torch.where(
                        s_coh > 0.0,
                        (s_coh - n_self) / s_coh.clamp_min(tiny),
                        torch.zeros_like(s_coh),
                    ).clamp(0.0, 1.0)
                else:
                    gate = torch.ones_like(s_coh)

                m_hat = m / bm_new
                e_hat = e_fast / be_new
                fast_f = torch.maximum(e_hat, _block_mean(m_hat.square(), size, matrix))
                fast_s = fast_f.clamp_min(0.0).sqrt()

                # Scale-invariant shape assimilation ONLY on non-zero gradient energy.
                h = state['exp_avg_sq']
                nonzero = r2 > 0.0
                if bool(nonzero.all()) if not matrix else bool(nonzero.any()):
                    r2_exp = _expand_block(r2, g, size, matrix)
                    inv_r = torch.where(r2_exp > 0.0, r2_exp.clamp_min(tiny).rsqrt(), torch.zeros_like(g))
                    z = (g * inv_r).square()
                    c_shape = r2 / (r2 + tau * e_prev_hat).clamp_min(tiny)
                    alpha = (mu0 * c_shape).clamp(0.0, 1.0)
                    alpha_exp = _expand_block(alpha, h, size, matrix)
                    nonzero_exp = _expand_block(nonzero, h, size, matrix)
                    h_cand = (1.0 - alpha_exp) * h + alpha_exp * z
                    h.copy_(torch.where(nonzero_exp, h_cand, h))
                    h_mean = _block_mean(h, size, matrix)
                    h_mean_exp = _expand_block(h_mean, h, size, matrix)
                    h.copy_(torch.where(nonzero_exp & (h_mean_exp > 0.0), h / h_mean_exp.clamp_min(tiny), h))

                fast_s_exp = _expand_block(fast_s, h, size, matrix)
                r_tilde = torch.clamp(fast_s_exp * h.clamp_min(0.0).sqrt(), min=fast_s_exp / r_band, max=r_band * fast_s_exp)
                r_tilde_mean = _block_mean(r_tilde, size, matrix)
                denom_ratio = torch.where(r_tilde_mean > 0.0, fast_s / r_tilde_mean.clamp_min(tiny), torch.ones_like(fast_s))

                d = m_hat / (r_tilde + eps)
                if matrix:
                    cells = tiled(d, size)
                    power = cells.square().mean((3, 5))
                    total = power.sum((-2, -1))
                    contrast = power[..., 0, 0] + power[..., 1, 1] - power[..., 0, 1] - power[..., 1, 0]
                    cue = (contrast / total.clamp_min(tiny)).clamp(-1.0, 1.0)
                    phase = state['cpd_phase']
                    phase.lerp_(cue, 1.0 - beta1).clamp_(-max_phi, max_phi)
                    a = balanced_cells(phase) if allocation else torch.ones_like(power)
                    proposal = untiled(cells * a[..., :, None, :, None])
                    gate_full = gate.repeat_interleave(size, 0).repeat_interleave(size, 1)
                else:
                    proposal, gate_full = d, gate

                p.add_((proposal + wd * p) * gate_full, alpha=-eff_lr)
                state['cpd_gate'] = gate.detach().clone()
                state['cpd_denom_ratio'] = denom_ratio.detach().clone()
                state['cpd_m_mass'] = bm_new
                state['cpd_e_mass'] = be_new
                state['cpd_obs_count'] = obs_next
                state['step'].fill_(float(obs_next))

        return loss


def attach_cgb_cpd(
    optimizer: torch.optim.Optimizer,
    *,
    mu0: float = DEFAULT_MU0,
    tau: float = DEFAULT_TAU,
    r_band: float = DEFAULT_R_BAND,
    a_min: float = DEFAULT_A_MIN,
    tile_size: int = 64,
    allocation: bool = True,
    cooling: bool = True,
    fused: bool = True,
) -> ClosedLoopPlasticityAdamW:
    """Losslessly migrate an existing AdamW or BudgetedAdamW optimizer to CGB-CPD v1."""
    if type(optimizer) is ClosedLoopPlasticityAdamW:
        return optimizer
    if type(optimizer) not in (torch.optim.AdamW, BudgetedAdamW):
        raise TypeError('CGB-CPD attaches only to plain AdamW or BudgetedAdamW')
    if type(tile_size) is not int or tile_size < 2 or tile_size % 2:
        raise ValueError('tile_size must be positive and even')
    for group in optimizer.param_groups:
        if any(group.get(k, False) for k in ('amsgrad', 'maximize', 'capturable', 'differentiable')):
            raise ValueError('unsupported AdamW execution option')
        if not 0.0 < float(group['betas'][0]) < 1.0:
            raise ValueError('CGB-CPD requires 0 < beta1 < 1')

    settings = dict(
        cpd_schema=3,
        tile_size=int(tile_size),
        allocation=bool(allocation),
        cooling=bool(cooling),
        cpd_fused=bool(fused),
        mu0=float(mu0),
        tau=float(tau),
        r_band=float(r_band),
        a_min=float(a_min),
        group_budget=1.0,
    )
    for legacy_key in ('wiener_gate', 'budget_fused'):
        optimizer.defaults.pop(legacy_key, None)
    optimizer.__class__ = ClosedLoopPlasticityAdamW
    optimizer.defaults.update(settings)
    optimizer._param_budgets = {}
    for group in optimizer.param_groups:
        for legacy_key in ('wiener_gate', 'budget_fused'):
            group.pop(legacy_key, None)
        group.update(settings)
        for p in group['params']:
            st = optimizer.state.get(p)
            if isinstance(st, dict) and st:
                _init_cpd_state_for_param(p, st, group)
    return optimizer
