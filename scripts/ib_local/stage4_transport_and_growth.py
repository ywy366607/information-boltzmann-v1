"""Stage IV: Covariant coordinate transport, deadlock-free developmental growth,
and 4 GiB memory-tier accounting.

Implements Stage IV of `CGB_STAGE4_TRANSPORT_REPRESENTATION_AND_GROWTH_20261127.md`:
1. Covariant coordinate transport (`transport_coordinate_geometry`,
   `verify_coordinate_commutation`, `reset_transformed_optimizer_geometry`):
   exact sensitivity pushforward `E' = J_T E`, covector gradient `g' = J_T^(-T) g`,
   preconditioner `P' = J_T P J_T^T`, exact pairing invariance `<g', E'> = <g, E>`,
   and detection of diagonal second-moment mixing requiring geometry reset.
2. Moving-metric energy drift audit (`moving_metric_energy_audit`): computes
   `E_dot = -delta^T M P M delta + 0.5 delta^T M_dot delta` so shrinking latent
   norms without real predictive improvement is flagged rather than miscounted.
3. Deadlock-free function-preserving residual growth (`DeadlockFreeResidualBranch`,
   `DeadlockedCounterexampleBranch`, `attach_function_preserving_branch`):
   orthogonal non-zero inner projection `V` + exact zero output projection `W_out = 0`
   guarantees zero initial output perturbation (`Delta h' == 0`), Step-1 non-zero
   `W_out.grad`, and Step-2 non-zero `V.grad`.
4. Contradiction-driven controlled anchor reorganization
   (`controlled_anchor_reorganization`) delegating selectively to
   `encoder_subspace_metric.flag_anchors_for_review` / `revise_anchors_for_unknown`
   without disturbing unrelated historical subspace directions.
5. Three-tier VRAM / RAM / SSD transfer cost accounting (`MemoryTierLedger`) and
   empirical Stage V solver complexity slope `k_eff(n, t)` benchmark
   (`measure_solver_complexity_scaling`).
"""
from __future__ import annotations

from dataclasses import replace
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def enabled(obj: Any) -> bool:
    return int(getattr(obj, 'stage4_transport_growth_schema', 0) or 0) >= 1


def configure(
    engine,
    *,
    drift_mu_cap: float = 0.5,
    contradiction_threshold: float = 2.0,
    growth_rank: int = 16,
    attach_branch: bool = False,
    initialize: bool = True,
) -> dict:
    model = engine.model
    mu_cap = float(drift_mu_cap)
    c_th = float(contradiction_threshold)
    g_rank = max(2, int(growth_rank))

    for target in (engine, model):
        target.stage4_transport_growth_schema = 1
        target.stage4_drift_mu_cap = mu_cap
        target.stage4_contradiction_threshold = c_th
        target.stage4_growth_rank = g_rank

    attached = False
    if attach_branch:
        attach_function_preserving_branch(engine, hidden_dim=g_rank, initialize=initialize)
        attached = True

    return dict(
        schema=1,
        drift_mu_cap=mu_cap,
        contradiction_threshold=c_th,
        growth_rank=g_rank,
        attach_branch=bool(attach_branch),
        branch_attached=attached,
    )


def transport_coordinate_geometry(
    jacobian_t: torch.Tensor,
    *,
    sensitivity_e: torch.Tensor | None = None,
    grad_g: torch.Tensor | None = None,
    precond_p: torch.Tensor | None = None,
    diag_second_moment: torch.Tensor | None = None,
) -> dict:
    """Apply exact covariant/contravariant pushforward under `z' = T(z)` with local Jacobian `J_T`."""
    j = jacobian_t.double()
    j_inv_t = torch.linalg.inv(j).T
    out: dict[str, Any] = dict(jacobian=j)

    e_new = None
    g_new = None
    if sensitivity_e is not None:
        e_d = sensitivity_e.double()
        e_new = (j @ e_d).to(dtype=sensitivity_e.dtype)
        out['sensitivity_e'] = e_new
    if grad_g is not None:
        g_d = grad_g.double()
        g_new = (j_inv_t @ g_d).to(dtype=grad_g.dtype)
        out['grad_g'] = g_new
    if sensitivity_e is not None and grad_g is not None:
        pairing_before = float((grad_g.double() * sensitivity_e.double()).sum())
        pairing_after = float((g_new.double() * e_new.double()).sum())
        out['pairing_before'] = pairing_before
        out['pairing_after'] = pairing_after
        out['pairing_error'] = abs(pairing_after - pairing_before)
    if precond_p is not None:
        p_d = precond_p.double()
        out['precond_p'] = (j @ p_d @ j.T).to(dtype=precond_p.dtype)
    if diag_second_moment is not None:
        v_mat = torch.diag(diag_second_moment.double().reshape(-1))
        # Gradient second moment V = E[g g^T] transforms covariantly with g' = J^(-T) g: V' = J^(-T) V J^(-1).
        rotated = j_inv_t @ v_mat @ j_inv_t.T
        offdiag = rotated - torch.diag(rotated.diag())
        offdiag_norm = float(offdiag.norm())
        out['rotated_second_moment'] = rotated.to(dtype=diag_second_moment.dtype)
        out['offdiag_mixing_norm'] = offdiag_norm
        out['requires_diag_reset'] = bool(offdiag_norm > 1e-6)
    return out


@torch.no_grad()
def verify_coordinate_commutation(
    transform_fn,
    f_old,
    f_new,
    o_old,
    o_new,
    z_samples: torch.Tensor,
) -> dict:
    """Check deterministic dynamics commutation `F' o T = T o F` and readout `O' o T = O`."""
    z_new = transform_fn(z_samples)
    dyn_err = float((f_new(z_new) - transform_fn(f_old(z_samples))).abs().max())
    read_err = float((o_new(z_new) - o_old(z_samples)).abs().max())
    return dict(
        dynamics_commutation_error=dyn_err,
        readout_invariance_error=read_err,
        exact=bool(dyn_err < 1e-5 and read_err < 1e-5),
    )


def reset_transformed_optimizer_geometry(optimizer, params) -> int:
    """Reset stale diagonal & CPD moment/shape/phase buffers on coordinate-changed or grown params."""
    if optimizer is None:
        return 0
    count = 0
    for p in params:
        st = optimizer.state.get(p)
        if not isinstance(st, dict):
            continue
        count += 1
        is_cpd = ('cpd_v0_scale' in st or 'cpd_gate' in st or 'cpd_phase' in st)
        for k in ('exp_avg', 'cpd_self_energy', 'cpd_fast_energy', 'cpd_phase', 'cpd_v0_scale'):
            buf = st.get(k)
            if torch.is_tensor(buf):
                buf.zero_()
        sq = st.get('exp_avg_sq')
        if torch.is_tensor(sq):
            if is_cpd:
                sq.fill_(1.0)
            else:
                sq.zero_()
        for k in ('cpd_denom_ratio', 'cpd_gate'):
            buf = st.get(k)
            if torch.is_tensor(buf):
                buf.fill_(1.0)
        for k in ('cpd_m_mass', 'cpd_e_mass'):
            if k in st:
                st[k] = 0.0
        if 'cpd_obs_count' in st:
            st['cpd_obs_count'] = 0
        if 'step' in st:
            if torch.is_tensor(st['step']):
                st['step'].zero_()
            else:
                st['step'] = 0
    return count


def moving_metric_energy_audit(
    delta: torch.Tensor,
    metric_m: torch.Tensor,
    metric_dot: torch.Tensor,
    precond_p: torch.Tensor,
) -> dict:
    """Audit E_dot = -delta^T M P M delta + 0.5 delta^T M_dot delta under moving metric M(C)."""
    d = delta.double().reshape(-1, 1)
    m = metric_m.double()
    mdot = metric_dot.double()
    p = precond_p.double()

    quad = float((d.T @ m @ d).item())
    energy = 0.5 * quad
    dissip = float((d.T @ m @ p @ m @ d).item())
    drift = 0.5 * float((d.T @ mdot @ d).item())
    e_dot = -dissip + drift
    if quad > 1e-12:
        lambda_rate = dissip / quad
        mu_rate = drift / quad
    else:
        lambda_rate = 0.0
        mu_rate = 0.0
    net_dissipative = bool(e_dot < 0.0 and lambda_rate > mu_rate)
    fake_shrinkage_alert = bool(mu_rate < 0.0 and abs(mu_rate) >= max(lambda_rate, 1e-12))
    return dict(
        energy=energy,
        dissipation=dissip,
        metric_drift=drift,
        e_dot=e_dot,
        lambda_rate=lambda_rate,
        mu_rate=mu_rate,
        net_dissipative=net_dissipative,
        fake_shrinkage_alert=fake_shrinkage_alert,
    )


class DeadlockFreeResidualBranch(nn.Module):
    """Function-preserving growth: non-zero orthogonal V_in + exact-zero W_out."""

    def __init__(self, dim: int, hidden_dim: int = 16, *, device=None, dtype=None):
        super().__init__()
        self.v_in = nn.Linear(dim, hidden_dim, bias=False, device=device, dtype=dtype)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            nn.init.orthogonal_(self.v_in.weight)
            nn.init.zeros_(self.w_out.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.w_out(F.silu(self.v_in(h)))


class DeadlockedCounterexampleBranch(nn.Module):
    """Counterexample proving simultaneous scalar gate alpha=0 AND W_out=0 causes exact mutual deadlock."""

    def __init__(self, dim: int, hidden_dim: int = 16, *, device=None, dtype=None):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, device=device, dtype=dtype))
        self.v_in = nn.Linear(dim, hidden_dim, bias=False, device=device, dtype=dtype)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            nn.init.orthogonal_(self.v_in.weight)
            nn.init.zeros_(self.w_out.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.alpha * self.w_out(F.silu(self.v_in(h)))


def attach_function_preserving_branch(
    engine,
    *,
    hidden_dim: int = 16,
    initialize: bool = True,
) -> DeadlockFreeResidualBranch:
    """Attach a deadlock-free residual expansion branch onto `model.encoder` output."""
    model = engine.model
    enc = model.encoder
    if hasattr(model, 'stage4_latent_branch') and isinstance(model.stage4_latent_branch, DeadlockFreeResidualBranch):
        return model.stage4_latent_branch

    branch = DeadlockFreeResidualBranch(
        int(enc.out_features),
        max(2, int(hidden_dim)),
        device=enc.weight.device,
        dtype=enc.weight.dtype,
    )
    model.stage4_latent_branch = branch

    def _post_hook(_mod, _inputs, output):
        if int(getattr(model, 'stage4_transport_growth_schema', 0) or 0) >= 1:
            return model.stage4_latent_branch(output)
        return output

    model._stage4_encoder_hook = enc.register_forward_hook(_post_hook)

    opt = getattr(engine, 'optimizer', None)
    if opt is not None:
        new_params = list(branch.parameters())
        base_lr = opt.param_groups[0]['lr'] if opt.param_groups else 1e-4
        opt.add_param_group(dict(params=new_params, lr=base_lr))
        if initialize:
            reset_transformed_optimizer_geometry(opt, new_params)
        if hasattr(engine, 'params'):
            engine.params = [*engine.params, *new_params]
        if initialize and getattr(engine, 'prev', None) is not None:
            def _extend_prev(v):
                if isinstance(v, (tuple, list)) and len(v) == len(engine.params) - len(new_params) and all(
                    x is None or torch.is_tensor(x) for x in v
                ):
                    return type(v)([*v, *([None] * len(new_params))])
                if isinstance(v, dict):
                    return {k: _extend_prev(x) for k, x in v.items()}
                return v
            engine.prev = _extend_prev(engine.prev)
        if hasattr(engine, 'groups'):
            engine.groups = (*engine.groups, new_params)
    return branch


def controlled_anchor_reorganization(
    engine,
    archive=None,
    *,
    contradiction_threshold: float | None = None,
    forced_unknown_ids: tuple[str, ...] | list[str] = (),
) -> dict:
    """Release & revise ONLY conflicted subspace anchors while keeping non-conflicted facts locked."""
    from scripts.ib_local import encoder_subspace_metric as esm
    import json

    if not esm.enabled(engine):
        return dict(ran=False, reason='esm_disabled', reviewed=[], revised=0)

    arch = archive if archive is not None else getattr(getattr(engine, 'model', None), '_causal_archive', None)
    th = float(
        contradiction_threshold
        if contradiction_threshold is not None
        else getattr(engine, 'stage4_contradiction_threshold', 2.0)
    )
    targets: list[str] = [str(u) for u in forced_unknown_ids]
    if arch is not None:
        has_prog = arch.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='unknown_progress'"
        ).fetchone()
        if has_prog is not None:
            for uid, raw_p in arch.db.execute('SELECT unknown_id, payload FROM unknown_progress').fetchall():
                try:
                    pdata = json.loads(raw_p)
                except Exception:
                    continue
                if float(pdata.get('contradiction_pressure', 0.0) or 0.0) >= th and str(uid) not in targets:
                    targets.append(str(uid))

    reviewed: list[str] = []
    revised_total = 0
    for uid in targets:
        flagged = esm.flag_anchors_for_review(engine, uid)
        if flagged > 0:
            reviewed.append(uid)
            revised_total += int(esm.revise_anchors_for_unknown(engine, uid, force=False))

    return dict(ran=True, targets=targets, reviewed=reviewed, revised=revised_total)


class MemoryTierLedger:
    """Honest accounting of VRAM (hot) / RAM (warm) / SSD (cold) transfer overhead into `use_ledger`."""

    @staticmethod
    def record_transfer(
        archive,
        *,
        model=None,
        tier_from: str,
        tier_to: str,
        bytes_moved: int,
        elapsed_ms: float,
        unknown_id: str = 'stage4:tier_transfer',
        source_event_ids: tuple[str, ...] = (),
        clock: int = 0,
    ) -> dict:
        from scripts.ib_local import stage1_prior_and_ledger as st1

        entry = dict(
            use_id=f'tier:{tier_from}->{tier_to}:{clock}:{len(source_event_ids)}',
            tier_from=str(tier_from),
            tier_to=str(tier_to),
            replay_bytes=int(bytes_moved),
            compute_ms=float(elapsed_ms),
        )
        if archive is not None:
            coord_ver = st1.coordinate_version(model) if model is not None else 'stage4_tier'
            st1.record_use_ledger(
                archive,
                use_id=entry['use_id'],
                created_clock=int(clock),
                source_event_ids=list(source_event_ids),
                action_id=None,
                reply_to_action_id=None,
                unknown_id=str(unknown_id),
                relation_id=0,
                relation_version=1,
                program_id=None,
                program_version=None,
                premise_hash=f'{tier_from}->{tier_to}',
                coord_ver=coord_ver,
                used_at_decision=f'tier:{tier_from}->{tier_to}',
                policy_version=1,
                retrieved=True,
                altered_decision=False,
                prediction_before_norm=None,
                prediction_after_norm=None,
                observed_target_ids=(),
                settlement_id=None,
                measurement_status='settled_zero',
                compute_ms=float(elapsed_ms),
                external_bytes=0,
                replay_bytes=int(bytes_moved),
            )
        return entry


@torch.no_grad()
def measure_solver_complexity_scaling(
    engine,
    *,
    sizes: tuple[int, ...] = (2, 4, 8, 16),
    repeats: int = 2,
) -> dict:
    """Measure real `k_eff(n, t) = d(log T)/d(log n)` for `infer_missing_role` across problem sizes `n`."""
    from scripts.ib_local import scaling_order_metrics as som
    from scripts.ib_local import stage2_generative_templates as st2
    from scripts.ib_local.causal_relation_program import Evidence, Port

    model = engine.model
    raw_dim = int(model.memory.source.shape[-1])
    enc_dim = int(model.encoder.out_features)
    dev = model.encoder.weight.device
    dtype = model.encoder.weight.dtype
    ridge = float(getattr(engine, 'relation_ridge', 0.1))

    seed_t = st2._default_seed_templates()[0]
    s_q = torch.randn(1, raw_dim, device=dev, dtype=dtype)
    a_q = torch.randn(1, raw_dim, device=dev, dtype=dtype)
    obs_e = torch.randn(1, enc_dim, device=dev, dtype=dtype)

    times_ms: list[float] = []
    valid_sizes: list[int] = []
    for n in sizes:
        n_i = max(1, int(n))
        facts = tuple(
            Evidence(
                torch.randn(1, raw_dim, device=dev, dtype=dtype),
                torch.randn(1, raw_dim, device=dev, dtype=dtype),
                torch.randn(1, raw_dim, device=dev, dtype=dtype),
                Port.MOTHER,
                True,
                fact_id=f'scale_probe:{n_i}:{k}',
            )
            for k in range(n_i)
        )
        tmpl = replace(seed_t, template_id=f'tmpl:scale_{n_i}', metadata={'facts': facts})
        cands = torch.randn(n_i, raw_dim, device=dev, dtype=dtype)
        # Warm once
        st2.infer_missing_role(model, (tmpl,), {Port.ACTION: a_q, 'observed': obs_e}, Port.CONDITION, candidates=cands, ridge=ridge)
        t0 = time.perf_counter()
        for _ in range(max(1, int(repeats))):
            st2.infer_missing_role(model, (tmpl,), {Port.ACTION: a_q, 'observed': obs_e}, Port.CONDITION, candidates=cands, ridge=ridge)
        dt_ms = max(1e-4, ((time.perf_counter() - t0) * 1000.0) / float(max(1, int(repeats))))
        valid_sizes.append(n_i)
        times_ms.append(dt_ms)

    slope_res = som.compute_complexity_slope([float(n) for n in valid_sizes], times_ms)
    return dict(
        sizes=valid_sizes,
        times_ms=times_ms,
        **slope_res,
    )
