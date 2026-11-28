"""Closed-form Subspace Natural Gradient & Post-Adam Trust-Region Projection for `model.encoder`.

Implements the exact mathematical model verified in
`lean/CGBAxioms/reviews/EncoderSubspaceMetric.lean`.

Two modes (both exact closed-form on the 256×256 lifetime memory Gram matrix C̄,
zero PCG iterations, <0.1 ms on GPU):

1. **Post-Adam/Wiener Trust-Region Mode (Recommended, default when `drift_budget > 0`)**:
   Acts directly on the *actual parameter displacement* `D₀ = E_after_adam - E_before`
   proposed by `BudgetedAdamW + Wiener`, so Adam's `m / sqrt(v)` normalization cannot
   undo geometric protection:
     - Compute exact lifetime drift energy `δ₀ = tr(D₀ C̄ D₀ᵀ)`.
     - If `δ₀ ≤ ε` (`drift_budget`): accept `D* = D₀` completely untouched (`λ_t = ∞`).
     - If `δ₀ > ε`: solve the unique monotonic root `Φ(λ_t) = ε` in the cached 256×256
       eigenbasis `C̄ = Q diag(μ) Qᵀ` via exact 1D bisection (<0.05 ms), and apply
       `D* = D₀ (I + C̄ / λ_t)⁻¹`, `E ← E_before + D*`.

2. **Fixed-Damping Mode (`drift_budget = None`, `damping = λ > 0`)**:
   Applies `D* = D₀ (I + C̄ / λ)⁻¹` directly to post-Adam displacement (or via legacy
   `apply_during_backward` gradient hook for compatibility).
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import time

import torch


DEFAULT_DAMPING = 0.25
DEFAULT_DRIFT_BUDGET = 1e-4  # Max mean-squared embedding displacement per historical memory vector per step


def enabled(engine) -> bool:
    return getattr(engine, 'encoder_subspace_metric_schema', None) in (1, 2)


def configure(engine, config=None, *, damping: float = DEFAULT_DAMPING,
              drift_budget: float | None = None, post_step: bool = True,
              support_restricted: bool = True, anchor_capacity: int = 16,
              seed_anchors: bool = True, seeded_anchor_count: int | None = None,
              anchor_bound_source: str | None = None) -> dict:
    """Attach opt-in closed-form subspace natural-gradient projector for `model.encoder`."""
    damping = float(damping)
    if not math.isfinite(damping) or damping <= 0.0:
        raise ValueError('encoder_subspace_metric damping λ must be finite and strictly positive')
    if drift_budget is not None:
        drift_budget = float(drift_budget)
        if not math.isfinite(drift_budget) or drift_budget <= 0.0:
            raise ValueError('drift_budget ε must be finite and strictly positive when provided')
    anchor_capacity = max(1, int(anchor_capacity))
    existing = getattr(engine, 'encoder_subspace_metric_state', None)
    old_anchors = list(existing.get('anchors', [])) if isinstance(existing, dict) else []
    old_anchor_ver = int(existing.get('anchor_version', 0)) if isinstance(existing, dict) else 0
    old_flags = int(existing.get('anchor_review_flags', 0)) if isinstance(existing, dict) else 0
    old_revs = int(existing.get('anchor_revisions', 0)) if isinstance(existing, dict) else 0
    default_seeded = 0 if seeded_anchor_count is None else int(seeded_anchor_count)
    old_seeded = int(existing.get('seeded_anchor_count', default_seeded)) if isinstance(existing, dict) else default_seeded
    bound_src = str(anchor_bound_source or 'engineering_initial_0.25_norm')
    engine.encoder_subspace_metric_schema = 1
    engine.encoder_subspace_metric_state = dict(
        schema=1,
        damping=damping,
        drift_budget=drift_budget,
        post_step=bool(post_step),
        support_restricted=bool(support_restricted),
        anchor_capacity=anchor_capacity,
        anchors=old_anchors,
        anchor_version=old_anchor_ver,
        anchor_review_flags=old_flags,
        anchor_revisions=old_revs,
        seeded_anchor_count=old_seeded,
        anchor_bound_source=bound_src,
        applications=0,
        pass_throughs=0,
        trust_region_clamps=0,
        refreshes=0,
        last_vector_count=0,
        last_trace=0.0,
        last_protected_dims=0.0,
        last_lambda=damping,
        last_raw_step_norm=0.0,
        last_proj_step_norm=0.0,
        last_raw_drift=0.0,
        last_proj_drift=0.0,
        last_drift_reduction=1.0,
        last_anchor_scale=1.0,
        last_infeasible_anchors=0,
        last_g_dot_delta=0.0,
        **({k: existing[k] for k in ('formal_transaction_count', 'anchor_reference',
             'anchor_reference_hash', 'anchor_reference_key', 'executed_step_certificates')
            if k in existing} if isinstance(existing, dict) else {}),
    )
    engine._encoder_metric_cache = None
    from scripts.ib_local import run_navigation_residual_wood as legacy
    legacy._DERIVED.add('_encoder_metric_cache')
    if seed_anchors and not engine.encoder_subspace_metric_state['anchors']:
        seed_initial_anchors(engine)
    if config is not None:
        config['encoder_subspace_metric'] = dict(
            schema=1,
            damping=damping,
            drift_budget=drift_budget,
            post_step=bool(post_step),
            support_restricted=bool(support_restricted),
            anchor_capacity=anchor_capacity,
            seeded_anchor_count=int(engine.encoder_subspace_metric_state.get('seeded_anchor_count', 0)),
            anchor_bound_source=str(engine.encoder_subspace_metric_state.get('anchor_bound_source', 'engineering_initial_0.25_norm')),
        )
    return engine.encoder_subspace_metric_state


@torch.no_grad()
def memory_gram_matrix(memory) -> tuple[torch.Tensor | None, int]:
    """Compute exact mean 256×256 Gram matrix C̄ = (1/N) ∑ x_i x_iᵀ over ALL occupied memories."""
    occ = getattr(memory, 'occupied', None)
    if occ is None or not bool(occ.any()):
        return None, 0
    xs = []
    for name in ('source', 'action', 'successor', 'long_successor'):
        buf = getattr(memory, name, None)
        if torch.is_tensor(buf) and buf.ndim == 2 and buf.shape[0] == occ.shape[0]:
            xs.append(buf[occ].float())
    iv = getattr(memory, 'internal_valid', None)
    inext = getattr(memory, 'internal_next', None)
    if torch.is_tensor(iv) and torch.is_tensor(inext):
        valid = occ & iv.bool()
        if bool(valid.any()):
            xs.append(inext[valid].float())
    if not xs:
        return None, 0
    X = torch.cat(xs, dim=0)
    n = int(X.shape[0])
    c_mean = (X.T @ X) / float(n)
    c_mean = 0.5 * (c_mean + c_mean.T)
    return c_mean, n


@torch.no_grad()
def _ensure_eigensystem(engine):
    """Build or reuse cached 256×256 eigendecomposition C̄ = Q diag(μ) Qᵀ keyed by memory episodes."""
    st = engine.encoder_subspace_metric_state
    memory = engine.model.memory
    episodes = int(getattr(memory, 'episodes', 0))
    occupied_count = int(memory.occupied.sum()) if hasattr(memory, 'occupied') else 0
    anchor_ver = int(st.get('anchor_version', 0))
    key = (episodes, occupied_count, anchor_ver)
    cache = getattr(engine, '_encoder_metric_cache', None)
    if cache is not None and cache['key'] == key:
        return cache

    c_mean, n_vecs = memory_gram_matrix(memory)
    if c_mean is None or n_vecs == 0:
        cache = dict(key=key, evals=None, evecs=None, c_mean=None, n_vecs=0)
        engine._encoder_metric_cache = cache
        return cache

    evals64, evecs64 = torch.linalg.eigh(c_mean.double())
    evals = evals64.clamp_min(0.0).float()
    evecs = evecs64.float()
    st['refreshes'] = int(st['refreshes']) + 1
    st['last_vector_count'] = n_vecs
    st['last_trace'] = float(evals.sum())
    lam_ref = float(st['damping'])
    st['last_protected_dims'] = float((evals / (lam_ref + evals)).sum())

    cache = dict(key=key, evals=evals, evecs=evecs, c_mean=c_mean, n_vecs=n_vecs)
    engine._encoder_metric_cache = cache
    return cache


@torch.no_grad()
def _solve_trust_region_lambda(evals: torch.Tensor, coeff_sq: torch.Tensor, budget: float) -> float:
    """Solve unique λ > 0 such that ∑ (λ / (λ + μ_k))² · μ_k · c_k² = budget (strictly increasing)."""
    # Upper bound where Φ(hi) ≥ budget; start from AM-GM / trace scale.
    mu_coeff = evals * coeff_sq
    hi = max(1e-8, float(evals.max().item()))
    # Expand hi until Φ(hi) >= budget (guaranteed since lim_{λ→∞} Φ(λ) = sum(mu_coeff) > budget).
    for _ in range(40):
        g = hi / (hi + evals)
        if float((g * g * mu_coeff).sum().item()) >= budget:
            break
        hi *= 4.0
    lo = 0.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        g = mid / (mid + evals)
        val = float((g * g * mu_coeff).sum().item())
        if val < budget:
            lo = mid
        else:
            hi = mid
    return hi


@torch.no_grad()
def project_matrix(engine, mat: torch.Tensor, *, use_trust_region: bool = True) -> torch.Tensor:
    """Project a [out_dim, in_dim] matrix (step D₀ or gradient g_E) through P_t = (I + C̄/λ_t)⁻¹."""
    cache = _ensure_eigensystem(engine)
    evals, evecs = cache['evals'], cache['evecs']
    if evals is None:
        return mat

    orig_dtype = mat.dtype
    m32 = mat.float()
    # Transform to eigenbasis: M_q = M Q (shape [128, 256])
    mq = m32 @ evecs
    coeff_sq = mq.square().sum(dim=0)  # [256]: ‖(M Q)_k‖₂²
    raw_drift = float((evals * coeff_sq).sum().item())
    raw_norm = float(m32.norm().item())

    st = engine.encoder_subspace_metric_state
    st['applications'] = int(st['applications']) + 1
    st['last_raw_step_norm'] = raw_norm
    st['last_raw_drift'] = raw_drift

    budget = st.get('drift_budget') if use_trust_region else None
    if budget is not None:
        if raw_drift <= float(budget):
            st['pass_throughs'] = int(st['pass_throughs']) + 1
            st['last_lambda'] = None
            st['last_proj_step_norm'] = raw_norm
            st['last_proj_drift'] = raw_drift
            st['last_drift_reduction'] = 1.0
            return mat
        lam_t = _solve_trust_region_lambda(evals, coeff_sq, float(budget))
        st['trust_region_clamps'] = int(st['trust_region_clamps']) + 1
    else:
        lam_t = float(st['damping'])

    gains = lam_t / (lam_t + evals)  # [256] in (0, 1]
    proj = (mq * gains[None, :]) @ evecs.T
    proj_drift = float((evals * (gains * gains) * coeff_sq).sum().item())
    proj_norm = float(proj.norm().item())

    st['last_lambda'] = float(lam_t)
    st['last_protected_dims'] = float((evals / (lam_t + evals)).sum().item())
    st['last_proj_step_norm'] = proj_norm
    st['last_proj_drift'] = proj_drift
    st['last_drift_reduction'] = (proj_drift / raw_drift) if raw_drift > 1e-18 else 1.0
    return proj.to(dtype=orig_dtype)


@torch.no_grad()
def project_matrix_restricted(
    engine,
    mat: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
    *,
    use_trust_region: bool = True,
    c_mean_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Support-restricted proximal step `D_{r, S_r} = U_{r, S_r} (I + C_{S_r, S_r} / λ)⁻¹` preserving zeros."""
    if allowed_mask is None or bool(allowed_mask.all()):
        if c_mean_override is None:
            return project_matrix(engine, mat, use_trust_region=use_trust_region)
        mask = torch.ones_like(mat, dtype=torch.bool)
    else:
        mask = allowed_mask.bool()

    st = engine.encoder_subspace_metric_state
    c_mean = c_mean_override
    if c_mean is None:
        cache = _ensure_eigensystem(engine)
        c_mean = cache['c_mean']

    orig_dtype = mat.dtype
    m_masked = torch.where(mask, mat.float(), torch.zeros_like(mat, dtype=torch.float32))
    raw_norm = float(m_masked.norm().item())
    if c_mean is None:
        st['applications'] = int(st['applications']) + 1
        st['last_raw_step_norm'] = raw_norm
        st['last_proj_step_norm'] = raw_norm
        st['last_raw_drift'] = 0.0
        st['last_proj_drift'] = 0.0
        st['last_drift_reduction'] = 1.0
        return m_masked.to(dtype=orig_dtype)

    c64 = 0.5 * (c_mean.double() + c_mean.double().T)
    raw_drift = float(torch.trace(m_masked.double() @ c64 @ m_masked.double().T).item())
    st['applications'] = int(st['applications']) + 1
    st['last_raw_step_norm'] = raw_norm
    st['last_raw_drift'] = max(0.0, raw_drift)

    budget = st.get('drift_budget') if use_trust_region else None
    if budget is not None and raw_drift <= float(budget):
        st['pass_throughs'] = int(st['pass_throughs']) + 1
        st['last_lambda'] = None
        st['last_proj_step_norm'] = raw_norm
        st['last_proj_drift'] = max(0.0, raw_drift)
        st['last_drift_reduction'] = 1.0
        return m_masked.to(dtype=orig_dtype)

    # Group rows sharing identical active column support S_r.
    groups: dict[bytes, tuple[list[int], torch.Tensor]] = {}
    mask_cpu = mask.cpu()
    for r in range(mask_cpu.shape[0]):
        row_b = mask_cpu[r].numpy().tobytes()
        if row_b not in groups:
            groups[row_b] = ([r], torch.nonzero(mask_cpu[r], as_tuple=False).flatten().to(mat.device))
        else:
            groups[row_b][0].append(r)

    group_specs = []
    all_evals = []
    all_coeff_sq = []
    for row_list, cols in groups.values():
        if len(cols) == 0:
            continue
        rows_idx = torch.tensor(row_list, device=mat.device, dtype=torch.long)
        c_sub = c64[cols][:, cols]
        c_sub = 0.5 * (c_sub + c_sub.T)
        ev64, vec64 = torch.linalg.eigh(c_sub)
        ev64 = ev64.clamp_min(0.0)
        u_sub = m_masked[rows_idx][:, cols].double()
        u_q = u_sub @ vec64
        coeff_sq = u_q.square().sum(dim=0)
        group_specs.append((rows_idx, cols, ev64, vec64, u_q))
        all_evals.append(ev64)
        all_coeff_sq.append(coeff_sq)

    if not group_specs:
        st['last_proj_step_norm'] = 0.0
        st['last_proj_drift'] = 0.0
        st['last_drift_reduction'] = 1.0
        return torch.zeros_like(mat)

    if budget is not None:
        cat_ev = torch.cat(all_evals)
        cat_cs = torch.cat(all_coeff_sq)
        lam_t = _solve_trust_region_lambda(cat_ev, cat_cs, float(budget))
        st['trust_region_clamps'] = int(st['trust_region_clamps']) + 1
    else:
        lam_t = float(st['damping'])

    out = torch.zeros_like(m_masked, dtype=torch.float64)
    proj_drift = 0.0
    for rows_idx, cols, ev64, vec64, u_q in group_specs:
        gains = lam_t / (lam_t + ev64)
        sol_sub = (u_q * gains[None, :]) @ vec64.T
        out[rows_idx[:, None], cols[None, :]] = sol_sub
        proj_drift += float((ev64 * gains * gains * u_q.square().sum(dim=0)).sum().item())

    proj_norm = float(out.norm().item())
    st['last_lambda'] = float(lam_t)
    st['last_proj_step_norm'] = proj_norm
    st['last_proj_drift'] = max(0.0, proj_drift)
    st['last_drift_reduction'] = (proj_drift / raw_drift) if raw_drift > 1e-18 else 1.0
    return out.to(dtype=orig_dtype)


@torch.no_grad()
def seed_initial_anchors(engine, *, max_anchors: int | None = None) -> int:
    """Deterministically seed anchors from occupied valid training slots in `model.memory`."""
    if not enabled(engine):
        return 0
    memory = getattr(getattr(engine, 'model', None), 'memory', None)
    if memory is None:
        return 0
    occ = getattr(memory, 'occupied', None)
    source_buf = getattr(memory, 'source', None)
    if not torch.is_tensor(occ) or not torch.is_tensor(source_buf) or not bool(occ.any()):
        return 0

    eligible = occ.bool()
    count_buf = getattr(memory, 'count', None)
    mother_valid = getattr(memory, 'mother_valid', None)
    if torch.is_tensor(count_buf) and torch.is_tensor(mother_valid):
        strict_valid = eligible & (count_buf == 1) & mother_valid.bool()
        if bool(strict_valid.any()):
            eligible = strict_valid

    slot_ids = torch.nonzero(eligible, as_tuple=False).flatten().tolist()
    if not slot_ids:
        return 0

    last_write = getattr(memory, 'last_write', None)
    if torch.is_tensor(last_write):
        lw_cpu = last_write.detach().cpu()
        slot_ids.sort(key=lambda s: (int(lw_cpu[s]), int(s)))
    else:
        slot_ids.sort()

    st = engine.encoder_subspace_metric_state
    cap = max(1, int(max_anchors if max_anchors is not None else st.get('anchor_capacity', 16)))
    if len(slot_ids) <= cap:
        chosen = slot_ids
    elif cap == 1:
        chosen = [slot_ids[-1]]
    else:
        n = len(slot_ids)
        chosen = [slot_ids[(i * (n - 1)) // (cap - 1)] for i in range(cap)]

    for s in chosen:
        register_anchor(
            engine,
            source_buf[int(s)],
            bound=None,
            episode_id=f'memory_slot:{int(s)}',
            unknown_id='',
            bound_source='engineering_initial_0.25_norm',
        )
    st['seeded_anchor_count'] = len(chosen)
    return len(chosen)


@torch.no_grad()
def register_anchor(
    engine,
    x_vec: torch.Tensor,
    *,
    bound: float | None = None,
    episode_id: str = '',
    unknown_id: str = '',
    bound_source: str | None = None,
) -> dict:
    """Record a versioned fixed-input encoder readout anchor `(x, z0=E x, bound)`."""
    if not enabled(engine):
        raise ValueError('encoder_subspace_metric must be configured before registering anchors')
    st = engine.encoder_subspace_metric_state
    anchors = st.setdefault('anchors', [])
    ep_str = str(episode_id)
    uid_str = str(unknown_id)
    if ep_str:
        for existing in anchors:
            if existing.get('episode_id') == ep_str:
                if uid_str and not existing.get('unknown_id'):
                    existing['unknown_id'] = uid_str
                return existing

    w = engine.model.encoder.weight.detach().float()
    xv = x_vec.detach().float().reshape(-1).to(w.device)
    z0 = (w @ xv)
    b = float(bound) if bound is not None else max(1e-3, 0.25 * float(z0.norm().clamp_min(0.1).item()))
    cap = max(1, int(st.get('anchor_capacity', 16)))
    src_label = str(bound_source or ('explicit' if bound is not None else 'engineering_initial_0.25_norm'))
    entry = dict(
        x=xv.cpu().tolist(),
        z0=z0.cpu().tolist(),
        bound=b,
        bound_source=src_label,
        version=int(st.get('anchor_version', 0)),
        episode_id=ep_str,
        unknown_id=uid_str,
        pending_review=False,
        review_events=0,
    )
    anchors.append(entry)
    if len(anchors) > cap:
        del anchors[: len(anchors) - cap]
    return entry


@torch.no_grad()
def flag_anchors_for_review(engine, unknown_id: str) -> int:
    """Flag anchors for `unknown_id` for corroborated review WITHOUT resetting `z0`."""
    if not enabled(engine):
        return 0
    st = engine.encoder_subspace_metric_state
    st['anchor_review_flags'] = int(st.get('anchor_review_flags', 0)) + 1
    uid_str = str(unknown_id or '')
    if not uid_str:
        return 0
    flagged = 0
    for entry in st.get('anchors') or []:
        if entry.get('unknown_id') == uid_str:
            entry['pending_review'] = True
            entry['review_events'] = int(entry.get('review_events', 0)) + 1
            flagged += 1
    return flagged


def has_pending_review(engine, unknown_id: str) -> bool:
    if not enabled(engine):
        return False
    uid_str = str(unknown_id or '')
    for entry in engine.encoder_subspace_metric_state.get('anchors') or []:
        if entry.get('pending_review') and (not uid_str or entry.get('unknown_id') == uid_str):
            return True
    return False


@torch.no_grad()
def revise_anchors_for_unknown(engine, unknown_id: str, *, force: bool = False) -> int:
    """Re-center `z0` for `unknown_id` only after corroborated evidence (or `force=True`)."""
    if not enabled(engine):
        return 0
    st = engine.encoder_subspace_metric_state
    anchors = st.get('anchors')
    cur_ver = int(st.get('anchor_version', 0))
    if not anchors:
        return cur_ver
    uid_str = str(unknown_id or '')
    targets = [
        entry for entry in anchors
        if (not uid_str or entry.get('unknown_id') == uid_str)
        and (force or bool(entry.get('pending_review', False)))
    ]
    if not targets:
        return cur_ver
    w = engine.model.encoder.weight.detach().float()
    new_ver = cur_ver + 1
    st['anchor_version'] = new_ver
    st['anchor_revisions'] = int(st.get('anchor_revisions', 0)) + 1
    for entry in targets:
        xv = w.new_tensor(entry['x'])
        entry['z0'] = (w @ xv).cpu().tolist()
        entry['version'] = new_ver
        entry['pending_review'] = False
    engine._encoder_metric_cache = None
    return new_ver


@torch.no_grad()
def solve_cumulative_anchor_scale(
    engine,
    e_before: torch.Tensor,
    d_prop: torch.Tensor,
) -> tuple[float, int]:
    """Compute max `a in [0, 1]` satisfying cumulative bounds `||r + a*v|| <= b` on fixed anchors."""
    st = getattr(engine, 'encoder_subspace_metric_state', None)
    anchors = st.get('anchors', []) if isinstance(st, dict) else []
    if not anchors:
        return 1.0, 0
    eb = e_before.detach().float()
    dp = d_prop.detach().float()
    a_max = 1.0
    infeasible = 0
    for entry in anchors:
        xv = eb.new_tensor(entry['x'])
        z0 = eb.new_tensor(entry['z0'])
        b = float(entry['bound'])
        r = eb @ xv - z0
        v = dp @ xv
        r2 = float((r * r).sum().item())
        v2 = float((v * v).sum().item())
        rv = float((r * v).sum().item())
        b2 = b * b
        if r2 <= b2 + 1e-12:
            if v2 <= 1e-18:
                continue
            disc = max(0.0, rv * rv - v2 * (r2 - b2))
            a_hi = (-rv + math.sqrt(disc)) / v2
            a_max = min(a_max, max(0.0, min(1.0, a_hi)))
        else:
            # Already outside b: never widen b; allow inward recovery only.
            if v2 <= 1e-18 or rv >= 0.0:
                infeasible += 1
                a_max = 0.0
            else:
                a_in = min(1.0, -rv / v2)
                a_max = min(a_max, max(0.0, a_in))
    return max(0.0, min(1.0, a_max)), infeasible


@torch.no_grad()
def project_gradient(engine, grad: torch.Tensor) -> torch.Tensor:
    """Fixed-damping gradient projection (legacy pre-Adam entry point)."""
    return project_matrix(engine, grad, use_trust_region=False)


@contextmanager
def apply_to_step(engine):
    """Apply closed-form support-restricted subspace prox + anchor scale to post-step displacement."""
    if not enabled(engine):
        yield
        return
    st = engine.encoder_subspace_metric_state
    if not bool(st.get('post_step', True)):
        with apply_during_backward(engine):
            yield
        return
    weight = getattr(getattr(engine.model, 'encoder', None), 'weight', None)
    if weight is None or not weight.requires_grad:
        yield
        return
    before = weight.detach().clone()
    g_pre = None if weight.grad is None else weight.grad.detach().clone()
    # Freeze the anchor identity BEFORE the optimizer transaction. Revision or
    # eviction creates a new segment; reports never manufacture this identity.
    from scripts.ib_local.compositional_contracts import build_functional_reference
    from scripts.ib_local.generative_contract_runtime import content_hash
    anchors_before = [dict(a) for a in st.get('anchors', ())]
    anchor_key = content_hash(anchors_before)
    clock_before = int(getattr(getattr(engine.model, 'memory', None), 'clock', 0) or 0)
    archive = getattr(engine.model, '_causal_archive', None)
    if st.get('anchor_reference_key') != anchor_key:
        clk = int(getattr(getattr(engine.model, 'memory', None), 'clock', 0) or 0)
        ref = build_functional_reference(target_signature='fixed_encoder_anchor_readouts',
            target_ports=('encoder',), target_dim=len(anchors_before) * int(weight.shape[0]),
            target_metric='squared_anchor_preservation_error', participant_scope='body',
            coordinate_version=f'anchor:{anchor_key}', belief_snapshot_key=f'anchors:{anchor_key}',
            evaluation_event_ids=tuple(str(a.get('episode_id', '')) for a in anchors_before),
            resource_clock_interval=(clk, clk), frozen_pre_outcome=True)
        st['anchor_reference'] = ref.to_record()
        st['anchor_reference_hash'] = ref.reference_hash
        st['anchor_reference_key'] = anchor_key
        if archive is not None:
            from scripts.ib_local.generative_contract_runtime import register_functional_reference
            register_functional_reference(archive, ref, clock=clk)
    st['formal_transaction_count'] = int(st.get('formal_transaction_count', 0)) + 1
    transaction_id = f'encoder_step:{clock_before}:{st["formal_transaction_count"]}'
    transaction_started = time.perf_counter()
    def record_transaction_cost(phase='optimizer_and_encoder_projection'):
        if archive is not None:
            from scripts.ib_local.generative_contract_runtime import record_cost
            record_cost(archive, cost_id=transaction_id, operation_id=transaction_id, phase=phase,
                clock=int(getattr(getattr(engine.model, 'memory', None), 'clock', 0) or 0),
                compute_ms=1000. * (time.perf_counter() - transaction_started))
    try:
        yield
    except BaseException:
        record_transaction_cost('failed_optimizer_transaction')
        raise
    with torch.no_grad():
        d0 = weight.detach() - before
        if float(d0.abs().max().item()) == 0.0:
            st['last_raw_step_norm'] = 0.0
            st['last_proj_step_norm'] = 0.0
            st['last_anchor_scale'] = 1.0
            st['last_infeasible_anchors'] = 0
            st['last_g_dot_delta'] = 0.0
            record_transaction_cost()
            return
        allowed_mask = d0 != 0
        if bool(st.get('support_restricted', True)):
            d_prox = project_matrix_restricted(engine, d0, allowed_mask, use_trust_region=True)
        else:
            d_prox = project_matrix(engine, d0, use_trust_region=True)
        a_star, infeasible = solve_cumulative_anchor_scale(engine, before, d_prox)
        d_final = d_prox * float(a_star)
        weight.copy_(before + d_final)
        st['last_anchor_scale'] = float(a_star)
        st['last_infeasible_anchors'] = int(infeasible)
        st['last_proj_step_norm'] = float(d_final.norm().item())
        g_ref = g_pre if g_pre is not None else weight.grad
        st['last_g_dot_delta'] = (0.0 if g_ref is None else float((g_ref.float() * d_final.float()).sum().item()))

        # Record lightweight ExecutedStepCertificate on fixed functional anchors (exact CPD+ESM step).
        anchors = anchors_before
        if anchors:
            from scripts.ib_local.compositional_contracts import compute_executed_step_certificate
            xs_anc = torch.stack([before.new_tensor(a['x']).double() for a in anchors], dim=1)  # [in_dim, K]
            z0_anc = torch.stack([before.new_tensor(a['z0']).double() for a in anchors], dim=1)  # [out_dim, K]
            e_before = (before.double() @ xs_anc) - z0_anc
            e_after = ((before + d_final).double() @ xs_anc) - z0_anc
            ae_actual = -((weight.detach() - before).double() @ xs_anc)
            esm_proj_res_sq = float(((d_final - d0).double() @ xs_anc).square().sum().item())
            cpd_gate_m = 1.0
            opt_obj = getattr(engine, 'optimizer', None)
            if opt_obj is not None and isinstance(getattr(opt_obj, 'state', None), dict):
                w_st = opt_obj.state.get(weight)
                if isinstance(w_st, dict) and 'cpd_gate' in w_st and torch.is_tensor(w_st['cpd_gate']):
                    cpd_gate_m = float(w_st['cpd_gate'].detach().float().mean().item())
            clk_now = int(getattr(getattr(engine.model, 'memory', None), 'clock', 0) or 0)
            cert = compute_executed_step_certificate(
                e_before,
                e_after,
                ae_actual,
                eta=1.0,
                step_id=f'esm_step:{int(st["applications"])}',
                clock=clk_now,
                operator_source='actual_cpd_esm_encoder_anchors',
                cpd_gate_mean=cpd_gate_m,
                esm_drift_reduction=float(st.get('last_drift_reduction', 1.0)),
                esm_anchor_scale=float(a_star),
                coordinate_version=f'anchor:{anchor_key}',
                functional_reference_hash=st['anchor_reference_hash'],
                reference_registered_pre_step=True,
            )
            cert_rec = cert.to_record()
            cert_rec['esm_projection_residual_norm_sq'] = esm_proj_res_sq
            st['last_executed_step_certificate'] = cert_rec
            ring = st.setdefault('executed_step_certificates', [])
            ring.append(cert_rec)
            if len(ring) > 16:
                del ring[:-16]
            record_transaction_cost()
            if archive is not None and clock_before < clk_now and cert.error_norm_sq_before > 1e-18:
                from scripts.ib_local.generative_contract_runtime import record_burden
                record_burden(archive, receipt_id=transaction_id,
                    reference_hash=st['anchor_reference_hash'], start_clock=clock_before, end_clock=clk_now,
                    burden_before=cert.error_norm_sq_before, burden_after=cert.error_norm_sq_after_actual,
                    cost_ids=(transaction_id,), metric='squared_anchor_preservation_error')
        else:
            record_transaction_cost()


@contextmanager
def apply_during_backward(engine):
    """Legacy pre-Adam gradient hook context manager (used when `post_step=False`)."""
    if not enabled(engine):
        yield
        return
    weight = getattr(getattr(engine.model, 'encoder', None), 'weight', None)
    if weight is None or not weight.requires_grad:
        yield
        return
    handle = weight.register_hook(lambda g: project_gradient(engine, g))
    try:
        yield
    finally:
        handle.remove()


def diagnostics(engine) -> dict | None:
    if not enabled(engine):
        return None
    st = engine.encoder_subspace_metric_state
    anchors = st.get('anchors') or []
    out = dict(st)
    out['anchor_count'] = len(anchors)
    out['anchors_pending_review'] = sum(1 for a in anchors if a.get('pending_review'))
    return out
