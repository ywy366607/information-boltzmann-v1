"""Use verified causal revisions and choice-sensitive contrast in the existing linear response readout."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from scripts.ib_local.revision_rules import Revision, revision_of


@dataclass(frozen=True)
class ChoiceContrast:
    source: torch.Tensor
    chosen_action: torch.Tensor
    runner_action: torch.Tensor
    actual_target: torch.Tensor
    full_runner: torch.Tensor
    momentum: torch.Tensor | None = None
    reward_valid: torch.Tensor | None = None
    state: object | None = None
    slow_pair: tuple[float, float] = (0.0, 0.0)
    full_pair: tuple[float, float] = (0.0, 0.0)
    agreed: bool = False


@dataclass(frozen=True)
class ResponseWrite:
    source: torch.Tensor
    action: torch.Tensor
    active: tuple[int, ...]
    target: torch.Tensor
    scale: torch.Tensor
    covariance: tuple[torch.Tensor | None, ...]
    choice: ChoiceContrast | None = None
    write_mode: str = 'coupled'
    delayed: tuple | None = None
    raw_targets: torch.Tensor | None = None
    fallback: ResponseWrite | None = None
    outcomes: torch.Tensor | None = None


def prepare(facts, distributions, active, *, choice=None, write_mode: str = 'coupled',
            delayed=None) -> ResponseWrite:
    selected = [distributions[i] for i in active]
    parsed_choice = None
    if isinstance(choice, ChoiceContrast):
        parsed_choice = choice
    elif isinstance(choice, dict):
        parsed_choice = ChoiceContrast(
            source=choice['source'].detach().reshape(1, -1),
            chosen_action=choice['chosen_action'].detach().reshape(1, -1),
            runner_action=choice['runner_action'].detach().reshape(1, -1),
            actual_target=choice['actual_target'].detach().reshape(1, -1),
            full_runner=choice['full_runner'].detach().reshape(1, -1),
            momentum=(None if choice.get('momentum') is None else choice['momentum'].detach().reshape(1, -1)),
            reward_valid=(None if choice.get('reward_valid') is None else choice['reward_valid'].detach()),
            state=choice.get('state'),
            slow_pair=tuple(choice.get('slow_pair', (0.0, 0.0))),
            full_pair=tuple(choice.get('full_pair', (0.0, 0.0))),
            agreed=bool(choice.get('agreed', False)),
        )
    outcomes = (torch.cat([facts[i].outcome.detach().reshape(1, -1) for i in active])
                if active and all(hasattr(facts[i], 'outcome') and torch.is_tensor(facts[i].outcome) for i in active)
                else None)
    return ResponseWrite(
        source=torch.cat([fact.source.detach().reshape(1, -1) for fact in facts]),
        action=torch.cat([fact.action.detach().reshape(1, -1) for fact in facts]),
        active=tuple(active),
        target=torch.cat([d['mean'].detach() for d in selected]),
        scale=torch.cat([d['scale2'].detach().expand_as(d['mean']) for d in selected]),
        covariance=tuple(d['scale_matrix'].detach() if 'scale_matrix' in d else None
                         for d in selected),
        choice=parsed_choice,
        write_mode=write_mode,
        delayed=delayed,
        raw_targets=(None if delayed is None else torch.cat([
            facts[i].outcome.detach().reshape(1, -1) for i in active
        ])),
        outcomes=outcomes,
    )


def _project_design(inputs: torch.Tensor, protected: torch.Tensor, cols: torch.Tensor, eps: float) -> torch.Tensor:
    design = inputs[:, cols]
    if protected.numel():
        old = protected[:, cols]
        _, singular, basis = torch.linalg.svd(old, full_matrices=False)
        if singular.numel() and bool(singular[0] > 0):
            span = basis[singular > eps * max(old.shape) * singular[0]]
            design = design - (design @ span.T) @ span
    return design


def _outcome_cluster_weights(target: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency Euclidean branch weights so rare causal branches are not swamped."""
    k = int(target.shape[0])
    if k < 2:
        return torch.ones(k, device=target.device, dtype=target.dtype)
    t = target.float()
    d2 = torch.cdist(t, t).square()
    max_d2 = float(d2.max().item())
    if max_d2 <= 1e-4:
        return torch.ones(k, device=target.device, dtype=target.dtype)
    thresh = 0.25 * max_d2
    seeds: list[int] = []
    assign: list[int] = []
    for i in range(k):
        cid = None
        for c_idx, seed_idx in enumerate(seeds):
            if float(d2[i, seed_idx].item()) <= thresh:
                cid = c_idx
                break
        if cid is None:
            cid = len(seeds)
            seeds.append(i)
        assign.append(cid)
    n_clusters = len(seeds)
    if n_clusters <= 1:
        return torch.ones(k, device=target.device, dtype=target.dtype)
    counts = [assign.count(c) for c in range(n_clusters)]
    raw_w = torch.tensor(
        [max(0.25, min(4.0, k / (n_clusters * counts[c]))) for c in assign],
        device=target.device, dtype=target.dtype,
    )
    return raw_w * (k / raw_w.sum().clamp_min(1e-8))


def coupled_direction(inputs, residual, protected, support, ridge, *, mode: str = 'coupled',
                      weights: torch.Tensor | None = None):
    """Ridge fit in each allowed row, with zero response on protected inputs."""
    update = torch.zeros_like(support, dtype=inputs.dtype)
    patterns, groups = torch.unique(support, dim=0, return_inverse=True)
    eps = torch.finfo(inputs.dtype).eps
    tiny = torch.finfo(inputs.dtype).tiny
    sqrt_w = (None if weights is None else
              weights.detach().to(device=inputs.device, dtype=inputs.dtype).clamp_min(tiny).sqrt()[:, None])
    for i, mask in enumerate(patterns):
        cols = mask.nonzero(as_tuple=True)[0]
        if cols.numel() == 0:
            continue
        rows = (groups == i).nonzero(as_tuple=True)[0]
        # Project BEFORE row-scaling so orthogonality to `protected` holds identically.
        design = _project_design(inputs, protected, cols, eps)
        energy = inputs[:, cols].square().sum(dim=1).mean()
        if not bool(design.square().sum() > (eps * max(inputs.shape))**2 * energy):
            continue
        w_design = design if sqrt_w is None else design * sqrt_w
        w_res = residual[:, rows] if sqrt_w is None else residual[:, rows] * sqrt_w
        if mode == 'diagonal':
            # Same Z-orthogonal design, same support, diagonal feature normalization only.
            diag = (w_design.square().sum(dim=0) + ridge * energy).clamp_min(tiny)
            grad = w_res.T @ w_design
            update[rows[:, None], cols] = grad / diag[None, :]
        else:
            gram = w_design @ w_design.T
            gram.diagonal().add_((ridge * energy).clamp_min(tiny))
            solved = torch.linalg.solve(gram, w_design)
            update[rows[:, None], cols] = w_res.T @ solved
    return update


def choice_direction(pair_inputs, grad_pair, protected, support, ridge, *, mode: str = 'coupled'):
    """Choice-sensitivity direction per allowed row mask, orthogonal to protected inputs."""
    update = torch.zeros_like(support, dtype=pair_inputs.dtype)
    patterns, groups = torch.unique(support, dim=0, return_inverse=True)
    eps = torch.finfo(pair_inputs.dtype).eps
    tiny = torch.finfo(pair_inputs.dtype).tiny
    for i, mask in enumerate(patterns):
        cols = mask.nonzero(as_tuple=True)[0]
        if cols.numel() == 0:
            continue
        rows = (groups == i).nonzero(as_tuple=True)[0]
        design = _project_design(pair_inputs, protected, cols, eps)
        energy = pair_inputs[:, cols].square().sum(dim=1).mean().clamp_min(tiny)
        if not bool(design.square().sum() > (eps * max(pair_inputs.shape))**2 * energy):
            continue
        if mode == 'diagonal':
            diag = (design.square().sum(dim=0) + ridge * energy).clamp_min(tiny)
            raw = grad_pair[:, rows].T @ design
            update[rows[:, None], cols] = raw / diag[None, :]
        else:
            gram = design @ design.T
            gram.diagonal().add_((ridge * energy).clamp_min(tiny))
            solved = torch.linalg.solve(gram, design)
            update[rows[:, None], cols] = grad_pair[:, rows].T @ solved
    return update


def _eval_pair_values(engine, model, choice: ChoiceContrast, src2: torch.Tensor, act2: torch.Tensor,
                      mom2: torch.Tensor | None, resp_template: dict, y_pair: torch.Tensor) -> torch.Tensor:
    from scripts.ib_local.causal_relation_program import compose

    resp = dict(resp_template, mean=y_pair)
    path = compose(model, choice.state, src2, act2, ridge=engine.relation_ridge,
                   reward_valid=choice.reward_valid, momentum=mom2, response_read=resp)
    return engine.gamma * path['value']


def _choice_sensitivity(engine, model, choice: ChoiceContrast, prior_pair: torch.Tensor,
                        w_cur: torch.Tensor, bias: torch.Tensor | None, ridge: torch.Tensor,
                        *, rebind_runner=False) -> dict | None:
    from scripts.ib_local.slow_response_read import slow_response

    if choice.state is None or choice.reward_valid is None:
        return None
    src2 = torch.cat((choice.source, choice.source), dim=0)
    act2 = torch.cat((choice.chosen_action, choice.runner_action), dim=0)
    mom2 = None if choice.momentum is None else choice.momentum.expand(2, -1)
    with torch.no_grad():
        resp_template = slow_response(model, src2, act2, mom2, engine.relation_ridge)
        y_cur = (prior_pair + F.linear(prior_pair, w_cur.to(prior_pair.dtype), bias)).float()
        y_actual = model.encoder(choice.actual_target).reshape(1, -1).float()
        if rebind_runner:
            from scripts.ib_local.causal_relation_program import mechanism
            y_runner_est = mechanism(model, choice.state, src2[1:], act2[1:],
                                     ridge=engine.relation_ridge,
                                     momentum=None if mom2 is None else mom2[1:])['mean'].float()
        else:
            y_runner_est = choice.full_runner.to(y_actual).reshape(1, -1).float()
        y_verified = torch.cat((y_actual, y_runner_est), dim=0)
        vals_cur = _eval_pair_values(engine, model, choice, src2, act2, mom2, resp_template,
                                     y_cur.to(resp_template['mean'].dtype))
        vals_ver = _eval_pair_values(engine, model, choice, src2, act2, mom2, resp_template,
                                     y_verified.to(resp_template['mean'].dtype))
        if not (bool(vals_cur.isfinite().all()) and bool(vals_ver.isfinite().all())):
            return None
        ver_diff = float((vals_ver[0] - vals_ver[1]).item())
        cur_diff = float((vals_cur[0] - vals_cur[1]).item())
        if abs(ver_diff) <= 1e-8:
            return None
        sign = 1.0 if ver_diff > 0.0 else -1.0

    y_var = y_cur.detach().to(resp_template['mean'].dtype).requires_grad_(True)
    with torch.enable_grad():
        vals_grad = _eval_pair_values(engine, model, choice, src2, act2, mom2, resp_template, y_var)
        margin_var = sign * (vals_grad[0] - vals_grad[1])
        g_pair, = torch.autograd.grad(margin_var, y_var, retain_graph=False, allow_unused=True)
    if g_pair is None or not bool(torch.isfinite(g_pair).all()) or float(g_pair.norm().item()) <= 1e-12:
        return None
    return dict(
        src2=src2, act2=act2, mom2=mom2, resp_template=resp_template,
        y_actual=y_actual, g_signed=g_pair.detach().float(), sign=sign,
        m_before=sign * cur_diff, m_target=abs(ver_diff),
        chosen_err_before=float((y_cur[0:1] - y_actual).square().mean().item()),
    )


@torch.no_grad()
def _precision_gain(x: torch.Tensor, residual: torch.Tensor, movement: torch.Tensor,
                    scale: torch.Tensor, covariance: tuple[torch.Tensor | None, ...],
                    *, weights: torch.Tensor | None = None) -> tuple[float, float]:
    eps = torch.finfo(x.dtype).eps
    w_mv = movement / scale.clamp_min(eps)
    for i, cov in enumerate(covariance):
        if cov is not None:
            w_mv[i] = torch.linalg.solve(cov.float().reshape(x.shape[1], x.shape[1]), movement[i])
    if weights is not None:
        w_mv = w_mv * weights.detach().to(device=w_mv.device, dtype=w_mv.dtype)[:, None]
    curvature = float((movement * w_mv).sum().item())
    improvement = float((residual * w_mv).sum().item())
    return improvement, curvature


@torch.no_grad()
def _memory_anchor_priors(model, batch: ResponseWrite, prior_dim: int, occupied_count: int) -> torch.Tensor:
    """Bounded recent real-memory priors to keep mother_from_boundary orthogonal to old anchors."""
    max_extra = max(0, min(32, prior_dim // 2 - occupied_count))
    m = getattr(model, 'memory', None)
    if (max_extra <= 0 or m is None or not hasattr(model, 'encoder')
            or not hasattr(model, 'long_predictor')):
        return torch.empty((0, prior_dim), dtype=torch.float32)
    req = ('occupied', 'mother_valid', 'source', 'action')
    if not all(torch.is_tensor(getattr(m, k, None)) for k in req):
        return torch.empty((0, prior_dim), dtype=torch.float32)
    if (m.occupied.ndim != 1 or m.mother_valid.shape != m.occupied.shape
            or m.source.shape[0] != m.occupied.shape[0]
            or m.action.shape != m.source.shape
            or m.source.shape[-1] != batch.source.shape[-1]):
        return torch.empty((0, prior_dim), dtype=torch.float32)
    valid_m = m.occupied & m.mother_valid
    if hasattr(m, 'count') and torch.is_tensor(m.count) and m.count.shape == valid_m.shape:
        valid_m = valid_m & (m.count == 1)
    if (hasattr(m, 'mother_stamp') and torch.is_tensor(m.mother_stamp)
            and hasattr(m, 'last_write') and torch.is_tensor(m.last_write)
            and m.mother_stamp.shape == valid_m.shape and m.last_write.shape == valid_m.shape):
        valid_m = valid_m & (m.mother_stamp == m.last_write)
    slots = valid_m.nonzero(as_tuple=True)[0]
    if not slots.numel():
        return torch.empty((0, prior_dim), dtype=torch.float32, device=m.source.device)
    if hasattr(m, 'last_write') and torch.is_tensor(m.last_write) and m.last_write.shape == valid_m.shape:
        order = sorted(slots.tolist(), key=lambda idx: (int(m.last_write[idx].item()), idx), reverse=True)
    else:
        order = sorted(slots.tolist(), reverse=True)
    active_s = [batch.source[i:i + 1].to(m.source) for i in batch.active]
    active_a = [batch.action[i:i + 1].to(m.action) for i in batch.active]
    selected = []
    for idx in order:
        ms = m.source[idx:idx + 1]
        ma = m.action[idx:idx + 1]
        if any(torch.allclose(ms, s, atol=1e-5) and torch.allclose(ma, a, atol=1e-5)
               for s, a in zip(active_s, active_a)):
            continue
        selected.append(idx)
        if len(selected) >= max_extra:
            break
    if not selected:
        return torch.empty((0, prior_dim), dtype=torch.float32, device=m.source.device)
    sel = torch.tensor(selected, dtype=torch.long, device=m.source.device)
    mem_prior = model.long_predictor(
        torch.cat((model.encoder(m.source[sel]), model.encoder(m.action[sel])), dim=-1)
    ).float()
    if mem_prior.ndim != 2 or mem_prior.shape[-1] != prior_dim:
        return torch.empty((0, prior_dim), dtype=torch.float32, device=m.source.device)
    finite_mask = torch.isfinite(mem_prior).all(dim=-1)
    return mem_prior[finite_mask]


@torch.no_grad()
def apply(engine, batch: ResponseWrite, before: torch.Tensor) -> dict:
    """Refine the native proposal within its support and displacement scale."""
    from scripts.ib_local.learnable_precision_scales import effective_ridge

    schema = revision_of(engine)
    model = engine.model
    port = model.mother_from_boundary
    w_cur = port.weight.detach()
    native = w_cur - before
    result = dict(applied=False, contexts=len(batch.active), correction_norm=0.0,
                  mode=batch.write_mode, choice_sensitive_applied=False, discrete_recheck_passed=False,
                  memory_anchors_protected=0)
    if not bool(native.any()):
        return result
    # Use the features seen by the live readout after the protected encoder step.
    prior = model.long_predictor(torch.cat((model.encoder(batch.source),
                                             model.encoder(batch.action)), dim=-1))
    active = list(batch.active)
    held = [i for i in range(prior.shape[0]) if i not in batch.active]
    x = prior[active].float()
    target = batch.target if batch.raw_targets is None else model.encoder(batch.raw_targets)
    residual = target.float() - (x + port(prior[active]).float())
    if not bool(torch.isfinite(prior).all() & torch.isfinite(residual).all()):
        return result
    ridge = torch.as_tensor(effective_ridge(model, engine.relation_ridge), device=x.device,
                            dtype=x.dtype).clamp_min(torch.finfo(x.dtype).eps)
    protected_x = prior[held].float()
    mem_anchors_count = 0
    if schema >= Revision.OPERATOR_ENVELOPE:
        mem_prior = _memory_anchor_priors(model, batch, int(prior.shape[-1]), len(active) + len(held))
        if mem_prior.numel():
            protected_x = torch.cat((protected_x, mem_prior.to(protected_x)), dim=0)
            mem_anchors_count = int(len(mem_prior))
            result['memory_anchors_protected'] = mem_anchors_count
    support = native != 0
    cluster_src = model.encoder(batch.outcomes).float() if batch.outcomes is not None else target.float()
    cluster_w = _outcome_cluster_weights(cluster_src) if schema >= Revision.ACTIVE_SECOND_CONTACT else None
    cluster_balanced = bool(cluster_w is not None and float((cluster_w.max() - cluster_w.min()).item()) > 1e-4)
    direction = coupled_direction(x, residual, protected_x, support, ridge, mode=batch.write_mode,
                                  weights=cluster_w)
    movement = x @ direction.T
    scale_t = batch.scale.float()
    improvement, curvature = _precision_gain(x, residual, movement, scale_t, batch.covariance, weights=cluster_w)
    base_step = torch.zeros_like(direction)
    base_norm = float(direction.norm().item())
    native_norm = float(native.float().norm().item())
    newton_norm = (min(improvement / curvature, 1.0) * base_norm
                   if math_ok(curvature, improvement) and base_norm > 0.0 else 0.0)
    if schema >= Revision.OPERATOR_ENVELOPE:
        w_scale = max(float(w_cur.float().norm().item()), 1.0)
        max_rel_budget = 0.05 * w_scale
        if newton_norm > 0.0:
            budget = min(max_rel_budget, max(native_norm, newton_norm))
        else:
            budget = min(max_rel_budget, max(native_norm, 0.01 * w_scale))
    else:
        budget = native_norm
    result['trust_budget'] = round(budget, 8)
    q_gain_mse = 0.0
    if math_ok(curvature, improvement) and base_norm > 0.0:
        step_scale = min(min(improvement / curvature, 1.0), budget / base_norm)
        base_step = direction * step_scale
        q_gain_mse = step_scale * improvement - 0.5 * (step_scale ** 2) * curvature

    # Choice-sensitive refinement along the local continuation sensitivity (schema >= Revision.CHOICE_CONTRAST).
    chosen_step = base_step
    cs = None
    if batch.choice is not None and budget > 0.0:
        src2 = torch.cat((batch.choice.source, batch.choice.source), dim=0)
        act2 = torch.cat((batch.choice.chosen_action, batch.choice.runner_action), dim=0)
        prior_pair = model.long_predictor(torch.cat((model.encoder(src2), model.encoder(act2)), dim=-1))
        if batch.choice.momentum is not None and hasattr(model, 'momentum_to_boundary'):
            prior_pair = prior_pair + model.momentum_to_boundary(batch.choice.momentum.expand(2, -1))
        if bool(torch.isfinite(prior_pair).all()):
            cs = _choice_sensitivity(engine, model, batch.choice, prior_pair, w_cur, port.bias, ridge,
                                     rebind_runner=batch.delayed is not None)

    if cs is not None:
        ch_dir = choice_direction(prior_pair.float(), cs['g_signed'], protected_x,
                                  support, ridge, mode=batch.write_mode)
        ch_norm = float(ch_dir.norm().item())
        if ch_norm > 0.0 and bool(torch.isfinite(ch_dir).all()):
            ch_unit = ch_dir / ch_norm
            best = None
            m_before = cs['m_before']
            # Evaluate pure MSE baseline under discrete compose first for comparison.
            bias_f = None if port.bias is None else port.bias.detach()
            fracs = (1.0, 0.75, 0.5, 0.25, 0.1, 0.05) if schema >= Revision.OPERATOR_ENVELOPE else (1.0, 0.75, 0.5, 0.25, 0.1)
            for frac in fracs:
                for mse_w in ((1.0, 0.5) if q_gain_mse > 0.0 else (0.0,)):
                    cand = mse_w * base_step + (frac * budget) * ch_unit
                    cnorm = float(cand.norm().item())
                    if cnorm <= 1e-12:
                        continue
                    if cnorm > budget:
                        cand = cand * (budget / cnorm)
                    mv = x @ cand.T
                    imp, curv = _precision_gain(x, residual, mv, scale_t, batch.covariance, weights=cluster_w)
                    q_gain = imp - 0.5 * curv
                    if not (curv > 0.0 and imp > 0.0 and q_gain > 0.0):
                        continue
                    if q_gain_mse > 0.0 and q_gain < 0.7 * q_gain_mse:
                        continue
                    w_prop = w_cur + cand.to(w_cur.dtype)
                    actual_cand = (w_prop - w_cur).float()
                    held_eff = protected_x @ actual_cand.T
                    if protected_x.numel() and float(held_eff.abs().max().item()) > 1e-5:
                        continue
                    y_prop = prior_pair + F.linear(prior_pair, w_prop.to(prior_pair.dtype), bias_f)
                    vals_prop = _eval_pair_values(
                        engine, model, batch.choice, cs['src2'], cs['act2'], cs['mom2'],
                        cs['resp_template'], y_prop.to(cs['resp_template']['mean'].dtype),
                    )
                    if not bool(vals_prop.isfinite().all()):
                        continue
                    m_after = cs['sign'] * float((vals_prop[0] - vals_prop[1]).item())
                    chosen_err_after = float((y_prop[0:1].float() - cs['y_actual']).square().mean().item())
                    if chosen_err_after > cs['chosen_err_before'] + 1e-6:
                        continue
                    if m_before > 0.0:
                        recheck_ok = (m_after > 0.0 and m_after >= m_before - 1e-7)
                    else:
                        recheck_ok = (m_after > m_before + 1e-7)
                    if recheck_ok:
                        score = (1 if (m_before <= 0.0 < m_after) else 0,
                                 m_after - m_before,
                                 cs['chosen_err_before'] - chosen_err_after,
                                 q_gain)
                        if best is None or score > best[0]:
                            best = (score, cand, m_after, imp, curv, chosen_err_after)
            if best is not None:
                _, chosen_step, m_after, imp_f, curv_f, err_after = best
                proposal = w_cur + chosen_step.to(w_cur.dtype)
                actual = (proposal - w_cur).float()
                if bool(torch.isfinite(actual).all() & actual.any()):
                    port.weight.copy_(proposal)
                    held_effect = protected_x @ actual.T
                    return dict(
                        applied=True, contexts=len(active),
                        correction_norm=float(actual.norm().item()),
                        protected_contexts=len(held),
                        memory_anchors_protected=mem_anchors_count,
                        protected_max_effect=(float(held_effect.abs().max().item())
                                              if protected_x.numel() else 0.0),
                        mode=batch.write_mode,
                        trust_budget=round(budget, 8),
                        choice_sensitive_applied=True,
                        discrete_recheck_passed=True,
                        margin_before=round(m_before, 8),
                        margin_after=round(m_after, 8),
                        chosen_err_before=round(cs['chosen_err_before'], 8),
                        chosen_err_after=round(err_after, 8),
                        quad_gain=round(imp_f - 0.5 * curv_f, 8),
                        cluster_balanced=cluster_balanced,
                    )

    # Fallback: original s16 precision-only protected write.
    if batch.delayed is not None:
        return result
    if not bool(base_step.any()):
        return result
    proposal = w_cur + base_step.to(w_cur.dtype)
    actual = (proposal - w_cur).float()
    if not bool(torch.isfinite(actual).all() & actual.any()):
        return result
    port.weight.copy_(proposal)
    held_effect = protected_x @ actual.T
    return dict(
        applied=True, contexts=len(active), correction_norm=float(actual.norm().item()),
        protected_contexts=len(held),
        memory_anchors_protected=mem_anchors_count,
        protected_max_effect=(float(held_effect.abs().max().item()) if protected_x.numel() else 0.0),
        mode=batch.write_mode, trust_budget=round(budget, 8),
        choice_sensitive_applied=False, discrete_recheck_passed=False,
        cluster_balanced=cluster_balanced,
    )


def math_ok(curvature: float, improvement: float) -> bool:
    import math
    return math.isfinite(curvature) and math.isfinite(improvement) and curvature > 0.0 and improvement > 0.0
