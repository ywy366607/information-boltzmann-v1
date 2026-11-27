"""Unified closed-loop plasticity event contract, telemetry, and attributed feedback.

Shared by BOTH `BudgetedAdamW` (v19a baseline) and `ClosedLoopPlasticityAdamW` (v19b).
Unattributed groups keep exact unit budget `rho_g = 1.0`. Only `'encoder'` receives
group-budget feedback when a same-target encoder readout comparison (`fresh_use` or
internal consistency consolidation) settles a previously recorded encoder displacement.
"""
from __future__ import annotations

import math
from typing import Any

import torch


ROLE_GROUPS = ('backbone', 'encoder', 'language_ports', 'causal_inquiry', 'other')


def classify_param_group(name: str) -> str:
    if name.startswith('body.base.'):
        return 'backbone'
    if name.startswith('encoder.'):
        return 'encoder'
    if (
        name.startswith('question_to_')
        or name.startswith('question_reactivation')
        or name.startswith('gaze_pointer')
        or 'handover' in name
        or 'mouth' in name
        or 'expression_' in name
    ):
        return 'language_ports'
    if (
        name.startswith('binding_choice')
        or name.startswith('question_progress_choice')
        or name.startswith('relation_')
        or name.startswith('causal_')
        or name.startswith('kanli')
        or name.startswith('wood_')
        or name.startswith('long_predictor')
        or name.startswith('mother_from_boundary')
        or name.startswith('momentum_')
    ):
        return 'causal_inquiry'
    return 'other'


def ensure_state(
    engine,
    config: dict | None = None,
    *,
    group_budget_mode: str | None = None,
) -> dict:
    if group_budget_mode is not None and group_budget_mode not in ('observe', 'apply'):
        raise ValueError(f'group_budget_mode must be observe or apply, got {group_budget_mode!r}')
    st = getattr(engine, 'plasticity_contract_state', None)
    if not isinstance(st, dict) or st.get('schema') != 1:
        st = dict(
            schema=1,
            group_budget_mode=(group_budget_mode or 'observe'),
            next_change_id=1,
            group_log_budgets={'encoder': 0.0},
            rho_min=0.25,
            rho_max=2.0,
            kappa_rho=0.10,
            pending_encoder_change=None,
            last_settled_feedback=None,
            settled_count=0,
        )
        engine.plasticity_contract_state = st
    else:
        st.setdefault('group_budget_mode', 'observe')
        if group_budget_mode is not None:
            st['group_budget_mode'] = group_budget_mode
        st.setdefault('next_change_id', 1)
        st.setdefault('group_log_budgets', {'encoder': 0.0})
        st.setdefault('rho_min', 0.25)
        st.setdefault('rho_max', 2.0)
        st.setdefault('kappa_rho', 0.10)
        st.setdefault('pending_encoder_change', None)
        st.setdefault('last_settled_feedback', None)
        st.setdefault('settled_count', 0)
    apply_group_budgets(engine)
    if config is not None:
        config['plasticity_contract'] = dict(
            schema=1,
            group_budget_mode=str(st['group_budget_mode']),
            rho_min=float(st['rho_min']),
            rho_max=float(st['rho_max']),
            kappa_rho=float(st['kappa_rho']),
            attributed_groups=(['encoder'] if st['group_budget_mode'] == 'apply' else []),
        )
    return st


def current_group_budgets(engine) -> dict[str, float]:
    st = getattr(engine, 'plasticity_contract_state', None)
    if not isinstance(st, dict) or st.get('group_budget_mode', 'observe') != 'apply':
        return {g: 1.0 for g in ROLE_GROUPS}
    log_b = st.get('group_log_budgets', {})
    return {g: (math.exp(float(log_b.get(g, 0.0))) if g == 'encoder' else 1.0) for g in ROLE_GROUPS}


def apply_group_budgets(engine) -> dict[str, float]:
    budgets = current_group_budgets(engine)
    opt = getattr(engine, 'optimizer', None)
    set_budget = getattr(opt, 'set_param_budget', None)
    if callable(set_budget):
        for name, p in engine.model.named_parameters():
            role = classify_param_group(name)
            set_budget(p, budgets.get(role, 1.0))
    return budgets


@torch.no_grad()
def _collect_group_telemetry(engine) -> dict[str, dict[str, float | None]]:
    opt = getattr(engine, 'optimizer', None)
    if opt is None:
        return {}
    buckets: dict[str, list[tuple[float, float, float | None, int]]] = {}
    is_cpd = int(getattr(opt, 'cpd_schema', 0) or 0) >= 3
    gate_key = 'cpd_gate' if is_cpd else 'budget_gate'
    denom_key = 'cpd_denom_ratio' if is_cpd else None
    for name, p in engine.model.named_parameters():
        state = opt.state.get(p)
        if not isinstance(state, dict) or gate_key not in state:
            continue
        gate_t = state[gate_key]
        if not torch.is_tensor(gate_t):
            continue
        role = classify_param_group(name)
        n = max(1, int(p.numel()))
        g_mean = float(gate_t.float().mean().item())
        g_held = float((gate_t == 0).float().mean().item())
        d_ratio = None
        if denom_key and denom_key in state and torch.is_tensor(state[denom_key]):
            d_ratio = float(state[denom_key].float().mean().item())
        buckets.setdefault(role, []).append((g_mean, g_held, d_ratio, n))

    budgets = current_group_budgets(engine)
    out: dict[str, dict[str, float | None]] = {}
    for role, entries in buckets.items():
        tot = sum(n for _, _, _, n in entries)
        mean_gate = sum(m * (n / tot) for m, _, _, n in entries)
        held_frac = sum(h * (n / tot) for _, h, _, n in entries)
        dr_entries = [(d, n) for _, _, d, n in entries if d is not None]
        mean_dr = (sum(d * n for d, n in dr_entries) / sum(n for _, n in dr_entries)) if dr_entries else None
        out[role] = dict(
            mean_write_fraction=round(mean_gate, 6),
            held_fraction=round(held_frac, 6),
            mean_denom_ratio=(None if mean_dr is None else round(mean_dr, 6)),
            group_budget_rho=round(float(budgets.get(role, 1.0)), 6),
        )
    return out


def _extract_attributed_encoder_signal(engine, row: dict, pending: dict) -> tuple[float | None, str, dict]:
    """Extract same-target encoder feedback + identity attribution metadata; NEVER use `metal_g`."""
    pending_uid = pending.get('unknown_id')
    cur_uid = (row.get('shared_unknown') or {}).get('identity')
    uid_matched = bool(pending_uid and cur_uid and str(pending_uid) == str(cur_uid))
    meta: dict[str, Any] = dict(
        pending_unknown_id=pending_uid,
        current_unknown_id=cur_uid,
        unknown_id_matched=uid_matched,
        self_cons_fixed_gain=None,
        self_cons_norm_g=None,
        fresh_mse_delta=None,
    )

    se = row.get('self_evolution')
    if isinstance(se, dict) and se.get('self_cons_samples', 0) > 0:
        f_pre = se.get('self_cons_fixed_pre')
        f_post = se.get('self_cons_fixed_post')
        if f_pre is not None and f_post is not None and math.isfinite(float(f_pre)) and math.isfinite(float(f_post)):
            meta['self_cons_fixed_gain'] = round(float(f_pre) - float(f_post), 6)
        norm_g = se.get('self_cons_norm_g')
        if norm_g is not None and math.isfinite(float(norm_g)):
            meta['self_cons_norm_g'] = round(float(norm_g), 6)

    cu = row.get('causal_use') or {}
    fu = cu.get('finite_U') or {}
    fresh_use = fu.get('fresh_use')
    if isinstance(fresh_use, dict) and fresh_use.get('score') is not None:
        score = float(fresh_use['score'])
        mse = fresh_use.get('mse')
        if mse is not None and math.isfinite(float(mse)) and math.isfinite(score):
            prev_ema = pending.get('baseline_mse')
            if prev_ema is None or not math.isfinite(float(prev_ema)):
                st = engine.plasticity_contract_state
                ema = float(st.get('encoder_mse_ema', float(mse)))
                st['encoder_mse_ema'] = 0.9 * ema + 0.1 * float(mse)
                delta = ema - float(mse)
            else:
                delta = float(prev_ema) - float(mse)
            meta['fresh_mse_delta'] = round(float(delta), 6)

    if meta['self_cons_fixed_gain'] is not None:
        sig = max(-1.0, min(1.0, 20.0 * float(meta['self_cons_fixed_gain'])))
        return sig, 'self_cons_fixed_gain', meta
    if meta['self_cons_norm_g'] is not None:
        sig = max(-1.0, min(1.0, 20.0 * float(meta['self_cons_norm_g'])))
        return sig, 'self_cons_norm_g', meta
    if meta['fresh_mse_delta'] is not None:
        if not uid_matched:
            return None, 'unattributed_unknown_mismatch', meta
        sig = max(-1.0, min(1.0, 5.0 * float(meta['fresh_mse_delta'])))
        return sig, 'finite_U_fresh_mse_delta', meta
    return None, 'unattributed', meta


def _update_anchors_on_event(engine, row: dict) -> dict | None:
    """Flag anchors on surprise; revise ONLY after corroborated evidence; register committed episodes."""
    try:
        from scripts.ib_local import encoder_subspace_metric as esm
    except Exception:
        return None
    if not esm.enabled(engine):
        return None

    su = row.get('shared_unknown') or {}
    uid = str(su.get('identity') or '')
    rev = su.get('revision') or {}
    prog = rev.get('progress') or {}
    anchor_event: dict | None = None

    if bool(prog.get('contradiction_detected', False)):
        flagged = esm.flag_anchors_for_review(engine, uid)
        anchor_event = dict(kind='review_flagged', unknown_id=uid, flagged=int(flagged))
    elif bool(rev.get('committed', False)):
        mg = row.get('metal_g')
        if uid and mg is not None and math.isfinite(float(mg)) and float(mg) > 0.0 and esm.has_pending_review(engine, uid):
            new_ver = esm.revise_anchors_for_unknown(engine, uid, force=False)
            anchor_event = dict(kind='corroborated_revision', unknown_id=uid, anchor_version=int(new_ver))
        slot_val = row.get('episode_slot')
        if slot_val is not None:
            memory = getattr(getattr(engine, 'model', None), 'memory', None)
            src_buf = getattr(memory, 'source', None)
            slot = int(slot_val)
            if torch.is_tensor(src_buf) and 0 <= slot < int(src_buf.shape[0]):
                ep_id = rev.get('episode_id')
                ep_key = (f'episode:{ep_id}' if ep_id is not None else f'slot:{slot}')
                esm.register_anchor(
                    engine,
                    src_buf[slot],
                    episode_id=ep_key,
                    unknown_id=uid,
                    bound_source='engineering_initial_0.25_norm',
                )
    return anchor_event


def settle_attributed_encoder_feedback(engine, row: dict) -> dict | None:
    """Track anchor lifecycle and observe/apply attributed encoder group feedback."""
    st = ensure_state(engine)
    mode = str(st.get('group_budget_mode', 'observe'))
    anchor_event = _update_anchors_on_event(engine, row)

    pending = st.get('pending_encoder_change')
    if not isinstance(pending, dict) or pending.get('settled'):
        if anchor_event is None:
            return None
        return dict(settled=False, applied=False, mode=mode, anchor_event=anchor_event)

    sig, source, meta = _extract_attributed_encoder_signal(engine, row, pending)
    if sig is None:
        return dict(
            change_id=pending['change_id'],
            settled=False,
            applied=False,
            mode=mode,
            reason=source,
            applied_rho=current_group_budgets(engine)['encoder'],
            attribution_meta=meta,
            **({'anchor_event': anchor_event} if anchor_event is not None else {}),
        )

    old_log = float(st['group_log_budgets'].get('encoder', 0.0))
    old_rho = current_group_budgets(engine)['encoder']
    opt = getattr(engine, 'optimizer', None)
    is_cpd = int(getattr(opt, 'cpd_schema', 0) or 0) >= 3
    can_apply = (mode == 'apply') and is_cpd and (source.startswith('self_cons_') or bool(meta['unknown_id_matched']))
    if can_apply:
        lo = math.log(float(st['rho_min']))
        hi = math.log(float(st['rho_max']))
        new_log = max(lo, min(hi, old_log + float(st['kappa_rho']) * float(sig)))
        st['group_log_budgets']['encoder'] = new_log
        apply_group_budgets(engine)
        new_rho = math.exp(new_log)
    else:
        new_rho = old_rho

    pending['settled'] = True
    st['settled_count'] = int(st.get('settled_count', 0)) + 1
    receipt = dict(
        change_id=int(pending['change_id']),
        settled=True,
        applied=bool(can_apply),
        mode=mode,
        source=source,
        feedback=round(float(sig), 6),
        old_rho=round(old_rho, 6),
        new_rho=round(new_rho, 6),
        anchor_version=pending.get('anchor_version', 0),
        unknown_id=pending.get('unknown_id'),
        unknown_id_matched=bool(meta['unknown_id_matched']),
        attribution_meta=meta,
        **({'anchor_event': anchor_event} if anchor_event is not None else {}),
    )
    st['last_settled_feedback'] = receipt
    st['pending_encoder_change'] = None
    return receipt


def record_step_receipt(engine, row: dict, *, feedback_receipt: dict | None = None) -> dict:
    """Record unified traceable revision receipt onto `row['optimizer_plasticity']`."""
    st = ensure_state(engine)
    change_id = int(st['next_change_id'])
    st['next_change_id'] = change_id + 1

    opt = getattr(engine, 'optimizer', None)
    kind = ('cgb_cpd' if int(getattr(opt, 'cpd_schema', 0) or 0) >= 3
            else 'budgeted' if opt is not None and type(opt).__name__ == 'BudgetedAdamW'
            else 'adamw')
    schema = 3 if kind == 'cgb_cpd' else 2 if kind == 'budgeted' else 1

    groups_tel = _collect_group_telemetry(engine)
    esm_st = getattr(engine, 'encoder_subspace_metric_state', None)
    enc_disp_rms = 0.0
    enc_raw_rms = 0.0
    anchor_ver = 0
    anchor_scale = 1.0
    g_dot_delta = 0.0
    anchor_count = 0
    anchors_pending_review = 0
    if isinstance(esm_st, dict):
        w_numel = max(1, int(engine.model.encoder.weight.numel()))
        inv_sqrt = 1.0 / math.sqrt(w_numel)
        enc_disp_rms = float(esm_st.get('last_proj_step_norm', 0.0)) * inv_sqrt
        enc_raw_rms = float(esm_st.get('last_raw_step_norm', 0.0)) * inv_sqrt
        anchor_ver = int(esm_st.get('anchor_version', 0))
        anchor_scale = float(esm_st.get('last_anchor_scale', 1.0))
        g_dot_delta = float(esm_st.get('last_g_dot_delta', 0.0))
        anchors_list = esm_st.get('anchors') or []
        anchor_count = len(anchors_list)
        anchors_pending_review = sum(1 for a in anchors_list if a.get('pending_review'))
    elif opt is not None:
        enc_p = getattr(getattr(engine.model, 'encoder', None), 'weight', None)
        if enc_p is not None:
            p_st = opt.state.get(enc_p, {})
            if isinstance(p_st, dict) and 'cpd_last_disp_rms' in p_st:
                enc_disp_rms = float(p_st['cpd_last_disp_rms'])
                enc_raw_rms = float(p_st.get('cpd_last_raw_rms', enc_disp_rms))

    su = row.get('shared_unknown') or {}
    uid = su.get('identity')
    u_ver = (su.get('revision') or {}).get('version_after', su.get('version'))

    # Register pending attributed encoder change when encoder actually moved and none is pending.
    if enc_disp_rms > 0.0 and st.get('pending_encoder_change') is None:
        cur_mse = ((((row.get('causal_use') or {}).get('finite_U') or {}).get('fresh_use') or {}).get('mse'))
        st['pending_encoder_change'] = dict(
            change_id=change_id,
            created_cycle=row.get('cycle'),
            unknown_id=uid,
            unknown_version=u_ver,
            anchor_version=anchor_ver,
            disp_rms=enc_disp_rms,
            g_dot_delta=g_dot_delta,
            baseline_mse=(None if cur_mse is None else float(cur_mse)),
            settled=False,
        )

    receipt = dict(
        schema=schema,
        kind=kind,
        group_budget_mode=str(st.get('group_budget_mode', 'observe')),
        change_id=change_id,
        unknown_id=uid,
        unknown_version=u_ver,
        evidence_kind=row.get('evidence_kind'),
        anchor_version=anchor_ver,
        anchor_count=anchor_count,
        anchors_pending_review=anchors_pending_review,
        anchor_scale=round(anchor_scale, 6),
        encoder_actual_disp_rms=enc_disp_rms,
        encoder_proposed_disp_rms=enc_raw_rms,
        encoder_g_dot_delta=g_dot_delta,
        group_budgets=current_group_budgets(engine),
        groups=groups_tel,
        pending_encoder_change_id=(None if not isinstance(st.get('pending_encoder_change'), dict)
                                   else st['pending_encoder_change'].get('change_id')),
        feedback_settled=feedback_receipt,
    )
    row['optimizer_plasticity'] = receipt
    return receipt
