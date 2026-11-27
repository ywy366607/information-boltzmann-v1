"""Persistent active-inquiry chain: evidence attribution, progress & selection.

Reuses the existing typed `shared_unknown_bindings`, finite evidence U, and
`binding_choice` selector so MengLi tracks a coherent concern across internal
thought and external replies without mixing unrelated episodes or blocking
cross-domain analogies and surprising counterexamples.
"""
from __future__ import annotations

import json
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

PROGRESS_FEATURE_DIM = 8
DEFAULT_REL_THRESHOLD = 0.45
DEFAULT_RHO2_THRESHOLD = 0.05


def enabled(obj: Any) -> bool:
    return int(getattr(obj, 'question_chain_schema', 0) or 0) >= 1


def ensure_tables(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS unknown_participation (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unknown_id TEXT NOT NULL REFERENCES unknown_bindings(id) ON DELETE CASCADE,
            episode_id INTEGER,
            event_clock INTEGER NOT NULL,
            question_version INTEGER NOT NULL,
            turn_kind TEXT NOT NULL,
            admitted INTEGER NOT NULL,
            admission_score REAL NOT NULL,
            admission_reason TEXT NOT NULL,
            channel TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS unknown_part_uid ON unknown_participation(unknown_id, id);
        CREATE TABLE IF NOT EXISTS unknown_progress (
            unknown_id TEXT PRIMARY KEY REFERENCES unknown_bindings(id) ON DELETE CASCADE,
            payload TEXT NOT NULL);
    ''')


def default_progress() -> dict:
    return dict(
        schema=2,
        admitted_count=0,
        rejected_count=0,
        internal_beats=0,
        verified_count=0,
        realized_use_sum=0.0,
        opened_at_cycle=None,
        last_verified_cycle=None,
        last_consequence_shift=0.0,
        last_posterior_kl=0.0,
        last_uncertainty_delta=0.0,
        last_surprise_z2=0.0,
        last_contradiction=False,
        contradiction_pressure=0.0,
        consecutive_stagnant=0,
        usefulness_ema=0.0,
        last_episode_id=None,
        last_channel='',
    )


def load_progress(archive, unknown_id: str) -> dict:
    if archive is None or not unknown_id or unknown_id.startswith('pending:'):
        return default_progress()
    ensure_tables(archive)
    row = archive.db.execute(
        'SELECT payload FROM unknown_progress WHERE unknown_id=?',
        (unknown_id,),
    ).fetchone()
    if row is None:
        return default_progress()
    data = default_progress()
    data.update(json.loads(row[0]))
    return data


def save_progress(archive, unknown_id: str, payload: dict) -> None:
    if archive is None or not unknown_id or unknown_id.startswith('pending:'):
        return
    ensure_tables(archive)
    archive.db.execute(
        'INSERT OR REPLACE INTO unknown_progress (unknown_id, payload) VALUES (?, ?)',
        (unknown_id, json.dumps(payload, allow_nan=False)),
    )


def configure(
    engine,
    config: dict | None = None,
    *,
    initialize: bool = True,
    schema: int = 2,
    rel_threshold: float = DEFAULT_REL_THRESHOLD,
    rho2_threshold: float = DEFAULT_RHO2_THRESHOLD,
):
    model = engine.model
    if initialize and not hasattr(engine, 'generative_relation_schema'):
        raise ValueError('question_evidence_chain requires generative_relation_schema')
    schema_i = 1 if int(schema) <= 1 else 2
    ref = model.encoder.weight
    if not hasattr(model, 'question_progress_choice'):
        with torch.random.fork_rng(devices=[ref.device] if ref.is_cuda else []):
            head = nn.Linear(PROGRESS_FEATURE_DIM, 1, bias=False, device=ref.device, dtype=ref.dtype)
        nn.init.zeros_(head.weight)
        model.question_progress_choice = head
        added = list(head.parameters())
        old_count = len(engine.params)
        base_lr = engine.optimizer.param_groups[0]['lr']
        engine.optimizer.add_param_group(dict(params=added, lr=base_lr))
        engine.params = [*engine.params, *added]
        engine.groups = (*engine.groups, added)
        if initialize:
            def extend(value):
                if (isinstance(value, (list, tuple)) and len(value) == old_count and
                        all(v is None or torch.is_tensor(v) for v in value)):
                    return type(value)([*value, *([None] * len(added))])
                if isinstance(value, dict):
                    return {k: extend(v) for k, v in value.items()}
                return value
            for name in ('prev', 'internal_pending', 'fire_grad'):
                if hasattr(engine, name):
                    setattr(engine, name, extend(getattr(engine, name)))
            if hasattr(engine, 'head_mask'):
                engine.head_mask = [*engine.head_mask, *([True] * len(added))]
    engine.question_chain_schema = model.question_chain_schema = schema_i
    model.question_admission_rel_threshold = float(rel_threshold)
    model.question_admission_rho2_threshold = float(rho2_threshold)
    if not hasattr(engine, '_active_concern'):
        engine._active_concern = None
    archive = getattr(model, '_causal_archive', None)
    if archive is not None:
        ensure_tables(archive)
    if config is not None:
        config['question_evidence_chain'] = dict(
            schema=schema_i,
            rel_threshold=float(rel_threshold),
            rho2_threshold=float(rho2_threshold),
        )
    return engine


def _rkhs_conditional_rho2(x_old: torch.Tensor, x_query: torch.Tensor, x_cand: torch.Tensor, ridge: float) -> float:
    """Conditional squared correlation between premise query and incoming fact given current support."""
    if not len(x_old):
        return 1.0
    ridge_f = max(float(ridge), 1e-8)
    xd, qd, cd = x_old.double(), x_query.double(), x_cand.double()
    a = xd.T @ xd + ridge_f * torch.eye(xd.shape[-1], device=xd.device, dtype=xd.dtype)
    solved = torch.linalg.solve(a, torch.cat((qd, cd), 0).T).T
    sq, sc = solved[:len(qd)], solved[len(qd):]
    lq = (qd * sq).sum(-1).clamp_min(0.0)
    lc = (cd * sc).sum(-1).clamp_min(0.0)
    num = (qd @ sc.T).square()[0, 0]
    den = ((1.0 + lq[0]) * (1.0 + lc[0])).clamp_min(1e-12)
    rho2 = float((num / den).clamp(0.0, 1.0 - 1e-12).item())
    return rho2 if math.isfinite(rho2) else 0.0


def build_admission_contract(
    state,
    *,
    participant_id: str | None = None,
    is_opening_turn: bool | None = None,
    rule_version: int = 2,
) -> dict:
    """Freeze pre-action premise/object contract shared by Wood preview, Metal settlement, and Water commit."""
    from scripts.ib_local.causal_relation_program import Port, is_response_port
    uid = state.binding.identity if getattr(state, 'binding', None) is not None else ''
    open_role = state.binding.port if getattr(state, 'binding', None) is not None else Port.MOTHER
    premises = getattr(state, 'binding_premises', None) or {}
    pid = participant_id if participant_id is not None else premises.get('participant_id')
    own_facts = [e for e in getattr(state, 'constraints', ()) if is_response_port(e.kind)]
    opening = (
        bool(is_opening_turn)
        if is_opening_turn is not None
        else (not uid or uid.startswith('pending:') or len(own_facts) == 0)
    )
    fixed_roles = [r for r in ('condition', 'action', 'response', 'participant')
                   if r != ('response' if is_response_port(open_role) else open_role.value)]
    return dict(
        rule_version=int(rule_version),
        unknown_id=uid,
        open_role=open_role.value,
        participant_id=(None if pid is None else str(pid)),
        fixed_roles=fixed_roles,
        is_opening_turn=opening,
        support_count=len(own_facts),
        premises_available=(premises.get('source') is not None and premises.get('action') is not None),
    )


@torch.no_grad()
def evaluate_evidence_admission(model, state, evidence, *, contract: dict | None = None) -> dict:
    """Decide whether incoming evidence belongs to `state.binding` WITHOUT inspecting `outcome`.

    Never compares a freshly opened `ver=0` unknown against its own current-turn source.
    Distinguishes participant identity boundaries (`transfer_only`) and checks fixed
    roles determined by the open variable (`condition` / `action` / `response` / `participant`).
    """
    from scripts.ib_local.causal_relation_program import Port, is_response_port, relation_features
    from scripts.ib_local.learnable_precision_scales import effective_ridge

    if not enabled(model) or state.binding is None or not is_response_port(evidence.kind):
        return dict(
            admitted=True, placement='admitted_direct', revision_effect='supplement',
            reason='legacy_unfiltered', score=1.0,
            cos_src=1.0, cos_rel_premise=1.0, cos_rel_support=1.0, rel_sim=1.0, rho2=1.0,
            participant_matched=True, rule_version=1,
        )

    c = contract if isinstance(contract, dict) else (getattr(state, 'admission_contract', None) or {})
    chain_ver = int(getattr(model, 'question_chain_schema', 1) or 1)
    open_role = state.binding.port
    premises = getattr(state, 'binding_premises', None)
    old_facts = [e for e in state.constraints if is_response_port(e.kind)]
    contract_pid = c.get('participant_id') or (premises.get('participant_id') if isinstance(premises, dict) else None)
    ev_pid = getattr(evidence, 'participant_id', None)

    is_opening = (
        state.binding.identity.startswith('pending:')
        or bool(c.get('is_opening_turn', False))
        or (chain_ver >= 2 and len(old_facts) == 0)
    )
    if is_opening:
        return dict(
            admitted=True,
            placement='open_new_concern',
            revision_effect='initial_binding',
            reason='clean_new_concern_opening' if chain_ver >= 2 else 'opening_turn_pending',
            participant_id=contract_pid or ev_pid,
            participant_matched=True,
            open_role=open_role.value,
            rule_version=chain_ver,
            score=1.0,
            cos_src=1.0, cos_rel_premise=1.0, cos_rel_support=1.0, rel_sim=1.0, rho2=1.0,
        )

    if (
        chain_ver >= 2
        and contract_pid not in (None, '', 'open')
        and ev_pid not in (None, '')
        and str(ev_pid) != str(contract_pid)
        and open_role != Port.PARTICIPANT
    ):
        return dict(
            admitted=False,
            placement='transfer_only',
            revision_effect='none',
            reason='cross_participant_transfer_only',
            participant_id=str(contract_pid),
            observed_participant_id=str(ev_pid),
            participant_matched=False,
            open_role=open_role.value,
            rule_version=chain_ver,
            score=0.0,
            cos_src=0.0, cos_rel_premise=0.0, cos_rel_support=0.0, rel_sim=0.0, rho2=0.0,
        )

    if not isinstance(premises, dict) or premises.get('source') is None or premises.get('action') is None:
        return dict(
            admitted=True, placement='admitted_direct', revision_effect='supplement',
            reason='no_premises_metadata', score=1.0,
            cos_src=1.0, cos_rel_premise=1.0, cos_rel_support=1.0, rel_sim=1.0, rho2=1.0,
            participant_id=contract_pid or ev_pid, participant_matched=True,
            open_role=open_role.value, rule_version=chain_ver,
        )

    enc = model.encoder
    s_e = enc(evidence.source)
    a_e = enc(evidence.action)
    x_e = relation_features(model, s_e, a_e)
    x_e_n = F.normalize(x_e, dim=-1)

    dev, dt = s_e.device, s_e.dtype
    s_p = enc(premises['source'].to(device=dev, dtype=dt))
    a_p = enc(premises['action'].to(device=dev, dtype=dt))
    x_p = relation_features(model, s_p, a_p)
    x_p_n = F.normalize(x_p, dim=-1)

    cos_src_premise = float((F.normalize(s_e, dim=-1) * F.normalize(s_p, dim=-1)).sum().item())
    cos_act_premise = float((F.normalize(a_e - s_e, dim=-1) * F.normalize(a_p - s_p, dim=-1)).sum().item())
    cos_rel_premise = float((x_e_n * x_p_n).sum().item())

    # Optional fixed-reference centered cosine (purely diagnostic unless explicit threshold configured).
    cos_src_centered = None
    fixed_ref = getattr(model, '_fixed_source_mean_ref', None)
    if torch.is_tensor(fixed_ref) and fixed_ref.numel() == evidence.source.shape[-1]:
        mu_s = enc(fixed_ref.reshape(1, -1).to(device=dev, dtype=dt))
        cos_src_centered = float((F.normalize(s_e - mu_s, dim=-1) * F.normalize(s_p - mu_s, dim=-1)).sum().item())

    if old_facts:
        s_old = enc(torch.cat([f.source for f in old_facts]))
        a_old = enc(torch.cat([f.action for f in old_facts]))
        x_old = relation_features(model, s_old, a_old)
        cos_src_support = float((F.normalize(s_e, dim=-1) @ F.normalize(s_old, dim=-1).T).max().item())
        cos_act_support = float((F.normalize(a_e - s_e, dim=-1) @ F.normalize(a_old - s_old, dim=-1).T).max().item())
        cos_rel_support = float((x_e_n @ F.normalize(x_old, dim=-1).T).max().item())
        ridge = effective_ridge(model, getattr(model, 'causal_relation_ridge', 0.1))
        ridge_f = float(ridge.detach()) if torch.is_tensor(ridge) else float(ridge)
        rho2 = _rkhs_conditional_rho2(x_old, x_p, x_e, ridge_f)
    else:
        cos_src_support = cos_src_premise
        cos_act_support = cos_act_premise
        cos_rel_support = 1.0
        rho2 = 1.0

    cos_src = max(cos_src_premise, cos_src_support) if chain_ver >= 2 else cos_src_premise
    cos_act = max(cos_act_premise, cos_act_support)
    src_thresh = float(getattr(model.memory, 'threshold', 0.85))
    rel_thresh = float(getattr(model, 'question_admission_rel_threshold', DEFAULT_REL_THRESHOLD))
    rho2_thresh = float(getattr(model, 'question_admission_rho2_threshold', DEFAULT_RHO2_THRESHOLD))
    rel_sim = max(cos_rel_premise, cos_rel_support)

    # Open-role-aware premise alignment without blocking cross-domain / surprising counterexamples.
    if open_role == Port.CONDITION and chain_ver >= 2:
        if cos_act >= src_thresh:
            admitted, reason = True, 'premise_action_aligned'
        elif rel_sim >= rel_thresh:
            admitted, reason = True, 'relation_operator_aligned'
        elif rho2 >= rho2_thresh:
            admitted, reason = True, 'rkhs_conditional_coupling'
        else:
            admitted, reason = False, 'off_premise_unrelated'
        score = max(cos_act, rel_sim)
    elif open_role == Port.ACTION and chain_ver >= 2:
        if cos_src >= src_thresh:
            admitted, reason = True, 'premise_source_aligned'
        elif rel_sim >= rel_thresh:
            admitted, reason = True, 'relation_operator_aligned'
        elif rho2 >= rho2_thresh:
            admitted, reason = True, 'rkhs_conditional_coupling'
        else:
            admitted, reason = False, 'off_premise_unrelated'
        score = max(cos_src, rel_sim)
    else:
        if cos_src >= src_thresh:
            admitted, reason = True, 'premise_source_aligned'
        elif rel_sim >= rel_thresh:
            admitted, reason = True, 'relation_operator_aligned'
        elif rho2 >= rho2_thresh:
            admitted, reason = True, 'rkhs_conditional_coupling'
        else:
            admitted, reason = False, 'off_premise_unrelated'
        score = max(cos_src, rel_sim)

    return dict(
        admitted=admitted,
        placement=('admitted_direct' if admitted else 'off_premise_unrelated'),
        revision_effect=('supplement' if admitted else 'none'),
        reason=reason,
        participant_id=contract_pid or ev_pid,
        participant_matched=True,
        open_role=open_role.value,
        rule_version=chain_ver,
        score=score,
        cos_src=cos_src,
        cos_src_centered=cos_src_centered,
        cos_act=cos_act,
        cos_rel_premise=cos_rel_premise,
        cos_rel_support=cos_rel_support,
        rel_sim=rel_sim,
        rho2=rho2,
        src_threshold=src_thresh,
        rel_threshold=rel_thresh,
        rho2_threshold=rho2_thresh,
    )


@torch.no_grad()
def measure_question_progress(
    engine,
    state,
    updated,
    evidence,
    *,
    admitted: bool,
    metal_g: float | None = None,
    channel: str = '',
    cycle: int | None = None,
) -> dict:
    """Measure fixed-coordinate epistemic & contradiction progress for one unknown revision."""
    from scripts.ib_local.causal_relation_program import (
        Port, hypothesis_evidence, infer_role, is_response_port, mechanism, response_hypotheses,
    )
    from scripts.ib_local.learnable_precision_scales import effective_ridge

    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    uid = state.binding.identity if state.binding is not None else ''
    prev_prog = load_progress(archive, uid)
    prev_facts = [e for e in state.constraints if is_response_port(e.kind)]

    consequence_shift = 0.0
    uncertainty_before = 0.0
    uncertainty_after = 0.0
    uncertainty_delta = 0.0
    posterior_kl = 0.0
    entropy_before = 0.0
    entropy_after = 0.0
    entropy_delta = 0.0
    supported_delta = 0.0
    weakened_delta = 0.0
    top_candidate_changed = False
    surprise_z2 = 0.0
    contradiction_detected = False

    premises = getattr(state, 'binding_premises', None)
    if (isinstance(premises, dict) and premises.get('source') is not None
            and premises.get('action') is not None and state.binding is not None):
        ridge = effective_ridge(model, getattr(engine, 'relation_ridge', 0.1))
        dev = model.encoder.weight.device
        dt = model.encoder.weight.dtype
        s_p = premises['source'].to(device=dev, dtype=dt)
        a_p = premises['action'].to(device=dev, dtype=dt)
        role = state.binding.port

        d_before = mechanism(model, state, s_p, a_p, kind=Port.MOTHER, ridge=ridge)
        d_after = (mechanism(model, updated, s_p, a_p, kind=Port.MOTHER, ridge=ridge)
                   if admitted else d_before)
        consequence_shift = float((d_after['mean'] - d_before['mean']).norm().item())
        uncertainty_before = float(d_before['scale2'].mean().item())
        uncertainty_after = float(d_after['scale2'].mean().item())
        uncertainty_delta = uncertainty_after - uncertainty_before

        d_obs_before = mechanism(model, state, evidence.source, evidence.action, kind=Port.MOTHER, ridge=ridge)
        y_obs = model.encoder(evidence.outcome)
        surprise_z2 = float(
            ((y_obs - d_obs_before['mean']).square() / d_obs_before['scale2'].clamp_min(1e-6)).mean().item()
        )

        if admitted:
            if role in (Port.ACTION, Port.CONDITION) and premises.get('target') is not None:
                if prev_facts:
                    old_s = torch.cat([e.source for e in prev_facts])
                    old_a = torch.cat([e.action for e in prev_facts])
                    options = (torch.cat((s_p, s_p + old_a - old_s))[:model.memory.topk]
                               if role == Port.ACTION else torch.cat((s_p, old_s))[:model.memory.topk])
                else:
                    options = s_p
                y_tgt = model.encoder(premises['target'].to(device=dev, dtype=dt))
                inf_b = infer_role(model, state, open_role=role, condition=s_p, action=a_p,
                                   candidates=options, observed=y_tgt, ridge=ridge)
                inf_a = infer_role(model, updated, open_role=role, condition=s_p, action=a_p,
                                   candidates=options, observed=y_tgt, ridge=ridge)
                lp_b, lp_a = inf_b['log_weights'], inf_a['log_weights']
                p_b, p_a = lp_b.exp(), lp_a.exp()
                posterior_kl = float((p_a * (lp_a - lp_b)).sum().clamp_min(0.0).item())
                entropy_before = float(-(p_b * lp_b).sum().item())
                entropy_after = float(-(p_a * lp_a).sum().item())
                entropy_delta = entropy_after - entropy_before
                diff = p_a - p_b
                supported_delta = float(diff.max().item())
                weakened_delta = float(diff.min().item())
                top_candidate_changed = bool(int(lp_a.argmax().item()) != int(lp_b.argmax().item()))
            else:
                hyps, _, _ = response_hypotheses(model, d_before)
                h_count = hyps.shape[1]
                lp_b = hyps.new_full((h_count,), -math.log(max(1, h_count)))
                lp_a = hypothesis_evidence(hyps, d_before['noise'], y_obs).reshape(-1)
                p_b, p_a = lp_b.exp(), lp_a.exp()
                posterior_kl = float((p_a * (lp_a - lp_b)).sum().clamp_min(0.0).item())
                entropy_before = float(-(p_b * lp_b).sum().item())
                entropy_after = float(-(p_a * lp_a).sum().item())
                entropy_delta = entropy_after - entropy_before
                diff = p_a - p_b
                supported_delta = float(diff.max().item())
                weakened_delta = float(diff.min().item())
                top_candidate_changed = posterior_kl > 0.1

            contradiction_detected = bool(
                prev_facts and (surprise_z2 > 3.0 or (uncertainty_delta > 1e-4 and consequence_shift > 0.08))
            )

    revision_effect = (
        'none' if not admitted
        else 'initial_binding' if len(prev_facts) == 0
        else 'contradiction_revision' if contradiction_detected
        else 'supplement'
    )
    persisted = dict(prev_prog)
    g_val = 0.0 if metal_g is None else float(metal_g)
    ev_clk = int(cycle if cycle is not None else getattr(engine, 'autonomous_event_clock', 0))
    if persisted.get('opened_at_cycle') is None:
        persisted['opened_at_cycle'] = ev_clk
    if admitted:
        persisted['admitted_count'] = int(persisted['admitted_count']) + 1
        persisted['last_consequence_shift'] = float(consequence_shift)
        persisted['last_posterior_kl'] = float(posterior_kl)
        persisted['last_uncertainty_delta'] = float(uncertainty_delta)
        persisted['last_surprise_z2'] = float(surprise_z2)
        persisted['last_contradiction'] = bool(contradiction_detected)
        if len(prev_facts) >= 1 and metal_g is not None and math.isfinite(float(metal_g)):
            persisted['verified_count'] = int(persisted.get('verified_count', 0)) + 1
            persisted['realized_use_sum'] = float(persisted.get('realized_use_sum', 0.0)) + g_val
            persisted['last_verified_cycle'] = ev_clk
        if contradiction_detected:
            persisted['contradiction_pressure'] = 1.0
            persisted['consecutive_stagnant'] = 0
        else:
            persisted['contradiction_pressure'] = float(persisted['contradiction_pressure']) * 0.7
            if consequence_shift < 0.02 and g_val <= 0.0:
                persisted['consecutive_stagnant'] = int(persisted['consecutive_stagnant']) + 1
            else:
                persisted['consecutive_stagnant'] = 0
        persisted['usefulness_ema'] = 0.8 * float(persisted['usefulness_ema']) + 0.2 * g_val
    else:
        persisted['rejected_count'] = int(persisted['rejected_count']) + 1
    persisted['last_episode_id'] = evidence.fact_id or None
    if channel:
        persisted['last_channel'] = channel

    step_progress = dict(
        admitted=bool(admitted),
        revision_effect=revision_effect,
        consequence_shift=consequence_shift,
        uncertainty_before=uncertainty_before,
        uncertainty_after=uncertainty_after,
        uncertainty_delta=uncertainty_delta,
        posterior_kl=posterior_kl,
        entropy_before=entropy_before,
        entropy_after=entropy_after,
        entropy_delta=entropy_delta,
        supported_delta=supported_delta,
        weakened_delta=weakened_delta,
        top_candidate_changed=top_candidate_changed,
        surprise_z2=surprise_z2,
        contradiction_detected=contradiction_detected,
        contradiction_pressure=float(persisted['contradiction_pressure']),
        consecutive_stagnant=int(persisted['consecutive_stagnant']),
        admitted_count=int(persisted['admitted_count']),
        rejected_count=int(persisted['rejected_count']),
        verified_count=int(persisted.get('verified_count', 0)),
    )
    return dict(step=step_progress, persisted=persisted)


@torch.no_grad()
def candidate_progress_features(engine, proposals: list[dict], h: torch.Tensor) -> torch.Tensor:
    """Deterministic progress features feeding `model.question_progress_choice` in `_question_choices`."""
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    active = getattr(engine, '_active_concern', None)
    active_uid = active.get('unknown_id') if isinstance(active, dict) else None
    enc_h = F.normalize(model.encoder(h.reshape(1, -1)), dim=-1)
    dev, dt = h.device, h.dtype

    rows = []
    for prop in proposals:
        q = prop.get('question')
        uid = q['identity'] if isinstance(q, dict) else None
        is_recalled = 1.0 if prop.get('recalled') else 0.0
        is_active = 1.0 if (active_uid is not None and uid == active_uid) else 0.0

        st = prop.get('state')
        premises = getattr(st, 'binding_premises', None) if st is not None else None
        if isinstance(premises, dict) and premises.get('source') is not None and prop.get('recalled'):
            s_p = model.encoder(premises['source'].to(device=dev, dtype=dt))
            premise_align = float((enc_h * F.normalize(s_p, dim=-1)).sum().clamp(-1.0, 1.0).item())
        else:
            premise_align = 1.0

        prog = load_progress(archive, uid) if uid is not None else default_progress()
        maturity = min(2.0, math.log1p(max(0, int(prog['admitted_count']))) / 3.0)
        last_shift = math.tanh(float(prog['last_consequence_shift']))
        last_kl = math.tanh(float(prog['last_posterior_kl']))
        contradiction_p = max(0.0, min(1.0, float(prog['contradiction_pressure'])))
        stagnation = math.tanh(max(0, int(prog['consecutive_stagnant'])) / 2.0)
        rows.append([
            is_recalled,
            is_active,
            premise_align,
            maturity,
            last_shift,
            last_kl,
            contradiction_p,
            stagnation,
        ])
    return torch.tensor(rows, device=dev, dtype=dt)


def record_participation(
    archive,
    *,
    unknown_id: str,
    episode_id: int | None,
    event_clock: int,
    question_version: int,
    turn_kind: str,
    admitted: bool,
    admission_score: float,
    admission_reason: str,
    channel: str,
) -> None:
    if archive is None or not unknown_id:
        return
    ensure_tables(archive)
    archive.db.execute(
        '''INSERT INTO unknown_participation
           (unknown_id, episode_id, event_clock, question_version, turn_kind,
            admitted, admission_score, admission_reason, channel)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
        (
            unknown_id,
            episode_id,
            int(event_clock),
            int(question_version),
            str(turn_kind),
            int(bool(admitted)),
            float(admission_score),
            str(admission_reason),
            str(channel),
        ),
    )


def record_concern_transition(
    engine,
    receipt: dict | None,
    *,
    internal_beat: bool,
    channel: str,
    event_clock: int,
    bfss_state_change: float = 0.0,
    self_bytes: int = 0,
    reused_from_internal: bool | None = None,
) -> dict | None:
    """Track coherent cross-turn continuity (opened / continued / recalled / switched)."""
    if not isinstance(receipt, dict) or not receipt.get('identity'):
        return None
    uid = str(receipt['identity'])
    ver = int(receipt.get('version', 0))
    prev = getattr(engine, '_active_concern', None)
    prev_uid = prev.get('unknown_id') if isinstance(prev, dict) else None
    prev_from_internal = bool(prev.get('from_internal', False)) if isinstance(prev, dict) else False
    prev_internal_beats = int(prev.get('internal_beats', 0)) if isinstance(prev, dict) else 0

    if prev_uid is None:
        transition = 'opened'
    elif prev_uid == uid:
        transition = 'continued'
    elif receipt.get('recalled'):
        transition = 'recalled'
    else:
        transition = 'switched'

    same_as_prev_internal = (prev_uid == uid and prev_from_internal)
    reused_flag = bool(reused_from_internal) if reused_from_internal is not None else same_as_prev_internal
    if internal_beat:
        internal_beats = (prev_internal_beats + 1) if prev_uid == uid else 1
        from_internal = True
    else:
        internal_beats = prev_internal_beats if prev_uid == uid else 0
        from_internal = False

    engine._active_concern = dict(
        unknown_id=uid,
        version=ver,
        role=receipt.get('role'),
        signature=receipt.get('signature'),
        relation_identity=receipt.get('relation_identity'),
        recall_source=receipt.get('recall_source'),
        from_internal=from_internal,
        internal_beats=internal_beats,
        last_channel=channel,
        last_event_clock=int(event_clock),
    )
    return dict(
        unknown_id=uid,
        version=ver,
        previous_unknown_id=prev_uid,
        transition=transition,
        internal_beat=bool(internal_beat),
        reused_from_internal=reused_flag,
        carried_internal_beats=internal_beats,
        channel=channel,
        bfss_state_change=float(bfss_state_change),
        self_bytes=int(self_bytes),
    )


def recall_for_disambiguation(engine, archive, **kwargs):
    """Stage III Water channel: retrieve in-scope conflicting episodes and log replay cost."""
    from scripts.ib_local import stage3_autocatalytic_loop as _st3
    return _st3.recall_for_disambiguation(engine, archive, **kwargs)
