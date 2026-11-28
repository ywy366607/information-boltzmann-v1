"""Stage III: Second-order autocatalytic closed loop & stagnation-tail switcher.

Implements Stage III of `CGB_STAGE3_SECOND_ORDER_AUTOCATALYTIC_LOOP_20261127.md`:
1. Wood (木): `compute_template_disagreement_voi` & `compute_stop_context` compute exact
   linear-Gaussian VOI (`tr(M_* (Sigma - Sigma^+))`) across competing Stage II
   `ProgramTemplate`s to steer attention & action selection toward high-value disambiguation.
2. Water (水): `recall_for_disambiguation` pulls historical in-scope episodes from
   `CausalArchive` that maximize template disagreement / residual surprise and logs retrieval
   cost & replay bytes honestly to Stage I `use_ledger`.
3. Earth (土): `read_optimizer_coherence_telemetry` & `allocate_local_plasticity_budgets`
   read `ClosedLoopPlasticityAdamW` tile directional coherence `k` & fast residual energy
   `E_hat`, adjusting per-parameter `set_param_budget` by transfer & coherence.
4. Second-order proposal network `q_chi`, `StagnationRegimeSwitcher`, discovery cost accounting
   `c_n`, and hybrid continuous/discrete meta-gradients (`continuous_sensitivity_step`,
   `discrete_score_function_grad`).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import time
from typing import Any
import uuid

import torch
from torch.nn import functional as F

from scripts.ib_local.causal_relation_program import (
    Evidence,
    Port,
    RelationState,
    is_response_port,
    log_score,
    mechanism,
)


def enabled(obj: Any) -> bool:
    return int(getattr(obj, 'stage3_autocatalytic_schema', 0) or 0) >= 1


def ensure_stage3_tables(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS stage3_proposal_stats (
            template_id TEXT PRIMARY KEY,
            attempts INTEGER NOT NULL DEFAULT 0,
            hits INTEGER NOT NULL DEFAULT 0,
            total_gain REAL NOT NULL DEFAULT 0.0,
            total_cost_ms REAL NOT NULL DEFAULT 0.0,
            updated_clock INTEGER NOT NULL DEFAULT 0,
            payload TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS stage3_stagnation_state (
            key TEXT PRIMARY KEY,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS stage3_meta_policy (
            key TEXT PRIMARY KEY,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS stage3_learning_ops (
            op_id TEXT PRIMARY KEY,
            created_clock INTEGER NOT NULL,
            expire_clock INTEGER NOT NULL,
            action_idx INTEGER NOT NULL,
            action_name TEXT NOT NULL,
            features_json TEXT NOT NULL,
            pred_vec_json TEXT NOT NULL,
            behavior_probs_json TEXT NOT NULL,
            policy_param_version INTEGER NOT NULL DEFAULT 0,
            frozen_baseline REAL NOT NULL DEFAULT 0.0,
            cost_ms REAL NOT NULL DEFAULT 0.0,
            replay_bytes INTEGER NOT NULL DEFAULT 0,
            produced_template_ids_json TEXT NOT NULL DEFAULT '[]',
            recalled_episode_ids_json TEXT NOT NULL DEFAULT '[]',
            voi_logp_grad REAL NOT NULL DEFAULT 0.0,
            realized_return REAL,
            status TEXT NOT NULL DEFAULT 'pending',
            settled_clock INTEGER
        );
        CREATE INDEX IF NOT EXISTS stage3_learning_ops_status_idx
            ON stage3_learning_ops(status, created_clock);
    ''')


LEARNING_ACTIONS: tuple[str, ...] = (
    'local_refine',
    'disambiguate_recall',
    'frontier_induce',
    'compose_or_split',
)


def _default_meta_policy_state() -> dict:
    return dict(
        outcome_weights=[[0.0] * 6 for _ in range(len(LEARNING_ACTIONS))],
        policy_weights=[[0.0] * 6 for _ in range(len(LEARNING_ACTIONS))],
        policy_param_version=0,
        voi_scale_log=0.0,
        voi_param_version=0,
        e_voi_sens=0.0,
        voi_baseline=0.0,
        voi_updates_count=0,
        handover_weights=[0.0, 0.0, 0.0, 0.0],
        handover_baseline=0.0,
        baseline_return=0.0,
        pending_decision=None,
        updates_count=0,
        handover_updates_count=0,
        last_action='local_refine',
        last_realized_return=0.0,
        last_outcome_mse=0.0,
    )


def load_meta_policy_state(archive, key: str = 'global') -> dict:
    if archive is None:
        return _default_meta_policy_state()
    ensure_stage3_tables(archive)
    row = archive.db.execute(
        'SELECT payload FROM stage3_meta_policy WHERE key=?',
        (str(key),),
    ).fetchone()
    if row is None:
        return _default_meta_policy_state()
    out = _default_meta_policy_state()
    out.update(json.loads(row[0]))
    return out


def save_meta_policy_state(archive, state: dict, key: str = 'global') -> None:
    if archive is None:
        return
    ensure_stage3_tables(archive)
    payload = json.dumps(state, sort_keys=True, separators=(',', ':'), allow_nan=False)
    with archive.db:
        archive.db.execute(
            'INSERT OR REPLACE INTO stage3_meta_policy (key, payload) VALUES (?, ?)',
            (str(key), payload),
        )


def _default_stagnation_state() -> dict:
    return dict(
        consecutive_stagnant=0,
        total_windows=0,
        total_discoveries=0,
        current_wait=0,
        wait_times=[],
        regime='local_refine',
        switches=0,
        last_clock=0,
        last_positive_clock=None,
    )


def load_stagnation_state(archive, key: str = 'global') -> dict:
    if archive is None:
        return _default_stagnation_state()
    ensure_stage3_tables(archive)
    row = archive.db.execute(
        'SELECT payload FROM stage3_stagnation_state WHERE key=?',
        (str(key),),
    ).fetchone()
    if row is None:
        return _default_stagnation_state()
    out = _default_stagnation_state()
    out.update(json.loads(row[0]))
    return out


def save_stagnation_state(archive, state: dict, key: str = 'global') -> None:
    if archive is None:
        return
    ensure_stage3_tables(archive)
    payload = json.dumps(state, sort_keys=True, separators=(',', ':'), allow_nan=False)
    with archive.db:
        archive.db.execute(
            'INSERT OR REPLACE INTO stage3_stagnation_state (key, payload) VALUES (?, ?)',
            (str(key), payload),
        )


def configure(
    engine,
    *,
    voi_scale: float = 1.0,
    stagnation_threshold: int = 4,
    min_budget: float = 0.65,
    max_budget: float = 1.25,
    meta_lr: float = 0.05,
    prior_weight: float | None = None,
) -> dict:
    from scripts.ib_local import stage2_generative_templates as st2

    if not st2.enabled(engine):
        st2.configure(engine, prior_weight=prior_weight)
    elif prior_weight is not None:
        st2.configure(engine, prior_weight=prior_weight)

    vs = float(voi_scale)
    st_th = max(1, int(stagnation_threshold))
    bmin = max(0.05, float(min_budget))
    bmax = max(bmin, float(max_budget))
    mlr = max(1e-5, float(meta_lr))

    for target in (engine, engine.model):
        target.stage3_autocatalytic_schema = 1
        target.stage3_voi_scale = vs
        target.stage3_stagnation_threshold = st_th
        target.stage3_min_budget = bmin
        target.stage3_max_budget = bmax
        target.stage3_meta_lr = mlr

    archive = getattr(engine.model, '_causal_archive', None)
    if archive is not None:
        ensure_stage3_tables(archive)
        if archive.db.execute("SELECT 1 FROM stage3_stagnation_state WHERE key='global'").fetchone() is None:
            save_stagnation_state(archive, _default_stagnation_state(), key='global')

    return dict(
        schema=1,
        voi_scale=vs,
        stagnation_threshold=st_th,
        min_budget=bmin,
        max_budget=bmax,
        meta_lr=mlr,
    )


def _regime_voi_multiplier(regime: str) -> float:
    if regime == 'topic_or_template_switch':
        return 2.0
    if regime == 'disambiguate_experiment':
        return 1.75
    return 1.0


def _diagonal_voi_from_predictions(
    means: torch.Tensor,
    vars_t: torch.Tensor,
    weights: torch.Tensor,
    sensitivity: torch.Tensor | None = None,
) -> tuple[float, float, float]:
    """Compute exact diagonal linear-Gaussian VOI: tr(M_* (Sigma_0 - Sigma^+)).

    Returns (voi, total_disagreement, mean_noise_var).
    """
    w = weights / weights.sum().clamp_min(1e-12)
    w_col = w.view(-1, *([1] * (means.ndim - 1)))
    bar_mu = (w_col * means).sum(0)
    # Epistemic disagreement variance d_d^2 across competing templates
    d2 = (w_col * (means - bar_mu.unsqueeze(0)).square()).sum(0).clamp_min(0.0)
    # Aleatoric observation noise variance r_d
    r = (w_col * vars_t.clamp_min(1e-8)).sum(0)
    # Linear-Gaussian posterior variance reduction: Sigma_0 - Sigma^+ = d^4 / (r + d^2)
    denom = (r + d2).clamp_min(1e-12)
    reduction = torch.where(d2 > 0.0, (d2 * d2) / denom, torch.zeros_like(d2))
    if sensitivity is not None:
        m_star = sensitivity.to(device=reduction.device, dtype=reduction.dtype).clamp_min(0.0)
        voi_t = (m_star * reduction).sum()
    else:
        voi_t = reduction.sum()
    voi = float(voi_t.detach())
    return (voi if math.isfinite(voi) and voi > 0.0 else 0.0), float(d2.sum().detach()), float(r.mean().detach())


def _fit_vector_to_dim(vec: torch.Tensor, dim: int) -> torch.Tensor:
    v = vec.reshape(1, -1)
    if v.shape[-1] == dim:
        return v
    if v.shape[-1] > dim:
        return v[:, :dim]
    return F.pad(v, (0, dim - v.shape[-1]))


@torch.no_grad()
def compute_template_disagreement_voi(
    engine,
    cues: list[dict],
    *,
    templates=None,
    belief_weights: torch.Tensor | None = None,
    target_sensitivity: torch.Tensor | None = None,
    utterance_bytes: bytes = b'',
    ridge: float | None = None,
) -> dict[str, dict]:
    """Wood (木): score each candidate object/cue by VOI under competing `ProgramTemplate`s."""
    from scripts.ib_local import stage2_generative_templates as st2

    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    voi_scale = float(getattr(engine, 'stage3_voi_scale', 1.0) or 1.0)
    stag = load_stagnation_state(archive)
    meta_st = load_meta_policy_state(archive) if archive is not None else _default_meta_policy_state()
    chi_voi = float(meta_st.get('voi_scale_log', 0.0))
    voi_param_ver = int(meta_st.get('voi_param_version', 0))
    voi_baseline = float(meta_st.get('voi_baseline', 0.0))
    learned_mult = math.exp(max(-0.7, min(0.9, chi_voi)))
    base_mult = _regime_voi_multiplier(str(stag.get('regime', 'local_refine'))) * voi_scale
    mult = base_mult * learned_mult

    if templates is None and archive is not None:
        all_active = st2.list_templates(archive, active_only=True)
        induced = [t for t in all_active if not t.metadata.get('seed')]
        pool = induced[:6] if len(induced) >= 2 else all_active[:6]
    else:
        pool = list(templates or ())

    out: dict[str, dict] = {}
    if not cues:
        return out

    ridge_val = float(ridge if ridge is not None else getattr(engine, 'relation_ridge', 0.1))

    # Build normalized template belief weights (using empirical proposal_distribution q_chi when archive present).
    if belief_weights is not None and len(belief_weights) == len(pool) and len(pool) >= 1:
        w_base = belief_weights.detach().float().clamp_min(1e-8)
    elif len(pool) >= 1 and archive is not None:
        prop = proposal_distribution(archive, pool)
        w_base = torch.tensor(
            [float((prop.get(t.template_id) or {}).get('prob', 0.1)) + 0.05 for t in pool],
            dtype=torch.float32,
        )
    elif len(pool) >= 1:
        # Without archive history, use uniform uninformative prior weights (never raw MDL sum).
        w_base = torch.ones(len(pool), dtype=torch.float32)
    else:
        w_base = torch.ones(1, dtype=torch.float32)

    gp = getattr(model, 'gaze_pointer', None)
    raw_dim = int(model.memory.source.shape[-1])
    dev = model.encoder.weight.device
    cond_raw = None

    for c in cues:
        cid = str(c['object_id'])
        if bool(c.get('zero_info', False)) or float(c.get('noise_var', 0.0) or 0.0) == float('inf'):
            out[cid] = dict(voi=0.0, raw_voi=0.0, disagreement=0.0, noise_var=float('inf'))
            continue

        obs_preds = c.get('obs_predictions')
        if obs_preds is not None:
            if len(obs_preds) < 2:
                out[cid] = dict(voi=0.0, raw_voi=0.0, disagreement=0.0, noise_var=1.0)
                continue
            mu_list = []
            var_list = []
            extra_noise = float(c.get('noise_var', 0.0) or 0.0)
            for item in obs_preds:
                if isinstance(item, dict):
                    mu_t = torch.as_tensor(item['mean'], dtype=torch.float32, device=dev).reshape(-1)
                    v_t = torch.as_tensor(item.get('var', 1e-3), dtype=torch.float32, device=dev).reshape(-1)
                else:
                    mu_t = torch.as_tensor(item[0], dtype=torch.float32, device=dev).reshape(-1)
                    v_t = torch.as_tensor(item[1], dtype=torch.float32, device=dev).reshape(-1)
                if v_t.numel() == 1 and mu_t.numel() > 1:
                    v_t = v_t.expand_as(mu_t)
                mu_list.append(mu_t)
                var_list.append(v_t + extra_noise)
            means = torch.stack(mu_list, 0)
            vars_t = torch.stack(var_list, 0)
            w = w_base if len(w_base) == len(mu_list) else torch.ones(len(mu_list), dtype=torch.float32, device=dev)
            sens = c.get('sensitivity', target_sensitivity)
            raw_voi, diag_val, nvar = _diagonal_voi_from_predictions(means, vars_t, w.to(dev), sens)
            out[cid] = dict(
                voi=float(raw_voi * mult),
                raw_voi=float(raw_voi),
                unscaled_voi=float(raw_voi * base_mult),
                voi_scale_log=chi_voi,
                voi_param_version=voi_param_ver,
                voi_baseline=voi_baseline,
                disagreement=diag_val,
                noise_var=nvar,
            )
            continue

        if len(pool) < 2:
            out[cid] = dict(voi=0.0, raw_voi=0.0, disagreement=0.0, noise_var=1.0)
            continue

        if cond_raw is None:
            from scripts.ib_local.gaze_pointer import read_body_state
            h = read_body_state(engine, d_model=raw_dim, device=dev)
            cond_raw = _fit_vector_to_dim(h, raw_dim).to(dtype=model.encoder.weight.dtype, device=dev)

        from scripts.ib_local.gaze_pointer import encode_sensory_bytes
        if gp is not None and cid in getattr(gp, 'fingerprints', {}):
            fp = gp.relative_fingerprint(cid)
            fp_raw = _fit_vector_to_dim(fp, raw_dim).to(dtype=model.encoder.weight.dtype, device=dev)
            if utterance_bytes:
                enc_u = encode_sensory_bytes(engine, utterance_bytes, d_model=raw_dim, device=dev)
                utt_raw = _fit_vector_to_dim(enc_u, raw_dim).to(dtype=model.encoder.weight.dtype, device=dev)
                act_raw = 0.5 * fp_raw + 0.5 * utt_raw
            else:
                act_raw = fp_raw
        else:
            cue_bytes = (
                utterance_bytes
                + b'|'
                + str(c.get('label', cid)).encode('utf-8')
                + b'|'
                + str(c.get('description', '')).encode('utf-8')
            )
            enc_b = encode_sensory_bytes(engine, cue_bytes, d_model=raw_dim, device=dev)
            act_raw = _fit_vector_to_dim(enc_b, raw_dim).to(dtype=model.encoder.weight.dtype, device=dev)

        mu_list = []
        var_list = []
        w_list = []
        for idx, tmpl in enumerate(pool):
            rec = st2.execute_program_template(
                model, tmpl, {Port.CONDITION: cond_raw, Port.ACTION: act_raw}, archive=archive, ridge=ridge_val,
            )
            pv = rec.output_by_port.get(Port.MOTHER) or rec.output_by_port.get(Port.DECISION)
            if pv is not None and isinstance(pv.metadata, dict) and 'mean' in pv.metadata and 'scale2' in pv.metadata:
                dist = pv.metadata
            else:
                t_state = st2._template_state(model, tmpl, None, archive)
                dist = mechanism(model, t_state, cond_raw, act_raw, kind=Port.MOTHER, ridge=ridge_val)
            mu = dist['mean'][0].detach().float()
            s2 = dist['scale2'][0].detach().float()
            if 'df' in dist and dist['df'] is not None:
                df_val = max(2.5, float(torch.as_tensor(dist['df']).detach().float().mean()))
                s2 = s2 * (df_val / (df_val - 2.0))
            if s2.numel() == 1 and mu.numel() > 1:
                s2 = s2.expand_as(mu)
            mu_list.append(mu)
            var_list.append(s2)
            app_factor = 1.0 if bool(rec.applicable) else 0.1
            w_list.append(float(w_base[idx]) * app_factor)

        means = torch.stack(mu_list, 0)
        vars_t = torch.stack(var_list, 0)
        w_t = torch.tensor(w_list, dtype=torch.float32, device=means.device)
        sens = c.get('sensitivity', target_sensitivity)
        raw_voi, diag_val, nvar = _diagonal_voi_from_predictions(means, vars_t, w_t, sens)
        out[cid] = dict(
            voi=float(raw_voi * mult),
            raw_voi=float(raw_voi),
            unscaled_voi=float(raw_voi * base_mult),
            voi_scale_log=chi_voi,
            voi_param_version=voi_param_ver,
            voi_baseline=voi_baseline,
            disagreement=diag_val,
            noise_var=nvar,
        )
    engine._stage3_last_max_voi = max((float(v.get('voi', 0.0)) for v in out.values()), default=0.0)
    return out


def compute_stop_context(
    engine,
    *,
    utterance_bytes: bytes,
    cues: list[dict],
    voi_map: dict[str, dict],
    kind: str = 'handover',
) -> dict:
    """Compute separated Wood stop diagnostic features (`handover`, `recipient_out`, `attention_in`)."""
    active_concern = getattr(engine, '_active_concern', None)
    open_pressure = 1.0 if isinstance(active_concern, dict) and active_concern.get('unknown_id') else 0.0
    byte_cov = min(1.0, float(len(utterance_bytes)) / 128.0) if kind == 'handover' else 0.0
    known_ratio = (
        float(sum(1 for c in cues if not bool(c.get('has_unread', False)))) / float(max(1, len(cues)))
        if kind == 'attention_in'
        else 0.0
    )
    max_voi = max((float(v.get('voi', 0.0)) for v in voi_map.values()), default=0.0)
    exp_voi = float(math.tanh(max_voi))
    # Never inject utterance-length or inbox-status heuristics into recipient_out selection.
    if kind == 'recipient_out':
        stop_logit_bias = 0.0
    elif kind == 'attention_in':
        stop_logit_bias = float(0.5 * known_ratio - 0.8 * exp_voi)
    else:
        stop_logit_bias = float(-1.2 * open_pressure - 0.8 * exp_voi)
    return dict(
        kind=str(kind),
        open_concern_pressure=open_pressure,
        byte_coverage=byte_cov,
        cue_known_ratio=known_ratio,
        expected_marginal_voi=exp_voi,
        stop_logit_bias=stop_logit_bias,
    )


@torch.no_grad()
def recall_for_disambiguation(
    engine,
    archive,
    *,
    active_templates=None,
    open_concern: dict | None = None,
    latest_evidence: Evidence | None = None,
    max_results: int = 6,
    min_responsibility: float = 0.05,
    clock: int | None = None,
) -> dict:
    """Water (水): retrieve in-scope historical episodes that maximize template conflict/surprise."""
    from scripts.ib_local import stage1_prior_and_ledger as st1
    from scripts.ib_local import stage2_generative_templates as st2
    from scripts.ib_local.shared_unknown_bindings import _evidence

    t0 = time.perf_counter()
    model = engine.model
    if archive is None:
        return dict(
            recalled_episode_ids=(),
            scores=(),
            in_scope_count=0,
            out_of_scope_filtered=0,
            replay_bytes=0,
            compute_ms=0.0,
        )

    clock_i = int(clock if clock is not None else (getattr(getattr(model, 'memory', None), 'clock', 0) or 0))
    tmpls = list(active_templates) if active_templates is not None else st2.list_templates(archive, active_only=True)
    ridge = float(getattr(engine, 'relation_ridge', 0.1))

    candidate_eids: list[int] = []
    seen_eids: set[int] = set()
    for t in tmpls:
        for ref in t.evidence_refs:
            if ref.startswith('episode:'):
                try:
                    eid = int(ref.split(':', 1)[1])
                    if eid not in seen_eids:
                        seen_eids.add(eid)
                        candidate_eids.append(eid)
                except ValueError:
                    pass
    for (eid,) in archive.db.execute('SELECT id FROM episodes ORDER BY id DESC LIMIT 48').fetchall():
        eid_i = int(eid)
        if eid_i not in seen_eids:
            seen_eids.add(eid_i)
            candidate_eids.append(eid_i)

    scoped_tmpls = [t for t in tmpls if t.scope_axes]
    in_scope_evs: list[tuple[int, Evidence]] = []
    out_of_scope_filtered = 0
    replay_bytes = 0

    for eid in candidate_eids:
        try:
            evs = _evidence(archive, eid)
        except Exception:
            continue
        ev = next((x for x in evs if is_response_port(x.kind) and x.observed), None)
        if ev is None:
            continue
        replay_bytes += sum(int(t.element_size() * t.nelement()) for t in (ev.source, ev.action, ev.outcome))
        if scoped_tmpls:
            if not any(bool(t.applicable(ev.source).all()) for t in scoped_tmpls):
                out_of_scope_filtered += 1
                continue
        in_scope_evs.append((eid, ev))

    if not in_scope_evs:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dict(
            recalled_episode_ids=(),
            scores=(),
            in_scope_count=0,
            out_of_scope_filtered=out_of_scope_filtered,
            replay_bytes=replay_bytes,
            compute_ms=elapsed_ms,
        )

    latest_enc = None
    if latest_evidence is not None:
        latest_enc = latest_evidence.outcome if latest_evidence.encoded else model.encoder(latest_evidence.outcome)

    scored: list[tuple[float, int, Evidence]] = []
    for eid, ev in in_scope_evs:
        ev_fid = str(ev.fact_id or f'episode:{eid}')
        y_enc = ev.outcome if ev.encoded else model.encoder(ev.outcome)
        ls_vals = []
        for t in tmpls[:4]:
            ll_t, _ = st2.program_joint_log_likelihood(
                model,
                t,
                {Port.CONDITION: ev.source, Port.ACTION: ev.action},
                {Port.MOTHER: y_enc},
                archive=archive,
                ridge=ridge,
                exclude_fact=ev_fid,
            )
            ls_vals.append(float(ll_t.mean()))
        disagreement_score = (max(ls_vals) - min(ls_vals)) if len(ls_vals) >= 2 else 0.0
        residual_surprise = (-sum(ls_vals) / len(ls_vals)) if ls_vals else 0.0
        conflict = 0.0
        if latest_enc is not None and latest_evidence is not None:
            sim_cond = float(F.cosine_similarity(ev.source, latest_evidence.source, dim=-1).mean())
            out_diff = float((y_enc - latest_enc).norm())
            conflict = max(0.0, sim_cond) * out_diff
        total_score = disagreement_score + 0.5 * residual_surprise + conflict
        scored.append((total_score, eid, ev))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[:max(1, int(max_results))]
    recalled_ids = tuple(eid for _, eid, _ in top)
    top_scores = tuple(float(sc) for sc, _, _ in top)

    # Actively consume top recalled experiences: update suspended inference frame & responsibility-weighted template stats.
    from scripts.ib_local import primal_sufficient_stats as _pss

    uid = str((open_concern or {}).get('unknown_id') or '')
    fid = (open_concern or {}).get('frame_id')
    frame = (
        st2.load_inference_frame(archive, uid, frame_id=fid, active_only=True)
        if (uid or fid)
        else None
    )
    entropy_before = None
    entropy_after = None
    ranking_changed = False
    stats_updated_templates: list[str] = []
    consumed_eids: list[int] = []
    responsibilities: dict[int, dict[str, float]] = {}
    resp_sums: dict[str, float] = {}
    frame_updated = False
    if frame is not None and frame.log_weights:
        lw_b = torch.tensor(frame.log_weights, dtype=torch.float64)
        w_b = lw_b.exp()
        entropy_before = float(-(w_b * lw_b.clamp_min(-50.0)).sum())
        best_before = frame.candidate_ids[int(w_b.argmax())] if frame.candidate_ids else None
    else:
        best_before = None

    for _, eid, ev in top:
        did_consume_ev = False
        ev_fid = str(ev.fact_id or f'episode:{eid}')
        if frame is not None:
            prev_len = len(frame.observed_event_ids)
            frame = st2.update_frame_with_evidence(
                archive, model, frame, ev, templates=tmpls, ridge=ridge, clock=clock_i,
            )
            if len(frame.observed_event_ids) > prev_len:
                frame_updated = True
                did_consume_ev = True
        elig = [
            t for t in tmpls
            if not t.metadata.get('seed') and (not t.scope_axes or bool(t.applicable(ev.source).all()))
        ]
        if elig:
            y_enc_r = ev.outcome if ev.encoded else model.encoder(ev.outcome)
            ll_list = []
            for t in elig:
                ll_r, _ = st2.program_joint_log_likelihood(
                    model, t,
                    {Port.CONDITION: ev.source, Port.ACTION: ev.action},
                    {Port.MOTHER: y_enc_r},
                    archive=archive, ridge=ridge, exclude_fact=ev_fid,
                )
                ll_list.append(float(ll_r.sum()))
            log_post = (
                torch.tensor(ll_list, dtype=torch.float64, device=ev.source.device)
                + st2.template_log_prior(elig, device=ev.source.device, dtype=torch.float64, archive=archive, model=model)
            )
            resp_probs = log_post.softmax(0).tolist()
            ep_resp: dict[str, float] = {}
            for t, r_f in zip(elig, resp_probs):
                r_val = float(r_f)
                ep_resp[t.template_id] = r_val
                if r_val < float(min_responsibility):
                    continue
                cur_st = _pss.load_template_sufficient_stats(archive, t.template_id)
                if cur_st is not None and eid in cur_st.evidence_eids:
                    continue
                up_st = _pss.add_evidence_to_template_stats(
                    model, archive, t.template_id, ev, weight=r_val, clock=clock_i,
                )
                if up_st is not None:
                    if t.template_id not in stats_updated_templates:
                        stats_updated_templates.append(t.template_id)
                    resp_sums[t.template_id] = resp_sums.get(t.template_id, 0.0) + r_val
                    did_consume_ev = True
            responsibilities[int(eid)] = ep_resp
        if did_consume_ev:
            consumed_eids.append(int(eid))

    if frame is not None and frame.log_weights:
        lw_a = torch.tensor(frame.log_weights, dtype=torch.float64)
        w_a = lw_a.exp()
        entropy_after = float(-(w_a * lw_a.clamp_min(-50.0)).sum())
        best_after = frame.candidate_ids[int(w_a.argmax())] if frame.candidate_ids else None
        ranking_changed = (best_before is not None and best_after is not None and best_after != best_before)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    altered_flag = bool(
        ranking_changed
        or (entropy_before is not None and entropy_after is not None and abs(entropy_after - entropy_before) > 1e-4)
        or stats_updated_templates
    )
    consumption_report = dict(
        frame_updated=frame_updated,
        entropy_before=entropy_before,
        entropy_after=entropy_after,
        ranking_changed=ranking_changed,
        stats_updated_templates=tuple(stats_updated_templates),
        consumed_episode_ids=tuple(consumed_eids),
        responsibilities=responsibilities,
    )

    if st1.enabled(model):
        credited_tmpl = None
        if resp_sums:
            best_tid = max(resp_sums, key=lambda k: resp_sums[k])
            credited_tmpl = next((t for t in tmpls if t.template_id == best_tid), None)
        ledger_eids = tuple(consumed_eids) if consumed_eids else recalled_ids
        st1.record_use_ledger(
            archive,
            use_id=f'recall:{clock_i}:{hash(ledger_eids) & 0xffffffff:08x}',
            created_clock=clock_i,
            source_event_ids=tuple(f'episode:{eid}' for eid in ledger_eids),
            action_id=None,
            reply_to_action_id=None,
            unknown_id=uid,
            relation_id=0,
            relation_version=1,
            program_id=(credited_tmpl.template_id if credited_tmpl is not None else None),
            program_version=(credited_tmpl.version if credited_tmpl is not None else None),
            premise_hash='stage3_recall',
            coord_ver=st1.coordinate_version(model),
            used_at_decision='water_recall',
            policy_version=1,
            retrieved=True,
            altered_decision=altered_flag,
            prediction_before_norm=entropy_before,
            prediction_after_norm=(entropy_after if entropy_after is not None else (top_scores[0] if top_scores else None)),
            observed_target_ids=(),
            settlement_id=None,
            measurement_status=('consumed' if consumed_eids else 'retrieved_pending'),
            compute_ms=elapsed_ms,
            replay_bytes=replay_bytes,
        )

    return dict(
        recalled_episode_ids=recalled_ids,
        consumed_episode_ids=tuple(consumed_eids),
        scores=top_scores,
        in_scope_count=len(in_scope_evs),
        out_of_scope_filtered=out_of_scope_filtered,
        replay_bytes=replay_bytes,
        compute_ms=elapsed_ms,
        consumption_report=consumption_report,
    )


@torch.no_grad()
def read_optimizer_coherence_telemetry(optimizer) -> dict:
    """Read per-group directional coherence `k` & fast energy `E_hat` from CGB-CPD optimizer state."""
    if optimizer is None:
        return dict(has_cpd_state=False, active_param_count=0, mean_coherence_k=0.0, mean_residual_energy=0.0, oscillating_fraction=0.0, group_coherence={})

    k_vals: list[float] = []
    e_vals: list[float] = []
    osc_count = 0
    total_tracked = 0
    group_coh: dict[int, float] = {}
    has_cpd = False

    for g_idx, group in enumerate(getattr(optimizer, 'param_groups', ())):
        g_ks: list[float] = []
        for p in group.get('params', ()):
            st = optimizer.state.get(p)
            if not isinstance(st, dict):
                continue
            if 'cpd_gate' in st:
                has_cpd = True
                g_mean = float(st['cpd_gate'].detach().float().mean())
                k_vals.append(g_mean)
                g_ks.append(g_mean)
                e_mass = max(float(st.get('cpd_e_mass', 1.0) or 1.0), 1e-8)
                if 'cpd_fast_energy' in st:
                    e_mean = float((st['cpd_fast_energy'].detach().float() / e_mass).mean())
                else:
                    e_mean = 0.0
                e_vals.append(e_mean)
                total_tracked += 1
                if g_mean < 0.2 and e_mean > 0.0:
                    osc_count += 1
            elif 'exp_avg' in st and 'cpd_self_energy' in st and 'cpd_e_mass' in st:
                # Fused CUDA path may populate cpd_fast_energy / cpd_self_energy without cpd_gate
                has_cpd = True
                s_mean = float(st['exp_avg'].detach().float().square().mean())
                n_mean = float(st['cpd_self_energy'].detach().float().mean())
                k_est = max(0.0, min(1.0, (s_mean - n_mean) / max(s_mean, 1e-12))) if s_mean > 0.0 else 0.0
                k_vals.append(k_est)
                g_ks.append(k_est)
                e_mass = max(float(st.get('cpd_e_mass', 1.0) or 1.0), 1e-8)
                e_mean = float((st['cpd_fast_energy'].detach().float() / e_mass).mean()) if 'cpd_fast_energy' in st else 0.0
                e_vals.append(e_mean)
                total_tracked += 1
                if k_est < 0.2 and e_mean > 0.0:
                    osc_count += 1
        if g_ks:
            group_coh[g_idx] = float(sum(g_ks) / len(g_ks))

    return dict(
        has_cpd_state=has_cpd,
        active_param_count=total_tracked,
        mean_coherence_k=(sum(k_vals) / len(k_vals) if k_vals else 0.0),
        mean_residual_energy=(sum(e_vals) / len(e_vals) if e_vals else 0.0),
        oscillating_fraction=(float(osc_count) / float(total_tracked) if total_tracked > 0 else 0.0),
        group_coherence=group_coh,
    )


@torch.no_grad()
def allocate_local_plasticity_budgets(
    engine,
    *,
    transfer_scores: dict[int, float] | None = None,
    participation_ratios: dict[int, float] | None = None,
    min_budget: float | None = None,
    max_budget: float | None = None,
) -> dict:
    """Earth (土): adjust per-parameter learning budgets normalized by actual parameter count sum_g N_g b_g <= sum_g N_g."""
    optimizer = getattr(engine, 'optimizer', None)
    telemetry = read_optimizer_coherence_telemetry(optimizer)
    if optimizer is None or not hasattr(optimizer, 'set_param_budget'):
        return dict(applied=False, reason='no_budget_capable_optimizer', per_group_budgets={}, telemetry=telemetry)

    b_min = float(min_budget if min_budget is not None else getattr(engine, 'stage3_min_budget', 0.65))
    b_max = float(max_budget if max_budget is not None else getattr(engine, 'stage3_max_budget', 1.25))
    groups = list(getattr(optimizer, 'param_groups', ()))
    if not groups:
        return dict(applied=False, reason='empty_param_groups', per_group_budgets={}, telemetry=telemetry)

    raw_scores: dict[int, float] = {}
    param_counts: dict[int, int] = {}
    for g_idx, group in enumerate(groups):
        part = float((participation_ratios or {}).get(g_idx, 1.0))
        trans = float((transfer_scores or {}).get(g_idx, 0.0))
        coh = float(telemetry['group_coherence'].get(g_idx, 0.5 if not telemetry['has_cpd_state'] else telemetry['mean_coherence_k']))
        raw_scores[g_idx] = max(0.05, part * max(0.1, 1.0 + trans) * (0.5 + coh))
        param_counts[g_idx] = max(1, sum(int(p.numel()) for p in group.get('params', ())))

    total_params = float(sum(param_counts.values()))
    weighted_mean = sum(float(param_counts[g]) * raw_scores[g] for g in range(len(groups))) / max(total_params, 1.0)
    per_group_budgets: dict[int, float] = {}
    for g_idx in range(len(groups)):
        per_group_budgets[g_idx] = max(b_min, min(b_max, raw_scores[g_idx] / max(weighted_mean, 1e-8)))

    cur_weighted_mean = sum(float(param_counts[g]) * per_group_budgets[g] for g in range(len(groups))) / max(total_params, 1.0)
    if cur_weighted_mean > 1.0 + 1e-9:
        if b_min <= 1.0:
            excess_num = max(0.0, total_params * (1.0 - b_min))
            excess_den = sum(
                float(param_counts[g]) * max(0.0, per_group_budgets[g] - b_min)
                for g in range(len(groups))
            )
            if excess_den > 1e-12:
                alpha = min(1.0, excess_num / excess_den)
                for g_idx in range(len(groups)):
                    per_group_budgets[g_idx] = float(
                        b_min + alpha * max(0.0, per_group_budgets[g_idx] - b_min)
                    )
        else:
            scale = 1.0 / cur_weighted_mean
            for g_idx in range(len(groups)):
                per_group_budgets[g_idx] = float(per_group_budgets[g_idx] * scale)

    for g_idx, group in enumerate(groups):
        b = float(per_group_budgets[g_idx])
        for p in group.get('params', ()):
            optimizer.set_param_budget(p, b)

    return dict(
        applied=True,
        per_group_budgets=per_group_budgets,
        param_counts=param_counts,
        param_weighted_mean=float(
            sum(float(param_counts[g]) * per_group_budgets[g] for g in range(len(groups))) / max(total_params, 1.0)
        ),
        telemetry=telemetry,
    )


def _read_proposal_record_payload(raw_payload: str | None, att: int, hits: int, tg: float) -> dict:
    try:
        d = json.loads(raw_payload or '{}') if raw_payload else {}
    except Exception:
        d = {}
    return dict(
        proposed_count=int(d.get('proposed_count', att)),
        verified_count=int(d.get('verified_count', hits)),
        executed_count=int(d.get('executed_count', 0)),
        realized_pos_count=int(d.get('realized_pos_count', 0)),
        realized_neg_count=int(d.get('realized_neg_count', 0)),
        realized_cf_gain=float(d.get('realized_cf_gain', tg)),
        last_hit=bool(d.get('last_hit', False)),
        last_gain=float(d.get('last_gain', 0.0)),
    )


def update_proposal_stats(
    archive,
    *,
    template_id: str,
    hit: bool | None = None,
    event_kind: str = 'utility_settled',
    dl_gain_nats: float = 0.0,
    cost_ms: float = 0.0,
    clock: int = 0,
) -> dict:
    """Update separated proposal/verification/execution/utility stats (`amortized_uses` only on `executed`)."""
    hit_b = bool(hit) if hit is not None else (float(dl_gain_nats) > 0.0)
    if archive is None:
        return dict(
            template_id=template_id, event_kind=str(event_kind),
            attempts=1, hits=(1 if hit_b else 0), total_gain=float(dl_gain_nats), total_cost_ms=float(cost_ms),
        )
    ensure_stage3_tables(archive)
    row = archive.db.execute(
        'SELECT attempts, hits, total_gain, total_cost_ms, payload FROM stage3_proposal_stats WHERE template_id=?',
        (str(template_id),),
    ).fetchone()
    if row is None:
        att, hits, t_gain, t_cost = 0, 0, 0.0, 0.0
        meta_p = _read_proposal_record_payload(None, 0, 0, 0.0)
    else:
        att, hits, t_gain, t_cost = int(row[0]), int(row[1]), float(row[2]), float(row[3])
        meta_p = _read_proposal_record_payload(row[4], att, hits, t_gain)

    ek = str(event_kind or 'utility_settled')
    if ek == 'proposed':
        att += 1
        meta_p['proposed_count'] += 1
        if hit_b:
            hits += 1
            meta_p['verified_count'] += 1
    elif ek == 'verified':
        if meta_p['proposed_count'] <= meta_p['verified_count']:
            att += 1
            meta_p['proposed_count'] += 1
        if hit_b:
            hits += 1
            meta_p['verified_count'] += 1
        t_gain += float(dl_gain_nats)
    elif ek == 'executed':
        meta_p['executed_count'] += 1
    else:  # 'utility_settled'
        att += 1
        if hit_b:
            hits += 1
            meta_p['realized_pos_count'] += 1
        elif float(dl_gain_nats) < -1e-4:
            meta_p['realized_neg_count'] += 1
        meta_p['realized_cf_gain'] += float(dl_gain_nats)
        t_gain += float(dl_gain_nats)

    t_cost += float(cost_ms)
    meta_p['last_hit'] = bool(hit_b)
    meta_p['last_gain'] = float(dl_gain_nats)
    payload = json.dumps(meta_p, separators=(',', ':'))
    has_tmpls = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='generative_templates'"
    ).fetchone()
    with archive.db:
        archive.db.execute(
            'INSERT OR REPLACE INTO stage3_proposal_stats VALUES (?,?,?,?,?,?,?)',
            (str(template_id), att, hits, t_gain, t_cost, int(clock), payload),
        )
        if has_tmpls is not None and ek == 'executed':
            t_row = archive.db.execute(
                'SELECT version, amortized_uses, payload FROM generative_templates WHERE template_id = ?',
                (str(template_id),),
            ).fetchone()
            if t_row is not None:
                t_ver, col_uses, raw_t_payload = int(t_row[0]), int(t_row[1] or 0), t_row[2]
                t_rec = json.loads(raw_t_payload)
                new_uses = max(col_uses, int(t_rec.get('amortized_uses', 0) or 0)) + 1
                t_rec['amortized_uses'] = new_uses
                new_t_payload = json.dumps(t_rec, sort_keys=True, separators=(',', ':'), allow_nan=False)
                archive.db.execute(
                    'UPDATE generative_templates SET amortized_uses = ?, updated_clock = ?, payload = ? WHERE template_id = ?',
                    (new_uses, int(clock), new_t_payload, str(template_id)),
                )
                has_vers = archive.db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='generative_template_versions'"
                ).fetchone()
                if has_vers is not None:
                    archive.db.execute(
                        'UPDATE generative_template_versions SET payload = ? WHERE template_id = ? AND version = ?',
                        (new_t_payload, str(template_id), t_ver),
                    )
    return dict(
        template_id=template_id,
        event_kind=ek,
        attempts=att,
        hits=hits,
        proposed_count=meta_p['proposed_count'],
        verified_count=meta_p['verified_count'],
        executed_count=meta_p['executed_count'],
        realized_pos_count=meta_p['realized_pos_count'],
        total_gain=t_gain,
        total_cost_ms=t_cost,
    )


def proposal_distribution(
    archive,
    templates,
    *,
    context_source: torch.Tensor | None = None,
) -> dict[str, dict]:
    """Empirical context-conditioned proposal distribution q_chi(F | K, H) from verified proposal stats."""
    stats_map: dict[str, dict] = {}
    if archive is not None:
        ensure_stage3_tables(archive)
        for tid, att, hits, tg, tc, raw_p in archive.db.execute(
            'SELECT template_id, attempts, hits, total_gain, total_cost_ms, payload FROM stage3_proposal_stats'
        ).fetchall():
            mp = _read_proposal_record_payload(raw_p, int(att), int(hits), float(tg))
            mp.update(attempts=int(att), hits=int(hits), total_gain=float(tg), total_cost_ms=float(tc))
            stats_map[str(tid)] = mp

    pool = list(templates or ())
    if not pool:
        return {}
    from scripts.ib_local.compositional_contracts import template_proposal_bonus
    eng_p = getattr(archive, 'engine', None) if archive is not None else None
    mdl_p = None if eng_p is None else getattr(eng_p, 'model', None)
    enc_dim_p = int(getattr(getattr(mdl_p, 'encoder', None), 'out_features', 0) or 0)
    logits: list[float] = []
    p_hits: list[float] = []
    costs: list[float] = []
    for t in pool:
        rec = stats_map.get(t.template_id)
        if rec is not None and rec['proposed_count'] > 0:
            den = rec['proposed_count']
            num = rec['verified_count']
            tc = float(rec['total_cost_ms'])
            cf_bonus = 0.1 * max(-1.0, min(2.0, float(rec['realized_cf_gain'])))
        elif rec is not None:
            den = rec['attempts']
            num = rec['hits']
            tc = float(rec['total_cost_ms'])
            cf_bonus = 0.0
        else:
            den, num, tc, cf_bonus = 0, 0, 0.0, 0.0
        p_n = float(num + 1) / float(den + 2)
        c_prop_test = (tc / float(max(1, den))) if den > 0 else 1.0
        c_n = (c_prop_test / max(p_n, 1e-3)) + 0.1
        app_pen = 0.0
        if context_source is not None and not bool(t.applicable(context_source).all()):
            app_pen = -5.0
        rec_cf = (float(rec['realized_cf_gain']) if (rec is not None and rec['proposed_count'] > 0) else None)
        prop_bonus = float(template_proposal_bonus(t, cf_gain=rec_cf).value)
        score = math.log(max(p_n, 1e-6)) + prop_bonus + cf_bonus + app_pen
        logits.append(score)
        p_hits.append(p_n)
        costs.append(c_n)

    probs = torch.tensor(logits, dtype=torch.float64).softmax(0).tolist()
    return {
        t.template_id: dict(prob=float(probs[i]), hit_rate=p_hits[i], amortized_cost=costs[i])
        for i, t in enumerate(pool)
    }


def _quantile(vals: list[int | float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = q * float(len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def step_stagnation_controller(
    archive,
    *,
    positive_discovery: bool,
    threshold: int = 4,
    clock: int = 0,
    key: str = 'global',
) -> dict:
    """Detect zero-discovery runs and deterministically switch away from pure local refinement."""
    st = load_stagnation_state(archive, key=key)
    th = max(1, int(threshold))
    st['total_windows'] = int(st['total_windows']) + 1
    st['last_clock'] = int(clock)
    prev_regime = str(st['regime'])

    if positive_discovery:
        wait = int(st['current_wait']) + 1
        waits = list(st.get('wait_times') or ())
        waits.append(wait)
        st['wait_times'] = waits[-128:]
        st['total_discoveries'] = int(st['total_discoveries']) + 1
        st['consecutive_stagnant'] = 0
        st['current_wait'] = 0
        st['regime'] = 'local_refine'
        st['last_positive_clock'] = int(clock)
    else:
        st['consecutive_stagnant'] = int(st['consecutive_stagnant']) + 1
        st['current_wait'] = int(st['current_wait']) + 1
        cs = int(st['consecutive_stagnant'])
        if cs >= 2 * th:
            st['regime'] = 'topic_or_template_switch'
        elif cs >= th:
            st['regime'] = 'disambiguate_experiment'
        else:
            st['regime'] = 'local_refine'
        if st['regime'] != prev_regime:
            st['switches'] = int(st['switches']) + 1

    if archive is not None:
        save_stagnation_state(archive, st, key=key)

    waits_all = list(st.get('wait_times') or ())
    right_censored_wait = int(st['current_wait']) if int(st['current_wait']) > 0 else 0
    total_w = max(1, int(st['total_windows']))
    unresolved_rate = float(total_w - int(st['total_discoveries'])) / float(total_w)
    return dict(
        **st,
        voi_multiplier=_regime_voi_multiplier(str(st['regime'])),
        right_censored_wait=right_censored_wait,
        p50_wait=_quantile(waits_all, 0.50),
        p90_wait=_quantile(waits_all, 0.90),
        unresolved_rate=unresolved_rate,
    )


def predict_learning_outcome(
    chi: torch.Tensor,
    features: torch.Tensor,
    *,
    cost_vec: torch.Tensor | None = None,
    cost_lambda: float = 0.01,
) -> torch.Tensor:
    """Differentiable meta-outcome model T_hat_chi(S_t, u) predicting net future gain minus cost."""
    pred = (chi * features).sum(-1)
    if cost_vec is not None:
        pred = pred - float(cost_lambda) * cost_vec.sum(-1)
    return pred


def continuous_sensitivity_step(
    e_prev: torch.Tensor,
    d_u_dtheta: torch.Tensor,
    d_u_dchi: torch.Tensor,
) -> torch.Tensor:
    """Exact truncated continuous sensitivity recursion: E_{k+1} = (dU/dtheta) E_k + dU/dchi."""
    return d_u_dtheta @ e_prev + d_u_dchi


def discrete_score_function_grad(
    log_probs: torch.Tensor,
    action_idx: int,
    realized_return: float,
    frozen_baseline: float,
    params: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    retain_graph: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Unbiased discrete REINFORCE meta-gradient with pre-decision frozen baseline."""
    adv = float(realized_return) - float(frozen_baseline)
    loss = -adv * log_probs[int(action_idx)]
    return torch.autograd.grad(loss, tuple(params), retain_graph=retain_graph, allow_unused=True)


@torch.no_grad()
def compute_group_participation_and_transfer(
    engine,
    archive=None,
    *,
    stage2_diag: dict | None = None,
) -> tuple[dict[int, float], dict[int, float], dict[int, str]]:
    """Compute group-differentiated participation ratios and non-canceling transfer scores."""
    model = engine.model
    optimizer = getattr(engine, 'optimizer', None)
    groups = list(getattr(optimizer, 'param_groups', ())) if optimizer is not None else []
    if not groups:
        return {}, {}, {}

    causal_prefixes = (
        'encoder',
        'relation_basis',
        'causal_relations',
        'long_predictor',
        'mother_from_boundary',
        'stage4_latent_branch',
    )
    expr_prefixes = ('handover', 'expression_budget_to_hidden', 'gaze_pointer')

    name_by_pid: dict[int, str] = {}
    for pname, p in model.named_parameters():
        name_by_pid[id(p)] = pname

    group_roles: dict[int, str] = {}
    raw_part: dict[int, float] = {}
    opt_state = getattr(optimizer, 'state', {})
    for g_idx, group in enumerate(groups):
        role_counts = dict(causal_relation=0, expression_gaze=0, backbone=0)
        act_vals: list[float] = []
        for p in group.get('params', ()):
            pname = name_by_pid.get(id(p), '')
            if any(pname.startswith(pref) or ('.' + pref) in pname for pref in causal_prefixes):
                role_counts['causal_relation'] += 1
            elif any(pname.startswith(pref) or ('.' + pref) in pname for pref in expr_prefixes):
                role_counts['expression_gaze'] += 1
            else:
                role_counts['backbone'] += 1

            st = opt_state.get(p) if isinstance(opt_state, dict) else None
            if p.grad is not None and p.grad.numel() > 0:
                act_vals.append(float(p.grad.detach().float().abs().mean()))
            elif isinstance(st, dict) and 'exp_avg' in st and torch.is_tensor(st['exp_avg']) and st['exp_avg'].numel() > 0:
                act_vals.append(float(st['exp_avg'].detach().float().abs().mean()))
        if role_counts['causal_relation'] > 0:
            group_roles[g_idx] = 'causal_relation'
        elif role_counts['expression_gaze'] > 0:
            group_roles[g_idx] = 'expression_gaze'
        else:
            group_roles[g_idx] = 'backbone'
        raw_part[g_idx] = (sum(act_vals) / float(len(act_vals))) if act_vals else 0.0

    pos_acts = [v for v in raw_part.values() if v > 0.0]
    if pos_acts:
        mean_act = sum(pos_acts) / float(len(pos_acts))
        part_ratios = {
            g_idx: max(0.5, min(1.5, raw_part[g_idx] / max(mean_act, 1e-12))) if raw_part[g_idx] > 0.0 else 0.5
            for g_idx in range(len(groups))
        }
    else:
        part_ratios = {g_idx: 1.0 for g_idx in range(len(groups))}

    # Real settled counterfactual transfer from `use_ledger`, attributed strictly by empirical group participation
    # (no synthetic reward for template creation / acceptance, and no hardcoded role multipliers).
    settled_transfer = 0.0
    if archive is not None:
        has_ul = archive.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='use_ledger'"
        ).fetchone()
        if has_ul is not None:
            ul_cols = {str(c[1]) for c in archive.db.execute('PRAGMA table_info(use_ledger)').fetchall()}
            if 'realized_gain_nats' in ul_cols:
                r = archive.db.execute(
                    "SELECT COALESCE(AVG(realized_gain_nats), 0.0) "
                    "FROM (SELECT realized_gain_nats FROM use_ledger "
                    "WHERE measurement_status='settled_pos' AND realized_gain_nats IS NOT NULL "
                    "AND premise_contract_hash != 'stage3_recall' ORDER BY created_clock DESC LIMIT 8)"
                ).fetchone()
            else:
                r = archive.db.execute(
                    "SELECT COALESCE(AVG(prediction_after_norm - prediction_before_norm), 0.0) "
                    "FROM (SELECT prediction_before_norm, prediction_after_norm FROM use_ledger "
                    "WHERE measurement_status='settled_pos' AND prediction_before_norm IS NOT NULL "
                    "AND prediction_after_norm IS NOT NULL ORDER BY created_clock DESC LIMIT 8)"
                ).fetchone()
            if r is not None and float(r[0] or 0.0) > 0.0:
                settled_transfer = min(0.5, float(r[0]))

    transfer_scores = {
        g_idx: float(settled_transfer * (1.0 if raw_part[g_idx] > 0.0 else 0.0))
        for g_idx in range(len(groups))
    }
    return part_ratios, transfer_scores, group_roles


def handover_concern_features(engine) -> tuple[float, float, float, float]:
    """Extract concern-level handover context (no byte-length or inbox proxies)."""
    ac = getattr(engine, '_active_concern', None)
    if isinstance(ac, dict) and ac.get('unknown_id'):
        open_pressure = 1.0
        ev_cnt = float(ac.get('evidence_count', 0) or 0.0)
        evidence_deficit = 1.0 / (1.0 + max(0.0, ev_cnt))
    else:
        open_pressure = 0.0
        evidence_deficit = 0.0
    exp_voi = float(math.tanh(max(0.0, float(getattr(engine, '_stage3_last_max_voi', 0.0) or 0.0))))
    ent = min(1.0, max(0.0, float(getattr(engine, '_stage3_last_template_entropy', 0.0) or 0.0)))
    return (open_pressure, evidence_deficit, exp_voi, ent)


def compute_handover_concern_delta(engine) -> tuple[float, tuple[float, ...]]:
    """Return learned additive handover logit shift and features (`0.0` at birth or when disabled)."""
    if not enabled(engine) and not enabled(getattr(engine, 'model', None)):
        return 0.0, ()
    weights = getattr(engine, '_stage3_handover_weights', None)
    if weights is None:
        archive = getattr(getattr(engine, 'model', None), '_causal_archive', None)
        st = load_meta_policy_state(archive) if archive is not None else _default_meta_policy_state()
        weights = tuple(float(w) for w in st.get('handover_weights', (0.0, 0.0, 0.0, 0.0)))
        engine._stage3_handover_weights = weights
    feats = handover_concern_features(engine)
    raw = sum(float(w) * float(f) for w, f in zip(weights, feats))
    delta = max(-2.0, min(2.0, float(raw)))
    return delta, feats


def update_handover_policy_from_consequence(
    engine,
    archive,
    *,
    stops: list[dict],
    features: tuple[float, ...] | list[float],
    realized_g: float,
    clock: int = 0,
) -> dict:
    """Update handover concern weights via exact Bernoulli REINFORCE with pre-decision baseline."""
    if not stops or not features:
        return dict(updated=False, reason='no_stops_or_features')
    st = load_meta_policy_state(archive)
    lr = float(getattr(engine, 'stage3_meta_lr', 0.05) or 0.05)
    baseline = float(st.get('handover_baseline', 0.0))
    adv = float(realized_g) - baseline

    # d/d(delta) sum_t log sigmoid(s_t * ell_t) = sum_t s_t * (1 - sigmoid(s_t * ell_t))
    g_sum = 0.0
    for s in stops:
        logit = float(s.get('logit', 0.0))
        sign = 1.0 if bool(s.get('ended', False)) else -1.0
        sig_val = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, sign * logit))))
        g_sum += sign * (1.0 - sig_val)

    old_w = list(float(x) for x in st.get('handover_weights', (0.0, 0.0, 0.0, 0.0)))
    new_w = [
        max(-2.0, min(2.0, float(w) + lr * adv * g_sum * float(f)))
        for w, f in zip(old_w, features)
    ]
    st['handover_weights'] = new_w
    st['handover_baseline'] = 0.85 * baseline + 0.15 * float(realized_g)
    st['handover_updates_count'] = int(st.get('handover_updates_count', 0)) + 1
    st['last_clock'] = int(clock)
    save_meta_policy_state(archive, st)
    engine._stage3_handover_weights = tuple(new_w)
    return dict(
        updated=True,
        advantage=adv,
        grad_sum=g_sum,
        weights=tuple(new_w),
        updates_count=int(st['handover_updates_count']),
    )


def register_learning_op_outputs(
    archive,
    op_id: str | None,
    *,
    produced_template_ids: tuple[str, ...] | list[str] = (),
    recalled_episode_ids: tuple[int, ...] | list[int] = (),
    cost_ms: float = 0.0,
    replay_bytes: int = 0,
) -> None:
    if archive is None or not op_id:
        return
    ensure_stage3_tables(archive)
    row = archive.db.execute(
        'SELECT cost_ms, replay_bytes, produced_template_ids_json, recalled_episode_ids_json '
        'FROM stage3_learning_ops WHERE op_id=?',
        (str(op_id),),
    ).fetchone()
    if row is None:
        return
    old_cost = float(row[0] or 0.0)
    old_bytes = int(row[1] or 0)
    prod = list(dict.fromkeys([*json.loads(row[2] or '[]'), *(str(t) for t in produced_template_ids)]))
    rec = list(dict.fromkeys([*json.loads(row[3] or '[]'), *(int(e) for e in recalled_episode_ids)]))
    with archive.db:
        archive.db.execute(
            'UPDATE stage3_learning_ops SET cost_ms=?, replay_bytes=?, produced_template_ids_json=?, '
            'recalled_episode_ids_json=? WHERE op_id=?',
            (
                old_cost + float(cost_ms),
                old_bytes + int(replay_bytes),
                json.dumps(prod),
                json.dumps(rec),
                str(op_id),
            ),
        )


def update_voi_policy_from_consequence(
    engine,
    archive,
    *,
    voi_receipt: dict | None,
    realized_g: float,
    clock: int = 0,
) -> dict:
    """Per-event delayed score-function update for `voi_scale_log` with frozen baseline & IS ratio."""
    if not voi_receipt or not isinstance(voi_receipt, dict):
        return dict(updated=False, reason='missing_voi_receipt')
    g_dchi = float(voi_receipt.get('voi_logp_grad', 0.0) or 0.0)
    if abs(g_dchi) <= 1e-12:
        return dict(updated=False, reason='zero_voi_grad')
    st = load_meta_policy_state(archive)
    meta_lr = float(getattr(engine, 'stage3_meta_lr', 0.05) or 0.05)
    cur_chi = float(st.get('voi_scale_log', 0.0))
    cur_ver = int(st.get('voi_param_version', 0))
    beh_ver = int(voi_receipt.get('voi_param_version', 0))
    beh_chi = float(voi_receipt.get('voi_scale_log_at_decision', cur_chi))
    beh_logp = voi_receipt.get('behavior_logp')
    rho = 1.0
    if cur_ver != beh_ver or abs(cur_chi - beh_chi) > 1e-9:
        gp = getattr(getattr(engine, 'model', None), 'gaze_pointer', None)
        did = voi_receipt.get('decision_id')
        cur_logp = gp.replay_voi_path_logp(str(did), cur_chi) if (gp is not None and did) else None
        if cur_logp is not None and beh_logp is not None:
            rho = min(2.0, max(0.1, float(math.exp(max(-20.0, min(20.0, float(cur_logp) - float(beh_logp)))))))
    b_t = float(voi_receipt.get('frozen_baseline', st.get('voi_baseline', 0.0)))
    adv = float(realized_g) - b_t
    new_voi_log = max(-0.7, min(0.9, cur_chi + meta_lr * rho * adv * g_dchi))
    st['voi_scale_log'] = new_voi_log
    st['voi_param_version'] = cur_ver + 1
    cur_running_b = float(st.get('voi_baseline', 0.0))
    st['voi_baseline'] = 0.85 * cur_running_b + 0.15 * float(realized_g)
    st['voi_updates_count'] = int(st.get('voi_updates_count', 0)) + 1
    st['last_clock'] = int(clock)
    save_meta_policy_state(archive, st)
    return dict(
        updated=True,
        decision_id=voi_receipt.get('decision_id'),
        kind=voi_receipt.get('kind'),
        advantage=adv,
        importance_ratio=float(rho),
        voi_logp_grad=g_dchi,
        voi_scale_log=new_voi_log,
        voi_scale_mult=float(math.exp(new_voi_log)),
        voi_param_version=int(st['voi_param_version']),
        updates_count=int(st['voi_updates_count']),
    )


def _gather_causal_measurements_for_op(archive, op_row) -> list[float]:
    """Gather ONLY causally attributable downstream empirical gains for one `op_id`."""
    if archive is None:
        return []
    op_id, created_clock, action_name, prod_json, rec_json = (
        str(op_row[0]),
        int(op_row[1]),
        str(op_row[2]),
        op_row[3],
        op_row[4],
    )
    prod_tids = {str(x) for x in json.loads(prod_json or '[]')}
    rec_eids = {f'episode:{int(x)}' for x in json.loads(rec_json or '[]')}
    gains: list[float] = []

    has_ul = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='use_ledger'"
    ).fetchone()
    if has_ul is not None:
        ul_rows = archive.db.execute(
            "SELECT program_id, source_event_ids, observed_target_ids, origin_op_id, "
            "realized_gain_nats, prediction_before_norm, prediction_after_norm "
            "FROM use_ledger "
            "WHERE created_clock > ? AND measurement_status IN ('settled_pos', 'settled_neg', 'settled_zero') "
            "ORDER BY created_clock ASC LIMIT 64",
            (created_clock,),
        ).fetchall()
        for prog_id, src_json, tgt_json, row_op_id, r_gain, b_n, a_n in ul_rows:
            matched = False
            if row_op_id is not None and str(row_op_id) == op_id:
                matched = True
            elif prog_id is not None and str(prog_id) in prod_tids:
                matched = True
            elif rec_eids and (
                (set(json.loads(src_json or '[]')) & rec_eids)
                or (set(json.loads(tgt_json or '[]')) & rec_eids)
            ):
                matched = True
            elif action_name in ('frontier_induce', 'compose_or_split') and prod_tids:
                matched = False
            if not matched:
                continue
            val = None
            if r_gain is not None and math.isfinite(float(r_gain)):
                val = float(r_gain)
            elif b_n is not None and a_n is not None:
                diff = float(a_n) - float(b_n)
                if math.isfinite(diff):
                    val = diff
            if val is not None:
                gains.append(max(-1.0, min(1.0, val)))

    has_fs = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forward_utility_snapshots'"
    ).fetchone()
    if has_fs is not None:
        fs_rows = archive.db.execute(
            "SELECT origin_op_id, template_id, accumulated_gain, weight_sum "
            "FROM forward_utility_snapshots "
            "WHERE created_clock >= ? AND weight_sum > 0.0 ORDER BY created_clock ASC LIMIT 32",
            (created_clock,),
        ).fetchall()
        for fs_op_id, fs_tid, acc_g, w_s in fs_rows:
            if (fs_op_id is not None and str(fs_op_id) == op_id) or (fs_tid is not None and str(fs_tid) in prod_tids):
                mean_g = float(acc_g) / max(float(w_s), 1e-12)
                if math.isfinite(mean_g):
                    gains.append(max(-1.0, min(1.0, mean_g)))
    return gains


def settle_and_select_meta_action(
    engine,
    archive,
    *,
    state_features: list[float],
    stage2_diag: dict | None = None,
    clock: int = 0,
    realized_return_override: float | None = None,
) -> dict:
    """Live Stage III §1.4 learner: matched behavior policy, causal `op_id` settlement, real sensitivity."""
    st = load_meta_policy_state(archive)
    meta_lr = float(getattr(engine, 'stage3_meta_lr', 0.05) or 0.05)
    f_list = [float(x) for x in state_features[:6]]
    while len(f_list) < 6:
        f_list.append(0.0)
    window = max(1, int(getattr(engine, 'stage1_forward_window', 64) or 64))

    settled_diag = None
    unmeasured_expired = 0
    if archive is not None:
        ensure_stage3_tables(archive)
        with torch.enable_grad():
            pending_ops = archive.db.execute(
                "SELECT op_id, created_clock, action_name, produced_template_ids_json, recalled_episode_ids_json, "
                "expire_clock, action_idx, features_json, pred_vec_json, behavior_probs_json, "
                "policy_param_version, frozen_baseline, cost_ms, replay_bytes, voi_logp_grad "
                "FROM stage3_learning_ops WHERE status='pending' ORDER BY created_clock ASC LIMIT 16"
            ).fetchall()

            for row in pending_ops:
                (
                    op_id,
                    op_clock,
                    op_name,
                    prod_json,
                    rec_json,
                    expire_clock,
                    p_idx,
                    f_json,
                    pv_json,
                    bp_json,
                    p_ver,
                    p_base,
                    p_cost_ms,
                    p_replay_bytes,
                    p_voi_grad,
                ) = row
                if realized_return_override is not None:
                    realized_ret = float(realized_return_override)
                else:
                    gains = _gather_causal_measurements_for_op(
                        archive, (op_id, op_clock, op_name, prod_json, rec_json),
                    )
                    if not gains:
                        if int(clock) >= int(expire_clock):
                            with archive.db:
                                archive.db.execute(
                                    "UPDATE stage3_learning_ops SET status='unmeasured', settled_clock=? WHERE op_id=?",
                                    (int(clock), str(op_id)),
                                )
                            unmeasured_expired += 1
                        continue
                    mean_gain = sum(gains) / float(len(gains))
                    real_cost = 0.001 * min(500.0, float(p_cost_ms)) + 1e-6 * min(1_000_000.0, float(p_replay_bytes))
                    realized_ret = float(mean_gain - real_cost)

                p_idx_i = max(0, min(len(LEARNING_ACTIONS) - 1, int(p_idx)))
                f_prev = torch.tensor(json.loads(f_json), dtype=torch.float64)
                pred_vec_snap = torch.tensor(json.loads(pv_json), dtype=torch.float64)
                beh_probs = [float(x) for x in json.loads(bp_json)]
                p_base_f = float(p_base)
                c_prev = torch.tensor([min(500.0, float(p_cost_ms)) * 0.001], dtype=torch.float64)

                chi_pred_row = torch.tensor(st['outcome_weights'][p_idx_i], dtype=torch.float64, requires_grad=True)
                pred_val = predict_learning_outcome(chi_pred_row, f_prev, cost_vec=c_prev, cost_lambda=0.05)
                loss_pred = 0.5 * (pred_val - float(realized_ret)).square()
                (g_pred,) = torch.autograd.grad(loss_pred, (chi_pred_row,))
                st['outcome_weights'][p_idx_i] = (
                    (chi_pred_row.detach() - meta_lr * g_pred).clamp(-3.0, 3.0).tolist()
                )
                st['last_outcome_mse'] = float(2.0 * loss_pred.detach())

                # Exact behavior distribution alignment: Wf(h) + 0.5 * Q_hat_snap(h, a)
                chi_pi = torch.tensor(st['policy_weights'], dtype=torch.float64, requires_grad=True)
                logits_prev = (chi_pi @ f_prev) + 0.5 * pred_vec_snap.detach()
                log_probs_prev = logits_prev.log_softmax(0)
                cur_p_a = float(log_probs_prev[p_idx_i].detach().exp())
                beh_p_a = max(float(beh_probs[p_idx_i]) if p_idx_i < len(beh_probs) else cur_p_a, 1e-6)
                rho = 1.0 if int(p_ver) == int(st.get('policy_param_version', 0)) else min(2.0, max(0.1, cur_p_a / beh_p_a))
                scaled_return = p_base_f + rho * (float(realized_ret) - p_base_f)
                (g_pi,) = discrete_score_function_grad(
                    log_probs_prev, p_idx_i, scaled_return, p_base_f, (chi_pi,),
                )
                st['policy_weights'] = (chi_pi.detach() - meta_lr * g_pi).clamp(-3.0, 3.0).tolist()
                st['policy_param_version'] = int(st.get('policy_param_version', 0)) + 1

                st['baseline_return'] = 0.85 * float(st.get('baseline_return', 0.0)) + 0.15 * float(realized_ret)
                st['updates_count'] = int(st.get('updates_count', 0)) + 1
                st['last_realized_return'] = float(realized_ret)
                with archive.db:
                    archive.db.execute(
                        "UPDATE stage3_learning_ops SET status='settled', realized_return=?, settled_clock=? WHERE op_id=?",
                        (float(realized_ret), int(clock), str(op_id)),
                    )
                settled_diag = dict(
                    op_id=str(op_id),
                    settled_action=LEARNING_ACTIONS[p_idx_i],
                    realized_return=float(realized_ret),
                    predicted_return=float(pred_val.detach()),
                    importance_ratio=float(rho),
                    outcome_mse=float(st['last_outcome_mse']),
                )
                if realized_return_override is not None:
                    break

    f_cur = torch.tensor(f_list, dtype=torch.float64)
    chi_pred_mat = torch.tensor(st['outcome_weights'], dtype=torch.float64)
    pred_vec = torch.stack([predict_learning_outcome(chi_pred_mat[k], f_cur) for k in range(len(LEARNING_ACTIONS))])
    chi_pi_mat = torch.tensor(st['policy_weights'], dtype=torch.float64)
    logits_cur = (chi_pi_mat @ f_cur) + 0.5 * pred_vec
    probs_cur = logits_cur.softmax(0)
    probs_list = [float(x) for x in probs_cur.detach().tolist()]
    pred_list = [float(x) for x in pred_vec.detach().tolist()]
    rng = getattr(engine, 'rng', None)
    if rng is not None:
        p_np = probs_cur.detach().cpu().numpy()
        p_np = p_np / max(float(p_np.sum()), 1e-12)
        a_idx = int(rng.choice(len(LEARNING_ACTIONS), p=p_np))
    else:
        a_idx = int(torch.multinomial(probs_cur.float(), 1).item())

    new_op_id = f'op:{int(clock)}:{uuid.uuid4().hex[:8]}'
    frozen_base = float(st.get('baseline_return', 0.0))
    if archive is not None:
        with archive.db:
            archive.db.execute(
                '''INSERT INTO stage3_learning_ops VALUES (
                    ?,?,?,?,?,?,?,?,?,?,0.0,0,'[]','[]',0.0,NULL,'pending',NULL
                )''',
                (
                    new_op_id,
                    int(clock),
                    int(clock) + window,
                    int(a_idx),
                    LEARNING_ACTIONS[a_idx],
                    json.dumps(f_list),
                    json.dumps(pred_list),
                    json.dumps(probs_list),
                    int(st.get('policy_param_version', 0)),
                    frozen_base,
                ),
            )
    engine._stage3_active_op_id = new_op_id
    st['pending_decision'] = dict(
        op_id=new_op_id,
        action_idx=int(a_idx),
        action_name=LEARNING_ACTIONS[a_idx],
        features=f_list,
        pred_vec=pred_list,
        behavior_probs=probs_list,
        policy_param_version=int(st.get('policy_param_version', 0)),
        frozen_baseline=frozen_base,
        clock=int(clock),
    )
    st['last_action'] = LEARNING_ACTIONS[a_idx]
    save_meta_policy_state(archive, st)
    return dict(
        op_id=new_op_id,
        selected_action=LEARNING_ACTIONS[a_idx],
        action_probs=probs_list,
        predicted_returns=pred_list,
        voi_scale_mult=float(math.exp(float(st['voi_scale_log']))),
        updates_count=int(st['updates_count']),
        unmeasured_expired=unmeasured_expired,
        settled=settled_diag,
    )


@torch.no_grad()
def run_stage3_closed_loop_step(
    engine,
    *,
    cues: list[dict] | None = None,
    stage2_diag: dict | None = None,
    clock: int = 0,
) -> dict:
    """Execute one non-blocking Stage III second-order autocatalytic closed-loop step."""
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    threshold = int(getattr(engine, 'stage3_stagnation_threshold', 4) or 4)

    promoted = int(getattr(engine, '_stage3_promoted_templates_count', 0) or 0)
    engine._stage3_promoted_templates_count = 0
    induced = int((stage2_diag or {}).get('induced', 0) or 0) + promoted
    positive_discovery = induced > 0
    stag = step_stagnation_controller(
        archive,
        positive_discovery=positive_discovery,
        threshold=threshold,
        clock=clock,
    )

    from scripts.ib_local import stage2_generative_templates as st2
    active_tmpls = st2.list_templates(archive, active_only=True) if archive is not None else []
    non_seed = [t for t in active_tmpls if not t.metadata.get('seed')]
    if stage2_diag is not None and archive is not None:
        for ev_item in (stage2_diag.get('evaluated_outcomes') or ()):
            r_s = str(ev_item.get('reason') or '')
            if r_s in ('retained_in_check', 'split_negative_transfer'):
                continue
            elif r_s == 'induced':
                ek, h_flag = 'verified', True
            else:
                ek, h_flag = 'proposed', False
            update_proposal_stats(
                archive,
                template_id=str(ev_item['template_id']),
                hit=h_flag,
                event_kind=ek,
                dl_gain_nats=float(ev_item.get('dl_gain_nats', 0.0)),
                cost_ms=float(ev_item.get('elapsed_ms', 0.0)),
                clock=clock,
            )

    last_ev = getattr(engine, '_last_observed_evidence', None)
    prop = proposal_distribution(
        archive, active_tmpls, context_source=(last_ev.source if last_ev is not None else None),
    )
    voi_map = compute_template_disagreement_voi(engine, cues, templates=active_tmpls) if cues else {}
    stop_ctx = (
        compute_stop_context(engine, utterance_bytes=b'', cues=cues, voi_map=voi_map, kind='attention_in')
        if cues else None
    )

    active_op_id = getattr(engine, '_stage3_active_op_id', None)
    prior_action = str(getattr(engine, '_stage3_next_learning_action', 'local_refine') or 'local_refine')

    recall_diag = None
    if archive is not None and (
        prior_action == 'disambiguate_recall'
        or stag['regime'] != 'local_refine'
        or getattr(engine, '_active_concern', None) is not None
    ):
        recall_diag = recall_for_disambiguation(
            engine,
            archive,
            active_templates=active_tmpls,
            open_concern=getattr(engine, '_active_concern', None),
            latest_evidence=last_ev,
            max_results=(6 if prior_action == 'disambiguate_recall' else 4),
            clock=clock,
        )

    if archive is not None and active_op_id is not None:
        register_learning_op_outputs(
            archive,
            active_op_id,
            produced_template_ids=tuple((stage2_diag or {}).get('produced_template_ids') or ()),
            recalled_episode_ids=tuple((recall_diag or {}).get('consumed_episode_ids') or ()),
            cost_ms=float((stage2_diag or {}).get('elapsed_ms', 0.0) or 0.0) + float((recall_diag or {}).get('compute_ms', 0.0) or 0.0),
            replay_bytes=int((stage2_diag or {}).get('replay_bytes', 0) or 0) + int((recall_diag or {}).get('replay_bytes', 0) or 0),
        )

    max_voi_val = max((float(v.get('voi', 0.0)) for v in voi_map.values()), default=0.0)
    mean_hit_val = (sum(v['hit_rate'] for v in prop.values()) / float(len(prop))) if prop else 0.5
    from scripts.ib_local.compositional_contracts import template_counterfactual_score
    mean_dl_val = (
        sum(max(0.0, float(template_counterfactual_score(t).value)) for t in non_seed) / float(len(non_seed))
    ) if non_seed else 0.0
    state_feats = [
        min(1.0, float(len(non_seed)) / 16.0),
        min(1.0, float(stag['consecutive_stagnant']) / float(max(1, threshold))),
        float(math.tanh(max_voi_val)),
        float(mean_hit_val),
        float(stag.get('unresolved_rate', 0.0)),
        min(1.0, float(mean_dl_val) / 5.0),
    ]
    meta_diag = (
        settle_and_select_meta_action(engine, archive, state_features=state_feats, stage2_diag=stage2_diag, clock=clock)
        if archive is not None
        else dict(selected_action='local_refine', updates_count=0)
    )
    selected_action = str(meta_diag.get('selected_action', 'local_refine'))
    engine._stage3_next_learning_action = selected_action
    engine._stage3_proposal_weights = prop

    part_ratios, transfer_scores, group_roles = compute_group_participation_and_transfer(
        engine, archive, stage2_diag=stage2_diag,
    )
    plasticity = allocate_local_plasticity_budgets(
        engine,
        transfer_scores=transfer_scores,
        participation_ratios=part_ratios,
    )

    return dict(
        ran=True,
        stagnation=stag,
        meta_policy=meta_diag,
        proposal_count=len(prop),
        voi_cues=voi_map,
        stop_context=stop_ctx,
        recall=recall_diag,
        group_roles=group_roles,
        plasticity=plasticity,
    )


def _op_normalized_cost(cost_ms: float, replay_bytes: int, external_bytes: int = 0) -> float:
    """Positive full-cost scalar in `compute_sec + 100KiB_replay + 10KiB_external` units."""
    c_ms = max(0.0, float(cost_ms)) / 1000.0
    c_rep = max(0.0, float(replay_bytes)) / 102400.0
    c_ext = max(0.0, float(external_bytes)) / 10240.0
    return float(c_ms + c_rep + c_ext)


def compute_resource_discovery_receipt(archive, *, clock: int = 0):
    """Aggregate full paid discovery costs, failed/unmeasured ops, and pending unfinished work.

    Instantiates `GenerativeLearningResource.lean`:
      - `resource_normalized_compression_bound` (`K_n = K_0 prod r_k <= K_0 exp(-g C_n)`)
      - `unfinished_work_paid_in_resource_bound` (`exp(g c_pending)` overhead factor)
      - `discovery_count_le_paid_budget` & `positive_cost_and_bounded_gain_lower_envelope`
    """
    from scripts.ib_local.compositional_contracts import (
        ResourceDiscoveryReceipt,
        template_counterfactual_score,
    )
    from scripts.ib_local import stage2_generative_templates as st2

    if archive is None:
        return ResourceDiscoveryReceipt(
            clock=int(clock),
            verified_discovery_count=0,
            failed_attempt_count=0,
            unmeasured_op_count=0,
            pending_op_count=0,
            probation_template_count=0,
            compression_ratios_r=(),
            paid_costs_c=(),
            total_paid_cost_Cn=0.0,
            failed_and_unmeasured_cost=0.0,
            pending_cost_c_pending=0.0,
            total_wall_cost_C=0.0,
            effective_rate_g=0.0,
            cumulative_compression_Kn_ratio=1.0,
            pending_exponent_g_cpending=0.0,
            pending_overhead_factor=1.0,
            effective_envelope_with_pending=1.0,
        )

    ensure_stage3_tables(archive)
    st2.ensure_stage2_tables(archive)

    # 1. Gather all learning-op costs split cleanly by settled / unmeasured / pending.
    op_rows = archive.db.execute(
        'SELECT op_id, status, cost_ms, replay_bytes, produced_template_ids_json, realized_return '
        'FROM stage3_learning_ops ORDER BY created_clock ASC'
    ).fetchall()
    unmeasured_count = 0
    pending_count = 0
    failed_unmeasured_cost = 0.0
    pending_cost = 0.0
    cost_by_tid: dict[str, float] = {}
    for op_id, status, c_ms, r_bytes, prod_json, r_ret in op_rows:
        op_c = max(1e-4, _op_normalized_cost(float(c_ms or 0.0), int(r_bytes or 0)))
        st_s = str(status or 'pending')
        prod_tids = [str(x) for x in json.loads(prod_json or '[]')]
        if st_s == 'pending':
            pending_count += 1
            pending_cost += op_c
        elif st_s == 'unmeasured':
            unmeasured_count += 1
            failed_unmeasured_cost += op_c
        else:
            if prod_tids:
                share = op_c / float(len(prod_tids))
                for tid in prod_tids:
                    cost_by_tid[tid] = cost_by_tid.get(tid, 0.0) + share
            else:
                failed_unmeasured_cost += op_c

    # 2. Gather failed proposal attempts & template-level proposal costs from stage3_proposal_stats.
    failed_attempts = 0
    prop_rows = archive.db.execute(
        'SELECT template_id, attempts, hits, total_cost_ms, payload FROM stage3_proposal_stats'
    ).fetchall()
    for tid, att, hits, tc_ms, raw_p in prop_rows:
        mp = _read_proposal_record_payload(raw_p, int(att), int(hits), 0.0)
        p_cnt = int(mp['proposed_count'])
        v_cnt = int(mp['verified_count'])
        misses = max(0, p_cnt - v_cnt)
        failed_attempts += misses
        c_prop = _op_normalized_cost(float(tc_ms or 0.0), 0)
        if v_cnt == 0:
            failed_unmeasured_cost += c_prop
        else:
            cost_by_tid[str(tid)] = max(cost_by_tid.get(str(tid), 0.0), c_prop)

    # 3. Classify verified discoveries vs still-probation templates (probation adds to c_pending).
    all_tmpls = st2.list_templates(archive, active_only=False)
    r_list: list[float] = []
    c_list: list[float] = []
    probation_count = 0
    for t in all_tmpls:
        if t.metadata.get('seed'):
            continue
        lc = str(t.metadata.get('lifecycle_status', 'active'))
        is_comp = bool(t.metadata.get('composed_from'))
        t_cost = max(1e-3, float(cost_by_tid.get(str(t.template_id), 0.01)))
        if lc == 'probation':
            probation_count += 1
            pending_cost += t_cost
            continue
        if not t.active or lc == 'retired':
            failed_unmeasured_cost += t_cost
            continue
        # Verified active discovery: extract positive compression proxy strictly from heldout/counterfactual gain.
        cf_q = template_counterfactual_score(t)
        gain_per_dim = 0.0
        if is_comp and cf_q.measured_status == 'measured' and float(cf_q.value) > 0.0:
            gain_per_dim = float(cf_q.value)
        elif 'heldout_gain_nats' in t.metadata and float(t.metadata.get('heldout_gain_nats') or 0.0) > 0.0:
            gain_per_dim = float(t.metadata['heldout_gain_nats'])
        elif float(t.metadata.get('cross_transfer_gain') or 0.0) > 0.0:
            gain_per_dim = float(t.metadata['cross_transfer_gain'])
        if gain_per_dim > 0.0:
            # Compression ratio r_k = exp(-gain_per_dim) in (0, 1).
            r_k = math.exp(-min(10.0, gain_per_dim))
            r_list.append(float(r_k))
            c_list.append(float(t_cost))

    # Amortize failed/unmeasured overhead honestly across total paid cost C_n.
    paid_discoveries_sum = sum(c_list)
    total_paid_Cn = float(paid_discoveries_sum + failed_unmeasured_cost)
    total_wall_C = float(total_paid_Cn + pending_cost)

    cum_r = 1.0
    for r_k in r_list:
        cum_r *= r_k

    # Effective certified rate g satisfying K_n = prod r_k <= exp(-g * C_n) across ALL paid cost C_n.
    if r_list and total_paid_Cn > 1e-12 and cum_r < 1.0:
        g_eff = max(0.0, -math.log(max(cum_r, 1e-30)) / total_paid_Cn)
    else:
        g_eff = 0.0

    pend_exp = float(g_eff * pending_cost)
    pend_overhead = float(math.exp(min(50.0, pend_exp)))
    env_with_pending = float(math.exp(max(-50.0, min(50.0, -g_eff * total_paid_Cn + pend_exp))))

    return ResourceDiscoveryReceipt(
        clock=int(clock),
        verified_discovery_count=len(r_list),
        failed_attempt_count=int(failed_attempts),
        unmeasured_op_count=int(unmeasured_count),
        pending_op_count=int(pending_count),
        probation_template_count=int(probation_count),
        compression_ratios_r=tuple(r_list),
        paid_costs_c=tuple(c_list),
        total_paid_cost_Cn=total_paid_Cn,
        failed_and_unmeasured_cost=float(failed_unmeasured_cost),
        pending_cost_c_pending=float(pending_cost),
        total_wall_cost_C=total_wall_C,
        effective_rate_g=float(g_eff),
        cumulative_compression_Kn_ratio=float(cum_r),
        pending_exponent_g_cpending=pend_exp,
        pending_overhead_factor=pend_overhead,
        effective_envelope_with_pending=env_with_pending,
    )


@torch.no_grad()
def compute_template_operator_impact_receipt(
    model,
    archive,
    template,
    *,
    ridge: float = 0.1,
    clock: int = 0,
) -> dict[str, Any]:
    """Record the §3.5 operator-change receipt for one reusable ProgramTemplate."""
    from scripts.ib_local import primal_sufficient_stats as pss
    from scripts.ib_local.compositional_contracts import (
        belief_snapshot_ref_for_template,
        template_counterfactual_score,
        template_mdl_score,
    )
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version, mapping_version
    from scripts.ib_local.stage2_generative_templates import _template_feature_mask

    fmask = _template_feature_mask(template)
    cver = coordinate_version(model) if model is not None else ''
    mver = mapping_version(model, kind='mother', transport=False) if model is not None else ''
    snap_ref = belief_snapshot_ref_for_template(
        template, mapping_ver=mver, structure_sig=str(template.structure_signature), feature_mask=fmask,
    )
    stats = pss.get_or_rebuild_template_stats(model, archive, template, clock=clock) if (model is not None and archive is not None) else None
    ev_cert = (
        pss.compute_data_evidence_certificate(
            stats, ridge=ridge, belief_snapshot_key=snap_ref.snapshot_key,
        ).to_record()
        if stats is not None
        else None
    )
    return dict(
        template_id=str(template.template_id),
        template_version=int(template.version),
        lifecycle_status=str(template.metadata.get('lifecycle_status', 'active')),
        is_composed=bool(template.metadata.get('composed_from')),
        shared_binding_groups=list(template.metadata.get('source_groups') or template.metadata.get('composed_from') or ()),
        feature_mask=fmask,
        structure_signature=str(template.structure_signature),
        belief_snapshot_key=snap_ref.snapshot_key,
        evidence_count=len(template.evidence_refs),
        amortized_uses=int(template.amortized_uses),
        negative_transfer_count=int(template.negative_transfer_count),
        mdl_score=template_mdl_score(template, coord_ver=cver).to_record(),
        counterfactual_score=template_counterfactual_score(template, coord_ver=cver).to_record(),
        data_evidence_certificate=ev_cert,
        collision_floor_before_split=template.metadata.get('collision_floor_before_split'),
    )
