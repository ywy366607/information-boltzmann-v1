"""Unified dimensionless scaling order parameters and Stage V complexity scorecard.

Implements the full measurement contract from `CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md §1.2`
and `CGB_STAGE5_TRAINING_EVALUATION_AND_COEVOLUTION_20261127.md`:
1. Macro trajectory order parameters: power-law exponent `alpha`, discrete relative
   decay rate `r_k`, second derivative / curvature `y_ddot` (distinguishing `ddot{y} < 0`
   autocatalytic acceleration from `ddot{y} >= 0` power-law deceleration), capability `x`,
   learning velocity `x_dot`, and autocatalytic coefficient `d(x_dot)/dx`.
2. Micro operator & structural diagnostics: shared vs isolated spectral gap
   `lambda_min(M)`, effective rank reduction, support-vs-frontier decomposition
   `mu_*(A_C)` and conditional loss/gain, causal reproduction number `R`, serial chain
   load `m*y` and reliability `exp(-m*y)`, proposal hit rate `p_n`, amortized discovery
   cost `c_n`, stagnation wait quantiles `p50/p90`, VOI, and CGB-CPD coherence `k`.
3. Stage V plasticity & complexity metrics: age-slice learning cost `C_eps(t, j)` with
   right-censoring, net amortized savings `Delta C_net`, and solver complexity slope
   `k_eff(n, t) = d(log T)/d(log n)`.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import torch


def _safe_ols(xs: list[float], ys: list[float]) -> tuple[float | None, float | None, float | None]:
    """Return (slope, intercept, r2) for finite paired points, or (None, None, None)."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    n = len(pairs)
    if n < 2:
        return None, None, None
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    if sxx <= 1e-18:
        return None, None, None
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 1e-18 else 1.0
    return float(slope), float(intercept), float(min(1.0, max(0.0, r2)))


def _matrix_spectral_metrics(x: torch.Tensor) -> dict:
    """Compute smallest nonzero eigenvalue, identifiable subspace dims, nullspace, and effective rank."""
    if x.ndim != 2 or len(x) == 0 or x.shape[1] == 0:
        return dict(
            samples=0,
            dim=0,
            nonzero_dim=0,
            nullspace_dim=0,
            identifiable_fraction=0.0,
            trace=0.0,
            lambda_max=0.0,
            lambda_min_nonzero=0.0,
            eff_rank=0.0,
        )
    xd = x.detach().float()
    n, d = xd.shape
    gram = (xd.T @ xd) / float(max(1, n))
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    tr = float(eigvals.sum())
    lmax = float(eigvals.max()) if eigvals.numel() else 0.0
    pos = eigvals[eigvals > 1e-7 * max(lmax, 1e-8)]
    lmin = float(pos.min()) if pos.numel() else 0.0
    nonzero_dim = int(pos.numel())
    nullspace_dim = int(max(0, int(d) - nonzero_dim))
    identifiable_fraction = float(nonzero_dim) / float(max(1, int(d)))
    if tr > 1e-12:
        p = (eigvals / tr).clamp_min(1e-12)
        nz = eigvals > 0.0
        entropy = float(-(p[nz] * p[nz].log()).sum())
        eff_rank = float(math.exp(entropy))
    else:
        eff_rank = 0.0
    return dict(
        samples=int(n),
        dim=int(d),
        nonzero_dim=nonzero_dim,
        nullspace_dim=nullspace_dim,
        identifiable_fraction=identifiable_fraction,
        trace=tr,
        lambda_max=lmax,
        lambda_min_nonzero=lmin,
        eff_rank=eff_rank,
    )


@torch.no_grad()
def compute_operator_and_structure_metrics(
    engine,
    *,
    probe_facts=None,
    cues: list[dict] | None = None,
    chain_lengths: tuple[int, ...] = (4, 8, 16),
) -> dict:
    """Compute micro operator, spectral gap, support-vs-frontier, R, my, VOI, and coherence metrics."""
    from scripts.ib_local import stage2_generative_templates as st2
    from scripts.ib_local import stage3_autocatalytic_loop as st3
    from scripts.ib_local.causal_relation_program import Port, is_response_port, log_score, mechanism
    from scripts.ib_local.shared_unknown_bindings import _evidence

    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    ridge = float(getattr(engine, 'relation_ridge', 0.1))

    tmpls = st2.list_templates(archive, active_only=True) if archive is not None else list(st2._default_seed_templates())
    induced = [t for t in tmpls if not t.metadata.get('seed')]

    # 1. Spectral gap: shared induced templates vs isolated single-relation pockets.
    shared_x_rows = []
    isolated_x_rows = []
    shared_event_ids = []
    shared_seen = set()
    isolated_event_ids = []
    used_probe_ref_ids: set[str] = set()
    for t in induced[:6]:
        used_probe_ref_ids.update(t.evidence_refs)
        eids = []
        for ref in t.evidence_refs:
            if ref.startswith('episode:'):
                try:
                    eids.append(int(ref.split(':', 1)[1]))
                except ValueError:
                    pass
        facts = st2._load_fact_group(archive, eids, max_facts=128) if archive is not None and eids else ()
        if facts:
            facts = tuple(f for f in facts if f.fact_id and f.fact_id not in shared_seen)
            shared_seen.update(f.fact_id for f in facts)
            if not facts:
                continue
            shared_event_ids.extend(int(f.fact_id.split(':', 1)[1]) for f in facts)
            tx, _, _ = st2._encode_facts(model, facts)
            shared_x_rows.append(tx)

    if archive is not None:
        rel_rows = archive.db.execute(
            'SELECT relation_id FROM evidence GROUP BY relation_id ORDER BY relation_id DESC LIMIT 6'
        ).fetchall()
        for (rid,) in rel_rows:
            eids = [
                int(r[0])
                for r in archive.db.execute(
                    'SELECT episode_id FROM evidence WHERE relation_id=? ORDER BY ordinal',
                    (int(rid),),
                ).fetchall()
            ]
            facts = st2._load_fact_group(archive, eids, max_facts=8)
            if facts:
                ix, _, _ = st2._encode_facts(model, facts)
                isolated_x_rows.append(ix)
                isolated_event_ids.append(tuple(int(f.fact_id.split(':', 1)[1]) for f in facts))

    shared_spec = (
        _matrix_spectral_metrics(torch.cat(shared_x_rows, 0))
        if shared_x_rows
        else _matrix_spectral_metrics(torch.empty(0, 0))
    )
    iso_stats = [_matrix_spectral_metrics(rx) for rx in isolated_x_rows]
    iso_mean_lmin = (
        sum(s['lambda_min_nonzero'] for s in iso_stats) / float(len(iso_stats))
        if iso_stats else 0.0
    )
    iso_mean_rank = (
        sum(s['eff_rank'] for s in iso_stats) / float(len(iso_stats))
        if iso_stats else 0.0
    )
    spectral_gap_ratio = (
        float(shared_spec['lambda_min_nonzero']) / max(iso_mean_lmin, 1e-8)
        if shared_spec['samples'] > 0 and iso_stats else None
    )

    # 2. Gather held-out real probe facts if not provided.
    if probe_facts is None and archive is not None:
        probes = []
        for (eid,) in archive.db.execute('SELECT id FROM episodes ORDER BY id DESC LIMIT 64').fetchall():
            fid = f'episode:{int(eid)}'
            if fid in used_probe_ref_ids:
                continue
            try:
                evs = _evidence(archive, int(eid))
            except Exception:
                continue
            ev = next((x for x in evs if is_response_port(x.kind) and x.observed), None)
            if ev is not None:
                probes.append(ev)
            if len(probes) >= 16:
                break
        probe_facts = tuple(probes)
    else:
        probe_facts = tuple(probe_facts or ())

    empty_state = replace(
        model.causal_relations.state(0),
        constraints=(),
        evidence_bound=True,
        prior_constraints=(),
        prior_weight=0.0,
    )

    # 3. Pre-outcome Support-vs-Frontier decomposition (+ secondary oracle upper bound), R, and serial reliability m*y.
    eval_pool = induced[:6] if induced else tmpls[:4]
    support_nlls: list[float] = []
    frontier_nlls: list[float] = []
    all_gains: list[float] = []
    oracle_gains: list[float] = []
    helped_in_support = 0
    pre_positive_count = 0
    oracle_positive_count = 0
    error_flags: list[float] = []

    for f in probe_facts:
        y_enc = f.outcome if f.encoded else model.encoder(f.outcome)
        d_iso = mechanism(model, empty_state, f.source, f.action, kind=Port.MOTHER, ridge=ridge)
        s_iso = float(log_score(d_iso, y_enc).mean())

        if eval_pool:
            fwd = st2.infer_missing_role(
                model,
                eval_pool,
                {Port.CONDITION: f.source, Port.ACTION: f.action},
                Port.MOTHER,
                state=empty_state,
                ridge=ridge,
                archive=archive,
            )
            # Primary metric evaluates the PRE-OUTCOME mixture (never peeking at y_enc to pick max).
            pre_s = (
                float(log_score(fwd, y_enc).mean())
                if ('scale2' in fwd and 'df' in fwd)
                else float(log_score(fwd['per_template'][0], y_enc).mean())
            )
            oracle_s = max(float(log_score(dist, y_enc).mean()) for dist in fwd['per_template'])
            in_scope = any(bool(t.applicable(f.source).all()) for t in eval_pool)
        else:
            pre_s = s_iso
            oracle_s = s_iso
            in_scope = False

        gain = pre_s - s_iso
        oracle_gain = oracle_s - s_iso
        all_gains.append(gain)
        oracle_gains.append(oracle_gain)
        nll_proxy = -pre_s
        # Support A_C is defined strictly pre-outcome by template applicability, never by post-hoc gain > 0.
        if induced and in_scope:
            support_nlls.append(nll_proxy)
            if gain > 0.0:
                helped_in_support += 1
        else:
            frontier_nlls.append(nll_proxy)
        if gain > 0.0:
            pre_positive_count += 1
        if oracle_gain > 0.0:
            oracle_positive_count += 1
        error_flags.append(1.0 if pre_s < -0.5 else 0.0)

    n_probes = len(probe_facts)
    coverage_mu = float(len(support_nlls)) / float(n_probes) if n_probes > 0 else 0.0
    all_nlls = support_nlls + frontier_nlls

    # Separate structural reproduction number R (traceable parent -> child induced edges)
    # from amortized positive execution reuse in use_ledger.
    all_tmpls = st2.list_templates(archive, active_only=False) if archive is not None else tmpls
    non_seed_ids = {t.template_id for t in all_tmpls if not t.metadata.get('seed')}
    structural_children = 0
    for t in induced:
        parents = []
        if t.parent_id:
            parents.append(str(t.parent_id))
        if t.metadata.get('parent_template_id'):
            parents.append(str(t.metadata['parent_template_id']))
        for c_id in (t.metadata.get('composed_from') or ()):
            parents.append(str(c_id))
        if any(p in non_seed_ids and p != t.template_id for p in parents):
            structural_children += 1
    repro_r = (float(structural_children) / float(len(induced))) if induced else 0.0
    repro_source = 'traceable_parent_child_edges'

    ledger_positive = 0
    ledger_total = 0
    if archive is not None:
        has_ul = archive.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='use_ledger'"
        ).fetchone()
        if has_ul is not None:
            row_ul = archive.db.execute(
                "SELECT COUNT(*), SUM(CASE WHEN measurement_status='settled_pos' THEN 1 ELSE 0 END) "
                "FROM use_ledger WHERE program_id LIKE 'tmpl:induced%'"
            ).fetchone()
            ledger_total = int(row_ul[0] or 0)
            ledger_positive = int(row_ul[1] or 0)

    amortized_reuse_rate = (
        (float(ledger_positive) / float(len(induced)))
        if (ledger_total > 0 and len(induced) > 0)
        else ((float(helped_in_support) / float(len(induced))) if induced else 0.0)
    )

    y_step_err = (sum(error_flags) / float(len(error_flags))) if error_flags else 0.0
    serial_reliability = {
        str(int(m_len)): dict(
            m=int(m_len),
            my=float(int(m_len) * y_step_err),
            survival_exp_neg_my=float(math.exp(-float(int(m_len) * y_step_err))),
        )
        for m_len in chain_lengths
    }

    # 4. Transfer kernel, Stage III proposal hit rate p_n, c_n, stagnation, VOI, and CPD coherence k.
    aligns = [float(t.metadata['transfer_alignment']) for t in induced if 'transfer_alignment' in t.metadata]
    mean_align = (sum(aligns) / float(len(aligns))) if aligns else 0.0
    pos_align_rate = (float(sum(1 for a in aligns if a > 0.0)) / float(len(aligns))) if aligns else 0.0

    prop = st3.proposal_distribution(archive, tmpls) if archive is not None else {}
    mean_pn = (sum(v['hit_rate'] for v in prop.values()) / float(len(prop))) if prop else 0.5
    mean_cn = (sum(v['amortized_cost'] for v in prop.values()) / float(len(prop))) if prop else 1.0
    stag = st3.load_stagnation_state(archive) if archive is not None else st3._default_stagnation_state()
    waits_all = list(stag.get('wait_times') or ())
    if int(stag.get('current_wait', 0)) > 0:
        waits_all.append(int(stag['current_wait']))
    total_w = max(1, int(stag.get('total_windows', 0)))
    unresolved_rate = (
        float(total_w - int(stag.get('total_discoveries', 0))) / float(total_w)
        if int(stag.get('total_windows', 0)) > 0 else 0.0
    )

    voi_vals: list[float] = []
    if cues:
        voi_map = st3.compute_template_disagreement_voi(engine, cues, templates=eval_pool)
        voi_vals = [float(v['voi']) for v in voi_map.values()]
    coherence_tel = st3.read_optimizer_coherence_telemetry(getattr(engine, 'optimizer', None))
    all_cand_pos_rate = None
    if archive is not None:
        has_ps = archive.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stage3_proposal_stats'"
        ).fetchone()
        if has_ps is not None:
            ps_row = archive.db.execute(
                'SELECT COALESCE(SUM(attempts), 0), COALESCE(SUM(hits), 0) FROM stage3_proposal_stats'
            ).fetchone()
            if ps_row is not None and int(ps_row[0] or 0) > 0:
                all_cand_pos_rate = float(int(ps_row[1] or 0)) / float(int(ps_row[0]))

    # 5. Formal Lean-backed generative-learning contract receipts (§§3.1–3.5).
    from scripts.ib_local import compositional_contracts as cc
    from scripts.ib_local import primal_sufficient_stats as pss
    from scripts.ib_local import stage1_prior_and_ledger as st1

    clock_now = int(getattr(getattr(model, 'memory', None), 'clock', 0) or 0)
    cver_now = st1.coordinate_version(model)
    mver_now = st1.mapping_version(model, kind='mother', transport=False)
    d_enc_out = int(getattr(getattr(model, 'encoder', None), 'out_features', 0) or 0)
    fref = cc.build_functional_reference(
        target_signature='prequential:mother',
        target_ports=('mother', 'decision'),
        target_dim=d_enc_out,
        target_metric='prequential_log_score_per_dim',
        participant_scope='mother',
        mapping_version=mver_now,
        coordinate_version=cver_now,
        evaluation_event_ids=tuple(str(f.fact_id) for f in probe_facts if getattr(f, 'fact_id', '')),
        resource_clock_interval=(0, clock_now),
        frozen_pre_outcome=False,
    )

    shared_data_cert = None
    if shared_x_rows:
        sx_cat = torch.cat(shared_x_rows, 0)
        sy_dummy = torch.zeros((sx_cat.shape[0], max(1, d_enc_out)), device=sx_cat.device, dtype=sx_cat.dtype)
        st_shared = pss.PrimalSufficientStats.from_design(
            sx_cat, sy_dummy, coord_ver=cver_now, mapping_ver=mver_now, clock=clock_now,
            evidence_eids=tuple(shared_event_ids),
        )
        shared_data_cert = pss.compute_data_evidence_certificate(
            st_shared, ridge=ridge, basis_source='full_relation_feature_identity',
        ).to_record()

    isolated_data_certs = []
    for ix, event_ids in zip(isolated_x_rows[:4], isolated_event_ids[:4]):
        iy_dummy = torch.zeros((ix.shape[0], max(1, d_enc_out)), device=ix.device, dtype=ix.dtype)
        st_iso = pss.PrimalSufficientStats.from_design(
            ix, iy_dummy, coord_ver=cver_now, mapping_ver=mver_now, clock=clock_now,
            evidence_eids=event_ids,
        )
        isolated_data_certs.append(
            pss.compute_data_evidence_certificate(
                st_iso, ridge=ridge, basis_source='full_relation_feature_identity',
            ).to_record()
        )

    esm_st = getattr(engine, 'encoder_subspace_metric_state', None)
    raw_step_ring = (esm_st.get('executed_step_certificates') or []) if isinstance(esm_st, dict) else []
    exec_certs = [
        cc.ExecutedStepCertificate(
            step_id=str(r.get('step_id', '')),
            clock=int(r.get('clock', 0)),
            eta=float(r.get('eta', 1.0)),
            operator_source=str(r.get('operator_source', '')),
            error_norm_sq_before=float(r.get('error_norm_sq_before', 0.0)),
            error_norm_sq_after_actual=float(r.get('error_norm_sq_after_actual', 0.0)),
            error_norm_sq_linear_pred=float(r.get('error_norm_sq_linear_pred', 0.0)),
            linear_quad_e_Ae=float(r.get('linear_quad_e_Ae', 0.0)),
            linear_norm_sq_Ae=float(r.get('linear_norm_sq_Ae', 0.0)),
            exact_energy_identity_residual=float(r.get('exact_energy_identity_residual', 0.0)),
            g_exec_estimate=float(r.get('g_exec_estimate', 0.0)),
            L_exec_estimate=float(r.get('L_exec_estimate', 0.0)),
            contraction_q=float(r.get('contraction_q', 1.0)),
            q_strictly_contractive=bool(r.get('q_strictly_contractive', False)),
            perturbation_d_norm_sq=float(r.get('perturbation_d_norm_sq', 0.0)),
            actual_ratio=float(r.get('actual_ratio', 1.0)),
            cpd_gate_mean=float(r.get('cpd_gate_mean', 1.0)),
            esm_drift_reduction=float(r.get('esm_drift_reduction', 1.0)),
            esm_anchor_scale=float(r.get('esm_anchor_scale', 1.0)),
            coordinate_version=str(r.get('coordinate_version', '')),
            functional_reference_hash=str(r.get('functional_reference_hash', '')),
            certificate_kind=str(r.get('certificate_kind', 'legacy_unverified')),
            operator_bound_available=bool(r.get('operator_bound_available', False)),
            reference_registered_pre_step=bool(r.get('reference_registered_pre_step', False)),
        )
        for r in raw_step_ring
        if isinstance(r, dict)
    ]
    exec_step_summary = cc.compose_step_contraction_product(exec_certs)
    if raw_step_ring:
        exec_step_summary['last_certificate'] = raw_step_ring[-1]

    prog_id_cert = st2.compute_program_identification_certificate(
        archive, induced, model=model, target_port='mother', coord_ver=cver_now,
    ).to_record()
    resource_cert = st3.compute_resource_discovery_receipt(archive, clock=clock_now).to_record()
    impact_receipts = [
        st3.compute_template_operator_impact_receipt(model, archive, t, ridge=ridge, clock=clock_now)
        for t in induced[:6]
    ]

    return dict(
        spectral_gap=dict(
            shared=shared_spec,
            isolated_mean_lambda_min=iso_mean_lmin,
            isolated_mean_eff_rank=iso_mean_rank,
            spectral_gap_ratio=spectral_gap_ratio,
        ),
        support_frontier=dict(
            probe_count=n_probes,
            coverage_mu=coverage_mu,
            support_count=len(support_nlls),
            frontier_count=len(frontier_nlls),
            support_mean_nll_proxy=(sum(support_nlls) / len(support_nlls) if support_nlls else None),
            frontier_mean_nll_proxy=(sum(frontier_nlls) / len(frontier_nlls) if frontier_nlls else None),
            overall_mean_nll_proxy=(sum(all_nlls) / len(all_nlls) if all_nlls else None),
            mean_log_score_gain=(sum(all_gains) / len(all_gains) if all_gains else None),
            pre_outcome_positive_rate=(float(pre_positive_count) / float(n_probes) if n_probes > 0 else 0.0),
            pre_outcome_positive_rate_on_support=(float(helped_in_support) / float(len(support_nlls)) if support_nlls else 0.0),
            oracle_upper_bound_mean_gain=(sum(oracle_gains) / len(oracle_gains) if oracle_gains else None),
            oracle_upper_bound_positive_rate=(float(oracle_positive_count) / float(n_probes) if n_probes > 0 else 0.0),
        ),
        propagation_and_survival=dict(
            reproduction_number_R=repro_r,
            reproduction_source=repro_source,
            structural_child_count=structural_children,
            amortized_reuse_rate=amortized_reuse_rate,
            use_ledger_settled_pos_count=ledger_positive,
            use_ledger_total_induced=ledger_total,
            per_step_error_y=y_step_err,
            serial_chains=serial_reliability,
        ),
        transfer_and_operator=dict(
            induced_template_count=len(induced),
            active_template_count=len(tmpls),
            mean_transfer_alignment=mean_align,
            positive_transfer_rate=pos_align_rate,
            accepted_template_positive_rate=pos_align_rate,
            all_candidates_positive_rate=all_cand_pos_rate,
            proposal_hit_rate_pn=mean_pn,
            amortized_discovery_cost_cn=mean_cn,
            stagnation_regime=str(stag.get('regime', 'local_refine')),
            p50_wait=st3._quantile(waits_all, 0.50),
            p90_wait=st3._quantile(waits_all, 0.90),
            unresolved_rate=unresolved_rate,
            voi_max=(max(voi_vals) if voi_vals else 0.0),
            voi_mean=(sum(voi_vals) / len(voi_vals) if voi_vals else 0.0),
            optimizer_coherence_k=float(coherence_tel['mean_coherence_k']),
            optimizer_has_cpd_state=bool(coherence_tel['has_cpd_state']),
        ),
        formal_contracts=dict(
            schema=2,
            reference_status='retrospective_report_references_are_receipt_specific',
            functional_reference=fref.to_record(),
            functional_reference_hash=fref.reference_hash,
            data_evidence=dict(
                shared=shared_data_cert,
                isolated_samples=isolated_data_certs,
            ),
            executed_steps=exec_step_summary,
            program_identification=prog_id_cert,
            resource_discovery=resource_cert,
            template_operator_impacts=impact_receipts,
        ),
    )


def compute_trajectory_order_parameters(
    points: list[dict],
    *,
    resource_key: str = 'cumulative_bytes',
    loss_key: str = 'combined_16384_nll',
    fallback_resource_key: str = 'cycle',
    baseline_nats: float = math.log(256.0),
) -> dict:
    """Compute macro power-law exponent alpha, curvature ddot{y}, x, x_dot, and d(x_dot)/dx."""
    cleaned: list[dict] = []
    cum_offset = 0.0
    prev_raw_res: float | None = None
    for idx, pt in enumerate(points):
        y_raw = pt.get(loss_key)
        if y_raw is None or not math.isfinite(float(y_raw)) or float(y_raw) <= 0.0:
            continue
        r_raw = pt.get(resource_key)
        if r_raw is None or not math.isfinite(float(r_raw)) or float(r_raw) <= 0.0:
            r_raw = pt.get(fallback_resource_key)
        if r_raw is None or not math.isfinite(float(r_raw)) or float(r_raw) <= 0.0:
            r_val = float(idx + 1)
        else:
            r_val = float(r_raw)
        if prev_raw_res is not None and r_val <= prev_raw_res:
            cum_offset += prev_raw_res
        eff_res = r_val + cum_offset
        if r_raw is not None:
            prev_raw_res = r_val
        cleaned.append(dict(
            cycle=pt.get('cycle'),
            resource=eff_res,
            loss=float(y_raw),
            capability_x=float(baseline_nats - float(y_raw)),
        ))

    # Deduplicate identical resource points keeping chronological latest
    dedup: list[dict] = []
    for row in cleaned:
        if dedup and abs(row['resource'] - dedup[-1]['resource']) <= 1e-9:
            dedup[-1] = row
        else:
            dedup.append(row)

    n = len(dedup)
    if n < 2:
        return dict(
            point_count=n,
            status='insufficient_slices',
            alpha=None,
            alpha_r2=None,
            relative_decay_rates=[],
            curvatures=[],
            capabilities=[d['capability_x'] for d in dedup],
            velocities=[],
            autocatalytic_dx_dot_dx=None,
            autocatalytic_r2=None,
            regime='insufficient_slices',
        )

    # Power-law exponent alpha: y ~ A * C^(-alpha) => log(y) = const - alpha * log(C)
    log_c = [math.log(d['resource']) for d in dedup]
    log_y = [math.log(d['loss']) for d in dedup]
    slope_ly, _, r2_pl = _safe_ols(log_c, log_y)
    alpha = (-slope_ly if slope_ly is not None else None)

    # Relative decay rate r_k = -(y_{k+1} - y_k) / (y_k * dC_k) and velocity x_dot_k
    rel_rates: list[float] = []
    velocities: list[float] = []
    mid_x: list[float] = []
    for k in range(n - 1):
        dc = dedup[k + 1]['resource'] - dedup[k]['resource']
        if dc <= 1e-12:
            continue
        dy = dedup[k + 1]['loss'] - dedup[k]['loss']
        r_k = -dy / (dedup[k]['loss'] * dc)
        x_dot_k = (dedup[k + 1]['capability_x'] - dedup[k]['capability_x']) / dc
        rel_rates.append(float(r_k))
        velocities.append(float(x_dot_k))
        mid_x.append(0.5 * (dedup[k]['capability_x'] + dedup[k + 1]['capability_x']))

    # Discrete second derivative (ddot{y}) normalized by interval steps
    curvatures: list[float] = []
    for k in range(n - 2):
        c0, c1, c2 = dedup[k]['resource'], dedup[k + 1]['resource'], dedup[k + 2]['resource']
        y0, y1, y2 = dedup[k]['loss'], dedup[k + 1]['loss'], dedup[k + 2]['loss']
        if c2 <= c1 or c1 <= c0:
            continue
        s1 = (y1 - y0) / (c1 - c0)
        s2 = (y2 - y1) / (c2 - c1)
        curvatures.append(float(2.0 * (s2 - s1) / (c2 - c0)))

    # Autocatalytic coefficient d(x_dot)/dx (requires >= 3 velocity intervals => >= 4 slices)
    if len(velocities) >= 3:
        auto_slope, _, auto_r2 = _safe_ols(mid_x, velocities)
    else:
        auto_slope, auto_r2 = None, None

    mean_curv = (sum(curvatures) / len(curvatures)) if curvatures else None
    if auto_slope is not None and auto_slope > 0.0 and mean_curv is not None and mean_curv < 0.0:
        regime = 'autocatalytic_accelerating'
    elif mean_curv is not None and mean_curv < 0.0:
        regime = 'accelerating_curvature_negative'
    elif alpha is not None and alpha > 0.0:
        regime = 'decelerating_power_law'
    elif velocities and velocities[-1] > 0.0:
        regime = 'improving_unconverged_power_law'
    else:
        regime = 'stagnant_or_drifting'

    return dict(
        point_count=n,
        status='computed',
        resource_range=[dedup[0]['resource'], dedup[-1]['resource']],
        loss_range=[dedup[0]['loss'], dedup[-1]['loss']],
        alpha=alpha,
        alpha_r2=r2_pl,
        relative_decay_rates=rel_rates,
        last_relative_decay_rate=(rel_rates[-1] if rel_rates else None),
        curvatures=curvatures,
        mean_curvature_y_ddot=mean_curv,
        capabilities=[d['capability_x'] for d in dedup],
        latest_capability_x=dedup[-1]['capability_x'],
        velocities=velocities,
        latest_velocity_x_dot=(velocities[-1] if velocities else None),
        autocatalytic_dx_dot_dx=auto_slope,
        autocatalytic_r2=auto_r2,
        regime=regime,
    )


def compute_age_slice_learning_cost(
    cost_curve: list[tuple[float, float]],
    *,
    threshold_eps: float,
    retention_ok: bool = True,
) -> dict:
    """Compute Stage V age-slice cost C_eps(t, j) = inf{C : loss <= eps and retention_ok}."""
    if not cost_curve:
        return dict(cost_to_threshold=None, censored=True, reason='empty_curve')
    ordered = sorted((float(c), float(loss)) for c, loss in cost_curve)
    if not retention_ok:
        return dict(cost_to_threshold=float(ordered[-1][0]), censored=True, reason='retention_violated')
    for c_val, loss_val in ordered:
        if loss_val <= float(threshold_eps):
            return dict(cost_to_threshold=float(c_val), censored=False, reason='reached')
    return dict(cost_to_threshold=float(ordered[-1][0]), censored=True, reason='threshold_not_reached')


def compute_net_amortized_savings(
    baseline_costs: list[float],
    new_costs: list[float],
    *,
    discovery_cost: float = 0.0,
    refactor_cost: float = 0.0,
    maintenance_cost: float = 0.0,
) -> dict:
    """Compute full lifecycle net savings Delta C_net = sum(C_base - C_new) - overhead."""
    if len(baseline_costs) != len(new_costs):
        raise ValueError('baseline_costs and new_costs must have matching task count')
    gross = sum(float(b) - float(n) for b, n in zip(baseline_costs, new_costs))
    overhead = float(discovery_cost) + float(refactor_cost) + float(maintenance_cost)
    net = gross - overhead
    return dict(
        task_count=len(baseline_costs),
        gross_savings=float(gross),
        overhead_cost=float(overhead),
        net_savings_delta_c=float(net),
        net_positive=bool(net > 0.0),
    )


def compute_complexity_slope(sizes_n: list[float], solve_times_t: list[float]) -> dict:
    """Compute Stage V scaling complexity slope k_eff(n, t) = d(log T)/d(log n)."""
    pairs = [(float(n), float(t)) for n, t in zip(sizes_n, solve_times_t) if float(n) > 0.0 and float(t) > 0.0]
    if len(pairs) < 2:
        return dict(k_eff=None, r2=None, sample_count=len(pairs))
    log_n = [math.log(n) for n, _ in pairs]
    log_t = [math.log(t) for _, t in pairs]
    slope, intercept, r2 = _safe_ols(log_n, log_t)
    return dict(k_eff=slope, intercept=intercept, r2=r2, sample_count=len(pairs))


def collect_published_flux_trajectory(
    report_paths: list[Path | str],
    *,
    lineage_only: bool = True,
) -> list[dict]:
    """Load chronological `flux_trajectory` snapshots along a single checkpoint lineage chain."""
    loaded: list[tuple[Path, dict]] = []
    for p in report_paths:
        path = Path(p)
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        loaded.append((path, data))

    if lineage_only and loaded:
        sha_nodes = [
            (idx, (d.get('source') or {}).get('sha256'), (d.get('output') or {}).get('sha256'), int((d.get('output') or {}).get('cycle') or 0))
            for idx, (_, d) in enumerate(loaded)
        ]
        if any(src and dst for _, src, dst, _ in sha_nodes):
            by_dst = {dst: idx for idx, _, dst, _ in sha_nodes if dst}
            best_chain: list[int] = []
            best_key = (-1, -1)
            for idx, src, dst, end_cyc in sha_nodes:
                if not dst:
                    continue
                chain = [idx]
                seen_idx = {idx}
                cur_src = src
                while cur_src and cur_src in by_dst and by_dst[cur_src] not in seen_idx:
                    p_idx = by_dst[cur_src]
                    chain.append(p_idx)
                    seen_idx.add(p_idx)
                    cur_src = sha_nodes[p_idx][1]
                chain.reverse()
                score_key = (len(chain), end_cyc)
                if score_key > best_key:
                    best_key = score_key
                    best_chain = chain
            if best_chain:
                loaded = [loaded[i] for i in best_chain]

    collected: list[dict] = []
    seen_cycles: set[int] = set()
    cum_external_bytes = 0.0
    for path, data in loaded:
        ft = data.get('flux_trajectory') or []
        run_base_bytes = cum_external_bytes
        max_run_bytes = 0.0
        for pt in ft:
            cyc = pt.get('cycle')
            if cyc is not None:
                cyc_i = int(cyc)
                if cyc_i in seen_cycles:
                    continue
                seen_cycles.add(cyc_i)
            ext = float(pt.get('run_external_bytes') or 0.0)
            max_run_bytes = max(max_run_bytes, ext)
            row = dict(pt)
            row['source_report'] = path.name
            row['cumulative_bytes'] = max(1.0, run_base_bytes + ext)
            collected.append(row)
        cum_external_bytes += max_run_bytes
    collected.sort(key=lambda r: (int(r['cycle']) if r.get('cycle') is not None else 0, float(r.get('cumulative_bytes', 0.0))))
    return collected


def summarize_compound_learning_from_archive(db_path: Path | str) -> dict:
    """Summarize real downstream template reuse, probation lifecycle, splits, and op outcomes."""
    import sqlite3

    p = Path(db_path)
    if not p.exists():
        return dict(available=False, reason='missing_db')
    conn = sqlite3.connect(str(p))
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        induced_count = 0
        probation_count = 0
        active_composed = 0
        retired_count = 0
        split_children = 0
        total_neg_transfer = 0
        if 'generative_templates' in tables:
            for tid, active, dl_g, uses, neg_c, raw_p in conn.execute(
                'SELECT template_id, active, dl_gain_nats, amortized_uses, negative_transfer_count, payload '
                'FROM generative_templates'
            ).fetchall():
                try:
                    meta = (json.loads(raw_p) or {}).get('metadata') or {}
                except Exception:
                    meta = {}
                if meta.get('seed'):
                    continue
                induced_count += 1
                total_neg_transfer += int(neg_c or 0)
                lc = str(meta.get('lifecycle_status', 'active'))
                if lc == 'probation' and int(active or 0) == 1:
                    probation_count += 1
                elif meta.get('composed_from') and lc == 'active' and int(active or 0) == 1:
                    active_composed += 1
                if int(active or 0) == 0 or lc == 'retired':
                    retired_count += 1
                if meta.get('split_from'):
                    split_children += 1

        ul_summary = dict(total=0, settled=0, settled_pos=0, settled_neg=0, mean_realized_gain=None, reuse_count=0)
        if 'use_ledger' in tables:
            ul_cols = {str(r[1]) for r in conn.execute('PRAGMA table_info(use_ledger)').fetchall()}
            gain_expr = 'realized_gain_nats' if 'realized_gain_nats' in ul_cols else 'NULL'
            rows = conn.execute(
                f"SELECT program_id, measurement_status, prediction_before_norm, prediction_after_norm, {gain_expr} "
                "FROM use_ledger"
            ).fetchall()
            gains = []
            reuse_gains = []
            for prog_id, ms, bn, an, rg in rows:
                ul_summary['total'] += 1
                if ms in ('settled_pos', 'settled_neg', 'settled_zero'):
                    ul_summary['settled'] += 1
                if ms == 'settled_pos':
                    ul_summary['settled_pos'] += 1
                elif ms == 'settled_neg':
                    ul_summary['settled_neg'] += 1
                val = rg if rg is not None else ((float(an) - float(bn)) if (bn is not None and an is not None) else None)
                if val is not None and math.isfinite(float(val)):
                    gains.append(float(val))
                    if prog_id and not str(prog_id).endswith('_v0'):
                        reuse_gains.append(float(val))
                if prog_id and not str(prog_id).endswith('_v0'):
                    ul_summary['reuse_count'] += 1
            if gains:
                ul_summary['mean_realized_gain'] = sum(gains) / float(len(gains))
            ul_summary['non_seed_mean_gain'] = (sum(reuse_gains) / float(len(reuse_gains))) if reuse_gains else None

        fs_summary = dict(total=0, settled_pos=0, settled_neg=0, unmeasured=0, recomputed_cross_coord=0, mean_gain=None)
        if 'forward_utility_snapshots' in tables:
            fs_cols = {str(r[1]) for r in conn.execute('PRAGMA table_info(forward_utility_snapshots)').fetchall()}
            mode_expr = 'eval_coord_mode' if 'eval_coord_mode' in fs_cols else "''"
            rows = conn.execute(
                f"SELECT status, accumulated_gain, weight_sum, {mode_expr} FROM forward_utility_snapshots"
            ).fetchall()
            fgains = []
            for st_s, acc, ws, em in rows:
                fs_summary['total'] += 1
                if st_s == 'settled_pos':
                    fs_summary['settled_pos'] += 1
                elif st_s == 'settled_neg':
                    fs_summary['settled_neg'] += 1
                elif st_s in ('unmeasured', 'incompatible_arch'):
                    fs_summary['unmeasured'] += 1
                if em == 'same_eval_coord_recomputed':
                    fs_summary['recomputed_cross_coord'] += 1
                if float(ws or 0.0) > 0.0:
                    fgains.append(float(acc) / float(ws))
            if fgains:
                fs_summary['mean_gain'] = sum(fgains) / float(len(fgains))

        ops_summary = dict(total=0, settled=0, pending=0, unmeasured=0, mean_realized_return=None)
        if 'stage3_learning_ops' in tables:
            rets = []
            for st_s, rr in conn.execute('SELECT status, realized_return FROM stage3_learning_ops').fetchall():
                ops_summary['total'] += 1
                if st_s == 'settled':
                    ops_summary['settled'] += 1
                    if rr is not None and math.isfinite(float(rr)):
                        rets.append(float(rr))
                elif st_s == 'pending':
                    ops_summary['pending'] += 1
                elif st_s == 'unmeasured':
                    ops_summary['unmeasured'] += 1
            if rets:
                ops_summary['mean_realized_return'] = sum(rets) / float(len(rets))

        prop_summary = dict(proposed=0, verified=0, executed=0, realized_pos=0, realized_neg=0)
        if 'stage3_proposal_stats' in tables:
            for att, hits, raw_pp in conn.execute('SELECT attempts, hits, payload FROM stage3_proposal_stats').fetchall():
                try:
                    pd = json.loads(raw_pp or '{}')
                except Exception:
                    pd = {}
                prop_summary['proposed'] += int(pd.get('proposed_count', att or 0))
                prop_summary['verified'] += int(pd.get('verified_count', hits or 0))
                prop_summary['executed'] += int(pd.get('executed_count', 0))
                prop_summary['realized_pos'] += int(pd.get('realized_pos_count', 0))
                prop_summary['realized_neg'] += int(pd.get('realized_neg_count', 0))

        return dict(
            available=True,
            templates=dict(
                induced_total=induced_count,
                probation_count=probation_count,
                active_composed_count=active_composed,
                retired_count=retired_count,
                split_child_count=split_children,
                negative_transfer_events=total_neg_transfer,
            ),
            use_ledger=ul_summary,
            forward_snapshots=fs_summary,
            learning_ops=ops_summary,
            proposal_lifecycle=prop_summary,
        )
    finally:
        conn.close()


def compare_paired_runs(
    ctrl_report_path: Path | str,
    treat_report_path: Path | str,
    *,
    ctrl_archive_db: Path | str | None = None,
    treat_archive_db: Path | str | None = None,
) -> dict:
    """Produce unified paired Stage V + bilingual + compound-learning scorecard for Treatment vs Control."""
    ctrl = json.loads(Path(ctrl_report_path).read_text(encoding='utf-8'))
    treat = json.loads(Path(treat_report_path).read_text(encoding='utf-8'))

    def _extract_arm(rep: dict) -> dict:
        ev = rep.get('evaluation') or {}
        tim = rep.get('timing') or {}
        port = rep.get('unified_port') or {}
        ft = rep.get('flux_trajectory') or []
        en_start = float(ft[0]['combined_16384_nll']) if ft and ft[0].get('combined_16384_nll') is not None else None
        cn_start = float(ft[0]['chinese_8192_nll']) if ft and ft[0].get('chinese_8192_nll') is not None else None
        en_end = ev.get('combined_16384_mean_nll')
        cn_end = (ev.get('chinese_8192_nll') or {}).get('mean_nll') if isinstance(ev.get('chinese_8192_nll'), dict) else None
        if cn_end is None and ft and ft[-1].get('chinese_8192_nll') is not None:
            cn_end = ft[-1]['chinese_8192_nll']
        curve_en = [
            (float(pt.get('run_external_bytes', 0.0) or 0.0), float(pt['combined_16384_nll']))
            for pt in ft if pt.get('combined_16384_nll') is not None
        ]
        curve_cn = [
            (float(pt.get('run_external_bytes', 0.0) or 0.0), float(pt['chinese_8192_nll']))
            for pt in ft if pt.get('chinese_8192_nll') is not None
        ]
        return dict(
            end_cycle=(rep.get('output') or {}).get('cycle'),
            restore_exact=rep.get('restore_exact'),
            life_seconds=tim.get('life_seconds'),
            run_external_bytes=tim.get('run_external_bytes'),
            bytes_per_second=tim.get('bytes_per_second'),
            run_executive_spikes=tim.get('run_executive_spikes'),
            en_16kb_start=en_start,
            en_16kb_end=en_end,
            en_16kb_delta=(None if (en_start is None or en_end is None) else float(en_end - en_start)),
            fresh_8192_nll=(ev.get('fresh_8192_nll') or {}).get('mean_nll'),
            classic_8192_nll=(ev.get('classic_8192_nll') or {}).get('mean_nll'),
            cn_8kb_start=cn_start,
            cn_8kb_end=cn_end,
            cn_8kb_delta=(None if (cn_start is None or cn_end is None) else float(cn_end - cn_start)),
            facts_64_score=(ev.get('fresh_64_facts') or {}).get('mean_score'),
            facts_64_mse=(ev.get('fresh_64_facts') or {}).get('mean_mse'),
            mother_turns=port.get('mother_turns'),
            care_stage=port.get('care_stage'),
            curve_en=curve_en,
            curve_cn=curve_cn,
            trajectory_order=(rep.get('scaling_order_metrics') or {}).get('trajectory'),
            operator_structure=(rep.get('scaling_order_metrics') or {}).get('operator_structure'),
        )

    a_ctrl = _extract_arm(ctrl)
    a_treat = _extract_arm(treat)

    # Matched threshold C_eps: target the better starting-adjacent improvement achieved by Control.
    en_vals = [v for _, v in a_ctrl['curve_en'] + a_treat['curve_en']]
    eps_en = min([a_ctrl['en_16kb_end']] if a_ctrl['en_16kb_end'] is not None else [2.0])
    if en_vals:
        eps_en = min(max(en_vals), max(min(en_vals), eps_en))
    c_eps_ctrl_en = compute_age_slice_learning_cost(a_ctrl['curve_en'], threshold_eps=eps_en)
    c_eps_treat_en = compute_age_slice_learning_cost(a_treat['curve_en'], threshold_eps=eps_en)

    cn_vals = [v for _, v in a_ctrl['curve_cn'] + a_treat['curve_cn']]
    c_eps_ctrl_cn = c_eps_treat_cn = None
    if cn_vals and a_ctrl['cn_8kb_end'] is not None:
        eps_cn = float(a_ctrl['cn_8kb_end'])
        c_eps_ctrl_cn = compute_age_slice_learning_cost(a_ctrl['curve_cn'], threshold_eps=eps_cn)
        c_eps_treat_cn = compute_age_slice_learning_cost(a_treat['curve_cn'], threshold_eps=eps_cn)

    net_en = (
        compute_net_amortized_savings(
            [float(c_eps_ctrl_en['cost_to_threshold'])],
            [float(c_eps_treat_en['cost_to_threshold'])],
        )
        if (c_eps_ctrl_en['cost_to_threshold'] is not None and c_eps_treat_en['cost_to_threshold'] is not None)
        else None
    )

    # Auto-resolve causal archive sqlite paths from checkpoint output paths if not given.
    def _find_db(rep: dict, override: Path | str | None) -> Path | None:
        if override is not None:
            return Path(override)
        ckpt = (rep.get('output') or {}).get('checkpoint')
        if ckpt:
            cand = Path(ckpt).resolve().parents[1] / 'causal' / 'archive.sqlite'
            if cand.exists():
                return cand
        return None

    c_db = _find_db(ctrl, ctrl_archive_db)
    t_db = _find_db(treat, treat_archive_db)
    ctrl_compound = summarize_compound_learning_from_archive(c_db) if c_db else dict(available=False)
    treat_compound = summarize_compound_learning_from_archive(t_db) if t_db else dict(available=False)

    return dict(
        schema=1,
        control=a_ctrl,
        treatment=a_treat,
        deltas_treat_minus_ctrl=dict(
            en_16kb_nll=(
                None if (a_treat['en_16kb_end'] is None or a_ctrl['en_16kb_end'] is None)
                else float(a_treat['en_16kb_end'] - a_ctrl['en_16kb_end'])
            ),
            cn_8kb_nll=(
                None if (a_treat['cn_8kb_end'] is None or a_ctrl['cn_8kb_end'] is None)
                else float(a_treat['cn_8kb_end'] - a_ctrl['cn_8kb_end'])
            ),
            facts_64_score=(
                None if (a_treat['facts_64_score'] is None or a_ctrl['facts_64_score'] is None)
                else float(a_treat['facts_64_score'] - a_ctrl['facts_64_score'])
            ),
            facts_64_mse=(
                None if (a_treat['facts_64_mse'] is None or a_ctrl['facts_64_mse'] is None)
                else float(a_treat['facts_64_mse'] - a_ctrl['facts_64_mse'])
            ),
            bytes_per_second=(
                None if (a_treat['bytes_per_second'] is None or a_ctrl['bytes_per_second'] is None)
                else float(a_treat['bytes_per_second'] - a_ctrl['bytes_per_second'])
            ),
        ),
        stage5_order_parameters=dict(
            c_eps_en=dict(threshold=eps_en, control=c_eps_ctrl_en, treatment=c_eps_treat_en),
            c_eps_cn=dict(control=c_eps_ctrl_cn, treatment=c_eps_treat_cn),
            delta_c_net_en=net_en,
        ),
        compound_learning=dict(
            control=ctrl_compound,
            treatment=treat_compound,
        ),
    )
