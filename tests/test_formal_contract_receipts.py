"""Unit and integration tests for Lean-backed generative-learning formal contract receipts
and post-promotion composed template reuse.

Covers:
  1. Post-promotion composed template selection & reuse (`collect_shared_prior_facts`)
     without breaking probation zero-perturbation (`TrialEvaluationRequest`).
  2. `FunctionalReference` frozen identity & `DataEvidenceCertificate` (bare un-ridged `S_xx`
     vs ridged `precision`, `ridge_gap_without_evidence`, generalized Rayleigh quotient on
     non-orthogonal target basis `B`, and `shared_evidence_adds_target_gap`).
  3. `ExecutedStepCertificate` (`exact_update_energy`, `executed_step_contraction`,
     explicit `d != 0` perturbation tracking, `varying_step_product_bound`, and live
     `encoder_subspace_metric.apply_to_step` recording).
  4. `CollisionBoundaryReceipt` (`merged_targets_error_floor`: `||y_1 - y_2||^2 / 4`) and
     `ProgramIdentificationCertificate` (`density_program_map_error_bound`, conditional path).
  5. `ResourceDiscoveryReceipt` (`resource_normalized_compression_bound`, failed/unmeasured ops,
     and `unfinished_work_paid_in_resource_bound` `exp(g * c_pending)`).
  6. Unified `scaling_order_metrics.compute_operator_and_structure_metrics` export &
     `umwelt_mother_v2_en` English-only caregiver policy registration.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import re

import torch

from scripts.ib_local import compositional_contracts as cc
from scripts.ib_local import encoder_subspace_metric as esm
from scripts.ib_local import primal_sufficient_stats as pss
from scripts.ib_local import scaling_order_metrics as som
from scripts.ib_local import stage1_prior_and_ledger as st1
from scripts.ib_local import stage2_generative_templates as st2
from scripts.ib_local import stage3_autocatalytic_loop as st3
from scripts.ib_local.causal_relation_program import (
    MOTHER_ACTION_ONLY,
    TRANSPORT,
    VALUE,
    Call,
    Evidence,
    Port,
    RelationState,
    Variable,
)
from scripts.ib_local.mengli_harness.mengli_world_client import DshMother, policy_prompt
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
from tests.test_stage2_generative_templates import (
    _add_grounded_episodes,
    _baseline_prior,
    _raw_for_desired_enc,
)


def _empty_state(device=None) -> RelationState:
    empty = torch.empty(0, dtype=torch.long, device=device)
    return RelationState(0, 0, 0, 0, empty, empty, empty.bool(), evidence_bound=True)


def test_promoted_composed_template_gets_reused_despite_parent_evidence_overlap(tmp_path):
    """Graduating from probation to active must allow post-promotion reuse alongside parent."""
    torch.manual_seed(20261128)
    engine, archive = _v20_body(tmp_path / 'promoted_reuse')
    try:
        model = engine.model
        st2.configure(engine)
        st3.configure(engine)
        d_raw = model.memory.source.shape[-1]
        d_out = model.encoder.out_features
        with torch.no_grad():
            s = torch.randn(1, d_raw)
            a = torch.randn(1, d_raw)
            y = _raw_for_desired_enc(model, _baseline_prior(model, s, a) + 0.6)
            evs = _add_grounded_episodes(engine, archive, [(s, a, y), (s + 0.3, a - 0.2, y + 0.1)])
            refs = tuple(e.fact_id for e in evs)

            c, av, m, d, v = (
                Variable('c', Port.CONDITION),
                Variable('a', Port.ACTION),
                Variable('m', Port.MOTHER),
                Variable('d', Port.DECISION),
                Variable('v', Port.VALUE),
            )
            pa, ca, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))
            # Atomic template stores huge total MDL (+250 nats).
            atomic = st2.ProgramTemplate(
                'reuse:atomic', 1, None, pa, ca, evidence_refs=refs,
                dl_gain_nats=250.0, metadata={'lifecycle_status': 'active'},
            )
            pc, cc_calls, _ = st2.alpha_normalize_calls((Call(TRANSPORT, (c, av, m), d), Call(VALUE, (d,), v)))
            cont = st2.ProgramTemplate('reuse:cont', 1, None, pc, cc_calls)
            comp = replace(
                st2.compose_templates(atomic, cont, template_id='reuse:comp'),
                dl_gain_nats=0.0,
                metadata={
                    'lifecycle_status': 'probation',
                    'composed_from': [atomic.template_id, cont.template_id],
                    'parent_template_id': atomic.template_id,
                },
            )
            st2.save_template(archive, atomic, clock=1)
            st2.save_template(archive, comp, clock=2)
            base = _empty_state(s.device)

            # While in probation, comp stays strictly in trial_requests (zero formal perturbation).
            _, prov_prob = st1.collect_shared_prior_facts(
                archive, None, base, max_facts=2, source_condition=s,
                include_templates=True, return_provenance=True,
            )
            assert [tid for tid, _ in prov_prob['template_ids']] == [atomic.template_id]
            assert [tr.template_id for tr in prov_prob['trial_requests']] == [comp.template_id]

            # Promote comp via real positive counterfactual realizations (per-dim mean = +0.08 << 250.0!).
            st2.update_template_lifecycle_from_use(archive, comp.template_id, 0.08, clock=3)
            st2.update_template_lifecycle_from_use(archive, comp.template_id, 0.08, clock=4)
            promoted = st2.load_template(archive, comp.template_id)
            assert promoted.metadata['lifecycle_status'] == 'active'
            assert abs(promoted.dl_gain_nats - 0.08) < 1e-9

            # Scenario A: After promotion, comp wins selection directly instead of being buried behind atomic's +250 MDL!
            _, prov_act = st1.collect_shared_prior_facts(
                archive, None, base, max_facts=2, source_condition=s,
                include_templates=True, return_provenance=True,
            )
            selected_tids = [tid for tid, _ in prov_act['template_ids']]
            assert comp.template_id in selected_tids
            assert prov_act['trial_requests'] == ()

            # Scenario B: Even when atomic ranks ahead on common prequential events (within 0.25 nats),
            # promoted comp STILL attaches alongside its parent despite 100% overlapping evidence_refs!
            cver = st1.coordinate_version(model)
            with archive.db:
                archive.db.execute(
                    'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                    (atomic.template_id, 1, 'episode:shared_preq_1', 'mother', cver, -0.10, 10),
                )
                archive.db.execute(
                    'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                    (comp.template_id, 1, 'episode:shared_preq_1', 'mother', cver, -0.15, 10),
                )
            _, prov_both = st1.collect_shared_prior_facts(
                archive, None, base, max_facts=2, source_condition=s,
                include_templates=True, return_provenance=True,
            )
            both_tids = [tid for tid, _ in prov_both['template_ids']]
            assert atomic.template_id in both_tids
            assert comp.template_id in both_tids

            # Executing it increments amortized_uses > 0 cleanly.
            st3.update_proposal_stats(archive, template_id=comp.template_id, event_kind='executed', clock=5)
            after_exec = st2.load_template(archive, comp.template_id)
            assert after_exec.amortized_uses == 1
    finally:
        archive.close()


def test_bare_sxx_data_evidence_certificate_and_ridge_distinction():
    """Verify `ridge_gap_without_evidence`, generalized Rayleigh quotient on non-orthogonal B, and shared gain."""
    # 1. Zero S_xx must produce g_data == 0, full nullspace, and ridge_only_artifact=True.
    st_zero = pss.PrimalSufficientStats.empty(4, 3, coord_ver='c1', mapping_ver='m1')
    cert_zero = pss.compute_data_evidence_certificate(st_zero, ridge=0.1)
    assert cert_zero.g_data_estimate == 0.0
    assert cert_zero.g_data_certified_lower == 0.0
    assert cert_zero.nullspace_dim == 4
    assert cert_zero.covered_target_dim == 0
    assert cert_zero.has_unseen_target_direction is True
    assert abs(cert_zero.precision_min_eig_estimate - 0.1) < 1e-12
    assert cert_zero.ridge_only_artifact is True
    assert cert_zero.is_numerical_estimate is True

    # 2. Rank-deficient design covering only first 2 dims -> unseen direction blocks full gap.
    x_part = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]], dtype=torch.float64)
    y_part = torch.zeros((2, 3), dtype=torch.float64)
    st_part = pss.PrimalSufficientStats.from_design(x_part, y_part, coord_ver='c1', mapping_ver='m1')
    cert_full = pss.compute_data_evidence_certificate(st_part, ridge=0.1)
    assert cert_full.covered_target_dim == 2
    assert cert_full.nullspace_dim == 2
    assert cert_full.has_unseen_target_direction is True
    assert cert_full.g_data_estimate == 0.0
    assert cert_full.ridge_only_artifact is True

    # 3. Non-orthogonal sourced target basis B inside covered subspace: exact generalized Rayleigh quotient.
    B = torch.tensor([
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ], dtype=torch.float64)
    cert_sub = pss.compute_data_evidence_certificate(st_part, target_basis=B, basis_source='test_non_ortho', ridge=0.1)
    assert cert_sub.basis_rank == 2
    assert cert_sub.nullspace_dim == 0
    assert cert_sub.has_unseen_target_direction is False
    assert cert_sub.ridge_only_artifact is False
    # Exact analytical min eigenvalue of diag(4, 9) on span(e1, e2) is 4.0!
    assert abs(cert_sub.g_data_estimate - 4.0) < 1e-10
    assert cert_sub.g_data_residual_margin < 1e-12
    assert cert_sub.g_data_certified_lower > 3.999
    assert cert_sub.g_data_estimate <= cert_sub.trace_budget_upper + 1e-12

    # 4. Shared evidence adds target gap & reduces nullspace on full 4D target.
    x_add = torch.tensor([[0.0, 0.0, 1.5, 0.0], [0.0, 0.0, 0.0, 2.5]], dtype=torch.float64)
    st_add = pss.PrimalSufficientStats.from_design(x_add, y_part, coord_ver='c1', mapping_ver='m1')
    gain_cert = pss.compute_shared_evidence_gain_certificate(st_part, st_add, ridge=0.1)
    assert gain_cert['coercivity_preserved'] is True
    assert gain_cert['shared_evidence_helped'] is True
    assert gain_cert['nullspace_reduced'] == 2
    assert abs(gain_cert['combined']['g_data_estimate'] - 2.25) < 1e-10  # 1.5^2 = 2.25
    assert gain_cert['combined']['nullspace_dim'] == 0


def test_executed_step_contraction_certificate_and_esm_live_recording(tmp_path):
    """Verify `exact_update_energy`, `executed_step_contraction`, `d != 0`, product bound, and ESM recording."""
    e0 = torch.tensor([3.0, -4.0, 2.0], dtype=torch.float64)
    A = torch.diag(torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64))
    Ae = A @ e0
    eta = 0.1
    d_pert = torch.tensor([0.02, -0.01, 0.015], dtype=torch.float64)
    e1 = e0 - eta * Ae + d_pert

    c1 = cc.compute_executed_step_certificate(e0, e1, Ae, eta, step_id='s1', clock=1,
        executed_operator=A, functional_reference_hash='registered:test', reference_registered_pre_step=True)
    assert c1.exact_energy_identity_residual < 1e-12
    assert c1.q_strictly_contractive is True
    assert 0.0 <= c1.contraction_q < 1.0
    assert abs(c1.perturbation_d_norm_sq - float((d_pert * d_pert).sum().item())) < 1e-12

    # Second step with different operator -> non-commuting product bound.
    c2 = cc.compute_executed_step_certificate(e1, e1 - 0.05 * (A @ e1), A @ e1, 0.05, step_id='s2', clock=2,
        executed_operator=A, functional_reference_hash='registered:test', reference_registered_pre_step=True)
    prod = cc.compose_step_contraction_product([c1, c2])
    assert prod['step_count'] == 2
    assert prod['all_strictly_contractive'] is True
    assert abs(prod['product_q'] - c1.contraction_q * c2.contraction_q) < 1e-12
    assert prod['max_identity_residual'] < 1e-12

    # Live ESM apply_to_step records ExecutedStepCertificate on fixed anchors.
    engine, archive = _v20_body(tmp_path / 'esm_step')
    try:
        esm.configure(engine, drift_budget=1e-4, post_step=True, seed_anchors=False)
        d_in = int(engine.model.encoder.weight.shape[1])
        esm.register_anchor(engine, torch.randn(d_in), bound=0.5, episode_id='ep:1')
        w = engine.model.encoder.weight
        with esm.apply_to_step(engine):
            with torch.no_grad():
                w.add_(0.01 * torch.randn_like(w))
        ring = engine.encoder_subspace_metric_state.get('executed_step_certificates') or []
        assert len(ring) == 1
        assert ring[0]['exact_energy_identity_residual'] < 1e-10
        assert ring[0]['operator_source'] == 'actual_cpd_esm_encoder_anchors'
    finally:
        archive.close()


def test_collision_floor_program_id_resource_receipt_and_unified_export(tmp_path):
    """Verify `merged_targets_error_floor`, `ProgramIdentificationCertificate`, `ResourceDiscoveryReceipt`, and export."""
    torch.manual_seed(9090)
    engine, archive = _v20_body(tmp_path / 'full_contracts')
    try:
        model = engine.model
        st2.configure(engine)
        st3.configure(engine)
        d_raw = model.memory.source.shape[-1]
        d_out = model.encoder.out_features

        with torch.no_grad():
            s_same = torch.randn(1, d_raw)
            a_same = torch.randn(1, d_raw)
            # Opposite outcomes on the EXACT same (s, a) -> exact collision floor ||y1 - y2||^2 / 4!
            base_p = _baseline_prior(model, s_same, a_same)
            y_pos = _raw_for_desired_enc(model, base_p + 2.0)
            y_neg = _raw_for_desired_enc(model, base_p - 2.0)
            ev_a = Evidence(s_same, a_same, y_pos, Port.MOTHER, True, fact_id='episode:101')
            ev_b = Evidence(s_same, a_same, y_neg, Port.MOTHER, True, fact_id='episode:102')

            coll = st2.check_target_collision_floor(model, (ev_a,), (ev_b,), collision_tol_per_dim=0.25)
            assert coll.near_input_pair_count == 1
            # Per-dim diff is 4.0 -> ||y1 - y2||^2 / (4 D) == 16 / 4 == 4.0!
            assert abs(coll.max_near_input_collision_floor_per_dim - 4.0) < 1e-4
            assert coll.collision_exceeds_tol is True
            assert coll.action_recommendation == 'split_domain_or_add_binding'

            # Build two competing active templates + prequential scores on 4 common events.
            evs = _add_grounded_episodes(
                engine, archive,
                [(s_same, a_same, y_pos), (s_same + 0.2, a_same, y_pos + 0.1)],
            )
            refs = tuple(e.fact_id for e in evs)
            av, m = Variable('a', Port.ACTION), Variable('m', Port.MOTHER)
            pa, ca, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))
            t1 = st2.ProgramTemplate(
                'fc:t1', 1, None, pa, ca, evidence_refs=refs, dl_gain_nats=12.0,
                metadata={'lifecycle_status': 'active', 'heldout_gain_nats': 0.15},
            )
            t2 = st2.ProgramTemplate(
                'fc:t2', 1, None, pa, ca, evidence_refs=refs, dl_gain_nats=8.0,
                metadata={'lifecycle_status': 'active', 'heldout_gain_nats': 0.05},
            )
            t_prob = st2.ProgramTemplate(
                'fc:prob', 1, t1.template_id, pa, ca, evidence_refs=refs, dl_gain_nats=0.0,
                metadata={'lifecycle_status': 'probation', 'composed_from': ['fc:t1', 'cont']},
            )
            for t in (t1, t2, t_prob):
                st2.save_template(archive, t, clock=1)

            cver = st1.coordinate_version(model)
            with archive.db:
                for idx in range(4):
                    archive.db.execute(
                        'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                        ('fc:t1', 1, f'episode:ev_{idx}', 'mother', cver, -0.20, 10 + idx),
                    )
                    archive.db.execute(
                        'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                        ('fc:t2', 1, f'episode:ev_{idx}', 'mother', cver, -0.70, 10 + idx),
                    )
            pid_cert = st2.compute_program_identification_certificate(
                archive, [t1, t2], model=model, target_port='mother', coord_ver=cver,
            )
            assert pid_cert.best_template_id == 'fc:t1'
            assert pid_cert.common_event_count == 4
            assert pid_cert.independent_channels_assumed is False
            assert pid_cert.path_model == 'unmeasured'
            # Observed scores alone contain no distribution overlap information.
            assert pid_cert.pairwise_overlap_bc == ()
            assert pid_cert.map_error_bound_proxy is None
            assert len(pid_cert.observed_log_score_differences) == 2

            # Record one pending op + one failed proposal attempt -> ResourceDiscoveryReceipt accounts for all!
            st3.update_proposal_stats(archive, template_id='fc:failed', hit=False, event_kind='proposed', cost_ms=50.0, clock=15)
            with archive.db:
                archive.db.execute(
                    '''INSERT INTO stage3_learning_ops VALUES (
                        'op:pend:1', 16, 80, 0, 'compose_or_split', '[0,0,0,0,0,0]', '[0,0,0,0]',
                        '[0.25,0.25,0.25,0.25]', 0, 0.0, 250.0, 40960, '[]', '[]', 0.0, NULL, 'pending', NULL
                    )'''
                )
            res_cert = st3.compute_resource_discovery_receipt(archive, clock=20)
            assert res_cert.verified_discovery_count is None
            assert res_cert.failed_attempt_count >= 1
            assert res_cert.pending_op_count == 1
            assert res_cert.probation_template_count == 1
            assert res_cert.pending_cost_c_pending == 0.25
            assert res_cert.accounting['legacy_inventory']['operation_replay_bytes'] == 40960
            assert res_cert.effective_rate_g is None
            assert res_cert.pending_overhead_factor is None

            # Unified scaling_order_metrics export includes all 5 formal_contracts cleanly & JSON-serializable.
            op_metrics = som.compute_operator_and_structure_metrics(engine, probe_facts=evs)
            fc = op_metrics['formal_contracts']
            assert fc['functional_reference']['frozen_pre_outcome'] is False
            assert fc['data_evidence']['shared'] is not None
            assert fc['program_identification']['best_template_id'] == 'fc:t1'
            assert fc['resource_discovery']['verified_discovery_count'] is None
            assert len(fc['template_operator_impacts']) >= 2
            json.dumps(fc)  # strictly JSON-serializable
    finally:
        archive.close()


def test_english_only_mother_policy_registered():
    """Verify `umwelt_mother_v2_en` is clean English-only and uses temperature=1.0, max_tokens=180."""
    prompt = policy_prompt('umwelt_mother_v2_en')
    assert 'Good Views' in prompt
    assert 'English' in prompt
    assert not re.search(r'[\u4e00-\u9fff]', prompt)
    m = DshMother(branch_id='test-en-v2', policy='umwelt_mother_v2_en', transport=lambda op, p: {'ok': True})
    assert m.settings['temperature'] == 1.0
    assert m.settings['max_tokens'] == 180
