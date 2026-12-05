"""Numerical, formal-identity, Triton parity, and restore tests for CGB-CPD v1 & contract."""
from __future__ import annotations

import copy
import gzip
import math

import pytest
import torch

from information_boltzmann.budgeted_adamw import BudgetedAdamW
from information_boltzmann.cgb_cpd_optimizer import ClosedLoopPlasticityAdamW, attach_cgb_cpd
from scripts.ib_local.causal_archive import attach_archive
from scripts.ib_local.causal_use_value import configure as configure_causal_use
from scripts.ib_local.encoder_subspace_metric import (
    configure as configure_esm,
    diagnostics as esm_diagnostics,
    has_pending_review,
    project_matrix_restricted,
    register_anchor,
    revise_anchors_for_unknown,
    solve_cumulative_anchor_scale,
)
from scripts.ib_local.joint_relation_update import configure_joint_relation_update
from scripts.ib_local.mother_checkpoint import save as save_checkpoint
from scripts.ib_local.navigation_checkpoint import restore as restore_checkpoint
from scripts.ib_local.navigation_generative_cycle import configure_generative_cycle
from scripts.ib_local.optimizer_policy import configure as configure_opt_policy, diagnostics as opt_diagnostics
from scripts.ib_local.plasticity_contract import (
    apply_group_budgets,
    classify_param_group,
    current_group_budgets,
    ensure_state as ensure_plasticity_state,
    record_step_receipt,
    settle_attributed_encoder_feedback,
)
from scripts.ib_local.question_evidence_chain import configure as configure_question_chain
from scripts.ib_local.shared_relation_basis import SharedRelationBasis
from scripts.ib_local.shared_unknown_bindings import configure_shared_unknowns
from test_joint_relation_update import body as joint_relation_body
from test_joint_world_cycle import assert_same_saved_values, complete_interface_engine


def test_migration_cross_term_identity_and_empty_abstain():
    # 1. Empty start: single non-zero observation abstains (`S_1 == N_1 => gate == 0`).
    p0 = torch.nn.Parameter(torch.ones(8, dtype=torch.float64))
    opt0 = ClosedLoopPlasticityAdamW([p0], lr=1e-2, betas=(0.9, 0.999), weight_decay=0.0, fused=False)
    p0.grad = torch.full_like(p0, 2.0)
    opt0.step()
    st0 = opt0.state[p0]
    assert float(st0['cpd_gate']) == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(p0.detach(), torch.ones_like(p0), rtol=0, atol=1e-12)
    # Second aligned observation reopens gate > 0.
    p0.grad = torch.full_like(p0, 2.0)
    opt0.step()
    assert float(st0['cpd_gate']) > 0.0

    # 2. Exact migration identity `S_1 - N_1 == 2 * beta * (1 - beta) * <m_0, g_1>_b` from BudgetedAdamW.
    beta1 = 0.9
    for sign, expect_open in ((+1.0, True), (-1.0, False)):
        p = torch.nn.Parameter(torch.zeros(64, 64, dtype=torch.float64))
        bopt = BudgetedAdamW([p], lr=1e-3, betas=(beta1, 0.999), weight_decay=0.0, fused=False)
        for _ in range(3):
            p.grad = torch.ones_like(p)
            bopt.step()
        m0 = bopt.state[p]['exp_avg'].detach().clone()
        attach_cgb_cpd(bopt, fused=False)
        assert isinstance(bopt, ClosedLoopPlasticityAdamW)
        g1 = torch.full_like(p, sign * 0.5)
        p.grad = g1
        bopt.step()
        st = bopt.state[p]
        s1 = float(st['exp_avg'].square().mean())
        n1 = float(st['cpd_self_energy'].mean())
        expected_diff = 2.0 * beta1 * (1.0 - beta1) * float((m0 * g1).mean())
        assert (s1 - n1) == pytest.approx(expected_diff, abs=1e-12)
        gate_val = float(st['cpd_gate'].mean())
        if expect_open:
            assert gate_val > 0.0
        else:
            assert gate_val == 0.0


def test_magnitude_drop_recovery_reversal_and_zero_grad_semantics():
    # 100 -> 1 drop: CGB-CPD recovers rapidly once gate opens, whereas BudgetedAdamW stays suppressed.
    p_old = torch.nn.Parameter(torch.zeros(16, dtype=torch.float64))
    p_new = torch.nn.Parameter(torch.zeros(16, dtype=torch.float64))
    opt_old = BudgetedAdamW([p_old], lr=1e-2, betas=(0.9, 0.999), weight_decay=0.0, allocation=False, cooling=True, fused=False, wiener_gate=True)
    opt_new = ClosedLoopPlasticityAdamW([p_new], lr=1e-2, betas=(0.9, 0.999), weight_decay=0.0, allocation=False, cooling=True, fused=False)

    for _ in range(100):
        p_old.grad = torch.full_like(p_old, 100.0)
        p_new.grad = torch.full_like(p_new, 100.0)
        opt_old.step()
        opt_new.step()

    for _ in range(120):
        prev_old = p_old.detach().clone()
        prev_new = p_new.detach().clone()
        p_old.grad = torch.ones_like(p_old)
        p_new.grad = torch.ones_like(p_new)
        opt_old.step()
        opt_new.step()

    step_old = float((prev_old - p_old.detach()).mean())
    step_new = float((prev_new - p_new.detach()).mean())
    # CGB-CPD recovers well above 0.25*lr (~0.0025..0.01) while BudgetedAdamW stays ~0.01*lr (~0.0001).
    assert step_new > 10.0 * step_old
    assert step_new > 0.2 * 1e-2

    # Alternating sign: gate stays closed/suppressed while simplex shape mean stays 1.0.
    p_alt = torch.nn.Parameter(torch.zeros(64, 64, dtype=torch.float64))
    opt_alt = ClosedLoopPlasticityAdamW([p_alt], lr=1e-2, weight_decay=0.0, fused=False)
    for k in range(30):
        p_alt.grad = torch.full_like(p_alt, 1.0 if k % 2 == 0 else -1.0)
        opt_alt.step()
    h = opt_alt.state[p_alt]['exp_avg_sq']
    assert float(h.mean()) == pytest.approx(1.0, abs=1e-6)
    assert float(opt_alt.state[p_alt]['cpd_gate'].mean()) < 0.05

    # Explicit zero grad preserves `h` and advances `cpd_obs_count`; None grad skips completely.
    obs_before = opt_alt.state[p_alt]['cpd_obs_count']
    h_before = h.detach().clone()
    p_alt.grad = torch.zeros_like(p_alt)
    opt_alt.step()
    assert opt_alt.state[p_alt]['cpd_obs_count'] == obs_before + 1
    torch.testing.assert_close(opt_alt.state[p_alt]['exp_avg_sq'], h_before, rtol=0, atol=0)

    p_alt.grad = None
    opt_alt.step()
    assert opt_alt.state[p_alt]['cpd_obs_count'] == obs_before + 1


def test_triton_fused_matches_torch_reference():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for Triton fused kernel test')
    torch.manual_seed(7)
    p_ref_m = torch.nn.Parameter(torch.randn(128, 256, device='cuda', dtype=torch.float32))
    p_tri_m = torch.nn.Parameter(p_ref_m.detach().clone())
    p_ref_v = torch.nn.Parameter(torch.randn(256, device='cuda', dtype=torch.float32))
    p_tri_v = torch.nn.Parameter(p_ref_v.detach().clone())

    opt_ref = ClosedLoopPlasticityAdamW([p_ref_m, p_ref_v], lr=1e-3, weight_decay=0.01, fused=False)
    opt_tri = ClosedLoopPlasticityAdamW([p_tri_m, p_tri_v], lr=1e-3, weight_decay=0.01, fused=True)

    ver_before = p_tri_m._version
    for i in range(10):
        if i == 4:
            gm = torch.zeros_like(p_ref_m)
            gv = torch.zeros_like(p_ref_v)
        elif i < 4:
            gm = torch.randn_like(p_ref_m) * 10.0 + 2.0
            gv = torch.randn_like(p_ref_v) * 10.0 + 2.0
        else:
            gm = torch.randn_like(p_ref_m) * 0.1 + 0.3
            gv = torch.randn_like(p_ref_v) * 0.1 + 0.3
        p_ref_m.grad, p_tri_m.grad = gm.clone(), gm.clone()
        p_ref_v.grad, p_tri_v.grad = gv.clone(), gv.clone()
        opt_ref.step()
        opt_tri.step()

    assert p_tri_m._version == ver_before + 10
    torch.testing.assert_close(p_tri_m, p_ref_m, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(p_tri_v, p_ref_v, rtol=1e-4, atol=1e-5)
    for k in ('exp_avg', 'exp_avg_sq', 'cpd_self_energy', 'cpd_fast_energy', 'cpd_phase', 'cpd_gate', 'cpd_denom_ratio'):
        torch.testing.assert_close(opt_tri.state[p_tri_m][k], opt_ref.state[p_ref_m][k], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(opt_tri.state[p_tri_v][k], opt_ref.state[p_ref_v][k], rtol=1e-4, atol=1e-5)


def test_restricted_prox_preserves_frozen_support_and_cumulative_anchors(tmp_path):
    engine, archive = joint_relation_body(tmp_path, revision=4)
    try:
        lam = 2.0
        configure_esm(engine, damping=lam, drift_budget=None, support_restricted=True, anchor_capacity=4, seed_anchors=False)
        # Section 21.2 exact two-column analytical check: U=[[u, 0]], C=[[1,1],[1,1]], col 1 frozen.
        u = torch.zeros(engine.model.encoder.out_features, engine.model.encoder.in_features)
        u[0, 0] = 1.0
        allowed = torch.ones_like(u, dtype=torch.bool)
        allowed[:, 1] = False
        c_test = torch.zeros(engine.model.encoder.in_features, engine.model.encoder.in_features)
        c_test[:2, :2] = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        d_out = project_matrix_restricted(engine, u, allowed, use_trust_region=False, c_mean_override=c_test)
        assert float(d_out[0, 0]) == pytest.approx(lam / (lam + 1.0), abs=1e-5)
        assert float(d_out[:, 1].abs().max()) == 0.0

        # Section 23.3 cumulative anchor bound & explicit anchor revision.
        x = torch.zeros(engine.model.encoder.in_features)
        x[0] = 1.0
        register_anchor(engine, x, bound=0.05, episode_id='episode:1', unknown_id='unknown:1')
        e_before = engine.model.encoder.weight.detach().clone()
        d_prop = torch.zeros_like(e_before)
        d_prop[0, 0] = 0.25  # would drift 0.25 > 0.05
        a_star, infeasible = solve_cumulative_anchor_scale(engine, e_before, d_prop)
        assert infeasible == 0
        assert a_star == pytest.approx(0.05 / 0.25, abs=1e-5)
        z0 = torch.tensor(engine.encoder_subspace_metric_state['anchors'][0]['z0'])
        new_off = ((e_before + a_star * d_prop) @ x - z0).norm().item()
        assert new_off <= 0.05 + 1e-5

        # Forced explicit revision advances anchor_version and recenters z0.
        engine.model.encoder.weight.data.copy_(e_before + a_star * d_prop)
        new_ver = revise_anchors_for_unknown(engine, 'unknown:1', force=True)
        assert new_ver == 1
        a_after, _ = solve_cumulative_anchor_scale(engine, engine.model.encoder.weight.detach(), d_prop)
        assert a_after == pytest.approx(0.05 / 0.25, abs=1e-5)
    finally:
        archive.close()


def test_seed_initial_anchors_and_corroborated_review(tmp_path):
    engine, archive = joint_relation_body(tmp_path, revision=4)
    try:
        # Take two real steps so occupied valid training slots exist in engine.model.memory.
        engine.step(torch.randn(engine.model.encoder.out_features, 4))
        engine.step(torch.randn(engine.model.encoder.out_features, 4))

        cfg = {}
        st = configure_esm(engine, cfg, drift_budget=1e-4, post_step=True, anchor_capacity=4, seed_anchors=True)
        assert len(st['anchors']) > 0
        assert st['seeded_anchor_count'] == len(st['anchors'])
        assert all(a['bound_source'] == 'engineering_initial_0.25_norm' for a in st['anchors'])
        assert cfg['encoder_subspace_metric']['seeded_anchor_count'] == len(st['anchors'])

        # Seeded anchors actively bound large encoder steps (a_star < 1.0).
        e_before = engine.model.encoder.weight.detach().clone()
        big_step = torch.randn_like(e_before) * 5.0
        a_star, _ = solve_cumulative_anchor_scale(engine, e_before, big_step)
        assert a_star < 1.0

        # Register an unknown-linked anchor, verify single surprise ONLY flags pending_review without resetting z0.
        x_u = torch.zeros(engine.model.encoder.in_features)
        x_u[1] = 1.0
        entry = register_anchor(engine, x_u, bound=0.05, episode_id='episode:99', unknown_id='unknown:99')
        orig_z0 = list(entry['z0'])
        with torch.no_grad():
            engine.model.encoder.weight[:, 1] += 0.04
        assert revise_anchors_for_unknown(engine, 'unknown:99', force=False) == 0

        fb_surprise = settle_attributed_encoder_feedback(engine, dict(
            metal_g=-0.02,
            shared_unknown=dict(identity='unknown:99', revision=dict(committed=False, progress=dict(contradiction_detected=True))),
        ))
        assert fb_surprise['anchor_event']['kind'] == 'review_flagged'
        assert has_pending_review(engine, 'unknown:99') is True
        assert entry['z0'] == orig_z0
        assert st['anchor_version'] == 0

        # Subsequent corroborated committed episode (metal_g > 0, no contradiction) triggers re-anchoring.
        fb_corroborated = settle_attributed_encoder_feedback(engine, dict(
            metal_g=0.015,
            episode_slot=0,
            shared_unknown=dict(identity='unknown:99', revision=dict(committed=True, episode_id=100, progress=dict(contradiction_detected=False))),
        ))
        assert fb_corroborated['anchor_event']['kind'] == 'corroborated_revision'
        assert has_pending_review(engine, 'unknown:99') is False
        assert st['anchor_version'] == 1
        assert entry['z0'] != orig_z0
        assert esm_diagnostics(engine)['anchor_count'] == len(st['anchors'])

        # Verify restore metadata unpacking compatibility (both direct **kwargs & configure_components).
        from scripts.ib_local.run_causal_water_reply import configure_components
        configure_esm(engine, **{k: v for k, v in cfg['encoder_subspace_metric'].items() if k != 'schema'})
        configure_components(engine, {'encoder_subspace_metric': cfg['encoder_subspace_metric']})
    finally:
        archive.close()


def test_attributed_encoder_feedback_updates_only_encoder_and_ignores_metal_g(tmp_path):
    engine, archive = joint_relation_body(tmp_path, revision=4)
    try:
        configure_causal_use(engine, 'C2')
        configure_question_chain(engine)
        cfg = {}
        configure_opt_policy(engine, cfg, 'cgb_cpd', 1)
        # 1. Default group_budget_mode='observe' keeps ALL group budgets strictly at 1.0 even on positive signals.
        ensure_plasticity_state(engine, cfg)
        assert cfg['plasticity_contract']['group_budget_mode'] == 'observe'
        engine.plasticity_contract_state['pending_encoder_change'] = dict(
            change_id=1, unknown_id='unknown:1', unknown_version=1, anchor_version=0,
            disp_rms=1e-3, g_dot_delta=-1e-4, baseline_mse=0.5, settled=False,
        )
        fb_obs = settle_attributed_encoder_feedback(engine, dict(
            metal_g=0.5,
            self_evolution=dict(self_cons_samples=4, self_cons_fixed_pre=0.40, self_cons_fixed_post=0.35, self_cons_norm_g=0.02),
            shared_unknown=dict(identity='unknown:1'),
        ))
        assert fb_obs['settled'] is True and fb_obs['applied'] is False and fb_obs['mode'] == 'observe'
        assert fb_obs['source'] == 'self_cons_fixed_gain'
        assert all(v == 1.0 for v in current_group_budgets(engine).values())

        # 2. Switch opt-in group_budget_mode='apply': global `metal_g` and mismatched `unknown_id` are ignored!
        ensure_plasticity_state(engine, cfg, group_budget_mode='apply')
        engine.plasticity_contract_state['pending_encoder_change'] = dict(
            change_id=2, unknown_id='unknown:1', unknown_version=1, anchor_version=0,
            disp_rms=1e-3, g_dot_delta=-1e-4, baseline_mse=0.5, settled=False,
        )
        fb_unattr = settle_attributed_encoder_feedback(engine, dict(metal_g=0.9, shared_unknown=dict(identity='unknown:1')))
        assert fb_unattr['settled'] is False
        assert all(v == 1.0 for v in current_group_budgets(engine).values())

        fb_mismatch = settle_attributed_encoder_feedback(engine, dict(
            metal_g=0.0,
            causal_use=dict(finite_U=dict(fresh_use=dict(score=0.1, mse=0.2))),
            shared_unknown=dict(identity='unknown:999'),
        ))
        assert fb_mismatch['settled'] is False and fb_mismatch['reason'] == 'unattributed_unknown_mismatch'
        assert all(v == 1.0 for v in current_group_budgets(engine).values())

        # Fixed-target self_cons_fixed_gain settles once per change_id and moves ONLY `'encoder'`.
        fb_attr = settle_attributed_encoder_feedback(engine, dict(
            metal_g=0.0,
            self_evolution=dict(self_cons_samples=4, self_cons_fixed_pre=0.40, self_cons_fixed_post=0.35, self_cons_norm_g=0.02),
            shared_unknown=dict(identity='unknown:1'),
        ))
        assert fb_attr['settled'] is True and fb_attr['applied'] is True
        budgets = current_group_budgets(engine)
        assert budgets['encoder'] > 1.0
        for g in ('backbone', 'language_ports', 'causal_inquiry', 'other'):
            assert budgets[g] == 1.0
        assert engine.optimizer.get_param_budget(engine.model.encoder.weight) == pytest.approx(budgets['encoder'])
    finally:
        archive.close()


def test_cgb_cpd_checkpoint_migrates_and_restores_identically(tmp_path):
    torch.set_num_threads(1)
    engine, archive = joint_relation_body(tmp_path / 'live', revision=4)
    engine.autonomous_event_clock = 0
    other_archive = None
    try:
        # 1. Start on BudgetedAdamW and take one step.
        from information_boltzmann.budgeted_adamw import attach_budgeted_adamw
        attach_budgeted_adamw(engine.optimizer, allocation=True, cooling=True, fused=False, wiener_gate=True)
        configure_causal_use(engine, 'C2')
        configure_question_chain(engine)
        cfg = dict(
            shared_unknowns=dict(schema=1),
            question_evidence_chain=dict(schema=1, rel_threshold=0.45, rho2_threshold=0.05),
        )
        engine.step(torch.randn(engine.model.encoder.out_features, 4))

        # 2. Migrate cleanly onto CGB-CPD + ESM + Contract without resetting history.
        configure_opt_policy(engine, cfg, 'cgb_cpd', 1)
        configure_esm(engine, cfg, drift_budget=1e-4, post_step=True)
        ensure_plasticity_state(engine, cfg)
        diag_before = opt_diagnostics(engine)
        assert diag_before['kind'] == 'cgb_cpd'

        engine.step(torch.randn(engine.model.encoder.out_features, 4))
        save_checkpoint(engine, tmp_path / 'saved', 2, cfg)
        with gzip.open(tmp_path / 'saved/last.pt.gz', 'rb') as stream:
            saved = torch.load(stream, map_location='cpu', weights_only=False)

        expected = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        expected_model = copy.deepcopy(engine.model.state_dict())
        expected_opt = copy.deepcopy(engine.optimizer.state_dict())

        # 3. Restore fresh engine with exact same schema order and replay next transition.
        other = complete_interface_engine()
        other.autonomous_event_clock = 0
        configure_generative_cycle(other)
        other.model.relation_basis = SharedRelationBasis(other.model.encoder.out_features)
        other.optimizer.add_param_group(dict(params=list(other.model.relation_basis.parameters()), lr=3e-4))
        other.params = [p for p in other.model.parameters() if p.requires_grad]
        other.groups = (*other.groups[:2], [p for n, p in other.model.named_parameters() if not n.startswith('body.')])
        other.model.causal_relations.register_buffer(
            'support_episode_ids', torch.zeros_like(other.model.causal_relations.slots)
        )
        other.joint_relation_update_schema = other.model.joint_relation_update_schema = 1
        other.joint_relation_update_revision = other.model.joint_relation_update_revision = 4
        configure_causal_use(other, 'C2')
        configure_question_chain(other, initialize=False)
        configure_esm(other, drift_budget=1e-4, post_step=True)
        ensure_plasticity_state(other)
        restore_checkpoint(other, saved)
        configure_causal_use(other, 'C2')
        other_archive = attach_archive(
            other,
            tmp_path / 'other',
            manifest=saved['config']['causal_archive'],
            relation_capacity=archive.budgets['relations'],
        )
        configure_shared_unknowns(other)
        configure_joint_relation_update(other, revision=4)

        assert isinstance(other.optimizer, ClosedLoopPlasticityAdamW)
        actual = other.step(torch.randn(other.model.encoder.out_features, 4))
        for k in ('choice', 'utterance_hex', 'metal_g', 'shared_unknown'):
            assert actual[k] == expected[k], k
        # Observe-only budget experiments no longer run in the native update.
        assert 'optimizer_plasticity' not in actual and 'optimizer_plasticity' not in expected
        assert_same_saved_values(expected_model, other.model.state_dict())
        assert_same_saved_values(expected_opt, other.optimizer.state_dict())
    finally:
        archive.close()
        if other_archive is not None:
            other_archive.close()
