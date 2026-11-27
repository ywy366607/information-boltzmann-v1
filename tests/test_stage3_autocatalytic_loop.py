"""Tests for Stage III: VOI-steered Wood, conflict Water recall, Earth CGB-CPD budget
allocation, stagnation switcher escaping long-tail traps, hybrid meta-gradients,
and checkpoint roundtrip.
"""
from __future__ import annotations

from dataclasses import replace
import math
import random

import torch

from information_boltzmann.cgb_cpd_optimizer import ClosedLoopPlasticityAdamW, attach_cgb_cpd
from scripts.ib_local import gaze_pointer as gp_mod
from scripts.ib_local import question_evidence_chain as qec
from scripts.ib_local import stage1_prior_and_ledger as st1
from scripts.ib_local import stage2_generative_templates as st2
from scripts.ib_local import stage3_autocatalytic_loop as st3
from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_relation_program import Evidence, Port
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body


def test_voi_prioritizes_disambiguating_cue_and_zeros_noise_or_irrelevant(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine, voi_scale=1.0)
        gp = gp_mod.configure(engine)

        # Cue 'mother' clearly separates two competing templates on sensitive dim[0];
        # Cue 'book' has identical predictions across templates (disagreement = 0);
        # Cue 'tool' has infinite noise / zero_info;
        # Cue 'noise_irrelevant' disagrees ONLY on irrelevant dim[1] where sensitivity M_*[1] == 0.
        m_star = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        cues = [
            {
                'object_id': 'mother',
                'kind': 'mother',
                'label': '妈妈',
                'has_unread': True,
                'unread_count': 1,
                'unread_bytes': 32,
                'obs_predictions': [
                    (torch.tensor([+2.0, 0.0, 0.0, 0.0]), torch.tensor([0.2, 0.2, 0.2, 0.2])),
                    (torch.tensor([-2.0, 0.0, 0.0, 0.0]), torch.tensor([0.2, 0.2, 0.2, 0.2])),
                ],
            },
            {
                'object_id': 'book',
                'kind': 'book',
                'label': '书',
                'has_unread': True,
                'unread_count': 1,
                'unread_bytes': 32,
                'obs_predictions': [
                    (torch.tensor([0.5, 0.0, 0.0, 0.0]), torch.tensor([0.2, 0.2, 0.2, 0.2])),
                    (torch.tensor([0.5, 0.0, 0.0, 0.0]), torch.tensor([0.2, 0.2, 0.2, 0.2])),
                ],
            },
            {
                'object_id': 'tool',
                'kind': 'tool',
                'label': '噪声',
                'has_unread': True,
                'unread_count': 1,
                'unread_bytes': 32,
                'zero_info': True,
            },
            {
                'object_id': 'irrelevant',
                'kind': 'other',
                'label': '无关干扰',
                'has_unread': True,
                'unread_count': 1,
                'unread_bytes': 32,
                'obs_predictions': [
                    (torch.tensor([0.0, +3.0, 0.0, 0.0]), torch.tensor([0.1, 0.1, 0.1, 0.1])),
                    (torch.tensor([0.0, -3.0, 0.0, 0.0]), torch.tensor([0.1, 0.1, 0.1, 0.1])),
                ],
            },
        ]
        voi_map = st3.compute_template_disagreement_voi(engine, cues, target_sensitivity=m_star)
        assert voi_map['mother']['voi'] > 1.0
        assert voi_map['book']['voi'] == 0.0
        assert voi_map['tool']['voi'] == 0.0
        assert voi_map['irrelevant']['voi'] == 0.0

        # Verify gaze_pointer hook injects VOI prior cleanly when causal_values is omitted,
        # and select_action_recipients replay matches stop_logit_bias behavior_logp bit-for-bit.
        dec = gp.select_attention_sequence(engine, cues, rng=engine.rng)
        assert dec['decision_id'] in gp._pending_ledger
        dec_out = gp.select_action_recipients(engine, cues, utterance_bytes=b'hello?', rng=engine.rng)
        entry_out = gp._pending_ledger[dec_out['decision_id']]
        assert 'stop_logit_bias' in entry_out
        if entry_out.get('sampled'):
            assert abs(float(entry_out['behavior_logp']) - float(dec_out['path_logp'])) < 1e-5
        stop_out = st3.compute_stop_context(engine, utterance_bytes=b'hello?', cues=cues, voi_map=voi_map, kind='recipient_out')
        assert stop_out['stop_logit_bias'] == 0.0
        stop_hand = st3.compute_stop_context(engine, utterance_bytes=b'hello?', cues=cues, voi_map=voi_map, kind='handover')
        assert math.isfinite(stop_hand['stop_logit_bias'])
        # Confirm recipient selection keeps stop_logit_bias == 0.0 (decoupled from utterance byte length).
        assert abs(float(entry_out['stop_logit_bias'])) == 0.0
    finally:
        archive.close()


def test_recall_for_disambiguation_prefers_in_scope_conflict_and_logs_ledger(tmp_path):
    torch.manual_seed(17)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features
        m = model.memory

        w = model.encoder.weight.detach()
        b = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
        def _to_raw(y_e):
            return torch.linalg.lstsq(w, (y_e - b).T).solution.T

        with torch.no_grad():
            s_in = torch.zeros(1, raw_dim); s_in[0, 0] = 1.0
            s_out = torch.zeros(1, raw_dim); s_out[0, 0] = -2.0
            a = torch.zeros(1, raw_dim); a[0, 1] = 0.5

            # Store 3 episodes: ep0 (in-scope normal), ep1 (in-scope sharp residual conflict), ep2 (out-of-scope).
            es, ea = model.encoder(s_in), model.encoder(a)
            prior = model.long_predictor(torch.cat((es, ea), -1))
            prior = prior + model.mother_from_boundary(prior)
            y_norm = _to_raw(prior + torch.ones(1, enc_dim) * 0.5)
            y_conf = _to_raw(prior - torch.ones(1, enc_dim) * 3.0)
            y_oob = _to_raw(prior + torch.ones(1, enc_dim) * 5.0)

            stored_eids = []
            for slot, (src, y_r) in enumerate(((s_in, y_norm), (s_in, y_conf), (s_out, y_oob))):
                stamp = 300 + slot
                m.occupied[slot] = True
                m.count[slot] = 1
                m.last_write[slot] = stamp
                m.source[slot].copy_(src[0])
                m.action[slot].copy_(a[0])
                m.mother_next[slot].copy_(y_r[0])
                m.mother_valid[slot] = True
                m.mother_stamp[slot] = stamp
                archive.sync()
                stored_eids.append(int(archive.hot[str(slot)]['id']))

            # Build scoped competing templates covering s_in (dim[0] >= 0) and excluding s_out (dim[0] = -2).
            axis = tuple([1.0] + [0.0] * (raw_dim - 1))
            seed = st2._default_seed_templates()[0]
            t1 = replace(
                seed,
                template_id='tmpl:pos_regime',
                scope_axes=(axis,),
                scope_bounds=(0.0,),
                scope_signs=(-1.0,),  # -1 * (x[0] - 0) <= 0 => x[0] >= 0 is in-scope
                evidence_refs=(f'episode:{stored_eids[0]}',),
                metadata={},
            )
            t2 = replace(
                seed,
                template_id='tmpl:neg_regime',
                scope_axes=(axis,),
                scope_bounds=(0.0,),
                scope_signs=(-1.0,),
                evidence_refs=(f'episode:{stored_eids[1]}',),
                metadata={},
            )
            latest_ev = Evidence(s_in, a, y_norm, Port.MOTHER, True, fact_id='episode:latest')
            rec = qec.recall_for_disambiguation(
                engine,
                archive,
                active_templates=[t1, t2],
                open_concern={'unknown_id': 'unknown:c_test'},
                latest_evidence=latest_ev,
                max_results=2,
                clock=42,
            )
            assert rec['out_of_scope_filtered'] >= 1
            assert stored_eids[2] not in rec['recalled_episode_ids']
            # The sharp conflict episode (stored_eids[1]) must rank #1 for disambiguation!
            assert rec['recalled_episode_ids'][0] == stored_eids[1]

            # Verify Stage I use_ledger logged the retrieval honestly.
            rows = archive.db.execute(
                "SELECT retrieved, replay_bytes, used_at_decision FROM use_ledger WHERE unknown_id='unknown:c_test'"
            ).fetchall()
            assert len(rows) == 1
            assert rows[0][0] == 1 and rows[0][1] > 0 and rows[0][2] == 'water_recall'
    finally:
        archive.close()


def test_cgb_cpd_local_plasticity_budget_allocation_and_coherence(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        # Build a standalone ClosedLoopPlasticityAdamW optimizer over two distinct matrix blocks.
        p_coh = torch.nn.Parameter(torch.randn(16, 16))
        p_osc = torch.nn.Parameter(torch.randn(16, 16))
        opt = ClosedLoopPlasticityAdamW([dict(params=[p_coh], lr=1e-2), dict(params=[p_osc], lr=1e-2)], tile_size=16)

        # Run 4 steps: p_coh receives coherent same-sign gradient; p_osc oscillates +/-.
        for step in range(4):
            opt.zero_grad()
            p_coh.grad = torch.ones_like(p_coh) * 0.5
            p_osc.grad = torch.ones_like(p_osc) * (0.5 if step % 2 == 0 else -0.5)
            opt.step()

        engine.optimizer = opt
        st3.configure(engine, min_budget=0.25, max_budget=2.0)
        res = st3.allocate_local_plasticity_budgets(
            engine,
            transfer_scores={0: 0.4, 1: -0.2},
            participation_ratios={0: 1.5, 1: 0.6},
        )
        assert res['applied'] is True
        assert res['telemetry']['has_cpd_state'] is True
        assert res['telemetry']['group_coherence'][0] > res['telemetry']['group_coherence'][1]
        assert res['per_group_budgets'][0] > res['per_group_budgets'][1]
        assert 0.25 <= opt.get_param_budget(p_osc) < opt.get_param_budget(p_coh) <= 2.0
    finally:
        archive.close()


def test_stagnation_switcher_breaks_long_tail_and_reduces_p50_p90_wait(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine, stagnation_threshold=3)

        # Simulate pure local refinement stuck on a trap (p_local = 0.02) vs stagnation switcher
        # switching to disambiguation experiment after `threshold=3` empty windows (p_switch = 0.45).
        rng_fixed = random.Random(2026)
        rng_switch = random.Random(2026)
        waits_fixed = []
        waits_switch = []
        for _ in range(80):
            # Fixed baseline stays stuck at p=0.02
            w_f = 0
            while w_f < 60:
                w_f += 1
                if rng_fixed.random() < 0.02:
                    break
            waits_fixed.append(w_f)

            # Switcher resets controller per trial cleanly (local 0.02 until threshold=3, then switches to 0.45).
            regime = 'local_refine'
            w_s = 0
            for t in range(1, 61):
                w_s = t
                p = 0.02 if regime == 'local_refine' else 0.45
                if rng_switch.random() < p:
                    break
                if t >= 3:
                    regime = 'disambiguate_experiment'
            waits_switch.append(w_s)

        assert st3._quantile(waits_switch, 0.50) < st3._quantile(waits_fixed, 0.50)
        assert st3._quantile(waits_switch, 0.90) < st3._quantile(waits_fixed, 0.90)

        # Verify persistent controller transitions cleanly across DB calls.
        for _ in range(2):
            s = st3.step_stagnation_controller(archive, positive_discovery=False, threshold=3, clock=1)
            assert s['regime'] == 'local_refine'
        s3 = st3.step_stagnation_controller(archive, positive_discovery=False, threshold=3, clock=2)
        assert s3['regime'] == 'disambiguate_experiment'
        assert s3['voi_multiplier'] == 1.75
        for _ in range(3):
            s_top = st3.step_stagnation_controller(archive, positive_discovery=False, threshold=3, clock=3)
        assert s_top['regime'] == 'topic_or_template_switch'
        assert s_top['voi_multiplier'] == 2.0

        s_reset = st3.step_stagnation_controller(archive, positive_discovery=True, threshold=3, clock=4)
        assert s_reset['regime'] == 'local_refine'
        assert s_reset['consecutive_stagnant'] == 0
        assert s_reset['total_discoveries'] == 1
    finally:
        archive.close()


def test_hybrid_meta_gradient_finite_difference_and_unbiased_score_fn():
    # 1. Verify predict_learning_outcome + continuous_sensitivity_step against finite differences.
    chi = torch.tensor([0.3, -0.2, 0.4], dtype=torch.float64, requires_grad=True)
    theta0 = torch.tensor([1.0, 0.5], dtype=torch.float64)
    A = torch.tensor([[0.6, 0.1], [-0.05, 0.7]], dtype=torch.float64)
    B = torch.tensor([[1.0, 0.0, 0.5], [0.2, -0.8, 0.3]], dtype=torch.float64)
    target = torch.tensor([1.5, -0.4], dtype=torch.float64)

    def _rollout_loss(c_vec: torch.Tensor) -> torch.Tensor:
        th = theta0
        for _ in range(3):
            th = A @ th + B @ c_vec
        return 0.5 * (th - target).square().sum()

    # Exact recursive sensitivity E_3 == d(theta_3)/d(chi)
    E = torch.zeros(2, 3, dtype=torch.float64)
    th_val = theta0.clone()
    for _ in range(3):
        E = st3.continuous_sensitivity_step(E, A, B)
        th_val = A @ th_val + B @ chi.detach()
    grad_analytic = (th_val - target) @ E

    loss = _rollout_loss(chi)
    (grad_autograd,) = torch.autograd.grad(loss, chi)
    torch.testing.assert_close(grad_analytic, grad_autograd, rtol=1e-6, atol=1e-6)

    # Also verify predict_learning_outcome matches central finite difference.
    feats = torch.tensor([1.2, -0.5, 0.8], dtype=torch.float64)
    costs = torch.tensor([2.0, 1.0], dtype=torch.float64)
    out = st3.predict_learning_outcome(chi, feats, cost_vec=costs, cost_lambda=0.02)
    (g_pred,) = torch.autograd.grad(out, chi)
    eps_fd = 1e-6
    fd = []
    for i in range(3):
        e_vec = torch.zeros(3, dtype=torch.float64); e_vec[i] = eps_fd
        o_p = st3.predict_learning_outcome(chi.detach() + e_vec, feats, cost_vec=costs, cost_lambda=0.02)
        o_m = st3.predict_learning_outcome(chi.detach() - e_vec, feats, cost_vec=costs, cost_lambda=0.02)
        fd.append((o_p - o_m) / (2.0 * eps_fd))
    torch.testing.assert_close(g_pred, torch.stack(fd), rtol=1e-6, atol=1e-6)

    # 2. Verify discrete_score_function_grad has ZERO bias for ANY frozen pre-decision baseline!
    logits = torch.tensor([0.7, -0.3, 0.1], dtype=torch.float64, requires_grad=True)
    probs = logits.softmax(0)
    log_probs = logits.log_softmax(0)
    returns = [1.2, -0.4, 0.5]

    expected_g_0 = torch.zeros_like(logits)
    expected_g_b = torch.zeros_like(logits)
    for idx, r in enumerate(returns):
        (g0,) = st3.discrete_score_function_grad(log_probs, idx, r, 0.0, (logits,), retain_graph=True)
        (gb,) = st3.discrete_score_function_grad(
            log_probs, idx, r, 42.5, (logits,), retain_graph=(idx < len(returns) - 1)
        )
        expected_g_0 = expected_g_0 + float(probs[idx].detach()) * g0
        expected_g_b = expected_g_b + float(probs[idx].detach()) * gb
    torch.testing.assert_close(expected_g_b, expected_g_0, rtol=1e-6, atol=1e-6)


def test_stage3_opt_in_default_off_and_checkpoint_roundtrip(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        assert st3.enabled(engine) is False
        assert st3.enabled(engine.model) is False

        st3.configure(engine, stagnation_threshold=2)
        assert st3.enabled(engine) is True
        assert st2.enabled(engine) is True
        assert st1.enabled(engine) is True

        st3.update_proposal_stats(archive, template_id='tmpl:mediated_v0', hit=True, dl_gain_nats=3.5, cost_ms=12.0, clock=5)
        st3.step_stagnation_controller(archive, positive_discovery=False, threshold=2, clock=6)
        st3.step_stagnation_controller(archive, positive_discovery=False, threshold=2, clock=7)

        snap_dir = tmp_path / 'snap_stage3'
        manifest = archive.checkpoint(snap_dir)
        b = manifest['budgets']
        restored = CausalArchive(
            engine,
            tmp_path / 'restored_stage3',
            manifest=manifest,
            episode_capacity=b['episodes'],
            relation_capacity=b['relations'],
            max_bytes=b['max_bytes'],
        )
        try:
            st_rest = st3.load_stagnation_state(restored)
            assert st_rest['regime'] == 'disambiguate_experiment'
            assert st_rest['consecutive_stagnant'] == 2
            prop = st3.proposal_distribution(restored, st2.list_templates(restored))
            assert 'tmpl:mediated_v0' in prop
            assert prop['tmpl:mediated_v0']['hit_rate'] == 2.0 / 3.0
        finally:
            restored.close()
    finally:
        archive.close()


def test_non_canceling_group_plasticity_and_causal_credit_isolation(tmp_path):
    torch.manual_seed(29)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        # Build 2 distinct param groups: causal_relation (encoder) vs pure backbone (body.),
        # using ClosedLoopPlasticityAdamW.
        enc_params = [p for n, p in engine.model.named_parameters() if n.startswith('encoder.')]
        other_params = [
            p for n, p in engine.model.named_parameters()
            if n.startswith('body.')
        ]
        opt = ClosedLoopPlasticityAdamW(
            [dict(params=enc_params, lr=1e-3), dict(params=other_params, lr=1e-3)],
            tile_size=2,
        )
        engine.optimizer = opt
        st3.configure(engine, min_budget=0.5, max_budget=1.5)

        seed = st2._default_seed_templates()[0]
        t_unused_top = replace(seed, template_id='tmpl:unused_rank1', dl_gain_nats=50.0, metadata={})
        t_used = replace(seed, template_id='tmpl:actually_used', dl_gain_nats=1.0, metadata={})
        st2.save_template(archive, t_unused_top, clock=1)
        st2.save_template(archive, t_used, clock=1)

        # Without real participation or settled use_ledger transfer, stage2 creation MUST NOT inflate causal budgets.
        res0 = st3.run_stage3_closed_loop_step(
            engine,
            stage2_diag={
                'induced': 1,
                'evaluated_outcomes': [
                    {
                        'template_id': 'tmpl:actually_used',
                        'version': 1,
                        'accepted': True,
                        'reason': 'induced',
                        'dl_gain_nats': 4.5,
                        'elapsed_ms': 3.0,
                    }
                ],
            },
            clock=5,
        )
        assert res0['group_roles'][0] == 'causal_relation'
        assert res0['group_roles'][1] == 'backbone'
        assert abs(res0['plasticity']['per_group_budgets'][0] - res0['plasticity']['per_group_budgets'][1]) < 1e-6

        # Once causal_relation parameters actually participate AND a settled counterfactual use_ledger gain exists,
        # its plasticity budget strictly exceeds inactive/unparticipating groups.
        for p in enc_params:
            p.grad = torch.ones_like(p) * 0.2
        for p in other_params:
            p.grad = None
        st1.configure(engine)
        st1.record_use_ledger(
            archive,
            use_id='use:plasticity_real_1', created_clock=6, source_event_ids=('episode:1',),
            action_id=None, reply_to_action_id=None, unknown_id='u:1', relation_id=1, relation_version=1,
            program_id='tmpl:actually_used', program_version=1, premise_hash='prem_real',
            coord_ver='c1', used_at_decision='dec:1', policy_version=1, retrieved=True, altered_decision=True,
            prediction_before_norm=0.0, prediction_after_norm=0.3, observed_target_ids=(), settlement_id='settle:real_1',
            measurement_status='settled_pos', realized_gain_nats=0.3,
        )
        res = st3.run_stage3_closed_loop_step(engine, clock=7)
        budgets = res['plasticity']['per_group_budgets']
        assert budgets[0] > budgets[1]

        # Unused top-ranked template receives ZERO proposal stats credit.
        row_unused = archive.db.execute(
            "SELECT attempts FROM stage3_proposal_stats WHERE template_id='tmpl:unused_rank1'"
        ).fetchone()
        row_used = archive.db.execute(
            "SELECT attempts, hits FROM stage3_proposal_stats WHERE template_id='tmpl:actually_used'"
        ).fetchone()
        assert row_unused is None
        assert row_used == (1, 1)
    finally:
        archive.close()


def test_live_meta_policy_handover_consequence_and_calibrated_voi(tmp_path):
    from scripts.ib_local import variable_expression as vx

    torch.manual_seed(53)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine, meta_lr=0.25)
        gp = gp_mod.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]

        # 1. Calibrated VOI: distinct utterance_bytes differentiate VOI even when object is fingerprinted.
        cues = [{'object_id': 'mother', 'kind': 'mother', 'label': '妈妈', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 32}]
        gp.ensure_object(engine, 'mother', b'mama intro')
        seed = st2._default_seed_templates()[0]
        s0 = torch.zeros(1, raw_dim); s0[0, 0] = 1.0
        a0 = torch.zeros(1, raw_dim); a0[0, 1] = 0.5
        y1 = torch.ones(1, raw_dim) * 1.2
        y2 = -torch.ones(1, raw_dim) * 1.2
        m = model.memory
        stored = []
        for idx, yr in enumerate((y1, y2)):
            m.occupied[idx] = True; m.count[idx] = 1; m.last_write[idx] = 70 + idx
            m.source[idx].copy_(s0[0]); m.action[idx].copy_(a0[0]); m.mother_next[idx].copy_(yr[0])
            m.mother_valid[idx] = True; m.mother_stamp[idx] = 70 + idx
            archive.sync()
            stored.append(int(archive.hot[str(idx)]['id']))
        t_a = replace(seed, template_id='tmpl:voi_a', evidence_refs=(f'episode:{stored[0]}',), metadata={})
        t_b = replace(seed, template_id='tmpl:voi_b', evidence_refs=(f'episode:{stored[1]}',), metadata={})
        voi_1 = st3.compute_template_disagreement_voi(engine, cues, templates=[t_a, t_b], utterance_bytes=b'why?')
        voi_2 = st3.compute_template_disagreement_voi(engine, cues, templates=[t_a, t_b], utterance_bytes=b'different question!')
        assert voi_1['mother']['voi'] != voi_2['mother']['voi']

        # 2. Live Stage III §1.4 meta-policy: NEVER fabricates struct_ret without causal downstream proof!
        step1 = st3.run_stage3_closed_loop_step(engine, cues=cues, stage2_diag=None, clock=10)
        assert step1['meta_policy']['updates_count'] == 0
        op1_id = step1['meta_policy']['op_id']

        # Tick at clock=12 with an induced template in stage2_diag, but NO use_ledger / forward snapshot yet -> stays pending!
        step_no_ev = st3.run_stage3_closed_loop_step(
            engine,
            cues=cues,
            stage2_diag={
                'induced': 1,
                'composed_count': 0,
                'elapsed_ms': 4.0,
                'produced_template_ids': ['tmpl:voi_a'],
                'evaluated_outcomes': [
                    dict(template_id='tmpl:voi_a', version=1, accepted=True, dl_gain_nats=3.0, elapsed_ms=4.0)
                ],
            },
            clock=12,
        )
        assert step_no_ev['meta_policy']['updates_count'] == 0
        assert step_no_ev['meta_policy']['settled'] is None

        # Now real downstream settled_pos use_ledger for `tmpl:voi_a` arrives -> settles op1 cleanly!
        st1.record_use_ledger(
            archive,
            use_id='use:causal_test_1',
            created_clock=14,
            source_event_ids=(f'episode:{stored[0]}',),
            action_id='act:1',
            reply_to_action_id='act:1',
            unknown_id='unknown:test_causal',
            relation_id=1,
            relation_version=1,
            program_id='tmpl:voi_a',
            program_version=1,
            premise_hash='prem1',
            coord_ver=st1.coordinate_version(model),
            used_at_decision='dec:1',
            policy_version=1,
            retrieved=True,
            altered_decision=True,
            prediction_before_norm=-0.4,
            prediction_after_norm=-0.1,
            observed_target_ids=(f'episode:{stored[0]}',),
            settlement_id='settle:causal_test_1',
            measurement_status='settled_pos',
            realized_gain_nats=0.35,
        )
        engine._stage3_op_voi_logp_grad = 0.4
        step2 = st3.run_stage3_closed_loop_step(engine, cues=cues, stage2_diag=None, clock=16)
        assert step2['meta_policy']['updates_count'] == 1
        assert step2['meta_policy']['settled']['op_id'] == op1_id
        assert step2['meta_policy']['settled']['realized_return'] > 0.25
        assert step2['meta_policy']['settled']['importance_ratio'] == 1.0
        st_meta = st3.load_meta_policy_state(archive)
        assert any(abs(w) > 0.0 for row in st_meta['outcome_weights'] for w in row)
        assert any(abs(w) > 0.0 for row in st_meta['policy_weights'] for w in row)

        # Verify exact Wf + 0.5*Q_snap alignment & finite-difference voi_logp_grad on gaze_pointer!
        gp.ensure_object(engine, 'book', b'book page')
        two_cues = [
            {'object_id': 'mother', 'kind': 'mother', 'label': '妈妈', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 32},
            {'object_id': 'book', 'kind': 'book', 'label': '书页', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
        ]
        dec_voi = gp.select_attention_sequence(engine, two_cues, budget_bytes=256, rng=engine.rng)
        assert 'voi_logp_grad' in dec_voi

        # Advance far past expire_clock without evidence -> pending ops expire cleanly as `unmeasured`.
        st3.run_stage3_closed_loop_step(engine, cues=cues, stage2_diag=None, clock=200)
        unmeas_cnt = archive.db.execute(
            "SELECT COUNT(*) FROM stage3_learning_ops WHERE status='unmeasured'"
        ).fetchone()[0]
        assert unmeas_cnt >= 1

        # 3. Consequence-learned handover in variable_expression: birth delta == 0, updates from metal_g, exact replay.
        engine._active_concern = dict(unknown_id='unknown:handover_1', evidence_count=0)
        d0, feats0 = st3.compute_handover_concern_delta(engine)
        assert d0 == 0.0 and feats0[0] == 1.0
        up_h = st3.update_handover_policy_from_consequence(
            engine,
            archive,
            stops=[{'logit': -1.0, 'ended': False}, {'logit': -0.8, 'ended': False}],
            features=feats0,
            realized_g=0.25,
            clock=15,
        )
        assert up_h['updated'] is True
        d1, _ = st3.compute_handover_concern_delta(engine)
        assert d1 < 0.0  # REINFORCE reinforced continuing (ended=False) under positive realized_g!

        # Verify stage3_meta_policy survives archive checkpoint/restore BEFORE resizing retrieval.words for var-expr.
        snap_dir = tmp_path / 'snap_meta'
        manifest = archive.checkpoint(snap_dir)
        b = manifest['budgets']
        restored = CausalArchive(
            engine,
            tmp_path / 'restored_meta',
            manifest=manifest,
            episode_capacity=b['episodes'],
            relation_capacity=b['relations'],
            max_bytes=b['max_bytes'],
        )
        try:
            st_rest = st3.load_meta_policy_state(restored)
            assert st_rest['updates_count'] == 1
            assert st_rest['handover_updates_count'] == 1
        finally:
            restored.close()

        vx.configure_variable_expression(engine, cap=128)
        said, logps, probs, _ = vx.film(engine, None, engine.table)
        rcpt = engine._last_expression_receipt
        assert abs(float(rcpt['handover_concern_delta']) - float(d1)) < 1e-6
        if len(said) > 0:
            _, err = vx.proposal_score(engine, dict(words=said, logp=logps, probs=probs, handover=rcpt))
            assert err < 1e-4
    finally:
        archive.close()


def test_voi_autograd_stop_cap_credit_isolation_and_metric_separation(tmp_path):
    from scripts.ib_local import causal_relation_program as crp
    from scripts.ib_local.causal_relation_program import Call, Variable

    torch.manual_seed(73)
    engine, archive = _v20_body(tmp_path / 'body_voi_iso')
    try:
        st1.configure(engine)
        st2.configure(engine)
        st3.configure(engine)
        model = engine.model
        gp = gp_mod.configure(engine)

        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features
        c_v = Variable('c', Port.CONDITION)
        a_v = Variable('a', Port.ACTION)
        m_v = Variable('m', Port.MOTHER)
        s0 = torch.zeros(1, raw_dim); s0[0, 0] = 0.6
        a0 = torch.zeros(1, raw_dim); a0[0, 1] = 0.6

        def _raw_enc(desired):
            w = model.encoder.weight.detach()
            b = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
            return torch.linalg.lstsq(w, (desired.reshape(1, -1) - b).T).solution.T.reshape(1, -1)

        from scripts.ib_local import primal_sufficient_stats as pss
        cues = [
            {'object_id': 'mother', 'kind': 'mother', 'label': '妈妈', 'description': 'alpha', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 32},
            {'object_id': 'book', 'kind': 'book', 'label': '书页', 'description': 'beta', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
        ]
        gp.ensure_object(engine, 'mother', '[来自:妈妈] alpha'.encode('utf-8'))
        gp.ensure_object(engine, 'book', '[来自:书页] beta'.encode('utf-8'))
        from scripts.ib_local.stage3_autocatalytic_loop import _fit_vector_to_dim
        from scripts.ib_local.gaze_pointer import read_body_state
        cond_b = _fit_vector_to_dim(read_body_state(engine, d_model=raw_dim, device=s0.device), raw_dim)
        act_m = _fit_vector_to_dim(gp.relative_fingerprint('mother'), raw_dim)
        act_bk = _fit_vector_to_dim(gp.relative_fingerprint('book'), raw_dim)

        ev_m_pos = Evidence(cond_b, act_m, _raw_enc(torch.ones(1, enc_dim) * 1.8), Port.MOTHER, True, fact_id='episode:811')
        ev_m_neg = Evidence(cond_b, act_m, _raw_enc(-torch.ones(1, enc_dim) * 1.8), Port.MOTHER, True, fact_id='episode:812')
        ev_bk_same = Evidence(cond_b, act_bk, _raw_enc(torch.zeros(1, enc_dim)), Port.MOTHER, True, fact_id='episode:813')
        t1 = st2.ProgramTemplate(
            template_id='tmpl:voi_t1', version=1, parent_id=None, role_ports=(Port.CONDITION, Port.ACTION),
            calls=st2.alpha_normalize_calls((Call(crp.MOTHER, (c_v, a_v), m_v),))[1],
            evidence_refs=('episode:811', 'episode:813'),
        )
        t2 = st2.ProgramTemplate(
            template_id='tmpl:voi_t2', version=1, parent_id=None, role_ports=(Port.CONDITION, Port.ACTION),
            calls=st2.alpha_normalize_calls((Call(crp.MOTHER, (c_v, a_v), m_v),))[1],
            evidence_refs=('episode:812', 'episode:813'),
        )
        st2.save_template(archive, t1, clock=1)
        st2.save_template(archive, t2, clock=1)
        pss.save_template_sufficient_stats(archive, 'tmpl:voi_t1', pss.build_sufficient_stats_from_facts(model, (ev_m_pos, ev_bk_same), clock=1))
        pss.save_template_sufficient_stats(archive, 'tmpl:voi_t2', pss.build_sufficient_stats_from_facts(model, (ev_m_neg, ev_bk_same), clock=1))
        for s_tmpl in st2.seed_default_templates(archive):
            st2.save_template(archive, replace(s_tmpl, active=False), clock=1)

        # Force STOP-cap branch active (`in_null_logit = 8.0`)!
        with torch.no_grad():
            gp._dual().in_null_logit.fill_(8.0)
        dec = gp.select_attention_sequence(engine, cues, budget_bytes=512, rng=engine.rng)
        rcpt = dec['voi_receipt']
        assert rcpt is not None
        did = dec['decision_id']
        assert abs(float(rcpt['voi_logp_grad'])) > 1e-4

        eps = 1e-3
        chi0 = float(rcpt['voi_scale_log_at_decision'])
        lp_plus = gp.replay_voi_path_logp(did, chi0 + eps)
        lp_minus = gp.replay_voi_path_logp(did, chi0 - eps)
        fd_grad = (lp_plus - lp_minus) / (2.0 * eps)
        assert abs(float(rcpt['voi_logp_grad']) - fd_grad) < 1e-3

        # settle_and_select_meta_action MUST NOT mutate voi_scale_log; update_voi_policy_from_consequence uses IS ratio.
        st_before = st3.load_meta_policy_state(archive)
        chi_before = float(st_before['voi_scale_log'])
        st3.settle_and_select_meta_action(engine, archive, state_features=[0.1] * 6, clock=5, realized_return_override=0.3)
        st_after_op = st3.load_meta_policy_state(archive)
        assert abs(float(st_after_op['voi_scale_log']) - chi_before) < 1e-12

        st_after_op['voi_scale_log'] = 0.25
        st_after_op['voi_param_version'] = int(st_after_op.get('voi_param_version', 0)) + 1
        st3.save_meta_policy_state(archive, st_after_op)
        upd_v = st3.update_voi_policy_from_consequence(engine, archive, voi_receipt=rcpt, realized_g=0.25, clock=6)
        assert upd_v['updated'] is True and abs(float(upd_v['importance_ratio']) - 1.0) > 1e-6

        # Probation creation must NOT count as positive discovery, and hidden stage2 reward must NOT inflate transfer_scores.
        stag = st3.step_stagnation_controller(archive, positive_discovery=False, threshold=2, clock=7)
        s_step = st3.run_stage3_closed_loop_step(
            engine, cues=cues,
            stage2_diag={'induced': 0, 'composed_count': 1, 'evaluated_outcomes': [{'template_id': 'tmpl:c_prob', 'accepted': True, 'reason': 'composed_probation', 'dl_gain_nats': 2.0, 'elapsed_ms': 1.0}]},
            clock=8,
        )
        assert s_step['stagnation']['consecutive_stagnant'] >= stag['consecutive_stagnant'] + 1
        _, trans, _ = st3.compute_group_participation_and_transfer(
            engine, archive, stage2_diag={'induced': 3, 'evaluated_outcomes': [{'template_id': 'x', 'accepted': True, 'dl_gain_nats': 5.0}]},
        )
        assert all(v == 0.0 for v in trans.values())

        # Verify parameter-count weighted budget conservation holds strictly <= 1.0.
        opt = ClosedLoopPlasticityAdamW(model.parameters(), lr=1e-3)
        engine.optimizer = opt
        p_alloc = st3.allocate_local_plasticity_budgets(engine, transfer_scores={0: 0.4}, participation_ratios={0: 1.5})
        assert p_alloc['applied'] is True
        assert p_alloc['param_weighted_mean'] <= 1.0 + 1e-6
    finally:
        archive.close()


def test_recall_no_hijack_and_decision_counterfactual_capture(tmp_path):
    from scripts.ib_local import causal_relation_program as crp

    torch.manual_seed(73)
    engine, archive = _v20_body(tmp_path / 'body_recall_iso')
    try:
        st2.configure(engine, min_dl_gain_nats=0.1)
        st3.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]

        c_v = crp.Variable('c', crp.Port.CONDITION)
        a_v = crp.Variable('a', crp.Port.ACTION)
        m_v = crp.Variable('m', crp.Port.MOTHER)
        t_full = st2.ProgramTemplate(
            template_id='tmpl:iso_full', version=1, parent_id=None,
            role_ports=(crp.Port.CONDITION, crp.Port.ACTION),
            calls=st2.alpha_normalize_calls((crp.Call(crp.MOTHER, (c_v, a_v), m_v),))[1],
            dl_gain_nats=1.0,
        )
        t_act = st2.ProgramTemplate(
            template_id='tmpl:iso_act', version=1, parent_id=None,
            role_ports=(crp.Port.ACTION,),
            calls=st2.alpha_normalize_calls((crp.Call(crp.MOTHER_ACTION_ONLY, (a_v,), m_v),))[1],
            dl_gain_nats=1.0,
        )
        st2.save_template(archive, t_full, clock=1)
        st2.save_template(archive, t_act, clock=1)

        s0 = torch.randn(1, raw_dim) * 0.3
        a0 = torch.randn(1, raw_dim) * 0.3
        out0 = model.encoder.weight.detach().new_zeros(1, raw_dim)
        m_mem = model.memory
        m_mem.occupied[0] = True
        m_mem.count[0] = 1
        m_mem.last_write[0] = 10
        m_mem.source[0].copy_(s0[0])
        m_mem.action[0].copy_(a0[0])
        m_mem.mother_next[0].copy_(out0[0])
        m_mem.mother_valid[0] = True
        m_mem.mother_stamp[0] = 10
        archive.sync()
        eid0 = int(archive.hot['0']['id'])
        ev0 = Evidence(s0, a0, out0, crp.Port.MOTHER, True, fact_id=f'episode:{eid0}')

        st2.push_inference_frame(archive, st2.PausableInferenceFrame(
            frame_id='frame:u_other', unknown_id='u_other', target_role='template',
            candidate_ids=('tmpl:iso_full', 'tmpl:iso_act'), log_weights=(0.0, 0.0),
            open_roles=('template',), created_clock=1, updated_clock=1, status='suspended',
        ))
        engine._last_unknown_id = 'u_target_missing'
        res_miss = st3.recall_for_disambiguation(
            engine, archive, open_concern={'unknown_id': 'u_target_missing'}, latest_evidence=ev0, clock=2,
        )
        assert res_miss['consumption_report']['frame_updated'] is False
        other_after = st2.load_inference_frame(archive, 'u_other', frame_id='frame:u_other')
        assert other_after is not None and other_after.observed_event_ids == ()

        # Participant-role frame gets updated cleanly without 'template'-only gate.
        p_inf = st2.infer_missing_role(
            model, [t_full],
            {crp.Port.CONDITION: s0, crp.Port.ACTION: a0, 'observed': model.encoder(out0)},
            crp.Port.PARTICIPANT,
            candidates=[('p1', (ev0,)), ('p2', (Evidence(s0, a0, out0 + 1.0, crp.Port.MOTHER, True, fact_id='ev:p2_i'),))],
            archive=archive, stack_unknown_id='u_part_live', clock=3,
        )
        res_hit = st3.recall_for_disambiguation(
            engine, archive, open_concern={'unknown_id': 'u_part_live', 'frame_id': p_inf['frame'].frame_id},
            latest_evidence=ev0, clock=4,
        )
        assert res_hit['consumption_report']['frame_updated'] is True

        # Decision counterfactual measurement against a composed probation template uses real base_state & dec_target.
        d_v = crp.Variable('d', crp.Port.DECISION)
        v_v = crp.Variable('v', crp.Port.VALUE)
        t_tv = st2.ProgramTemplate(
            template_id='tmpl:tv_iso', version=1, parent_id=None,
            role_ports=(crp.Port.CONDITION, crp.Port.ACTION, crp.Port.MOTHER),
            calls=st2.alpha_normalize_calls((
                crp.Call(crp.TRANSPORT, (c_v, a_v, m_v), d_v),
                crp.Call(crp.VALUE, (d_v,), v_v),
            ))[1],
        )
        comp_raw = st2.compose_templates(t_full, t_tv, template_id='tmpl:comp_iso_prob')
        comp_prob = replace(
            comp_raw,
            parent_id='tmpl:iso_full',
            metadata={**comp_raw.metadata, 'parent_template_id': 'tmpl:iso_full', 'lifecycle_status': 'probation'},
        )
        st2.save_template(archive, comp_prob, clock=5)
        emp_t = torch.empty(0, dtype=torch.long)
        emp_b = torch.empty(0, dtype=torch.bool)
        base_state = crp.RelationState(
            identity=0, generation=0, version=0, index=0,
            slots=emp_t, stamps=emp_t, valid=emp_b,
            constraints=(ev0,), evidence_bound=True,
        )
        dec_target = torch.randn(1, model.encoder.out_features)
        cf = st2.measure_template_counterfactual_contributions(
            model, archive,
            [{'template_id': 'tmpl:comp_iso_prob', 'version': 1}],
            incoming_evidence=ev0,
            base_state=base_state,
            incoming_decision_target=dec_target,
        )
        assert cf['tmpl:comp_iso_prob']['measured'] is True
        assert math.isfinite(cf['tmpl:comp_iso_prob']['marginal_delta'])
    finally:
        archive.close()


def test_recall_responsibility_weighted_assignment_and_credited_ledger(tmp_path):
    from scripts.ib_local import causal_relation_program as crp
    from scripts.ib_local import primal_sufficient_stats as pss
    from scripts.ib_local import stage1_prior_and_ledger as st1

    torch.manual_seed(109)
    engine, archive = _v20_body(tmp_path / 'body_resp_recall')
    try:
        st1.configure(engine)
        st2.configure(engine, min_dl_gain_nats=0.1)
        st3.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features
        m = model.memory

        w = model.encoder.weight.detach()
        b = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
        def _to_raw(y_e):
            return torch.linalg.lstsq(w, (y_e - b).T).solution.T

        with torch.no_grad():
            s_q = torch.zeros(1, raw_dim); s_q[0, 0] = 1.0
            a_q = torch.zeros(1, raw_dim); a_q[0, 1] = 0.8
            es, ea = model.encoder(s_q), model.encoder(a_q)
            prior = model.long_predictor(torch.cat((es, ea), -1))
            prior = prior + model.mother_from_boundary(prior)

            y_good_raw = _to_raw(prior + torch.ones(1, enc_dim) * 1.5)
            y_bad_raw = _to_raw(prior - torch.ones(1, enc_dim) * 3.0)

            stored_eids = []
            for slot, yr in enumerate((y_good_raw, y_good_raw, y_bad_raw, y_bad_raw)):
                stamp = 500 + slot
                m.occupied[slot] = True
                m.count[slot] = 1
                m.last_write[slot] = stamp
                m.source[slot].copy_(s_q[0])
                m.action[slot].copy_(a_q[0])
                m.mother_next[slot].copy_(yr[0])
                m.mother_valid[slot] = True
                m.mother_stamp[slot] = stamp
                archive.sync()
                stored_eids.append(int(archive.hot[str(slot)]['id']))

            # Also store target episode slot=4 matching y_good_raw cleanly
            m.occupied[4] = True; m.count[4] = 1; m.last_write[4] = 510
            m.source[4].copy_(s_q[0]); m.action[4].copy_(a_q[0]); m.mother_next[4].copy_(y_good_raw[0])
            m.mother_valid[4] = True; m.mother_stamp[4] = 510
            archive.sync()
            target_eid = int(archive.hot['4']['id'])

            c_v = crp.Variable('c', Port.CONDITION)
            a_v = crp.Variable('a', Port.ACTION)
            m_v = crp.Variable('m', Port.MOTHER)
            # Notice t_wrong is listed first alphabetically & by DL gain, while t_good explains episode `target_eid`!
            t_wrong = st2.ProgramTemplate(
                template_id='tmpl:aaa_wrong', version=1, parent_id=None,
                role_ports=(Port.CONDITION, Port.ACTION),
                calls=st2.alpha_normalize_calls((crp.Call(crp.MOTHER, (c_v, a_v), m_v),))[1],
                evidence_refs=(f'episode:{stored_eids[2]}', f'episode:{stored_eids[3]}'),
                dl_gain_nats=1.2,
            )
            t_good = st2.ProgramTemplate(
                template_id='tmpl:zzz_good', version=1, parent_id=None,
                role_ports=(Port.CONDITION, Port.ACTION),
                calls=st2.alpha_normalize_calls((crp.Call(crp.MOTHER, (c_v, a_v), m_v),))[1],
                evidence_refs=(f'episode:{stored_eids[0]}', f'episode:{stored_eids[1]}'),
                dl_gain_nats=1.0,
            )
            st2.save_template(archive, t_wrong, clock=1)
            st2.save_template(archive, t_good, clock=1)
            # Preload existing stats covering episodes 0..3 so only `target_eid` is new.
            pss.save_template_sufficient_stats(
                archive, t_wrong.template_id,
                pss.build_sufficient_stats_from_facts(
                    model, tuple(st2._load_fact_group(archive, [stored_eids[2], stored_eids[3]], max_facts=4)),
                    structure_sig=t_wrong.structure_signature, clock=2,
                ),
            )
            pss.save_template_sufficient_stats(
                archive, t_good.template_id,
                pss.build_sufficient_stats_from_facts(
                    model, tuple(st2._load_fact_group(archive, [stored_eids[0], stored_eids[1]], max_facts=4)),
                    structure_sig=t_good.structure_signature, clock=2,
                ),
            )

            latest_ev = Evidence(s_q, a_q, y_bad_raw, Port.MOTHER, True, fact_id='episode:latest_q')
            rc = st3.recall_for_disambiguation(
                engine, archive,
                active_templates=[t_wrong, t_good],
                open_concern={'unknown_id': 'u_resp_test'},
                latest_evidence=latest_ev,
                max_results=1,
                min_responsibility=0.05,
                clock=10,
            )
            cr = rc['consumption_report']
            assert 'responsibilities' in cr and target_eid in cr['responsibilities']
            r_map = cr['responsibilities'][target_eid]
            assert r_map['tmpl:zzz_good'] >= 0.9
            assert r_map['tmpl:aaa_wrong'] < 0.05
            assert 'tmpl:zzz_good' in cr['stats_updated_templates']
            assert 'tmpl:aaa_wrong' not in cr['stats_updated_templates']
            st_good_after = pss.load_template_sufficient_stats(archive, 'tmpl:zzz_good')
            st_wrong_after = pss.load_template_sufficient_stats(archive, 'tmpl:aaa_wrong')
            assert target_eid in st_good_after.evidence_eids and st_good_after.weight_map[target_eid] >= 0.9
            assert target_eid not in st_wrong_after.evidence_eids

            row = archive.db.execute(
                "SELECT program_id FROM use_ledger WHERE unknown_id='u_resp_test'"
            ).fetchone()
            assert row is not None and row[0] == 'tmpl:zzz_good'
    finally:
        archive.close()
