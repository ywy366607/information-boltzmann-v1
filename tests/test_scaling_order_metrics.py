"""Unit and integration tests for dimensionless scaling order parameters and Stage V metrics."""
from __future__ import annotations

import math

import torch

from scripts.ib_local import scaling_order_metrics as som
from scripts.ib_local import stage3_autocatalytic_loop as st3
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body


def test_trajectory_order_parameters_distinguish_power_law_and_autocatalytic():
    # 1. Exact power-law deceleration: y(C) = 2.0 * C^(-0.25)
    cs_pl = [100.0, 200.0, 400.0, 800.0, 1600.0]
    pts_pl = [dict(cycle=i + 1, cumulative_bytes=c, combined_16384_nll=2.0 * (c ** -0.25)) for i, c in enumerate(cs_pl)]
    res_pl = som.compute_trajectory_order_parameters(pts_pl)
    assert res_pl['status'] == 'computed'
    assert abs(res_pl['alpha'] - 0.25) < 1e-6
    assert res_pl['alpha_r2'] > 0.9999
    assert res_pl['mean_curvature_y_ddot'] > 0.0
    assert res_pl['autocatalytic_dx_dot_dx'] < 0.0
    assert res_pl['regime'] == 'decelerating_power_law'

    # 2. Downward acceleration (ddot{y} < 0, d(x_dot)/dx > 0): y drops quadratically in C
    cs_acc = [100.0, 200.0, 300.0, 400.0, 500.0]
    ys_acc = [2.0, 1.9, 1.7, 1.4, 1.0]
    pts_acc = [dict(cycle=i + 1, cumulative_bytes=c, combined_16384_nll=y) for i, (c, y) in enumerate(zip(cs_acc, ys_acc))]
    res_acc = som.compute_trajectory_order_parameters(pts_acc)
    assert res_acc['mean_curvature_y_ddot'] < 0.0
    assert res_acc['autocatalytic_dx_dot_dx'] > 0.0
    assert res_acc['regime'] == 'autocatalytic_accelerating'


def test_stage5_cost_savings_and_complexity_slope():
    # Reached vs right-censored C_eps(t, j)
    curve = [(10.0, 1.8), (25.0, 1.4), (50.0, 1.1)]
    reached = som.compute_age_slice_learning_cost(curve, threshold_eps=1.2)
    assert reached == {'cost_to_threshold': 50.0, 'censored': False, 'reason': 'reached'}

    censored = som.compute_age_slice_learning_cost(curve, threshold_eps=0.9)
    assert censored == {'cost_to_threshold': 50.0, 'censored': True, 'reason': 'threshold_not_reached'}

    violated = som.compute_age_slice_learning_cost(curve, threshold_eps=1.5, retention_ok=False)
    assert violated['censored'] is True and violated['reason'] == 'retention_violated'

    # Net amortized savings Delta C_net
    net = som.compute_net_amortized_savings([100.0, 80.0], [55.0, 45.0], discovery_cost=20.0, maintenance_cost=5.0)
    assert math.isclose(net['gross_savings'], 80.0)
    assert math.isclose(net['net_savings_delta_c'], 55.0)
    assert net['net_positive'] is True

    # Solver complexity slope k_eff: T(n) = 3 * n^1.5 => k_eff == 1.5
    ns = [4.0, 8.0, 16.0, 32.0]
    ts = [3.0 * (n ** 1.5) for n in ns]
    k_res = som.compute_complexity_slope(ns, ts)
    assert math.isclose(k_res['k_eff'], 1.5, rel_tol=1e-6)
    assert k_res['r2'] > 0.9999


def test_operator_and_structure_metrics_on_stage3_engine(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine)
        m = engine.model.memory
        raw_dim = m.source.shape[-1]
        for slot in range(4):
            m.occupied[slot] = True
            m.count[slot] = 1
            m.last_write[slot] = 10 + slot
            m.source[slot].copy_(torch.randn(raw_dim) * 0.2)
            m.action[slot].copy_(torch.randn(raw_dim) * 0.2)
            m.mother_next[slot].copy_(torch.randn(raw_dim) * 0.2)
            m.mother_valid[slot] = True
            m.mother_stamp[slot] = 10 + slot
        archive.sync()

        cues = [
            {'object_id': 'mother', 'kind': 'mother', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 32},
            {'object_id': 'book', 'kind': 'book', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 128},
        ]
        metrics = som.compute_operator_and_structure_metrics(engine, cues=cues)
        assert 'spectral_gap' in metrics
        assert 'nullspace_dim' in metrics['spectral_gap']['shared']
        assert metrics['support_frontier']['probe_count'] == 4
        assert 'oracle_upper_bound_mean_gain' in metrics['support_frontier']
        assert 'pre_outcome_positive_rate_on_support' in metrics['support_frontier']
        assert 'amortized_reuse_rate' in metrics['propagation_and_survival']
        assert '4' in metrics['propagation_and_survival']['serial_chains']
        assert math.isfinite(metrics['transfer_and_operator']['proposal_hit_rate_pn'])
        assert math.isfinite(metrics['transfer_and_operator']['voi_max'])
    finally:
        archive.close()


def test_pre_outcome_support_separates_from_oracle_and_lineage_drops_sister_branches(tmp_path):
    from dataclasses import replace
    import json
    from scripts.ib_local import stage2_generative_templates as st2
    from scripts.ib_local.causal_relation_program import Evidence, Port

    torch.manual_seed(41)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine)
        m = engine.model.memory
        raw_dim = m.source.shape[-1]
        enc_dim = engine.model.encoder.out_features

        s = torch.ones(1, raw_dim) * 0.5
        a = torch.ones(1, raw_dim) * 0.25
        with torch.no_grad():
            es = engine.model.encoder(s)
            ea = engine.model.encoder(a)
            prior = engine.model.long_predictor(torch.cat((es, ea), -1))
            prior = prior + engine.model.mother_from_boundary(prior)
            w = engine.model.encoder.weight.detach()
            b = engine.model.encoder.bias.detach() if getattr(engine.model.encoder, 'bias', None) is not None else 0.0
            def _to_raw(y_e):
                return torch.linalg.lstsq(w, (y_e - b).T).solution.T

            y_good_raw = _to_raw(prior + torch.ones(1, enc_dim) * 1.5)
            y_bad_raw = _to_raw(prior - torch.ones(1, enc_dim) * 1.5)

        # Ground bad & good episodes in archive, then save dominating wrong parent and accurate child.
        stored_eids = []
        for slot, y_r in enumerate((y_bad_raw, y_good_raw)):
            m.occupied[slot] = True
            m.count[slot] = 1
            m.last_write[slot] = 50 + slot
            m.source[slot].copy_(s[0])
            m.action[slot].copy_(a[0])
            m.mother_next[slot].copy_(y_r[0])
            m.mother_valid[slot] = True
            m.mother_stamp[slot] = 50 + slot
            archive.sync()
            stored_eids.append(int(archive.hot[str(slot)]['id']))

        seed = st2._default_seed_templates()[0]
        t_wrong = replace(seed, template_id='tmpl:induced_dominant_wrong', dl_gain_nats=20.0, evidence_refs=(f'episode:{stored_eids[0]}',), metadata={})
        t_good = replace(seed, template_id='tmpl:induced_child_good', parent_id='tmpl:induced_dominant_wrong', dl_gain_nats=0.0, evidence_refs=(f'episode:{stored_eids[1]}',), metadata={})
        st2.save_template(archive, t_wrong, clock=1)
        st2.save_template(archive, t_good, clock=2)
        # Under Law 7, prior mixture weights come from common-event prequential scores (not raw MDL).
        from scripts.ib_local import stage1_prior_and_ledger as st1
        cver = st1.coordinate_version(engine.model)
        with archive.db:
            archive.db.execute(
                'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                (t_wrong.template_id, 1, 'episode:prior_hist_1', 'mother', cver, -0.1, 3),
            )
            archive.db.execute(
                'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                (t_good.template_id, 1, 'episode:prior_hist_1', 'mother', cver, -8.0, 3),
            )

        probe = Evidence(s, a, y_good_raw, Port.MOTHER, True, fact_id='episode:probe')
        metrics = som.compute_operator_and_structure_metrics(engine, probe_facts=(probe,))
        sf = metrics['support_frontier']
        # Pre-outcome applicability puts probe in support even though wrong prior dominates weights!
        assert sf['coverage_mu'] == 1.0
        assert sf['oracle_upper_bound_mean_gain'] > sf['mean_log_score_gain']
        assert sf['pre_outcome_positive_rate_on_support'] == 0.0
        # Structural parent -> child edge gives R = 1 / 2 = 0.5
        assert math.isclose(metrics['propagation_and_survival']['reproduction_number_R'], 0.5)
    finally:
        archive.close()

    # Lineage filter keeps longest continuous root->a->b chain and drops sister branch c.
    r_root = tmp_path / 'root.json'
    r_a = tmp_path / 'a.json'
    r_b = tmp_path / 'b.json'
    r_sister = tmp_path / 'sister.json'
    r_root.write_text(json.dumps({'source': {'sha256': 's0'}, 'output': {'sha256': 's1', 'cycle': 10}, 'flux_trajectory': [{'cycle': 10, 'run_external_bytes': 100}]}), encoding='utf-8')
    r_a.write_text(json.dumps({'source': {'sha256': 's1'}, 'output': {'sha256': 's2', 'cycle': 20}, 'flux_trajectory': [{'cycle': 20, 'run_external_bytes': 100}]}), encoding='utf-8')
    r_b.write_text(json.dumps({'source': {'sha256': 's2'}, 'output': {'sha256': 's3', 'cycle': 30}, 'flux_trajectory': [{'cycle': 30, 'run_external_bytes': 100}]}), encoding='utf-8')
    r_sister.write_text(json.dumps({'source': {'sha256': 's1'}, 'output': {'sha256': 's_alt', 'cycle': 25}, 'flux_trajectory': [{'cycle': 25, 'run_external_bytes': 100}]}), encoding='utf-8')

    traj = som.collect_published_flux_trajectory([r_root, r_sister, r_a, r_b], lineage_only=True)
    assert [pt['cycle'] for pt in traj] == [10, 20, 30]


def test_compare_paired_runs_with_bilingual_and_compound_readouts(tmp_path):
    import json

    ctrl = {
        'output': {'cycle': 100},
        'restore_exact': True,
        'timing': {'life_seconds': 600.0, 'run_external_bytes': 20000, 'bytes_per_second': 33.3},
        'unified_port': {'mother_turns': 12, 'care_stage': 'reflective_inquiry'},
        'flux_trajectory': [
            {'run_external_bytes': 0, 'combined_16384_nll': 1.60, 'chinese_8192_nll': 1.80},
            {'run_external_bytes': 20000, 'combined_16384_nll': 1.56, 'chinese_8192_nll': 1.75},
        ],
        'evaluation': {
            'combined_16384_mean_nll': 1.56,
            'fresh_8192_nll': {'mean_nll': 1.58},
            'classic_8192_nll': {'mean_nll': 1.54},
            'chinese_8192_nll': {'mean_nll': 1.75},
            'fresh_64_facts': {'mean_score': -0.39, 'mean_mse': 0.15},
        },
    }
    treat = {
        'output': {'cycle': 105},
        'restore_exact': True,
        'timing': {'life_seconds': 600.0, 'run_external_bytes': 24000, 'bytes_per_second': 40.0},
        'unified_port': {'mother_turns': 14, 'care_stage': 'reflective_inquiry'},
        'flux_trajectory': [
            {'run_external_bytes': 0, 'combined_16384_nll': 1.60, 'chinese_8192_nll': 1.80},
            {'run_external_bytes': 12000, 'combined_16384_nll': 1.55, 'chinese_8192_nll': 1.73},
            {'run_external_bytes': 24000, 'combined_16384_nll': 1.52, 'chinese_8192_nll': 1.70},
        ],
        'evaluation': {
            'combined_16384_mean_nll': 1.52,
            'fresh_8192_nll': {'mean_nll': 1.54},
            'classic_8192_nll': {'mean_nll': 1.50},
            'chinese_8192_nll': {'mean_nll': 1.70},
            'fresh_64_facts': {'mean_score': -0.36, 'mean_mse': 0.14},
        },
    }
    c_p = tmp_path / 'ctrl.json'
    t_p = tmp_path / 'treat.json'
    c_p.write_text(json.dumps(ctrl), encoding='utf-8')
    t_p.write_text(json.dumps(treat), encoding='utf-8')
    out = som.compare_paired_runs(c_p, t_p)
    assert out['deltas_treat_minus_ctrl']['en_16kb_nll'] < -0.03
    assert out['deltas_treat_minus_ctrl']['cn_8kb_nll'] < -0.04
    assert out['stage5_order_parameters']['delta_c_net_en']['net_savings_delta_c'] > 0.0
