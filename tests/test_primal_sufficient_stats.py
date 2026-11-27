"""CPU-only unit tests for the O(d^3) Primal Sufficient-Statistics Engine."""
from __future__ import annotations

import math
import time

import torch

from scripts.ib_local import causal_relation_program as crp
from scripts.ib_local import generative_relations as gr
from scripts.ib_local import primal_sufficient_stats as pss
from scripts.ib_local import stage2_generative_templates as st2
from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_relation_program import Evidence, Port
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body


def test_primal_posterior_exact_equivalence_to_dual():
    torch.manual_seed(11)
    for d in (4, 16):
        d_out = 12
        for n in (8, 32, 128):
            x = torch.randn(n, d, dtype=torch.float64)
            true_w = torch.randn(d, d_out, dtype=torch.float64) * 0.5
            y = x @ true_w + torch.randn(n, d_out, dtype=torch.float64) * 0.2
            q = torch.randn(5, d, dtype=torch.float64)
            ridge = 0.15

            for use_np in (False, True):
                np_t = torch.rand(d_out, dtype=torch.float64) * 0.5 + 0.1 if use_np else None
                dual = crp.posterior(x, y, q, ridge, noise_prior=np_t)
                stats = pss.PrimalSufficientStats.from_design(x, y, coord_ver='c0')
                prim = pss.primal_posterior(stats, q, ridge, noise_prior=np_t)

                torch.testing.assert_close(prim['mean'], dual['mean'], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(prim['leverage'], dual['leverage'], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(prim['noise'], dual['noise'], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(prim['scale2'], dual['scale2'], rtol=1e-5, atol=1e-6)
                assert abs(float(prim['df']) - float(dual['df'])) < 1e-9

    # Also verify exact equivalence with tempered shared prior (w = 0.5 on 128 prior facts + 8 local facts).
    x_hot = torch.randn(8, 6, dtype=torch.float64)
    y_hot = torch.randn(8, 10, dtype=torch.float64)
    x_pri = torch.randn(128, 6, dtype=torch.float64)
    y_pri = torch.randn(128, 10, dtype=torch.float64)
    w = 0.5
    x_cat = torch.cat((x_hot, x_pri * math.sqrt(w)), dim=0)
    y_cat = torch.cat((y_hot, y_pri * math.sqrt(w)), dim=0)
    q = torch.randn(4, 6, dtype=torch.float64)
    dual_w = crp.posterior(x_cat, y_cat, q, 0.2, effective_n=8.0 + w * 128.0)

    s_hot = pss.PrimalSufficientStats.from_design(x_hot, y_hot, coord_ver='c0')
    s_pri = pss.PrimalSufficientStats.from_design(x_pri, y_pri, coord_ver='c0').scale(w)
    prim_w = pss.primal_posterior(s_hot.merge(s_pri), q, 0.2)
    torch.testing.assert_close(prim_w['mean'], dual_w['mean'], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(prim_w['scale2'], dual_w['scale2'], rtol=1e-5, atol=1e-6)
    assert abs(float(prim_w['df']) - float(dual_w['df'])) < 1e-9


def test_primal_marginal_and_partition_exact_equivalence_to_dual():
    torch.manual_seed(23)
    for n, d in ((12, 4), (24, 8)):
        d_out = 10
        x = torch.randn(n, d, dtype=torch.float64)
        y = x @ torch.randn(d, d_out, dtype=torch.float64) + 0.1 * torch.randn(n, d_out, dtype=torch.float64)
        ridge = 0.1
        order = torch.randperm(n)
        np_t = torch.rand(d_out, dtype=torch.float64) * 0.4 + 0.2

        stats = pss.PrimalSufficientStats.from_design(x, y)
        dual_m = gr.marginal(x, y, ridge, noise_prior=np_t)
        prim_m = pss.primal_marginal(stats, ridge, noise_prior=np_t)
        torch.testing.assert_close(prim_m, dual_m, rtol=1e-5, atol=1e-6)

        dual_cuts = gr.partition_evidence(x, y, order, ridge, noise_prior=np_t)
        prim_cuts = pss.primal_partition_evidence(x, y, order, ridge, noise_prior=np_t)
        torch.testing.assert_close(prim_cuts, dual_cuts, rtol=1e-5, atol=1e-6)

    # Also verify O(d^3) DL gain & transfer alignment match Stage II dual formulation.
    xa = torch.randn(16, 4, dtype=torch.float64)
    xb = torch.randn(20, 4, dtype=torch.float64)
    w_true = torch.randn(4, 8, dtype=torch.float64)
    ya = xa @ w_true + 0.05 * torch.randn(16, 8, dtype=torch.float64)
    yb = xb @ w_true + 0.05 * torch.randn(20, 8, dtype=torch.float64)
    sa = pss.PrimalSufficientStats.from_design(xa, ya)
    sb = pss.PrimalSufficientStats.from_design(xb, yb)
    dl = pss.primal_description_length_gain(sa, sb, ridge=0.1)

    xp = torch.cat((xa, xb), 0)
    yp = torch.cat((ya, yb), 0)
    prec = torch.linalg.solve(xp.T @ xp + 0.1 * torch.eye(4, dtype=torch.float64), torch.eye(4, dtype=torch.float64))
    dual_align = float(((xb @ prec @ xa.T) * (yb @ ya.T)).mean())
    assert math.isclose(dl['transfer_alignment'], dual_align, rel_tol=1e-5, abs_tol=1e-6)
    assert dl['accepted'] is True


def test_primal_constant_time_128_and_1024_scaling_and_saturation():
    torch.manual_seed(37)
    d, d_out = 4, 32
    w_true = torch.randn(d, d_out, dtype=torch.float32) * 0.7

    # 1. Scaling & speed on n = 128 and n = 1024 on CPU without memory explosion.
    x_big = torch.randn(1024, d, dtype=torch.float32)
    y_big = x_big @ w_true + 0.1 * torch.randn(1024, d_out, dtype=torch.float32)
    q = torch.randn(8, d, dtype=torch.float32)

    t0 = time.perf_counter()
    stats_1024 = pss.PrimalSufficientStats.from_design(x_big, y_big)
    post = pss.primal_posterior(stats_1024, q, ridge=0.1)
    marg = pss.primal_marginal(stats_1024, ridge=0.1)
    cuts_128 = pss.primal_partition_evidence(x_big[:128], y_big[:128], torch.arange(128), ridge=0.1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert torch.isfinite(post['mean']).all() and torch.isfinite(marg)
    assert cuts_128.shape == (125,) and torch.isfinite(cuts_128).all()
    assert elapsed_ms < 2000.0

    # 2. True asymptotic saturation: adding one redundant familiar fact has monotonically shrinking
    # marginal log-score gain as sufficient-statistic count grows 8 -> 32 -> 128 -> 512.
    x_fam = torch.tensor([[1.0, 0.5, -0.2, 0.3]], dtype=torch.float32)
    y_fam = x_fam @ w_true
    x_probe = x_fam + 0.02 * torch.randn(1, d)
    y_probe = x_probe @ w_true

    gains = []
    for n_prior in (8, 32, 128, 512):
        xp = x_fam.repeat(n_prior, 1) + 0.05 * torch.randn(n_prior, d)
        yp = xp @ w_true + 0.05 * torch.randn(n_prior, d_out)
        s_before = pss.PrimalSufficientStats.from_design(xp, yp)
        s_after = s_before.add_observations(x_fam, y_fam)
        d_b = pss.primal_posterior(s_before, x_probe, ridge=0.1)
        d_a = pss.primal_posterior(s_after, x_probe, ridge=0.1)
        gains.append(float((crp.log_score(d_a, y_probe) - crp.log_score(d_b, y_probe)).mean()))

    assert gains[0] > gains[1] > gains[2] > gains[3] > 0.0
    assert gains[3] < 0.05 * gains[0]


def test_incremental_merge_coord_freshness_and_sqlite_roundtrip(tmp_path):
    torch.manual_seed(59)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        model = engine.model
        raw_dim = int(model.memory.source.shape[-1])
        evs = []
        for idx in range(10):
            s = torch.randn(1, raw_dim) * 0.3
            a = torch.randn(1, raw_dim) * 0.3
            y = 1.1 * s - 0.2 * a
            evs.append(Evidence(s, a, y, Port.MOTHER, True, fact_id=f'episode:{idx + 1}'))

        stats_full = pss.build_sufficient_stats_from_facts(model, evs, clock=42)
        stats_left = pss.build_sufficient_stats_from_facts(model, evs[:4], clock=10)
        stats_right = pss.build_sufficient_stats_from_facts(model, evs[4:], clock=42)
        merged = stats_left.merge(stats_right)

        torch.testing.assert_close(merged.s_xx, stats_full.s_xx, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(merged.s_xy, stats_full.s_xy, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(merged.s_yy, stats_full.s_yy, rtol=1e-5, atol=1e-5)
        assert merged.raw_count == 10 and stats_full.n_eff == 10.0
        assert pss.is_coord_fresh(merged, model) is True

        # Persist to CausalArchive SQLite and verify exact roundtrip across checkpoint/restore.
        pss.save_template_sufficient_stats(archive, 'tmpl:primal_test', merged)
        snap_dir = tmp_path / 'snap_primal'
        manifest = archive.checkpoint(snap_dir)
        b = manifest['budgets']
        restored = CausalArchive(
            engine,
            tmp_path / 'restored_primal',
            manifest=manifest,
            episode_capacity=b['episodes'],
            relation_capacity=b['relations'],
            max_bytes=b['max_bytes'],
        )
        try:
            loaded = pss.load_template_sufficient_stats(restored, 'tmpl:primal_test')
            assert loaded is not None
            torch.testing.assert_close(loaded.s_xx, merged.s_xx, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(loaded.s_xy, merged.s_xy, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(loaded.s_yy, merged.s_yy, rtol=1e-5, atol=1e-5)
            assert loaded.evidence_eids == merged.evidence_eids

            # Mapping drift across encoder, relation_basis, long_predictor, and mother_from_boundary invalidates cache.
            assert pss.is_coord_fresh(loaded, model) is True
            with torch.no_grad():
                model.long_predictor[0].weight.add_(0.05)
            assert pss.is_coord_fresh(loaded, model) is False
            rebuilt = pss.rebuild_from_archive(model, restored, loaded.evidence_eids, clock=50)
            assert pss.is_coord_fresh(rebuilt, model) is True
        finally:
            restored.close()

        # Overlapping merge MUST raise ValueError, while add_observations and merge_deduplicated never double-count.
        import pytest
        with pytest.raises(ValueError, match='overlapping evidence_eids'):
            stats_left.merge(stats_full)

        idemp = stats_full.add_observations(
            torch.cat([pss.build_sufficient_stats_from_facts(model, evs[:2]).s_xx[:1, :4]], 0)[:0],
            torch.empty(0, model.encoder.out_features),
        )
        assert idemp.raw_count == 10

        x_all, y_all, _ = st2._encode_facts(model, evs)
        added_dup = stats_left.add_observations(x_all[:6], y_all[:6], evidence_eids=[1, 2, 3, 4, 5, 6], clock=60)
        assert added_dup.evidence_eids == (1, 2, 3, 4, 5, 6)
        assert added_dup.raw_count == 6 and abs(added_dup.n_eff - 6.0) < 1e-6

        # Ground evs[:6] into CausalArchive so merge_deduplicated can rebuild cleanly on overlap.
        m = model.memory
        eids_ground = []
        for slot in range(6):
            m.occupied[slot] = True; m.count[slot] = 1; m.last_write[slot] = 100 + slot
            m.source[slot].copy_(evs[slot].source[0]); m.action[slot].copy_(evs[slot].action[0])
            m.mother_next[slot].copy_(evs[slot].outcome[0]); m.mother_valid[slot] = True; m.mother_stamp[slot] = 100 + slot
            archive.sync()
            eids_ground.append(int(archive.hot[str(slot)]['id']))
        g_evs = [Evidence(evs[i].source, evs[i].action, evs[i].outcome, Port.MOTHER, True, fact_id=f'episode:{eids_ground[i]}') for i in range(6)]
        s_0_4 = pss.build_sufficient_stats_from_facts(model, g_evs[:4], clock=1)
        s_2_6 = pss.build_sufficient_stats_from_facts(model, g_evs[2:6], clock=2)
        s_union = pss.build_sufficient_stats_from_facts(model, g_evs[:6], clock=3)
        s_dedup = s_0_4.merge_deduplicated(s_2_6, model=model, archive=archive)
        torch.testing.assert_close(s_dedup.s_xx, s_union.s_xx, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(s_dedup.s_xy, s_union.s_xy, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(s_dedup.s_yy, s_union.s_yy, rtol=1e-6, atol=1e-6)
        assert s_dedup.raw_count == 6

        # Test remove_observations and replace_observation exact equivalence to clean rebuild (< 1e-6).
        s_rem = s_union.remove_observations(
            eids_ground[4:],
            x_removed=st2._encode_facts(model, g_evs[4:])[0],
            y_removed=st2._encode_facts(model, g_evs[4:])[1],
            model=model,
            archive=archive,
        )
        torch.testing.assert_close(s_rem.s_xx, s_0_4.s_xx, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(s_rem.s_xy, s_0_4.s_xy, rtol=1e-5, atol=1e-6)

        x_rep = torch.randn(1, s_0_4.feat_dim)
        y_rep = torch.randn(1, s_0_4.out_dim)
        s_rep = s_0_4.replace_observation(eids_ground[0], x_rep, y_rep, model=model, archive=archive)
        s_manual = pss.build_sufficient_stats_from_facts(model, g_evs[1:4]).add_observations(x_rep, y_rep, evidence_eids=(eids_ground[0],))
        torch.testing.assert_close(s_rep.s_xx, s_manual.s_xx, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(s_rep.s_xy, s_manual.s_xy, rtol=1e-5, atol=1e-6)

        # Decodable MDL code length distinguishes opcode/wiring complexity.
        c_var = crp.Variable('c', Port.CONDITION)
        a_var = crp.Variable('a', Port.ACTION)
        m_var = crp.Variable('m', Port.MOTHER)
        len_act_only = pss.decodable_program_code_length(
            (crp.Call(crp.MOTHER_ACTION_ONLY, (a_var,), m_var),), n_eff=10.0,
        )
        len_full = pss.decodable_program_code_length(
            (crp.Call(crp.MOTHER, (c_var, a_var), m_var),), n_eff=10.0,
        )
        assert len_act_only < len_full

        # Persistent shared posterior with exact overlap deduplication matches unified posterior.
        pw = 0.5
        prior_full = pss.build_sufficient_stats_from_facts(model, g_evs[:6], clock=5)
        loc_facts = g_evs[4:6]
        x_loc, y_loc, _ = st2._encode_facts(model, loc_facts)
        x_pri, y_pri, _ = st2._encode_facts(model, g_evs[:4])
        q_p = x_loc[:1]
        res_p = pss.primal_posterior_with_prior_stats(
            x_loc, y_loc, q_p, 0.2,
            prior_stats=prior_full, prior_weight=pw, local_fact_ids=tuple(e.fact_id for e in loc_facts),
        )
        x_comb = torch.cat((x_loc, x_pri * math.sqrt(pw)), dim=0)
        y_comb = torch.cat((y_loc, y_pri * math.sqrt(pw)), dim=0)
        dual_comb = crp.posterior(x_comb, y_comb, q_p, 0.2, effective_n=float(len(loc_facts)) + pw * len(x_pri))
        torch.testing.assert_close(res_p['mean'], dual_comb['mean'], rtol=1e-5, atol=1e-5)

        # Counterexample guard rejects opposing action outlier even if remaining facts transfer positively.
        def _raw_enc(desired):
            w_e = model.encoder.weight.detach()
            b_e = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
            return torch.linalg.lstsq(w_e, (desired.reshape(1, -1) - b_e).T).solution.T.reshape(1, -1)

        good_dir = torch.ones(1, model.encoder.out_features) * 1.2
        s_ce = torch.zeros(1, raw_dim); s_ce[0, 0] = 2.0
        a_ce = torch.zeros(1, raw_dim); a_ce[0, 1] = 2.0
        p_ce = model.long_predictor(torch.cat((model.encoder(s_ce), model.encoder(a_ce)), -1))
        b_ce = p_ce + model.mother_from_boundary(p_ce)
        y_pos = _raw_enc(good_dir + b_ce)
        y_opp = _raw_enc(-4.0 * good_dir + b_ce)
        grp_a = [Evidence(s_ce, a_ce, y_pos, Port.MOTHER, True, fact_id=f'episode:{900+i}') for i in range(4)]
        grp_b = [Evidence(s_ce, a_ce, y_pos, Port.MOTHER, True, fact_id=f'episode:{910+i}') for i in range(4)] + [
            Evidence(s_ce, a_ce, y_opp, Port.MOTHER, True, fact_id='episode:999')
        ]
        xfer = pss.conjugate_relation_transfer(model, grp_a, grp_b, ridge=0.1, counterexample_tol=0.2)
        assert xfer['min_fact_delta'] < -0.2 and xfer['counterexample_rejected'] is True

        # Neural JVP transfer operator matches preconditioned gradient inner product <g_j, P g_i>.
        w_t = torch.nn.Parameter(torch.tensor([2.0, -3.0], dtype=torch.float32))
        opt_j = torch.optim.SGD([w_t], lr=0.1)
        l_i = (w_t[0] - 0.5).square() + 2.0 * (w_t[1] + 1.0).square()
        l_j = 0.5 * w_t.square().sum()
        jvp_val = pss.neural_jvp_transfer(model, l_i, l_j, [w_t], optimizer=opt_j)
        (gi_m,) = torch.autograd.grad(l_i, (w_t,), retain_graph=True)
        (gj_m,) = torch.autograd.grad(l_j, (w_t,))
        assert abs(jvp_val - float((gi_m * gj_m).sum())) < 1e-5
    finally:
        archive.close()


def test_masked_structure_persistent_stats_and_shared_prior_mask_propagation(tmp_path):
    from dataclasses import replace as dc_replace
    from scripts.ib_local import shared_unknown_bindings as sub

    torch.manual_seed(83)
    engine, archive = _v20_body(tmp_path / 'body_masked_stats')
    try:
        st2.configure(engine, min_dl_gain_nats=0.1)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            s_a = torch.randn(1, raw_dim) * 0.5
            s_b = -s_a
            a_fix = torch.randn(1, raw_dim) * 0.5
            evs_m = []
            for idx in range(4):
                sx = s_a if idx % 2 == 0 else s_b
                p_b = model.long_predictor(torch.cat((model.encoder(sx), model.encoder(a_fix)), -1))
                b_b = p_b + model.mother_from_boundary(p_b)
                w_e = model.encoder.weight.detach()
                b_e = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
                des = b_b + 0.5 * torch.ones(1, enc_dim)
                raw_o = torch.linalg.lstsq(w_e, (des - b_e).T).solution.T.reshape(1, -1)
                ev_m = Evidence(sx, a_fix, raw_o, Port.MOTHER, True, fact_id=f'episode:{1100 + idx}')
                evs_m.append(ev_m)

            c_v = crp.Variable('c', crp.Port.CONDITION)
            a_v = crp.Variable('a', crp.Port.ACTION)
            m_v = crp.Variable('m', crp.Port.MOTHER)
            t_act = st2.ProgramTemplate(
                template_id='tmpl:masked_act_prop',
                version=1,
                parent_id=None,
                role_ports=(Port.ACTION,),
                calls=st2.alpha_normalize_calls((crp.Call(crp.MOTHER_ACTION_ONLY, (a_v,), m_v),))[1],
                evidence_refs=tuple(e.fact_id for e in evs_m),
                dl_gain_nats=1.0,
            )
            st2.save_template(archive, t_act, clock=20)
            st_stats = pss.build_sufficient_stats_from_facts(
                model, evs_m,
                feature_mask='action_only',
                structure_sig=t_act.structure_signature,
                clock=21,
            )
            pss.save_template_sufficient_stats(archive, t_act.template_id, st_stats)
            loaded_stats = pss.get_or_rebuild_template_stats(model, archive, t_act, clock=22)
            assert loaded_stats is not None and loaded_stats.feature_mask == 'action_only'
            assert pss.is_coord_fresh(loaded_stats, model, structure_sig=t_act.structure_signature, feature_mask='action_only')
            assert not pss.is_coord_fresh(loaded_stats, model, structure_sig=t_act.structure_signature, feature_mask=None)

            # End-to-end mask + persistent stats propagation into crp.mechanism
            t_state = st2._template_state(model, t_act, None, archive)
            assert t_state.prior_feature_mask == 'action_only'
            r1 = crp.mechanism(model, t_state, s_a, a_fix, kind=Port.MOTHER, ridge=0.1)
            r2 = crp.mechanism(model, t_state, s_b, a_fix, kind=Port.MOTHER, ridge=0.1)
            assert r1['used_persistent_stats'] is True
            torch.testing.assert_close(r1['mean'], r2['mean'], atol=1e-5, rtol=1e-5)

            # Serialize/deserialize preserves structure_sig and feature_mask
            rt = pss.PrimalSufficientStats.from_record(st_stats.to_record())
            assert rt.feature_mask == 'action_only' and rt.structure_sig == t_act.structure_signature
    finally:
        archive.close()


def test_stats_loo_downdate_and_stale_cache_weight_preserving_rebuild(tmp_path):
    from dataclasses import replace

    torch.manual_seed(97)
    engine, archive = _v20_body(tmp_path / 'body_loo_rebuild')
    try:
        st2.configure(engine, min_dl_gain_nats=0.1)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            m = model.memory
            evs_4 = []
            w_e = model.encoder.weight.detach()
            b_e = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
            for slot in range(4):
                sx = torch.randn(1, raw_dim) * 0.5
                ax = torch.randn(1, raw_dim) * 0.5
                p_b = model.long_predictor(torch.cat((model.encoder(sx), model.encoder(ax)), -1))
                b_b = p_b + model.mother_from_boundary(p_b)
                des = b_b + (slot - 1.5) * torch.ones(1, enc_dim) * 0.6
                raw_o = torch.linalg.lstsq(w_e, (des - b_e).T).solution.T.reshape(1, -1)
                m.occupied[slot] = True
                m.count[slot] = 1
                m.last_write[slot] = 400 + slot
                m.source[slot].copy_(sx[0])
                m.action[slot].copy_(ax[0])
                m.mother_next[slot].copy_(raw_o[0])
                m.mother_valid[slot] = True
                m.mother_stamp[slot] = 400 + slot
                archive.sync()
                eid = int(archive.hot[str(slot)]['id'])
                evs_4.append(Evidence(sx, ax, raw_o, Port.MOTHER, True, fact_id=f'episode:{eid}'))

            c_v = crp.Variable('c', Port.CONDITION)
            a_v = crp.Variable('a', Port.ACTION)
            m_v = crp.Variable('m', Port.MOTHER)
            tmpl = st2.ProgramTemplate(
                template_id='tmpl:loo_4ep', version=1, parent_id=None,
                role_ports=(Port.CONDITION, Port.ACTION),
                calls=st2.alpha_normalize_calls((crp.Call(crp.MOTHER, (c_v, a_v), m_v),))[1],
                evidence_refs=tuple(e.fact_id for e in evs_4),
            )
            st2.save_template(archive, tmpl, clock=10)

            full_st = pss.build_sufficient_stats_from_facts(
                model, evs_4, weights=[1.0, 0.75, 0.5, 0.25], structure_sig=tmpl.structure_signature, clock=11,
            )
            other_st = pss.build_sufficient_stats_from_facts(
                model, (evs_4[0], evs_4[2], evs_4[3]), weights=[1.0, 0.5, 0.25],
                structure_sig=tmpl.structure_signature, clock=12,
            )
            emp_t = torch.empty(0, dtype=torch.long)
            emp_b = torch.empty(0, dtype=torch.bool)
            st_full = crp.RelationState(
                identity=0, generation=0, version=0, index=0,
                slots=emp_t, stamps=emp_t, valid=emp_b,
                constraints=tuple(evs_4), prior_sufficient_stats=full_st,
                prior_weight=1.0, prior_structure_signature=tmpl.structure_signature,
                evidence_bound=True,
            )
            st_other = crp.RelationState(
                identity=0, generation=0, version=0, index=0,
                slots=emp_t, stamps=emp_t, valid=emp_b,
                constraints=(evs_4[0], evs_4[2], evs_4[3]), prior_sufficient_stats=other_st,
                prior_weight=1.0, prior_structure_signature=tmpl.structure_signature,
                evidence_bound=True,
            )
            q_s, q_a = torch.randn(1, raw_dim) * 0.4, torch.randn(1, raw_dim) * 0.4
            r_loo = crp.mechanism(model, st_full, q_s, q_a, kind=Port.MOTHER, ridge=0.1, exclude_fact=evs_4[1].fact_id)
            r_ref = crp.mechanism(model, st_other, q_s, q_a, kind=Port.MOTHER, ridge=0.1)
            assert r_loo['used_persistent_stats'] is True
            assert r_loo.get('stats_downdated_fact') == evs_4[1].fact_id
            torch.testing.assert_close(r_loo['mean'], r_ref['mean'], atol=1e-5, rtol=1e-5)

            # Stale cache rebuild preserves cached episode_eids & responsibility weights (including recall-added eids).
            recall_extra = evs_4[3]
            t_subset = replace(tmpl, evidence_refs=(evs_4[0].fact_id, evs_4[1].fact_id))
            cached_with_recall = pss.build_sufficient_stats_from_facts(
                model, (evs_4[0], evs_4[1], recall_extra),
                weights=[1.0, 0.8, 0.35],
                structure_sig=t_subset.structure_signature, clock=13,
            )
            stale = pss.PrimalSufficientStats(
                s_xx=cached_with_recall.s_xx, s_xy=cached_with_recall.s_xy, s_yy=cached_with_recall.s_yy,
                n_eff=cached_with_recall.n_eff, raw_count=cached_with_recall.raw_count,
                coord_ver='stale_coord', mapping_ver='stale_map',
                evidence_eids=cached_with_recall.evidence_eids,
                evidence_weights=cached_with_recall.evidence_weights,
                updated_clock=13, structure_sig=t_subset.structure_signature, feature_mask=None,
            )
            pss.save_template_sufficient_stats(archive, t_subset.template_id, stale)
            rebuilt = pss.get_or_rebuild_template_stats(model, archive, t_subset, clock=14)
            assert rebuilt is not None
            assert rebuilt.evidence_eids == cached_with_recall.evidence_eids
            assert rebuilt.weight_map == cached_with_recall.weight_map
    finally:
        archive.close()
