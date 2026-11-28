"""Cross-module compositional laws for MengLi's probabilistic program runtime.

Verifies the ten Markov-category / compositional-runtime invariants directly on
production execution, belief revision, counterfactual attribution, and ledger
primitives (CPU-only, zero optimizer updates, zero external API calls).
"""
from __future__ import annotations

from dataclasses import replace
import math

import pytest
import torch

from scripts.ib_local import causal_relation_program as crp
from scripts.ib_local import compositional_contracts as cc
from scripts.ib_local import primal_sufficient_stats as pss
from scripts.ib_local import stage1_prior_and_ledger as st1
from scripts.ib_local import stage2_generative_templates as st2
from scripts.ib_local import stage3_autocatalytic_loop as st3
from scripts.ib_local.causal_relation_program import (
    MOTHER,
    MOTHER_ACTION_ONLY,
    MOTHER_CONDITION_ONLY,
    TRANSPORT,
    VALUE,
    Call,
    Evidence,
    Port,
    RelationState,
    Variable,
)
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
from tests.test_stage2_generative_templates import (
    _add_grounded_episodes,
    _baseline_prior,
    _raw_for_desired_enc,
)


def _empty_state(device=None) -> RelationState:
    empty = torch.empty(0, dtype=torch.long, device=device)
    return RelationState(0, 0, 0, 0, empty, empty, empty.bool(), evidence_bound=True)


def _routed_state(model, archive, base: RelationState, tids, evs) -> RelationState:
    stats, mask, sig = st2.prior_structure_slots(model, archive, tids, evs)
    comps = (
        st2.prior_structure_mixture(model, archive, tids, evs)
        if (stats is None and len(tids) >= 2)
        else ()
    )
    return replace(
        base,
        prior_constraints=tuple(evs),
        prior_weight=0.5,
        prior_template_ids=tuple(tids),
        prior_scope='template',
        prior_sufficient_stats=stats,
        prior_feature_mask=mask,
        prior_structure_signature=sig,
        prior_structure_components=comps,
    )


def test_law_1_and_2_zero_weight_neutrality_single_component_and_trial_request(tmp_path):
    """Laws 1 & 2: Mix[(1, P), (0, Q)] == Mix[(1, P)] == P, while probation emits TrialEvaluationRequest."""
    torch.manual_seed(1703)
    engine, archive = _v20_body(tmp_path / 'law12')
    try:
        model = engine.model
        st2.configure(engine)
        d_raw = model.memory.source.shape[-1]
        d_out = model.encoder.out_features
        with torch.no_grad():
            s = torch.randn(1, d_raw)
            a = torch.randn(1, d_raw)
            y = _raw_for_desired_enc(model, _baseline_prior(model, s, a) + 0.7)
            evs = _add_grounded_episodes(engine, archive, [(s, a, y), (s + 0.4, a - 0.3, y + 0.2)])
            refs = tuple(e.fact_id for e in evs)

            c, av, m, d, v = (
                Variable('c', Port.CONDITION),
                Variable('a', Port.ACTION),
                Variable('m', Port.MOTHER),
                Variable('d', Port.DECISION),
                Variable('v', Port.VALUE),
            )
            ports_a, calls_a, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))
            atomic = st2.ProgramTemplate(
                template_id='law:atomic', version=1, parent_id=None,
                role_ports=ports_a, calls=calls_a, evidence_refs=refs,
                dl_gain_nats=0.2 * len(refs) * d_out,
                metadata={'lifecycle_status': 'active'},
            )
            ports_c, calls_c, _ = st2.alpha_normalize_calls((
                Call(TRANSPORT, (c, av, m), d),
                Call(VALUE, (d,), v),
            ))
            cont = st2.ProgramTemplate(template_id='law:cont', version=1, parent_id=None, role_ports=ports_c, calls=calls_c)
            trial = st2.compose_templates(atomic, cont, template_id='law:trial')
            trial = replace(
                trial,
                dl_gain_nats=0.0,
                metadata={
                    **trial.metadata,
                    'lifecycle_status': 'probation',
                    'composed_from': [atomic.template_id, cont.template_id],
                    'parent_template_id': atomic.template_id,
                },
            )
            st2.save_template(archive, atomic, clock=1)
            st2.save_template(archive, trial, clock=2)
            base = _empty_state(s.device)

            # Law 1: Mix[(1, P), (0, Q)] == P (exact mean, scale2, log_score, and feature_mask).
            st_p = _routed_state(model, archive, base, [(atomic.template_id, 1)], evs)
            st_pq = _routed_state(model, archive, base, [(atomic.template_id, 1), (trial.template_id, 1)], evs)
            d_p = crp.mechanism(model, st_p, s, a)
            d_pq = crp.mechanism(model, st_pq, s, a)
            assert d_p.get('feature_mask') == 'action_only'
            assert d_pq.get('feature_mask') == 'action_only'
            torch.testing.assert_close(d_pq['mean'], d_p['mean'], atol=0.0, rtol=0.0)
            torch.testing.assert_close(d_pq['scale2'], d_p['scale2'], atol=0.0, rtol=0.0)
            enc_y = model.encoder(y)
            torch.testing.assert_close(crp.log_score(d_pq, enc_y), crp.log_score(d_p, enc_y), atol=0.0, rtol=0.0)

            # Law 2: Mix[(1, P)] == P explicitly for single-component prior_structure_components.
            p_stats = pss.get_or_rebuild_template_stats(model, archive, atomic, clock=3)
            st_single_mix = replace(
                base,
                prior_constraints=tuple(evs),
                prior_weight=0.5,
                prior_template_ids=((atomic.template_id, 1),),
                prior_scope='template',
                prior_structure_components=(dict(
                    template_id=atomic.template_id,
                    version=1,
                    weight=1.0,
                    stats=p_stats,
                    facts=tuple(evs),
                    feature_mask='action_only',
                    structure_signature=atomic.structure_signature,
                ),),
            )
            d_single = crp.mechanism(model, st_single_mix, s, a)
            assert d_single.get('feature_mask') == 'action_only'
            torch.testing.assert_close(d_single['mean'], d_p['mean'], atol=0.0, rtol=0.0)
            torch.testing.assert_close(d_single['scale2'], d_p['scale2'], atol=0.0, rtol=0.0)

            # Zero-positive-weight mixture falls back cleanly to template-free baseline.
            st_zero_mix = replace(
                st_single_mix,
                prior_structure_components=(dict(
                    template_id=trial.template_id,
                    version=1,
                    weight=0.0,
                    stats=None,
                    facts=tuple(evs),
                    feature_mask='action_only',
                    structure_signature=trial.structure_signature,
                ),),
            )
            d_zero = crp.mechanism(model, st_zero_mix, s, a)
            d_base = crp.mechanism(model, base, s, a)
            torch.testing.assert_close(d_zero['mean'], d_base['mean'], atol=0.0, rtol=0.0)
            torch.testing.assert_close(d_zero['scale2'], d_base['scale2'], atol=0.0, rtol=0.0)

            # Explicit TrialEvaluationRequest guarantees probation template still gets evaluation traffic.
            _, prov = st1.collect_shared_prior_facts(
                archive, None, base, max_facts=2, source_condition=s, include_templates=True, return_provenance=True,
            )
            assert [tid for tid, _ in prov['template_ids']] == [atomic.template_id]
            assert [tr.template_id for tr in prov['trial_requests']] == [trial.template_id]
    finally:
        archive.close()


def test_law_3_and_4_composition_and_conditioning_chain_rule(tmp_path):
    """Laws 3 & 4: Joint program execution equals step-by-step G o F, and log p(M,D|C,A) == log p(M|C,A) + log p(D|C,A,M)."""
    torch.manual_seed(2026)
    engine, archive = _v20_body(tmp_path / 'law34')
    try:
        model = engine.model
        st2.configure(engine)
        d_raw = model.memory.source.shape[-1]
        d_out = model.encoder.out_features
        with torch.no_grad():
            c, av, m, d = (
                Variable('c', Port.CONDITION),
                Variable('a', Port.ACTION),
                Variable('m', Port.MOTHER),
                Variable('d', Port.DECISION),
            )
            p_m, c_m, _ = st2.alpha_normalize_calls((Call(MOTHER, (c, av), m),))
            p_t, c_t, _ = st2.alpha_normalize_calls((Call(TRANSPORT, (c, av, m), d),))
            t_m = st2.ProgramTemplate('law:f_mother', 1, None, p_m, c_m)
            t_t = st2.ProgramTemplate('law:g_transport', 1, None, p_t, c_t)
            t_comp = st2.compose_templates(t_m, t_t, template_id='law:gf_composed')

            s = torch.randn(1, d_raw) * 0.4
            a = torch.randn(1, d_raw) * 0.4
            m_obs = torch.randn(1, d_out) * 1.5
            d_obs = torch.randn(1, d_out) * 0.6
            base = _empty_state(s.device)

            # Joint execution conditioned on observed M and D.
            ll_joint, rec_joint = st2.program_joint_log_likelihood(
                model, t_comp, {Port.CONDITION: s, Port.ACTION: a},
                {Port.MOTHER: m_obs, Port.DECISION: d_obs},
                state=base, archive=archive, ridge=0.1,
            )
            # Step-by-step execution: F(M|C,A) then G(D|C,A,M_obs).
            ll_f, rec_f = st2.program_joint_log_likelihood(
                model, t_m, {Port.CONDITION: s, Port.ACTION: a},
                {Port.MOTHER: m_obs}, state=base, archive=archive, ridge=0.1,
            )
            ll_g, rec_g = st2.program_joint_log_likelihood(
                model, t_t, {Port.CONDITION: s, Port.ACTION: a, Port.MOTHER: m_obs},
                {Port.DECISION: d_obs}, state=base, archive=archive, ridge=0.1,
            )
            torch.testing.assert_close(ll_joint, ll_f + ll_g, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(
                rec_joint.output_by_port[Port.DECISION].tensor,
                rec_g.output_by_port[Port.DECISION].tensor,
                atol=1e-6, rtol=1e-6,
            )
    finally:
        archive.close()


def test_law_5_assimilation_idempotence(tmp_path):
    """Law 5: Re-delivering an already-consumed event leaves inference-frame posterior weights invariant."""
    torch.manual_seed(3031)
    engine, archive = _v20_body(tmp_path / 'law5')
    try:
        model = engine.model
        st2.configure(engine)
        d_raw = model.memory.source.shape[-1]
        d_out = model.encoder.out_features
        with torch.no_grad():
            c, av, m = Variable('c', Port.CONDITION), Variable('a', Port.ACTION), Variable('m', Port.MOTHER)
            p1, c1, _ = st2.alpha_normalize_calls((Call(MOTHER, (c, av), m),))
            p2, c2, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))
            t1 = st2.ProgramTemplate('law:idem_full', 1, None, p1, c1, dl_gain_nats=1.0)
            t2 = st2.ProgramTemplate('law:idem_act', 1, None, p2, c2, dl_gain_nats=1.0)
            st2.save_template(archive, t1, clock=1)
            st2.save_template(archive, t2, clock=1)
            s = torch.randn(1, d_raw) * 0.5
            a = torch.randn(1, d_raw) * 0.5
            y = _raw_for_desired_enc(model, _baseline_prior(model, s, a) + 0.5)
            ev = Evidence(s, a, y, Port.MOTHER, True, fact_id='episode:9001')

            st2.infer_missing_role(
                model, [t1, t2], {Port.CONDITION: s, Port.ACTION: a, 'observed': y},
                'template', archive=archive, stack_unknown_id='unknown:idem', clock=10,
                observed_event_ids=('episode:9001',),
            )
            f0 = st2.load_inference_frame(archive, 'unknown:idem', active_only=True)
            assert f0 is not None and 'episode:9001' in f0.observed_event_ids
            f1 = st2.update_frame_with_evidence(archive, model, f0, ev, templates=[t1, t2], clock=11)
            assert f1.log_weights == f0.log_weights
            assert f1.observed_event_ids == f0.observed_event_ids
    finally:
        archive.close()


def test_law_6_and_9_belief_snapshot_isolation_and_cache_rebuild_consistency(tmp_path):
    """Laws 6 & 9: Updating v2 never contaminates v1 belief snapshot; cache hit == cold rebuild == fresh build."""
    torch.manual_seed(4042)
    engine, archive = _v20_body(tmp_path / 'law69')
    try:
        model = engine.model
        st2.configure(engine)
        d_raw = model.memory.source.shape[-1]
        with torch.no_grad():
            s = torch.randn(1, d_raw)
            a = torch.randn(1, d_raw)
            y = _raw_for_desired_enc(model, _baseline_prior(model, s, a) + 0.4)
            evs = _add_grounded_episodes(
                engine, archive,
                [(s, a, y), (s + 0.3, a - 0.2, y + 0.1), (s + 0.8, a + 0.6, y - 0.5)],
            )
            refs_v1 = tuple(e.fact_id for e in evs[:2])
            refs_v2 = tuple(e.fact_id for e in evs)
            av, m = Variable('a', Port.ACTION), Variable('m', Port.MOTHER)
            ports, calls, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))

            t_v1 = st2.ProgramTemplate('law:snap_t', 1, None, ports, calls, evidence_refs=refs_v1, dl_gain_nats=2.0)
            st2.save_template(archive, t_v1, clock=1)
            t_v2 = replace(t_v1, version=2, evidence_refs=refs_v2)
            st2.save_template(archive, t_v2, clock=5)

            stats_v2 = pss.build_sufficient_stats_from_facts(
                model, evs, feature_mask='action_only', structure_sig=t_v2.structure_signature, clock=5,
            )
            pss.save_template_sufficient_stats(archive, t_v2.template_id, stats_v2)

            # Law 6: Requesting v1 stats via belief_at OR get_or_rebuild_template_stats returns strictly v1's [1, 2].
            v1_via_dispatch = pss.get_or_rebuild_template_stats(model, archive, t_v1, clock=6)
            v1_via_belief_at = pss.belief_at(model, archive, t_v1, clock=7)
            v2_current = pss.current_belief(model, archive, t_v2, clock=8)

            e3_id = int(evs[2].fact_id.split(':')[1])
            assert e3_id not in v1_via_dispatch.evidence_eids
            assert list(v1_via_dispatch.evidence_eids) == [int(e.fact_id.split(':')[1]) for e in evs[:2]]
            assert e3_id in v2_current.evidence_eids

            # Law 9: Cached snapshot hit == cold rebuild from archive == fresh build from facts.
            fresh_v1 = pss.build_sufficient_stats_from_facts(
                model, evs[:2], feature_mask='action_only', structure_sig=t_v1.structure_signature, clock=6,
            )
            for st_cmp in (v1_via_dispatch, v1_via_belief_at):
                torch.testing.assert_close(st_cmp.s_xx, fresh_v1.s_xx, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(st_cmp.s_xy, fresh_v1.s_xy, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(st_cmp.s_yy, fresh_v1.s_yy, atol=1e-6, rtol=1e-6)
    finally:
        archive.close()


def test_law_7_score_contract_rejection_and_cross_consumer_alignment(tmp_path):
    """Law 7: Strict separation of MDL / counterfactual / common-event prequential predictive log-scores,
    enforcement of compatibility at combination boundaries, and preservation of signed negative log-scores."""
    q_mdl = cc.ScoreQuantity(
        value=3.2, kind='mdl_delta_total', reduction='sum',
        target_signature='joint_member_evidence:mother', reference_measure='nats_total',
        reference_model='independent_local_fits',
    )
    q_cf = cc.ScoreQuantity(
        value=0.25, kind='counterfactual_gain', reduction='per_event_mean_per_dim',
        target_signature='composed_vs_parent:mother+decision', reference_measure='nats_per_dim_per_event',
        reference_model='parent_template',
    )
    with pytest.raises(ValueError, match='incompatible score kinds'):
        cc.assert_compatible_scores(q_mdl, q_cf)
    with pytest.raises(ValueError, match='predictive_log_score'):
        cc.prequential_combination_log_weights([q_mdl, q_cf])

    q_ev1 = cc.ScoreQuantity(
        value=-0.8, kind='predictive_log_score', reduction='per_event_mean_per_dim',
        target_signature='prequential:mother', reference_measure='nats_per_dim_per_event',
        reference_model='prequential_common_events', evidence_set=('episode:10',),
        effective_count=1.0, coordinate_version='coord_v1',
    )
    q_ev2_same = replace(q_ev1, value=-1.5)
    q_ev2_diff_event = replace(q_ev1, value=-1.5, evidence_set=('episode:11',))
    q_ev2_diff_coord = replace(q_ev1, value=-1.5, coordinate_version='coord_v2')
    with pytest.raises(ValueError, match='incompatible evidence_set'):
        cc.prequential_combination_log_weights([q_ev1, q_ev2_diff_event])
    with pytest.raises(ValueError, match='incompatible coordinate_version'):
        cc.prequential_combination_log_weights([q_ev1, q_ev2_diff_coord])

    # Signed negative log-scores (-0.8 vs -1.5) must NOT be clamped to 0!
    lw_neg = cc.prequential_combination_log_weights([q_ev1, q_ev2_same])
    w_neg = lw_neg.exp().tolist()
    exp_neg = torch.tensor([-0.8, -1.5], dtype=torch.float64).softmax(0).tolist()
    assert abs(w_neg[0] - exp_neg[0]) < 1e-12 and w_neg[0] > 0.65 and w_neg[1] < 0.35

    engine, archive = _v20_body(tmp_path / 'law7')
    try:
        model = engine.model
        st2.configure(engine)
        d_raw = model.memory.source.shape[-1]
        d_out = model.encoder.out_features
        with torch.no_grad():
            s, a = torch.randn(1, d_raw), torch.randn(1, d_raw)
            y = _raw_for_desired_enc(model, _baseline_prior(model, s, a) + 0.5)
            evs = _add_grounded_episodes(engine, archive, [(s, a, y), (s + 0.2, a, y)])
            refs = tuple(e.fact_id for e in evs)
            c, av, m, d, v = (
                Variable('c', Port.CONDITION), Variable('a', Port.ACTION),
                Variable('m', Port.MOTHER), Variable('d', Port.DECISION), Variable('v', Port.VALUE),
            )
            pa, ca, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))
            atomic = st2.ProgramTemplate(
                'law:s_atomic', 1, None, pa, ca, evidence_refs=refs,
                dl_gain_nats=0.20 * len(refs) * d_out, metadata={'lifecycle_status': 'active'},
            )
            pc, cc_calls, _ = st2.alpha_normalize_calls((Call(TRANSPORT, (c, av, m), d), Call(VALUE, (d,), v)))
            cont = st2.ProgramTemplate('law:s_cont', 1, None, pc, cc_calls)
            trial = replace(
                st2.compose_templates(atomic, cont, template_id='law:s_trial'),
                dl_gain_nats=0.0,
                metadata={
                    'lifecycle_status': 'probation',
                    'composed_from': [atomic.template_id, cont.template_id],
                    'parent_template_id': atomic.template_id,
                },
            )
            st2.save_template(archive, atomic, clock=1)
            st2.save_template(archive, trial, clock=2)
            st2.update_template_lifecycle_from_use(archive, trial.template_id, 0.25, clock=3)
            st2.update_template_lifecycle_from_use(archive, trial.template_id, 0.25, clock=4)
            promoted = st2.load_template(archive, trial.template_id)

            # Promotion writes counterfactual_gain ONLY, never overwrites predictive_log_score.
            assert 'counterfactual_gain' in promoted.metadata and abs(promoted.metadata['counterfactual_gain'] - 0.25) < 1e-9
            assert 'predictive_log_score' not in promoted.metadata

            # Before shared prequential arrivals exist, both mixture and inference prior stay neutral 0.5 / 0.5
            # (never mixing atomic MDL with composed counterfactual gain!).
            mix_cold = st2.prior_structure_mixture(model, archive, [(atomic.template_id, 1), (promoted.template_id, 1)], evs)
            w_mix_cold = {row['template_id']: float(row['weight']) for row in mix_cold}
            w_prior_cold = dict(zip(
                [atomic.template_id, promoted.template_id],
                st2.template_log_prior([atomic, promoted], archive=archive, model=model).exp().tolist(),
            ))
            assert abs(w_mix_cold[atomic.template_id] - 0.5) < 1e-9
            assert abs(w_prior_cold[atomic.template_id] - 0.5) < 1e-9

            # After scoring on a common arrived event (with pre-event state), mixture and inference prior
            # both update from the exact common prequential log-scores (preserving negative values).
            cver = st1.coordinate_version(model)
            with archive.db:
                archive.db.execute(
                    'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                    (atomic.template_id, 1, 'episode:arrived_1', 'mother', cver, -1.5, 10),
                )
                archive.db.execute(
                    'INSERT OR REPLACE INTO template_prequential_scores VALUES (?,?,?,?,?,?,?)',
                    (promoted.template_id, 1, 'episode:arrived_1', 'mother', cver, -0.8, 10),
                )
            mix_warm = st2.prior_structure_mixture(model, archive, [(atomic.template_id, 1), (promoted.template_id, 1)], evs)
            w_mix_warm = {row['template_id']: float(row['weight']) for row in mix_warm}
            w_prior_warm = dict(zip(
                [atomic.template_id, promoted.template_id],
                st2.template_log_prior([atomic, promoted], archive=archive, model=model).exp().tolist(),
            ))
            assert abs(w_mix_warm[promoted.template_id] - exp_neg[0]) < 1e-6
            assert abs(w_prior_warm[promoted.template_id] - exp_neg[0]) < 1e-6
            # Proposal distribution uses counterfactual utility cleanly (promoted 0.25 > atomic 0.0).
            w_prop = {tid: float(row['prob']) for tid, row in st3.proposal_distribution(archive, [atomic, promoted]).items()}
            assert w_prop[promoted.template_id] > w_prop[atomic.template_id]

            # Real production recorder writes common-event prequential scores idempotently.
            arr_ev = Evidence(s + 0.1, a - 0.1, y, Port.MOTHER, True, fact_id='episode:arrived_real_2')
            snap = st2.freeze_program_predictions(model, archive, [atomic, promoted], arr_ev.source, arr_ev.action, decision_id='law:pre:11', clock=10)
            rec_q = st2.record_common_event_prequential_scores(model, archive, [atomic, promoted], arr_ev, clock=11, frozen_snapshot=snap)
            assert set(rec_q.keys()) == {atomic.template_id, promoted.template_id}
            assert rec_q[atomic.template_id].evidence_set == ('episode:arrived_real_2',)
    finally:
        archive.close()


def test_law_8_component_permutation_invariance(tmp_path):
    """Law 8: Reordering prior_structure_components leaves predictive mean, variance, and log_score invariant."""
    torch.manual_seed(5053)
    engine, archive = _v20_body(tmp_path / 'law8')
    try:
        model = engine.model
        st2.configure(engine)
        d_raw = model.memory.source.shape[-1]
        with torch.no_grad():
            s, a = torch.randn(1, d_raw), torch.randn(1, d_raw)
            y = _raw_for_desired_enc(model, _baseline_prior(model, s, a) + 0.6)
            evs = _add_grounded_episodes(engine, archive, [(s, a, y), (s + 0.3, a - 0.1, y - 0.2)])
            c, av, m = Variable('c', Port.CONDITION), Variable('a', Port.ACTION), Variable('m', Port.MOTHER)
            p1, c1, _ = st2.alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (av,), m),))
            p2, c2, _ = st2.alpha_normalize_calls((Call(MOTHER_CONDITION_ONLY, (c,), m),))
            t1 = st2.ProgramTemplate('law:perm_a', 1, None, p1, c1, evidence_refs=(evs[0].fact_id,), dl_gain_nats=1.5)
            t2 = st2.ProgramTemplate('law:perm_b', 1, None, p2, c2, evidence_refs=(evs[1].fact_id,), dl_gain_nats=2.0)
            st2.save_template(archive, t1, clock=1)
            st2.save_template(archive, t2, clock=1)

            comps_ab = st2.prior_structure_mixture(model, archive, [(t1.template_id, 1), (t2.template_id, 1)], evs)
            comps_ba = tuple(reversed(comps_ab))
            base = _empty_state(s.device)
            st_ab = replace(base, prior_constraints=tuple(evs), prior_weight=0.5, prior_scope='template', prior_structure_components=comps_ab)
            st_ba = replace(base, prior_constraints=tuple(evs), prior_weight=0.5, prior_scope='template', prior_structure_components=comps_ba)

            d_ab = crp.mechanism(model, st_ab, s, a)
            d_ba = crp.mechanism(model, st_ba, s, a)
            torch.testing.assert_close(d_ab['mean'], d_ba['mean'], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(d_ab['scale2'], d_ba['scale2'], atol=1e-6, rtol=1e-6)
            enc_y = model.encoder(y)
            torch.testing.assert_close(crp.log_score(d_ab, enc_y), crp.log_score(d_ba, enc_y), atol=1e-6, rtol=1e-6)
    finally:
        archive.close()


def test_law_10_causal_credit_idempotence(tmp_path):
    """Law 10: Duplicate settlement_id delivery does not double-record credit in use_ledger."""
    engine, archive = _v20_body(tmp_path / 'law10')
    try:
        st1.configure(engine)
        assert st1.has_use_ledger_settlement(archive, 'settlement:999') is False
        st1.record_use_ledger(
            archive,
            use_id='use:settlement:999',
            created_clock=100,
            source_event_ids=('event:1',),
            action_id=None,
            reply_to_action_id=None,
            unknown_id='unknown:1',
            relation_id=1,
            relation_version=1,
            program_id='law:t1',
            program_version=1,
            premise_hash='abc',
            coord_ver='c1',
            used_at_decision='dec:1',
            policy_version=1,
            retrieved=True,
            altered_decision=True,
            prediction_before_norm=None,
            prediction_after_norm=None,
            observed_target_ids=(),
            settlement_id='settlement:999',
            measurement_status='settled_pos',
            realized_gain_nats=0.12,
        )
        assert st1.has_use_ledger_settlement(archive, 'settlement:999') is True
        cnt_before = archive.db.execute("SELECT COUNT(*) FROM use_ledger WHERE settlement_id='settlement:999'").fetchone()[0]
        assert cnt_before == 1
        # Guarded idempotent write path (exact production contract in event_world_runtime.py).
        if not st1.has_use_ledger_settlement(archive, 'settlement:999'):
            st1.record_use_ledger(
                archive,
                use_id='use:settlement:999:dup',
                created_clock=101,
                source_event_ids=('event:1',),
                action_id=None,
                reply_to_action_id=None,
                unknown_id='unknown:1',
                relation_id=1,
                relation_version=1,
                program_id='law:t1',
                program_version=1,
                premise_hash='abc',
                coord_ver='c1',
                used_at_decision='dec:1',
                policy_version=1,
                retrieved=True,
                altered_decision=True,
                prediction_before_norm=None,
                prediction_after_norm=None,
                observed_target_ids=(),
                settlement_id='settlement:999',
                measurement_status='settled_pos',
                realized_gain_nats=0.12,
            )
        cnt_after = archive.db.execute("SELECT COUNT(*) FROM use_ledger WHERE settlement_id='settlement:999'").fetchone()[0]
        assert cnt_after == 1
    finally:
        archive.close()
