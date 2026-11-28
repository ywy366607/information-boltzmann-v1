"""Tests for Stage II: hierarchical growable generative templates, negative-transfer split,
six-direction causal masking (`infer_missing_role`), and pausable inference stack.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from scripts.ib_local import causal_relation_program as crp
from scripts.ib_local import generative_relations as gr
from scripts.ib_local import stage1_prior_and_ledger as st1
from scripts.ib_local import stage2_generative_templates as st2
from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_relation_program import (
    MOTHER,
    TRANSITION,
    TRANSPORT,
    VALUE,
    Call,
    Evidence,
    Port,
    Variable,
    check_program,
    log_score,
    mechanism,
)
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body


def _add_grounded_episodes(engine, archive, items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], *, start_stamp: int = 100) -> list[Evidence]:
    m = engine.model.memory
    evs: list[Evidence] = []
    for k, (s, a, y_raw) in enumerate(items):
        slot = k % m.capacity
        stamp = start_stamp + k
        m.occupied[slot] = True
        m.count[slot] = 1
        m.last_write[slot] = stamp
        m.source[slot].copy_(s.reshape(-1))
        m.action[slot].copy_(a.reshape(-1))
        m.mother_next[slot].copy_(y_raw.reshape(-1))
        m.mother_valid[slot] = True
        m.mother_stamp[slot] = stamp
        archive.sync()
        eid = int(archive.hot[str(slot)]['id'])
        evs.append(
            Evidence(
                source=s.reshape(1, -1).clone(),
                action=a.reshape(1, -1).clone(),
                outcome=y_raw.reshape(1, -1).clone(),
                kind=Port.MOTHER,
                observed=True,
                slot=slot,
                stamp=stamp,
                encoded=False,
                fact_id=f'episode:{eid}',
                participant_id='mother',
            )
        )
    return evs


def _raw_for_desired_enc(model, desired_enc: torch.Tensor) -> torch.Tensor:
    """Invert linear/affine encoder or fit best raw target vector producing desired_enc."""
    w = model.encoder.weight.detach()
    b = model.encoder.bias.detach() if getattr(model.encoder, 'bias', None) is not None else 0.0
    rhs = (desired_enc.reshape(1, -1) - b).T
    sol = torch.linalg.lstsq(w, rhs).solution.T
    return sol.reshape(1, -1)


def _baseline_prior(model, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    es = model.encoder(s.reshape(1, -1))
    ea = model.encoder(a.reshape(1, -1))
    prior = model.long_predictor(torch.cat((es, ea), -1))
    return prior + model.mother_from_boundary(prior)


def test_alpha_normalize_and_compose_templates():
    c1 = Variable('mother_ctx', Port.CONDITION)
    a1 = Variable('reply_act', Port.ACTION)
    m1 = Variable('m_out', Port.MOTHER)
    d1 = Variable('dec', Port.DECISION)
    v1 = Variable('val', Port.VALUE)

    c2 = Variable('dad_ctx', Port.CONDITION)
    a2 = Variable('ask_act', Port.ACTION)
    m2 = Variable('m_out_2', Port.MOTHER)
    d2 = Variable('dec_2', Port.DECISION)
    v2 = Variable('val_2', Port.VALUE)

    calls_a = (
        Call(MOTHER, (c1, a1), m1),
        Call(TRANSPORT, (c1, a1, m1), d1),
        Call(VALUE, (d1,), v1),
    )
    calls_b = (
        Call(MOTHER, (c2, a2), m2),
        Call(TRANSPORT, (c2, a2, m2), d2),
        Call(VALUE, (d2,), v2),
    )
    ports_a, norm_a, sig_a = st2.alpha_normalize_calls(calls_a)
    ports_b, norm_b, sig_b = st2.alpha_normalize_calls(calls_b)
    assert sig_a == sig_b
    assert ports_a == ports_b
    assert norm_a == norm_b

    # Direction 5 composition: MOTHER template + (TRANSPORT -> VALUE) template.
    p1, n1, _ = st2.alpha_normalize_calls((Call(MOTHER, (c1, a1), m1),))
    p2, n2, _ = st2.alpha_normalize_calls((Call(TRANSPORT, (c2, a2, m2), d2), Call(VALUE, (d2,), v2)))
    t1 = st2.ProgramTemplate(template_id='tmpl:part_mother', version=1, parent_id=None, role_ports=p1, calls=n1, dl_gain_nats=1.2)
    t2 = st2.ProgramTemplate(template_id='tmpl:part_transport', version=1, parent_id=None, role_ports=p2, calls=n2, dl_gain_nats=0.8)
    comp = st2.compose_templates(t1, t2)
    assert len(comp.calls) == 3
    assert comp.calls[1].arguments[2] == comp.calls[0].result
    assert comp.calls[2].arguments[0] == comp.calls[1].result
    assert comp.metadata['composed_from'] == ['tmpl:part_mother', 'tmpl:part_transport']
    known = check_program([c.operation for c in comp.calls], (Port.CONDITION, Port.ACTION))
    assert Port.VALUE in known


def test_direction4_abstraction_beats_isolated_pocket(tmp_path):
    torch.manual_seed(11)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine, min_dl_gain_nats=0.2, max_candidates=16, max_replay_bytes=65536, budget_ms=200.0)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            # Shared residual law: same linear response direction in encoder coordinates
            # evaluated across two distinct context/participant pockets A and B.
            dir_vec = torch.ones(1, enc_dim) * 1.8
            s_proto_a = torch.randn(1, raw_dim) * 0.5
            s_proto_b = torch.randn(1, raw_dim) * 0.5
            group_a_items = []
            group_b_items = []
            for _ in range(5):
                s = s_proto_a + torch.randn(1, raw_dim) * 0.1
                a = torch.randn(1, raw_dim) * 0.1
                des_enc = _baseline_prior(model, s, a) + dir_vec
                group_a_items.append((s, a, _raw_for_desired_enc(model, des_enc)))
            for _ in range(6):
                s = s_proto_b + torch.randn(1, raw_dim) * 0.1
                a = torch.randn(1, raw_dim) * 0.1
                des_enc = _baseline_prior(model, s, a) + dir_vec
                group_b_items.append((s, a, _raw_for_desired_enc(model, des_enc)))

            evs_a = _add_grounded_episodes(engine, archive, group_a_items[:5], start_stamp=100)
            evs_b = _add_grounded_episodes(engine, archive, group_b_items[:5], start_stamp=200)
            s_test, a_test, y_test_raw = group_b_items[5]

            # Record two distinct relations in CausalArchive backing group A and group B.
            with archive.db:
                for rid, evs in ((101, evs_a), (102, evs_b)):
                    archive.db.execute(
                        'INSERT OR REPLACE INTO relations VALUES (?,?,?,?,?)',
                        (rid, 1, 1, evs[0].source.cpu().numpy().tobytes(), 100 + rid),
                    )
                    for ord_i, ev in enumerate(evs):
                        eid = int(ev.fact_id.split(':')[1])
                        archive.db.execute(
                            'INSERT OR REPLACE INTO evidence VALUES (?,?,?)',
                            (rid, ord_i, eid),
                        )

            diag = st2.description_length_gain(model, evs_a, evs_b, ridge=engine.relation_ridge, min_dl_gain_nats=0.2)
            assert diag['negative_transfer'] is False
            assert diag['transfer_alignment'] > 0.0
            assert diag['dl_gain_nats'] > 0.2
            assert diag['accepted'] is True

            calm_diag = st2.induce_templates_in_calm_window(engine)
            assert calm_diag['ran'] is True
            assert calm_diag['induced'] >= 1
            assert any(item['accepted'] and item['reason'] == 'induced' for item in calm_diag['evaluated_outcomes'])
            induced_tmpls = [t for t in st2.list_templates(archive, active_only=True) if not t.metadata.get('seed')]
            assert len(induced_tmpls) >= 1

            # Held-out new context B sample: induced template predicts strictly better than empty isolated pocket.
            empty_state = replace(model.causal_relations.state(0), constraints=(), evidence_bound=True, prior_constraints=(), prior_weight=0.0)
            y_test_enc = model.encoder(y_test_raw)
            iso_dist = mechanism(model, empty_state, s_test, a_test, kind=Port.MOTHER, ridge=engine.relation_ridge)
            iso_score = float(log_score(iso_dist, y_test_enc).mean())

            fwd = st2.infer_missing_role(
                model,
                induced_tmpls,
                {Port.CONDITION: s_test, Port.ACTION: a_test},
                Port.MOTHER,
                state=empty_state,
                ridge=engine.relation_ridge,
                archive=archive,
            )
            tmpl_score = float(log_score(fwd['per_template'][0], y_test_enc).mean())
            assert tmpl_score > iso_score + 0.5
    finally:
        archive.close()


def test_negative_transfer_refuses_merge_and_splits_scope(tmp_path):
    torch.manual_seed(23)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine, min_dl_gain_nats=0.2)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            # Surface features share common shared direction along dims[1:], but differ in sign of dim[0],
            # AND have opposite residual outcomes!
            base_dir = torch.zeros(1, raw_dim)
            base_dir[0, 1] = 1.0
            a_const = torch.zeros(1, raw_dim)
            a_const[0, 2] = 0.5
            res_vec = torch.ones(1, enc_dim) * 1.6

            evs_pos = []
            evs_neg = []
            for k in range(3):
                s_p = base_dir.clone()
                s_p[0, 0] = 0.8 + 0.02 * k
                y_p_raw = _raw_for_desired_enc(model, _baseline_prior(model, s_p, a_const) + res_vec)
                evs_pos.append(Evidence(s_p, a_const, y_p_raw, Port.MOTHER, True, fact_id=f'episode:{10 + k}'))

                s_n = base_dir.clone()
                s_n[0, 0] = -0.8 - 0.02 * k
                y_n_raw = _raw_for_desired_enc(model, _baseline_prior(model, s_n, a_const) - res_vec)
                evs_neg.append(Evidence(s_n, a_const, y_n_raw, Port.MOTHER, True, fact_id=f'episode:{20 + k}'))

            diag = st2.description_length_gain(model, evs_pos, evs_neg, ridge=engine.relation_ridge, min_dl_gain_nats=0.1)
            assert diag['negative_transfer'] is True
            assert diag['transfer_alignment'] < 0.0
            assert diag['accepted'] is False

            # Splitting a conflated parent separates the two condition regimes cleanly while preserving all evidence refs.
            parent = st2.seed_default_templates(archive)[0]
            parent_conflated = replace(
                parent,
                template_id='tmpl:conflated_v1',
                evidence_refs=tuple(e.fact_id for e in (*evs_pos, *evs_neg)),
                metadata={},
            )
            st2.save_template(archive, parent_conflated, clock=10)
            child_a, child_b = st2.split_template_on_negative_transfer(
                model, parent_conflated, evs_pos, evs_neg, archive=archive, clock=11
            )
            assert child_a.parent_id == 'tmpl:conflated_v1'
            assert child_b.parent_id == 'tmpl:conflated_v1'
            assert set(child_a.evidence_refs) | set(child_b.evidence_refs) == set(parent_conflated.evidence_refs)

            # Applicability cleanly separates positive vs negative regimes!
            src_pos = torch.cat([e.source for e in evs_pos], 0)
            src_neg = torch.cat([e.source for e in evs_neg], 0)
            assert bool(child_a.applicable(src_pos).all())
            assert not bool(child_a.applicable(src_neg).any())
            assert bool(child_b.applicable(src_neg).all())
            assert not bool(child_b.applicable(src_pos).any())

            retired = st2.load_template(archive, 'tmpl:conflated_v1')
            assert retired is not None and retired.active is False and retired.negative_transfer_count == 1
    finally:
        archive.close()


def test_unified_infer_missing_role_forward_inverse_and_template(tmp_path):
    torch.manual_seed(31)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            s_a = torch.zeros(1, raw_dim); s_a[0, 0] = 1.0
            s_b = torch.zeros(1, raw_dim); s_b[0, 1] = 1.0
            a_fix = torch.zeros(1, raw_dim); a_fix[0, 2] = 0.8
            a_alt = torch.zeros(1, raw_dim); a_alt[0, 3] = 0.8

            delta_a = torch.zeros(1, enc_dim); delta_a[0, 0] = 2.5
            delta_b = torch.zeros(1, enc_dim); delta_b[0, 1] = -2.5

            facts_a = tuple(
                Evidence(
                    s_a + 0.01 * k,
                    a_fix,
                    _raw_for_desired_enc(model, _baseline_prior(model, s_a + 0.01 * k, a_fix) + delta_a),
                    Port.MOTHER,
                    True,
                    fact_id=f'episode:{100 + k}',
                )
                for k in range(3)
            )
            facts_b = tuple(
                Evidence(
                    s_b + 0.01 * k,
                    a_alt,
                    _raw_for_desired_enc(model, _baseline_prior(model, s_b + 0.01 * k, a_alt) + delta_b),
                    Port.MOTHER,
                    True,
                    fact_id=f'episode:{200 + k}',
                )
                for k in range(3)
            )

            seed = st2._default_seed_templates()[0]
            tmpl_a = replace(seed, template_id='tmpl:alpha', dl_gain_nats=1.5, metadata={'facts': facts_a})
            tmpl_b = replace(seed, template_id='tmpl:beta', dl_gain_nats=1.5, metadata={'facts': facts_b})

            # 1. Forward Port.MOTHER & Port.VALUE
            fwd_m = st2.infer_missing_role(model, (tmpl_a,), {Port.CONDITION: s_a, Port.ACTION: a_fix}, Port.MOTHER)
            fwd_v = st2.infer_missing_role(model, (tmpl_a,), {Port.CONDITION: s_a, Port.ACTION: a_fix}, Port.VALUE)
            assert fwd_m['mean'].shape == (1, enc_dim)
            assert fwd_v['mean'].ndim >= 1

            # 2. Inverse Port.CONDITION: given observed outcome from s_a + a_fix, identify s_a over s_b.
            obs_a = _baseline_prior(model, s_a, a_fix) + delta_a
            inv_cond = crp.infer_missing_role(
                model,
                (tmpl_a, tmpl_b),
                {Port.ACTION: a_fix, 'observed': obs_a},
                Port.CONDITION,
                candidates=torch.cat((s_a, s_b), 0),
                ridge=engine.relation_ridge,
            )
            assert inv_cond['best_index'] == 0
            assert float(inv_cond['posterior_weights'][0]) > float(inv_cond['posterior_weights'][1])

            # 3. Inverse Port.PARTICIPANT: identify which participant carries matching mechanism.
            inv_part = crp.infer_missing_role(
                model,
                (tmpl_a,),
                {Port.CONDITION: s_a, Port.ACTION: a_fix, 'observed': obs_a},
                Port.PARTICIPANT,
                candidates=[
                    {'participant_id': 'mother', 'facts': facts_a},
                    {'participant_id': 'dad', 'facts': facts_b},
                ],
                ridge=engine.relation_ridge,
            )
            assert inv_part['best_participant_id'] == 'mother'
            assert float(inv_part['posterior_weights'][0]) > float(inv_part['posterior_weights'][1])

            # 4. Competing template identification ('template') + open_concern when candidates tie.
            ident = crp.infer_missing_role(
                model,
                (tmpl_a, tmpl_b),
                {Port.CONDITION: s_a, Port.ACTION: a_fix, 'observed': obs_a},
                'template',
                ridge=engine.relation_ridge,
                archive=archive,
                stack_unknown_id='unknown:test_stack',
                clock=50,
            )
            assert ident['best_template_id'] == 'tmpl:alpha'
            assert abs(float(ident['posterior_weights'].sum()) - 1.0) < 1e-5
            assert ident['frame'].unknown_id == 'unknown:test_stack'
    finally:
        archive.close()


def test_pausable_inference_stack_survives_checkpoint_restore(tmp_path):
    torch.manual_seed(43)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            s = torch.zeros(1, raw_dim); s[0, 0] = 0.7
            a = torch.zeros(1, raw_dim); a[0, 1] = 0.7
            delta_true = torch.ones(1, enc_dim) * 1.8
            delta_wrong = -torch.ones(1, enc_dim) * 1.8

            facts_true = tuple(
                Evidence(
                    s + 0.01 * k,
                    a,
                    _raw_for_desired_enc(model, _baseline_prior(model, s + 0.01 * k, a) + delta_true),
                    Port.MOTHER,
                    True,
                    fact_id=f'episode:{300 + k}',
                )
                for k in range(3)
            )
            facts_wrong = tuple(
                Evidence(
                    s + 0.01 * k,
                    a,
                    _raw_for_desired_enc(model, _baseline_prior(model, s + 0.01 * k, a) + delta_wrong),
                    Port.MOTHER,
                    True,
                    fact_id=f'episode:{400 + k}',
                )
                for k in range(3)
            )
            # Persist grounded episodes for restore lookup across fresh archive open.
            ev_t = _add_grounded_episodes(engine, archive, [(e.source, e.action, e.outcome) for e in facts_true], start_stamp=300)
            ev_w = _add_grounded_episodes(engine, archive, [(e.source, e.action, e.outcome) for e in facts_wrong], start_stamp=400)

            seed = st2._default_seed_templates()[0]
            t_true = replace(seed, template_id='tmpl:true_hyp', evidence_refs=tuple(e.fact_id for e in ev_t), metadata={})
            t_wrong = replace(seed, template_id='tmpl:wrong_hyp', evidence_refs=tuple(e.fact_id for e in ev_w), metadata={})
            st2.save_template(archive, t_true, clock=10)
            st2.save_template(archive, t_wrong, clock=10)

            frame = st2.PausableInferenceFrame(
                frame_id='frame:u1:1',
                unknown_id='unknown:u1',
                target_role='template',
                candidate_ids=('tmpl:true_hyp', 'tmpl:wrong_hyp'),
                log_weights=(-math.log(2.0), -math.log(2.0)),
                open_roles=('template',),
                created_clock=10,
                updated_clock=10,
                status='suspended',
            )
            st2.push_inference_frame(archive, frame)

            snap_dir = tmp_path / 'snap_stage2'
            manifest = archive.checkpoint(snap_dir)
            b = manifest['budgets']
            restored = CausalArchive(
                engine,
                tmp_path / 'restored_stage2',
                manifest=manifest,
                episode_capacity=b['episodes'],
                relation_capacity=b['relations'],
                max_bytes=b['max_bytes'],
            )
            try:
                loaded_frame = st2.load_inference_frame(restored, 'unknown:u1')
                assert loaded_frame is not None
                assert loaded_frame.frame_id == 'frame:u1:1'
                assert loaded_frame.candidate_ids == ('tmpl:true_hyp', 'tmpl:wrong_hyp')

                # Fold newly arrived observation matching tmpl:true_hyp, plus duplicate check.
                new_obs = Evidence(
                    s,
                    a,
                    _raw_for_desired_enc(model, _baseline_prior(model, s, a) + delta_true),
                    Port.MOTHER,
                    True,
                    fact_id='episode:999',
                )
                updated = st2.update_frame_with_evidence(restored, model, loaded_frame, new_obs, clock=20)
                w = torch.tensor(updated.log_weights).exp()
                assert float(w[0]) > float(w[1])
                assert updated.observed_event_ids == ('episode:999',)
                dup = st2.update_frame_with_evidence(restored, model, updated, new_obs, clock=21)
                assert dup == updated
            finally:
                restored.close()
    finally:
        archive.close()


def test_stage1_stage2_shared_prior_bridge_and_sql_cutoff(tmp_path):
    torch.manual_seed(55)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]

        # Insert >70 episodes to confirm SQL `WHERE id < max_episode_id` does not truncate old hits.
        s = torch.ones(1, raw_dim) * 0.25
        a = torch.ones(1, raw_dim) * 0.15
        y = torch.ones(1, raw_dim) * 0.35
        evs = _add_grounded_episodes(engine, archive, [(s + 0.001 * i, a, y) for i in range(72)], start_stamp=500)
        eids = [int(e.fact_id.split(':')[1]) for e in evs]

        cutoff = eids[5]
        state = model.causal_relations.state(0)
        prior_cutoff = st1.collect_shared_prior_facts(
            archive,
            model.causal_relations,
            state,
            max_episode_id=cutoff,
            max_facts=8,
        )
        assert len(prior_cutoff) > 0
        assert all(int(e.fact_id.split(':')[1]) < cutoff for e in prior_cutoff)

        # Save an active induced template holding early episodes; collect_shared_prior_facts surfaces them.
        seed = st2._default_seed_templates()[0]
        tmpl = replace(
            seed,
            template_id='tmpl:bridge_v1',
            evidence_refs=tuple(e.fact_id for e in evs[:3]),
            dl_gain_nats=2.0,
            metadata={},
        )
        st2.save_template(archive, tmpl, clock=10)
        bridged = st1.collect_shared_prior_facts(
            archive,
            model.causal_relations,
            state,
            max_facts=3,
            source_condition=s,
        )
        assert tuple(e.fact_id for e in bridged) == tuple(e.fact_id for e in evs[:3])
    finally:
        archive.close()


def test_calm_window_budget_and_opt_in_default_off(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        assert st2.enabled(engine) is False
        assert st2.enabled(engine.model) is False
        assert gr.active_templates(engine.model) == ()

        st2.configure(engine, max_candidates=2, budget_ms=100.0)
        assert st2.enabled(engine) is True
        assert len(gr.active_templates(engine.model)) == 2
        diag = st2.induce_templates_in_calm_window(engine, max_candidates=1)
        assert diag['candidates_evaluated'] <= 1
    finally:
        archive.close()


def test_frontier_discovery_escapes_covered_support(tmp_path):
    torch.manual_seed(67)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine, min_dl_gain_nats=0.1, max_candidates=8, budget_ms=500.0)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            dir_vec = torch.ones(1, enc_dim) * 1.8
            s_base = torch.randn(1, raw_dim) * 0.4
            items_early = []
            items_recent = []
            for _ in range(10):
                s = s_base + torch.randn(1, raw_dim) * 0.08
                a = torch.randn(1, raw_dim) * 0.08
                des_enc = _baseline_prior(model, s, a) + dir_vec
                items_early.append((s, a, _raw_for_desired_enc(model, des_enc)))
            for _ in range(10):
                s = s_base + torch.randn(1, raw_dim) * 0.08
                a = torch.randn(1, raw_dim) * 0.08
                des_enc = _baseline_prior(model, s, a) + dir_vec
                items_recent.append((s, a, _raw_for_desired_enc(model, des_enc)))

            evs_e1 = _add_grounded_episodes(engine, archive, items_early[:5], start_stamp=100)
            evs_e2 = _add_grounded_episodes(engine, archive, items_early[5:], start_stamp=200)
            evs_r1 = _add_grounded_episodes(engine, archive, items_recent[:5], start_stamp=300)
            evs_r2 = _add_grounded_episodes(engine, archive, items_recent[5:], start_stamp=400)

            with archive.db:
                for rid, evs in ((11, evs_e1), (12, evs_e2), (21, evs_r1), (22, evs_r2)):
                    archive.db.execute(
                        'INSERT OR REPLACE INTO relations VALUES (?,?,?,?,?)',
                        (rid, 1, 1, evs[0].source.cpu().numpy().tobytes(), rid),
                    )
                    for ord_i, ev in enumerate(evs):
                        eid = int(ev.fact_id.split(':')[1])
                        archive.db.execute('INSERT OR REPLACE INTO evidence VALUES (?,?,?)', (rid, ord_i, eid))

            # Pre-cover the most recent two relations (21, 22) with an existing template.
            seed = st2._default_seed_templates()[0]
            covered_refs = tuple(e.fact_id for e in (*evs_r1, *evs_r2))
            t_cov = replace(seed, template_id='tmpl:covered_recent', evidence_refs=covered_refs, dl_gain_nats=5.0, metadata={})
            st2.save_template(archive, t_cov, clock=10)

            # Frontier induction skips covered_recent (21, 22) and immediately discovers early frontier (11, 12)!
            diag = st2.induce_templates_in_calm_window(engine, max_candidates=4, budget_ms=500.0)
            assert diag['induced'] >= 1
            induced = [t for t in st2.list_templates(archive, active_only=True) if t.template_id.startswith('tmpl:induced_')]
            assert any(set(t.evidence_refs) & {e.fact_id for e in (*evs_e1, *evs_e2)} for t in induced)
    finally:
        archive.close()


def test_dedup_empirical_scope_and_live_composition_reproduction(tmp_path):
    from scripts.ib_local import scaling_order_metrics as som
    from scripts.ib_local import stage3_autocatalytic_loop as st3

    torch.manual_seed(79)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st3.configure(engine)
        st2.configure(engine, min_dl_gain_nats=0.1, max_candidates=16, budget_ms=500.0)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            dir_vec = torch.ones(1, enc_dim) * 1.8
            s_base = torch.zeros(1, raw_dim); s_base[0, 0] = 1.0
            items_a, items_b = [], []
            for k in range(4):
                s = s_base + 0.05 * torch.randn(1, raw_dim)
                a = 0.05 * torch.randn(1, raw_dim)
                des_enc = _baseline_prior(model, s, a) + dir_vec
                items_a.append((s, a, _raw_for_desired_enc(model, des_enc)))
            for k in range(4):
                s = s_base + 0.05 * torch.randn(1, raw_dim)
                a = 0.05 * torch.randn(1, raw_dim)
                des_enc = _baseline_prior(model, s, a) + dir_vec
                items_b.append((s, a, _raw_for_desired_enc(model, des_enc)))

            evs_a = _add_grounded_episodes(engine, archive, items_a, start_stamp=100)
            evs_b = _add_grounded_episodes(engine, archive, items_b, start_stamp=200)

            # Duplicate group check must reject redundant_overlap cleanly.
            dup_diag = st2.description_length_gain(model, evs_a, evs_a, ridge=engine.relation_ridge)
            assert dup_diag['accepted'] is False
            assert dup_diag['reason'] == 'redundant_overlap'

            with archive.db:
                for rid, evs in ((31, evs_a), (32, evs_b)):
                    archive.db.execute(
                        'INSERT OR REPLACE INTO relations VALUES (?,?,?,?,?)',
                        (rid, 1, 1, evs[0].source.cpu().numpy().tobytes(), rid),
                    )
                    for ord_i, ev in enumerate(evs):
                        eid = int(ev.fact_id.split(':')[1])
                        archive.db.execute('INSERT OR REPLACE INTO evidence VALUES (?,?,?)', (rid, ord_i, eid))

            diag = st2.induce_templates_in_calm_window(
                engine, max_candidates=12, budget_ms=500.0, learning_action='compose_or_split',
            )
            assert diag['induced'] >= 1
            assert diag['composed_count'] >= 1

            induced = [t for t in st2.list_templates(archive, active_only=True) if t.template_id.startswith('tmpl:induced_')]
            composed = [t for t in st2.list_templates(archive, active_only=True) if t.template_id.startswith('tmpl:comp_')]
            assert induced and composed
            # Empirical scope boundaries keep in-regime source inside and reject far OOD vector.
            assert len(induced[0].scope_axes) >= 2
            assert bool(induced[0].applicable(s_base).all()) is True
            ood = s_base.clone(); ood[0, 0] = 50.0
            assert bool(induced[0].applicable(ood).any()) is False
            assert composed[0].parent_id == induced[0].template_id
            assert induced[0].template_id in composed[0].metadata['composed_from']
            # Composed template starts in probation with dl_gain_nats == 0.0 (no borrowed parent DL!).
            assert composed[0].dl_gain_nats == 0.0
            assert composed[0].metadata.get('lifecycle_status') == 'probation'

            # Two positive downstream uses promote probation -> active with mean realized gain.
            st2.update_template_lifecycle_from_use(archive, composed[0].template_id, 0.20, clock=20)
            still_prob = st2.load_template(archive, composed[0].template_id)
            assert still_prob.metadata['lifecycle_status'] == 'probation'
            st2.update_template_lifecycle_from_use(archive, composed[0].template_id, 0.30, clock=21)
            promoted = st2.load_template(archive, composed[0].template_id)
            assert promoted.metadata['lifecycle_status'] == 'active'
            assert abs(promoted.dl_gain_nats - 0.25) < 1e-6

            # Three non-positive uses retire a probation template cleanly.
            bad_comp = replace(composed[0], template_id='tmpl:comp_bad_probation', dl_gain_nats=0.0, metadata={'lifecycle_status': 'probation', 'probation_uses': 0, 'probation_net_gain': 0.0})
            st2.save_template(archive, bad_comp, clock=22)
            for k in range(3):
                st2.update_template_lifecycle_from_use(archive, 'tmpl:comp_bad_probation', -0.05, clock=23 + k)
            retired_comp = st2.load_template(archive, 'tmpl:comp_bad_probation')
            assert retired_comp.active is False and retired_comp.metadata['lifecycle_status'] == 'retired'

            # Real traceable composition parent -> child edge gives strictly positive reproduction_number_R.
            som_res = som.compute_operator_and_structure_metrics(engine)
            assert som_res['propagation_and_survival']['reproduction_number_R'] > 0.0

            # Large n=64 template DL & primal split scaling check without O(n^4) blowup.
            big_a = tuple(
                Evidence(s_base + 0.01 * k, 0.05 * torch.randn(1, raw_dim), _raw_for_desired_enc(model, _baseline_prior(model, s_base + 0.01 * k, a_fix := torch.zeros(1, raw_dim)) + dir_vec), Port.MOTHER, True, fact_id=f'episode:{800 + k}')
                for k in range(32)
            )
            big_b = tuple(
                Evidence(s_base - 0.01 * k, 0.05 * torch.randn(1, raw_dim), _raw_for_desired_enc(model, _baseline_prior(model, s_base - 0.01 * k, a_fix) + dir_vec), Port.MOTHER, True, fact_id=f'episode:{900 + k}')
                for k in range(32)
            )
            big_dl = st2.description_length_gain(model, big_a, big_b, ridge=engine.relation_ridge, min_dl_gain_nats=0.1)
            assert math.isfinite(big_dl['dl_gain_nats']) and big_dl['accepted'] is True
    finally:
        archive.close()


def test_unified_program_execution_joint_inference_and_counterfactual_probation(tmp_path):
    torch.manual_seed(47)
    engine, archive = _v20_body(tmp_path / 'body_unified')
    try:
        st2.configure(engine, min_dl_gain_nats=0.1)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            c_v = Variable('c', Port.CONDITION)
            a_v = Variable('a', Port.ACTION)
            m_v = Variable('m', Port.MOTHER)
            t_full = st2.ProgramTemplate(
                template_id='tmpl:full_ca', version=1, parent_id=None,
                role_ports=(Port.CONDITION, Port.ACTION),
                calls=st2.alpha_normalize_calls((Call(MOTHER, (c_v, a_v), m_v),))[1],
                dl_gain_nats=1.0,
            )
            t_act = st2.ProgramTemplate(
                template_id='tmpl:act_inv', version=1, parent_id=None,
                role_ports=(Port.ACTION,),
                calls=st2.alpha_normalize_calls((Call(crp.MOTHER_ACTION_ONLY, (a_v,), m_v),))[1],
                dl_gain_nats=1.0,
            )
            s1 = torch.randn(1, raw_dim) * 0.5
            s2 = torch.randn(1, raw_dim) * 0.5
            a_fix = torch.randn(1, raw_dim) * 0.5
            evs_same = [
                Evidence(s1, a_fix, _raw_for_desired_enc(model, _baseline_prior(model, s1, a_fix) + torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='episode:701'),
                Evidence(s2, a_fix, _raw_for_desired_enc(model, _baseline_prior(model, s2, a_fix) - torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='episode:702'),
            ]
            t_full_m = replace(t_full, metadata={'facts': evs_same})
            t_act_m = replace(t_act, metadata={'facts': evs_same})
            rec_full = st2.execute_program_template(model, t_full_m, {Port.CONDITION: s1, Port.ACTION: a_fix}, archive=archive)
            rec_act = st2.execute_program_template(model, t_act_m, {Port.CONDITION: s1, Port.ACTION: a_fix}, archive=archive)
            assert not torch.allclose(rec_full.output_by_port[Port.MOTHER].tensor, rec_act.output_by_port[Port.MOTHER].tensor, atol=1e-4)

            # Joint PARTICIPANT inference uses ALL active templates (not just active_pool[0]).
            p_res = st2.infer_missing_role(
                model,
                [t_full_m, t_act_m],
                {Port.CONDITION: s1, Port.ACTION: a_fix, 'observed': evs_same[0].outcome},
                Port.PARTICIPANT,
                candidates=[('p1', evs_same[:1]), ('p2', evs_same[1:])],
                archive=archive,
                stack_unknown_id='u_joint',
            )
            assert p_res['joint_log_weights'].shape == (2, 2)
            assert p_res['template_posterior_weights'].shape == (2,)
            assert p_res['frame'].joint_candidates

            # Counterfactual attribution prevents probation compositions without DECISION measurement from promoting on parent facts.
            comp = st2.compose_templates(
                t_full_m,
                st2.ProgramTemplate(
                    template_id='tmpl:tv', version=1, parent_id=None,
                    role_ports=(Port.CONDITION, Port.ACTION, Port.MOTHER),
                    calls=st2.alpha_normalize_calls((
                        Call(TRANSPORT, (c_v, a_v, m_v), Variable('d', Port.DECISION)),
                        Call(VALUE, (Variable('d', Port.DECISION),), Variable('v', Port.VALUE)),
                    ))[1],
                ),
                template_id='tmpl:comp_cf_test',
            )
            comp_prob = replace(comp, parent_id='tmpl:full_ca', metadata={**comp.metadata, 'parent_template_id': 'tmpl:full_ca', 'lifecycle_status': 'probation'})
            st2.save_template(archive, replace(t_full_m, metadata={}), clock=1)
            st2.save_template(archive, comp_prob, clock=2)
            cf = st2.measure_template_counterfactual_contributions(
                model, archive,
                [{'template_id': 'tmpl:comp_cf_test', 'version': 1}],
                incoming_evidence=evs_same[0],
                incoming_decision_target=None,
            )
            assert cf['tmpl:comp_cf_test']['marginal_delta'] == 0.0
            assert cf['tmpl:comp_cf_test']['measured'] is False
    finally:
        archive.close()


def test_true_conditioning_quadrature_missing_ports_and_all_role_frame_updates(tmp_path):
    torch.manual_seed(61)
    engine, archive = _v20_body(tmp_path / 'body_cond_quad')
    try:
        st2.configure(engine, min_dl_gain_nats=0.1)
        model = engine.model
        raw_dim = model.memory.source.shape[-1]
        enc_dim = model.encoder.out_features

        with torch.no_grad():
            c_v = Variable('c', Port.CONDITION)
            a_v = Variable('a', Port.ACTION)
            m_v = Variable('m', Port.MOTHER)
            d_v = Variable('d', Port.DECISION)
            t_chain = st2.ProgramTemplate(
                template_id='tmpl:chain_cd',
                version=1,
                parent_id=None,
                role_ports=(Port.CONDITION, Port.ACTION),
                calls=st2.alpha_normalize_calls((
                    Call(MOTHER, (c_v, a_v), m_v),
                    Call(TRANSPORT, (c_v, a_v, m_v), d_v),
                ))[1],
                dl_gain_nats=1.0,
            )
            t_only_d = st2.ProgramTemplate(
                template_id='tmpl:only_d',
                version=1,
                parent_id=None,
                role_ports=(Port.CONDITION, Port.ACTION),
                calls=st2.alpha_normalize_calls((Call(crp.TRANSITION, (c_v, a_v), d_v),))[1],
                dl_gain_nats=0.5,
            )
            s_q = torch.randn(1, raw_dim) * 0.4
            a_q = torch.randn(1, raw_dim) * 0.4
            m_obs = torch.randn(1, enc_dim) * 2.5
            d_obs = torch.randn(1, enc_dim) * 0.5

            # 1) When both M_obs and D_obs are observed, TRANSPORT must condition on M_obs, not M_hat.
            rec_cond = st2.execute_program_template(
                model, t_chain, {Port.CONDITION: s_q, Port.ACTION: a_q},
                observed={Port.MOTHER: m_obs, Port.DECISION: d_obs},
                archive=archive,
            )
            assert 'mother' in rec_cond.conditioned_ports
            t_state = st2._template_state(model, t_chain, None, archive)
            direct_d = crp.mechanism(model, t_state, s_q, a_q, kind=Port.DECISION, mother=m_obs)
            torch.testing.assert_close(rec_cond.output_by_port[Port.DECISION].tensor, direct_d['mean'], atol=1e-5, rtol=1e-5)

            # 2) When only DECISION is observed, MOTHER is marginalized via covariance-preserving quadrature.
            ll_marg, rec_marg = st2.program_joint_log_likelihood(
                model, t_chain, {Port.CONDITION: s_q, Port.ACTION: a_q},
                {Port.DECISION: d_obs},
                archive=archive,
            )
            assert math.isfinite(float(ll_marg.sum()))
            dec_meta_marg = rec_marg.output_by_port[Port.DECISION].metadata
            assert 'mother' in dec_meta_marg.get('marginalized_ports', ())
            assert dec_meta_marg.get('marginalization_info', {}).get('exact_covariance_preserved') is True
            rec_plugin = st2.execute_program_template(
                model, t_chain, {Port.CONDITION: s_q, Port.ACTION: a_q},
                observed={Port.MOTHER: rec_marg.output_by_port[Port.MOTHER].tensor, Port.DECISION: d_obs},
                archive=archive,
            )
            ll_plugin = crp.log_score(rec_plugin.output_by_port[Port.DECISION].metadata, d_obs).to(dtype=torch.float64)
            assert float((ll_marg - ll_plugin).abs().max()) > 1e-6

            # 2b) GPT 2D diagonal-Gaussian moment check + linear-Gaussian analytical equivalence + antithetic fallback.
            mu_2d = torch.tensor([[0.5, -1.0]], dtype=torch.float64)
            var_2d = torch.tensor([[1.0, 4.0]], dtype=torch.float64)
            pts_2d, w_2d, info_2d = st2.diagonal_unscented_sigma_points(mu_2d, var_2d)
            assert info_2d['method'] == 'unscented_2d_plus_1' and info_2d['exact_covariance_preserved'] is True
            pts_sq = pts_2d[:, 0, :]
            mu_rec = (w_2d.view(-1, 1) * pts_sq).sum(0)
            cov_rec = (pts_sq - mu_rec).T @ (w_2d.view(-1, 1) * (pts_sq - mu_rec))
            torch.testing.assert_close(mu_rec, mu_2d[0], atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(cov_rec, torch.diag(var_2d[0]), atol=1e-10, rtol=1e-10)
            contrast = torch.tensor([1.0, -0.5], dtype=torch.float64)
            var_contrast = float(contrast @ cov_rec @ contrast)
            assert abs(var_contrast - 2.0) < 1e-10

            # Linear-Gaussian analytical check: D = A M + b + eps_D
            gain_lg = torch.tensor([[1.2, -0.4], [0.3, 0.9]], dtype=torch.float64)
            bias_lg = torch.tensor([[0.25, -0.15]], dtype=torch.float64)
            var_d_lg = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
            mu_ana, var_ana = st2.marginalize_linear_gaussian_diag(mu_2d, var_2d, gain=gain_lg, bias=bias_lg, var_d=var_d_lg)
            d_k = pts_sq @ gain_lg.T + bias_lg
            mu_ut = (w_2d.view(-1, 1) * d_k).sum(0, keepdim=True)
            var_ut = (w_2d.view(-1, 1) * (d_k - mu_ut).square()).sum(0, keepdim=True) + var_d_lg
            torch.testing.assert_close(mu_ut, mu_ana, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(var_ut, var_ana, atol=1e-10, rtol=1e-10)

            # Antithetic fallback for D > max_exact_dim still matches diagonal moments cleanly.
            mu_8 = torch.zeros(1, 8, dtype=torch.float64)
            var_8 = torch.linspace(0.5, 2.5, 8, dtype=torch.float64).unsqueeze(0)
            pts_8, w_8, info_8 = st2.diagonal_unscented_sigma_points(mu_8, var_8, max_exact_dim=4, num_antithetic_pairs=16)
            assert info_8['method'] == 'antithetic_moment_matched_mc'
            assert info_8['mean_max_error'] < 1e-10 and info_8['diag_var_max_error'] < 1e-10

            # 3) Missing requested port uses zero-evidence baseline + missing_ports without -5.0 cliff.
            ll_miss, rec_miss = st2.program_joint_log_likelihood(
                model, t_only_d, {Port.CONDITION: s_q, Port.ACTION: a_q},
                {Port.MOTHER: m_obs},
                archive=archive,
            )
            assert 'mother' in rec_miss.missing_ports
            emp_t = torch.empty(0, dtype=torch.long)
            emp_b = torch.empty(0, dtype=torch.bool)
            emp_st = crp.RelationState(identity=0, generation=0, version=0, index=0, slots=emp_t, stamps=emp_t, valid=emp_b, evidence_bound=True)
            base_m = crp.mechanism(model, emp_st, s_q, a_q, kind=Port.MOTHER)
            torch.testing.assert_close(ll_miss, crp.log_score(base_m, m_obs).to(dtype=torch.float64), atol=1e-5, rtol=1e-5)

            # 4) PARTICIPANT & CONDITION frames register initial evidence so replaying it is a no-op while a distinct event updates posterior.
            st2.save_template(archive, t_chain, clock=1)
            s_a = torch.randn(1, raw_dim) * 0.6
            s_b = -s_a
            ev_p1 = Evidence(s_q, a_q, _raw_for_desired_enc(model, _baseline_prior(model, s_q, a_q) + 2.0 * torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='inline:p1')
            ev_p2 = Evidence(s_q, a_q, _raw_for_desired_enc(model, _baseline_prior(model, s_q, a_q) - 2.0 * torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='inline:p2')
            ev_obs = Evidence(s_q, a_q, _raw_for_desired_enc(model, _baseline_prior(model, s_q, a_q) + 2.0 * torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='ev:init_p')
            ev_obs_2 = Evidence(s_q, a_q, _raw_for_desired_enc(model, _baseline_prior(model, s_q, a_q) + 2.5 * torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='ev:new_p_2')
            p_inf = st2.infer_missing_role(
                model, [t_chain],
                {Port.CONDITION: s_q, Port.ACTION: a_q, 'observed': ev_obs},
                Port.PARTICIPANT,
                candidates=[('p1', (ev_p1,)), ('p2', (ev_p2,))],
                archive=archive, stack_unknown_id='u_p_upd', clock=2,
            )
            loaded_p = st2.load_inference_frame(archive, 'u_p_upd', frame_id=p_inf['frame'].frame_id)
            assert loaded_p is not None and 'ev:init_p' in loaded_p.observed_event_ids
            assert all(jc.get('role') == 'participant' for jc in loaded_p.joint_candidates)
            upd_same = st2.update_frame_with_evidence(archive, model, loaded_p, ev_obs, templates=[t_chain], clock=3)
            assert upd_same.log_weights == loaded_p.log_weights
            upd_p = st2.update_frame_with_evidence(archive, model, loaded_p, ev_obs_2, templates=[t_chain], clock=4)
            assert 'ev:new_p_2' in upd_p.observed_event_ids
            assert upd_p.log_weights != loaded_p.log_weights

            # Missing template must NOT consume evidence.
            miss_frame = replace(loaded_p, joint_candidates=(dict(role='participant', candidate_id='p1', template_id='tmpl:does_not_exist', log_weight=0.0),))
            no_hit = st2.update_frame_with_evidence(archive, model, miss_frame, ev_obs_2, templates=[], clock=5)
            assert 'ev:new_p_2' not in no_hit.observed_event_ids

            c_inf = st2.infer_missing_role(
                model, [t_chain],
                {Port.ACTION: a_q, 'observed': ev_obs},
                Port.CONDITION,
                candidates=torch.cat([s_a, s_b], 0),
                archive=archive, stack_unknown_id='u_c_upd', clock=6,
            )
            loaded_c = st2.load_inference_frame(archive, 'u_c_upd', frame_id=c_inf['frame'].frame_id)
            assert loaded_c is not None and 'ev:init_p' in loaded_c.observed_event_ids
            assert all('candidate_vector' in jc for jc in loaded_c.joint_candidates)
            assert st2.update_frame_with_evidence(archive, model, loaded_c, ev_obs, templates=[t_chain], clock=7).log_weights == loaded_c.log_weights
            upd_c = st2.update_frame_with_evidence(archive, model, loaded_c, ev_obs_2, templates=[t_chain], clock=8)
            assert 'ev:new_p_2' in upd_c.observed_event_ids

            # 5) Version-locked template loading, exact per-template removal (preserving other templates + clearing mask), and joint attribution.
            t_ver1 = st2.ProgramTemplate(
                template_id='tmpl:ver_lock', version=1, parent_id=None, role_ports=(Port.ACTION,),
                calls=st2.alpha_normalize_calls((Call(crp.MOTHER_ACTION_ONLY, (a_v,), m_v),))[1],
                evidence_refs=('inline:p1',), dl_gain_nats=1.0,
            )
            t_ver2 = replace(t_ver1, version=2, calls=t_chain.calls, role_ports=(Port.CONDITION, Port.ACTION), evidence_refs=('inline:p2',))
            st2.save_template(archive, t_ver1, clock=9)
            st2.save_template(archive, t_ver2, clock=10)
            assert st2.load_template(archive, 'tmpl:ver_lock', version=1).version == 1
            assert st2.load_template(archive, 'tmpl:ver_lock', version=1).evidence_refs == ('inline:p1',)
            assert st2.load_template(archive, 'tmpl:ver_lock', version=2).version == 2

            # Removing t_ver1 clears its action_only feature_mask from baseline while preserving t_keep's prior facts.
            t_keep = st2.ProgramTemplate(
                template_id='tmpl:keep_other', version=1, parent_id=None, role_ports=(Port.CONDITION, Port.ACTION),
                calls=t_chain.calls[:1], evidence_refs=('inline:p2',), dl_gain_nats=0.8,
            )
            st2.save_template(archive, t_keep, clock=11)
            base_multi = crp.RelationState(
                identity=0, generation=0, version=0, index=0,
                slots=emp_t, stamps=emp_t, valid=emp_b,
                prior_constraints=(ev_p1, ev_p2),
                prior_weight=0.5,
                prior_template_ids=(('tmpl:ver_lock', 1), ('tmpl:keep_other', 1)),
                prior_scope='template',
                prior_feature_mask='action_only',
                prior_structure_signature=t_ver1.structure_signature,
                evidence_bound=True,
            )
            cf_multi = st2.measure_template_counterfactual_contributions(
                model, archive,
                [{'template_id': 'tmpl:ver_lock', 'version': 1}, {'template_id': 'tmpl:keep_other', 'version': 1}],
                incoming_evidence=ev_obs_2,
                base_state=base_multi,
            )
            assert cf_multi['tmpl:ver_lock']['template_version'] == 1
            assert cf_multi['tmpl:ver_lock']['measured'] is True
            assert cf_multi['tmpl:ver_lock']['with_arm'] == 'actual_base_state'
            assert cf_multi['tmpl:ver_lock']['separable'] is False
            assert cf_multi['tmpl:ver_lock']['attribution_mode'] == 'joint_inseparable'
            assert 'joint_delta' in cf_multi['tmpl:ver_lock']

            # 6) Step 1 LOO exclusion + Step 3 prior_structure_slots + Step 4 actual_base_state counterfactual + Step 5 honesty meta.
            # (a) LOO exclusion: single-fact template scored with exclude_fact==fact.fact_id equals empty baseline and differs from in-sample.
            t_single = st2.ProgramTemplate(
                template_id='tmpl:loo_single', version=1, parent_id=None, role_ports=(Port.CONDITION, Port.ACTION),
                calls=t_chain.calls[:1], evidence_refs=(ev_p1.fact_id,), dl_gain_nats=0.5,
            )
            t_single_m = replace(t_single, metadata={'facts': (ev_p1,)})
            enc_p1 = model.encoder(ev_p1.outcome)
            ll_insample, _ = st2.program_joint_log_likelihood(
                model, t_single_m, {Port.CONDITION: ev_p1.source, Port.ACTION: ev_p1.action}, {Port.MOTHER: enc_p1}, archive=archive,
            )
            ll_loo, _ = st2.program_joint_log_likelihood(
                model, t_single_m, {Port.CONDITION: ev_p1.source, Port.ACTION: ev_p1.action}, {Port.MOTHER: enc_p1},
                archive=archive, exclude_fact=ev_p1.fact_id,
            )
            ll_base = crp.log_score(crp.mechanism(model, emp_st, ev_p1.source, ev_p1.action, kind=Port.MOTHER), enc_p1).to(dtype=torch.float64)
            torch.testing.assert_close(ll_loo, ll_base, atol=1e-5, rtol=1e-5)
            assert float(ll_loo.sum()) < float(ll_insample.sum())

            # (b) prior_structure_slots: mixed masks -> (None, None, ''); outside refs -> (None, None, ''); pure single masked -> mask+sig+stats.
            from scripts.ib_local import primal_sufficient_stats as _pss
            st_v1 = _pss.build_sufficient_stats_from_facts(model, (ev_p1,), feature_mask='action_only', structure_sig=t_ver1.structure_signature, clock=12)
            _pss.save_template_sufficient_stats(archive, 'tmpl:ver_lock', st_v1)
            sl_mixed = st2.prior_structure_slots(model, archive, [('tmpl:ver_lock', 1), ('tmpl:keep_other', 1)], (ev_p1, ev_p2))
            assert sl_mixed == (None, None, '')
            sl_impure = st2.prior_structure_slots(model, archive, [('tmpl:ver_lock', 1)], (ev_p1, ev_p2))
            assert sl_impure == (None, None, '')
            sl_pure = st2.prior_structure_slots(model, archive, [('tmpl:ver_lock', 1)], (ev_p1,))
            assert sl_pure[0] is not None and sl_pure[1] == 'action_only' and sl_pure[2] == t_ver1.structure_signature

            # (c) actual_base_state counterfactual matches ll(mechanism(base)) - ll(mechanism(without)) identically.
            base_single = crp.RelationState(
                identity=0, generation=0, version=0, index=0, slots=emp_t, stamps=emp_t, valid=emp_b,
                prior_constraints=(ev_p1,), prior_weight=0.5,
                prior_template_ids=(('tmpl:ver_lock', 1),), prior_scope='template',
                prior_sufficient_stats=st_v1, prior_feature_mask='action_only',
                prior_structure_signature=t_ver1.structure_signature, evidence_bound=True,
            )
            cf_actual = st2.measure_template_counterfactual_contributions(
                model, archive, [{'template_id': 'tmpl:ver_lock', 'version': 1}],
                incoming_evidence=ev_obs_2, base_state=base_single, ridge=0.1,
            )
            enc_o2 = model.encoder(ev_obs_2.outcome)
            ll_act_b = float(crp.log_score(crp.mechanism(model, base_single, ev_obs_2.source, ev_obs_2.action, kind=Port.MOTHER, ridge=0.1, exclude_fact=ev_obs_2.fact_id), enc_o2).mean())
            wo_clean = replace(base_single, prior_constraints=(), prior_weight=0.0, prior_template_ids=(), prior_scope='none', prior_sufficient_stats=None, prior_feature_mask=None, prior_structure_signature='')
            ll_act_wo = float(crp.log_score(crp.mechanism(model, wo_clean, ev_obs_2.source, ev_obs_2.action, kind=Port.MOTHER, ridge=0.1, exclude_fact=ev_obs_2.fact_id), enc_o2).mean())
            assert cf_actual['tmpl:ver_lock']['with_arm'] == 'actual_base_state'
            assert abs(cf_actual['tmpl:ver_lock']['marginal_delta'] - (ll_act_b - ll_act_wo)) < 1e-6

            # (d) Marginalization honesty metadata (`axis_fourth_moment_ratio`, `predictive_approx`).
            assert abs(float(info_2d['axis_fourth_moment_ratio']) - (2.0 + 2.0) / 3.0) < 1e-9
            assert info_8['axis_fourth_moment_ratio'] is None
            assert dec_meta_marg.get('predictive_approx') in ('gaussian_moment_match', 'analytical_linear_gaussian')

            # (e) Multi-structure Bayesian mixture prediction & exact mixture log_score across heterogeneous templates.
            st_keep = _pss.build_sufficient_stats_from_facts(model, (ev_p2,), feature_mask=None, structure_sig=t_keep.structure_signature, clock=13)
            _pss.save_template_sufficient_stats(archive, 'tmpl:keep_other', st_keep)
            mix_comps = st2.prior_structure_mixture(
                model, archive, [('tmpl:ver_lock', 1), ('tmpl:keep_other', 1)], (ev_p1, ev_p2), clock=14,
            )
            assert len(mix_comps) == 2
            assert {c['feature_mask'] for c in mix_comps} == {'action_only', None}
            mix_state = replace(
                base_multi,
                prior_sufficient_stats=None,
                prior_feature_mask=None,
                prior_structure_signature='',
                prior_structure_components=mix_comps,
            )
            d_mix = crp.mechanism(model, mix_state, s_q, a_q, kind=Port.MOTHER, ridge=0.1)
            assert 'mixture_components' in d_mix and len(d_mix['mixture_components']) == 2
            c0, c1 = d_mix['mixture_components']
            w0, w1 = float(c0['weight']), float(c1['weight'])
            exp_mean = w0 * c0['mean'] + w1 * c1['mean']
            exp_var = w0 * (c0['scale2'] + (c0['mean'] - exp_mean).square()) + w1 * (c1['scale2'] + (c1['mean'] - exp_mean).square())
            torch.testing.assert_close(d_mix['mean'], exp_mean, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(d_mix['scale2'], exp_var, atol=1e-5, rtol=1e-5)
            lp_mix = crp.log_score(d_mix, enc_o2)
            d_dim = float(enc_o2.shape[-1])
            lp_ref = torch.logsumexp(torch.stack([
                math.log(w0) + d_dim * crp.log_score(c0, enc_o2).double(),
                math.log(w1) + d_dim * crp.log_score(c1, enc_o2).double(),
            ], 0), 0) / d_dim
            torch.testing.assert_close(lp_mix.double(), lp_ref, atol=1e-6, rtol=1e-6)

            # (f) Offline Monte Carlo marginalization audit probe.
            mc_audit = st2.audit_transport_marginalization_mc(
                model, t_chain, {Port.CONDITION: s_q, Port.ACTION: a_q}, d_obs,
                archive=archive, ridge=0.1, num_samples=128,
            )
            assert mc_audit['audited'] is True and math.isfinite(mc_audit['ll_abs_diff']) and math.isfinite(mc_audit['mean_max_diff'])

            # (g) Evidence-contract local slice (`[:bound_evidence]`) & response_hypotheses stay consistent
            # under persistent stats, masked templates, and all-masked mixtures with len(x) > observation_directions width.
            loc_ev = Evidence(s_q, a_q, _raw_for_desired_enc(model, _baseline_prior(model, s_q, a_q) + 0.3 * torch.ones(1, enc_dim)), Port.MOTHER, True, fact_id='inline:loc_contract')
            for st_case in (
                replace(base_single, constraints=(loc_ev,)),
                replace(mix_state, constraints=(loc_ev,)),
            ):
                d_case = crp.mechanism(model, st_case, s_q, a_q, kind=Port.MOTHER, ridge=0.1)
                bn = int(d_case['bound_evidence'])
                assert bn == 1 and d_case['x'][:bn].shape[0] == 1 and d_case['y'][:bn].shape[0] == 1

            # All-masked 2-component mixture (action_only + condition_only) with >8 total rows (local + prior).
            extra_locs = tuple(
                Evidence(
                    s_q + 0.01 * (i + 1), a_q + 0.01 * (i + 1),
                    _raw_for_desired_enc(model, _baseline_prior(model, s_q + 0.01 * (i + 1), a_q + 0.01 * (i + 1)) + 0.1 * torch.ones(1, enc_dim)),
                    Port.MOTHER, True, fact_id=f'inline:loc_m_{i}',
                )
                for i in range(6)
            )
            extra_priors = tuple(
                Evidence(
                    s_q - 0.02 * (i + 1), a_q + 0.02 * (i + 1),
                    _raw_for_desired_enc(model, _baseline_prior(model, s_q - 0.02 * (i + 1), a_q + 0.02 * (i + 1)) - 0.1 * torch.ones(1, enc_dim)),
                    Port.MOTHER, True, fact_id=f'inline:pri_m_{i}',
                )
                for i in range(5)
            )
            all_mask_comps = (
                dict(template_id='tmpl:m_act', version=1, weight=0.55, feature_mask='action_only', structure_signature='sig:act', facts=extra_priors, stats=None),
                dict(template_id='tmpl:m_cond', version=1, weight=0.45, feature_mask='condition_only', structure_signature='sig:cond', facts=extra_priors, stats=None),
            )
            all_mask_state = replace(
                base_multi,
                constraints=extra_locs,
                prior_constraints=extra_priors,
                prior_weight=0.5,
                prior_sufficient_stats=None,
                prior_feature_mask=None,
                prior_structure_signature='',
                prior_structure_components=all_mask_comps,
                prior_template_ids=(('tmpl:m_act', 1), ('tmpl:m_cond', 1)),
            )
            orig_id_rev = getattr(model, 'identity_preview_revision', 0)
            try:
                for id_rev in (1, 0):
                    model.identity_preview_revision = id_rev
                    d_am = crp.mechanism(model, all_mask_state, s_q, a_q, kind=Port.MOTHER, ridge=0.1)
                    assert d_am['x'].shape[0] == 11 and d_am['kernel'].shape == (11, 11)
                    assert d_am.get('ref_feature_mask') == 'action_only'
                    if id_rev == 1:
                        assert len(d_am['fact_identities']) == 11
                    c_h, p_h, _ = crp.response_hypotheses(model, d_am)
                    assert torch.isfinite(c_h).all() and torch.isfinite(p_h).all()
                    ox_cmp, oy_cmp = crp._bound_evidence_design(
                        model, extra_locs, Port.MOTHER, False, False, feature_mask=d_am.get('ref_feature_mask'),
                    )
                    bn_am = int(d_am['bound_evidence'])
                    assert bn_am == 6
                    torch.testing.assert_close(d_am['x'][:bn_am], ox_cmp, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(d_am['y'][:bn_am], oy_cmp, atol=1e-6, rtol=1e-6)
            finally:
                model.identity_preview_revision = orig_id_rev
    finally:
        archive.close()


def test_out_of_scope_baseline_probation_comp_slot_and_mother_v2(tmp_path):
    """Verify root-cause fixes: no -10 out-of-scope penalty, probation comp_* trial slot, @安静陪伴 stripping, and umwelt_mother_v2."""
    from scripts.ib_local.mengli_harness.mengli_world_client import DshMother, policy_prompt
    from scripts.ib_local.unified_world_port import parse_mother_direction

    engine, archive = _v20_body(tmp_path / 'body_rootfix')
    st2.configure(engine, min_dl_gain_nats=0.1)
    model = engine.model
    try:
        raw_dim = int(model.memory.source.shape[-1])
        enc_dim = int(model.encoder.out_features)
        s_in = torch.zeros(1, raw_dim)
        s_in[0, 0] = 2.0
        s_out = torch.zeros(1, raw_dim)
        s_out[0, 0] = -2.0
        a_q = torch.ones(1, raw_dim) * 0.25
        y_q = _raw_for_desired_enc(model, _baseline_prior(model, s_out, a_q) + 0.1 * torch.ones(1, enc_dim))
        ev_out = Evidence(s_out, a_q, y_q, Port.MOTHER, True, fact_id='inline:ev_oos')

        # Seed 2 real grounded episodes via _add_grounded_episodes
        y_in = _raw_for_desired_enc(model, _baseline_prior(model, s_in, a_q) + 0.2 * torch.ones(1, enc_dim))
        seeded_evs = _add_grounded_episodes(engine, archive, [(s_in, a_q, y_in), (s_in + 0.05, a_q, y_in)])
        ref_ids = tuple(e.fact_id for e in seeded_evs)

        # 1. Half-space scoped template: applicable to s_in (+x0 >= 0.5), NOT applicable to s_out (-x0).
        axes = [[1.0] + [0.0] * (raw_dim - 1)]
        ports_sc, calls_sc, _ = st2.alpha_normalize_calls((
            Call(MOTHER, (Variable('c', Port.CONDITION), Variable('a', Port.ACTION)), Variable('m', Port.MOTHER)),
        ))
        t_scoped = st2.ProgramTemplate(
            template_id='tmpl:scoped_atomic',
            version=1,
            parent_id='tmpl:mediated_v0',
            role_ports=ports_sc,
            calls=calls_sc,
            scope_axes=axes,
            scope_bounds=(0.5,),
            scope_signs=(-1.0,),
            evidence_refs=ref_ids,
            dl_gain_nats=float(0.20 * len(ref_ids) * enc_dim),
            active=True,
            metadata={'lifecycle_status': 'active'},
        )
        st2.save_template(archive, t_scoped, clock=1)
        assert bool(t_scoped.applicable(s_in).all()) is True
        assert bool(t_scoped.applicable(s_out).any()) is False

        # Out-of-scope program_joint_log_likelihood must match the template-free baseline (NO -10.0 penalty!).
        enc_out = model.encoder(y_q)
        emp_t = torch.empty(0, dtype=torch.long)
        emp_b = torch.empty(0, dtype=torch.bool)
        base_st = crp.RelationState(identity=0, generation=0, version=0, index=0, slots=emp_t, stamps=emp_t, valid=emp_b, evidence_bound=True)
        ll_oos, rec_oos = st2.program_joint_log_likelihood(
            model, t_scoped, {Port.CONDITION: s_out, Port.ACTION: a_q}, {Port.MOTHER: enc_out},
            state=base_st, archive=archive, ridge=0.1,
        )
        d_base = crp.mechanism(model, base_st, s_out, a_q, kind=Port.MOTHER, ridge=0.1)
        ll_base = crp.log_score(d_base, enc_out).double()
        assert rec_oos.out_of_scope is True
        torch.testing.assert_close(ll_oos, ll_base, atol=1e-6, rtol=1e-6)

        # Counterfactual contribution for an out-of-scope template not in base_state must be unmeasured (delta == 0.0, not -10).
        cf_oos = st2.measure_template_counterfactual_contributions(
            model, archive, [{'template_id': 'tmpl:scoped_atomic', 'version': 1}],
            incoming_evidence=ev_out, base_state=base_st, ridge=0.1,
        )
        assert cf_oos['tmpl:scoped_atomic']['measured'] is False
        assert cf_oos['tmpl:scoped_atomic']['reason'] == 'out_of_scope'
        assert cf_oos['tmpl:scoped_atomic']['marginal_delta'] == 0.0

        # 2. Probation composed template gets a fair trial slot in collect_shared_prior_facts even when
        #    a high-DL atomic template fills max_facts and shares identical evidence_refs.
        t_comp_prob = replace(
            t_scoped,
            template_id='tmpl:comp_prob_trial',
            parent_id='tmpl:scoped_atomic',
            dl_gain_nats=0.0,
            metadata={
                'composed_from': ['tmpl:scoped_atomic', 'tmpl:cont_transport_value'],
                'parent_template_id': 'tmpl:scoped_atomic',
                'lifecycle_status': 'probation',
                'probation_uses': 0,
            },
        )
        st2.save_template(archive, t_comp_prob, clock=2)
        _, prov = st1.collect_shared_prior_facts(
            archive, None, base_st, max_facts=2, source_condition=s_in, include_templates=True, return_provenance=True,
        )
        tids_selected = [tid for tid, _ in prov['template_ids']]
        trial_tids = [tr.template_id for tr in prov['trial_requests']]
        assert 'tmpl:scoped_atomic' in tids_selected
        assert 'tmpl:comp_prob_trial' not in tids_selected
        assert 'tmpl:comp_prob_trial' in trial_tids

        # 2b. Probation composed template carries exact 0.0 live perturbation weight in mixture,
        #     and after promotion (mean per-dim gain ~0.25) competes commensurably with atomic (total-sum DL 120.0).
        mix_prob = st2.prior_structure_mixture(
            model, archive, [('tmpl:scoped_atomic', 1), ('tmpl:comp_prob_trial', 1)], seeded_evs, clock=3,
        )
        w_map_prob = {c['template_id']: float(c['weight']) for c in mix_prob}
        assert w_map_prob['tmpl:comp_prob_trial'] == 0.0
        assert abs(w_map_prob['tmpl:scoped_atomic'] - 1.0) < 1e-9
        st2.update_template_lifecycle_from_use(archive, 'tmpl:comp_prob_trial', 0.25, clock=4)
        st2.update_template_lifecycle_from_use(archive, 'tmpl:comp_prob_trial', 0.25, clock=5)
        mix_prom = st2.prior_structure_mixture(
            model, archive, [('tmpl:scoped_atomic', 1), ('tmpl:comp_prob_trial', 1)], seeded_evs, clock=6,
        )
        w_map_prom = {c['template_id']: float(c['weight']) for c in mix_prom}
        assert 0.05 < w_map_prom['tmpl:comp_prob_trial'] < 0.95
        assert abs(w_map_prom['tmpl:scoped_atomic'] + w_map_prom['tmpl:comp_prob_trial'] - 1.0) < 1e-9

        # 3. parse_mother_direction strips `@安静陪伴：` prefix when followed by speech, keeps standalone as 'none'.
        assert parse_mother_direction('@安静陪伴') == ('none', '', '')
        assert parse_mother_direction('@安静陪伴。') == ('none', '', '')
        assert parse_mother_direction('@安静陪伴：嗯，听到了。慢慢来。') == ('mengli', '', '嗯，听到了。慢慢来。')
        assert parse_mother_direction('@安静陪伴: Stay gentle.') == ('mengli', '', 'Stay gentle.')

        # 4. umwelt_mother_v2 policy prompt & settings (180 max_tokens, temp 1.0) registered cleanly.
        p_v2 = policy_prompt('umwelt_mother_v2')
        assert '好视角' in p_v2 and '苹果' in p_v2 and '绝不要机械套用' in p_v2
        dm = DshMother(branch_id='test-v2-branch', policy='umwelt_mother_v2')
        assert dm.settings['max_tokens'] == 180 and dm.settings['temperature'] == 1.0
    finally:
        archive.close()
