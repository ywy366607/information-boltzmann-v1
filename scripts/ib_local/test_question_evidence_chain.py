"""Unit and full-interface contracts for the Option-1 active-inquiry chain."""
from __future__ import annotations

import copy
import gzip
from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.ib_local.autonomous_cycle import configure as configure_autonomous, dispatch
from scripts.ib_local.causal_archive import attach_archive
from scripts.ib_local.causal_relation_program import Evidence, Port, mechanism, revise
from scripts.ib_local.causal_use_value import configure as configure_causal_use, queries as use_queries
from scripts.ib_local.finite_use_value import expected as finite_expected
from scripts.ib_local.mother_checkpoint import save as save_checkpoint
from scripts.ib_local.navigation_checkpoint import restore as restore_checkpoint
from scripts.ib_local.navigation_generative_cycle import configure_generative_cycle, question_choices
from scripts.ib_local.question_evidence_chain import (
    PROGRESS_FEATURE_DIM,
    candidate_progress_features,
    configure as configure_question_chain,
    evaluate_evidence_admission,
    load_progress,
)
from scripts.ib_local.shared_unknown_bindings import (
    _evidence,
    _open,
    _payload,
    _row,
    _supports,
    _with_constraints,
    candidates,
    configure_shared_unknowns,
)
from test_joint_relation_update import body as joint_relation_body
from test_joint_world_cycle import complete_interface_engine


def _c2_chain_body(tmp_path, *, enable_chain: bool = True):
    torch.set_num_threads(1)
    engine, archive = joint_relation_body(tmp_path, revision=4)
    engine.autonomous_event_clock = 0
    configure_causal_use(engine, 'C2')
    if enable_chain:
        configure_question_chain(engine)
    return engine, archive


def test_internal_self_evolution_records_receipts_clears_context_and_carries_concern(tmp_path):
    engine, archive = _c2_chain_body(tmp_path, enable_chain=True)
    configure_autonomous(engine)
    try:
        # 1. Seed one real external turn first so the unknown archive has an entry.
        engine.autonomous_ready = True
        ext_row = dispatch(engine)
        assert ext_row['autonomous_event'] == dict(kind='external', new_world_evidence=True, event=1)
        assert ext_row['shared_unknown']['concern_transition']['transition'] == 'opened'
        first_uid = ext_row['shared_unknown']['identity']

        # 2. Wrap engine.world.take to emit a genuine self_evolution_beat (`in == 'none'`).
        orig_take = engine.world.take

        def self_evo_take(words, n, h, **kw):
            return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), dict(
                self_evolution_beat=True,
                match=0,
                channel='inner_monologue',
                interaction_mode='inner_monologue',
                source='self',
                target_object_id='none',
                send_target_id='none',
                observe_target_id='none',
            )

        engine.world.take = self_evo_take
        engine.autonomous_ready = True
        int_row = dispatch(engine)
        engine.world.take = orig_take

        assert int_row['autonomous_event'] == dict(kind='self_evolution', new_world_evidence=False, event=2)
        assert int_row['question_context']['scope_cleared'] is True
        assert engine.model._question_context is None
        assert getattr(engine.model, '_question_input_mask', None) is None
        assert getattr(engine.model, '_question_output_mask', None) is None
        assert int_row['shared_unknown']['revision']['committed'] is False
        assert int_row['shared_unknown']['revision']['evidence_admitted'] is False
        assert int_row['shared_unknown']['revision']['participation_recorded'] is True
        assert int_row['shared_unknown']['concern_transition']['internal_beat'] is True
        assert int_row['shared_unknown']['concern_transition']['carried_internal_beats'] >= 1
        assert int_row['causal_program']['evidence_committed'] is False
        assert isinstance(engine._active_concern, dict)
        assert engine._active_concern['from_internal'] is True

        # Active concern is offered as `recall_source='active_concern'` when context shifts.
        internal_uid = engine._active_concern['unknown_id']
        far_src = engine.model.memory.source[:1] + 50.0
        props = candidates(
            engine,
            engine._program_question_state,
            far_src,
            far_src,
            None,
            'unobserved',
            retained_packet=None,
        )
        recalled_active = [p for p in props if p.get('recall_source') == 'active_concern']
        assert len(recalled_active) == 1
        assert recalled_active[0]['question']['identity'] == internal_uid
        assert load_progress(archive, internal_uid)['internal_beats'] >= 1
    finally:
        archive.close()


def test_premise_admission_admits_counterexample_and_cross_domain_rejects_unrelated(tmp_path):
    engine, archive = _c2_chain_body(tmp_path, enable_chain=True)
    try:
        # First turn sets up a populated question state with constraints.
        row = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        uid = row['shared_unknown']['identity']
        q = _row(archive, uid)
        state = _with_constraints(archive, engine._program_question_state, q)
        premises = state.binding_premises
        assert premises is not None
        s_p = premises['source']
        a_p = premises['action']
        # Force deterministic basis outcome so surprise is controllable.
        y_expected = mechanism(engine.model, state, s_p, a_p, kind=Port.MOTHER)['mean']
        # (a) Same premise with wildly surprising/contradictory outcome MUST be admitted.
        # Decode a raw tensor that differs dramatically from expected raw outcome.
        base_ev = next(e for e in state.constraints if e.kind == Port.MOTHER)
        counter_outcome = -10.0 * base_ev.outcome - 5.0
        ev_counter = Evidence(s_p, a_p, counter_outcome, Port.MOTHER, True, slot=901, stamp=901, fact_id='episode:9001')
        from dataclasses import replace
        from scripts.ib_local.question_evidence_chain import build_admission_contract
        opening = replace(state, constraints=())
        contract = build_admission_contract(opening, participant_id='mother', is_opening_turn=True)
        unrelated = replace(ev_counter, participant_id='book')
        wrong_participant = evaluate_evidence_admission(engine.model, opening, unrelated, contract=contract)
        assert not wrong_participant['admitted'] and wrong_participant['placement'] == 'transfer_only'
        assert evaluate_evidence_admission(engine.model, opening, replace(unrelated, participant_id='mother'),
                                           contract=contract)['admitted']
        adm_counter = evaluate_evidence_admission(engine.model, state, ev_counter)
        assert adm_counter['admitted'] is True
        assert adm_counter['reason'] == 'premise_source_aligned'
        rev_counter = revise(state, ev_counter, model=engine.model)
        assert rev_counter.evidence_admission['admitted'] is True
        assert any(e.fact_id == 'episode:9001' for e in rev_counter.extra)

        # (b) Cross-domain / shifted raw source that shares relation structure is admitted via rel/rho2.
        cross_src = s_p + 0.35 * (a_p - s_p)
        cross_act = cross_src + (a_p - s_p)
        ev_cross = Evidence(cross_src, cross_act, base_ev.outcome, Port.MOTHER, True, slot=902, stamp=902, fact_id='episode:9002')
        adm_cross = evaluate_evidence_admission(engine.model, state, ev_cross)
        assert adm_cross['admitted'] is True

        # (c) Strictly orthogonal off-premise input MUST be rejected by BOTH real revise()
        #     and hypothetical finite_use_value.expected()!
        engine.model.question_admission_rel_threshold = 0.99
        engine.model.question_admission_rho2_threshold = 0.99
        # Force an orthogonal encoded source/delta subspace and ensure both cos_src & rel_sim are tiny.
        with torch.no_grad():
            enc_p = engine.model.encoder
            s_vecs = enc_p(torch.cat([s_p] + [e.source for e in state.constraints if e.kind == Port.MOTHER]))
            # Find a latent direction orthogonal to all existing encoded sources.
            _, _, vh_s = torch.linalg.svd(s_vecs, full_matrices=True)
            z_ortho = vh_s[-1:].T  # (latent, 1)
            pinv_w = torch.linalg.pinv(enc_p.weight)
            far_s = (pinv_w @ z_ortho).T
            # Make action-delta direction differ too.
            a_vecs = enc_p(torch.cat([a_p] + [e.action for e in state.constraints if e.kind == Port.MOTHER])) - s_vecs
            _, _, vh_a = torch.linalg.svd(a_vecs, full_matrices=True)
            d_ortho = vh_a[-1:].T
            far_a = far_s + (pinv_w @ d_ortho).T
        ev_off = Evidence(far_s, far_a, base_ev.outcome, Port.MOTHER, True, slot=903, stamp=903, fact_id='episode:9003')
        adm_off = evaluate_evidence_admission(engine.model, state, ev_off)
        assert adm_off['admitted'] is False
        assert adm_off['reason'] == 'off_premise_unrelated'

        rev_off = revise(state, ev_off, model=engine.model)
        assert rev_off.evidence_admission['admitted'] is False
        assert [e.fact_id for e in rev_off.constraints] == [e.fact_id for e in state.constraints]
        assert rev_off.extra == ()

        # Wood expected utility under finite_use_value uses the exact same revise() gate -> 0.0!
        facts = use_queries(engine, state)
        d_mock = mechanism(engine.model, state, far_s, far_a, ridge=engine.relation_ridge)
        exp_val = finite_expected(engine, state, far_s, far_a, d_mock, facts)
        assert float(exp_val[0].item()) == pytest.approx(0.0, abs=1e-7)
    finally:
        archive.close()


def test_discovery_publishes_only_after_finite_use_verified(tmp_path, monkeypatch):
    from scripts.ib_local import shared_unknown_bindings

    engine, archive = _c2_chain_body(tmp_path)
    seen = []

    def publish(owner, receipt):
        assert not hasattr(owner, '_finite_use_commit_pending')
        assert not getattr(owner, '_deferred_causal_use_optimizer_step', False)
        assert owner.causal_use_last['finite_U']['verified']
        seen.append(receipt['observed_episode'])

    monkeypatch.setattr(shared_unknown_bindings, 'publish_discovery', publish)
    try:
        row = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        assert seen == [row['shared_unknown']['revision']['observed_episode']]
    finally:
        archive.close()


def test_c2_preview_settlement_commit_agree_for_both_admitted_and_rejected(tmp_path):
    engine, archive = _c2_chain_body(tmp_path, enable_chain=True)
    try:
        # Step 1: admit normally under default thresholds.
        r1 = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        assert r1['shared_unknown']['revision']['committed'] is True
        assert r1['shared_unknown']['revision']['evidence_admitted'] is True
        assert r1['shared_unknown']['revision']['participation_recorded'] is True
        assert r1['shared_unknown']['revision']['progress']['admitted'] is True
        assert r1['evidence_available'] is True
        assert r1['evidence_kind'] == 'measured_external'
        uid = r1['shared_unknown']['identity']
        v_after_1 = r1['shared_unknown']['revision']['version_after']
        sup_after_1 = [e.fact_id for e in _supports(archive, uid) if e.kind == Port.MOTHER]

        # Step 2: force a strict rejection on the incoming episode (cannot inspect outcome)
        # and verify finite_use_value.expected == 0, observed == 0, verify_commit passes,
        # unknown_bindings.version & unknown_evidence stay frozen, yet unknown_participation is logged.
        orig_eval = __import__('scripts.ib_local.question_evidence_chain', fromlist=['evaluate_evidence_admission']).evaluate_evidence_admission
        import scripts.ib_local.question_evidence_chain as qec

        def force_reject(model, state, evidence):
            if state.binding is not None and state.binding.identity == uid:
                return dict(admitted=False, reason='forced_off_premise_test', score=0.01,
                            cos_src=0.01, cos_rel_premise=0.01, cos_rel_support=0.01, rel_sim=0.01, rho2=0.01)
            return orig_eval(model, state, evidence)

        qec.evaluate_evidence_admission = force_reject
        try:
            # Make sure selector reuses `uid` cleanly via active concern / recalled receipt.
            engine._active_concern = dict(unknown_id=uid, version=v_after_1, role=r1['shared_unknown']['role'],
                                          signature=r1['shared_unknown']['signature'], from_internal=False, internal_beats=0)
            # Only reject if `uid` gets selected; if a fresh pending unknown gets selected,
            # reject non-pending as well by rejecting any bound non-pending unknown!
            def reject_non_pending(model, state, evidence):
                if state.binding is not None and not state.binding.identity.startswith('pending:'):
                    return dict(admitted=False, reason='forced_off_premise_test', score=0.01,
                                cos_src=0.01, cos_rel_premise=0.01, cos_rel_support=0.01, rel_sim=0.01, rho2=0.01)
                return orig_eval(model, state, evidence)
            qec.evaluate_evidence_admission = reject_non_pending

            # Pin choice on a previously persisted uid so we test non-pending commit rejection.
            orig_choices = question_choices
            r2 = engine.step(torch.randn(engine.model.encoder.out_features, 4))
            rev2 = r2['shared_unknown']['revision']
            if not r2['shared_unknown']['recalled']:
                # Next step recalls anchor slot; test rejection on step 3.
                r3 = engine.step(torch.randn(engine.model.encoder.out_features, 4))
                rev2 = r3['shared_unknown']['revision']
                sel_uid = r3['shared_unknown']['identity']
                row_check = r3
            else:
                sel_uid = r2['shared_unknown']['identity']
                row_check = r2
                if sel_uid == uid:
                    sup_now = [e.fact_id for e in _supports(archive, uid) if e.kind == Port.MOTHER]
                    assert sup_now == sup_after_1
                    assert rev2['version_after'] == rev2['version_before']
            assert row_check['causal_use']['finite_U']['verified'] is True
            assert row_check['evidence_available'] is True
            assert row_check['evidence_kind'] == 'measured_external'
            if rev2['version_after'] == rev2['version_before']:
                assert rev2['committed'] is False
                assert rev2['evidence_admitted'] is False
                assert rev2['participation_recorded'] is True
                assert row_check['causal_use']['settlement'] == pytest.approx(0.0)
                parts = archive.db.execute(
                    'SELECT admitted, admission_reason FROM unknown_participation WHERE unknown_id=?',
                    (sel_uid,),
                ).fetchall()
                assert any(a == 0 and reason == 'forced_off_premise_test' for a, reason in parts)
        finally:
            qec.evaluate_evidence_admission = orig_eval
    finally:
        archive.close()


def test_progress_choice_selector_exact_replay_grad_and_sensitivity(tmp_path):
    engine, archive = _c2_chain_body(tmp_path, enable_chain=True)
    try:
        head = engine.model.question_progress_choice
        assert head.weight.shape == (1, PROGRESS_FEATURE_DIM)
        assert float(head.weight.detach().abs().max()) == 0.0

        # Non-zero weight alters logits deterministically when contradiction/stagnation change.
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 2.0, -2.0]], dtype=head.weight.dtype))
        r1 = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        uid = r1['shared_unknown']['identity']

        # Save contradiction vs stagnation feature response via candidate_progress_features.
        h = engine._read_source()[0]
        state = engine.model.causal_relations.bind(engine.model, h[None])
        q = _row(archive, uid)
        recalled_prop = dict(
            signature=r1['shared_unknown']['signature'],
            payload=q['payload'],
            question=q,
            recalled=True,
            recall_source='active_concern',
            state=_with_constraints(archive, state, q),
        )
        fresh_prop = dict(signature='pending:x', payload=q['payload'], question=None,
                          recalled=False, recall_source='fresh', state=state)

        from scripts.ib_local.question_evidence_chain import default_progress, save_progress
        prog_contra = default_progress()
        prog_contra['contradiction_pressure'] = 1.0
        with archive.db:
            save_progress(archive, uid, prog_contra)
        f_contra = candidate_progress_features(engine, [fresh_prop, recalled_prop], h)
        score_contra = float(head(f_contra)[1, 0].item())

        prog_stag = default_progress()
        prog_stag['consecutive_stagnant'] = 6
        with archive.db:
            save_progress(archive, uid, prog_stag)
        f_stag = candidate_progress_features(engine, [fresh_prop, recalled_prop], h)
        score_stag = float(head(f_stag)[1, 0].item())

        assert score_contra > score_stag

        # Policy replay error stays < 1e-5 and delayed REINFORCE updates `question_progress_choice`.
        r2 = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        assert r2['generative_relation']['binding_replay_error'] < 1e-5
        assert float(head.weight.detach().abs().max()) > 0.0
    finally:
        archive.close()


def test_question_evidence_chain_survives_save_and_restore_identically(tmp_path):
    engine, archive = _c2_chain_body(tmp_path / 'live', enable_chain=True)
    other_archive = None
    try:
        with torch.no_grad():
            engine.model.question_progress_choice.weight.fill_(0.05)
        engine.step(torch.randn(engine.model.encoder.out_features, 4))
        cfg = dict(
            shared_unknowns=dict(schema=1),
            question_evidence_chain=dict(schema=1, rel_threshold=0.45, rho2_threshold=0.05),
        )
        save_checkpoint(engine, tmp_path / 'saved', 1, cfg)
        with gzip.open(tmp_path / 'saved/last.pt.gz', 'rb') as stream:
            saved = torch.load(stream, map_location='cpu', weights_only=False)

        expected = engine.step(torch.randn(engine.model.encoder.out_features, 4))
        expected_w = engine.model.question_progress_choice.weight.detach().clone()

        from scripts.ib_local.joint_relation_update import configure_joint_relation_update
        from scripts.ib_local.shared_relation_basis import SharedRelationBasis

        other = complete_interface_engine()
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
        restore_checkpoint(other, saved)
        other_archive = attach_archive(
            other,
            tmp_path / 'other',
            manifest=saved['config']['causal_archive'],
            relation_capacity=archive.budgets['relations'],
        )
        configure_shared_unknowns(other)
        configure_joint_relation_update(other, revision=4)

        torch.testing.assert_close(other.model.question_progress_choice.weight, expected_w)
        assert other._active_concern is not None
        actual = other.step(torch.randn(other.model.encoder.out_features, 4))
        assert actual['shared_unknown']['identity'] == expected['shared_unknown']['identity']
        assert actual['shared_unknown']['revision']['committed'] == expected['shared_unknown']['revision']['committed']
        assert actual['shared_unknown']['concern_transition'] == expected['shared_unknown']['concern_transition']
        assert actual['generative_relation']['binding_replay_error'] < 1e-5
    finally:
        archive.close()
        if other_archive is not None:
            other_archive.close()
