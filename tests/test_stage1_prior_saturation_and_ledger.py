"""Tests for Sprint 1: dec_in credit preservation, shared-prior saturation, use_ledger, and forward utility B_j."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import torch

from scripts.ib_local import epistemic_value_reference as ev
from scripts.ib_local import finite_use_value as fuv
from scripts.ib_local import gaze_pointer as gp_mod
from scripts.ib_local import stage1_prior_and_ledger as st1
from scripts.ib_local.causal_relation_program import Evidence, Port, RelationState, log_score, mechanism, revise
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body


def test_gaze_pending_ledger_never_self_evicts_dec_in_after_64_dec_out(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        gp = gp_mod.configure(engine)
        cues = [
            {'object_id': 'mother', 'kind': 'mother', 'has_unread': False, 'unread_count': 0, 'unread_bytes': 0},
            {'object_id': 'book', 'kind': 'book', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
        ]
        # Fill and settle > _max_pending_ledger (64) output decisions, reproducing r2 cycle 11827+.
        for i in range(70):
            dec_out = gp.select_action_recipients(engine, cues, rng=engine.rng)
            res = gp.settle_decision_credit(
                dec_out['decision_id'],
                settlement_id=f'settle-out-{i}',
                measured_value=0.02,
                evidence_kind='measured_external',
            )
            assert res['application_status'] in ('applied', 'baseline_only_unsampled')

        dec_in = gp.select_attention_sequence(engine, cues, rng=engine.rng)
        did_in = dec_in['decision_id']
        assert did_in in gp._pending_ledger
        settled_in = gp.settle_decision_credit(
            did_in,
            settlement_id='settle-in-latest',
            measured_value=0.05,
            evidence_kind='measured_external',
        )
        assert settled_in['application_status'] != 'missing_decision'
        assert settled_in['application_status'] in ('applied', 'baseline_only_unsampled')
    finally:
        archive.close()


def _make_evidence(model, slot: int, stamp: int, s: torch.Tensor, a: torch.Tensor, y: torch.Tensor):
    return Evidence(
        source=s.reshape(1, -1),
        action=a.reshape(1, -1),
        outcome=y.reshape(1, -1),
        kind=Port.MOTHER,
        observed=True,
        slot=slot,
        stamp=stamp,
        encoded=False,
        fact_id=f'episode:{slot + 100}',
        participant_id='mother',
    )


def test_shared_prior_saturation_matches_batched_and_saturates_familiar_replies(tmp_path):
    torch.manual_seed(42)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st1.configure(engine, prior_weight=0.5, max_prior_facts=8)
        m = engine.model.memory
        dim = m.source.shape[-1]

        # Familiar linear relationship in encoder space: outcome = 1.5 * source + 0.5 * action
        s_base = torch.randn(1, dim) * 0.4
        a_base = torch.randn(1, dim) * 0.4
        prior_evs = []
        for idx in range(6):
            s_i = s_base + torch.randn(1, dim) * 0.02
            a_i = a_base + torch.randn(1, dim) * 0.02
            with torch.no_grad():
                y_i = 1.2 * s_i + 0.3 * a_i
            prior_evs.append(_make_evidence(engine.model, idx, idx + 1, s_i, a_i, y_i))

        # Single familiar fact inside a brand-new unknown pocket.
        s_fam = s_base + torch.randn(1, dim) * 0.015
        a_fam = a_base + torch.randn(1, dim) * 0.015
        y_fam = 1.2 * s_fam + 0.3 * a_fam
        fam_fact = _make_evidence(engine.model, 10, 101, s_fam, a_fam, y_fam)

        # Second redundant familiar incoming example (like "I" -> fixed Mother reply).
        s_fam2 = s_base + torch.randn(1, dim) * 0.015
        a_fam2 = a_base + torch.randn(1, dim) * 0.015
        y_fam2 = 1.2 * s_fam2 + 0.3 * a_fam2
        fam_incoming = _make_evidence(engine.model, 11, 102, s_fam2, a_fam2, y_fam2)

        base_state = engine.model.causal_relations.state(0)
        st_empty = replace(
            base_state,
            constraints=(fam_fact,),
            evidence_bound=True,
            prior_constraints=(),
            prior_weight=0.0,
        )
        st_shared = replace(st_empty, prior_constraints=tuple(prior_evs), prior_weight=0.5)

        # Verify unbatched score_scope == batched_context_scores to 1e-5.
        unbatched = fuv.score_scope(engine, st_shared, (fam_fact,))
        ctx = ev.from_body(engine, st_shared, (fam_fact,))
        batched = ev.batched_context_scores(engine.model, [ctx], ridge=engine.relation_ridge)[0]
        torch.testing.assert_close(unbatched, batched, rtol=1e-4, atol=1e-5)

        # Compare marginal gain of adding familiar redundant evidence under empty vs shared prior.
        with torch.no_grad():
            before_empty = fuv.score_scope(engine, st_empty, (fam_fact,))
            after_empty = fuv.score_scope(engine, revise(st_empty, fam_incoming, model=engine.model), (fam_fact,))
            gain_empty = float((after_empty - before_empty).mean())

            before_shared = fuv.score_scope(engine, st_shared, (fam_fact,))
            after_shared = fuv.score_scope(engine, revise(st_shared, fam_incoming, model=engine.model), (fam_fact,))
            gain_shared = float((after_shared - before_shared).mean())

        assert gain_empty > 0.01
        assert gain_shared < 0.25 * gain_empty

        # Now check that an informative new example on a novel local pattern keeps higher relative value.
        s_nov = -s_base * 1.5 + torch.randn(1, dim) * 0.3
        a_nov = -a_base * 1.5 + torch.randn(1, dim) * 0.3
        y_nov = -1.5 * s_nov + 0.8 * a_nov
        nov_fact = _make_evidence(engine.model, 12, 103, s_nov, a_nov, y_nov)
        nov_inc = _make_evidence(engine.model, 13, 104, s_nov + 0.01, a_nov + 0.01, y_nov)
        st_nov = replace(st_shared, constraints=(nov_fact,))
        with torch.no_grad():
            gain_nov = float((
                fuv.score_scope(engine, revise(st_nov, nov_inc, model=engine.model), (nov_fact,))
                - fuv.score_scope(engine, st_nov, (nov_fact,))
            ).mean())
        assert gain_nov > gain_shared
    finally:
        archive.close()


def test_forward_utility_snapshots_pre_outcome_dedup_unmeasured_and_restore(tmp_path):
    torch.manual_seed(7)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st1.configure(engine, prior_weight=0.5, forward_window=10)
        m = engine.model.memory
        dim = m.source.shape[-1]

        # Populate 3 real observed episodes in memory & archive.
        eids = []
        evs = []
        for idx in range(3):
            s = torch.ones(1, dim) * (0.2 + 0.05 * idx)
            a = torch.ones(1, dim) * 0.1
            y = 1.5 * s + 0.2 * a
            slot = idx
            m.occupied[slot] = True
            m.count[slot] = 1
            m.last_write[slot] = idx + 10
            m.source[slot].copy_(s[0])
            m.action[slot].copy_(a[0])
            m.mother_next[slot].copy_(y[0])
            m.mother_valid[slot] = True
            m.mother_stamp[slot] = idx + 10
            archive.sync()
            eid = int(archive.hot[str(slot)]['id'])
            eids.append(eid)
            evs.append(Evidence(s, a, y, Port.MOTHER, True, slot=slot, stamp=idx + 10, fact_id=f'episode:{eid}', participant_id='mother'))

        # Record a forward snapshot at clock=50: base=[], revised=[evs[0]], future arrivals are evs[1] & evs[2].
        st1.record_forward_snapshot(
            engine,
            revision_id='rev-1',
            unknown_id='unknown:1',
            participant_id='mother',
            premise_hash='hash-abc',
            base_facts=(),
            revised_facts=(evs[0],),
            prior_facts=(),
            prior_weight=0.5,
            current_clock=50,
        )

        # Missing both premise_hash and admission_contract MUST NOT score blindly across participant topics!
        no_contract = st1.score_forward_snapshots_on_arrival(
            engine, incoming_evidence=evs[1], event_id=evs[1].fact_id, participant_id='mother', current_clock=52,
        )
        assert no_contract == []

        # Own episode (evs[0]) MUST NOT be admitted to score its own revision!
        own_res = st1.score_forward_snapshots_on_arrival(
            engine, incoming_evidence=evs[0], event_id=evs[0].fact_id, participant_id='mother', current_clock=52,
            premise_hash='hash-abc',
        )
        assert own_res == []

        # New episode evs[1] arrives at clock=52 with matching contract -> scored once and deduplicated on repeat!
        scored = st1.score_forward_snapshots_on_arrival(
            engine, incoming_evidence=evs[1], event_id=evs[1].fact_id, participant_id='mother', current_clock=52,
            premise_hash='hash-abc',
        )
        assert len(scored) == 1
        assert scored[0]['observations'] == 1
        dup = st1.score_forward_snapshots_on_arrival(
            engine, incoming_evidence=evs[1], event_id=evs[1].fact_id, participant_id='mother', current_clock=53,
            premise_hash='hash-abc',
        )
        assert dup == []

        # Create a second snapshot with zero arrivals before expiration -> must become 'unmeasured', NOT 'settled_zero'.
        st1.record_forward_snapshot(
            engine,
            revision_id='rev-unmeasured',
            unknown_id='unknown:2',
            participant_id='mother',
            premise_hash='hash-def',
            base_facts=(),
            revised_facts=(evs[0],),
            prior_facts=(),
            prior_weight=0.5,
            current_clock=52,
        )
        # Advance clock past expire_clock (52 + 10 = 62 -> clock 70)
        st1.score_forward_snapshots_on_arrival(
            engine, incoming_evidence=evs[2], event_id=evs[2].fact_id, participant_id='mother', current_clock=70,
        )
        row_u = archive.db.execute(
            "SELECT status, weight_sum FROM forward_utility_snapshots WHERE revision_id='rev-unmeasured'"
        ).fetchone()
        row_1 = archive.db.execute(
            "SELECT status, weight_sum FROM forward_utility_snapshots WHERE revision_id='rev-1'"
        ).fetchone()
        assert row_u == ('unmeasured', 0.0)
        assert row_1[0] in ('settled_pos', 'settled_zero', 'settled_neg')
        assert row_1[1] == 1.0

        # Record a use_ledger row and verify SQLite backup snapshot roundtrip preserves both tables.
        st1.record_use_ledger(
            archive,
            use_id='use:1', created_clock=70, source_event_ids=('event:10',), action_id='action:1',
            reply_to_action_id='action:1', unknown_id='unknown:1', relation_id=1, relation_version=1,
            program_id=None, program_version=None, premise_hash='hash-abc', coord_ver='c1',
            used_at_decision='dec_in:1', policy_version=1, retrieved=True, altered_decision=True,
            prediction_before_norm=0.1, prediction_after_norm=0.3, observed_target_ids=(evs[1].fact_id,),
            settlement_id='settlement:1', measurement_status='settled_pos', external_bytes=64,
        )
        snap_dir = tmp_path / 'snap_out'
        manifest = archive.checkpoint(snap_dir)
        from pathlib import Path
        assert Path(manifest['snapshot']).exists()
        from scripts.ib_local.causal_archive import CausalArchive
        b = manifest['budgets']
        restored = CausalArchive(
            engine,
            tmp_path / 'restored_dir',
            manifest=manifest,
            episode_capacity=b['episodes'],
            relation_capacity=b['relations'],
            max_bytes=b['max_bytes'],
        )
        try:
            assert restored.db.execute("SELECT COUNT(*) FROM use_ledger").fetchone()[0] == 1
            assert restored.db.execute("SELECT status FROM forward_utility_snapshots WHERE revision_id='rev-1'").fetchone()[0] == row_1[0]
        finally:
            restored.close()
    finally:
        archive.close()


def test_stage1_prior_provenance_participant_isolation_and_premise_contract(tmp_path):
    torch.manual_seed(13)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st1.configure(engine, prior_weight=0.5, forward_window=10)
        m = engine.model.memory
        dim = m.source.shape[-1]

        evs = []
        for idx in range(3):
            s = torch.ones(1, dim) * (0.2 + 0.05 * idx)
            a = torch.ones(1, dim) * 0.1
            y = 1.2 * s + 0.3 * a
            slot = idx
            m.occupied[slot] = True
            m.count[slot] = 1
            m.last_write[slot] = 20 + idx
            m.source[slot].copy_(s[0])
            m.action[slot].copy_(a[0])
            m.mother_next[slot].copy_(y[0])
            m.mother_valid[slot] = True
            m.mother_stamp[slot] = 20 + idx
            archive.sync()
            eid = int(archive.hot[str(slot)]['id'])
            evs.append(Evidence(s, a, y, Port.MOTHER, True, slot=slot, stamp=20 + idx, fact_id=f'episode:{eid}', participant_id='mother'))

        with archive.db:
            archive.db.execute(
                'INSERT OR REPLACE INTO unknown_bindings VALUES (?,?,?,?,?,?)',
                ('u_stranger', 'sig_s', json.dumps({'participant_id': 'stranger'}), 1, 1, None),
            )
            archive.db.execute(
                'INSERT OR REPLACE INTO unknown_bindings VALUES (?,?,?,?,?,?)',
                ('u_mother', 'sig_m', json.dumps({'participant_id': 'mother'}), 1, 1, None),
            )
            archive.db.execute('INSERT OR REPLACE INTO unknown_turns VALUES (?,?,?)', (int(evs[0].fact_id.split(':')[1]), 'u_stranger', 0))
            archive.db.execute('INSERT OR REPLACE INTO unknown_turns VALUES (?,?,?)', (int(evs[1].fact_id.split(':')[1]), 'u_stranger', 1))
            archive.db.execute('INSERT OR REPLACE INTO unknown_turns VALUES (?,?,?)', (int(evs[2].fact_id.split(':')[1]), 'u_mother', 0))

        base_state = engine.model.causal_relations.state(0)
        facts_iso, prov = st1.collect_shared_prior_facts(
            archive,
            engine.model.causal_relations,
            base_state,
            participant_id='mother',
            max_facts=8,
            return_provenance=True,
            allow_generic_fallback=False,
        )
        assert tuple(e.fact_id for e in facts_iso) == (evs[2].fact_id,)
        assert prov['prior_scope'] == 'participant_matched'

        # Premise contract filtering in score_forward_snapshots_on_arrival
        st1.record_forward_snapshot(
            engine,
            revision_id='rev-prem-match',
            unknown_id='u_mother',
            participant_id='mother',
            premise_hash='hash-match',
            base_facts=(),
            revised_facts=(evs[0],),
            prior_facts=(),
            prior_weight=0.5,
            current_clock=50,
        )
        st1.record_forward_snapshot(
            engine,
            revision_id='rev-prem-other',
            unknown_id='u_mother',
            participant_id='mother',
            premise_hash='hash-other',
            base_facts=(),
            revised_facts=(evs[0],),
            prior_facts=(),
            prior_weight=0.5,
            current_clock=50,
        )
        res = st1.score_forward_snapshots_on_arrival(
            engine,
            incoming_evidence=evs[1],
            event_id=evs[1].fact_id,
            participant_id='mother',
            current_clock=52,
            premise_hash='hash-match',
        )
        assert [r['revision_id'] for r in res] == ['rev-prem-match']

        # Cross-SGD-step forward evaluation: normal encoder weight update must NOT block future scoring!
        with torch.no_grad():
            engine.model.encoder.weight.add_(0.02)
        res_cross = st1.score_forward_snapshots_on_arrival(
            engine,
            incoming_evidence=evs[2],
            event_id=evs[2].fact_id,
            participant_id='mother',
            current_clock=54,
            premise_hash='hash-match',
        )
        assert [r['revision_id'] for r in res_cross] == ['rev-prem-match']
        assert res_cross[0]['eval_coord_mode'] == 'same_eval_coord_recomputed'

        # Settlement idempotency helper
        st1.record_use_ledger(
            archive,
            use_id='use:idem', created_clock=55, source_event_ids=('event:1',),
            action_id='act:1', reply_to_action_id='act:1', unknown_id='u_mother',
            relation_id=1, relation_version=1, program_id=None, program_version=None,
            premise_hash='hash-match', coord_ver='c1', used_at_decision='dec:1',
            policy_version=1, retrieved=True, altered_decision=False,
            prediction_before_norm=0.1, prediction_after_norm=0.2,
            observed_target_ids=(evs[2].fact_id,), settlement_id='settle-idem-1',
            measurement_status='settled_pos', realized_gain_nats=0.1,
        )
        assert st1.has_use_ledger_settlement(archive, 'settle-idem-1') is True
        assert st1.has_use_ledger_settlement(archive, 'settle-missing') is False

        # Cross-concern evaluation admission admits explicit transfer relations and rejects unrelated topics.
        c_parent = st1.build_evaluation_admission_record('mother', 'mother', 'u_p', 11)
        c_child_transfer = st1.build_evaluation_admission_record('mother', 'mother', 'u_c', 12, transfer_prior_relation=11)
        c_unrelated = st1.build_evaluation_admission_record('mother', 'mother', 'u_other', 99)
        ok_tr, mode_tr = st1.admission_contract_matches(c_parent, c_child_transfer)
        ok_un, _ = st1.admission_contract_matches(c_parent, c_unrelated)
        assert ok_tr is True and mode_tr == 'explicit_transfer_relation'
        assert ok_un is False
    finally:
        archive.close()
