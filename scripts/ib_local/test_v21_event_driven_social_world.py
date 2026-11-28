"""Comprehensive tests for MengLi v21:
Event-Driven Attention, Expression, and Social World.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.ib_local import alif_executive, gaze_pointer as gp_mod
from scripts.ib_local.event_world_ledger import (
    ActionPlan,
    AttentionPlan,
    CreditReceipt,
    MembraneBatch,
    MembraneSpan,
)
from scripts.ib_local.mengli_harness.family_provider import FamilyCaregiver
from scripts.ib_local.mengli_harness.mengli_world_client import DshMother
from scripts.ib_local.unified_world_port import UnifiedWorldPort
from scripts.ib_local.world_learning_cycle import (
    event_world_step,
    observed_pieces,
    observed_pieces_from_spans,
    settle_sources_by_event,
)
from test_unified_world_port import FakeBaseWorld
from scripts.ib_local.test_v20_dialogue_and_admission import _ToolLoopTransport, _v20_body


def _make_v21_port(
    tmp_path: Path,
    *,
    scripted_replies: list[str] | None = None,
    book_text: str = 'Balloons rise when filled with light warm air. ' * 200,
    with_parent: bool = False,
):
    transport = _ToolLoopTransport()
    if scripted_replies:
        transport.scripted_replies.extend(scripted_replies)
    caregiver = FamilyCaregiver(DshMother(branch_id='v21-test', transport=transport))
    base = FakeBaseWorld(book_text)
    port = UnifiedWorldPort(base, caregiver=caregiver, mother_cooldown=0, mirror_ratio=1.0, auto_commit=True)
    if with_parent:
        port.presence_roster['parent'] = dict(kind='parent', label='爸爸', description='爸爸实时陪伴与对话')
    adapter = port.attach_event_world_v21()
    return port, adapter, base, transport


def test_poll_visible_cues_consume_zero_api_and_book_cursor_invariant(tmp_path: Path):
    """Observation (`poll_arrivals`, `visible_cues`, `consume`) makes 0 API calls and never flips book."""
    port, adapter, base, transport = _make_v21_port(tmp_path, scripted_replies=['不应该被调用'])
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp_mod.configure(engine)
        cursor0 = base.cursor
        secret_text = '红气球飞到树梢上了。'
        ev = adapter.commit_external_message(
            producer_id='mother',
            text=secret_text,
            available_at=1.0,
        )

        # Polling and inspecting cues make 0 API calls and leak 0 body text in cues.
        arrived = adapter.poll_arrivals(now=2.0)
        assert isinstance(arrived, list)
        cues = adapter.visible_cues(now=2.0)
        assert len(transport.calls) == 0
        mother_cue = next(c for c in cues if c['object_id'] == 'mother')
        assert mother_cue['unread_count'] == 1
        assert secret_text not in repr(cues)

        # Even if MengLi skips reading for an internal wait step, unread stays persistent.
        empty_batch = adapter.consume(AttentionPlan(selected_object_ids=()), now=2.5)
        assert empty_batch.empty is True
        assert [e.event_id for e in adapter.store.unread_events_for('mengli', 'mother', 2.6)] == [ev.event_id]

        # Reading Mother consumes her bytes without advancing book cursor or calling API.
        batch = adapter.consume(AttentionPlan(selected_object_ids=('mother',)), budget_bytes=256, now=3.0)
        assert len(transport.calls) == 0
        assert base.cursor == cursor0
        assert batch.empty is False
        assert bytes(batch.payload).decode('utf-8').strip() == secret_text
        assert adapter.store.unread_events_for('mengli', 'mother', 3.1) == []

        # Revisit restores the exact message without network cost.
        revisit_batch = adapter.consume(
            AttentionPlan(selected_object_ids=(), revisit_event_ids=(ev.event_id,)),
            budget_bytes=256,
            now=3.2,
        )
        assert revisit_batch.empty is False
        assert revisit_batch.spans[0].exposure_kind == 'revisit'
        assert bytes(revisit_batch.payload).decode('utf-8').strip() == secret_text
        assert len(transport.calls) == 0
    finally:
        archive.close()


def test_future_leakage_blocked_by_available_at(tmp_path: Path):
    """Events with `available_at > now` cannot be polled, cued, or consumed early."""
    port, adapter, _, _ = _make_v21_port(tmp_path)
    ev = adapter.commit_external_message(
        producer_id='mother',
        text='未来的消息。',
        available_at=200.0,
    )
    assert adapter.poll_arrivals(now=100.0) == []
    cues_early = adapter.visible_cues(now=100.0)
    mother_early = next(c for c in cues_early if c['object_id'] == 'mother')
    assert mother_early['unread_count'] == 0
    batch_early = adapter.consume(AttentionPlan(selected_object_ids=('mother',)), now=100.0)
    assert batch_early.empty is True

    # Once world clock reaches `available_at`, event is visible and consumable.
    adapter.poll_arrivals(now=200.0)
    cues_ready = adapter.visible_cues(now=200.0)
    mother_ready = next(c for c in cues_ready if c['object_id'] == 'mother')
    assert mother_ready['unread_count'] == 1
    assert ev.event_id in mother_ready['unread_event_ids']
    batch_ready = adapter.consume(AttentionPlan(selected_object_ids=('mother',)), now=200.0)
    assert bytes(batch_ready.payload).decode('utf-8').strip() == '未来的消息。'


def test_sequential_multi_select_stop_budget_and_dynamic_object_extension(tmp_path: Path):
    """Sequential STOP selector computes exact path logp, obeys budget, and shares parameters dynamically."""
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        gp = gp_mod.configure(engine)
        n_params_before = sum(p.numel() for p in gp.parameters())
        cues = [
            {'object_id': 'mother', 'kind': 'caregiver', 'has_unread': True, 'unread_count': 2, 'unread_bytes': 48},
            {'object_id': 'book', 'kind': 'book', 'has_unread': False, 'unread_count': 0, 'unread_bytes': 0},
        ]
        sel = gp.select_attention_sequence(engine, cues, budget_bytes=512, max_picks=3, rng=engine.rng)
        assert sel['decision_id'] in gp._pending_ledger
        assert isinstance(sel['stopped_by_policy'], bool)
        assert isinstance(sel['stopped_by_budget'], bool)

        # Adding a third object (`parent`) dynamically requires zero new heads and shares parameter count.
        cues_ext = cues + [
            {'object_id': 'parent', 'kind': 'parent', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 24},
        ]
        sel_ext = gp.select_attention_sequence(engine, cues_ext, budget_bytes=512, max_picks=3, rng=engine.rng)
        n_params_after = sum(p.numel() for p in gp.parameters())
        assert n_params_after == n_params_before
        assert sel_ext['decision_id'] in gp._pending_ledger

        # Per-object action conditioning preserves distinct tensors for `mother` vs `parent`.
        rec = gp.select_action_recipients(engine, cues_ext, utterance_bytes=b'balloon', max_picks=2, rng=engine.rng)
        assert rec['decision_id'] in gp._pending_ledger
        action_dim = gp.target_to_action.out_features
        cond = gp.condition_action_per_object(torch.ones(1, action_dim, device=gp.device), ('mother', 'parent'))
        assert set(cond.keys()) == {'mother', 'parent'}
        assert cond['mother'].shape[-1] == action_dim
        assert cond['parent'].shape[-1] == action_dim
    finally:
        archive.close()


def test_observed_pieces_from_spans_and_rechunk_score_invariance():
    """Span-based single-port parsing conserves bytes/masks and event-weighted scoring is rechunk-invariant."""
    env = b'[Book]\n'
    ev_a = '红气球升空了。'.encode('utf-8')
    ev_b = '书页写着浮力。'.encode('utf-8')
    flat = env + ev_a + ev_b
    spans = (
        MembraneSpan('ev_a', 'mother', 0, len(env) + len(ev_a), 0, mask_spans=((0, len(env)),), exposure_kind='first_exposure', consumption_id='c1'),
        MembraneSpan('ev_b', 'book', len(env) + len(ev_a), len(flat), 0, mask_spans=(), exposure_kind='first_exposure', consumption_id='c2'),
    )
    batch = MembraneBatch(
        payload=np.frombuffer(flat, dtype=np.uint8).copy(),
        spans=spans,
        budget_bytes=1600,
        consumed_bytes=len(flat),
        empty=False,
    )
    data, pieces = observed_pieces_from_spans(batch)
    assert bytes(data) == flat
    assert pieces[0].start == 0 and pieces[-1].end == len(flat)
    assert any(p.event_id == 'ev_a' and p.source == 'mother' for p in pieces)
    assert any(p.event_id == 'ev_b' and p.source == 'book' for p in pieces)

    # Delegate via legacy observed_pieces(..., info={'membrane_batch': batch})
    data2, pieces2 = observed_pieces(flat, b'', {'membrane_batch': batch})
    assert np.array_equal(data, data2)
    assert len(pieces2) == len(pieces)

    # Event-weighted score invariance under splitting one event across two chunks:
    whole_score = settle_sources_by_event([
        {'event_id': 'ev_a', 'source': 'mother', 'pre': 4.0, 'post': 2.0, 'bytes': 4},
        {'event_id': 'ev_b', 'source': 'book', 'pre': 5.0, 'post': 3.0, 'bytes': 4},
    ])
    split_score = settle_sources_by_event([
        {'event_id': 'ev_a', 'source': 'mother', 'pre': 4.0, 'post': 2.5, 'bytes': 2},
        {'event_id': 'ev_a', 'source': 'mother', 'pre': 4.0, 'post': 1.5, 'bytes': 2},
        {'event_id': 'ev_b', 'source': 'book', 'pre': 5.0, 'post': 3.0, 'bytes': 4},
    ])
    assert whole_score == pytest.approx(split_score, abs=1e-9)


def test_idempotent_dispatch_credit_out_of_order_and_policy_lag(tmp_path: Path):
    """Idempotent dispatch, out-of-order delayed credit, at-most-once settlement, and stale lag guard."""
    port, adapter, _, transport = _make_v21_port(
        tmp_path,
        scripted_replies=['妈妈先回你第一句话。', '妈妈回第二句。'],
    )
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)

        cues = [{'object_id': 'mother', 'kind': 'caregiver', 'has_unread': False, 'unread_count': 0, 'unread_bytes': 0}]
        d1 = gp.select_action_recipients(engine, cues, utterance_bytes='球'.encode('utf-8'), rng=engine.rng)
        d2 = gp.select_action_recipients(engine, cues, utterance_bytes='飞'.encode('utf-8'), rng=engine.rng)

        # Idempotent dispatch on d1.
        act1 = ActionPlan(
            operation='speak',
            intended_recipients=('mother',),
            audience_scope='directed_public',
            payload_bytes='球'.encode('utf-8'),
            decision_id=d1['decision_id'],
            policy_version=d1['policy_version'],
        )
        res1 = adapter.dispatch(act1, idempotency_key='idem-act-1', now=10.0)
        calls_after_first = len(transport.calls)
        res1_dup = adapter.dispatch(act1, idempotency_key='idem-act-1', now=10.1)
        assert res1['duplicate'] is False
        assert res1_dup['duplicate'] is True
        assert res1_dup['action_id'] == res1['action_id']
        assert len(transport.prepared_packets) == 1
        assert len(transport.calls) == calls_after_first  # Duplicate triggers zero extra API calls!

        # Dispatch act2 with its own key.
        act2 = ActionPlan(
            operation='speak',
            intended_recipients=('mother',),
            audience_scope='directed_public',
            payload_bytes='飞'.encode('utf-8'),
            decision_id=d2['decision_id'],
            policy_version=d2['policy_version'],
        )
        res2 = adapter.dispatch(act2, idempotency_key='idem-act-2', now=12.0)
        assert res2['duplicate'] is False

        # Out-of-order credit: reply specifically addresses act1's decision_id.
        receipt = CreditReceipt(
            settlement_id='settle-act1',
            target_contract_id='c-act1',
            target_version=1,
            feedback_event_ids=tuple(res1['produced_event_ids']),
            consumption_ids=(),
            related_decision_ids=(d1['decision_id'],),
            measured_value=0.4,
            evidence_kind='measured_external',
            units='nats_per_byte',
            measured_at=15.0,
        )
        outcomes = adapter.deliver_credit(engine, receipt)
        assert len(outcomes) == 1
        assert outcomes[0]['applied'] is True
        assert outcomes[0]['decision_id'] == d1['decision_id']
        # d2 remains untouched and pending!
        assert d2['decision_id'] in gp._pending_ledger

        # Duplicate settlement is strictly at-most-once.
        outcomes_dup = adapter.deliver_credit(engine, receipt)
        assert outcomes_dup[0]['applied'] is False
        assert outcomes_dup[0]['application_status'] == 'duplicate_skipped'

        # Stale policy lag skips gradient update when policy_version drifted past max_policy_lag.
        gp._policy_version += 100
        d2_lag = gp.settle_decision_credit(
            d2['decision_id'],
            settlement_id='settle-act2-stale',
            measured_value=0.3,
            max_policy_lag=16,
        )
        assert d2_lag['applied'] is False
        assert d2_lag['application_status'] == 'skipped_stale_policy_lag'
    finally:
        archive.close()


def test_audience_scope_private_public_directed(tmp_path: Path):
    """Distinguish private internal monologue, public aloud self-talk, and multi-recipient directed speech."""
    port, adapter, _, transport = _make_v21_port(
        tmp_path,
        scripted_replies=['妈妈刚才听见你在念红气球。', '妈妈收到了。'],
        with_parent=True,
    )
    adapter.sync_objects_from_port()

    # 1. Private internal thought triggers 0 caregiver calls.
    priv_res = adapter.dispatch(
        ActionPlan(operation='think', intended_recipients=(), audience_scope='private_internal', payload_bytes='自想'.encode('utf-8')),
        idempotency_key='priv-1',
        now=1.0,
    )
    assert priv_res['dispatch_status'] == 'internal_only'
    assert priv_res['produced_event_ids'] == []
    assert len(transport.calls) == 0

    # 2. Public aloud self-talk (`intended_recipients=()`) informs present caregiver with self-talk note.
    pub_res = adapter.dispatch(
        ActionPlan(operation='speak', intended_recipients=(), audience_scope='public_aloud', payload_bytes='红球'.encode('utf-8')),
        idempotency_key='pub-1',
        now=3.0,
    )
    assert len(pub_res['produced_event_ids']) == 1
    assert len(transport.prepared_packets) == 1
    assert '孩子刚才出声自言自语' in transport.prepared_packets[-1]

    # 3. Directed multi-recipient speech delivers to both Mother and Parent cleanly.
    dir_res = adapter.dispatch(
        ActionPlan(
            operation='speak',
            intended_recipients=('mother', 'parent'),
            audience_scope='directed_public',
            payload_bytes='给你们看'.encode('utf-8'),
        ),
        idempotency_key='dir-1',
        now=5.0,
    )
    assert dir_res['delivery_receipts'].get('mother') == 'delivered'
    assert dir_res['delivery_receipts'].get('parent') == 'delivered'


def test_alif_calm_sensory_piece_v21_empty_wait_and_event_consume(tmp_path: Path):
    """ALIF `calm_sensory_piece` waits silently when queue is empty and reads Mother events when arrived."""
    port, adapter, base, transport = _make_v21_port(tmp_path)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp_mod.configure(engine)
        alif_executive.configure(engine)
        directions = torch.randn(engine.model.encoder.out_features, 4)
        cursor0 = base.cursor

        # Empty unread queue without gaze_pointer selects nothing (`calm_wait_empty`), 0 bytes learned, 0 book cursor flip.
        engine.model.gaze_pointer = None
        wait_ev = alif_executive.calm_sensory_piece(engine, directions)
        assert wait_ev['kind'] == 'calm_wait_empty'
        assert wait_ev['external_bytes'] == 0
        assert base.cursor == cursor0
        assert len(transport.calls) == 0

        # Commit Mother message -> calm_sensory_piece reads Mother without flipping book!
        adapter.commit_external_message(producer_id='mother', text='气球轻轻飘走了。', available_at=0.0)
        read_ev = alif_executive.calm_sensory_piece(engine, directions)
        assert read_ev['kind'] == 'calm_sensory_piece'
        assert read_ev['external_bytes'] > 0
        assert base.cursor == cursor0
        assert len(transport.calls) == 0
    finally:
        archive.close()


def test_native_receive_expression_receive_preserves_body_loop(tmp_path, monkeypatch):
    """Real body plumbing: receiving precedes decoding; native finite-U survives."""
    port, adapter, _, transport = _make_v21_port(tmp_path, scripted_replies=['The red balloon flew away.'])
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)
        from dataclasses import replace
        from scripts.ib_local import stage2_generative_templates as st2
        st2.configure(engine)
        seed = st2._default_seed_templates()[0]
        st2.save_template(archive, replace(seed, template_id='native:prequential', metadata={}), clock=0)
        directions = torch.randn(engine.model.encoder.out_features, 4)
        ev = adapter.commit_external_message(producer_id='mother', text='Look at the red balloon.', available_at=1.)
        # Deterministic routing for an interface test; expression remains the real body.
        def attention(*args, **kwargs):
            return dict(selected_object_ids=('mother',), decision_id='read-fixture',
                        stopped_by_policy=True, stopped_by_budget=False)
        def recipients(*args, **kwargs):
            gp.ensure_object(engine, 'mother', b'Mother')
            return dict(intended_recipients=('mother',), decision_id='send-fixture', policy_version=0)
        monkeypatch.setattr(gp, 'select_attention_sequence', attention)
        monkeypatch.setattr(gp, 'select_action_recipients', recipients)
        first = event_world_step(engine, adapter, directions, now=2.)
        assert first['external_bytes'] == len(ev.payload_bytes)
        assert first['self_bytes'] == 0
        assert first['event_world']['phase'] == 'receive'
        assert 'causal_use' in first and 'shared_unknown' in first
        assert first['event_world']['native_settlement'] == engine.settlement_kind
        assert engine._mother_boundary_target is not None
        assert first['mother_boundary']['stored']
        assert len(transport.calls) == 0
        consumed_pending = engine.pending
        original = engine._utter
        calls = []
        def checked_utter():
            assert engine.pending == consumed_pending
            assert engine._event_output_decision['intended_recipients'] == ('mother',)
            calls.append(True)
            return original()
        monkeypatch.setattr(engine, '_utter', checked_utter)
        second = event_world_step(engine, adapter, directions, now=3.)
        assert calls == [True]
        assert second['external_bytes'] == 0
        assert second['event_world']['phase'] == 'express'
        act = adapter.store.actions[second['event_world']['dispatch']['action_id']]
        assert act.parent_context_event_ids == (ev.event_id,)
        monkeypatch.setattr(engine, '_utter', lambda: pytest.fail('received response must not regenerate the old expression'))
        adapter.commit_external_message(producer_id='mother', text='Yes, the red one.', available_at=4.,
                                        reply_to_action_ids=(act.action_id,))
        third = event_world_step(engine, adapter, directions, now=5.)
        assert third['self_bytes'] == 0 and third['external_bytes'] > 0
        assert 'causal_use' in third and 'shared_unknown' in third
        assert engine._mother_boundary_target is not None
        assert third['mother_boundary']['stored']
        assert engine.prev['g'] == third['metal_g']
        assert engine._event_pending_expression is None
        # The REAL receive/express/receive loop scores the original pre-world
        # distributions after learning has advanced, without paid API calls.
        assert archive.db.execute('SELECT COUNT(*) FROM generative_prediction_outcomes').fetchone()[0] >= 1
        assert archive.db.execute('SELECT COUNT(*) FROM generative_prediction_scores').fetchone()[0] >= 1
    finally:
        archive.close()


def test_credit_baseline_frozen_and_unavailable_retryable(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)
        decision = gp.select_attention_sequence(engine, adapter.visible_cues(), rng=engine.rng)
        did = decision['decision_id']
        base = gp._pending_ledger[did]['baseline_at_decision']
        gp.baseline_g.fill_(100.)
        receipt = CreditReceipt('retry', 'native-test', 1, (), (), (did,), 0.1, 'unavailable', 'test')
        assert adapter.deliver_credit(engine, receipt)[0]['application_status'] == 'unavailable_evidence'
        from dataclasses import replace
        paid = adapter.deliver_credit(engine, replace(receipt, evidence_kind='measured_external'))[0]
        assert paid['applied']
        assert paid['advantage'] == pytest.approx(max(-.25, min(.25, .1-base)), abs=1e-6)
        assert adapter.deliver_credit(engine, replace(receipt, evidence_kind='measured_external'))[0]['application_status'] == 'duplicate_skipped'
    finally:
        archive.close()


def test_live_clock_progress_and_restore_excludes_downtime(tmp_path, monkeypatch):
    from scripts.ib_local import event_world_adapter as module
    clock = [10.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    port, adapter, _, _ = _make_v21_port(tmp_path)
    adapter.commit_external_message(producer_id='mother', text='Later', available_at=2.)
    assert not adapter.store.unread_events_for('mengli', 'mother', adapter._now())
    clock[0] = 13.
    adapter.poll_arrivals()
    assert adapter.store.unread_events_for('mengli', 'mother', adapter._now())
    saved = adapter.state_dict()
    clock[0] = 1000.
    adapter.load_state_dict(saved)
    assert adapter._now() == 3.


def test_production_alif_entry_uses_native_event_receive(tmp_path, monkeypatch):
    from scripts.ib_local import autonomous_cycle
    port, adapter, _, transport = _make_v21_port(tmp_path)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)
        autonomous_cycle.configure(engine)
        alif_executive.configure(engine)
        # Production checkpoints enable the old interleaving dispatcher.
        # A v21 phase must still finish before returning to the save boundary.
        engine.persistent_rhythm_schema = 1
        engine.persistent_rhythm_interleave = True
        engine._rhythm_runtime = None
        engine.autonomous_ready = True
        engine.alif_executive_state['pending_spike'] = True
        adapter.commit_external_message(producer_id='mother', text='A real received sentence.', available_at=0.)
        monkeypatch.setattr(gp, 'select_attention_sequence', lambda *a, **k: dict(
            selected_object_ids=('mother',), decision_id='entry', stopped_by_policy=True, stopped_by_budget=False))
        _, row = alif_executive.step_body(engine)
        assert row['event_world']['phase'] == 'receive'
        assert row['external_bytes'] > 0 and row['self_bytes'] == 0
        assert 'causal_use' in row and 'shared_unknown' in row
        assert engine._rhythm_runtime is None
        assert not transport.calls
        # State must survive the actual JSON metadata format used by Mother checkpoints.
        import json
        encoded = json.dumps(adapter.state_dict())
        before = adapter.store.state_dict()
        adapter.load_state_dict(json.loads(encoded))
        assert adapter.store.state_dict() == before
    finally:
        archive.close()


def test_provider_request_is_journaled_before_call_and_not_blindly_retried(tmp_path, monkeypatch):
    import json
    port, adapter, _, _ = _make_v21_port(tmp_path)
    journal = tmp_path / 'outbox.jsonl'
    adapter.bind_outbox_journal(journal)
    def failed_reply(turn):
        rows = [json.loads(l) for l in journal.read_text(encoding='utf-8').splitlines()]
        assert rows[-1]['kind'] == 'request'
        assert any(j.status == 'in_flight' for j in adapter.store.jobs.values())
        raise TimeoutError('outcome unknown')
    monkeypatch.setattr(port.caregiver, 'reply', failed_reply)
    action = ActionPlan(operation='speak', intended_recipients=('mother',),
                        audience_scope='directed_public', payload_bytes=b'hello')
    with pytest.raises(TimeoutError):
        adapter.dispatch(action, idempotency_key='request-one')
    assert list(adapter.store.jobs.values())[-1].status == 'needs_reconciliation'
    assert adapter.dispatch(action, idempotency_key='request-one')['duplicate']
    other, other_adapter, _, _ = _make_v21_port(tmp_path / 'other')
    with pytest.raises(RuntimeError, match='reconciliation'):
        other_adapter.bind_outbox_journal(journal)


def test_utf8_budget_never_slices_initial_character():
    from scripts.ib_local.event_world_ledger import truncate_utf8_safe
    text = '妈妈'.encode('utf-8')
    assert truncate_utf8_safe(text, 1) == b''
    assert truncate_utf8_safe(text, 2) == b''
    assert truncate_utf8_safe(text, 3) == '妈'.encode('utf-8')


def test_mother_packet_preserves_malformed_speech_without_fusing_words(tmp_path):
    from scripts.ib_local.body_mirror import classify_utterance
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['请再说说。'])
    raw = '那串'.encode('utf-8') + b'\xff' + '好奇'.encode('utf-8') + b' o\xfff'
    literal = raw.decode('utf-8', 'replace')
    adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
        audience_scope='directed_public', payload_bytes=raw), idempotency_key='malformed-speech')
    packet = next(text for role, text in reversed(port.mother_transcript) if role == 'child')
    assert '[梦漓] ' + literal in packet
    assert '不拼接两侧补词' in packet
    assert '那串好奇' not in packet
    assert ' of' not in packet
    assert classify_utterance(raw)['text'] == literal
    assert classify_utterance(raw)['valid_utf8_ratio'] < 1
    assert classify_utterance(literal)['valid_utf8_ratio'] < 1


def test_full_checkpoint_preserves_pending_expression_and_next_receive(tmp_path, monkeypatch):
    """Disk restore includes actual actor eligibility, unread bytes and archive."""
    import copy
    import gzip
    from scripts.ib_local.mother_checkpoint import save
    from scripts.ib_local.navigation_checkpoint import restore
    from scripts.ib_local.causal_archive import attach_archive
    from scripts.ib_local.shared_unknown_bindings import configure_shared_unknowns
    from scripts.ib_local.joint_relation_update import configure_joint_relation_update
    from test_joint_world_cycle import assert_same_saved_values

    engine, archive = _v20_body(tmp_path / 'live')
    restored_archive = None
    def route(gp, body):
        gp.ensure_object(body, 'mother', b'Mother')
        monkeypatch.setattr(gp, 'select_attention_sequence', lambda *a, **k: dict(
            selected_object_ids=('mother',), decision_id='restore-read',
            stopped_by_policy=True, stopped_by_budget=False))
        monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **k: dict(
            intended_recipients=('mother',), decision_id='restore-send', policy_version=0))
    try:
        port, adapter, _, _ = _make_v21_port(tmp_path / 'port', scripted_replies=['A received answer.'])
        engine.world = port
        port.attach_engine(engine)
        route(gp_mod.configure(engine), engine)
        adapter.commit_external_message(producer_id='mother', text='An incoming sentence.', available_at=1.)
        event_world_step(engine, adapter, torch.randn(8, 4), now=2.)
        event_world_step(engine, adapter, torch.randn(8, 4), now=3.)
        pending_id = engine._event_pending_expression['action_id']
        # A second utterance can be emitted while the first reply is unread.
        first_id = pending_id
        adapter.commit_external_message(producer_id='mother', text='First delayed answer.', available_at=4., reply_to_action_ids=(first_id,))
        engine._event_phase = 'express'
        event_world_step(engine, adapter, torch.randn(8, 4), now=3.5)
        from scripts.ib_local.event_world_runtime import pending_expressions
        assert len(pending_expressions(engine)) == 2
        pending_id = engine._event_pending_expression['action_id']
        adapter.commit_external_message(producer_id='mother', text='A later actual observation.',
                                        available_at=4., reply_to_action_ids=(pending_id,))
        save(engine, tmp_path / 'saved', 2, dict(shared_unknowns={'schema': 1}))
        with gzip.open(tmp_path / 'saved/last.pt.gz', 'rb') as stream:
            state = torch.load(stream, map_location='cpu', weights_only=False)
        expected = event_world_step(engine, adapter, torch.randn(8, 4), now=5.)
        expected_model = copy.deepcopy(engine.model.state_dict())
        expected_optimizer = copy.deepcopy(engine.optimizer.state_dict())
        expected_prev = copy.deepcopy(engine.prev)

        other, unused = _v20_body(tmp_path / 'fresh')
        unused.close()
        del other.model._causal_archive
        other_port, other_adapter, _, _ = _make_v21_port(tmp_path / 'restored-port')
        other.world = other_port
        other_port.attach_engine(other)
        route(gp_mod.configure(other), other)
        restore(other, state)
        restored_archive = attach_archive(other, tmp_path / 'restored-archive',
            manifest=state['config']['causal_archive'], relation_capacity=archive.budgets['relations'])
        configure_shared_unknowns(other)
        configure_joint_relation_update(other, revision=4)
        assert other._event_pending_expression['action_id'] == pending_id
        assert {p['action_id'] for p in pending_expressions(other)} == {first_id, pending_id}
        actual = event_world_step(other, other_adapter, torch.randn(8, 4), now=5.)
        for key in ('metal_g', 'external_bytes', 'utterance_hex', 'shared_unknown', 'causal_use'):
            assert actual[key] == expected[key], key
        assert_same_saved_values(expected_model, other.model.state_dict())
        assert_same_saved_values(expected_optimizer, other.optimizer.state_dict())
        assert_same_saved_values(expected_prev, other.prev)
        assert adapter.store.state_dict() == other_adapter.store.state_dict()
        assert len(pending_expressions(other)) == 1
    finally:
        archive.close()
        if restored_archive is not None:
            restored_archive.close()


def test_observation_matches_utf8_and_reflection_distinguishes_listening(tmp_path):
    from scripts.ib_local.event_observation import batch_observation
    from scripts.ib_local.body_mirror import build_learning_trace, format_trace_for_reflection
    port, adapter, _, _ = _make_v21_port(tmp_path)
    adapter.commit_external_message(producer_id='mother', text='听到了。', envelope_prefix='妈妈：')
    batch = adapter.consume(AttentionPlan(('mother',)), budget_bytes=128)
    info = batch_observation(adapter, batch)
    assert info['text_reply'] == '听到了。\n'
    assert info['received_messages'][0]['payload_hex'] == '听到了。\n'.encode().hex()
    trace = build_learning_trace(None, dict(utterance_hex=b'leminati'.hex(), self_bytes=8,
        event_world={'phase':'express'}, world={}), cycle=9165)
    assert trace['expression_choice']['utterance_text'] == 'leminati'
    listen = build_learning_trace(None, dict(utterance_hex='', external_bytes=len(batch.payload),
        event_world={'phase':'receive'}, world=info), cycle=9166)
    assert listen['expression_choice']['form_label'] == '听取'
    assert '无发言决策' in format_trace_for_reflection(listen)


def test_embedded_role_masks_survive_rechunk_and_restore(tmp_path):
    from scripts.ib_local.event_world_ledger import WorldEvent, EventWorldStore
    store = EventWorldStore()
    event = WorldEvent('dialogue:1','book',payload_bytes=b'A: hello\nB: hi', payload_mask_spans=((0,3),(9,12)))
    store.commit_event(event)
    _, a, _ = store.consume_span('mengli',event.event_id,8,attention_decision_id='one',now=1.)
    assert a.mask_spans == ((0,3),)
    other=EventWorldStore();other.load_state_dict(store.state_dict())
    raw,b,_=other.consume_span('mengli',event.event_id,8,attention_decision_id='two',now=2.)
    assert raw == b'\nB: hi'
    assert b.mask_spans == ((1,4),)


def test_book_read_uses_configured_diet_instead_of_passive_bypass(tmp_path, monkeypatch):
    port,adapter,_,transport=_make_v21_port(tmp_path)
    calls=[]
    def ambient(r,h):
        calls.append((r,h));raw=np.frombuffer(b'A: hello B: hi!!',dtype=np.uint8)
        return raw[:8],raw[8:],dict(source='observational_dialogue',envelope_mask_spans=[(0,3),(9,12)])
    monkeypatch.setattr(port,'take_ambient',ambient)
    batch=adapter.consume(AttentionPlan(('book',)),budget_bytes=32)
    assert calls and batch.global_mask_spans()==[(0,3),(9,12)]
    assert not transport.calls


def test_unrelated_input_preserves_pending_expression_credit(tmp_path,monkeypatch):
    engine,archive=_v20_body(tmp_path/'body')
    try:
        port,adapter,_,_=_make_v21_port(tmp_path/'port')
        engine.world=port;port.attach_engine(engine);gp=gp_mod.configure(engine)
        monkeypatch.setattr(gp,'select_attention_sequence',lambda *a,**k:dict(selected_object_ids=('book',),decision_id='book-read',stopped_by_policy=True,stopped_by_budget=False))
        monkeypatch.setattr(gp,'select_action_recipients',lambda *a,**k:dict(intended_recipients=(),decision_id='self',policy_version=0))
        engine._event_phase='express'
        event_world_step(engine,adapter,torch.randn(8,4),now=1.)
        pending=engine._event_pending_expression
        from scripts.ib_local.event_world_ledger import ProviderJob
        adapter.store.jobs['delayed-test'] = ProviderJob(job_id='delayed-test', action_id=pending['action_id'], producer_id='mother', status='in_flight')
        row=event_world_step(engine,adapter,torch.randn(8,4),now=2.)
        assert row['event_world']['phase']=='receive'
        assert engine._event_pending_expression is pending
        assert engine.prev is None
    finally:archive.close()


def test_observation_repair_preserves_original_log(tmp_path):
    import json
    from scripts.ib_local.event_observation import repair_observation_history
    port, _, _, _ = _make_v21_port(tmp_path)
    rows = [dict(cycle=1,event_world={'phase':'express'},utterance_hex=b'hello'.hex()),
            dict(cycle=2,event_world={'phase':'receive'},external_bytes=8),
            dict(cycle=3,event_world={'phase':'receive'},external_bytes=0)]
    original='\n'.join(json.dumps(row) for row in rows)
    path=tmp_path/'metrics.jsonl';path.write_text(original,encoding='utf-8')
    report=repair_observation_history(port,path)
    assert path.read_text(encoding='utf-8') == original
    assert report['counts'] == dict(express=1,receive=1,wait=1)
    assert [t['expression_choice']['form_label'] for t in port.recent_traces][-1] == '听取'
    assert port.recent_traces[0]['expression_choice']['utterance_text'] == 'hello'
    assert len(port.care_plan_tracker.recent_kinds)==1


def test_finished_private_expression_does_not_wait_forever_on_readable_book(tmp_path, monkeypatch):
    engine,archive=_v20_body(tmp_path/'body')
    try:
        port,adapter,_,_=_make_v21_port(tmp_path/'port')
        engine.world=port;port.attach_engine(engine);gp=gp_mod.configure(engine)
        monkeypatch.setattr(gp,'select_attention_sequence',lambda *a,**k:dict(selected_object_ids=('book',),decision_id='read',stopped_by_policy=True,stopped_by_budget=False))
        engine._event_phase='receive'
        from scripts.ib_local import autonomous_cycle
        autonomous_cycle.configure(engine)
        engine.autonomous_ready=False
        engine._event_pending_expression=dict(action_id='private-completed',previous=None)
        event_world_step(engine,adapter,torch.randn(8,4),now=1.)
        assert engine._event_pending_expression is None
        assert engine._event_phase=='express'
        assert engine._current_target_participant=='book'
        assert engine.autonomous_ready is False
    finally:archive.close()


def test_mother_trailing_book_command_keeps_speech_and_page_separate(tmp_path):
    from scripts.ib_local.unified_world_port import parse_mother_direction
    assert parse_mother_direction('听到了。@翻书:故事') == ('book','故事','听到了。')
    assert parse_mother_direction('请说“@翻书:故事”')[0]=='mengli'
    port,adapter,_,_=_make_v21_port(tmp_path,scripted_replies=['听到了。@翻书:故事'])
    adapter.dispatch(ActionPlan(decision_id='q',operation='speak',intended_recipients=('mother',),
        audience_scope='directed_public',payload_bytes='故事'.encode()),idempotency_key='turn-book')
    events=list(adapter.store.events.values())
    mothers=[e for e in events if e.producer_id=='mother']
    books=[e for e in events if e.producer_id=='book']
    assert len(mothers)==1 and mothers[0].payload_bytes.decode().strip()=='听到了。'
    assert books and all(b'@' not in e.payload_bytes for e in events)
    assert mothers[0].reply_to_action_ids == books[-1].reply_to_action_ids


def test_interleaved_book_read_then_linked_reply_keeps_finite_use_contract(tmp_path, monkeypatch):
    engine,archive=_v20_body(tmp_path/'body')
    from scripts.ib_local.identified_event_credit import configure
    configure(engine, 'identified')
    try:
        port,adapter,_,_=_make_v21_port(tmp_path/'port',scripted_replies=['A real reply.']*12)
        engine.world=port;port.attach_engine(engine);gp=gp_mod.configure(engine)
        gp.ensure_object(engine,'mother',b'Mother')
        selected=['book']
        monkeypatch.setattr(gp,'select_attention_sequence',lambda *a,**k:dict(selected_object_ids=tuple(selected),decision_id=adapter.store.next_id('test-read'),stopped_by_policy=True,stopped_by_budget=False))
        monkeypatch.setattr(gp,'select_action_recipients',lambda *a,**k:dict(intended_recipients=('mother',),decision_id=adapter.store.next_id('test-send'),policy_version=0))
        for iteration in range(4):
            engine._event_phase='express'
            event_world_step(engine,adapter,torch.randn(8,4))
            pending=engine._event_pending_expression
            original_question=pending['causal_use']['finite']['state'].binding.identity
            original_state=pending['causal_use']['finite']['state']
            adapter.commit_external_message(producer_id='mother',text='This is the actual delayed reply.',reply_to_action_ids=(pending['action_id'],))
            selected[:]=['book']
            event_world_step(engine,adapter,torch.randn(8,4))
            # A genuine intervening program update changes the local bank version.
            bank=engine.model.causal_relations
            bank.observe_program(bank.state(original_state.index), torch.zeros(len(bank.state(original_state.index).program_weights)))
            selected[:]=['mother']
            engine._event_phase='receive'
            result=event_world_step(engine,adapter,torch.randn(8,4))
            assert result.get('evidence_available')
            assert result['shared_unknown']['identity']==original_question
            assert result['causal_use']['finite_U']['verified']
    finally:archive.close()


def test_read_decision_uses_available_content_and_empty_poll_does_not_accumulate_credit(tmp_path, monkeypatch):
    from scripts.ib_local.event_world_runtime import select_input
    engine,archive=_v20_body(tmp_path/'body')
    try:
        port,adapter,_,transport=_make_v21_port(tmp_path/'port')
        engine.world=port;port.attach_engine(engine);gp=gp_mod.configure(engine)
        seen=[]
        original=gp.select_attention_sequence
        def choose(engine,cues,**kwargs):
            seen.append([c['object_id'] for c in cues])
            return original(engine,cues,**kwargs)
        monkeypatch.setattr(gp,'select_attention_sequence',choose)
        # Mother is present but has not spoken. Book is already readable.
        select_input(engine,adapter,32,now=1.)
        assert seen[-1]==['book']
        assert not transport.calls
        monkeypatch.setattr(adapter,'visible_cues',lambda **kw:[])
        engine._event_phase='receive'
        ledger_before=len(gp._pending_ledger)
        seq_before=adapter.store.clocks.body_seq
        for _ in range(100):
            engine._event_phase='receive'
            row=event_world_step(engine,adapter,torch.randn(8,4),now=2.)
            assert row['kind']=='event_wait' and row['updates']==0
        assert len(gp._pending_ledger)==ledger_before
        assert adapter.store.clocks.body_seq==seq_before
        assert not transport.calls
    finally:archive.close()


def test_low_disk_checkpoint_fails_before_touching_existing_snapshot(tmp_path, monkeypatch):
    from scripts.ib_local import mother_checkpoint
    from types import SimpleNamespace
    last=tmp_path/'last.pt.gz';last.write_bytes(b'existing-checkpoint')
    monkeypatch.setattr(mother_checkpoint.shutil,'disk_usage',lambda p:SimpleNamespace(free=1))
    with pytest.raises(OSError,match='Checkpoint needs'):
        mother_checkpoint.require_checkpoint_space(tmp_path,4096)
    assert last.read_bytes()==b'existing-checkpoint'
    assert not (tmp_path/'last.tmp.gz').exists()


def test_distinct_reply_contracts_are_consumed_separately(tmp_path):
    port,adapter,_,_=_make_v21_port(tmp_path)
    adapter.commit_external_message(producer_id='mother',text='Second answer.',reply_to_action_ids=('second',))
    adapter.commit_external_message(producer_id='mother',text='First answer.',reply_to_action_ids=('first',))
    plan=AttentionPlan(('mother',))
    a=adapter.consume(plan,budget_bytes=128,exclusive_reply_actions={'first','second'})
    b=adapter.consume(plan,budget_bytes=128,exclusive_reply_actions={'first','second'})
    assert {aid for s in a.spans for aid in s.reply_to_action_ids} == {'second'}
    assert {aid for s in b.spans for aid in s.reply_to_action_ids} == {'first'}


def test_unread_attention_never_starves_into_stop_livelock(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        gp = gp_mod.configure(engine)
        dual = gp._dual()
        with torch.no_grad():
            dual.in_null_logit.fill_(8.0)

        unread_cues = [{
            'object_id': 'book',
            'kind': 'book',
            'has_unread': True,
            'unread_count': 3,
            'unread_bytes': 120,
        }]
        dec = gp.select_attention_sequence(engine, unread_cues, rng=engine.rng)
        did = dec['decision_id']
        assert dec['step_probs'][0]['stop_prob'] <= 0.76
        entry = gp._pending_ledger[did]
        assert entry['behavior_logp'] == pytest.approx(dec['path_logp'], abs=1e-5)
        paid = gp.settle_decision_credit(
            did,
            settlement_id='unread-cap-check',
            measured_value=0.05,
            evidence_kind='measured_external',
            target_version=0,
        )
        assert paid['applied'] is True

        passive_cues = [{
            'object_id': 'book',
            'kind': 'book',
            'has_unread': False,
            'unread_count': 0,
            'unread_bytes': 0,
        }]
        dec_passive = gp.select_attention_sequence(engine, passive_cues, rng=engine.rng)
        assert dec_passive['step_probs'][0]['stop_prob'] > 0.95
    finally:
        archive.close()


def test_502_unconfirmed_job_preserved_and_settlement_idempotent(tmp_path):
    from scripts.ib_local import event_world_runtime as ewr
    from scripts.ib_local import stage1_prior_and_ledger as st1
    from scripts.ib_local import stage3_autocatalytic_loop as st3
    from scripts.ib_local.event_world_ledger import ProviderJob

    engine, archive = _v20_body(tmp_path / 'body')
    try:
        port, adapter, _, _ = _make_v21_port(tmp_path / 'port')
        engine.world = port
        port.attach_engine(engine)
        gp_mod.configure(engine)
        st3.configure(engine)

        # 1. Carried pending expression with a `needs_reconciliation` job (HTTP 502) MUST NOT be dropped!
        act_rec = ActionPlan(operation='speak', intended_recipients=('mother',), audience_scope='directed_public', payload_bytes=b'hello')
        from scripts.ib_local.event_world_ledger import ActionRecord
        adapter.store.actions['action:502'] = ActionRecord(
            action_id='action:502', idempotency_key='k502', actor_id='mengli', decision_id='dec:502',
            parent_context_event_ids=(), concern_id=None, concern_version=0, operation='speak',
            intended_recipients=('mother',), audience_scope='directed_public', payload_bytes=b'hello',
            payload_hash='h', behavior_policy_version=0, dispatched_at=1.0,
        )
        adapter.store.jobs['job:502'] = ProviderJob(
            job_id='job:502', action_id='action:502', producer_id='mother', status='needs_reconciliation',
        )
        pending_502 = dict(action_id='action:502', previous=None, executed_templates=(), handover_receipt={})
        ewr.carry_expressions(engine, [pending_502], pending_502)
        engine._event_phase = 'receive'
        event_world_step(engine, adapter, torch.randn(8, 4), now=2.0)
        assert any(p['action_id'] == 'action:502' for p in ewr.pending_expressions(engine))

        # 2. Idempotent settlement guard prevents double use_ledger & VOI updates on identical settlement_id.
        st1.record_use_ledger(
            archive,
            use_id='use:settle:dup1', created_clock=10, source_event_ids=('ev:1',),
            action_id='action:502', reply_to_action_id='action:502', unknown_id='unknown:1',
            relation_id=1, relation_version=1, program_id=None, program_version=None,
            premise_hash='p', coord_ver='c', used_at_decision='dec:502', policy_version=1,
            retrieved=True, altered_decision=False, prediction_before_norm=0.0, prediction_after_norm=0.1,
            observed_target_ids=(), settlement_id='settlement:dup1', measurement_status='settled_pos',
        )
        assert st1.has_use_ledger_settlement(archive, 'settlement:dup1') is True
    finally:
        archive.close()

