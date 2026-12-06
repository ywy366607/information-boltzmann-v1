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
from scripts.ib_local.world_observation import observed_pieces, observed_pieces_from_spans, settle_sources_by_event
from scripts.ib_local.event_world_runtime import step as event_world_step
from test_unified_world_port import FakeBaseWorld
from scripts.ib_local.test_v20_dialogue_and_admission import _ToolLoopTransport, _v20_body
from scripts.ib_local.event_participation import active_expression, carry_expressions, event_participation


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


def test_growth_world_revisits_and_moves_through_adjacent_places(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path)
    old = adapter.commit_external_message(producer_id='book', text='Page from the old world.')
    adapter.enter_growth_world()
    assert not adapter.store.is_event_visible_to(old, 'mengli', 0)
    opening = adapter.replenish_ambient_book(now=1)
    assert b'kitchen table' in opening.payload_bytes
    assert adapter.replenish_ambient_book(now=1) is None
    book = AttentionPlan(selected_object_ids=('book',))
    fragment = adapter.consume(book, budget_bytes=32, now=1)
    assert fragment.consumed_bytes <= 32
    partial = adapter.store.observed_references('mengli', 256, 1)[0]

    def send(key, text='', ref=None):
        return adapter.dispatch(ActionPlan(
            operation='point' if ref else 'speak', intended_recipients=('book',),
            audience_scope='directed_public', payload_bytes=text.encode(),
            references=(ref,) if ref else (),
        ), idempotency_key=key, now=1)

    assert send('partial', ref=partial)['produced_event_ids'] == []
    assert adapter.growth.opened == 0
    adapter.consume(book, now=1)
    original = adapter.store.observed_references('mengli', 1600, 1)[0]
    assert send('shortcut', 'go to the garden')['produced_event_ids']
    assert adapter.growth.place == adapter.growth.opened == 0
    adapter.consume(book, now=1)
    send('one', ref=original)
    assert adapter.growth.revision == 1
    send('look-again', ref=original)
    assert adapter.growth.opened == 0
    adapter.consume(book, now=1)
    door = send('look-at-door', 'door')
    assert adapter.growth.opened == 0
    assert send('look-at-door', 'door')['duplicate']
    adapter.consume(book, now=1)
    invitation = next(r for r in adapter.store.observed_references('mengli', 1600, 1)
                      if r.event_id == door['produced_event_ids'][0])
    send('go', ref=invitation)
    assert adapter.growth.place == adapter.growth.opened == 1 and adapter.growth.water == 'cup'
    adapter.consume(book, now=1)
    act = send('pour', 'pour the water onto the towel')
    assert adapter.growth.water == 'towel'
    assert b'towel is wet' in adapter.store.events[act['produced_event_ids'][0]].payload_bytes
    assert adapter.growth.opened == 1

    _, restored, _, _ = _make_v21_port(tmp_path / 'restored')
    restored.load_state_dict(adapter.state_dict())
    assert restored.growth.state_dict() == adapter.growth.state_dict()
    assert restored.store.scene_scope == adapter.store.scene_scope
    arrival = restored.consume(book, now=1)
    assert b'towel is wet' in bytes(arrival.payload)
    assert restored.growth.seen_revision == restored.growth.revision
    restored.dispatch(ActionPlan(operation='speak', intended_recipients=('book',),
                                 payload_bytes=b'fill the cup'), idempotency_key='refill', now=1)
    assert restored.growth.water == 'cup' and restored.growth.wet_towel


def test_growth_caregiver_can_demonstrate_and_respond_to_a_request(tmp_path):
    _, adapter, _, transport = _make_v21_port(tmp_path, scripted_replies=[
        'Watch the cup.\n@act: pour water into bowl', 'Let us do it again.\n@act: pour water into cup',
        '@act: bring milk', '@act: pour milk into bowl', '@act: go to the sink',
    ])
    adapter.enter_growth_world()
    adapter.open_growth_conversation()
    assert not transport.calls
    adapter.consume(AttentionPlan(selected_object_ids=('book',)))
    adapter.open_growth_conversation()
    adapter.open_growth_conversation()
    spoken = adapter.consume(AttentionPlan(selected_object_ids=('mother',)))
    assert b'Watch the cup.' in bytes(spoken.payload) and b'@act' not in bytes(spoken.payload)
    book = AttentionPlan(selected_object_ids=('book',))
    result = adapter.consume(book)
    assert b'Mom pours water from the cup into the bowl.' in bytes(result.payload)
    event = adapter.store.events[result.spans[0].event_id]
    actor = adapter.store.actions[event.metadata['growth_action_id']]
    assert actor.actor_id == 'mother' and event.reply_to_action_ids == (actor.action_id,)
    assert adapter.growth.water == 'bowl'
    origin = next(r for r in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
                  if r.event_id == event.event_id)

    def ask(key, text, refs=()):
        return adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
                                           payload_bytes=text, references=refs), idempotency_key=key)

    request = ask('again', b'Again?', (origin,))
    returned = adapter.consume(book)
    assert b'Mom pours water from the bowl into the cup.' in bytes(returned.payload)
    assert returned.spans[0].reply_to_action_ids == (request['action_id'],)
    assert ask('again', b'Again?', (origin,))['duplicate']
    ask('milk', b'Milk?')
    assert adapter.growth.milk == 'bottle'
    ask('try-milk', b'The bowl?')
    assert (adapter.growth.water, adapter.growth.milk) == ('cup', 'bowl')
    ask('walk', b'The sink?')
    assert adapter.growth.place == 1
    assert b'Mom goes to the sink.' in bytes(adapter.consume(book).payload)


def test_resuming_language_world_preserves_read_history_without_running_the_kitchen(tmp_path):
    from scripts.run_unified_mengli_life import _restore_unified_state_if_present

    port, adapter, _, _ = _make_v21_port(
        tmp_path, scripted_replies=['Watch the cup.\n@offer: pour water into bowl'])
    adapter.enter_growth_world()
    book = AttentionPlan(selected_object_ids=('book',))
    read = adapter.consume(book)
    original = read.spans[0].event_id
    adapter.open_growth_conversation()
    unseen, = adapter.store.unread_events_for('mengli', 'book', adapter.store.clocks.world_time)
    checkpoint = port.state_dict()

    ordinary, _, base, transport = _make_v21_port(tmp_path, scripted_replies=['We can talk about that.'])
    base.retained = checkpoint
    assert _restore_unified_state_if_present(ordinary, base, skip_dsh_session=True)
    resumed = ordinary.event_world_v21
    assert resumed.growth is None and resumed.store.scene_scope is None
    assert 'growth_world' not in resumed.state_dict()
    assert resumed.store.shared_passage is None
    assert unseen.event_id in resumed.store.events
    assert resumed.consume(AttentionPlan(selected_object_ids=(), revisit_event_ids=(unseen.event_id,))).empty
    page = resumed.consume(book)
    assert b'Balloons rise' in bytes(page.payload)
    assert not any(span.event_id == unseen.event_id for span in page.spans)
    reference = next(ref for ref in resumed.store.observed_references(
        'mengli', 1600, resumed.store.clocks.world_time) if ref.event_id == original)
    resumed.dispatch(ActionPlan(operation='point', intended_recipients=('mother',), references=(reference,)),
                     idempotency_key='point-at-past-kitchen')
    reply = resumed.consume(AttentionPlan(selected_object_ids=('mother',)))
    assert b'We can talk about that.' in bytes(reply.payload)
    assert b'kitchen table' in reference.content_bytes()
    packet, = [request['transcript'] for kind, request in transport.calls if kind == 'prepare']
    assert '[现场]' not in packet

    experiment, _, experiment_base, _ = _make_v21_port(tmp_path)
    experiment_base.retained = checkpoint
    assert _restore_unified_state_if_present(experiment, experiment_base, resume_growth_world=True)
    assert experiment.event_world_v21.growth.state_dict() == adapter.growth.state_dict()
    assert experiment.event_world_v21.store.scene_scope == 'growth_home'


def test_growth_familiar_point_changes_world_then_caregiver_gives_it_back(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['@act: pour water into bowl'])
    adapter.enter_growth_world()
    book = AttentionPlan(selected_object_ids=('book',))
    adapter.consume(book)
    adapter.open_growth_conversation()
    shown = adapter.consume(book)
    origin = shown.spans[0].event_id
    ref = next(ref for ref in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
               if ref.event_id == origin)
    assert any(cue.get('shared_with') == 'mother' and cue['reference']['event_id'] == origin
               for cue in adapter.outgoing_cues()[1])
    point = ActionPlan(operation='point', intended_recipients=('mother',), references=(ref,))
    provider_turns = adapter.api_calls_used
    first = adapter.dispatch(point, idempotency_key='familiar-point')
    assert adapter.dispatch(point, idempotency_key='familiar-point')['duplicate']
    assert adapter.api_calls_used == provider_turns
    assert adapter.growth.water == 'cup'
    result_id, = first['produced_event_ids']
    assert adapter.growth.gesture_demonstration == result_id
    assert not adapter.growth.gesture_witnessed

    _, restored, _, _ = _make_v21_port(
        tmp_path, scripted_replies=['@act: pour water into bowl'])
    restored.load_state_dict(adapter.state_dict())
    outcome = restored.store.events[result_id]
    act = restored.store.actions[outcome.metadata['growth_action_id']]
    assert act.actor_id == 'mother' and origin in act.parent_context_event_ids
    assert outcome.reply_to_action_ids == (first['action_id'],)
    observed = restored.consume(book)
    assert b'Mom pours water from the bowl into the cup.' in bytes(observed.payload)
    assert restored.growth.gesture_witnessed

    provider_turns = restored.api_calls_used
    next_point = restored.dispatch(point, idempotency_key='new-point')
    assert restored.api_calls_used == provider_turns + 1
    assert restored.growth.water == 'bowl'
    assert all(not restored.store.events[eid].metadata.get('growth_gesture_demonstration')
               for eid in next_point['produced_event_ids'])


def test_growth_stale_mother_act_keeps_physical_state(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['Watch.\n@act: pour water into bowl'])
    adapter.enter_growth_world()
    adapter.consume(AttentionPlan(selected_object_ids=('book',)))
    # A change while the provider is preparing leaves its intent anchored to
    # the original physical situation, even if its textual directive is valid.
    original = port.caregiver.reply

    def reply(turn):
        result = original(turn)
        adapter.growth.contact('go to the sink', operation='speak')
        return result

    adapter.port.caregiver.reply = reply
    adapter.open_growth_conversation()
    assert adapter.growth.place == 1 and adapter.growth.water == 'cup'
    assert not any(a.actor_id == 'mother' and a.operation == 'world_act'
                   for a in adapter.store.actions.values())


def test_growth_caregiver_opens_a_new_place_after_its_first_view(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['The cup.', 'The towel is dry.'])
    adapter.enter_growth_world()
    book = AttentionPlan(selected_object_ids=('book',))
    adapter.consume(book)
    adapter.open_growth_conversation()
    assert adapter.growth.welcomed_places == {0}

    def walk(place):
        adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('book',),
                                    payload_bytes=f'go to the {place}'.encode()),
                         idempotency_key=f'go-{place}')

    walk('sink')
    adapter.open_growth_conversation()
    assert adapter.growth.welcomed_places == {0}
    assert b'The towel is dry.' in bytes(adapter.consume(book).payload)
    adapter.open_growth_conversation()
    adapter.open_growth_conversation()
    assert adapter.growth.welcomed_places == {0, 1}
    walk('table')
    adapter.consume(book)
    adapter.open_growth_conversation()
    assert adapter.port.mother_proactive_turns == 2


def test_growth_towel_can_come_to_child_and_receive_water_after_a_point(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=[
        '@act: bring towel', '@offer: pour water into towel', '@act: pour water into towel',
    ])
    adapter.enter_growth_world()
    book = AttentionPlan(selected_object_ids=('book',))
    adapter.consume(book)
    old_situation = adapter.growth.situation()[:-1]
    assert adapter.growth.matches_situation(old_situation)
    adapter.open_growth_conversation()
    show = adapter.consume(book)
    assert b'Mom brings the towel over.' in bytes(show.payload)
    assert b'The towel is dry.' in bytes(show.payload)
    assert adapter.growth.place == 0 and adapter.growth.towel_at == 'table'
    assert adapter.growth.water == 'cup'
    assert not adapter.growth.matches_situation(old_situation)
    adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',), payload_bytes=b'Look.'),
                     idempotency_key='look-at-table')
    assert b'Mom is ready to pour water into towel.' in bytes(adapter.consume(book).payload)
    assert any(cue.get('shared_with') == 'mother' and cue['reference']['event_id'] == show.spans[0].event_id
               for cue in adapter.outgoing_cues()[1])
    ref = next(ref for ref in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
               if ref.event_id == show.spans[0].event_id)
    point = adapter.dispatch(ActionPlan(operation='point', intended_recipients=('mother',), references=(ref,)),
                             idempotency_key='point-at-towel')
    observed = adapter.consume(book)
    assert b'The towel is wet where the water soaked in.' in bytes(observed.payload)
    assert observed.spans[0].reply_to_action_ids == (point['action_id'],)
    assert adapter.growth.place == 0 and adapter.growth.water == 'towel'


def test_growth_interrupted_speech_never_executes_the_trailing_act(tmp_path, monkeypatch):
    port, adapter, _, transport = _make_v21_port(
        tmp_path, scripted_replies=['Watch.\n@act: pour water into bowl'])
    port.caregiver.automatic.set_policy('umwelt_mother_v3_en')

    def stream(request, on_speech):
        result = transport('prepare', request)
        on_speech(result['delivered'])
        return {**result, 'speech_end': 'interrupted'}

    monkeypatch.setattr(port.caregiver.automatic, '_stream', stream)
    adapter.stream_mother = True
    adapter.enter_growth_world()
    adapter.consume(AttentionPlan(selected_object_ids=('book',)))
    adapter.open_growth_conversation()
    adapter.finish_mother_speech(interrupt=False)
    assert adapter.growth.water == 'cup'
    assert not any(a.operation == 'world_act' for a in adapter.store.actions.values())
    spoken = adapter.consume(AttentionPlan(selected_object_ids=('mother',)))
    assert b'Watch.' in bytes(spoken.payload) and b'@act' not in bytes(spoken.payload)


def test_growth_mother_offer_waits_for_a_real_point_then_commits_once(tmp_path):
    _, adapter, _, transport = _make_v21_port(
        tmp_path, scripted_replies=['Shall I pour it for you?\n@offer: pour water into bowl',
                                   '@offer: pour water into bowl'])
    adapter.enter_growth_world()
    book = AttentionPlan(selected_object_ids=('book',))
    adapter.consume(book)
    adapter.open_growth_conversation()
    offered = adapter.consume(book)
    assert b'Mom is ready to pour water into bowl.' in bytes(offered.payload)
    assert adapter.growth.water == 'cup'
    ref = next(ref for ref in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
               if ref.event_id == offered.spans[0].event_id)
    adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',), payload_bytes=b'Look.'),
                     idempotency_key='while-offer-stands')
    assert [ev.event_id for ev in adapter.store.events.values() if ev.metadata.get('growth_offer')] == [ref.event_id]
    point = ActionPlan(operation='point', intended_recipients=('mother',), references=(ref,))
    provider_turns = adapter.api_calls_used
    accepted = adapter.dispatch(point, idempotency_key='accept-offer')
    assert adapter.api_calls_used == provider_turns
    assert adapter.growth.water == 'bowl'
    witnessed = adapter.consume(book)
    outcome = adapter.store.events[witnessed.spans[0].event_id]
    assert b'Mom pours water from the cup into the bowl.' in bytes(witnessed.payload)
    assert outcome.reply_to_action_ids == (accepted['action_id'],)
    act = adapter.store.actions[outcome.metadata['growth_action_id']]
    assert act.parent_context_event_ids == (ref.event_id,)
    assert adapter.growth.gesture_witnessed
    previous = adapter.state_dict()
    previous['growth_world'].pop('gesture_demonstration')
    previous['growth_world'].pop('gesture_witnessed')
    _, restored, _, _ = _make_v21_port(tmp_path)
    restored.load_state_dict(previous)
    assert restored.growth.gesture_demonstration == outcome.event_id
    assert restored.growth.gesture_witnessed
    assert adapter.dispatch(point, idempotency_key='accept-offer')['duplicate']
    adapter.dispatch(ActionPlan(operation='point', intended_recipients=('book',), references=(ref,)),
                     idempotency_key='old-offer-as-history')
    assert [a.action_id for a in adapter.store.actions.values() if a.operation == 'world_act'] == [act.action_id]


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
    assert '这句话在房间里说出' in transport.prepared_packets[-1]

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
        first = event_world_step(engine, directions, now=2.)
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
        second = event_world_step(engine, directions, now=3.)
        assert calls == [True]
        assert second['external_bytes'] == 0
        assert second['event_world']['phase'] == 'express'
        act = adapter.store.actions[second['event_world']['dispatch']['action_id']]
        assert act.parent_context_event_ids == (ev.event_id,)
        monkeypatch.setattr(engine, '_utter', lambda: pytest.fail('received response must not regenerate the old expression'))
        adapter.commit_external_message(producer_id='mother', text='Yes, the red one.', available_at=4.,
                                        reply_to_action_ids=(act.action_id,))
        third = event_world_step(engine, directions, now=5.)
        assert third['self_bytes'] == 0 and third['external_bytes'] > 0
        assert 'causal_use' in third and 'shared_unknown' in third
        assert engine._mother_boundary_target is not None
        assert third['mother_boundary']['stored']
        assert engine.prev['g'] == third['metal_g']
        assert active_expression(engine) is None
    finally:
        archive.close()


def test_selected_book_owns_question_before_issue_and_at_actual_reply(tmp_path, monkeypatch):
    port, adapter, _, transport = _make_v21_port(tmp_path)
    engine, archive = _v20_body(tmp_path/'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)
        event_participation(engine)['phase'] = 'express'
        engine._current_target_participant = 'mother'
        engine.mode = 'generate'
        gp.ensure_object(engine, 'book', b'Book')
        monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **k: dict(
            intended_recipients=('book',), decision_id='send-book', policy_version=0))
        original = engine._utter

        def checked_utter():
            assert engine._current_target_participant == 'book'
            return original()

        monkeypatch.setattr(engine, '_utter', checked_utter)
        directions = torch.randn(engine.model.encoder.out_features, 4)
        issued = event_world_step(engine, directions, now=1.)
        pending = active_expression(engine)
        assert issued['shared_unknown']['participant_id'] == pending['causal_use']['participant_id'] == 'book'
        assert pending['causal_use']['finite']['state'].binding_premises['participant_id'] == 'book'
        monkeypatch.setattr(gp, 'select_attention_sequence', lambda *a, **k: dict(
            selected_object_ids=('book',), decision_id='read-book',
            stopped_by_policy=True, stopped_by_budget=False))
        received = event_world_step(engine, directions, now=2.)
        assert received['world']['speaker_id'] == 'book'
        assert received['shared_unknown']['identity'] == issued['shared_unknown']['identity']
        assert received['causal_use']['finite_U']['verified']
        assert not transport.calls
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


def test_shared_reading_packet_uses_the_last_public_consumed_passage(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path)
    port.shared_page_bytes.extend(b'A queued but unread page.')
    def excerpt():
        _, snapshot, _, _ = adapter._build_mother_packet_for_action(
            utt_text='again', audience_scope='directed_public')
        return snapshot.book_excerpt

    assert not excerpt()
    page = adapter.commit_external_message(
        producer_id='book', text='Dorothy met Toto. An unread ending.', audience_scope='book_page')
    adapter.consume(AttentionPlan(selected_object_ids=('book',)), budget_bytes=len(b'Dorothy met Toto.'))
    assert excerpt() == 'Dorothy met Toto.'
    private = adapter.commit_external_message(
        producer_id='book', text='Private note.', audience_scope='directed_private', addressee_ids=('mengli',))
    _, _, consumption = adapter.store.consume_span('mengli', private.event_id, 128)
    assert consumption is not None
    assert excerpt() == 'Dorothy met Toto.'
    adapter.consume(AttentionPlan(selected_object_ids=(), revisit_event_ids=(page.event_id,)), budget_bytes=7)
    assert excerpt() == 'Dorothy'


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
        event_world_step(engine, torch.randn(8, 4), now=2.)
        event_world_step(engine, torch.randn(8, 4), now=3.)
        pending_id = active_expression(engine)['action_id']
        # A second utterance can be emitted while the first reply is unread.
        first_id = pending_id
        adapter.commit_external_message(producer_id='mother', text='First delayed answer.', available_at=4., reply_to_action_ids=(first_id,))
        event_participation(engine)['phase'] = 'express'
        event_world_step(engine, torch.randn(8, 4), now=3.5)
        from scripts.ib_local.event_participation import pending_expressions
        assert len(pending_expressions(engine)) == 2
        pending_id = active_expression(engine)['action_id']
        adapter.commit_external_message(producer_id='mother', text='A later actual observation.',
                                        available_at=4., reply_to_action_ids=(pending_id,))
        save(engine, tmp_path / 'saved', 2, dict(shared_unknowns={'schema': 1}))
        with gzip.open(tmp_path / 'saved/last.pt.gz', 'rb') as stream:
            state = torch.load(stream, map_location='cpu', weights_only=False)
        expected = event_world_step(engine, torch.randn(8, 4), now=5.)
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
        assert active_expression(other)['action_id'] == pending_id
        assert {p['action_id'] for p in pending_expressions(other)} == {first_id, pending_id}
        actual = event_world_step(other, torch.randn(8, 4), now=5.)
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
        event_participation(engine)['phase']='express'
        event_world_step(engine, torch.randn(8,4),now=1.)
        pending=active_expression(engine)
        from scripts.ib_local.event_world_ledger import ProviderJob
        adapter.store.jobs['delayed-test'] = ProviderJob(job_id='delayed-test', action_id=pending['action_id'], producer_id='mother', status='in_flight')
        row=event_world_step(engine, torch.randn(8,4),now=2.)
        assert row['event_world']['phase']=='receive'
        assert active_expression(engine) is pending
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
        event_participation(engine)['phase']='receive'
        from scripts.ib_local import autonomous_cycle
        autonomous_cycle.configure(engine)
        engine.autonomous_ready=False
        carry_expressions(event_participation(engine), [dict(action_id='private-completed',previous=None)])
        event_world_step(engine, torch.randn(8,4),now=1.)
        assert active_expression(engine) is None
        assert event_participation(engine)['phase']=='express'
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
            event_participation(engine)['phase']='express'
            event_world_step(engine, torch.randn(8,4))
            pending=active_expression(engine)
            original_question=pending['causal_use']['finite']['state'].binding.identity
            original_state=pending['causal_use']['finite']['state']
            adapter.commit_external_message(producer_id='mother',text='This is the actual delayed reply.',reply_to_action_ids=(pending['action_id'],))
            selected[:]=['book']
            event_world_step(engine, torch.randn(8,4))
            # A genuine intervening program update changes the local bank version.
            bank=engine.model.causal_relations
            bank.observe_program(bank.state(original_state.index), torch.zeros(len(bank.state(original_state.index).program_weights)))
            selected[:]=['mother']
            event_participation(engine)['phase']='receive'
            result=event_world_step(engine, torch.randn(8,4))
            assert result.get('evidence_available')
            assert result['shared_unknown']['identity']==original_question
            assert result['causal_use']['finite_U']['verified']
    finally:archive.close()


def test_linked_reply_after_ambient_span_uses_its_isolated_endpoint(tmp_path, monkeypatch):
    from scripts.ib_local import event_world_runtime as runtime, slow_response_read as slow
    from scripts.ib_local.identified_event_credit import configure
    from scripts.ib_local.world_observation import read_isolated_reply

    engine, archive = _v20_body(tmp_path/'body')
    configure(engine, 'identified')
    try:
        port, adapter, _, _ = _make_v21_port(tmp_path/'port', scripted_replies=['A real reply.']*8)
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)
        gp.ensure_object(engine, 'mother', b'Mother')
        monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **k: dict(
            intended_recipients=('mother',), decision_id=adapter.store.next_id('test-send'), policy_version=0))
        event_participation(engine)['phase'] = 'express'
        directions = torch.randn(8, 4)
        event_world_step(engine, directions)
        pending = active_expression(engine)
        pending['causal_use']['slow_response_read'] = {'participant': 'mother'}
        engine.shared_revision_learning_schema = 19

        ambient = adapter.commit_external_message(producer_id='book', text=' unrelated page tail')
        reply = adapter.commit_external_message(producer_id='mother', text='This is the linked answer.',
                                                reply_to_action_ids=(pending['action_id'],))
        raw_parts = [x.envelope_prefix.encode('utf-8') + x.payload_bytes for x in (ambient, reply)]
        prefix, answer = raw_parts
        spans = (
            MembraneSpan(ambient.event_id,'book',0,len(prefix),0, consumption_id='ambient'),
            MembraneSpan(reply.event_id,'mother',len(prefix),len(prefix+answer),0,
                         consumption_id='answer', reply_to_action_ids=(pending['action_id'],)),
        )
        batch = MembraneBatch(np.frombuffer(prefix+answer,dtype=np.uint8).copy(), spans,
                              consumed_bytes=len(prefix+answer), empty=False)
        plan = AttentionPlan(('book','mother'))
        monkeypatch.setattr(runtime, 'select_input', lambda *a, **k: (batch, plan, {}))
        expected = read_isolated_reply(engine, np.frombuffer(answer, dtype=np.uint8))
        seen = {}
        def record_credit(engine, receipt):
            seen['credit'] = receipt
            return []
        monkeypatch.setattr(adapter, 'deliver_credit', record_credit)
        def verify_reply(engine, receipt, target, *, event, finite, member_version):
            assert finite.get('verified')
            seen['target'] = target.detach().clone()
            return dict(event=event)
        monkeypatch.setattr(slow, 'settle', verify_reply)
        row = event_world_step(engine, directions)
        assert row['event_world']['event_ids'] == [ambient.event_id, reply.event_id]
        assert row['event_world']['consumption_ids'] == ['ambient', 'answer']
        assert seen['credit'].feedback_event_ids == (reply.event_id,)
        assert seen['credit'].consumption_ids == ('answer',)
        assert row['external_bytes'] == len(prefix+answer)
        assert row['world']['linked_reply_event_id'] == reply.event_id
        assert row['slow_response_validation']['event'] == reply.event_id
        torch.testing.assert_close(seen['target'], expected)
        from scripts.ib_local.shared_unknown_bindings import _evidence
        observed = _evidence(archive, row['causal_use']['finite_U']['observed_episode'])[0]
        torch.testing.assert_close(observed.outcome.flatten(), expected)
        assert '_event_slow_reply' not in vars(engine) and '_event_batch_endpoint' not in vars(engine)
    finally:
        archive.close()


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
        event_participation(engine)['phase']='receive'
        ledger_before=len(gp._pending_ledger)
        seq_before=adapter.store.clocks.body_seq
        for _ in range(100):
            event_participation(engine)['phase']='receive'
            row=event_world_step(engine, torch.randn(8,4),now=2.)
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


def test_later_contact_teaches_its_own_prediction_after_turning_to_a_book(tmp_path, monkeypatch):
    from scripts.ib_local import boundary_intervention as boundary
    from scripts.ib_local.event_participation import pending_expressions
    from scripts.ib_local.event_world_runtime import carry_expressions as carry_issued

    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['@安静陪伴'])
    port.register_tool('length', lambda text: str(len(text)), description='Returns the length of its input.')
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        gp = gp_mod.configure(engine)
        boundary.configure(engine, {}, recipients=True)
        directions = torch.randn(engine.model.encoder.out_features, 4)
        ids = ('tool:length', 'mother')
        for oid in ids:
            gp.ensure_object(engine, oid, oid.encode())
        monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **kw: dict(
            intended_recipients=(), decision_id='preparation-only', policy_version=0))
        selected = ('tool:length',)
        monkeypatch.setattr(gp, 'select_attention_sequence', lambda *a, **kw: dict(
            selected_object_ids=selected, decision_id=adapter.store.next_id('listen'),
            stopped_by_policy=True, stopped_by_budget=False))

        participation = event_participation(engine)
        participation['phase'] = 'express'
        event_world_step(engine, directions, now=1)
        pending = active_expression(engine)
        # Fix the issued content in this interface test; a sampled silence
        # would otherwise exercise only the private branch.
        receipt = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=ids,
                                              payload_bytes=b'Count these letters.'),
                                   idempotency_key='send-once', now=1)
        action_id = receipt['action_id']
        pending['action_id'] = action_id
        carry_issued(engine, [pending], pending)
        neutral = pending['action'].detach().clone()
        with torch.no_grad():
            gp.target_to_action.weight.copy_(torch.eye(gp.d_model) * .1)
            by_recipient = {oid: gp.recipient_action(neutral, gp.recipient_keys((oid,))).detach()
                            for oid in ids}
        assert not torch.equal(by_recipient[ids[0]], by_recipient[ids[1]])
        pending['recipient_condition'] = dict(
            source=pending['source'].detach().clone(), neutral=neutral, action=neutral,
            by_recipient=by_recipient)
        late = adapter.commit_external_message(producer_id='mother', text='Now I can answer.',
                                               available_at=4., reply_to_action_ids=(action_id,))
        early, = adapter.store.unread_events_for('mengli', 'tool:length', now=2.)
        fitted = {}
        actual_fit = boundary.fit_recipient

        def observe_fit(model, receipt, **kwargs):
            fitted[receipt['event_id']] = receipt['action'].detach().clone()
            return actual_fit(model, receipt, **kwargs)

        monkeypatch.setattr(boundary, 'fit_recipient', observe_fit)
        tool_read = event_world_step(engine, directions, now=2)
        assert tool_read['recipient_prediction_events'] == [early.event_id]
        assert active_expression(engine)['settled']
        torch.testing.assert_close(fitted[early.event_id], by_recipient['tool:length'])
        assert participation['phase'] == 'express'

        selected = ('book',)
        participation['phase'] = 'receive'
        ordinary_read = event_world_step(engine, directions, now=3)
        assert ordinary_read['external_bytes'] > 0
        assert 'recipient_prediction_events' not in ordinary_read
        assert any(p['action_id'] == action_id for p in pending_expressions(engine))

        selected = ('mother',)
        participation['phase'] = 'receive'
        mother_read = event_world_step(engine, directions, now=5)
        assert mother_read['recipient_prediction_events'] == [late.event_id]
        torch.testing.assert_close(fitted[late.event_id], by_recipient['mother'])
        assert 'response_condition_learning' not in mother_read
        assert not pending_expressions(engine)
    finally:
        archive.close()


def test_502_unconfirmed_job_preserved_and_settlement_idempotent(tmp_path):
    from scripts.ib_local import event_world_runtime as ewr
    from scripts.ib_local.event_world_ledger import ProviderJob

    engine, archive = _v20_body(tmp_path / 'body')
    try:
        port, adapter, _, _ = _make_v21_port(tmp_path / 'port')
        engine.world = port
        port.attach_engine(engine)
        gp_mod.configure(engine)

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
        event_participation(engine)['phase'] = 'receive'
        event_world_step(engine, torch.randn(8, 4), now=2.0)
        assert any(p['action_id'] == 'action:502' for p in ewr.pending_expressions(engine))

    finally:
        archive.close()


@pytest.mark.parametrize('route', ('ambient', 'selected', 'navigate', 'mediated'))
def test_book_routes_share_bytes_masks_and_version(tmp_path, route):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['Together. @翻书:balloon'])
    raw = '  阿月： Hi!  \n'.encode()
    mask = (2, len('  阿月：'.encode()))
    def fetch(*_):
        return raw[:5], raw[5:], {'envelope_mask_spans': (mask,), 'source': 'same-book'}
    port.take_ambient = port.books.navigate = fetch
    port.ambient_book_in_calm = True
    before = adapter.store.book_page_version
    if route == 'ambient':
        adapter.replenish_ambient_book()
    elif route == 'selected':
        adapter.consume(AttentionPlan(('book',)), budget_bytes=128)
    else:
        target = 'mother' if route == 'mediated' else 'book'
        receipt = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=(target,),
            payload_bytes=b'balloon'), idempotency_key='one')
        results = [adapter.store.events[e] for e in receipt['produced_event_ids']]
        assert [e.producer_id for e in results] == (['book', 'mother'] if target == 'mother' else ['book'])
        assert all(e.reply_to_action_ids == (receipt['action_id'],) for e in results)
    page, = [e for e in adapter.store.events.values() if e.producer_id == 'book']
    assert page.payload_bytes == raw and page.payload_mask_spans == (mask,)
    assert page.source_version == before + 1 and page.metadata['source'] == 'same-book'
    data, span, _ = adapter.store.consume_span('mengli', page.event_id, 128, revisit=route == 'selected')
    assert data == page.envelope_prefix.encode() + raw
    start, end = span.mask_spans[-1]
    assert data[start:end] == raw[slice(*mask)]


def test_deferred_compound_reply_survives_restore_and_arrives_once(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['Together. @翻书:balloon'])
    action = ActionPlan(operation='speak', intended_recipients=('mother',), payload_bytes=b'Hi')
    sent = adapter.dispatch(action, idempotency_key='compound', now=2, latency_s=1)
    assert sent['produced_event_ids'] == []
    _, other, _, _ = _make_v21_port(tmp_path)
    other.load_state_dict(adapter.state_dict())
    job, = other.store.jobs.values()
    assert job.provider_request_id == 'compound'
    page, speech = job.result_event_ids
    assert [other.store.events[e].producer_id for e in (page, speech)] == ['book', 'mother']
    assert other.poll_arrivals(now=2.9) == []
    assert other.poll_arrivals(now=3) == [page, speech]
    assert other.poll_arrivals(now=4) == []
    assert other.dispatch(action, idempotency_key='compound')['duplicate']
    from dataclasses import replace
    with pytest.raises(ValueError, match='different action'):
        other.dispatch(replace(action, payload_bytes=b'changed'), idempotency_key='compound')


def test_revisit_cannot_reveal_an_unread_suffix(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path)
    page = adapter.commit_external_message(producer_id='book', text='front secret')
    read = adapter.store.consume_span
    assert read('mengli', page.event_id, 128, revisit=True)[1] is None
    assert read('mengli', page.event_id, 5)[0] == b'front'
    assert read('mengli', page.event_id, 128, revisit=True)[0] == b'front'
    assert adapter.store.cursors['mengli', page.event_id] == 5


def test_care_team_uses_heard_spans_and_real_followup(tmp_path, monkeypatch):
    from scripts.ib_local.event_observation import batch_observation

    speech = 'The gate stayed shut with the latch down. ' + '然后我们继续读下一页。' * 55
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=[speech])
    port.caregiver.automatic.set_policy('umwelt_mother_v3_en')
    action = ActionPlan(operation='speak', intended_recipients=('mother',), payload_bytes=b'The gate?')
    sent = adapter.dispatch(action, idempotency_key='gate', now=1)
    aid = sent['action_id']
    eid, = sent['produced_event_ids']
    assert adapter.store.events[eid].payload_bytes == (speech + '\n').encode()

    def express_trace(action_id, text, cycle):
        port.record_learning_trace(dict(world=dict(action_id=action_id, child_text=text),
                                        event_world=dict(phase='express')), cycle=cycle)

    express_trace(aid, 'The gate?', 1)
    plan = AttentionPlan(selected_object_ids=('mother',))
    first = adapter.consume(plan, budget_bytes=61, now=2)
    port.record_learning_trace(dict(world=batch_observation(adapter, first),
                                    event_world=dict(phase='receive'), external_bytes=first.consumed_bytes), cycle=2)
    packet, _, _, _ = adapter._build_mother_packet_for_action(
        utt_text='Lift it?', audience_scope='directed_public', parent_events=(eid,))
    assert '余下的还没听取' in packet

    followup = ActionPlan(operation='speak', payload_bytes=b'Lift it?', parent_context_event_ids=(eid,))
    sent = adapter.dispatch(followup, idempotency_key='lift', now=3)
    express_trace(sent['action_id'], 'Lift it?', 3)
    rest = adapter.consume(plan, budget_bytes=2048, now=4)
    observed = b''.join(bytes.fromhex(p['payload_hex']) for batch in (first, rest)
                        for p in batch_observation(adapter, batch)['received_messages'])
    assert observed == (speech + '\n').encode()

    calls = []
    def reflect(dossier):
        calls.append(dossier)
        return {'raw': '{"update_plan":true,"new_care_plan":"Return to the gate when she points to it."}'}

    monkeypatch.setattr(port.caregiver.automatic, 'reflect', reflect)
    port.turns_since_reflection = 1
    port.maybe_reflect_and_adapt(reflect_every_turns=1, cycle=3)
    assert f'#2 实际听取 mother {eid}' in calls[0]
    assert f'｜回应 {aid}' in calls[0]
    assert f'「Lift it?」｜先前接触 {eid}' in calls[0]
    assert speech not in calls[0]
    assert port.care_plan_tracker.current_plan()['text'] == 'Return to the gate when she points to it.'

    port.turns_since_reflection = 2
    state = port.state_dict()
    port.turns_since_reflection = port.reflections_done = 0
    port.load_state_dict(state)
    assert (port.turns_since_reflection, port.reflections_done) == (2, 1)


def test_live_mother_can_be_heard_and_interrupted_before_the_provider_finishes(tmp_path, monkeypatch):
    from threading import Event
    from scripts.ib_local.event_observation import batch_observation

    port, adapter, _, transport = _make_v21_port(
        tmp_path, scripted_replies=['大雨下了一夜。', '河水漫过了桥。', '我们可以一起等水退下去。'])
    first_audible, interrupted = Event(), Event()
    provider = port.caregiver.automatic
    provider.set_policy('umwelt_mother_v3_en')

    def fake_stream(request, on_speech):
        response = transport('prepare', request)
        on_speech(response['delivered'])
        if first_audible.is_set():
            return {**response, 'speech_end': 'finished'}
        first_audible.set()
        assert interrupted.wait(5)
        return {**response, 'speech_end': 'interrupted'}

    monkeypatch.setattr(provider, '_stream', fake_stream)
    monkeypatch.setattr(provider, 'interrupt_speech', interrupted.set)
    adapter.stream_mother = True
    first = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
                                        payload_bytes=b'The bridge?'), idempotency_key='first', now=1)
    assert first['produced_event_ids'] == [] and first_audible.wait(5)
    eid, = adapter.poll_arrivals(now=2)
    assert adapter.store.events[eid].metadata['speech_end'] == 'speaking'
    assert adapter.mother_speaking and not interrupted.is_set()
    ambient = adapter.dispatch(ActionPlan(operation='speak', audience_scope='public_aloud',
                                          payload_bytes=b'That page has a map.'),
                               idempotency_key='aside', now=2)
    assert ambient['delivery_receipts']['mother'] == 'delivered'
    assert adapter.api_calls_used == 1 and not interrupted.is_set()
    packet, _, _, trigger = adapter._build_mother_packet_for_action(
        utt_text='That page has a map.', audience_scope='public_aloud')
    assert '你最近一段话已到达房间，梦漓还没有听取' in packet
    assert trigger == 'child_spoke'
    plan = AttentionPlan(selected_object_ids=('mother',))
    heard = batch_observation(adapter, adapter.consume(plan, budget_bytes=256, now=2))
    assert heard['mother_reply'] == '大雨下了一夜。'
    packet, _, _, trigger = adapter._build_mother_packet_for_action(
        utt_text='Did the river rise?', audience_scope='public_aloud', parent_events=(eid,))
    assert '梦漓还没有听取' not in packet
    assert '已到达的部分，她已经听取' in packet
    assert '梦漓在你还在讲的时候开口了' in packet
    assert trigger == 'child_replied'

    second = adapter.dispatch(ActionPlan(operation='speak', audience_scope='public_aloud',
                                         payload_bytes=b'Did the river rise?', parent_context_event_ids=(eid,)),
                              idempotency_key='second', now=3)
    followup, = adapter.finish_mother_speech()
    assert interrupted.is_set()
    assert adapter.store.events[eid].metadata['speech_end'] == 'interrupted'
    assert adapter.store.events[eid].payload_bytes.decode() == '大雨下了一夜。'
    followup_ev = adapter.store.events[followup]
    assert followup_ev.metadata['speech_end'] == 'finished'
    assert followup_ev.reply_to_action_ids == (second['action_id'],)
    assert followup_ev.in_reply_to_event_ids == (eid,)
    assert not adapter.mother_speaking
    assert adapter.state_dict()['store']['events'][eid]['metadata']['speech_end'] == 'interrupted'
    packet, _, _, _ = adapter._build_mother_packet_for_action(
        utt_text='The rain?', audience_scope='public_aloud', parent_events=(eid,))
    assert '梦漓还没有听取' in packet and '末尾是「大雨下了一夜。」' in packet
    another_aside = adapter.dispatch(ActionPlan(operation='speak', audience_scope='public_aloud',
                                               payload_bytes=b'Today is Tuesday.', parent_context_event_ids=(eid,)),
                                   idempotency_key='aside-after-generation', now=4)
    assert another_aside['delivery_receipts']['mother'] == 'delivered'
    assert adapter.api_calls_used == 2 and not adapter.mother_speaking
    addressed = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
                                           payload_bytes=b'Mom, can we wait?'),
                                 idempotency_key='explicit-while-unread', now=4)
    newest, = adapter.finish_mother_speech()
    assert adapter.store.events[newest].reply_to_action_ids == (addressed['action_id'],)
    assert adapter.store.cursors.get(('mengli', followup), 0) == 0
    adapter.consume(plan, budget_bytes=256, now=4)
    packet, _, _, _ = adapter._build_mother_packet_for_action(
        utt_text='Water over the bridge.', audience_scope='public_aloud', parent_events=(newest,))
    assert '你最近一段话她已经听完' in packet


def test_external_result_local_failure_is_reconciled_once(tmp_path, monkeypatch):
    port, adapter, _, transport = _make_v21_port(tmp_path, scripted_replies=['Hello.'])
    def fail():
        raise RuntimeError('local commit failed')
    monkeypatch.setattr(port.caregiver, 'commit_turn', fail)
    action = ActionPlan(operation='speak', intended_recipients=('mother',), payload_bytes=b'hi')
    with pytest.raises(RuntimeError, match='local commit failed'):
        adapter.dispatch(action, idempotency_key='one-call')
    job, = adapter.store.jobs.values()
    assert job.status == 'needs_reconciliation' and job.result_event_ids == ()
    calls = len(transport.calls)
    assert adapter.dispatch(action, idempotency_key='one-call')['duplicate']
    assert len(transport.calls) == calls


def test_unconfirmed_delivery_preserves_the_action_and_other_real_reading(tmp_path, monkeypatch):
    from scripts.ib_local.mengli_harness.mengli_world_client import DeliveryUnconfirmed

    port, adapter, _, _ = _make_v21_port(tmp_path)
    attempts = []

    def disconnected(turn):
        attempts.append(turn)
        raise DeliveryUnconfirmed('delivery not confirmed')

    monkeypatch.setattr(port.caregiver, 'reply', disconnected)
    action = ActionPlan(operation='speak', intended_recipients=('mother',), payload_bytes=b'hi')
    sent = adapter.dispatch(action, idempotency_key='one-call', now=1)
    job, = adapter.store.jobs.values()
    assert job.action_id == sent['action_id']
    assert job.status == 'needs_reconciliation' and job.result_event_ids == ()
    assert adapter.dispatch(action, idempotency_key='one-call', now=2)['duplicate']
    assert len(attempts) == 1
    adapter.replenish_ambient_book(now=2)
    reading = adapter.consume(AttentionPlan(selected_object_ids=('book',)), budget_bytes=32, now=2)
    assert reading.consumed_bytes > 0
    assert job.result_event_ids == ()


def test_action_credit_requires_actual_new_delivery(tmp_path):
    from types import SimpleNamespace
    port, adapter, _, _ = _make_v21_port(tmp_path)
    port.register_object('reader', lambda _: 'here')
    sent = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('reader',),
        decision_id='sender', payload_bytes=b'hello'), idempotency_key='send')
    eid, = sent['produced_event_ids']
    engine = SimpleNamespace(model=None)
    def recipients(key, reads):
        receipt = CreditReceipt(key, 'native', 1, (eid,), tuple(reads), ('attention',),
                                0.1, 'measured_external', 'nats')
        return [r['decision_id'] for r in adapter.deliver_credit(engine, receipt)]
    assert recipients('offered', []) == ['attention']
    _, _, fresh = adapter.store.consume_span('mengli', eid, 32)
    assert recipients('read', [fresh.consumption_id]) == ['attention', 'sender']
    _, _, repeat = adapter.store.consume_span('mengli', eid, 32, revisit=True)
    assert recipients('reread', [repeat.consumption_id]) == ['attention']


def test_unread_queue_survives_retention_pressure_and_restore():
    from scripts.ib_local.event_world_ledger import EventWorldStore, WorldEvent
    store = EventWorldStore(max_events=64)
    for i in range(66):
        store.commit_event(WorldEvent(str(i), 'mother', payload_bytes=b'message'))
    restored = EventWorldStore()
    restored.load_state_dict(store.state_dict())
    assert len(restored.unread_events_for('mengli', 'mother', 0)) == 66
    for i in range(4):
        assert restored.consume_span('mengli', str(i), 32)[0] == b'message'
    restored.commit_event(WorldEvent('66', 'mother', payload_bytes=b'next'))
    assert len(restored.events) == 64
    assert len(restored.unread_events_for('mengli', 'mother', 0)) == 63


def test_reply_context_is_derived_from_consumed_parent_not_the_room_flag(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path)
    port.awaiting_reply_from = 'mother'
    ev = adapter.commit_external_message(producer_id='mother', text='Which one?')
    def trigger(parents):
        return adapter._build_mother_packet_for_action(
            utt_text='This one.', audience_scope='directed_public', parent_events=parents)[3]
    assert trigger(()) == 'child_spoke'
    assert trigger((ev.event_id,)) == 'child_spoke'
    adapter.store.consume_span('mengli', ev.event_id, 99)
    port.awaiting_reply_from = None
    assert trigger((ev.event_id,)) == 'child_replied'


def test_legacy_compound_job_recovers_only_provider_events(tmp_path):
    _, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['Read here. @翻书:balloon'])
    adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother', 'book'),
        payload_bytes=b'balloon'), idempotency_key='shared', latency_s=1, now=2)
    state = adapter.state_dict()
    job, = state['store']['jobs'].values()
    page, reply = job.pop('result_event_ids')
    job['result_event_id'] = reply
    _, restored, _, _ = _make_v21_port(tmp_path)
    restored.load_state_dict(state)
    assert restored.poll_arrivals(now=3) == [page, reply]
    assert restored.poll_arrivals(now=4) == []
