"""Unit tests for Five-Phase viability closure (ambient book replenishment, condition retention & store bounds)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.ib_local import alif_executive, autonomous_cycle, gaze_pointer
from scripts.ib_local.event_world_ledger import AttentionPlan, EventWorldStore, WorldEvent
from scripts.ib_local.event_world_runtime import prepare_recipients
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
from scripts.ib_local.test_v21_event_driven_social_world import _make_v21_port
from scripts.ib_local.event_participation import carry_expressions, event_participation


def _attach_world(tmp_path: Path, *, with_ambient: bool = False):
    engine, archive = _v20_body(tmp_path / 'body')
    port, adapter, _, transport = _make_v21_port(tmp_path / 'port')
    if with_ambient:
        port.ambient_book_in_calm = True
        port.caregiver = None
    engine.world = port
    port.attach_engine(engine)
    gp = gaze_pointer.configure(engine)
    gp.fingerprints = {
        'mother': torch.eye(gp.d_model, device=gp.device)[0],
        'book': torch.eye(gp.d_model, device=gp.device)[1],
    }
    gp._refresh_fp_center(snap=True)
    return engine, archive, port, adapter, transport, gp


def test_replenish_ambient_book_skips_unlinked_and_replenishes_when_only_linked_unread(tmp_path: Path):
    _, archive, port, adapter, _, _ = _attach_world(tmp_path, with_ambient=True)
    try:
        now = float(adapter.store.clocks.world_time)
        ev_unlinked = WorldEvent(
            event_id='ev:book_unlinked',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=now,
            available_at=now,
            payload_bytes='Already present unlinked page.'.encode('utf-8'),
            reply_to_action_ids=(),
        )
        adapter.store.commit_event(ev_unlinked)
        # Existing unlinked unread book page suppresses replenishment.
        assert adapter.replenish_ambient_book(budget_bytes=128, now=now) is None

        # Mark unlinked page consumed; add a pending-linked book reply.
        adapter.consume(AttentionPlan(('book',)), budget_bytes=256, now=now)
        ev_linked = WorldEvent(
            event_id='ev:book_linked',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=now,
            available_at=now,
            payload_bytes='Linked reply page for pending action.'.encode('utf-8'),
            reply_to_action_ids=('act:pending1',),
        )
        adapter.store.commit_event(ev_linked)

        reads_before = int(port.ambient_reads)
        calls_before = int(adapter.api_calls_used)
        ev_new = adapter.replenish_ambient_book(
            budget_bytes=128,
            now=now,
            skip_reply_actions={'act:pending1'},
        )
        assert ev_new is not None
        assert ev_new.producer_id == 'book'
        assert ev_new.causal_link_kind == 'ambient_page'
        assert ev_new.reply_to_action_ids == ()
        assert int(port.ambient_reads) == reads_before + 1
        assert int(adapter.api_calls_used) == calls_before

        # Calm consume with skip_reply_actions consumes only the replenished page, leaving ev_linked intact.
        batch = adapter.consume(
            AttentionPlan(('book',)),
            budget_bytes=512,
            now=now,
            skip_reply_actions={'act:pending1'},
        )
        assert [s.event_id for s in batch.spans] == [ev_new.event_id]
        assert adapter.has_linked_unread_reply({'act:pending1'}, now=now) is True
    finally:
        archive.close()


def test_poll_arrivals_stays_pure_without_replenishing_book(tmp_path: Path):
    _, archive, port, adapter, _, _ = _attach_world(tmp_path, with_ambient=True)
    try:
        reads_before = int(port.ambient_reads)
        events_before = len(adapter.store.events)
        arrived = adapter.poll_arrivals()
        assert arrived == []
        assert int(port.ambient_reads) == reads_before
        assert len(adapter.store.events) == events_before
    finally:
        archive.close()


def test_idle_stop_refusal_works_on_replenished_ambient_page(tmp_path: Path):
    engine, archive, _, adapter, _, gp = _attach_world(tmp_path, with_ambient=True)
    try:
        engine.model.memory._read_credit_limit = 4096
        autonomous_cycle.configure(engine)
        alif_executive.configure(engine, piece_bytes=64)
        dual = gp._dual()
        with torch.no_grad():
            dual.in_null_logit.fill_(3.0)
        before_null = float(dual.in_null_logit.detach().cpu().item())

        # Replenish 1 ambient page and let the real selector pick STOP on at least one seed.
        ev_amb = adapter.replenish_ambient_book(budget_bytes=64)
        assert ev_amb is not None and ev_amb.causal_link_kind == 'ambient_page'
        cues = [c for c in adapter.visible_cues() if c.get('readable_now', False)]
        dec_stop = None
        for seed in range(32):
            dec = gp.select_attention_sequence(
                engine,
                cues,
                budget_bytes=64,
                max_picks=2,
                rng=np.random.default_rng(seed),
                causal_values={'book': 0.0, 'mother': 0.0, 'none': 0.0},
            )
            if not dec['selected_object_ids']:
                dec_stop = dec
                break
            gp._pending_ledger.pop(dec['decision_id'], None)
        assert dec_stop is not None
        res = gp.settle_idle_input_refusal(dec_stop['decision_id'])
        assert res['applied'] is True and res['advantage'] < 0.0
        after_null = float(dual.in_null_logit.detach().cpu().item())
        assert after_null < before_null
    finally:
        archive.close()


def test_calm_sensory_piece_retains_observed_condition_on_ambient_span(tmp_path: Path):
    engine, archive, _, adapter, _, _ = _attach_world(tmp_path, with_ambient=True)
    try:
        engine.model.memory._read_credit_limit = 4096
        autonomous_cycle.configure(engine)
        alif_executive.configure(engine, piece_bytes=64)
        engine.alif_executive_state['pending_spike'] = False
        engine.alif_executive_state['v'] = 0.0

        ev = alif_executive.calm_sensory_piece(engine, torch.randn(engine.model.encoder.out_features, 4))
        assert ev['kind'] == 'calm_sensory_piece'
        assert ev['external_bytes'] > 0
        spans = ev['world']['event_spans']
        assert len(spans) >= 1
        eid = spans[-1]['event_id']
        stored = adapter.store.events[eid]
        cond = stored.metadata.get('_observed_condition', {}).get('mengli')
        assert isinstance(cond, dict)
        assert len(cond['body_key']) == engine.model.gaze_pointer.d_model

        # Exposed as retained reference condition_key in prepare_recipients.
        dec = prepare_recipients(engine)
        assert dec['decision_id'].startswith('dec_out:')
        refs = adapter.store.observed_references('mengli', adapter.default_budget_bytes, adapter.store.clocks.world_time)
        assert any(r.event_id == eid for r in refs)
    finally:
        archive.close()


def test_event_world_store_prunes_consumed_ambient_pages_without_evicting_unread_or_social():
    store = EventWorldStore(max_events=64, max_consumed_ambient_pages=2)
    t = 10.0
    ev_mother = WorldEvent(
        event_id='ev:mother_1',
        producer_id='mother',
        addressee_ids=('mengli',),
        audience_scope='directed_public',
        created_at=t,
        available_at=t,
        payload_bytes=b'hello dear',
        causal_link_kind='reply',
    )
    store.commit_event(ev_mother)
    store.cursors[('mengli', ev_mother.event_id)] = len(ev_mother.payload_bytes)

    consumed_ids = []
    for i in range(5):
        ev = WorldEvent(
            event_id=f'ev:amb_{i}',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=t + i,
            available_at=t + i,
            payload_bytes=f'page {i}'.encode('utf-8'),
            causal_link_kind='ambient_page',
        )
        store.commit_event(ev)
        store.cursors[('mengli', ev.event_id)] = len(ev.payload_bytes)
        consumed_ids.append(ev.event_id)

    # Add one unread ambient_page — pruning runs on commit and must keep it + newest 2 consumed.
    ev_unread = WorldEvent(
        event_id='ev:amb_unread',
        producer_id='book',
        addressee_ids=('mengli',),
        audience_scope='book_page',
        created_at=t + 6,
        available_at=t + 6,
        payload_bytes=b'unread ambient page',
        causal_link_kind='ambient_page',
    )
    store.commit_event(ev_unread)

    assert 'ev:mother_1' in store.events
    assert 'ev:amb_unread' in store.events
    for old_id in consumed_ids[:3]:
        assert old_id not in store.events
    for keep_id in consumed_ids[3:]:
        assert keep_id in store.events


def test_calm_sensory_piece_does_not_replenish_on_toy_port_without_source(tmp_path: Path):
    engine, archive, port, adapter, _, _ = _attach_world(tmp_path, with_ambient=False)
    try:
        engine.model.memory._read_credit_limit = 4096
        autonomous_cycle.configure(engine)
        alif_executive.configure(engine, piece_bytes=64)
        now = float(adapter.store.clocks.world_time)
        ev_linked = WorldEvent(
            event_id='ev:linked_only',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=now,
            available_at=now,
            payload_bytes=b'Linked reply page kept for executive settlement.',
            reply_to_action_ids=('act:pending1',),
        )
        adapter.store.commit_event(ev_linked)
        carry_expressions(event_participation(engine), [{'action_id': 'act:pending1'}])
        reads_before = int(port.ambient_reads)
        ev = alif_executive.calm_sensory_piece(engine, torch.randn(engine.model.encoder.out_features, 4))
        assert ev['kind'] == 'calm_wait_empty'
        assert int(port.ambient_reads) == reads_before
        assert not any(e.causal_link_kind == 'ambient_page' for e in adapter.store.events.values())
    finally:
        archive.close()


def test_calm_piece_ignores_linked_only_mother_and_consumes_replenished_book(tmp_path: Path):
    engine, archive, _, adapter, _, gp = _attach_world(tmp_path, with_ambient=True)
    try:
        engine.model.memory._read_credit_limit = 4096
        autonomous_cycle.configure(engine)
        alif_executive.configure(engine, piece_bytes=64)
        dual = gp._dual()
        with torch.no_grad():
            dual.in_null_logit.fill_(-5.0)
        now = float(adapter.store.clocks.world_time)
        ev_mother_linked = WorldEvent(
            event_id='ev:mother_linked_only',
            producer_id='mother',
            addressee_ids=('mengli',),
            audience_scope='directed_public',
            created_at=now,
            available_at=now,
            payload_bytes='Linked mother reply waiting for executive receive.'.encode('utf-8'),
            reply_to_action_ids=('act:pending1',),
        )
        adapter.store.commit_event(ev_mother_linked)
        carry_expressions(event_participation(engine), [{'action_id': 'act:pending1'}])
        # Record high target_g_ema for mother to verify calm cue filtering excludes linked-only mother.
        gp.baseline_g.fill_(0.0)
        gp.target_g_ema['mother'] = 5.0
        assert [c['object_id'] for c in adapter.visible_cues() if c.get('has_unread')] == ['mother']
        assert [c['object_id'] for c in adapter.calm_consumable_cues(skip_reply_actions={'act:pending1'})] == []

        ev = alif_executive.calm_sensory_piece(engine, torch.randn(engine.model.encoder.out_features, 4))
        assert ev['kind'] == 'calm_sensory_piece'
        assert ev['external_bytes'] > 0
        spans = ev['world']['event_spans']
        assert len(spans) == 1 and spans[0]['producer_id'] == 'book'
        eid = spans[0]['event_id']
        assert adapter.store.events[eid].causal_link_kind == 'ambient_page'
        assert isinstance((adapter.store.events[eid].metadata or {}).get('_observed_condition', {}).get('mengli'), dict)
        assert adapter.has_linked_unread_reply({'act:pending1'}, now=now) is True
    finally:
        archive.close()
