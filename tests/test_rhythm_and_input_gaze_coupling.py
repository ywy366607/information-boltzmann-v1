"""Unit tests for ALIF fast/slow calm-reading rhythm and input-gaze awaiting coupling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.ib_local import alif_executive, autonomous_cycle, gaze_pointer
from scripts.ib_local.event_world_ledger import AttentionPlan, WorldEvent
from scripts.ib_local.event_world_runtime import input_gaze_signals, prepare_recipients
from scripts.ib_local.event_participation import pending_expressions
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
from scripts.ib_local.test_v21_event_driven_social_world import _make_v21_port
from scripts.ib_local.event_world_runtime import step as event_world_step
from scripts.ib_local.event_participation import event_participation


def _attach_world(tmp_path: Path):
    engine, archive = _v20_body(tmp_path / 'body')
    port, adapter, _, transport = _make_v21_port(tmp_path / 'port')
    engine.world = port
    port.attach_engine(engine)
    gp = gaze_pointer.configure(engine)
    gp.fingerprints = {
        'mother': torch.eye(gp.d_model, device=gp.device)[0],
        'book': torch.eye(gp.d_model, device=gp.device)[1],
    }
    gp._refresh_fp_center(snap=True)
    return engine, archive, port, adapter, transport, gp


def test_skip_reply_actions_isolates_linked_replies_from_calm_consume(tmp_path: Path):
    _, archive, _, adapter, _, _ = _attach_world(tmp_path)
    try:
        now = float(adapter.store.clocks.world_time)
        ev_mother = WorldEvent(
            event_id='ev:mother_reply',
            producer_id='mother',
            addressee_ids=('mengli',),
            audience_scope='directed_public',
            created_at=now,
            available_at=now,
            payload_bytes='妈妈的真实回复。'.encode('utf-8'),
            reply_to_action_ids=('act:pending1',),
        )
        ev_book = WorldEvent(
            event_id='ev:book_page',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=now,
            available_at=now,
            payload_bytes='书页里的科学事实。'.encode('utf-8'),
            reply_to_action_ids=(),
        )
        adapter.store.commit_event(ev_mother)
        adapter.store.commit_event(ev_book)

        assert adapter.has_linked_unread_reply({'act:pending1'}, now=now) is True
        assert adapter.linked_reply_objects({'act:pending1'}, now=now) == {'mother'}

        batch_calm = adapter.consume(
            AttentionPlan(('mother', 'book')),
            budget_bytes=256,
            now=now,
            skip_reply_actions={'act:pending1'},
        )
        assert [s.event_id for s in batch_calm.spans] == ['ev:book_page']
        assert adapter.has_linked_unread_reply({'act:pending1'}, now=now) is True

        batch_linked = adapter.consume(
            AttentionPlan(('mother',)),
            budget_bytes=256,
            now=now,
            exclusive_reply_actions={'act:pending1'},
        )
        assert [s.event_id for s in batch_linked.spans] == ['ev:mother_reply']
        assert adapter.has_linked_unread_reply({'act:pending1'}, now=now) is False
    finally:
        archive.close()


def test_calm_piece_runs_with_unrelated_carried_and_preserves_receive_phase(tmp_path: Path, monkeypatch):
    engine, archive, port, adapter, _, gp = _attach_world(tmp_path)
    try:
        # Toy _v20_body uses small memory capacity; raise read-credit limit for objective pieces.
        engine.model.memory._read_credit_limit = 4096
        monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **k: dict(
            intended_recipients=('mother',), decision_id=adapter.store.next_id('send'), policy_version=0))
        port.caregiver = None
        port.auto_commit = False

        # Issue a real pending expression (real decision_context & _program_question_state).
        event_participation(engine)['phase'] = 'express'
        ev_express = event_world_step(engine, torch.randn(engine.model.encoder.out_features, 4))
        assert ev_express.get('event_world', {}).get('phase') == 'express'
        pending = pending_expressions(engine)
        assert len(pending) == 1
        action_id = pending[0]['action_id']
        assert event_participation(engine)['phase'] == 'receive'

        autonomous_cycle.configure(engine)
        alif_executive.configure(engine, piece_bytes=64)

        # Hold ALIF sub-threshold so step_body runs calm sensory reading while waiting.
        engine.alif_executive_state['pending_spike'] = False
        engine.alif_executive_state['v'] = 0.0
        engine.alif_executive_state['a'] = 10.0

        now = float(adapter.store.clocks.world_time)
        adapter.store.commit_event(WorldEvent(
            event_id='ev:book_calm',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=now,
            available_at=now,
            payload_bytes=('浮力定律：阿基米德原理指出浸在流体中的物体受到向上的浮力。' * 2).encode('utf-8'),
            reply_to_action_ids=(),
        ))

        calm_before = int(engine.alif_executive_state['calm_pieces'])
        _, ev_calm = alif_executive.step_body(engine)
        assert int(engine.alif_executive_state['calm_pieces']) == calm_before + 1
        assert ev_calm.get('kind') == 'calm_sensory_piece'
        assert 'ev:book_calm' in tuple(event_participation(engine)['last_consumed'])
        assert event_participation(engine)['phase'] == 'receive'
        assert [p['action_id'] for p in pending_expressions(engine)] == [action_id]

        # Now deliver a linked unread reply from mother; next step_body wakes receive_step immediately.
        adapter.commit_external_message(
            producer_id='mother',
            text='是的，浮力等于排开流体的重力。',
            reply_to_action_ids=(action_id,),
        )
        signals = input_gaze_signals(engine, adapter, adapter.visible_cues())
        assert 'mother' in signals['awaiting_from']
        engine.alif_executive_state['pending_spike'] = False
        _, ev_recv = alif_executive.step_body(engine)
        assert ev_recv.get('kind') != 'calm_sensory_piece'
        assert any(
            adapter.store.events[eid].reply_to_action_ids == (action_id,)
            for eid in ev_recv.get('event_world', {}).get('event_ids', [])
        )
        assert pending_expressions(engine) == []
    finally:
        archive.close()


def test_multi_object_awaiting_stop_cap_and_exact_replay_parity(tmp_path: Path):
    engine, archive, _, adapter, _, gp = _attach_world(tmp_path)
    try:
        gp.ensure_object(engine, 'mother', b'caregiver mother')
        gp.ensure_object(engine, 'book', b'passive storybook')
        cues = [
            {'object_id': 'book', 'kind': 'book', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
            {'object_id': 'mother', 'kind': 'caregiver', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
        ]

        # Direct _eval_sequential_logits replay parity: when recency[:, 1] == 0.0,
        # stop_cap applies only on pick 0, preserving exact bit-identical replay of legacy traces.
        dev = gp.device
        dual = gp._dual()
        h = torch.randn(dual.q_in_state.in_features, device=dev)
        u = torch.randn(dual.q_in_utt.in_features, device=dev)
        ctx = torch.randn(dual.q_in_ctx.in_features, device=dev)
        keys = torch.stack([gp.fingerprints['book'], gp.fingerprints['mother']], dim=0).to(dev)
        obj_states = gp._other_state_batch(['book', 'mother'])
        unread_flags = torch.tensor([1.0, 1.0], device=dev)
        prior_vec = torch.tensor([10.0, 0.0], device=dev)
        recency_legacy = torch.zeros(2, 2, device=dev)
        step0 = [{'avail': [0, 1], 'local_choice': 0, 'budget_norm': 1.0}]
        step01 = step0 + [{'avail': [1], 'local_choice': 0, 'budget_norm': 0.5}]
        rep_a0 = gp._eval_sequential_logits(
            kind='in', h=h, u=u, ctx=ctx, keys=keys, recency=recency_legacy,
            obj_states=obj_states, unread_flags=unread_flags, prior_vec=prior_vec,
            steps_meta=step0, stop_logit_bias=100.0,
        )
        rep_a01 = gp._eval_sequential_logits(
            kind='in', h=h, u=u, ctx=ctx, keys=keys, recency=recency_legacy,
            obj_states=obj_states, unread_flags=unread_flags, prior_vec=prior_vec,
            steps_meta=step01, stop_logit_bias=100.0,
        )
        # With recency[:, 1] == 0.0, step 1 STOP is uncapped (stop_logit >= 100) so second pick logp is tiny.
        assert float((rep_a01['path_logp'] - rep_a0['path_logp']).item()) < -50.0

        # With recency[1, 1] == 1.0 ('mother' awaiting), step 1 STOP is capped at cand_logits + 0.0.
        recency_await = torch.tensor([[0.0, 0.0], [0.0, 1.0]], device=dev)
        rep_b0 = gp._eval_sequential_logits(
            kind='in', h=h, u=u, ctx=ctx, keys=keys, recency=recency_await,
            obj_states=obj_states, unread_flags=unread_flags, prior_vec=prior_vec,
            steps_meta=step0, stop_logit_bias=100.0,
        )
        rep_b01 = gp._eval_sequential_logits(
            kind='in', h=h, u=u, ctx=ctx, keys=keys, recency=recency_await,
            obj_states=obj_states, unread_flags=unread_flags, prior_vec=prior_vec,
            steps_meta=step01, stop_logit_bias=100.0,
        )
        assert float((rep_b01['path_logp'] - rep_b0['path_logp']).item()) > -3.0

        # Multi-object awaiting coupling end-to-end through select_attention_sequence:
        # push book first on pick 0 and set in_null_logit huge; mother in awaiting_from
        # keeps STOP capped on pick 1 so mother is picked and behavior_logp matches path_logp.
        with torch.no_grad():
            dual.in_null_logit.fill_(100.0)
        picks_with_mother = 0
        for seed in range(24):
            rng_s = np.random.default_rng(seed)
            dec = gp.select_attention_sequence(
                engine,
                cues,
                budget_bytes=256,
                max_picks=2,
                rng=rng_s,
                awaiting_from={'mother'},
                causal_values={'book': 12.0, 'mother': 0.0, 'none': 0.0},
            )
            entry = gp._pending_ledger[dec['decision_id']]
            assert abs(float(entry['behavior_logp']) - float(dec['path_logp'])) < 1e-6
            if 'mother' in dec['selected_object_ids']:
                picks_with_mother += 1
        assert picks_with_mother > 0
    finally:
        archive.close()


def test_idle_input_refusal_lowers_stop_logit_without_distorting_object_preference(tmp_path: Path):
    engine, archive, port, adapter, _, gp = _attach_world(tmp_path)
    try:
        gp.ensure_object(engine, 'mother', b'caregiver mother')
        gp.ensure_object(engine, 'book', b'passive storybook')
        dual = gp._dual()
        with torch.no_grad():
            dual.in_null_logit.fill_(3.0)
        gp.baseline_g.fill_(0.5)
        cues = [
            {'object_id': 'book', 'kind': 'book', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
            {'object_id': 'mother', 'kind': 'caregiver', 'has_unread': True, 'unread_count': 1, 'unread_bytes': 64},
        ]

        # Sample a step-0 STOP decision under unread cues (stop_cap=0.0 gives ~50% STOP).
        dec_stop = None
        for seed in range(64):
            dec = gp.select_attention_sequence(
                engine, cues, budget_bytes=256, max_picks=2,
                rng=np.random.default_rng(seed),
                causal_values={'book': 1.0, 'mother': 0.0, 'none': 0.0},
            )
            if not dec['selected_object_ids']:
                dec_stop = dec
                break
        assert dec_stop is not None

        keys = torch.stack([gp.relative_fingerprint('book'), gp.relative_fingerprint('mother')], dim=0)
        in_null_before = float(dual.in_null_logit.item())
        baseline_g_before = float(gp.baseline_g.item())
        baselines_before = dict(gp._event_baselines)

        # Measure pre-refusal relative object score difference (book vs mother).
        dev = gp.device
        h0 = torch.randn(dual.q_in_state.in_features, device=dev)
        u0 = torch.randn(dual.q_in_utt.in_features, device=dev)
        ctx0 = torch.randn(dual.q_in_ctx.in_features, device=dev)
        rec0 = torch.zeros(2, 2, device=dev)
        with torch.no_grad():
            obj_before = gp._compute_observe_logits(h0, u0, ctx0, keys, rec0)
            gap_before = float((obj_before[0] - obj_before[1]).item())

        res = gp.settle_idle_input_refusal(dec_stop['decision_id'])
        assert res['applied'] is True
        assert res['application_status'] == 'applied_idle_refusal'
        assert res['advantage'] <= -0.02
        assert float(dual.in_null_logit.item()) < in_null_before
        assert float(gp.baseline_g.item()) == baseline_g_before
        assert gp._event_baselines == baselines_before
        assert dec_stop['decision_id'] not in gp._pending_ledger

        with torch.no_grad():
            obj_after = gp._compute_observe_logits(h0, u0, ctx0, keys, rec0)
            gap_after = float((obj_after[0] - obj_after[1]).item())
        # Refusing unread input pulls down STOP while keeping higher-value object rank ('book' >= 'mother').
        assert gap_after >= gap_before - 1e-6

        # Wait when inbox genuinely has NO unread items: event_world_runtime must NOT charge refusal.
        in_null_mid = float(dual.in_null_logit.item())
        engine.world.event_world_v21.store.objects.pop('book', None)
        port.presence_roster.pop('book', None)
        event_participation(engine)['phase'] = 'receive'
        from scripts.ib_local.event_world_runtime import step as ew_step
        wait_ev = ew_step(engine, torch.randn(engine.model.encoder.out_features, 4))
        assert wait_ev['kind'] == 'event_wait'
        assert wait_ev['event_world']['idle_refusal'] is None
        assert float(dual.in_null_logit.item()) == in_null_mid
    finally:
        archive.close()


def test_away_speaker_unread_message_stays_readable_but_unsendable(tmp_path: Path, monkeypatch):
    engine, archive, port, adapter, _, gp = _attach_world(tmp_path)
    try:
        adapter.commit_external_message(
            producer_id='mother',
            text='离开前写下的回应。',
            reply_to_action_ids=('act:pending1',),
        )
        port.leave_scene('mother')

        cues = adapter.visible_cues()
        mother_cue = next((c for c in cues if c['object_id'] == 'mother'), None)
        assert mother_cue is not None
        assert mother_cue['presence'] == 'away'
        assert mother_cue['has_unread'] is True
        assert mother_cue['readable_now'] is True
        assert adapter.has_linked_unread_reply({'act:pending1'}) is True

        seen_recipient_ids: list[str] = []

        def capture_recipients(_eng, rec_cues, *a, **k):
            seen_recipient_ids.extend(str(c['object_id']) for c in rec_cues)
            return dict(intended_recipients=(), decision_id=adapter.store.next_id('send'), policy_version=0)

        monkeypatch.setattr(gp, 'select_action_recipients', capture_recipients)
        prepare_recipients(engine)
        assert 'mother' not in seen_recipient_ids

        # Once the unread message is consumed, the away speaker vanishes from visible_cues.
        batch = adapter.consume(AttentionPlan(('mother',)), budget_bytes=256)
        assert not batch.empty
        assert all(c['object_id'] != 'mother' for c in adapter.visible_cues())
    finally:
        archive.close()


def test_calm_wait_empty_preserves_alif_baselines(tmp_path: Path):
    engine, archive, port, adapter, _, gp = _attach_world(tmp_path)
    try:
        alif_executive.configure(engine, piece_bytes=64)
        st = engine.alif_executive_state
        st['pending_spike'] = False
        st['v'] = 0.0
        st['a'] = 10.0
        st['nll_ema'] = 1.5
        st['nll_var'] = 0.25
        st['nll_count'] = 3

        port.leave_scene('mother')
        now = float(adapter.store.clocks.world_time)
        adapter.store.commit_event(WorldEvent(
            event_id='ev:book_unlinked',
            producer_id='book',
            addressee_ids=('mengli',),
            audience_scope='book_page',
            created_at=now,
            available_at=now,
            payload_bytes='书页里的科学。'.encode('utf-8'),
            reply_to_action_ids=(),
        ))
        with torch.no_grad():
            gp._dual().in_null_logit.fill_(20.0)
        null_before = float(gp._dual().in_null_logit.item())

        ev_wait = None
        for seed in range(64):
            engine.rng = np.random.default_rng(seed)
            ev = alif_executive.calm_sensory_piece(engine, torch.randn(engine.model.encoder.out_features, 4))
            if ev.get('kind') == 'calm_wait_empty':
                ev_wait = ev
                break
        assert ev_wait is not None
        assert float(st['nll_ema']) == 1.5
        assert float(st['nll_var']) == 0.25
        assert int(st['nll_count']) == 3
        assert float(gp._dual().in_null_logit.item()) < null_before
    finally:
        archive.close()


def test_v21_interrupt_ignores_stale_v20_social_flags_but_honors_live_inbox(tmp_path: Path):
    engine, archive, port, _, _, _ = _attach_world(tmp_path)
    try:
        assert getattr(port, 'event_world_v21', None) is not None
        port.awaiting_reply_from = 'mother'
        port.pending_social_followup = True
        assert port.has_pending_interrupt() is False
        assert port.has_followup_opportunity() is False

        port._participant_queue.append(('dad', 'Hi MengLi!'))
        assert port.has_pending_interrupt() is True
        port._participant_queue.clear()
        assert port.has_pending_interrupt() is False

        # Legacy v20 mode (without event_world_v21) retains original social-flag behavior.
        port.event_world_v21 = None
        assert port.has_pending_interrupt() is True
        assert port.has_followup_opportunity() is True
    finally:
        archive.close()
