"""Real event/reference/action/learning contracts, not a capability study."""
from dataclasses import asdict, replace
import copy

import numpy as np
import pytest
import torch

from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan, EventWorldStore, EventReference
from scripts.ib_local.gaze_sensory import encode_sensory_batch, encode_sensory_bytes
from scripts.ib_local.test_v21_event_driven_social_world import _make_v21_port
from scripts.ib_local.event_participation import active_expression, event_participation


def observed(port, adapter, text='The balloon rises because the air inside is warmer.'):
    ev = adapter.commit_external_message(producer_id='book', text=text)
    adapter.consume(AttentionPlan(('book',)), budget_bytes=len(text.encode('utf-8')))
    return ev, adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)[0]


def test_reference_is_explicit_known_content_and_not_causal_ancestry(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['What part would you like to explore?'])
    ev, ref = observed(port, adapter)
    current = adapter.commit_external_message(producer_id='book', text='A different current page about polar ice.')
    adapter.store.consume_span('mengli', current.event_id, 128)
    port.shared_page_bytes = bytearray(b'An unread queued page.')
    adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
        payload_bytes=b'Why does that happen?', references=(ref,)), idempotency_key='pointed')
    packet = port.mother_transcript[-2][1]
    assert bytes.fromhex(ref.payload_hex).decode() in packet
    assert 'polar ice' not in packet
    assert '[梦漓] Why does that happen?' in packet
    record = adapter.store.actions[adapter.store.action_by_key['pointed']]
    assert record.parent_context_event_ids == (ev.event_id,)
    assert record.references == (ref,)
    # A provenance edge on its own must never turn into communicated content.
    adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
        payload_bytes=b'Hello.', parent_context_event_ids=(ev.event_id,)), idempotency_key='ancestry')
    packet = port.mother_transcript[-2][1]
    assert 'polar ice' in packet
    assert 'The balloon rises' not in packet


def test_explicit_tool_query_keeps_its_pointed_context_and_reply_ancestry(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path)
    seen = []
    port.register_tool('lookup', lambda message: seen.append(message) or 'A lookup result.')
    ev, ref = observed(port, adapter)
    receipt = adapter.dispatch(ActionPlan(operation='tool_call', intended_recipients=('tool:lookup',),
        query_text='Compare that case.', references=(ref,)), idempotency_key='query-and-reference')
    assert seen == ['Compare that case.\n\n' + bytes.fromhex(ref.payload_hex).decode()]
    reply = adapter.store.events[receipt['produced_event_ids'][0]]
    assert reply.in_reply_to_event_ids == (ev.event_id,)


def test_partial_read_never_discloses_unread_tail_and_bad_reference_has_no_side_effect(tmp_path):
    port, adapter, _, transport = _make_v21_port(tmp_path)
    text = '妈妈读到了一句话。接下来是尚未读到的另一句。'
    ev = adapter.commit_external_message(producer_id='book', text=text)
    assert not adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
    adapter.consume(AttentionPlan(('book',)), budget_bytes=12)
    ref, = adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
    assert bytes.fromhex(ref.payload_hex).decode('utf-8') == '妈妈读到'
    forged = replace(ref, payload_end=len(ev.payload_bytes), payload_hex=ev.payload_bytes.hex())
    before = copy.deepcopy(adapter.store.state_dict())
    with pytest.raises(ValueError, match='previously consumed'):
        adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
            references=(forged,)), idempotency_key='unread')
    assert adapter.store.actions == {}
    assert adapter.store.events == _restore_store(before).events
    assert adapter.api_calls_used == 0


def _restore_store(state):
    store = EventWorldStore()
    store.load_state_dict(state)
    return store


def test_reference_snapshot_restore_duplicate_and_next_reply_can_be_referenced(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path)
    received = []
    port.register_object('reader', lambda message: received.append(message) or 'I can see the passage you mean.')
    _, ref = observed(port, adapter)
    plan = ActionPlan(operation='point', intended_recipients=('reader',), references=(ref,))
    receipt = adapter.dispatch(plan, idempotency_key='shared-place')
    assert receipt['reference_bytes'] == len(bytes.fromhex(ref.payload_hex))
    assert len(received) == 1
    assert received[0] == bytes.fromhex(ref.payload_hex).decode()
    restored = _restore_store(adapter.store.state_dict())
    assert restored.actions[receipt['action_id']].references == (ref,)
    # Eviction does not rewrite the issued payload or cause a duplicate dispatch.
    adapter.store.events.pop(ref.event_id)
    adapter.store.event_order.remove(ref.event_id)
    assert adapter.dispatch(plan, idempotency_key='shared-place')['duplicate']
    assert len(received) == 1
    batch = adapter.consume(AttentionPlan(('reader',)), budget_bytes=1600)
    assert not batch.empty
    refs = adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
    assert any(bytes.fromhex(r.payload_hex).rstrip() == b'I can see the passage you mean.' for r in refs)


def test_batched_known_byte_encoding_matches_scalar_body_embedding(tmp_path):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    body, archive = _v20_body(tmp_path)
    try:
        payloads = [b'', b'yes', '妈妈正在看书。'.encode(), bytes(range(256))*3]
        gp_dim = body.model.encoder.in_features
        expected = torch.stack([encode_sensory_bytes(body, p, d_model=gp_dim, device=torch.device('cpu'))
                                for p in payloads])
        actual = encode_sensory_batch(body, payloads, d_model=gp_dim, device=torch.device('cpu'))
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    finally:
        archive.close()


def test_reference_prior_mass_is_not_multiplied_by_retained_event_count(tmp_path):
    from scripts.ib_local.gaze_pointer import configure
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    body, archive = _v20_body(tmp_path)
    try:
        gp = configure(body)
        mother = dict(object_id='mother', label='Mother', description='A conversation partner')
        ref = EventReference('event:1', 0, 11, b'A real word'.hex())
        def select(count):
            cues = [mother] + [dict(object_id=f'reference:{i}', reference=asdict(ref)) for i in range(count)]
            return gp.select_action_recipients(body, cues, max_picks=1, rng=np.random.default_rng(2))
        one, four = select(1), select(4)
        p1 = one['step_probs'][0]['probs']['1']
        p4 = sum(four['step_probs'][0]['probs'][str(i)] for i in range(1, 5))
        assert abs(p1-p4) <= 5e-4
        assert set(gp.fingerprints) == {'mother'}
        assert gp._pending_ledger[four['decision_id']]['baseline_key'] == 'out:mother'
    finally:
        archive.close()


def test_native_point_expression_and_actual_reply_use_the_same_frozen_content(tmp_path, monkeypatch):
    from tests.test_shared_event_consequence import routed_body
    from scripts.ib_local.event_world_runtime import step as event_world_step
    body, archive, port, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        _, ref = observed(port, adapter)
        gp = body.model.gaze_pointer
        monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **k: dict(
            intended_recipients=('mother',), references=[asdict(ref)],
            decision_id='point-expression', policy_version=0))
        event_participation(body)['phase'] = 'express'
        event_world_step(body, torch.randn(8, 4))
        pending = copy.deepcopy(active_expression(body))
        assert pending['reference_key'] is not None
        assert not torch.equal(pending['conditioned_action'], pending['action'])
        torch.testing.assert_close(pending['conditioned_action'],
            gp.recipient_action(pending['action'], pending['recipient_keys'], pending['reference_key']))
        record = adapter.store.actions[pending['action_id']]
        assert record.references == (ref,)
        result = event_world_step(body, torch.randn(8, 4))
        assert result['response_condition_learning']['applied']
        slot = int(result['episode_slot'])
        torch.testing.assert_close(body.model.memory.action[slot], pending['conditioned_action'])
        assert body._event_reference_key is None
    finally:
        archive.close()


def test_content_reread_is_order_sensitive_without_committing_a_new_observation(tmp_path):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.event_world_runtime import reference_action_key
    body, archive = _v20_body(tmp_path)
    try:
        a, b = b'The child says: Alice gives Bob a book.', b'The child says: Bob gives Alice a book.'
        def ref(raw):
            return EventReference('numerical-content-read', 0, len(raw), raw.hex())
        recurrent = body.recurrent.clone()
        model = copy.deepcopy(body.model.state_dict())
        history = body.table.history
        ka = reference_action_key(body, (ref(a),))
        kb = reference_action_key(body, (ref(b),))
        assert ka.shape == kb.shape == (body.model.encoder.in_features,)
        assert not torch.allclose(ka, kb, rtol=1e-5, atol=1e-7)
        # The represented endpoint must agree with the same body's actual
        # temporal endpoint, even when both sequences start with identical bytes.
        from scripts.ib_local.language_action import read_only_live_probs, FLOOR
        ids = np.frombuffer(a, dtype=np.uint8).copy()
        probs = read_only_live_probs(body.table, ids, advance_history=False)
        with torch.no_grad():
            _, _, _, h, _ = body.model.predict_observed(
                torch.as_tensor(ids.astype(np.int64))[None], recurrent.clone(),
                torch.as_tensor(np.log(np.maximum(probs, FLOOR)))[None], decode=False)
        terminal = h[0, -1] if h.ndim == 3 else h[-1]
        torch.testing.assert_close(ka, torch.nn.functional.normalize(terminal.float(), dim=-1, eps=1e-6))
        assert torch.equal(body.recurrent, recurrent)
        assert body.table.history == history
        from test_joint_world_cycle import assert_same_saved_values
        assert_same_saved_values(model, body.model.state_dict())
    finally:
        archive.close()


def test_selected_reference_eligibility_and_optimizer_resume_exactly(tmp_path):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import GazeObjectPointer, configure
    body, archive = _v20_body(tmp_path)
    try:
        gp = configure(body)
        raw = b'A passage about a warm balloon.'
        cues = [dict(object_id='mother', label='Mother'),
                dict(object_id='reference:event:1', reference=asdict(EventReference('event:1', 0, len(raw), raw.hex())))]
        for seed in range(30):
            dec = gp.select_action_recipients(body, cues, max_picks=2, rng=np.random.default_rng(seed))
            if dec['references'] and dec['intended_recipients'] == ('mother',):
                break
        else:
            pytest.fail('could not select the numerical joint reference/address trace')
        entry = gp._pending_ledger[dec['decision_id']]
        assert 'keys' not in entry  # Frozen eligibility, not N copies of the reference pool.
        assert any(k.startswith('eligibility_') and torch.count_nonzero(v) for k,v in entry.items())
        clone = GazeObjectPointer(gp.d_model, d_gaze=gp.d_gaze)
        clone.load_state_dict(copy.deepcopy(gp.state_dict()))
        clone.load_dynamic_state(copy.deepcopy(gp.export_dynamic_state()))
        before = {k:v.clone() for k,v in gp.state_dict().items()}
        args = dict(settlement_id='numerical-future-target', measured_value=.1, evidence_kind='measured_external')
        assert gp.settle_decision_credit(dec['decision_id'], **args)['applied']
        assert clone.settle_decision_credit(dec['decision_id'], **args)['applied']
        assert any(not torch.equal(v, before[k]) for k,v in gp.state_dict().items())
        for k,v in gp.state_dict().items():
            assert torch.equal(v, clone.state_dict()[k]), k
        assert gp.export_dynamic_state() == clone.export_dynamic_state()
        assert not gp.settle_decision_credit(dec['decision_id'], **args)['applied']
    finally:
        archive.close()


def test_local_exchange_retains_the_issued_operation_without_unfolding_ancestors(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=[
        'Cooler air makes the balloon descend.'])
    _, base = observed(port, adapter)
    first = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
        payload_bytes=b'What changes if the air cools?', references=(base,)), idempotency_key='local-change')
    adapter.consume(AttentionPlan(('mother',)), budget_bytes=1600)
    reply_id = first['produced_event_ids'][0]
    ref = next(r for r in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time) if r.event_id == reply_id)
    assert ref.request_action_id == first['action_id']
    assert bytes.fromhex(ref.request_hex) == b'What changes if the air cools?'
    assert b'Cooler air makes the balloon descend.' in ref.content_bytes()
    assert bytes.fromhex(base.payload_hex) not in ref.content_bytes()
    received = []
    port.register_object('reader', lambda message: received.append(message) or 'Pressure also changes lift.')
    second = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('reader',),
        payload_bytes=b'Now consider lower pressure.', references=(ref,)), idempotency_key='next-condition')
    assert received == ['Now consider lower pressure.\n\n' + ref.content_bytes().decode()]
    assert second['reference_bytes'] == len(ref.content_bytes())
    adapter.consume(AttentionPlan(('reader',)), budget_bytes=1600)
    newer = next(r for r in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
                 if r.event_id == second['produced_event_ids'][0])
    assert newer.request_action_id == second['action_id']
    assert b'Now consider lower pressure.' in newer.content_bytes()
    assert b'What changes if the air cools?' not in newer.content_bytes()
    assert b'The balloon rises' not in newer.content_bytes()
    restored = _restore_store(adapter.store.state_dict())
    assert restored.actions[second['action_id']].references == (ref,)
    assert restored.validate_reference(newer, 'mengli', restored.clocks.world_time) == newer.content_bytes()


@pytest.mark.parametrize('bad_field,bad_value', [('request_hex', b'Invented instruction'.hex()),
                                                ('request_action_id', 'action:absent')])
def test_local_exchange_rejects_invented_past_requests_before_delivery(tmp_path, bad_field, bad_value):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['A genuine answer.'])
    # This checks atomic rejection, independently of elapsed live wall time.
    adapter.store.clocks.mode = 'explicit'
    issued = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
        payload_bytes=b'A genuine question?'), idempotency_key='genuine')
    adapter.consume(AttentionPlan(('mother',)), budget_bytes=1600)
    ref = next(r for r in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
               if r.event_id == issued['produced_event_ids'][0])
    before = copy.deepcopy(adapter.store.state_dict())
    with pytest.raises(ValueError, match='actual issued action'):
        adapter.dispatch(ActionPlan(operation='point', intended_recipients=('mother',),
            references=(replace(ref, **{bad_field: bad_value}),)), idempotency_key='forged-request')
    assert adapter.store.state_dict() == before


def test_exchange_budget_charges_request_reply_and_role_markers(tmp_path):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['An actual answer.'])
    issued = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('mother',),
        payload_bytes=b'Which condition caused the difference?'), idempotency_key='budget-source')
    adapter.consume(AttentionPlan(('mother',)), budget_bytes=1600)
    refs = adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
    full = next(r for r in refs if r.event_id == issued['produced_event_ids'][0])
    assert full.request_action_id is not None
    adapter.default_budget_bytes = len(bytes.fromhex(full.payload_hex))
    with pytest.raises(ValueError, match='budget'):
        adapter.dispatch(ActionPlan(operation='point', intended_recipients=('mother',),
            references=(full,)), idempotency_key='over-budget-exchange')
    # A smaller known-content budget can still point to the literal answer;
    # it does not falsely claim that the omitted request was communicated.
    plain = next(r for r in adapter.store.observed_references('mengli', adapter.default_budget_bytes, adapter.store.clocks.world_time)
                 if r.event_id == full.event_id)
    assert plain.request_action_id is None
    assert plain.content_bytes() == bytes.fromhex(full.payload_hex)



@pytest.mark.parametrize('words', [b'', b'I'])
def test_mother_observes_pointing_as_an_action_distinct_from_silence_or_a_fragment(tmp_path, words):
    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['Which part shall we consider?'])
    _, ref = observed(port, adapter)
    port.shared_page_bytes = bytearray(b'An unrelated current page.')
    adapter.dispatch(ActionPlan(operation='speak' if words else 'point',
        intended_recipients=('mother',), payload_bytes=words, references=(ref,)), idempotency_key='visible-point')
    packet = port.mother_transcript[-2][1]
    assert '[指向] ' + ref.content_bytes().decode() in packet
    assert '主动指向已读内容' in packet
    assert 'An unrelated current page.' not in packet
    assert '本轮仅有极短单音或碎片' not in packet
    if not words:
        assert '未发声，指向上面的内容' in packet
        assert '[梦漓] （安静未开口）' not in packet
    else:
        assert '[梦漓] （零散字符）I' in packet


def test_actual_silent_wait_keeps_its_literal_description(tmp_path):
    from scripts.ib_local.body_mirror import capture_body_mirror, format_caregiver_turn
    snapshot = capture_body_mirror(None, utterance_bytes=b'')
    packet = format_caregiver_turn(snapshot, pointed_content=None)
    assert '[梦漓] （安静未开口）' in packet
    assert '[指向]' not in packet


def _actual_reference_decision(body):
    gp = body.model.gaze_pointer
    raw = b'An earlier observation that can constrain the next enquiry.'
    cues = [dict(object_id='mother', label='Mother'),
            dict(object_id='reference:event:return', reference=asdict(
                EventReference('event:return', 0, len(raw), raw.hex())))]
    for seed in range(40):
        dec = gp.select_action_recipients(body, cues, max_picks=2, rng=np.random.default_rng(seed))
        if dec['references'] and dec['intended_recipients'] == ('mother',):
            return dec['decision_id']
    pytest.fail('no numerical reference/address decision sampled')


def test_later_real_return_updates_original_reference_once_and_restores(tmp_path):
    """Actual joint reference score, including STOP, survives delayed payment."""
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import GazeObjectPointer, configure
    import json
    body, archive = _v20_body(tmp_path)
    try:
        gp = configure(body)
        did = _actual_reference_decision(body)
        trace = gp._pending_ledger[did]
        trace['baseline_at_decision'] = .04
        opts = [gp._opt, gp._dual_opt, gp._seq_opt]
        counts = [0, 0, 0]
        for i, opt in enumerate(opts):
            step = opt.step
            def counted(*a, _i=i, _step=step, **kw):
                counts[_i] += 1
                return _step(*a, **kw)
            opt.step = counted
        initial = dict(settlement_id='first-measured', measured_value=0., discount=.5)
        assert gp.settle_trajectory_credit((did,), **initial)['applied']
        assert trace['paid_advantage'] == -.04
        before = copy.deepcopy(gp.state_dict())
        # On-disk JSON and original optimizer/dual state, not a recreated score.
        path = tmp_path / 'return-state.json'
        path.write_text(json.dumps(gp.export_dynamic_state()), encoding='utf-8')
        clone = GazeObjectPointer(gp.d_model, d_gaze=gp.d_gaze)
        clone.load_state_dict(copy.deepcopy(before))
        clone.load_dynamic_state(json.loads(path.read_text(encoding='utf-8')))
        prior_steps = counts.copy()
        later = dict(settlement_id='later-measured', measured_value=.1, discount=.5)
        result = gp.settle_trajectory_credit((), **later)
        assert result['future_trace_count'] == 1
        assert trace['observed_return'] == pytest.approx(.05)
        assert trace['paid_advantage'] == pytest.approx(.01)  # baseline paid once
        assert any(not torch.equal(v, before[k]) for k, v in gp.state_dict().items())
        assert all(n - old <= 1 for n, old in zip(counts, prior_steps))
        assert clone.settle_trajectory_credit((), **later) == result
        for k, v in gp.state_dict().items():
            assert torch.equal(v, clone.state_dict()[k]), k
        assert json.loads(json.dumps(gp.export_dynamic_state())) == json.loads(json.dumps(clone.export_dynamic_state()))
        snap = copy.deepcopy(gp.export_dynamic_state())
        assert not gp.settle_trajectory_credit((), **later)['applied']
        assert gp.export_dynamic_state() == snap
    finally:
        archive.close()


def test_return_window_evidence_causality_reversal_and_closure(tmp_path):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import configure
    body, archive = _v20_body(tmp_path)
    try:
        gp = configure(body)
        did = _actual_reference_decision(body)
        pending = gp._record_pending_decision(dict(kind='out', ids=['mother'], sampled=False, steps_meta=[]))
        assert not gp.settle_trajectory_credit((did,), settlement_id='absent', measured_value=None,
                                               evidence_kind='unavailable')['applied']
        assert gp._event_return_clock == 0
        assert 'return_start' not in gp._pending_ledger[did]
        first = gp.settle_trajectory_credit((did,), settlement_id='one', measured_value=.4)
        assert first['decisions'][0]['return_correction'] == .25
        assert 'return_start' not in gp._pending_ledger[pending]  # out-of-order action stays pending
        gp.settle_trajectory_credit((), settlement_id='two', measured_value=-.3)
        entry = gp._pending_ledger[did]
        assert entry['paid_advantage'] == pytest.approx(.1)
        # A later negative consequence can retract a saturated positive payment.
        assert .25 + (entry['paid_advantage'] - .25) == pytest.approx(.1)
        gp._policy_version += 17
        gp.settle_trajectory_credit((), settlement_id='three', measured_value=1.)
        assert entry['return_closed']
        assert entry['observed_return'] == pytest.approx(.1)
        assert gp._event_baselines[entry['baseline_key']] == pytest.approx(.1)
        baseline = copy.deepcopy(gp._event_baselines)
        gp._close_return_trace(entry)
        assert gp._event_baselines == baseline
        assert 'return_start' not in gp._pending_ledger[pending]
    finally:
        archive.close()


def test_adapter_batches_current_and_later_returns_with_native_discount(tmp_path):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import configure
    from scripts.ib_local.event_world_ledger import CreditReceipt
    body, archive = _v20_body(tmp_path / 'body')
    try:
        gp = configure(body)
        _, adapter, _, _ = _make_v21_port(tmp_path / 'world')
        first = _actual_reference_decision(body)
        receipt = CreditReceipt('one', 'native', 1, (), (), (first,), .01, 'measured_external', 'nats_per_latent_coordinate')
        adapter.deliver_credit(body, receipt)
        second = _actual_reference_decision(body)
        calls = []
        old_step = gp._opt.step
        gp._opt.step = lambda *a, **k: (calls.append(1), old_step(*a, **k))[1]
        adapter.deliver_credit(body, replace(receipt, settlement_id='two', related_decision_ids=(second,), measured_value=.02))
        assert len(calls) == 1
        assert gp._pending_ledger[first]['observed_return'] == pytest.approx(.01 + body.gamma * .02)
        assert gp._pending_ledger[second]['observed_return'] == pytest.approx(.02)
        summary = adapter.store.credit_receipts['two'].eligibility_refs['trajectory_return']
        assert summary['future_trace_count'] == 1
        assert summary['trace_count'] == 2
    finally:
        archive.close()


@pytest.mark.parametrize('later_value', [-.1, .1])
def test_later_return_sign_reaches_frozen_reference_score(tmp_path, later_value):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import configure
    body, archive = _v20_body(tmp_path)
    try:
        gp = configure(body)
        did = _actual_reference_decision(body)
        prior = copy.deepcopy(gp.state_dict())
        gp.settle_trajectory_credit((did,), settlement_id='zero', measured_value=0.)
        for key, value in gp.named_parameters():
            assert torch.equal(value, prior[key])
        params = list(gp.parameters()) + list(gp._dual().parameters()) + list(gp._seq().parameters())
        before = [p.detach().clone() for p in params]
        eligibility = gp._pending_ledger[did]
        gp.settle_trajectory_credit((), settlement_id='later', measured_value=later_value)
        movement = sum(float(((p.detach()-old).cpu() * eligibility[f'eligibility_{i}']).sum())
                       for i, (p, old) in enumerate(zip(params, before)) if f'eligibility_{i}' in eligibility)
        assert movement * later_value > 0
    finally:
        archive.close()


def test_persisted_receipt_stays_deduplicated_without_transient_pointer_keys(tmp_path):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import configure
    from scripts.ib_local.event_world_ledger import CreditReceipt
    body, archive = _v20_body(tmp_path / 'body')
    try:
        gp = configure(body)
        _, adapter, _, _ = _make_v21_port(tmp_path / 'world')
        did = _actual_reference_decision(body)
        receipt = CreditReceipt('persistent', 'native', 1, (), (), (did,), .01, 'measured_external', 'nats_per_latent_coordinate')
        adapter.deliver_credit(body, receipt)
        store_state = copy.deepcopy(adapter.state_dict())
        pointer_state = copy.deepcopy(gp.export_dynamic_state())
        gp._applied_credit_keys.clear()  # compact pointer history can be evicted
        clock = gp._event_return_clock
        assert adapter.deliver_credit(body, receipt)[0]['application_status'] == 'duplicate_skipped'
        assert gp._event_return_clock == clock
        assert adapter.state_dict() == store_state  # original applied receipt is preserved
        gp.load_dynamic_state(pointer_state)
    finally:
        archive.close()


def test_real_observation_becomes_next_reference_address_without_another_read(tmp_path, monkeypatch):
    from tests.test_shared_event_consequence import routed_body
    from scripts.ib_local.event_world_runtime import step as event_world_step
    from scripts.ib_local.event_world_runtime import prepare_recipients
    from scripts.ib_local.event_observation import batch_observation
    from scripts.ib_local.event_world_ledger import AttentionPlan
    body, archive, port, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        event_participation(body)['phase'] = 'express'
        event_world_step(body, torch.randn(8, 4))
        adapter.commit_external_message(producer_id='mother', text='The changed condition has an observed effect.',
            reply_to_action_ids=(active_expression(body)['action_id'],))
        row = event_world_step(body, torch.randn(8, 4))
        eid = row['event_world']['event_ids'][-1]
        actual = adapter.store.events[eid].metadata['_observed_condition']['mengli']
        torch.testing.assert_close(torch.tensor(actual['body_key']), body._mother_boundary_target.cpu())
        state = copy.deepcopy(adapter.state_dict())
        adapter.load_state_dict(state)
        captured = []
        def choose(engine, cues, **kwargs):
            captured.extend(cues)
            return dict(intended_recipients=(), references=[], decision_id='next', policy_version=0)
        monkeypatch.setattr(body.model.gaze_pointer, 'select_action_recipients', choose)
        reads = []
        native_predict = body.model.predict_observed
        def counted(*args, **kwargs):
            reads.append(1)
            return native_predict(*args, **kwargs)
        monkeypatch.setattr(body.model, 'predict_observed', counted)
        prepare_recipients(body)
        cue = next(c for c in captured if c.get('reference', {}).get('event_id') == eid)
        assert cue['condition_key'] == actual['body_key']
        assert len(reads) == 1  # The existing live-boundary read; no per-candidate GDN pass.
        # The private address is not exposed as words or diagnostics to Mother.
        from scripts.ib_local.event_world_ledger import MembraneBatch, MembraneSpan
        event = adapter.store.events[eid]
        raw = event.envelope_prefix.encode('utf-8') + event.payload_bytes
        span = MembraneSpan(eid, event.producer_id, 0, len(raw), 0, (), 'first_exposure', 'observed', (), 'autonomous')
        batch = MembraneBatch(np.frombuffer(raw, dtype=np.uint8), (span,))
        assert '_observed_condition' not in str(batch_observation(adapter, batch))
    finally:
        archive.close()


def test_planning_gets_the_selected_condition_before_expression(tmp_path, monkeypatch):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.navigation_question_context import QuestionContextEngine
    from scripts.ib_local.navigation_relation_wood import RelationWoodEngine, local_relation
    from scripts.ib_local import root_latent_planning as root
    body, archive = _v20_body(tmp_path)
    try:
        width = body.model.encoder.in_features
        body._event_reference_key = torch.arange(width, dtype=torch.float32) / width
        body._event_recipient_context = torch.ones(width)
        seen = []
        def mother(h, context):
            base, _ = local_relation(body.model, h[None], h[None], ridge=body.relation_ridge, scale=body.relation_scale)
            zero = body.model.encoder(torch.zeros_like(h[None]))
            expected = base + body.model.encoder(body._event_reference_key[None]) - zero
            expected = expected + body.model.encoder(body._event_recipient_context[None]) - zero
            torch.testing.assert_close(context, expected)
            seen.append('condition')
            return context
        monkeypatch.setattr(body, '_condition_mother_question', mother)
        monkeypatch.setattr(root, 'enabled', lambda _: True)
        def plan(engine, h, context):
            assert seen == ['condition']
            seen.append('plan')
            return context
        monkeypatch.setattr(root, 'plan_root_intent', plan)
        monkeypatch.setattr(RelationWoodEngine, '_utter', lambda _: 'native-expression')
        assert QuestionContextEngine._utter(body) == 'native-expression'
        assert seen == ['condition', 'plan']
    finally:
        archive.close()


def test_reference_choice_consumes_the_actual_retained_condition(tmp_path, monkeypatch):
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.gaze_pointer import configure
    body, archive = _v20_body(tmp_path)
    try:
        gp = configure(body)
        raw = b'A and B in the earlier case.'
        cues = [dict(object_id='mother', label='Mother')]
        for i in range(2):
            ref = EventReference(f'event:{i}', 0, len(raw), raw.hex())
            cues.append(dict(object_id=f'reference:{i}', reference=asdict(ref),
                             condition_key=torch.eye(gp.d_model)[i].tolist()))
        captured = []
        original = gp._compute_habit_logits
        def score(h, u, ctx, keys, recency, obj_states=None):
            captured.append(keys.detach().clone())
            return original(h, u, ctx, keys, recency, obj_states)
        monkeypatch.setattr(gp, '_compute_habit_logits', score)
        gp.select_action_recipients(body, cues, rng=np.random.default_rng(7))
        assert captured
        assert all(not torch.equal(keys[1], keys[2]) for keys in captured)
    finally:
        archive.close()
