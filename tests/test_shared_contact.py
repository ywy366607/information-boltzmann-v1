"""Integration contract for attributed outcome learning through the shared body."""
import numpy as np
import torch

from scripts.ib_local import shared_contact
from scripts.ib_local.event_participation import active_expression, event_participation
from scripts.ib_local.event_world_runtime import step
from tests.test_shared_event_consequence import routed_body


def test_addressed_reply_writes_the_full_depth_and_pays_once(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(708)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'learn'
        engine.outcome_weight = .1
        engine.training_chunk_bytes = 48
        utter = engine._utter

        def choose_fixture_words():
            _, record = utter()
            words = b'floating leaf'
            record['probs'] = [np.full(256, 1/256, dtype=np.float32)] * len(words)
            engine.mode = 'silence'  # This fixture exercises shared consequence credit.
            return words, record

        monkeypatch.setattr(engine, '_utter', choose_fixture_words)
        event_participation(engine)['phase'] = 'express'
        step(engine, torch.randn(8, 4))
        pending = active_expression(engine)
        issued = pending['shared_contact']
        assert issued['recipients'] == ('mother',)
        assert not issued['previews']['mother'].requires_grad
        with torch.no_grad():
            alternative = shared_contact.forecast(engine, issued, ('book',), issued['words'])
        assert not torch.equal(issued['previews']['mother'], alternative.cpu())
        reply, = [ev for ev in adapter.store.events.values()
                  if ev.reply_to_action_ids == (pending['action_id'],)]
        before = engine.model.body.base.layers[-1].o_proj.weight.detach().clone()
        event_participation(engine)['phase'] = 'receive'
        row = step(engine, torch.randn(8, 4))
        paid, = row['world']['shared_contact_learning']
        assert paid['event_id'] == reply.event_id
        assert paid['trunk_grad_norm'] > 0
        assert not torch.equal(before, engine.model.body.base.layers[-1].o_proj.weight)
        key = (reply.event_id, pending['action_id'], 'shared_contact', 1)
        assert key in adapter.store.applied_credit_keys
        assert key in {tuple(x) for x in adapter.store.state_dict()['applied_credit_keys']}
    finally:
        archive.close()



def test_selected_old_bytes_can_teach_across_reactivation_chunks(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(709)
    engine, archive, _, _, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.training_chunk_bytes = 48
        receipt = dict(observed=b'#' * 40 + b' ' * 56, anchors=())
        args = (engine, receipt, ('mother',), b'where did it go')
        energy = shared_contact.forecast(*args)
        weight = engine.model.body.base.source.embedding.weight
        grad, = torch.autograd.grad(energy.square().mean(), (weight,))
        assert grad[ord('#')].norm() > 0
        with torch.no_grad():
            torch.testing.assert_close(energy, shared_contact.forecast(*args))
        monkeypatch.setattr(shared_contact, 'checkpoint', lambda call, *inputs, **_: call(*inputs))
        direct, = torch.autograd.grad(shared_contact.forecast(*args).square().mean(), (weight,))
        torch.testing.assert_close(grad, direct)
    finally:
        archive.close()



def test_fully_heard_stream_can_settle_after_a_later_close():
    from scripts.ib_local.event_world_ledger import EventWorldStore, MembraneBatch, ProviderJob, WorldEvent

    store = EventWorldStore()
    aid, eid = 'action:1', 'event:1'
    event = WorldEvent(eid, 'mother', payload_bytes=b'It is still floating.',
                       metadata={'speech_end': 'speaking'}, reply_to_action_ids=(aid,))
    store.commit_event(event)
    store.cursors['mengli', eid] = len(event.payload_bytes)
    pending = dict(action_id=aid, shared_contact=dict(recipients=('mother',)))
    batch = MembraneBatch(np.empty(0, dtype=np.uint8))
    row = ProviderJob('job:1', aid, 'mother', status='completed', result_event_ids=(eid,))
    store.jobs[row.job_id] = row
    assert shared_contact.completed(store, batch, [pending]) == []
    store.append_speech(eid, b'', 'finished')
    assert shared_contact.awaiting_settlement(store, pending)
    receipt, = shared_contact.completed(store, batch, [pending])
    store.applied_credit_keys.add(receipt[0])
    assert shared_contact.completed(store, batch, [pending]) == []


def test_multi_turn_context_uses_old_consumed_parent_and_its_expression():
    from scripts.ib_local.event_world_ledger import ActionRecord, Consumption, EventWorldStore, WorldEvent

    store = EventWorldStore()
    old = store.commit_event(WorldEvent('event:1', 'mother', payload_bytes=b'A leaf is in the bowl.'))
    aid = 'action:1'
    act = ActionRecord(aid, 'action:test', 'mengli', 'decision:test', (old.event_id,), None, 0,
                       'speak', ('mother',), 'directed_public', b'Why is it there?', 'example', 0, 1.)
    store.record_action(act)
    reply = store.commit_event(WorldEvent('event:2', 'mother', payload_bytes=b'It fell from the tree.',
                                        reply_to_action_ids=(aid,)))
    for index, event in enumerate((old, reply)):
        store.consumptions.append(Consumption(
            f'consumption:{index}', event.event_id, 'mengli', 0, len(event.payload_bytes),
            'attention:test', 'first_exposure', index, float(index)))
    store.clocks.body_seq = 100_000
    seen = shared_contact.observed_context(store, (reply.event_id,), 'mengli', 480)
    assert seen.index(old.payload_bytes) < seen.index(act.payload_bytes) < seen.index(reply.payload_bytes)


def test_shared_later_use_updates_body_once_with_original_context(tmp_path, monkeypatch):
    from scripts.ib_local import expression_feedback
    import copy

    torch.set_num_threads(1)
    torch.manual_seed(710)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'learn'
        engine.learn_expression_feedback = True
        engine.training_chunk_bytes = 48
        engine.precision = lambda: 1.
        monkeypatch.setattr(expression_feedback, 'has_later_use', lambda e, item: True)
        fact = 'episode:7'
        receipt = dict(observed=b'mother: The leaf floated. ' * 4, anchors=(),
                       recipients=('mother',), words=b'Where did it go?', references=())
        item = dict(action_id='action:old', expression_use={fact: dict(
            fact_id=fact, event_id='event:old', question=dict(identity='unknown:1'))},
            shared_expression=receipt)
        row = dict(evidence_available=True,
                   world=dict(received_messages=[dict(exposure_kind='first_exposure')]),
                   causal_program=dict(committed_episode_identity='episode:new'),
                   causal_use=dict(finite_U=dict(fresh_use=dict(benefits={fact: .05}))))
        probe = engine.model.body.base.layers[-1].o_proj.weight
        before = probe.detach().clone()
        result, = expression_feedback.settle_later_use(engine, row, [item])
        assert result['trunk_grad_norm'] > 0
        assert result['last_trunk_projection_displacement'] > 0
        assert not torch.equal(before, probe)
        ledger = copy.deepcopy(adapter.store.state_dict())
        adapter.store.load_state_dict(ledger)
        assert expression_feedback.settle_later_use(engine, row, [item]) == []
    finally:
        archive.close()


def test_expression_demo_is_contextual_and_does_not_send_words(tmp_path, monkeypatch):
    import pytest
    from scripts.ib_local.event_world_ledger import WorldEvent

    torch.set_num_threads(1)
    torch.manual_seed(711)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.training_chunk_bytes = 48
        engine.outcome_weight = .1
        engine.max_utterance = 128
        event = adapter.store.commit_event(WorldEvent(
            'event:demo', 'mother', payload_bytes=b'The leaf floated.'))
        demo = dict(context_event_ids=[event.event_id], recipients=['mother'], expression='Where did it go?')
        with pytest.raises(ValueError, match='must have been heard'):
            shared_contact.teach_expressions(engine, [demo])
        _, _, heard = adapter.store.consume_span('mengli', event.event_id, 1600)
        assert heard is not None
        count = len(adapter.store.actions)
        result, = shared_contact.teach_expressions(engine, [demo])
        assert result['trunk_grad_norm'] > 0
        assert result['last_trunk_projection_displacement'] > 0
        assert shared_contact.teach_expressions(engine, [demo]) == []
        assert len(adapter.store.actions) == count
    finally:
        archive.close()


def test_sequence_logp_is_table_invariant_and_matches_checkpoint_gradients(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(712)
    engine, archive, _, _, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.training_chunk_bytes = 48
        receipt = dict(observed=b'#' * 40 + b' ' * 56, anchors=())
        args = (engine, receipt, ('mother',), b'where did it go')
        with torch.no_grad():
            forecast_before = shared_contact.forecast(*args)
            target_before = shared_contact.target(engine, b'Warm air rises slowly.')
        sample_stream = np.frombuffer(b'The balloon drifted over the warm sunlit roof. ' * 4, dtype=np.uint8).copy()
        engine.table.run(sample_stream)
        with torch.no_grad():
            forecast_after = shared_contact.forecast(*args)
            target_after = shared_contact.target(engine, b'Warm air rises slowly.')
        assert torch.equal(forecast_before, forecast_after)
        assert torch.equal(target_before, target_after)

        energy = shared_contact.forecast(*args)
        weight = engine.model.body.base.source.embedding.weight
        grad, = torch.autograd.grad(energy.square().mean(), (weight,))
        assert grad[ord('#')].norm() > 0
        monkeypatch.setattr(shared_contact, 'checkpoint', lambda call, *inputs, **_: call(*inputs))
        direct, = torch.autograd.grad(shared_contact.forecast(*args).square().mean(), (weight,))
        torch.testing.assert_close(grad, direct)
    finally:
        archive.close()


def test_counterfactual_contrast_adds_trunk_gradient_and_improves_word_contrast(tmp_path, monkeypatch):
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer
    from scripts.ib_local.event_world_ledger import ActionRecord, Consumption, WorldEvent

    def run_arm(donor_on: bool, sub: str):
        torch.set_num_threads(1)
        torch.manual_seed(713)
        engine, archive, _, adapter, _ = routed_body(tmp_path / sub, monkeypatch)
        try:
            engine.shared_contact_mode = 'learn'
            engine.outcome_weight = .2
            engine.training_chunk_bytes = 48
            store = adapter.store
            parent = store.commit_event(WorldEvent(
                'event:p0', 'mother', payload_bytes=b'Look at the water bowl in front of us.',
            ))
            store.consumptions.append(Consumption(
                'cons:p0', parent.event_id, 'mengli', 0, len(parent.payload_bytes),
                'att:0', 'first_exposure', 1, 10.75,
            ))
            store.record_action(ActionRecord(
                'action:cd', 'action:cd', 'mengli', 'dec:d', (parent.event_id,), None, 0,
                'speak', ('book',), 'directed_public', b'unrelated book words', 'kd', 0, 10.75,
            ))
            store.record_action(ActionRecord(
                'action:c1', 'action:c1', 'mengli', 'dec:1', (parent.event_id,), None, 1,
                'speak', ('mother',), 'directed_public', b'floating leaf in water', 'k1', 1, 10.75,
            ))
            store.record_action(ActionRecord(
                'action:c2', 'action:c2', 'mengli', 'dec:2', (parent.event_id,), None, 2,
                'speak', ('mother',), 'directed_public', b'heavy stone in water', 'k2', 2, 11.25,
            ))
            shared_obs = shared_contact.observed_context(store, (parent.event_id,), 'mengli', 48, before=10.75)
            assert shared_obs
            dim = shared_contact.target(engine, b'probe').numel()
            y_leaf = torch.ones(dim, device=engine.device) * 0.5
            y_stone = -torch.ones(dim, device=engine.device) * 0.5
            y_zero = torch.zeros(dim, device=engine.device)
            with monkeypatch.context() as mp:
                mp.setattr(
                    shared_contact, 'target',
                    lambda eng, raw: (y_leaf if b'Light' in raw else (y_stone if b'Heavy' in raw else y_zero)),
                )
                issued_distractor = dict(
                    observed=shared_obs,
                    anchors=(),
                    body_sequence=0,
                    issued_ext_bytes=80,
                    recipients=('book',),
                    words=b'unrelated book words',
                    references=(),
                    previews={},
                )
                issued_1 = dict(
                    observed=shared_obs,
                    anchors=(),
                    body_sequence=1,
                    issued_ext_bytes=100,
                    recipients=('mother',),
                    words=b'floating leaf in water',
                    references=(),
                    previews={},
                )
                issued_2 = dict(
                    observed=shared_obs + b'\nmother: extra later note',
                    anchors=(),
                    body_sequence=2,
                    issued_ext_bytes=140,
                    recipients=('mother',),
                    words=b'heavy stone in water',
                    references=(),
                    previews={},
                )
                reply_d = store.commit_event(WorldEvent(
                    'event:cd', 'book', payload_bytes=b'Pages rustle quietly near the bowl.',
                    reply_to_action_ids=('action:cd',),
                ))
                reply_1 = store.commit_event(WorldEvent(
                    'event:c1', 'mother', payload_bytes=b'Light leaves stay on top of water.',
                    reply_to_action_ids=('action:c1',),
                ))
                reply_2 = store.commit_event(WorldEvent(
                    'event:c2', 'mother', payload_bytes=b'Heavy stones sink down under water.',
                    reply_to_action_ids=('action:c2',),
                ))
                item_d = ((reply_d.event_id, 'action:cd', 'shared_contact', 1), issued_distractor, 'book', reply_d.payload_bytes)
                item_1 = ((reply_1.event_id, 'action:c1', 'shared_contact', 1), issued_1, 'mother', reply_1.payload_bytes)
                item_2 = ((reply_2.event_id, 'action:c2', 'shared_contact', 1), issued_2, 'mother', reply_2.payload_bytes)
                p_cond_1 = dict(issued_1, observed=shared_obs)
                p_cond_2 = dict(issued_2, observed=shared_obs)
                with torch.no_grad():
                    p1_before = shared_contact.forecast(engine, p_cond_1, ('mother',), issued_1['words'], (), responder='mother')
                    p2_before = shared_contact.forecast(engine, p_cond_2, ('mother',), issued_2['words'], (), responder='mother')
                    diff_before = float(torch.nn.functional.mse_loss(
                        p2_before.float() - p1_before.float(), y_stone.float() - y_leaf.float()))
                if not donor_on:
                    mp.setattr(shared_contact, '_match_shared_donor', lambda *a, **k: None)
                rows_before = None
                for step_idx in range(4):
                    engine.optimizer.zero_grad(set_to_none=True)
                    with protect_body_update(engine):
                        rows_d = shared_contact.add_gradients(engine, [item_d])
                        rows_1 = shared_contact.add_gradients(engine, [item_1])
                        rows_2 = shared_contact.add_gradients(engine, [item_2])
                        if step_idx == 0:
                            assert rows_d[0]['donor_paired'] is False
                            # Cross-responder distractor ('book') must NOT match same-responder ('mother').
                            assert rows_1[0]['donor_paired'] is False
                            rows_before = rows_2
                        assert rows_2[0]['donor_paired'] is donor_on
                        assert rows_2[0]['word_contrast'] is not None
                        assert rows_2[0]['recipient_contrast'] is not None
                        assert rows_2[0]['trunk_grad_norm'] > 0
                        step_optimizer(engine)
                engine.optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    p1_after = shared_contact.forecast(engine, p_cond_1, ('mother',), issued_1['words'], (), responder='mother')
                    p2_after = shared_contact.forecast(engine, p_cond_2, ('mother',), issued_2['words'], (), responder='mother')
                    diff_after = float(torch.nn.functional.mse_loss(
                        p2_after.float() - p1_after.float(), y_stone.float() - y_leaf.float()))
                rows_after = shared_contact.add_gradients(engine, [item_2])
                engine.optimizer.zero_grad(set_to_none=True)
                return rows_before[0], rows_after[0], diff_before, diff_after, len(
                    shared_contact.ensure_horizon_ledger(engine)['last_donor'])
        finally:
            archive.close()

    _, _, diff_before_p, diff_after_p, _ = run_arm(False, 'plain')
    c_before, c_after, diff_before_c, diff_after_c, n_donors = run_arm(True, 'contrast')
    assert c_after['mse'] < c_before['mse']
    assert (diff_before_c - diff_after_c) > (diff_before_p - diff_after_p) > 0
    assert n_donors <= 32


def test_event_horizon_ledger_spans_kilobytes_and_reconciles_incrementally(tmp_path, monkeypatch):
    from scripts.ib_local import expression_feedback
    from scripts.ib_local.event_world_ledger import WorldEvent

    torch.set_num_threads(1)
    torch.manual_seed(714)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'learn'
        engine.learn_expression_feedback = True
        engine.training_chunk_bytes = 48
        engine.precision = lambda: 1.0
        engine.alif_executive_state = {'total_external_bytes': 1000}
        monkeypatch.setattr(expression_feedback, 'has_later_use', lambda e, item: True)

        issued = dict(
            observed=b'mother: Look at the warm balloon.',
            anchors=(),
            body_sequence=5,
            issued_ext_bytes=1000,
            recipients=('mother',),
            words=b'Why does it rise?',
            references=(),
            previews={},
        )
        shared_contact.record_prospect(engine, 'action:h1', issued, concern_id='unknown:1')
        assert 'action:h1' in shared_contact.ensure_horizon_ledger(engine)['pending']

        engine.alif_executive_state['total_external_bytes'] = 5200
        reply = adapter.store.commit_event(WorldEvent(
            'event:h1', 'mother', payload_bytes=b'Warm air is lighter than cool air.',
            reply_to_action_ids=('action:h1',),
        ))
        rows = shared_contact.add_gradients(engine, [((reply.event_id, 'action:h1', 'shared_contact', 1),
                                                        issued, 'mother', reply.payload_bytes)])
        assert rows[0]['span_bytes'] == 4200
        ledger = shared_contact.ensure_horizon_ledger(engine)
        assert ledger['reconciled'][-1]['span_bytes'] == 4200

        engine.alif_executive_state['total_external_bytes'] = 12800
        fact = 'episode:7'
        item = dict(
            action_id='action:h1',
            expression_use={fact: dict(fact_id=fact, event_id='event:h1', question=dict(identity='unknown:1'))},
            shared_expression={k: issued[k] for k in ('observed', 'anchors', 'recipients', 'words', 'references', 'issued_ext_bytes')},
        )
        row_tpl = dict(
            evidence_available=True,
            world=dict(received_messages=[dict(exposure_kind='first_exposure')]),
            causal_program=dict(committed_episode_identity='episode:new'),
        )
        res1 = expression_feedback.settle_later_use(
            engine, dict(row_tpl, causal_use=dict(finite_U=dict(fresh_use=dict(benefits={fact: 0.05})))), [item]
        )
        assert len(res1) == 1
        assert abs(res1[0]['delta_benefit'] - 0.05) < 1e-9
        assert res1[0]['total_span_bytes'] == 11800

        res2 = expression_feedback.settle_later_use(
            engine, dict(row_tpl, causal_use=dict(finite_U=dict(fresh_use=dict(benefits={fact: 0.08})))), [item]
        )
        assert len(res2) == 1
        assert abs(res2[0]['delta_benefit'] - 0.03) < 1e-9

        res3 = expression_feedback.settle_later_use(
            engine, dict(row_tpl, causal_use=dict(finite_U=dict(fresh_use=dict(benefits={fact: 0.08})))), [item]
        )
        assert res3 == []
        # The ledger is written into the checkpoint config, so it must survive JSON.
        import json
        assert json.loads(json.dumps(shared_contact.ensure_horizon_ledger(engine))) == \
            shared_contact.ensure_horizon_ledger(engine)
    finally:
        archive.close()


def test_learn_peer_scaffolds_extracts_dialogue_questions_and_dedups(tmp_path, monkeypatch):
    from scripts.ib_local.event_world_ledger import WorldEvent

    torch.set_num_threads(1)
    torch.manual_seed(715)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'learn'
        engine.training_chunk_bytes = 48
        engine.outcome_weight = .1
        engine.max_utterance = 128
        payload = b'[obs_0] The balloon floated up high.\n[obs_1] Where did the warm balloon go?'
        transitions = [
            dict(offset=0, speaker_id='obs_0', addressee_id='obs_1', mask_start=0, mask_end=8),
            dict(offset=39, speaker_id='obs_1', addressee_id='obs_0', mask_start=39, mask_end=47),
        ]
        ev = adapter.store.commit_event(WorldEvent(
            'event:dlg1', 'book', payload_bytes=payload,
            metadata=dict(channel='observational_dialogue', source_transitions=transitions),
        ))
        adapter.store.cursors['mengli', ev.event_id] = len(ev.payload_bytes)
        res = shared_contact.learn_peer_scaffolds(engine, adapter.store)
        assert len(res) == 1
        assert res[0]['is_question'] is True
        assert res[0]['trunk_grad_norm'] > 0
        assert res[0]['last_trunk_projection_displacement'] > 0
        assert 'shared_expression_logp_after' in res[0]
        state = adapter.store.state_dict()
        current_key = [ev.event_id, 'observational_dialogue', 'peer_expression_scaffold', 1]
        assert current_key in state['applied_credit_keys']
        adapter.store.load_state_dict(state)
        assert shared_contact.learn_peer_scaffolds(engine, adapter.store) == []
        state['applied_credit_keys'] = [[ev.event_id, 'peer_expression_scaffold', 1]]
        adapter.store.load_state_dict(state)
        assert shared_contact.learn_peer_scaffolds(engine, adapter.store) == []
    finally:
        archive.close()


def test_same_action_cross_responder_pairing_and_axis_guard(tmp_path, monkeypatch):
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer
    from scripts.ib_local.event_world_ledger import ActionRecord, WorldEvent

    torch.set_num_threads(1)
    torch.manual_seed(716)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'act'
        engine.outcome_weight = .2
        engine.training_chunk_bytes = 48
        store = adapter.store
        store.record_action(ActionRecord(
            'action:same', 'action:same', 'mengli', 'dec:same', (), None, 0,
            'speak', ('mother', 'book'), 'directed_public', b'floating leaf', 'k_same', 0, 12.0,
        ))
        store.record_action(ActionRecord(
            'action:other', 'action:other', 'mengli', 'dec:other', (), None, 1,
            'speak', ('book',), 'directed_public', b'different words', 'k_other', 1, 13.0,
        ))
        issued_same = dict(
            observed=b'mother: Watch the bowl carefully.',
            anchors=(),
            body_sequence=0,
            issued_ext_bytes=100,
            recipients=('mother', 'book'),
            words=b'floating leaf',
            references=(),
            previews={},
        )
        issued_other = dict(
            observed=b'book: Totally unrelated chapter.',
            anchors=(),
            body_sequence=1,
            issued_ext_bytes=120,
            recipients=('book',),
            words=b'different words',
            references=(),
            previews={},
        )
        ev_m = store.commit_event(WorldEvent(
            'event:m1', 'mother', payload_bytes=b'Leaves float lightly.', reply_to_action_ids=('action:same',),
        ))
        ev_b = store.commit_event(WorldEvent(
            'event:b1', 'book', payload_bytes=b'Water carries light bark.', reply_to_action_ids=('action:same',),
        ))
        ev_o = store.commit_event(WorldEvent(
            'event:b2', 'book', payload_bytes=b'Chapters hold long tales.', reply_to_action_ids=('action:other',),
        ))
        engine.optimizer.zero_grad(set_to_none=True)
        with protect_body_update(engine):
            r1 = shared_contact.add_gradients(engine, [((ev_m.event_id, 'action:same', 'shared_contact', 1), issued_same, 'mother', ev_m.payload_bytes)])
            assert r1[0]['donor_paired'] is False
            r2 = shared_contact.add_gradients(engine, [((ev_b.event_id, 'action:same', 'shared_contact', 1), issued_same, 'book', ev_b.payload_bytes)])
            assert r2[0]['donor_paired'] is True
            assert r2[0]['pair_axis'] == 'responder_diff'
            assert r2[0]['trunk_grad_norm'] > 0
            # Different context + different words + previously 'mother' donor must NOT pair with ('book', other context)
            shared_contact.ensure_horizon_ledger(engine)['last_donor'] = [
                shared_contact._encode_donor(store, 'action:same', issued_same, 'mother', shared_contact.target(engine, ev_m.payload_bytes))
            ]
            r3 = shared_contact.add_gradients(engine, [((ev_o.event_id, 'action:other', 'shared_contact', 1), issued_other, 'book', ev_o.payload_bytes)])
            assert r3[0]['donor_paired'] is False
            assert r3[0]['pair_axis'] is None
            step_optimizer(engine)
    finally:
        archive.close()


def test_expression_logp_uses_readonly_table_prior_without_mutation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(717)
    engine, archive, _, _, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.training_chunk_bytes = 48
        sample_stream = np.frombuffer(b'What is 12 minus 5? The answer is 7. ' * 6, dtype=np.uint8).copy()
        engine.table.run(sample_stream)
        rows_before = engine.table.rows.copy()
        count_before = engine.table.count.copy()
        hist_before = int(engine.table.history)

        receipt = dict(
            observed=b'mother: What is 12 minus 5? You can ask the calculator.',
            anchors=(),
            recipients=('mother',),
            words=b'What is 12 minus 5?',
            references=(),
        )
        prefix = shared_contact.expression_prefix(receipt, receipt['recipients'], receipt['references'])
        raw = prefix + receipt['words'][:-1]
        _, zero_logp = shared_contact._sequence_logp(engine, raw)
        _, table_logp = shared_contact._expression_table_logp(engine, raw)
        assert not torch.allclose(zero_logp, table_logp)
        assert np.array_equal(engine.table.rows, rows_before)
        assert np.array_equal(engine.table.count, count_before)
        assert int(engine.table.history) == hist_before

        weight = engine.model.body.base.source.embedding.weight
        score = shared_contact.expression_logp(engine, receipt)
        grad, = torch.autograd.grad(score, (weight,))
        monkeypatch.setattr(shared_contact, 'checkpoint', lambda call, *inputs, **_: call(*inputs))
        direct_score = shared_contact.expression_logp(engine, receipt)
        direct_grad, = torch.autograd.grad(direct_score, (weight,))
        torch.testing.assert_close(score, direct_score, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(grad, direct_grad, atol=1e-4, rtol=1e-4)
        assert np.array_equal(engine.table.rows, rows_before)
        assert np.array_equal(engine.table.count, count_before)
        assert int(engine.table.history) == hist_before
    finally:
        archive.close()


def test_non_reply_consequences_and_consumed_zombies_do_not_deadlock_express(tmp_path, monkeypatch):
    from dataclasses import replace
    from scripts.ib_local.event_world_ledger import ActionRecord, ProviderJob, WorldEvent

    torch.set_num_threads(1)
    torch.manual_seed(718)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'act'
        engine.learn_expression_feedback = True
        engine.training_chunk_bytes = 48
        store = adapter.store
        participation = event_participation(engine)
        cap = participation['capacity']

        # Part A: a non-'reply' tool_result span with valid unknown:* purpose settles instead of leaking.
        utter = engine._utter

        def choose_tool_words():
            _, record = utter()
            words = b'8 + 5'
            record['probs'] = [np.full(256, 1 / 256, dtype=np.float32)] * len(words)
            engine.mode = 'silence'
            return words, record

        monkeypatch.setattr(engine, '_utter', choose_tool_words)
        participation['phase'] = 'express'
        step(engine, torch.randn(8, 4))
        last_item = active_expression(engine)
        last_item['causal_use'] = dict(last_item['causal_use'] or {}, unknown='unknown:1', unknown_version=0)
        real_aid = last_item['action_id']
        for eid, ev in list(store.events.items()):
            if real_aid in ev.reply_to_action_ids:
                store.events[eid] = replace(ev, causal_link_kind='tool_result')
        participation['phase'] = 'receive'
        step(engine, torch.randn(8, 4))
        assert all(p.get('settled') for p in event_participation(engine)['pending'].values() if p['action_id'] == real_aid)

        # Part B: pre-populate `capacity` (8) consumed zombies + 1 active in_flight item -> zombies retire,
        # phase unlocks to 'express', while the in_flight item stays unsettled.
        zombies = {}
        for idx in range(cap):
            z_aid = f'action:zombie_{idx}'
            store.record_action(ActionRecord(
                z_aid, z_aid, 'mengli', f'dec:z{idx}', (), None, idx,
                'speak', ('book',), 'directed_public', b'look page', f'kz{idx}', idx, 20.0 + idx,
            ))
            z_ev = store.commit_event(WorldEvent(
                f'event:zombie_{idx}', 'book', payload_bytes=b'Some book page text.',
                reply_to_action_ids=(z_aid,), causal_link_kind='mediated_book_navigation',
            ))
            store.cursors['mengli', z_ev.event_id] = len(z_ev.payload_bytes)
            zombies[z_aid] = dict(
                action_id=z_aid, words=b'look page', previous=None,
                causal_use={'unknown': f'unknown:{idx}'},
            )
        live_aid = 'action:live_inflight'
        store.record_action(ActionRecord(
            live_aid, live_aid, 'mengli', 'dec:live', (), None, cap,
            'speak', ('mother',), 'directed_public', b'hello?', 'klive', cap, 30.0,
        ))
        store.jobs['job:live'] = ProviderJob('job:live', live_aid, 'mother', status='in_flight')
        zombies[live_aid] = dict(
            action_id=live_aid, words=b'hello?', previous=None,
            causal_use={'unknown': 'unknown:live'},
        )
        participation['pending'] = zombies
        participation['active_action'] = live_aid
        participation['phase'] = 'receive'
        step(engine, torch.randn(8, 4))
        after_ep = event_participation(engine)
        waiting = [p['action_id'] for p in after_ep['pending'].values() if not p.get('settled')]
        assert waiting == [live_aid]
        assert after_ep['phase'] == 'express'
    finally:
        archive.close()


def test_shared_prefix_generation_matches_td_replay_and_self_hearing(tmp_path, monkeypatch):
    from scripts.ib_local.event_world_ledger import WorldEvent

    torch.set_num_threads(1)
    torch.manual_seed(719)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'act'
        engine.shared_revision_learning_schema = 24
        engine.model._shared_revision_learning_schema = 24
        from scripts.ib_local.variable_expression import configure_variable_expression
        configure_variable_expression(engine)
        engine.training_chunk_bytes = 48
        engine.max_utterance = 24
        engine.mode = 'active'
        sample_stream = np.frombuffer(
            b'What is 12 minus 5? Where did the warm leaf go? The bowl has water. ' * 6,
            dtype=np.uint8,
        ).copy()
        engine.table.run(sample_stream)
        rows_before = engine.table.rows.copy()
        count_before = engine.table.count.copy()
        hist_before = int(engine.table.history)

        ev = adapter.store.commit_event(WorldEvent(
            'event:mother_ctx', 'mother',
            payload_bytes=b'The warm water moved the leaf in the bowl. Why?',
        ))
        adapter.store.cursors['mengli', ev.event_id] = len(ev.payload_bytes)
        ep = event_participation(engine)
        ep['last_consumed'] = (ev.event_id,)
        ep['phase'] = 'express'

        # Enable variable_expression + outgoing_draft_contexts via question_context and address impression.
        q = getattr(engine.model, '_question_context', None)
        if q is None:
            q = torch.randn(engine.model.encoder.out_features, device=engine.device)
            engine.model._question_context = q
        gp = engine.model.gaze_pointer
        keys = torch.cat((gp.recipient_keys(('mother',)), gp.recipient_keys(('book',))), dim=0)
        impression = dict(
            objects=['mother', 'book'],
            keys=keys.detach(),
            weights=torch.tensor([0.6, 0.4], device=engine.device),
            mean=(torch.tensor([0.6, 0.4], device=engine.device) @ keys).detach(),
        )
        orig_select = gp.select_action_recipients
        monkeypatch.setattr(
            gp,
            'select_action_recipients',
            lambda *a, **k: (impression if k.get('impression_only') else orig_select(*a, **k)),
        )
        engine.joint_proposal_budget = 2
        # Guarantee GENERATE (`choice == 1`) and full proposal budget so conditioned_drafts,
        # self-hearing, and TD replay on the spoken utterance all execute.
        from scripts.ib_local import finite_choice_contract, phase_coupled_rhythm, root_latent_planning
        orig_choose = finite_choice_contract.choose
        monkeypatch.setattr(
            finite_choice_contract,
            'choose',
            lambda probs, stage='actor', **k: (1 if stage == 'actor' else orig_choose(probs, stage=stage, **k)),
        )
        monkeypatch.setattr(phase_coupled_rhythm, 'proposal_budget', lambda e, b: b)
        monkeypatch.setattr(root_latent_planning, 'proposal_budget', lambda e, b: b)

        # 1) Preparing shared expression starts must be completely read-only on engine.table.
        starts = shared_contact.prepare_expression_starts(engine, adapter.store, ['mother', 'book'])
        assert len(starts) == 2 and starts[0]['recipients'] == ('mother',) and starts[1]['recipients'] == ('book',)
        assert np.array_equal(engine.table.rows, rows_before)
        assert np.array_equal(engine.table.count, count_before)
        assert int(engine.table.history) == hist_before

        # 2) Full express step: TD replay error < 1e-3, self-hearing matches draft endpoint,
        # only spoken bytes advance FastTable counts, and transient start_state is stripped.
        count_sum_before = int(count_before.sum())
        row = step(engine, torch.randn(8, 4))
        assert int(engine.table.count.sum()) <= count_sum_before + int(row.get('self_bytes', 0))
        assert row.get('policy_replay_max_error', 0.0) < 1e-3
        draft_l2 = row.get('draft_raw_action_l2')
        assert draft_l2 is None or draft_l2 < 1e-3
        ew = row.get('event_world') or {}
        assert 'conditioned_drafts' in ew and len(ew['conditioned_drafts']['candidates']) >= 2
        pending = active_expression(engine)
        dc = pending['decision_context']
        for prop in dc.get('_joint_proposals') or ():
            assert 'shared_start' not in prop
            if isinstance(prop.get('handover'), dict):
                assert 'start_state' not in prop['handover']
        for prop in vars(engine).get('_joint_proposals') or ():
            assert 'shared_start' not in prop
            if isinstance(prop.get('handover'), dict):
                assert 'start_state' not in prop['handover']
        assert 'start_state' not in (vars(engine).get('_selected_handover') or {})

        # 3) Single-draft fallback (`budget = 1`, `contexts == []`) must also keep shared_start aligned.
        ep['pending_expressions'] = []
        ep['phase'] = 'express'
        engine.joint_proposal_budget = 1
        row_single = step(engine, torch.randn(8, 4))
        assert row_single.get('policy_replay_max_error', 0.0) < 1e-3
        draft_l2_single = row_single.get('draft_raw_action_l2')
        assert draft_l2_single is None or draft_l2_single < 1e-3
        pending_single = active_expression(engine)
        for container in (pending_single['decision_context'], vars(engine)):
            for prop in container.get('_joint_proposals') or ():
                assert 'shared_start' not in prop
                if isinstance(prop.get('handover'), dict):
                    assert 'start_state' not in prop['handover']
            assert 'start_state' not in (container.get('_selected_handover') or {})
    finally:
        archive.close()


def test_last_consumed_retains_interactive_parent_and_enables_exact_word_diff(tmp_path, monkeypatch):
    from scripts.ib_local.event_participation import merge_last_consumed
    from scripts.ib_local.event_world_ledger import ActionRecord, Consumption, WorldEvent

    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'learn'
        engine.outcome_weight = 0.2
        engine.training_chunk_bytes = 240
        store = adapter.store
        ev_m = store.commit_event(WorldEvent(
            'event:mother_anchor', 'mother', causal_link_kind='reply',
            payload_bytes=b'First half about bulbs in sand. Second half: never bruise the root crown.',
        ))
        store.consumptions.append(Consumption(
            'cons:m1', ev_m.event_id, 'mengli', 0, 32, 'att:m1', 'first_exposure', 1, 5.0,
        ))
        store.consumptions.append(Consumption(
            'cons:m2', ev_m.event_id, 'mengli', 32, len(ev_m.payload_bytes), 'att:m2', 'first_exposure', 1, 6.0,
        ))
        last_consumed = merge_last_consumed((), (ev_m.event_id,), store)
        for i in range(5):
            bid = f'event:book_{i}'
            bev = store.commit_event(WorldEvent(
                bid, 'book', causal_link_kind='ambient_page',
                payload_bytes=f'Ambient book page {i}: filler narrative padding for chunk {i}.'.encode('utf-8'),
            ))
            store.consumptions.append(Consumption(
                f'cons:b{i}', bid, 'mengli', 0, len(bev.payload_bytes), f'att:b{i}', 'first_exposure', 1, 7.0 + i,
            ))
            last_consumed = merge_last_consumed(last_consumed, (bid,), store)

        assert ev_m.event_id in last_consumed
        assert len(last_consumed) <= 4
        # Cumulative mother text across chunk boundaries (beyond chunk 2 start=32) survives fair sharing.
        ctx_compact = shared_contact.observed_context(store, last_consumed, 'mengli', 240)
        assert b'bulbs in sand' in ctx_compact and b'never bruise the root crown' in ctx_compact
        ctx = shared_contact.observed_context(store, last_consumed, 'mengli', 480)
        assert b'First half about bulbs' in ctx and b'never bruise the root crown' in ctx
        assert b'Ambient book page 4' in ctx

        store.record_action(ActionRecord(
            'action:w1', 'action:w1', 'mengli', 'dec:w1', last_consumed, None, 0,
            'speak', ('mother',), 'directed_public', b'plant bulb in shallow sand', 'kw1', 0, 20.0,
        ))
        store.record_action(ActionRecord(
            'action:w2', 'action:w2', 'mengli', 'dec:w2', last_consumed, None, 1,
            'speak', ('mother',), 'directed_public', b'split the crowded clump gently', 'kw2', 1, 21.0,
        ))
        issued_1 = dict(
            observed=ctx, anchors=(), body_sequence=10, issued_ext_bytes=200,
            recipients=('mother',), words=b'plant bulb in shallow sand', references=(), previews={},
        )
        issued_2 = dict(
            observed=ctx, anchors=(), body_sequence=11, issued_ext_bytes=240,
            recipients=('mother',), words=b'split the crowded clump gently', references=(), previews={},
        )
        r1 = shared_contact.add_gradients(engine, [(('ev:r1', 'action:w1', 'shared_contact', 1), issued_1, 'mother', b'Good sandy drainage.')])
        r2 = shared_contact.add_gradients(engine, [(('ev:r2', 'action:w2', 'shared_contact', 1), issued_2, 'mother', b'Room helps them bloom.')])
        assert r1[0]['donor_paired'] is False
        assert r2[0]['donor_paired'] is True
        assert r2[0]['pair_axis'] == 'word_diff'
        assert r2[0]['pair_similarity'] == 1.0
    finally:
        archive.close()


def test_latent_neighborhood_word_diff_pairs_without_fabricating_prefix(tmp_path, monkeypatch):
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        engine.shared_contact_mode = 'learn'
        engine.outcome_weight = 0.2
        engine.training_chunk_bytes = 96
        dim = shared_contact.target(engine, b'probe').numel()
        v_a = torch.zeros(dim, device=engine.device)
        v_a[0] = 1.0
        v_b = torch.zeros(dim, device=engine.device)
        v_b[0], v_b[1] = 0.92, 0.3919  # cos == 0.92 >= 0.65
        v_orth = torch.zeros(dim, device=engine.device)
        v_orth[2] = 1.0

        def fake_target(eng, raw):
            b = bytes(raw)
            if b'bulb_a' in b:
                return v_a.clone()
            if b'bulb_b' in b:
                return v_b.clone()
            if b'orth_z' in b:
                return v_orth.clone()
            return torch.full((dim,), 0.1, device=eng.device)

        monkeypatch.setattr(shared_contact, 'target', fake_target)
        seen_observed = []
        orig_forecast = shared_contact.forecast

        def spy_forecast(eng, receipt, recipients, words, references=(), *, responder=None):
            seen_observed.append(bytes(receipt['observed']))
            return orig_forecast(eng, receipt, recipients, words, references, responder=responder)

        monkeypatch.setattr(shared_contact, 'forecast', spy_forecast)

        issued_a = dict(
            observed=b'mother: bulb_a sandy bed context', anchors=(), body_sequence=1, issued_ext_bytes=50,
            recipients=('mother',), words=b'why sandy bed?', references=(), previews={},
        )
        issued_b = dict(
            observed=b'mother: bulb_b rock garden context', anchors=(), body_sequence=2, issued_ext_bytes=90,
            recipients=('mother',), words=b'why rock garden?', references=(), previews={},
        )
        issued_z = dict(
            observed=b'mother: orth_z totally unrelated topic', anchors=(), body_sequence=3, issued_ext_bytes=130,
            recipients=('mother',), words=b'unrelated third phrase?', references=(), previews={},
        )
        shared_contact.add_gradients(engine, [(('ev:la', 'action:la', 'shared_contact', 1), issued_a, 'mother', b'reply a')])
        seen_observed.clear()
        rows_b = shared_contact.add_gradients(engine, [(('ev:lb', 'action:lb', 'shared_contact', 1), issued_b, 'mother', b'reply b')])
        assert rows_b[0]['donor_paired'] is True
        assert rows_b[0]['pair_axis'] == 'word_diff_latent'
        assert rows_b[0]['pair_similarity'] >= 0.90
        # Neither branch gets a fabricated common prefix; each keeps its true observed context.
        assert b'mother: bulb_b rock garden context' in seen_observed
        assert b'mother: bulb_a sandy bed context' in seen_observed

        # Orthogonal context must NOT trigger latent pairing.
        matched_z = shared_contact._match_shared_donor(
            engine, adapter.store, shared_contact.ensure_horizon_ledger(engine)['last_donor'],
            'action:lz', issued_z, 'mother', obs_embed=v_orth,
        )
        assert matched_z is None
    finally:
        archive.close()
