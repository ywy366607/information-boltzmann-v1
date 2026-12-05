"""Production event/address/gradient contracts; no capability study."""
import copy

import numpy as np
import pytest
import torch

from scripts.ib_local import gaze_pointer
from scripts.ib_local.event_world_runtime import recipient_use_values
from scripts.ib_local.event_world_runtime import step as event_world_step
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
from scripts.ib_local.test_v21_event_driven_social_world import _make_v21_port
from scripts.ib_local.event_participation import active_expression, event_participation


def routed_body(tmp_path, monkeypatch):
    engine, archive = _v20_body(tmp_path / 'body')
    port, adapter, _, transport = _make_v21_port(tmp_path / 'port')
    engine.world = port
    port.attach_engine(engine)
    gp = gaze_pointer.configure(engine)
    # Distinct numerical address vectors exercise the actual shared projection.
    gp.fingerprints = {
        'mother': torch.eye(gp.d_model)[0],
        'book': torch.eye(gp.d_model)[1],
        'parent': torch.eye(gp.d_model)[2],
    }
    gp._refresh_fp_center(snap=True)
    monkeypatch.setattr(gp, 'select_action_recipients', lambda *a, **k: dict(
        intended_recipients=('mother',), decision_id=adapter.store.next_id('send'), policy_version=0))
    monkeypatch.setattr(gp, 'select_attention_sequence', lambda *a, **k: dict(
        selected_object_ids=('mother',), decision_id=adapter.store.next_id('listen'),
        stopped_by_policy=True, stopped_by_budget=False))
    return engine, archive, port, adapter, transport


def test_one_object_keeps_the_consequence_difference_from_stop():
    gp = gaze_pointer.GazeObjectPointer(8, d_gaze=4)
    torch.testing.assert_close(gp._resolve_causal_prior(['one'], causal_values={'one': .2, 'none': -.1}),
                               torch.tensor([.3]))
    torch.testing.assert_close(gp._resolve_causal_prior(['one'], causal_values={'one': .2, 'none': .2}),
                               torch.tensor([0.]))


def test_recipient_preparation_keeps_live_telemetry_json_serializable(tmp_path, monkeypatch):
    import json
    from scripts.ib_local.event_world_runtime import prepare_recipients
    engine, archive, _, _, _ = routed_body(tmp_path, monkeypatch)
    try:
        gp = engine.model.gaze_pointer
        monkeypatch.setattr(gp, 'select_action_recipients',
            lambda *a, **k: gaze_pointer.GazeObjectPointer.select_action_recipients(gp, *a, **k))
        decision = prepare_recipients(engine)
        assert torch.is_tensor(engine._event_recipient_keys)
        json.dumps(decision)
        json.dumps(gp.diagnostics())
        json.dumps(gp.export_dynamic_state())
    finally:
        archive.close()


def test_address_set_is_permutation_invariant_and_has_a_gradient_at_zero():
    gp = gaze_pointer.GazeObjectPointer(8, d_gaze=4)
    raw = torch.randn(3, 8)
    keys = torch.eye(8)[:2]
    actual = gp.recipient_action(raw, keys)
    assert torch.equal(raw, actual)
    actual.square().mean().backward()
    assert gp.target_to_action.weight.grad.norm() > 0
    with torch.no_grad():
        gp.target_to_action.weight.copy_(torch.eye(8) * .1)
    torch.testing.assert_close(gp.recipient_action(raw, keys), gp.recipient_action(raw, keys.flip(0)))
    assert torch.equal(gp.recipient_action(raw, keys[:0]), raw)
    gp.fingerprints = {'one': keys[0], 'two': keys[1]}
    gp._refresh_fp_center(snap=True)
    all_addresses = gp.recipient_keys(('one', 'two'))
    assert not torch.equal(gp.recipient_action(raw, all_addresses), raw)


def test_actual_reply_learns_shared_address_and_native_predictor_then_reuses_expected_use(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(702)
    engine, archive, _, adapter, transport = routed_body(tmp_path, monkeypatch)
    try:
        event_participation(engine)['phase'] = 'express'
        event_world_step(engine, torch.randn(8, 4))
        pending = copy.deepcopy(active_expression(engine))
        assert torch.equal(pending['conditioned_action'], pending['action'])  # zero address head
        gp = engine.model.gaze_pointer
        before_address = gp.target_to_action.weight.detach().clone()
        before_predictor = {k: v.clone() for k, v in engine.model.long_predictor.state_dict().items()}
        event = adapter.commit_external_message(producer_id='mother', text='This is a real received reply.',
            reply_to_action_ids=(pending['action_id'],))
        event_participation(engine)['phase'] = 'receive'
        row = event_world_step(engine, torch.randn(8, 4))
        report = row['response_condition_learning']
        assert report['applied'] and report['gradient_norm'] > 0
        assert not torch.equal(before_address, gp.target_to_action.weight)
        assert any(not torch.equal(v, engine.model.long_predictor.state_dict()[k])
                   for k, v in before_predictor.items())
        assert engine.prev['g'] == row['metal_g']
        assert active_expression(engine) is None
        assert gp.learn_received_response(engine, pending, engine._mother_boundary_target,
            event_ids=(event.event_id,))['reason'] == 'duplicate'
        body_before = copy.deepcopy(engine.model.state_dict())
        dynamic = gp.export_dynamic_state()
        rng_before = copy.deepcopy(engine.rng.bit_generator.state)
        calls = len(transport.calls)
        values = recipient_use_values(engine, adapter.visible_cues())
        assert values is not None and 'none' in values and 'mother' in values
        assert all(np.isfinite(v) for v in values.values())
        assert len(transport.calls) == calls
        assert engine.rng.bit_generator.state == rng_before
        for k, v in body_before.items():
            if torch.is_tensor(v):
                assert torch.equal(v, engine.model.state_dict()[k]), k
        with torch.no_grad():
            learned = gp.target_to_action.weight.detach().clone()
            gp.target_to_action.weight.copy_(before_address)
            old_values = recipient_use_values(engine, adapter.visible_cues())
            gp.target_to_action.weight.copy_(learned)
        assert any(values[k] != old_values[k] for k in values)
        # Deduplication and the existing Adam moments round-trip through JSON.
        import json
        gp.load_dynamic_state(json.loads(json.dumps(dynamic)))
        assert gp.learn_received_response(engine, pending, engine._mother_boundary_target,
            event_ids=(event.event_id,))['reason'] == 'duplicate'
    finally:
        archive.close()


def test_shared_transition_composition_uses_actual_order_and_backpropagates_through_reuse():
    from types import SimpleNamespace
    from scripts.ib_local.navigation_internal_rollout import composed_boundary_prediction, transition_prefix
    torch.manual_seed(704)
    model = SimpleNamespace(encoder=torch.nn.Linear(8, 4, bias=False),
                            long_predictor=torch.nn.Linear(8, 4, bias=False))
    s, a, n, b, target = torch.randn(5, 8)
    chain = transition_prefix({}, (s, a, n), n, 4)
    assert not transition_prefix({}, (s, a, n), n, 0)
    actual = composed_boundary_prediction(model, n[None], b[None], chain)
    z_s, z_a, z_n, z_b = model.encoder(torch.stack((s, a, n, b)))
    first = model.long_predictor(torch.cat((z_s, z_a)))[None]
    expected = model.long_predictor(torch.cat((first, first + (z_b-z_n)[None]), -1))
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert model.encoder.weight.grad.norm() > 0 and model.long_predictor.weight.grad.norm() > 0
    assert not transition_prefix({}, (s, a, n), target, 4)
    with pytest.raises(ValueError, match='actual action source'):
        composed_boundary_prediction(model, target[None], b[None], chain)


def test_program_structure_keeps_joint_likelihood_and_scalar_df_when_frozen():
    from scripts.ib_local.navigation_generative_cycle import frozen_program_forecasts
    from scripts.ib_local.causal_relation_program import log_score
    means = torch.randn(3, 4, requires_grad=True)
    scales = torch.eye(4).repeat(3, 1, 1)
    scales[:, 0, 1] = scales[:, 1, 0] = .4
    law = dict(mean=means, scale2=scales.diagonal(dim1=-2, dim2=-1), scale_matrix=scales,
               df=torch.tensor(5.))
    frozen = frozen_program_forecasts(frozen_program_forecasts([law]), 1)[0]
    assert frozen['mean'].shape == (1, 4) and frozen['df'].ndim == 0
    assert not frozen['mean'].requires_grad
    target = torch.randn(1, 4)
    selected = {k: (v if not v.ndim else v[1:2]) for k, v in law.items()}
    torch.testing.assert_close(log_score(frozen, target), log_score(selected, target))
    with torch.no_grad():
        means.add_(100.)
    assert frozen['mean'].max() < 100.


def test_native_continuation_learns_composition_with_original_sample_budget(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(705)
    engine, archive = _v20_body(tmp_path / 'native')
    try:
        rows = [engine.step(torch.randn(8, 4)) for _ in range(4)]
        steps = [r.get('internal_composition_steps', 0) for r in rows]
        assert max(steps) > 1, steps
        assert all(r['internal_transition_samples'] <= engine.replay_batch + 1 for r in rows)
        pending = engine.internal_pending
        torch.testing.assert_close(pending['source'], engine._internal_boundary)
        assert len(pending['transition_prefix']) <= engine.replay_batch
        assert all(torch.equal(a[2], b[0]) for a, b in zip(
            pending['transition_prefix'], pending['transition_prefix'][1:]))
    finally:
        archive.close()


def test_sent_action_stays_fixed_when_listening_and_fingerprints_change(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(703)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        gp = engine.model.gaze_pointer
        with torch.no_grad():
            gp.target_to_action.weight.copy_(torch.eye(gp.d_model) * .1)
        event_participation(engine)['phase'] = 'express'
        event_world_step(engine, torch.randn(8, 4))
        pending = copy.deepcopy(active_expression(engine))
        assert not torch.equal(pending['action'], pending['conditioned_action'])
        torch.testing.assert_close(pending['conditioned_action'],
            gp.recipient_action(pending['action'], pending['recipient_keys']))
        gp.fingerprints['mother'] = torch.randn(gp.d_model)
        gp._refresh_fp_center(snap=True)
        monkeypatch.setattr(gp, 'condition_action', lambda *a, **k: pytest.fail('listening rewrote the sent action'))
        adapter.commit_external_message(producer_id='mother', text='Here is the actual later reply.',
            reply_to_action_ids=(pending['action_id'],))
        event_participation(engine)['phase'] = 'receive'
        row = event_world_step(engine, torch.randn(8, 4))
        slot = row['episode_slot']
        torch.testing.assert_close(engine.model.memory.action[slot], pending['conditioned_action'])
    finally:
        archive.close()


def test_unlinked_read_has_no_address_training_target(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        adapter.commit_external_message(producer_id='mother', text='An unsolicited real message.')
        event_participation(engine)['phase'] = 'receive'
        row = event_world_step(engine, torch.randn(8, 4))
        assert 'response_condition_learning' not in row
        assert int(engine.model.gaze_pointer.boundary_steps) == 0
    finally:
        archive.close()


@pytest.mark.parametrize('with_reference', [False, True, 'exchange'])
def test_learned_address_next_reply_and_optimizer_are_exact_after_disk_restore(tmp_path, monkeypatch, with_reference):
    import gzip
    from scripts.ib_local.causal_archive import attach_archive
    from scripts.ib_local.joint_relation_update import configure_joint_relation_update
    from scripts.ib_local.mother_checkpoint import save
    from scripts.ib_local.navigation_checkpoint import restore
    from scripts.ib_local.shared_unknown_bindings import configure_shared_unknowns
    from test_joint_world_cycle import assert_same_saved_values

    torch.set_num_threads(1)
    torch.manual_seed(706)
    engine, archive, _, adapter, _ = routed_body(tmp_path / 'live', monkeypatch)
    restored_archive = None
    try:
        if with_reference:
            from dataclasses import asdict
            from tests.test_generative_access import observed
            _, ref = observed(engine.world, adapter)
            if with_reference == 'exchange':
                from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan
                engine.world.register_object('reference_reader', lambda _: 'The changed condition has an observed effect.')
                earlier = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=('reference_reader',),
                    payload_bytes=b'Change just that condition.', references=(ref,)), idempotency_key='restore-origin')
                adapter.consume(AttentionPlan(('reference_reader',)), budget_bytes=1600)
                ref = next(r for r in adapter.store.observed_references('mengli', 1600, adapter.store.clocks.world_time)
                           if r.event_id == earlier['produced_event_ids'][0])
                assert ref.request_action_id == earlier['action_id']
            monkeypatch.setattr(engine.model.gaze_pointer, 'select_action_recipients', lambda *a, **k: dict(
                intended_recipients=('mother',), references=[asdict(ref)],
                decision_id='restore-point', policy_version=0))
        event_participation(engine)['phase'] = 'express'
        event_world_step(engine, torch.randn(8, 4))
        aid = active_expression(engine)['action_id']
        adapter.commit_external_message(producer_id='mother', text='The first actual response.', reply_to_action_ids=(aid,))
        event_participation(engine)['phase'] = 'receive'
        first = event_world_step(engine, torch.randn(8, 4))
        assert first['response_condition_learning']['applied']
        event_participation(engine)['phase'] = 'express'
        event_world_step(engine, torch.randn(8, 4))
        sent = active_expression(engine)
        assert not torch.equal(sent['conditioned_action'], sent['action'])
        adapter.commit_external_message(producer_id='mother', text='The next real observation.',
                                       reply_to_action_ids=(sent['action_id'],))
        event_participation(engine)['phase'] = 'receive'
        save(engine, tmp_path / 'saved', 3, dict(shared_unknowns={'schema': 1}))
        with gzip.open(tmp_path / 'saved/last.pt.gz', 'rb') as stream:
            saved = torch.load(stream, map_location='cpu', weights_only=False)
        expected = event_world_step(engine, torch.randn(8, 4))
        model_after = copy.deepcopy(engine.model.state_dict())
        optimizer_after = copy.deepcopy(engine.optimizer.state_dict())
        address_optimizer_after = copy.deepcopy(engine.model.gaze_pointer._opt.state_dict())
        other, unused, _, restored_adapter, _ = routed_body(tmp_path / 'restored', monkeypatch)
        unused.close()
        del other.model._causal_archive
        restore(other, saved)
        restored_archive = attach_archive(other, tmp_path / 'restored-archive',
            manifest=saved['config']['causal_archive'], relation_capacity=archive.budgets['relations'])
        configure_shared_unknowns(other)
        configure_joint_relation_update(other, revision=4)
        actual = event_world_step(other, torch.randn(8, 4))
        for key in ('metal_g', 'causal_use', 'response_condition_learning'):
            assert actual[key] == expected[key], key
        assert_same_saved_values(model_after, other.model.state_dict())
        assert_same_saved_values(optimizer_after, other.optimizer.state_dict())
        assert_same_saved_values(address_optimizer_after, other.model.gaze_pointer._opt.state_dict())
    finally:
        archive.close()
        if restored_archive is not None:
            restored_archive.close()


def test_issued_reply_settles_after_native_metric_adoption_in_original_event_owner(tmp_path,monkeypatch):
    from scripts.ib_local.shared_relation_basis import configure_shared_relation_basis
    from scripts.ib_local.relation_read_adoption import request
    torch.set_num_threads(1);torch.manual_seed(709)
    e,archive,_,adapter,_=routed_body(tmp_path,monkeypatch)
    try:
        configure_shared_relation_basis(e)
        m=e.model.memory
        m.occupied[:2]=True;m.count[:2]=1;m.mother_valid[:2]=True
        m.mother_stamp[:2]=m.last_write[:2]
        m.mother_next[:2].copy_(m.long_successor[:2])
        event_participation(e)['phase']='express'
        event_world_step(e, torch.randn(8,4))
        aid=active_expression(e)['action_id']
        result=request(e,{},dict(schema=2,kind='native_diagonal',evidence_budget=12))
        assert result['status']=='applied'
        assert active_expression(e)['relation_read_geometry']['schema']==1
        new=e.model.relation_basis
        before={k:v.detach().clone() for k,v in e.model.long_predictor.state_dict().items()}
        adapter.commit_external_message(producer_id='mother',text='A reply to the actual earlier expression.',reply_to_action_ids=(aid,))
        event_participation(e)['phase']='receive'
        row=event_world_step(e, torch.randn(8,4))
        assert row['response_condition_learning']['applied']
        assert e.model.relation_basis is new and new.schema==2
        assert active_expression(e) is None
        assert any(not torch.equal(before[k],v) for k,v in e.model.long_predictor.state_dict().items())
        assert len(e.prev['actor'])==len(e.params)
    finally:archive.close()
