"""Numerical and ownership contracts for native-runtime consolidation."""
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local import encoder_subspace_metric as esm
from scripts.ib_local import plasticity_contract as contract
from scripts.ib_local.continuation_migrations import has_requested_migrations


def test_observe_update_keeps_memory_revision_without_optimizer_experiment(monkeypatch):
    encoder = torch.nn.Linear(2, 2, bias=False)
    engine = SimpleNamespace(
        model=SimpleNamespace(encoder=encoder),
        encoder_subspace_metric_schema=1,
        encoder_subspace_metric_state=dict(anchors=[], anchor_capacity=2, anchor_version=0),
        plasticity_contract_state=dict(schema=1, group_budget_mode='observe', next_change_id=7),
    )
    anchor = esm.register_anchor(engine, torch.tensor([1., 0.]), unknown_id='concern:1')
    original = list(anchor['z0'])

    def forbidden(*args, **kwargs):
        pytest.fail('observe mode entered unused optimizer-budget accounting')

    monkeypatch.setattr(contract, 'record_step_receipt', forbidden)
    monkeypatch.setattr(contract, 'apply_group_budgets', forbidden)
    contract.finish_update(engine, dict(shared_unknown=dict(identity='concern:1', revision=dict(
        committed=False, progress=dict(contradiction_detected=True)))))
    assert anchor['pending_review'] and anchor['z0'] == original
    with torch.no_grad():
        encoder.weight[:, 0].add_(0.1)
    contract.finish_update(engine, dict(metal_g=0.1, shared_unknown=dict(identity='concern:1', revision=dict(
        committed=True, progress=dict(contradiction_detected=False)))))
    assert not anchor['pending_review'] and anchor['z0'] != original
    assert engine.encoder_subspace_metric_state['anchor_version'] == 1
    assert engine.plasticity_contract_state['next_change_id'] == 7


def test_batched_anchor_intersection_and_inward_recovery():
    anchors = [dict(x=[1., 0.], z0=[0., 0.], bound=1.),
               dict(x=[0., 1.], z0=[0., 0.], bound=1.)]
    engine = SimpleNamespace(encoder_subspace_metric_state=dict(anchors=anchors))
    before = torch.zeros(2, 2)
    proposed = torch.tensor([[2., 0.], [0., 0.]])
    scale, failed = esm.solve_cumulative_anchor_scale(engine, before, proposed)
    assert scale == pytest.approx(0.5) and failed == 0
    assert torch.linalg.vector_norm((before+scale*proposed)[:, 0]) == pytest.approx(1.)

    # Existing out-of-bound state permits movement back toward the stored readout.
    before[0, 0] = 2.
    inward = torch.tensor([[-1., 0.], [0., 0.]])
    scale, failed = esm.solve_cumulative_anchor_scale(engine, before, inward)
    assert scale == 1. and failed == 0
    scale, failed = esm.solve_cumulative_anchor_scale(engine, before, -inward)
    assert scale == 0. and failed == 1
    scale, failed = esm.solve_cumulative_anchor_scale(engine, before, torch.zeros_like(before))
    assert scale == 0. and failed == 1


def test_normal_restore_skips_historical_interventions():
    assert not has_requested_migrations(SimpleNamespace())
    assert not has_requested_migrations(SimpleNamespace(causal_program=False, shadow_mode=None))
    assert has_requested_migrations(SimpleNamespace(causal_program=True))
    assert has_requested_migrations(SimpleNamespace(shadow_mode='observe'))


def test_memory_metric_tracks_delayed_writes_without_rebuilding_for_anchor_revision():
    memory = SimpleNamespace(occupied=torch.tensor([True]), source=torch.tensor([[1., 0.]]),
                             internal_valid=torch.tensor([True]), internal_next=torch.tensor([[0., 1.]]))
    engine = SimpleNamespace(model=SimpleNamespace(memory=memory),
                             encoder_subspace_metric_state=dict(refreshes=0, anchor_version=0))
    first = esm._memory_metric(engine)
    engine.encoder_subspace_metric_state['anchor_version'] += 1
    assert esm._memory_metric(engine) is first
    memory.internal_next[0].copy_(torch.tensor([0., 2.]))
    second = esm._memory_metric(engine)
    assert second is not first
    assert second['c_mean'][1, 1] == pytest.approx(2.)
    assert engine.encoder_subspace_metric_state['refreshes'] == 2


def test_body_gaze_restores_old_world_location_and_wins_over_world_preview():
    import copy
    from scripts.ib_local.gaze_pointer import GazeObjectPointer
    from scripts.ib_local.gaze_checkpoint import capture_body_gaze, restore_body_gaze
    from scripts.ib_local.unified_world_port import UnifiedWorldPort
    from test_unified_world_port import FakeBaseWorld

    pointer = GazeObjectPointer(8, d_gaze=4)
    engine = SimpleNamespace(model=SimpleNamespace(gaze_pointer=pointer), gaze_pointer_schema=2)
    pointer._pending_ledger['decision:1'] = dict(eligibility_0=torch.tensor([0.2, 0.3]))
    pointer._event_baselines = {'in': 0.25}
    with torch.no_grad():
        pointer._seq().unread_cue_weight.fill_(0.75)
    for optimizer, parameter in (
        (pointer._opt, pointer.q_state.weight),
        (pointer._dual_opt, pointer._dual().q_in_state.weight),
        (pointer._seq_opt, pointer._seq().unread_cue_weight),
    ):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    expected = capture_body_gaze(engine)
    old_checkpoint = dict(world=dict(mother_unified_port=dict(gaze_dynamic_state=expected)))
    clone = GazeObjectPointer(8, d_gaze=4)
    clone.load_state_dict(pointer.state_dict())
    other = SimpleNamespace(model=SimpleNamespace(gaze_pointer=clone), gaze_pointer_schema=2)
    restore_body_gaze(other, old_checkpoint)
    assert capture_body_gaze(other) == expected
    assert clone._body_checkpoint_owned

    # A world preview may omit or lag policy data; reconnecting the world must
    # preserve the complete body-owned eligibility and companion optimizers.
    port = UnifiedWorldPort(FakeBaseWorld('A reader turns the page.'))
    stale = copy.deepcopy(expected)
    stale['pending_ledger'] = []
    stale['event_baselines'] = {}
    port._deferred_gaze_state = stale
    port.attach_engine(other)
    assert capture_body_gaze(other) == expected
    assert port.state_dict()['mother_unified_port']['gaze_dynamic_state'] is None
