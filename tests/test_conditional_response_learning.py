"""Numerical production contracts for conditional distinctions and paid horizons."""
import copy
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local.finite_use_value import (
    conditional_response_scores, conditional_response_loss, response_calibration,
    revision_training_loss, expected,
)
from scripts.ib_local.causal_use_value import queries
from scripts.ib_local.causal_relation_program import mechanism


def test_conditional_score_ignores_common_density_offset_and_has_real_pair_gradient():
    scores = torch.tensor([[2., 0.], [0., 2.]], dtype=torch.float64, requires_grad=True)
    loss = conditional_response_loss(scores)
    shifted = conditional_response_loss(scores+torch.tensor([[31.], [-42.]], dtype=scores.dtype))
    torch.testing.assert_close(loss, shifted, rtol=0, atol=1e-14)
    loss.backward()
    assert bool((scores.grad.diag() < 0).all())
    assert float(loss.detach()) < math.log(2)
    assert float(conditional_response_loss(scores.detach().flip(-1))) > math.log(2)


def test_real_targets_and_scales_cannot_move_to_fake_shared_base_discrimination():
    target = torch.eye(2, requires_grad=True)
    mean = torch.eye(2, requires_grad=True)
    variance = torch.ones(2, requires_grad=True)
    d = [dict(base=mean[i:i+1], mean=mean[i:i+1], scale2=variance[None], df=4.) for i in range(2)]
    scores = conditional_response_scores(SimpleNamespace(), d, target, shared_base=True)
    conditional_response_loss(scores).backward()
    assert mean.grad is not None and bool((mean.grad != 0).any())
    assert target.grad is None and variance.grad is None


def test_identical_responses_are_exchangeable_not_different_event_labels():
    target = torch.tensor([[.2, .8], [.2, .8]])
    d = [dict(base=torch.tensor([[v, 0.]]), mean=torch.tensor([[v, 0.]]),
              scale2=torch.ones(1, 2), df=4.) for v in (0., 1.)]
    scores = conditional_response_scores(SimpleNamespace(), d, target)
    torch.testing.assert_close(scores[:, 0], scores[:, 1], rtol=0, atol=0)
    assert float(conditional_response_loss(scores)) == pytest.approx(math.log(2))


def _ready(path):
    from test_open_relation_applications import body
    from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints
    engine, archive, config = body(path, schema=5)
    engine.replay_batch = engine.model.memory.topk
    observed = {}
    for i in range(3):
        engine.autonomous_event_clock = i
        engine.step(torch.randn(8, 4))
        current = _with_constraints(archive, engine._program_question_state,
                    _row(archive, engine._program_question_state.binding.identity))
        observed.update((f.fact_id, f) for f in queries(engine, current))
    state = _with_constraints(archive, engine._program_question_state,
                             _row(archive, engine._program_question_state.binding.identity))
    # Numerical contract: present an explicit bounded scope of observations
    # actually made by this fixture. No fabricated outcome or saved SQL edit.
    facts = list(observed.values())[:engine.replay_batch]
    state = replace(state, constraints=tuple(facts), inherited=())
    engine._program_question_state = state
    return engine, archive, config, state, facts


def test_same_actual_query_budget_trains_conditional_shared_base_and_keeps_paid_U(tmp_path):
    torch.manual_seed(291103)
    engine, archive, config, state, facts = _ready(tmp_path)
    try:
        assert len(facts) > 1 and config['shared_revision_learning']['schema'] == 5
        ids = tuple(f.fact_id for f in facts)
        changes = archive.db.total_changes
        settlement = engine.settlement_kind
        src, act, target = facts[0].source[0], facts[0].action[0], facts[0].outcome[0]
        engine.optimizer.zero_grad(set_to_none=True)
        loss, report = revision_training_loss(engine, src, act, target, facts)
        assert report['conditional_response_loss'] > 0
        loss.backward()
        assert engine.model.long_predictor[0].weight.grad is not None
        assert archive.db.total_changes == changes
        assert tuple(f.fact_id for f in facts) == ids
        assert engine.causal_use_last['finite_U']['verified']
        assert engine.settlement_kind == settlement
    finally:
        archive.close()


def test_calibration_is_bounded_held_out_cached_and_does_not_read_the_world(tmp_path, monkeypatch):
    from scripts.ib_local import finite_use_value as finite
    from scripts.ib_local.preview_runtime import preview_scope
    torch.manual_seed(291104)
    engine, archive, _, state, facts = _ready(tmp_path)
    try:
        changes = archive.db.total_changes
        calls = []
        original = finite.mechanism
        def record(*a, **kw):
            calls.append(kw['exclude_fact'])
            return original(*a, **kw)
        monkeypatch.setattr(finite, 'mechanism', record)
        monkeypatch.setattr(engine.model, 'predict_observed', lambda *a, **k: pytest.fail('extra GDN execution'))
        before = copy.deepcopy(engine.model.state_dict())
        with preview_scope(engine.model):
            a = response_calibration(engine, state, facts)
            b = response_calibration(engine, state, facts)
        assert a == b and 0 <= a['weight'] <= 1
        assert calls == [f.fact_id for f in facts]
        assert archive.db.total_changes == changes
        from test_joint_world_cycle import assert_same_saved_values
        assert_same_saved_values(before, engine.model.state_dict())
        monkeypatch.setattr(finite, 'conditional_response_scores', lambda *a, **k:
                            torch.full((len(facts), len(facts)), float('nan')))
        with pytest.raises(FloatingPointError, match='nonfinite held-out'):
            response_calibration(engine, state, facts)
    finally:
        archive.close()


def test_unqualified_horizon_skips_extra_composition_and_keeps_current_U(tmp_path, monkeypatch):
    # Import modules before patching compose: module-level imported aliases
    # must never capture a test stub and leak it into subsequent life tests.
    from scripts.ib_local import persistent_rhythm, prospective_decision
    from scripts.ib_local import finite_use_value as finite
    from scripts.ib_local import causal_relation_program as program
    torch.manual_seed(291105)
    engine, archive, _, state, facts = _ready(tmp_path)
    try:
        source = engine._read_source().reshape(1, -1)
        actions = source.repeat(2, 1)
        actions[1] += .1
        d = mechanism(engine.model, state, source.expand_as(actions), actions, ridge=engine.relation_ridge)
        monkeypatch.setattr(finite, 'response_calibration', lambda *a, **k: dict(weight=0.))
        native = actions.new_full((len(actions),), 2.)
        calls = []
        def original_opportunity(*a, **k):
            calls.append(1)
            return dict(value=native)
        monkeypatch.setattr(program, 'compose', original_opportunity)
        with torch.no_grad():
            before = expected(engine, state, source.expand_as(actions), actions, d, facts)
            current, future = expected(engine, state, source.expand_as(actions), actions, d, facts, return_future=True)
        torch.testing.assert_close(before, current, rtol=0, atol=0)
        torch.testing.assert_close(future, native, rtol=0, atol=0)
        assert len(calls) == 1  # One original batched prior, no post-U hypothesis continuations.
        # The SAME qualification also reaches root choice and persistent plans.
        from scripts.ib_local.causal_use_value import utility, calibrated
        from scripts.ib_local import persistent_rhythm, prospective_decision
        engine.epistemic_value_schema = 0
        gain = actions.new_full((len(actions),), .03)
        monkeypatch.setattr(finite, 'expected', lambda *a, **k: gain)
        forecast = dict(mother=d, value=gain*0+2., epistemic_after_value=gain*0+4.)
        root = utility(engine, state, source.expand_as(actions), actions, forecast)
        torch.testing.assert_close(root, 10*calibrated(engine, gain)+2*engine.gamma)
        monkeypatch.setattr(finite, 'response_calibration', lambda *a, **k: dict(weight=.5))
        engine.epistemic_value_schema = 1
        root = utility(engine, state, source.expand_as(actions), actions, forecast)
        torch.testing.assert_close(root, 10*calibrated(engine, gain)+3*engine.gamma)
        assert engine.epistemic_value_last['response_weight'] == .5
        monkeypatch.setattr(finite, 'response_calibration', lambda *a, **k: dict(weight=0.))
        monkeypatch.setattr(prospective_decision, 'boundary', lambda *a, **k: pytest.fail('unqualified native boundary'))
        monkeypatch.setattr(persistent_rhythm, 'read_plans', lambda *a, **k: pytest.fail('unqualified persistent plan'))
        value = persistent_rhythm.internal_utility(engine, state, source.expand_as(actions), actions, forecast)
        torch.testing.assert_close(value, 10*calibrated(engine, gain)+2*engine.gamma)
    finally:
        archive.close()


def test_no_query_is_no_claim_of_conditional_calibration():
    assert response_calibration(None, None, ()) == dict(weight=0., information=0., queries=0)


def test_calibration_rejects_imagined_or_duplicate_identity_as_real_support():
    bad = SimpleNamespace(observed=False, encoded=False, fact_id='episode:1')
    with pytest.raises(ValueError, match='identified real'):
        response_calibration(None, None, [bad, bad])
    same = SimpleNamespace(observed=True, encoded=False, fact_id='episode:1')
    with pytest.raises(ValueError, match='per actual evidence identity'):
        response_calibration(None, None, [same, same])
