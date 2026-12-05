"""Original shared transition, finite residual U and issued-state persistence.

These deterministic contracts check dynamics and gradients, not capability or
power-law scaling on a synthetic task.
"""
from dataclasses import replace
import copy
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local.causal_relation_program import (
    Evidence, Port, compose, mechanism, shared_response_transition, _bound_evidence_design)
from scripts.ib_local.causal_use_value import configure
from scripts.ib_local.finite_use_value import configure_revision_learning


def numerical_model():
    torch.manual_seed(291141)
    return SimpleNamespace(long_predictor=torch.nn.Sequential(
        torch.nn.Linear(8, 7), torch.nn.Tanh(), torch.nn.Linear(7, 4)),
        mother_from_boundary=torch.nn.Linear(4, 4, bias=False))


def test_shared_response_continuation_has_exact_zero_innovation_and_relative_action():
    model = numerical_model()
    s, a, response = torch.randn(3, 5, 4)
    direct = model.long_predictor(torch.cat((s, a), -1))
    expected_response = direct + model.mother_from_boundary(direct)
    torch.testing.assert_close(shared_response_transition(model, s, a, expected_response),
                               direct, rtol=0, atol=0)
    delta = a-s
    f = model.long_predictor
    expected = direct + (f(torch.cat((response, response+delta), -1))-
                         f(torch.cat((expected_response, expected_response+delta), -1)))
    torch.testing.assert_close(shared_response_transition(model, s, a, response), expected)
    common = shared_response_transition(model, s, a, response[:1])
    singles = torch.cat([shared_response_transition(model, s[i:i+1], a[i:i+1], response[:1])
                         for i in range(len(s))])
    torch.testing.assert_close(common, singles)
    with pytest.raises(ValueError, match='matched latent'):
        shared_response_transition(model, s[0], a[0], response[0])


def test_one_actual_gradient_changes_shared_continuation_in_other_contexts():
    model = numerical_model()
    s, a, response, label = torch.randn(4, 3, 4)
    params = tuple(model.long_predictor.parameters()) + tuple(model.mother_from_boundary.parameters())
    before = shared_response_transition(model, s, a, response)
    loss = (before[:1]-label[:1]).square().mean()
    grads = torch.autograd.grad(loss, params)
    assert all(torch.isfinite(g).all() for g in grads)
    # One numerical parameter displacement demonstrates sharing; no optimizer
    # convergence or semantic transfer claim is attached to its chosen size.
    with torch.no_grad():
        for p, grad in zip(params, grads): p.add_(grad, alpha=-1e-4)
    after = shared_response_transition(model, s, a, response)
    assert not torch.equal(before[1:], after[1:])


def test_query_and_actual_support_share_one_transition_residual_without_label_leak(tmp_path):
    from test_joint_relation_update import body
    engine, archive = body(tmp_path, revision=4)
    try:
        configure(engine, 'C2')
        configure_revision_learning(engine, {}, schema=2)
        bank = engine.model.causal_relations
        state = replace(bank.state(0), binding=None, extra=(), evidence_bound=True)
        s, a, response, target = torch.randn(4, 1, engine.model.encoder.in_features)
        facts = (Evidence(s, a, target, Port.DECISION, True,
                          mother=response, fact_id='episode:numerical-interface'),)
        state = replace(state, constraints=facts)
        x, residual = _bound_evidence_design(engine.model, facts, Port.DECISION, True, False,
                                             transition_revision=state.shared_transition_revision)
        zs, za, zm = (engine.model.encoder(v) for v in (s, a, response))
        base = shared_response_transition(engine.model, zs, za, zm)
        torch.testing.assert_close(residual, engine.model.encoder(target)-base)
        d = mechanism(engine.model, state, s, a, kind=Port.DECISION, mother=zm,
                      ridge=engine.relation_ridge, exclude_fact=facts[0].fact_id)
        torch.testing.assert_close(d['base'], base)
        assert len(d['x']) == 0
        different_label = replace(facts[0], outcome=target+3)
        again = mechanism(engine.model, replace(state, constraints=(different_label,)), s, a,
                          kind=Port.DECISION, mother=zm, ridge=engine.relation_ridge,
                          exclude_fact=facts[0].fact_id)
        torch.testing.assert_close(d['mean'], again['mean'], rtol=0, atol=0)
        assert not torch.equal(residual, engine.model.encoder(target)-zm)
    finally:
        archive.close()


def test_new_transition_keeps_old_issued_law_and_next_preview_uses_new_law(tmp_path):
    from test_joint_relation_update import body
    from scripts.ib_local.prospective_decision import preview_bind, preview_bind_batch
    engine, archive = body(tmp_path, revision=4)
    try:
        configure(engine, 'C2')
        old = replace(engine.model.causal_relations.state(0), binding=None,
                      constraints=(), extra=(), evidence_bound=True)
        raw_s, raw_a, raw_m = torch.randn(3, 1, engine.model.encoder.in_features)
        encoded_m = engine.model.encoder(raw_m)
        before = mechanism(engine.model, old, raw_s, raw_a, kind=Port.DECISION, mother=encoded_m)
        config = {}
        configure_revision_learning(engine, config, schema=2)
        after = mechanism(engine.model, old, raw_s, raw_a, kind=Port.DECISION, mother=encoded_m)
        torch.testing.assert_close(before['mean'], after['mean'], rtol=0, atol=0)
        fresh = replace(engine.model.causal_relations.state(0), binding=None,
                        constraints=(), extra=(), evidence_bound=True)
        assert old.shared_transition_revision == 0 and fresh.shared_transition_revision == 1
        fresh_result = mechanism(engine.model, fresh, raw_s, raw_a,
                                 kind=Port.DECISION, mother=encoded_m)
        assert not torch.equal(fresh_result['base'], before['base'])
        with torch.no_grad():
            solo, _ = preview_bind(engine.model, raw_s)
            batch = preview_bind_batch(engine.model, torch.cat((raw_s, raw_a)))
        assert solo.shared_transition_revision == 1
        assert all(st.shared_transition_revision == 1 for st in batch)
        with torch.no_grad():
            old_solo, _ = preview_bind(engine.model, raw_s, overlay=old)
            old_batch = preview_bind_batch(engine.model, torch.cat((raw_s, raw_a)), overlay=old)
        assert old_solo.shared_transition_revision == 0
        assert all(st.shared_transition_revision == 0 for st in old_batch)
        assert config['shared_revision_learning']['schema'] == 2
    finally:
        archive.close()


def test_shared_response_transition_trains_at_actual_later_boundary_inside_same_body(tmp_path):
    from test_joint_relation_update import body
    engine, archive = body(tmp_path, revision=4)
    try:
        configure(engine, 'C2')
        config = {}
        configure_revision_learning(engine, config, schema=2)
        params = [id(p) for group in engine.optimizer.param_groups for p in group['params']]
        pending_seen = False
        for i in range(3):
            engine.autonomous_event_clock = i
            row = engine.step(torch.randn(8, engine.model.encoder.in_features))
            assert row['causal_use']['finite_U']['verified']
            assert engine._program_question_state.shared_transition_revision == 1
            if engine._internal_label is not None:
                pending_seen = True
                assert row['causal_program_samples'] >= 1
        assert pending_seen
        assert params == [id(p) for group in engine.optimizer.param_groups for p in group['params']]
    finally:
        archive.close()
