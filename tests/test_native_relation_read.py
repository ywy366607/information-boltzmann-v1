"""Native-coordinate, budget, derivative and persistence contracts only."""
import copy
from dataclasses import replace

import pytest
import torch

from scripts.ib_local.causal_relation_program import Evidence, Port, compose, imagine, mechanism, log_score
from scripts.ib_local.navigation_causal_program import configure_causal_program
from scripts.ib_local.navigation_joint_cycle import configure_joint_cycle
from scripts.ib_local.relation_read_adoption import adopt
from scripts.ib_local.shared_relation_basis import (
    NativeRelationBasis, SharedRelationBasis, configure_shared_relation_basis)
from test_causal_relation_program import configured
from scripts.ib_local.event_participation import active_expression, carry_expressions, event_participation


def ready():
    engine = configured()
    configure_joint_cycle(engine)
    configure_shared_relation_basis(engine)
    return engine


def test_native_coordinates_keep_a_distinction_silenced_by_the_old_action_projection():
    torch.manual_seed(92)
    old, new = SharedRelationBasis(128).double(), NativeRelationBasis(128).double()
    s = torch.randn(1, 128, dtype=torch.float64)
    # A numerical kernel witness, not a learned task: the 2D old action map
    # annihilates this difference. The diagonal native map must preserve it.
    _, _, vh = torch.linalg.svd(old.action.weight, full_matrices=True)
    a = torch.cat((s, s+vh[-1:]))
    source = s.expand_as(a)
    torch.testing.assert_close(old(source, a)[0], old(source, a)[1], atol=1e-12, rtol=0)
    features = new(source, a)
    assert features.shape == (2, 256)
    assert torch.equal(features[0, 128:], torch.zeros(128, dtype=features.dtype))
    assert (features[1, 128:]-features[0, 128:]).norm() > 0
    torch.testing.assert_close(new(s, s+2*vh[-1:])[:, 128:], 2*features[1:, 128:])
    assert new(source, a, a).shape == (2, 384)


def test_read_override_does_not_change_live_recall_budget_or_eligibility():
    engine = configured()
    memory, enc = engine.model.memory, engine.model.encoder
    before = memory.topk
    eligible = torch.arange(memory.capacity) % 2 == 0
    read = memory.read_encoded(enc(memory.source[:1]), enc, eligible=eligible, topk=6)
    assert read.slots.shape == (1, 6) and memory.topk == before == 4
    assert torch.equal(read.weights[~eligible[read.slots]], torch.zeros_like(read.weights[~eligible[read.slots]]))
    assert memory.read_encoded(enc(memory.source[:1]), enc).slots.shape == (1, 4)


def test_relation_support_and_action_count_are_independent_of_memory_topk():
    engine = configured()
    del engine.model.causal_relations
    configure_causal_program(engine, evidence_budget=6, capacity=11)
    configure_joint_cycle(engine, proposal_budget=7)
    memory = engine.model.memory
    state = engine.model.causal_relations.bind(engine.model, memory.source[:1])
    assert len(state.slots) == 6 and engine.model.causal_relations.capacity == 11
    assert memory.topk == 4 and engine.joint_proposal_budget == 7
    assert state.valid.all()


def test_adoption_preserves_learned_noise_optimizer_evidence_rng_and_support():
    engine = ready()
    model = engine.model
    bank, old = model.causal_relations, model.relation_basis
    state = bank.bind(model, model.memory.source[:1])
    old_slots = bank.slots.clone()
    directions, observation = bank.directions.clone(), bank.observation_directions.clone()
    noise = old.log_noise
    engine.optimizer.state[noise] = dict(step=torch.tensor(3.),
        exp_avg=torch.ones_like(noise), exp_avg_sq=torch.ones_like(noise)*2)
    moments = copy.deepcopy(engine.optimizer.state[noise])
    rng = torch.get_rng_state().clone()
    config = {}
    result = adopt(engine, config, dict(schema=2, kind='native_diagonal',
        evidence_budget=6, relation_capacity=11, proposal_budget=7, binding_budget=9, successor_budget=6))
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.relation_basis.log_noise is noise
    for k,v in moments.items():
        torch.testing.assert_close(engine.optimizer.state[noise][k], v, atol=0, rtol=0)
    assert torch.equal(bank.slots[:len(old_slots), :old_slots.shape[1]], old_slots)
    assert not bank.valid[:, 4:].any()
    torch.testing.assert_close(bank.directions, directions, atol=0, rtol=0)
    torch.testing.assert_close(bank.observation_directions[:, :4], observation[:, :4], atol=0, rtol=0)
    torch.testing.assert_close(bank.observation_directions[:, -2:], observation[:, -2:], atol=0, rtol=0)
    assert bank.identity[state.index] == state.identity
    ids = [id(p) for g in engine.optimizer.param_groups for p in g['params']]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    assert result['memory_topk'] == 4 and config['causal_program']['evidence_budget'] == 6
    assert engine.binding_proposal_budget == 9 and engine.successor_sample_budget == 6


def test_pending_real_action_blocks_adoption_without_mutation():
    engine = ready()
    old = engine.model.relation_basis
    carry_expressions(event_participation(engine), [dict(action_id='real:7')])
    with pytest.raises(ValueError, match='finish issued actions'):
        adopt(engine, {}, dict(schema=2, kind='native_diagonal'))
    assert engine.model.relation_basis is old
    assert active_expression(engine) == dict(action_id='real:7')


def test_one_native_geometry_is_used_by_prediction_imagination_and_real_revision():
    engine = ready()
    adopt(engine, {}, dict(schema=2, kind='native_diagonal'))
    model, memory = engine.model, engine.model.memory
    s, a = memory.source[:1].clone(), memory.action[:2].clone()
    state = model.causal_relations.bind(model, s)
    rng = torch.get_rng_state().clone()
    with torch.no_grad():
        prediction = imagine(model, state, s.expand_as(a), a, ridge=.1,
                             reward_valid=torch.ones(memory.capacity, dtype=torch.bool))
    assert torch.equal(rng, torch.get_rng_state())
    assert prediction['hypotheses'].shape == (2, 2, model.encoder.out_features)
    assert torch.isfinite(prediction['hypotheses']).all()
    factual = Evidence(s, a[:1], memory.mother_next[:1], Port.MOTHER, True,
                      fact_id='episode:new')
    shadow = replace(factual, observed=False)
    from scripts.ib_local.causal_relation_program import revise
    real = mechanism(model, revise(state, factual), s, a[:1])
    imagined = mechanism(model, revise(state, shadow), s, a[:1])
    torch.testing.assert_close(real['mean'], imagined['mean'])
    assert real['basis_schema'] == 2 and real['x'].shape[1] == 2*model.encoder.out_features
    path = compose(model, state, s, a[:1], ridge=.1,
                   reward_valid=torch.ones(memory.capacity, dtype=torch.bool))
    target = model.encoder(memory.internal_next[:1])
    loss = sum(-log_score(path[name], target).mean() for name in ('mother', 'decision', 'direct_decision'))
    loss.backward()
    for name, p in model.relation_basis.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, name
    assert model.encoder.weight.grad.norm() > 0


def test_schema_two_restore_reconstructs_the_same_module_and_optimizer_order():
    engine = ready()
    config = {}
    adopt(engine, config, dict(schema=2, kind='native_diagonal'))
    loss = engine.model.relation_basis.log_relevance.sum()
    loss.backward()
    engine.optimizer.step()
    other = configured()
    configure_joint_cycle(other)
    configure_shared_relation_basis(other, schema=config['shared_relation_basis']['schema'])
    other.model.load_state_dict(copy.deepcopy(engine.model.state_dict()))
    other.optimizer.load_state_dict(copy.deepcopy(engine.optimizer.state_dict()))
    s = engine.model.encoder(engine.model.memory.source[:2])
    a = engine.model.encoder(engine.model.memory.action[:2])
    torch.testing.assert_close(other.model.relation_basis(s,a), engine.model.relation_basis(s,a), rtol=0, atol=0)
    assert [len(g['params']) for g in other.optimizer.param_groups] == [len(g['params']) for g in engine.optimizer.param_groups]
    assert len(other.optimizer.state) == len(engine.optimizer.state)


def test_normal_component_loader_accepts_independent_resources_and_native_schema():
    import numpy as np
    from types import SimpleNamespace
    from test_native_navigation_body import spec
    from scripts.ib_local.native_navigation_body import component_config, construct_engine
    from scripts.ib_local.run_causal_water_reply import configure_components
    body = spec()
    body.update(memory_topk=3, relation_evidence_budget=6, relation_capacity=11, proposal_budget=7,
                binding_budget=9, successor_budget=6)
    config = component_config(body, {})
    config['shared_relation_basis'] = dict(schema=2, kind='native_diagonal')
    engine = construct_engine(config, SimpleNamespace(data=np.zeros(1, dtype=np.uint8)))
    configure_components(engine, config)
    assert isinstance(engine.model.relation_basis, NativeRelationBasis)
    assert engine.model.memory.topk == 3 and engine.joint_proposal_budget == 7
    assert engine.model.causal_relations.evidence_budget == 6
    assert engine.model.causal_relations.capacity == 11
    assert engine.binding_proposal_budget == 9 and engine.successor_sample_budget == 6


def test_single_expression_does_not_reduce_future_uncertainty_to_one_sample(monkeypatch):
    from scripts.ib_local import prospective_decision, successor_distribution
    engine = configured()
    configure_joint_cycle(engine, proposal_budget=1, successor_budget=6)
    engine.epistemic_value_schema = 4
    monkeypatch.setattr(prospective_decision, 'value',
                        lambda engine, state, source, action, mother, latent, momentum: latent.sum(-1))
    raw = engine.model.memory.source[:1]
    z = engine.model.encoder(raw)
    distribution = dict(mean=z, scale2=torch.ones_like(z), df=6.)
    successor_distribution.value(engine, None, raw, raw, z, distribution, torch.zeros_like(raw))
    assert engine.joint_proposal_budget == 1
    assert engine.successor_distribution_last['branches'] == 6
    assert engine.successor_distribution_last['budget'] == 6
    configure_joint_cycle(engine, proposal_budget=3)
    assert engine.successor_sample_budget == 6 and engine.binding_proposal_budget == 4


def test_canonical_cold_facts_and_batched_payment_use_the_same_native_geometry():
    from scripts.ib_local import epistemic_value_reference as ev
    engine = ready()
    adopt(engine, {}, dict(schema=2, kind='native_diagonal'))
    model, memory = engine.model, engine.model.memory
    model.joint_relation_update_revision = 4
    facts = tuple(Evidence(memory.source[i:i+1], memory.action[i:i+1], memory.mother_next[i:i+1],
                          Port.MOTHER, True, slot=-1, fact_id=f'episode:{i}') for i in range(3))
    state = model.causal_relations.bind(model, memory.source[:1])
    state = replace(state, constraints=facts, evidence_bound=True)
    context = ev.from_body(engine, state, facts)
    actual = ev.batched_scores(model, context, ridge=engine.relation_ridge)
    expected = ev.scores(model, context, ridge=engine.relation_ridge)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    for fact in facts:
        raw = mechanism(model, state, fact.source, fact.action, ridge=engine.relation_ridge,
                        exclude_fact=fact.fact_id)
        encoded = ev.response(model, context, model.encoder(fact.source), model.encoder(fact.action),
                              ridge=engine.relation_ridge, exclude=fact.fact_id)
        torch.testing.assert_close(raw['mean'], encoded['mean'])
        assert len(raw['x']) == 2
