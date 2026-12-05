import copy
from types import SimpleNamespace

import torch
from torch import nn

from scripts.ib_local.boundary_intervention import configure, finish, fit, fit_recipient, issue, observe, transfer
from scripts.ib_local.navigation_internal_rollout import composed_boundary_prediction


def body():
    predictor = nn.Sequential(nn.Linear(6, 5), nn.SiLU(), nn.Linear(5, 3)).double()
    model = nn.Module()
    model.long_predictor = predictor
    return SimpleNamespace(model=model, internal_schema=1, optimizer=torch.optim.AdamW(model.parameters()))


def test_fork_preserves_neutral_prediction_and_its_action_derivative():
    engine = body()
    original = copy.deepcopy(engine.model.long_predictor)
    config = {}
    ids = list(map(id, engine.model.parameters()))
    configure(engine, config, adopt=True)
    adopted = engine.model.long_predictor
    assert list(map(id, engine.model.parameters())) == ids
    context = torch.tensor([0.4, -0.1, 0.7], dtype=torch.double)

    def at_action(model):
        return lambda action: model(torch.cat((context, action)))

    torch.testing.assert_close(at_action(original)(context), at_action(adopted)(context))
    torch.testing.assert_close(
        torch.func.jacrev(at_action(original))(context),
        torch.func.jacrev(at_action(adopted))(context),
    )
    restored = body()
    restored.model.load_state_dict(engine.model.state_dict())
    configure(restored, config)
    torch.testing.assert_close(at_action(restored.model.long_predictor)(context), at_action(adopted)(context))
    restored.model.long_predictor.load_state_dict(original.state_dict())
    configure(restored, {})
    assert type(restored.model.long_predictor) is nn.Sequential
    torch.testing.assert_close(at_action(restored.model.long_predictor)(context), at_action(original)(context))


def test_effect_update_changes_an_unseen_action_through_the_native_predictor():
    engine = body()
    configure(engine, {}, adopt=True)
    head = engine.model.long_predictor
    source = torch.tensor([0.4, -0.1, 0.7], dtype=torch.double)
    direction = torch.tensor([0.2, -0.4, 0.9], dtype=torch.double)
    p = source.new_tensor([0.7, 0.3])
    actions = torch.stack((source, source + direction))
    with torch.no_grad():
        baseline, before = head.parts(source, actions)
        forecasts = baseline + before
        outcome = forecasts[1] + before[1]
        # Center the observed residual in expectation. Only one of these
        # targets is seen at each factual draw.
        targets = torch.stack((forecasts[0] - p[1] / p[0] * before[1], outcome))
        unseen = torch.cat((source, source + 2 * direction))
        unseen_before = head(unseen).clone()
    record = dict(source=source, actions=actions, probabilities=p)
    expected = sum(p[i] * fit(head, nn.Identity(), dict(record, selected=i, endpoint=targets[i]))[0]
                   for i in range(2))
    expected.backward()
    torch.testing.assert_close(head[0].weight.grad[:, :3], torch.zeros_like(head[0].weight.grad[:, :3]))
    assert head[0].weight.grad[:, 3:].norm() > 0
    with torch.no_grad():
        head[0].weight.add_(head[0].weight.grad, alpha=-0.1)
        unseen_improvement = head(unseen) - unseen_before
        assert unseen_improvement @ before[1] > 0
        torch.testing.assert_close(head(torch.cat((source, source))), baseline)


def test_issue_uses_actual_randomized_choice_and_observes_once():
    engine = body()
    configure(engine, {}, adopt=True)
    engine._internal_action = torch.eye(3)
    engine._internal_source = torch.zeros(3)
    engine._pending_record = dict(choice=1, choice_logits=[0., 1., -1e4], randomized_actor=False)
    issue(engine)
    assert not hasattr(engine, 'boundary_intervention_pending')
    engine._pending_record['randomized_actor'] = True
    issue(engine)
    engine._internal_action.fill_(9.)
    endpoint = torch.tensor([1., 0., -1.])
    observe(engine, endpoint)
    observe(engine, endpoint + 1)
    received = engine.boundary_intervention_observed
    torch.testing.assert_close(received['endpoint'], endpoint)
    torch.testing.assert_close(received['actions'], torch.eye(3))
    torch.testing.assert_close(received['probabilities'], torch.tensor([0., 1., -1e4]).softmax(0))


def test_proposal_assignment_corrects_for_the_separate_speech_lottery():
    engine = body()
    configure(engine, {}, adopt=True)
    engine._internal_action = torch.eye(3)
    engine._internal_source = torch.zeros(3)
    p = torch.tensor([.2, .3, .5])
    actions = torch.eye(3).roll(1, dims=0)
    draft = dict(actions=actions, probabilities=p, selected=2)
    engine._pending_record = dict(choice=0, choice_logits=[0., 1., -1e4], randomized_actor=True)
    engine._boundary_proposal_slate = draft
    issue(engine)
    assert not hasattr(engine, 'boundary_intervention_pending')
    engine._pending_record['choice'] = 1
    engine._boundary_proposal_slate = draft
    issue(engine)
    receipt = engine.boundary_intervention_pending
    torch.testing.assert_close(receipt['actions'], actions)
    torch.testing.assert_close(receipt['probabilities'], p)
    assert receipt['selected'] == 2 and receipt['assignment'] == 'proposal'
    propensity = torch.tensor(engine._pending_record['choice_logits']).softmax(0)[1]
    torch.testing.assert_close(propensity * receipt['weighting'], torch.tensor(1.))


def scalar_body():
    head = nn.Sequential(nn.Linear(2, 1), nn.SiLU(), nn.Linear(1, 1)).double()
    model = nn.Module()
    model.encoder = nn.Identity()
    model.long_predictor = head
    engine = SimpleNamespace(model=model, internal_schema=1, optimizer=torch.optim.AdamW(model.parameters()))
    with torch.no_grad():
        head[0].weight.copy_(torch.tensor([[.5, .3]]))
        head[0].bias.fill_(-.4)
        head[2].weight.fill_(1.)
        head[2].bias.zero_()
    return engine


def test_transfer_equals_the_shared_factor_edit_and_bounds_its_size():
    engine = scalar_body()
    configure(engine, {}, share=True)
    head = engine.model.long_predictor
    z0, z1, x0, x1, error = (torch.tensor([n], dtype=torch.double)
                              for n in (-.5, .8, .7, -.6, 1.2))
    before = head(torch.cat((z1, z1 + x1)))
    transported = transfer(head, (z0, x0), (z1, x1), error)
    with torch.no_grad():
        _, c0 = head.context_features(z0)
        _, c1 = head.context_features(z1)
        effective0, effective1 = head[-1].weight * c0, head[-1].weight * c1
        damping = 2 / ((x0.square().sum() + x1.square().sum())
                       * (effective0.square().sum() + effective1.square().sum()))
        head[0].weight[:, 1:].add_(damping * (effective0.T @ error)[:, None] * x0)
        after = head(torch.cat((z1, z1 + x1)))
    torch.testing.assert_close(after - before, transported)
    assert transported.abs() <= .5 * error.abs()


def test_factual_transfer_updates_the_gate_and_uses_it_in_composition():
    engine = scalar_body()
    config = {}
    configure(engine, config, share=True)
    head = engine.model.long_predictor
    z0, z1, end = (torch.tensor([n], dtype=torch.double) for n in (-.5, .5, 1.))
    p = torch.tensor([.5, .5], dtype=torch.double)
    old = dict(source=z0, actions=torch.stack((z0, z0 + 1)), selected=1, probabilities=p,
               endpoint=end, assignment='proposal')
    current = dict(source=z1, actions=torch.stack((z1, z1 + 1)), selected=1, probabilities=p,
                   endpoint=-end, assignment='proposal')
    engine.boundary_intervention_observed = old
    finish(engine, {'boundary_intervention_samples': 1})
    donor = engine.boundary_intervention_history['proposal']

    def difference():
        loss, report = fit(head, engine.model.encoder, current, donor=donor)
        ordinary, _ = fit(head, engine.model.encoder, current)
        return loss - ordinary, report

    extra, report = difference()
    assert report['boundary_intervention_transfer_loss'] > 0
    extra.backward()
    gate_grad = head[0].weight.grad
    assert gate_grad[:, :1].abs().sum() > 0
    assert gate_grad[:, 1:].abs().max() < 1e-14
    torch.testing.assert_close(head[-1].weight.grad, torch.zeros_like(head[-1].weight.grad))
    prefix = ((z0, z0 + .3, z1),)
    before = composed_boundary_prediction(engine.model, z1, z1 + .4, prefix)
    with torch.no_grad():
        head[0].weight.add_(gate_grad, alpha=-.05)
        assert difference()[0] < extra
        after = composed_boundary_prediction(engine.model, z1, z1 + .4, prefix)
        assert not torch.equal(before, after)
    assert config['boundary_intervention'] == {'schema': 2}


def test_zero_contrast_keeps_cross_context_gradient_finite():
    engine = scalar_body()
    configure(engine, {}, share=True)
    head = engine.model.long_predictor
    zero = torch.zeros(1, dtype=torch.double)
    change = transfer(head, (zero, zero), (zero + 1, zero), zero + 1)
    change.sum().backward()
    assert not change.any()
    assert head[0].weight.grad.isfinite().all()


def test_factual_recipient_response_changes_native_effect_in_a_different_context():
    engine = scalar_body()
    model = engine.model
    model.mother_from_boundary = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.mother_from_boundary.weight.fill_(.1)
    config = {}
    ids = list(map(id, model.parameters()))
    configure(engine, config, recipients=True)
    assert config == {'boundary_intervention': {'schema': 3}}
    assert list(map(id, model.parameters())) == ids
    configure(engine, config, share=True)  # An old CLI switch cannot downgrade a restored body.
    assert model.long_predictor.learn_recipients
    head = model.long_predictor
    t = lambda x: torch.tensor([x], dtype=torch.double)
    donor = dict(source=t(-.5), action=t(.5), neutral=t(-.5), endpoint=t(2.), event_id='event:1')
    later = dict(source=t(.75), action=t(1.75), neutral=t(.75), endpoint=t(-1.), event_id='event:2')
    native_loss, diag = fit_recipient(model, donor)
    assert diag['recipient_prediction_event'] == 'event:1'
    neutral_loss, _ = fit_recipient(model, dict(donor, action=donor['neutral']))
    neutral_grad, = torch.autograd.grad(neutral_loss, head[0].weight)
    torch.testing.assert_close(neutral_grad[:, 1:], torch.zeros_like(neutral_grad[:, 1:]))
    shared, diag = fit_recipient(model, later, donor=donor)
    assert 'recipient_prediction_transfer_loss' in diag
    ordinary, _ = fit_recipient(model, later)
    gate, = torch.autograd.grad(shared - ordinary, head[0].weight)
    assert gate[:, :1].abs().sum() > 0
    torch.testing.assert_close(gate[:, 1:], torch.zeros_like(gate[:, 1:]))
    native_loss.backward()
    assert head[0].weight.grad[:, 1:].abs().sum() > 0
    with torch.no_grad():
        def margin():
            z = later['source']
            return head(torch.cat((z, later['action']))) - head(torch.cat((z, later['neutral'])))
        previous = margin()
        head[0].weight[:, 1:].add_(head[0].weight.grad[:, 1:], alpha=-.05)
        assert not torch.equal(previous, margin())
