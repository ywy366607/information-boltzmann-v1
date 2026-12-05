"""Policy-centered action effects in the native successor operator."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BoundaryIntervention(nn.Sequential):
    """Keep the long predictor's parameter keys and make action transport affine."""

    def context_features(self, source):
        first = self[0]
        context = first.weight[:, :source.shape[-1]]
        h = F.linear(source, context, first.bias)
        # The migration preserves the old transition's derivative at action=source.
        prob = h.sigmoid()
        tangent = prob * (1 + h * (1 - prob))
        return h, tangent

    def parts(self, source, action, *, fit_effect=False):
        first, _, output = self
        effect = first.weight[:, source.shape[-1]:]
        h, tangent = self.context_features(source)
        baseline = output(F.silu(h))
        if fit_effect:
            transported = F.linear(action - source, effect)
            difference = F.linear(tangent.detach() * transported, output.weight.detach())
        else:
            transported = F.linear(action - source, effect.detach())
            difference = F.linear(tangent * transported, output.weight)
        return baseline, difference

    def forward(self, joint):
        baseline, difference = self.parts(*joint.chunk(2, dim=-1))
        return baseline + difference


def configure(engine, config, *, adopt=False, share=False, recipients=False):
    """Restore saved semantics, or explicitly fork from the old parameterization."""
    saved = config.get('boundary_intervention')
    if saved is None and not (adopt or share or recipients):
        if enabled(engine):
            engine.model.long_predictor.__class__ = nn.Sequential
        return
    if saved is not None and saved not in ({'schema': 1}, {'schema': 2}, {'schema': 3}):
        raise ValueError('unknown boundary intervention configuration')
    predictor = engine.model.long_predictor
    if not getattr(engine, 'internal_schema', None):
        raise ValueError('boundary intervention needs the native next-boundary head')
    first, activation, output = predictor
    if (not isinstance(activation, nn.SiLU) or first.in_features != 2 * output.out_features
            or first.out_features != output.in_features):
        raise ValueError('boundary intervention requires the inherited transition geometry')
    if saved is None and not isinstance(predictor, BoundaryIntervention):
        with torch.no_grad():
            context, effect = first.weight.chunk(2, dim=1)
            context.add_(effect)
        # A diagonal moment cannot be carried exactly through U <- U + V.
        engine.optimizer.state.pop(first.weight, None)
    schema = max((saved or {}).get('schema', 1), 3 if recipients else 2 if share else 1)
    config['boundary_intervention'] = {'schema': schema}
    predictor.__class__ = BoundaryIntervention
    predictor.share_effects = schema >= 2
    predictor.learn_recipients = schema >= 3


def enabled(engine):
    return isinstance(getattr(engine.model, 'long_predictor', None), BoundaryIntervention)


def recipient_learning(engine):
    return enabled(engine) and getattr(engine.model.long_predictor, 'learn_recipients', False)


def issue(engine):
    """The lottery was drawn after drafting, with the intended recipients fixed."""
    from scripts.ib_local.language_navigation_kanli_v4 import GENERATE

    record = engine._pending_record
    draft = vars(engine).pop('_boundary_proposal_slate', None)
    if not record.get('randomized_actor'):
        return
    actions = engine._internal_action
    probabilities = actions.new_tensor(record['choice_logits']).float().softmax(dim=0)
    selected, weighting, assignment = record['choice'], 1., 'actor'
    if draft is not None:
        # A sampled slate item only becomes evidence about sending that item
        # if the second lottery sends it. Correct for that second lottery.
        if selected != GENERATE:
            return
        weighting = 1. / float(probabilities[GENERATE])
        actions = draft['actions']
        probabilities = draft['probabilities']
        selected, assignment = draft['selected'], 'proposal'
    if int((probabilities > 0).sum()) < 2:
        return
    engine.boundary_intervention_pending = dict(
        source=engine._internal_source.detach().clone(), actions=actions.detach().clone(),
        probabilities=probabilities.detach().clone(), selected=selected,
        weighting=weighting, assignment=assignment,
    )


def observe(engine, endpoint):
    """One observation per assignment, including an empty receive."""
    pending = vars(engine).pop('boundary_intervention_pending', None)
    if pending is not None:
        pending['endpoint'] = endpoint.detach().reshape(-1).clone()
        engine.boundary_intervention_observed = pending


def loss(engine):
    """Fit the policy mean and the centered effect with disjoint credit."""
    observed = getattr(engine, 'boundary_intervention_observed', None)
    predictor, encode = engine.model.long_predictor, engine.model.encoder
    history = getattr(engine, 'boundary_intervention_history', {})
    total, report = (fit(predictor, encode, observed, donor=history.get(observed.get('assignment', 'actor')))
                     if observed is not None else (predictor[0].weight.new_zeros(()), {}))
    recipients = getattr(engine, '_boundary_recipient_observed', ())
    if recipients:
        learned = [fit_recipient(engine.model, recipient, donor=history.get('recipient'))
                   for recipient in recipients]
        total = total + torch.stack([cost for cost, _ in learned]).mean()
        report.update(learned[0][1], recipient_prediction_samples=len(recipients),
                      recipient_prediction_events=[recipient['event_id'] for recipient in recipients])
    return total, report


def _coordinates(encode, observed):
    # Only the native predictor learns from this loss. The ordinary body
    # objectives still learn the coordinates. No target is generated for an
    # alternative action.
    source = encode(observed['source']).detach()
    actions = encode(observed['actions']).detach()
    endpoint = encode(observed['endpoint']).detach()
    p = observed['probabilities'].to(actions)
    contrast = actions[observed['selected']] - p @ actions
    return source, actions, endpoint, p, contrast


def _contrast_residual(predictor, source, endpoint, action):
    with torch.no_grad():
        return endpoint - predictor(torch.cat((source, action)))


def transfer(predictor, earlier, current, earlier_error):
    """Pull one factual effect update through another context's action map.

    The implicit update acts on the existing shared action factor V. Its
    residual is frozen. Differentiating the resulting change on the current
    consequence teaches only which context gates should share that update.
    """
    earlier_source, earlier_action = earlier
    current_source, current_action = current
    _, c0 = predictor.context_features(earlier_source)
    _, c1 = predictor.context_features(current_source)
    readout = predictor[-1].weight.detach()
    column_energy = readout.square().sum(dim=0)
    action_energy = earlier_action.square().sum() + current_action.square().sum()
    gate_energy = column_energy @ (c0.square() + c1.square())
    # Symmetric damping bounds the transported change by half the donor
    # residual norm, even when either action contrast is close to zero.
    scale = 2 * (earlier_action @ current_action) / (action_energy * gate_energy).clamp_min(
        torch.finfo(readout.dtype).eps ** 2
    )
    return F.linear(c1 * c0 * F.linear(earlier_error, readout.T), readout) * scale


def fit(predictor, encode, observed, *, donor=None):
    source, actions, endpoint, p, contrast = _coordinates(encode, observed)
    baseline, differences = predictor.parts(source, actions, fit_effect=True)
    mean_effect = p @ differences
    mean_prediction = baseline + mean_effect.detach()
    innovation = endpoint - mean_prediction.detach()
    centered_effect = differences[observed['selected']] - mean_effect
    mean_loss = F.mse_loss(mean_prediction, endpoint)
    effect_loss = F.mse_loss(centered_effect, innovation)
    total = mean_loss + effect_loss
    report = dict(
        boundary_intervention_samples=1, boundary_intervention_mean_loss=float(mean_loss.detach()),
        boundary_intervention_effect_loss=float(effect_loss.detach()),
        boundary_intervention_effect_rms=float(centered_effect.detach().square().mean().sqrt()),
        boundary_intervention_assignment=observed.get('assignment', 'actor'),
    )
    if (getattr(predictor, 'share_effects', False) and donor is not None
            and not torch.equal(donor['source'], observed['source'])):
        old_source, old_actions, old_target, _, old_contrast = _coordinates(encode, donor)
        old_error = _contrast_residual(predictor, old_source, old_target, old_actions[donor['selected']])
        change = transfer(predictor, (old_source, old_contrast), (source, contrast), old_error)
        # Difference of held-out squared errors; the current residual is
        # observed before the update and stays fixed while routing learns.
        transfer_loss = (change.square() - 2 * (innovation - centered_effect).detach() * change).mean()
        total = total + transfer_loss
        report['boundary_intervention_transfer_loss'] = float(transfer_loss.detach())
        report['boundary_intervention_transfer_rms'] = float(change.detach().square().mean().sqrt())
    return observed.get('weighting', 1.) * total, report


def fit_recipient(model, observed, *, donor=None):
    """Fit the issued set to its actual response in the original native space."""
    predictor, encode = model.long_predictor, model.encoder

    def coordinates(receipt):
        return tuple(encode(receipt[k]).detach().reshape(-1)
                     for k in ('source', 'action', 'neutral', 'endpoint'))

    source, action, neutral, endpoint = coordinates(observed)
    # The two terms sum to the original forward at action. The address-effect
    # columns receive only the displacement introduced by the issued set.
    baseline, neutral_effect = predictor.parts(source, neutral)
    _, effect = predictor.parts(source, source + (action - neutral), fit_effect=True)
    boundary = baseline + neutral_effect + effect
    response = boundary + model.mother_from_boundary(boundary)
    residual = endpoint - response
    loss = residual.square().mean()
    report = dict(recipient_prediction_samples=1, recipient_prediction_mse=float(loss.detach()),
                  recipient_prediction_event=observed['event_id'])
    if donor is not None and not torch.equal(donor['source'], observed['source']):
        old_source, old_action, old_neutral, old_endpoint = coordinates(donor)
        with torch.no_grad():
            old_boundary = predictor(torch.cat((old_source, old_action)))
            old_error = old_endpoint - old_boundary - model.mother_from_boundary(old_boundary)
        shift = transfer(predictor, (old_source, old_action - old_neutral),
                         (source, action - neutral), old_error)
        # The router shares a displacement only when it predicts the later,
        # actually received response better, including the native response map.
        response_shift = shift + F.linear(shift, model.mother_from_boundary.weight.detach())
        sharing_loss = (response_shift.square() - 2 * residual.detach() * response_shift).mean()
        loss = loss + sharing_loss
        report['recipient_prediction_transfer_loss'] = float(sharing_loss.detach())
    return loss, report


def finish(engine, row):
    recipients = vars(engine).pop('_boundary_recipient_observed', ())
    if recipients and row.get('recipient_prediction_samples'):
        vars(engine).setdefault('boundary_intervention_history', {})['recipient'] = recipients[-1]
    if row.get('boundary_intervention_samples'):
        observed = vars(engine).pop('boundary_intervention_observed', None)
        if observed is not None and getattr(engine.model.long_predictor, 'share_effects', False):
            history = vars(engine).setdefault('boundary_intervention_history', {})
            history[observed.get('assignment', 'actor')] = observed
