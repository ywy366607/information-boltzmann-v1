"""Factor the credit of one actually read reply over the issued expression."""
from __future__ import annotations

import re

import torch

from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer
from scripts.ib_local.event_participation import event_participation


def enabled(engine):
    return getattr(engine, 'learn_expression_feedback', False)


def capture(words, context, probabilities, states, decoder_inputs, scale, *,
            pre_hiddens=(), concern_scope=None):
    # A position is a byte offset in the words that were actually emitted.
    # Whitespace belongs to the preceding word; retain the carried empty prefix.
    ends = [m.end() for m in re.finditer(rb'\S+\s*', words)]
    ends = ends or [len(words)]
    receipt = dict(ends=ends, context=context.detach().cpu(), scale=scale,
                   policy=torch.stack(probabilities).detach().cpu(),
                   prefixes=torch.stack([states[i] for i in (0, *ends)]).detach().cpu(),
                   progress={})
    if len(decoder_inputs) == len(words):
        receipt['decoder_inputs'] = torch.stack(decoder_inputs).detach().cpu()
    if len(pre_hiddens) == len(words):
        receipt['pre_hiddens'] = torch.stack(pre_hiddens).detach().cpu()
    if concern_scope is not None:
        receipt['concern_scope'] = str(concern_scope)
    return receipt


def _concern_scope_for_engine(engine):
    q_state = getattr(engine, '_program_question_state', None)
    if q_state is not None:
        scope_info = getattr(q_state, 'scope', None) or {}
        fam_id = scope_info.get('family')
        if fam_id is not None:
            return f'fam:{int(fam_id)}'
        return f'rel:{int(q_state.identity)}'
    receipt = getattr(engine, '_shared_question_receipt', None) or {}
    if receipt.get('identity') is not None:
        return f'unk:{receipt["identity"]}'
    return 'default'


def take_issued(engine, record, words):
    from scripts.ib_local.variable_expression import issued_proposal

    selected = issued_proposal(engine, record)
    receipt = None
    for proposal in getattr(engine, '_joint_proposals', ()):
        packet = (proposal.get('handover') or {}).pop('expression_feedback', None)
        if proposal is selected and proposal['words'] == words:
            receipt = packet
    if receipt is not None and not receipt.get('concern_scope'):
        receipt['concern_scope'] = _concern_scope_for_engine(engine)
    return receipt


@torch.no_grad()
def prepare(engine, pending, batch):
    """Read only pre-learning quantities here, with the recipient now known."""
    if not enabled(engine):
        return {}
    by_action = {p['action_id']: p for p in pending if 'expression_feedback' in p}
    model = engine.model
    result = {}
    projection = None
    for span in batch.spans:
        if span.exposure_kind != 'first_exposure' or len(span.reply_to_action_ids) != 1:
            continue
        # A returned search result or a tool's error can be learnable text
        # without being evidence for successful linguistic expression.
        if span.causal_link_kind != 'reply':
            continue
        item = by_action.get(span.reply_to_action_ids[0])
        if item is None:
            continue
        if item.get('source') is None:
            continue
        result[span.event_id] = dict(span=span, item=item)
        store = engine.world.event_world_v21.store
        if store.cursors[('mengli', span.event_id)] != len(store.events[span.event_id].payload_bytes):
            continue
        action = store.actions.get(item['action_id'])
        if action is None or span.producer_id not in action.intended_recipients:
            continue
        address = action.intended_recipients.index(span.producer_id)
        key = item['recipient_keys'][address:address+1]
        prefixes = item['expression_feedback']['prefixes'].to(model.encoder.weight)
        conditioned = model.gaze_pointer.recipient_action(prefixes, key, item.get('reference_key'))
        source = model.encoder(item['source'].reshape(1, -1)).expand(len(prefixes), -1)
        boundary = model.long_predictor(torch.cat((source, model.encoder(conditioned)), dim=-1))
        result[span.event_id]['forecast'] = boundary + model.mother_from_boundary(boundary)
        if projection is None:
            projection = model.encoder.weight.detach().clone()
        result[span.event_id]['target_projection'] = projection
    return result


@torch.no_grad()
def record_endpoint(prepared, event_id, endpoint):
    detail = prepared.get(event_id)
    if detail is not None and 'forecast' in detail:
        weight = detail['target_projection']
        detail['target'] = torch.nn.functional.linear(endpoint.reshape(1, -1).to(weight), weight)


def localized_score(policy, words, ends, forecast, target):
    """An attribution surrogate on actual bytes, using unexecuted prefixes as predictions."""
    error = (forecast - target).square().mean(-1)
    improvement = (error[:-1] - error[1:]).clamp_min(0)
    mass = improvement.sum()
    weights = torch.where(mass > 0, improvement / mass.clamp_min(torch.finfo(mass.dtype).tiny),
                          torch.full_like(improvement, 1 / len(ends)))
    residual = -policy.clone()
    chosen = torch.as_tensor(list(words), dtype=torch.long, device=policy.device)
    residual.scatter_add_(1, chosen[:, None], torch.ones_like(residual[:, :1]))
    starts = (0, *ends[:-1])
    for start, end, mass in zip(starts, ends, weights, strict=True):
        residual[start:end].mul_(mass.to(residual) / (end-start))
    return residual, weights


def _hidden_pullback_direction(score, q_vec, w_hidden, w_dec, trace):
    """Pull byte-level policy score back into latent `question_to_hidden.weight`."""
    grad_h = score.to(w_dec) @ w_dec.detach()  # [L, d]
    gain_q, _ = (w_hidden.detach() @ q_vec.to(w_hidden)).chunk(2, -1)
    sech2 = 1.0 - gain_q.tanh().square()
    if 'pre_hiddens' in trace:
        h_ref = trace['pre_hiddens'].to(w_hidden)
    elif 'decoder_inputs' in trace:
        h_ref = trace['decoder_inputs'].to(w_hidden)
    else:
        # Legacy fallback without per-position h: anchor shift + word-mean prefixes.
        d_shift = grad_h.sum(0)
        d_gain = torch.zeros_like(d_shift)
        return torch.outer(torch.cat((d_gain, d_shift), 0), q_vec.to(w_hidden))
    rms = h_ref.square().mean(-1, keepdim=True).add(1e-6).rsqrt()
    d_shift = grad_h.sum(0)
    d_gain = (grad_h.to(w_hidden) * h_ref * rms).sum(0) * sech2.to(w_hidden)
    return torch.outer(torch.cat((d_gain, d_shift), 0), q_vec.to(w_hidden))


def _wiener_gate_telemetry(optimizer, parameter):
    state = optimizer.state.get(parameter, {}) if hasattr(optimizer, 'state') else {}
    gate = state.get('budget_gate')
    if gate is None or not torch.is_tensor(gate):
        return None
    flat = gate.detach().float().reshape(-1)
    return dict(
        mean=float(flat.mean().item()),
        max=float(flat.max().item()),
        nonzero_tiles=int(torch.count_nonzero(flat > 0).item()),
        total_tiles=int(flat.numel()),
    )


def learn(engine, prepared, readings):
    """A complete fresh reply can teach its message after the ordinary TD is paid."""
    if not prepared:
        return [], 0
    store = engine.world.event_world_v21.store
    model = engine.model
    weight = model.question_to_logits.weight
    q_hidden = getattr(model, 'question_to_hidden', None)
    base_owner = getattr(model, 'body', model)
    decoder = getattr(getattr(base_owner, 'base', None), 'decoder', None)
    use_latent_coherence = q_hidden is not None
    precision_scale = (float(engine.precision()) if use_latent_coherence and callable(getattr(engine, 'precision', None))
                       else 1.0)

    updates = []
    deferred = []
    gradient = torch.zeros_like(weight)
    hidden_gradient = torch.zeros_like(q_hidden.weight) if use_latent_coherence else None
    decoder_gradient = None

    for event_id, detail in prepared.items():
        item = detail['item']
        key = (event_id, item['action_id'], 'expression_feedback', 1)
        capture_key = (event_id, item['action_id'], 'expression_use_capture', 1)
        if key in store.applied_credit_keys or capture_key in store.applied_credit_keys:
            continue
        trace = item['expression_feedback']
        total, count = trace['progress'].get(event_id, (0., 0))
        for sample in readings:
            if sample['event_id'] == event_id:
                n = sample['bytes']
                total += n * (sample['pre'] - sample['post'])
                count += n
        if 'target' not in detail:
            trace['progress'][event_id] = (total, count)
            continue
        trace['progress'].pop(event_id, None)
        if not count and purpose(item) is None:
            continue
        gain = total / count if count else 0.0
        score, allocation = localized_score(trace['policy'].to(weight), item['words'], trace['ends'],
                                            detail['forecast'], detail['target'])
        score = score * trace.get('scale', 1.)
        q_vec = trace['context'].to(weight)
        direction = torch.outer(score.sum(0), q_vec)
        if not torch.isfinite(direction).all() or not torch.isfinite(weight.new_tensor(gain)):
            raise FloatingPointError('nonfinite delayed expression credit')

        concern = purpose(item)
        if concern is not None:
            h_dir = (_hidden_pullback_direction(score, q_vec, q_hidden.weight, decoder.weight, trace)
                     if use_latent_coherence and decoder is not None else None)
            hidden_feature = (None if h_dir is None else
                              (h_dir @ q_vec / q_vec.square().sum().clamp_min(1e-12)).detach().cpu())
            item.setdefault('expression_use_waiting', {})[event_id] = dict(
                question=concern, event_id=event_id, context=q_vec.detach().cpu(),
                logits=score.sum(0).detach().cpu(), hidden=hidden_feature,
                word_credit=allocation.detach().cpu().tolist())
            store.applied_credit_keys.add(capture_key)
            deferred.append(dict(event_id=event_id, action_id=item['action_id'], gain=0.,
                reading_gain=gain, gain_source='awaiting_later_predictive_use',
                question=concern, parameters_changed=False, optimizer_called=False,
                batch_weight_displacement=0., question_to_hidden_displacement=0.,
                decoder_weight_displacement=0.))
            continue

        if use_latent_coherence:
            eff_gain = float(precision_scale * gain)
            if decoder is not None:
                h_dir = _hidden_pullback_direction(score, q_vec, q_hidden.weight, decoder.weight, trace)
            else:
                h_dir = torch.zeros_like(q_hidden.weight)
            if not torch.isfinite(h_dir).all():
                raise FloatingPointError('nonfinite delayed latent expression credit')
            scope_key = str(trace.get('concern_scope') or 'default')
            # Each receipt contributes once. The optimizer carries cross-event coherence.
            event_participation(engine).pop('expression_coherence', None)
            hidden_gradient.add_(h_dir, alpha=-eff_gain)
            gradient.add_(direction, alpha=-0.25 * eff_gain)
            pool_count = 1
            pool_net_gain = eff_gain
        else:
            gradient.add_(direction, alpha=-gain)
            if 'decoder_inputs' in trace and decoder is not None:
                piece_gradient = score.T.to(decoder.weight) @ trace['decoder_inputs'].to(decoder.weight)
                if not torch.isfinite(piece_gradient).all():
                    raise FloatingPointError('nonfinite delayed decoder credit')
                if decoder_gradient is None:
                    decoder_gradient = torch.zeros_like(decoder.weight)
                decoder_gradient.add_(piece_gradient, alpha=-gain)
            eff_gain = gain
            pool_count = 1
            pool_net_gain = gain

        updates.append((key, dict(
            event_id=event_id, action_id=item['action_id'], gain=gain, eff_gain=eff_gain,
            scored_bytes=count, after_native_settlement=bool(item.get('settled')),
            word_credit=allocation.detach().cpu().tolist(),
            direction_norm=float(direction.norm()),
            hidden_direction_norm=float(h_dir.norm()) if use_latent_coherence else 0.0,
            coherence_pool_size=pool_count,
            coherence_pool_net_gain=pool_net_gain,
            concern_scope=(trace.get('concern_scope') if use_latent_coherence else None),
        )))
    if not updates:
        return deferred, 0
    rows, count = _apply_gradients(engine, updates, gradient, hidden_gradient, decoder_gradient)
    return deferred + rows, count


def _apply_gradients(engine, updates, gradient, hidden_gradient=None, decoder_gradient=None):
    model = engine.model
    weight = model.question_to_logits.weight
    q_hidden = getattr(model, 'question_to_hidden', None)
    owner = getattr(model, 'body', model)
    decoder = getattr(getattr(owner, 'base', None), 'decoder', None)
    use_latent_coherence = hidden_gradient is not None
    store = engine.world.event_world_v21.store
    gradients = [(weight, gradient)]
    if hidden_gradient is not None:
        gradients.append((q_hidden.weight, hidden_gradient))
    if decoder_gradient is not None:
        gradients.append((decoder.weight, decoder_gradient))
    active = [(parameter, grad) for parameter, grad in gradients if torch.count_nonzero(grad)]
    did_write = bool(active)
    displacement = 0.
    hidden_displacement = 0.
    decoder_displacement = 0.
    if did_write:
        from information_boltzmann.budgeted_adamw import use_pairwise_coherence
        use_pairwise_coherence(engine.optimizer, [parameter for parameter, _ in active])
        before = weight.detach().clone()
        hidden_before = q_hidden.weight.detach().clone() if hidden_gradient is not None else None
        decoder_before = decoder.weight.detach().clone() if decoder_gradient is not None else None
        engine.optimizer.zero_grad(set_to_none=True)
        for parameter, grad in active:
            parameter.grad = grad
        with protect_body_update(engine):
            torch.nn.utils.clip_grad_norm_([parameter for parameter, _ in active], 1.)
            step_optimizer(engine)
        displacement = float((weight.detach() - before).norm())
        if hidden_before is not None:
            hidden_displacement = float((q_hidden.weight.detach() - hidden_before).norm())
        if decoder_before is not None:
            decoder_displacement = float((decoder.weight.detach() - decoder_before).norm())
        engine.optimizer.zero_grad(set_to_none=True)
    logits_gate = _wiener_gate_telemetry(engine.optimizer, weight)
    hidden_gate = _wiener_gate_telemetry(engine.optimizer, q_hidden.weight) if q_hidden is not None else None
    for key, row in updates:
        store.applied_credit_keys.add(key)
        row['batch_weight_displacement'] = displacement
        row['question_to_hidden_displacement'] = hidden_displacement
        row['decoder_weight_displacement'] = decoder_displacement
        row['question_to_logits_gate'] = logits_gate
        row['question_to_hidden_gate'] = hidden_gate
        row['coherence_rule'] = 'exact_pairwise_ema' if use_latent_coherence else 'optimizer_native'
        row['optimizer_called'] = did_write
        row['parameters_changed'] = bool(displacement or hidden_displacement or decoder_displacement)
    return [row for _, row in updates], int(did_write)


def purpose(item):
    """The unknown belongs to the issued contract, never the current question."""
    issued = item.get('causal_use') or {}
    identity = issued.get('unknown')
    if not isinstance(identity, str) or not identity.startswith('unknown:'):
        return None
    return dict(identity=identity, version=issued.get('unknown_version'),
                relation=issued.get('relation'))


def completed_reply(engine, item, batch):
    store = engine.world.event_world_v21.store
    for span in batch.spans:
        if (span.exposure_kind != 'first_exposure' or span.causal_link_kind != 'reply'
                or tuple(span.reply_to_action_ids) != (item['action_id'],)):
            continue
        event = store.events[span.event_id]
        if (store.cursors.get(('mengli', span.event_id), 0) == len(event.payload_bytes)
                and event.metadata.get('speech_end') not in
                ('speaking', 'budget', 'interrupted', 'transport_error')):
            return span
    return None


def has_later_use(engine, item):
    archive = getattr(engine.model, '_causal_archive', None)
    if archive is None:
        return False
    uses = item.get('expression_use', {})
    for fact_id in list(uses):
        eid = int(fact_id.split(':', 1)[1])
        if archive.db.execute('SELECT 1 FROM episodes WHERE id=?', (eid,)).fetchone() is None:
            del uses[fact_id]
    return bool(uses)


def deferred_decisions(engine, items):
    store = engine.world.event_world_v21.store
    result = set()
    for item in items:
        if purpose(item) is not None or item.get('expression_use'):
            action = store.actions.get(item['action_id'])
            if action is not None and action.decision_id:
                result.add(action.decision_id)
    return result


@torch.no_grad()
def bind_observed_use(engine, row, items):
    """Bind only the exact native committed response to its original expression."""
    if not enabled(engine):
        return []
    finite = ((row.get('causal_use') or {}).get('finite_U') or {})
    event_id = (row.get('world') or {}).get('linked_reply_event_id')
    if not event_id or not finite.get('verified') or not finite.get('evidence_admitted'):
        return []
    episode_id = finite.get('observed_episode')
    if episode_id is None:
        return []
    fact_id = f'episode:{episode_id}'
    result = []
    for item in items:
        packet = item.get('expression_use_waiting', {}).pop(event_id, None)
        if packet is None:
            continue
        if (row.get('causal_use') or {}).get('unknown') != packet['question']['identity']:
            continue
        packet['fact_id'] = fact_id
        item.setdefault('expression_use', {})[fact_id] = packet
        result.append(dict(event_id=event_id, action_id=item['action_id'], fact_id=fact_id,
                           question=packet['question'], status='bound_for_later_use'))
    return result


@torch.no_grad()
def settle_later_use(engine, row, items):
    """Reuse the original pre-arrival leave-one-fact-out score on a new real label."""
    if not enabled(engine) or not row.get('evidence_available'):
        return []
    settlement = row.get('causal_use') or {}
    finite = settlement.get('finite_U') or {}
    fresh = finite.get('fresh_use')
    label = (row.get('causal_program') or {}).get('committed_episode_identity')
    messages = (row.get('world') or {}).get('received_messages', ())
    if not fresh or not label or not any(m.get('exposure_kind') == 'first_exposure' for m in messages):
        return []
    model = engine.model
    weight = model.question_to_logits.weight
    hidden = getattr(model, 'question_to_hidden', None)
    gradient = torch.zeros_like(weight)
    hidden_gradient = None if hidden is None else torch.zeros_like(hidden.weight)
    store = engine.world.event_world_v21.store
    from scripts.ib_local import shared_contact

    updates, routes, shared_examples = [], [], []
    ledger = shared_contact.ensure_horizon_ledger(engine) if getattr(engine, 'shared_contact_mode', None) else None
    paid = ledger['paid_entitlements'] if ledger is not None else None
    for item in items:
        if not has_later_use(engine, item):
            continue
        if label in item['expression_use']:
            continue
        packets = [p for fid, p in item['expression_use'].items() if fid in fresh.get('benefits', {})]
        if not packets:
            continue
        if len(packets) > 1:
            if item['action_id'] not in fresh.get('origin_benefits', {}):
                continue
            benefit = float(fresh['origin_benefits'][item['action_id']])
        else:
            benefit = float(fresh['benefits'][packets[0]['fact_id']])
        if not torch.isfinite(weight.new_tensor(benefit)):
            raise FloatingPointError('nonfinite later expression use')
        key = (label, item['action_id'], 'expression_later_use', 1)
        sid = label + ':' + item['action_id']
        action = store.actions.get(item['action_id'])
        if action is not None and action.decision_id:
            routes.append((action.decision_id, sid, benefit))
        q_id = (packets[0].get('question') or {}).get('identity', '')
        ruler_key = f"{item['action_id']}|{q_id}|{label}"
        already_paid = float(paid.get(ruler_key, 0.0)) if paid is not None else 0.0
        if key in store.applied_credit_keys and (
                paid is None or ruler_key not in paid or abs(benefit - already_paid) <= 1e-12):
            continue
        receipt = item.get('shared_expression')
        use_shared = bool(getattr(engine, 'shared_contact_mode', None) and receipt is not None)
        delta_benefit = benefit - already_paid if use_shared else benefit
        effective = float(engine.precision()) * delta_benefit
        data = dict(action_id=item['action_id'], event_id=packets[0]['event_id'],
                    fact_id=packets[0]['fact_id'], fact_ids=[p['fact_id'] for p in packets], later_fact_id=label,
                    question=packets[0]['question'], gain=benefit, delta_benefit=delta_benefit,
                    already_paid=already_paid, eff_gain=effective,
                    gain_source='frozen_later_predictive_use', units='nats_per_latent_coordinate',
                    origin_reply_count=len(packets))
        if use_shared:
            shared_examples.append((key, receipt, effective, data))
            continue
        for packet in packets:
            q = packet['context'].to(weight)
            gradient.add_(torch.outer(packet['logits'].to(weight), q), alpha=-.25 * effective / len(packets))
            if hidden_gradient is not None and packet['hidden'] is not None:
                hidden_gradient.add_(torch.outer(packet['hidden'].to(hidden.weight), q.to(hidden.weight)),
                                     alpha=-effective / len(packets))
        updates.append((key, dict(data, word_credit=packets[0]['word_credit'])))
    results = _apply_gradients(engine, updates, gradient, hidden_gradient)[0] if updates else []
    shared_results = shared_contact.train_expressions(engine, shared_examples)
    for (_, receipt, _, _), srow in zip(shared_examples, shared_results, strict=True):
        if paid is not None:
            ruler_key = f"{srow['action_id']}|{(srow['question'] or {}).get('identity', '')}|{srow['later_fact_id']}"
            paid[ruler_key] = float(srow['gain'])
            shared_contact._trim_dict(paid, 256)
        horizon_item = shared_contact.record_later_use(
            engine,
            srow['action_id'],
            srow['later_fact_id'],
            srow['gain'],
            srow['delta_benefit'],
            srow['trunk_grad_norm'],
            issued_ext_bytes=receipt.get('issued_ext_bytes'),
        )
        srow['total_span_bytes'] = horizon_item['total_span_bytes']
    results.extend(shared_results)
    gp = getattr(model, 'gaze_pointer', None)
    if gp is not None:
        for decision, sid, benefit in routes:
            entry = gp._pending_ledger.get(decision, {})
            lag = gp._policy_version - int(entry.get('policy_version', gp._policy_version))
            credit = gp.settle_trajectory_credit((decision,), settlement_id='expression-use:' + sid,
                measured_value=benefit, evidence_kind='measured_external',
                include_future=False, apply_prefix_baseline=True, max_policy_lag=max(16, lag))
            for result in results:
                if result['later_fact_id'] + ':' + result['action_id'] == sid:
                    result['recipient_credit'] = credit
    return results
