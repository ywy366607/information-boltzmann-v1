"""Event transport around the existing complete body, not a second learner.

Receive and expression are separate checkpointable body boundaries. Expression
is heard once by the native internal-beat path. Its actor and frozen causal
query remain carried until the selected observation has actually arrived.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import math
import numpy as np
import torch

from scripts.ib_local import boundary_intervention, expression_feedback, shared_contact
from scripts.ib_local.event_participation import (
    active_expression, carry_expressions as store_pending, event_participation,
    merge_last_consumed, pending_expressions,
)
from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan, CreditReceipt, EventReference
from scripts.ib_local.revision_rules import Revision, issued_revision, revision_of
from scripts.ib_local.event_participation import event_participation


# Decision-time readouts travel with the pending action. Recurrent state,
# parameters, optimizer moments and learned evidence continue to evolve.
_DECISION_FIELDS = (
    '_shared_question_receipt', '_generative_query', '_generated_program_forecasts',
    '_internal_source', '_internal_action', '_internal_forecast', '_internal_next_latent',
    '_internal_stay_latent', '_internal_encoder_weight', '_internal_packet',
    '_internal_offset', '_internal_delivered_offset', '_forecast', '_batch_baseline',
    '_episodic_decision_read', '_mother_pre_encoder', '_use_transport_pending',
    '_joint_selection', '_joint_proposals', '_joint_proposal_replay_error',
    '_program_question_action', '_program_question_vector', '_program_question_roles',
    '_program_question_state', '_program_pre_question', '_program_forecasts',
    '_program_mother_forecast', '_program_decision_forecast', '_program_mother_joint_forecast',
    '_wood_source', '_wood_action', '_wood_predictions', '_wood_replay',
    '_native_actual_packet', '_latent_world_receipt',
    '_mother_pre_base', '_mother_pre_prediction',
)


def _strip_transient_proposal_starts(container) -> None:
    if not isinstance(container, dict):
        return
    for proposal in container.get('_joint_proposals') or ():
        if isinstance(proposal, dict):
            proposal.pop('shared_start', None)
            handover = proposal.get('handover')
            if isinstance(handover, dict):
                handover.pop('start_state', None)
    selected = container.get('_selected_handover')
    if isinstance(selected, dict):
        selected.pop('start_state', None)


def capture_decision_context(engine):
    captured = copy.deepcopy({k: getattr(engine, k) for k in _DECISION_FIELDS if hasattr(engine, k)})
    _strip_transient_proposal_starts(captured)
    return captured


def reply_field(name):
    # Older checkpoints store decision readouts as engine attributes. During
    # settlement these same accesses address the originating action instead.
    def storage(engine):
        return vars(engine).get('_reply_readouts', vars(engine))

    def read(engine):
        try:
            return storage(engine)[name]
        except KeyError:
            raise AttributeError(name) from None

    return property(read, lambda engine, value: storage(engine).__setitem__(name, value),
                    lambda engine: storage(engine).__delitem__(name))


def restore_reply_context(engine, pending):
    from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints
    from scripts.ib_local.finite_use_value import score_state
    context = pending.get('decision_context')
    if context is None:
        # Older snapshots can resume only while their current query still names
        # the frozen action's question; otherwise the missing context is unknowable.
        expected = pending['causal_use']['finite']['state'].binding.identity
        if engine._program_question_state.binding.identity != expected:
            raise RuntimeError('pending reply checkpoint lacks its original decision context')
    else:
        engine._reply_readouts = context.copy()
        # Pre-upgrade pending actions did not carry these predictive packets.
        # They still settle in the body, without fabricating a cache label.
        engine._reply_readouts.setdefault('_native_actual_packet', None)
        engine._reply_readouts.setdefault('_latent_world_receipt', None)
        # Older pending actions carry these in the issued distribution only.
        issued = engine._program_forecasts['path']['mother']
        engine._reply_readouts.setdefault('_mother_pre_base', issued['base'])
        engine._reply_readouts.setdefault('_mother_pre_prediction', issued['mean'])
        engine._shared_question_receipt = engine._shared_question_receipt.copy()
        engine._program_question_roles = engine._program_question_roles.copy()
    original = engine._program_question_state
    bank = engine.model.causal_relations
    live = bank.state(original.index)
    if (live.identity, live.generation) != (original.identity, original.generation):
        raise RuntimeError('pending reply relation identity was recycled')
    # Rebase this same question onto its current persisted supports. Intervening
    # learning stays committed; only this incoming event's marginal U is paid.
    question = _row(engine.model._causal_archive, original.binding.identity)
    state = _with_constraints(engine.model._causal_archive, live, question)
    engine._program_question_state = state
    engine._shared_question_receipt['version'] = question['version']
    for key in ('identity', 'generation', 'version'):
        engine._program_question_roles[key] = getattr(state, key)
    engine._program_question_roles['unknown_version'] = question['version']
    receipt = copy.deepcopy(pending['causal_use'])
    receipt['finite']['settlement_state'] = score_state(state)
    pending['causal_use'] = receipt
    open_call = None
    try:
        from scripts.ib_local import shared_contact as _sc
        open_call = _sc.load_open_action_call(pending, archive=getattr(engine.model, '_causal_archive', None))
    except Exception:
        open_call = None
    if open_call is not None and pending.get('action_id'):
        prov_aid = open_call.provenance.get('action_id')
        if prov_aid is not None and str(prov_aid) != str(pending['action_id']):
            raise RuntimeError(f"open_call action mismatch: expected {pending['action_id']}, got {prov_aid}")
    engine._active_open_action_call = open_call
    # The next internal transition is observed at the actual receive boundary.
    engine._capture_boundary()


def adapter_of(engine):
    return getattr(engine.world, 'event_world_v21', None)


def carry_expressions(engine, items, active=None):
    store_pending(event_participation(engine), items, active)


def recipient_response_outstanding(adapter, action_id):
    """An unopened result or an executing provider can still teach the issued contact."""
    store = adapter.store
    for event in store.events.values():
        if (action_id in event.reply_to_action_ids and event.payload_bytes
                and store.cursors.get(('mengli', event.event_id), 0) < len(event.payload_bytes)
                and store.is_event_visible_to(event, 'mengli', max(store.clocks.world_time, event.available_at))):
            return True
    return any(job.action_id == action_id and job.status in ('in_flight', 'pending')
               for job in store.jobs.values())


def input_gaze_signals(engine, adapter, cues, now=None, *, include_awaiting=True):
    """Build object-level gaze signals for input selection from live world state."""
    last_consumed = event_participation(engine)['last_consumed']
    last_speaker = None
    for eid in reversed(last_consumed):
        ev = adapter.store.events.get(eid)
        if ev is not None and ev.producer_id != 'mengli':
            last_speaker = str(ev.producer_id)
            break
    awaiting = set()
    if include_awaiting:
        pending = pending_expressions(engine)
        pending_ids = {str(p['action_id']) for p in pending if p.get('action_id')}
        if pending_ids:
            awaiting = adapter.linked_reply_objects(pending_ids, now=now)
    causal_values = recipient_use_values(engine, cues) if cues else None
    return dict(
        last_speaker=last_speaker,
        awaiting_from=sorted(awaiting),
        causal_values=causal_values,
    )


def select_input(engine, adapter, budget, now=None):
    # This decision selects bytes to read, not whom to address. Presence-only
    # objects remain available to output routing; STOP represents waiting.
    cues = adapter.readable_cues(now=now)
    gp = getattr(engine.model, 'gaze_pointer', None)
    if gp is None:
        raise RuntimeError('v21 requires the shared gaze scorer')
    pending = pending_expressions(engine)
    signals = input_gaze_signals(engine, adapter, cues, now=now)
    dec = gp.select_attention_sequence(engine, cues, budget_bytes=budget, rng=engine.rng, **signals)
    plan = AttentionPlan(tuple(dec['selected_object_ids']), dec['decision_id'],
                         dec['stopped_by_policy'], dec['stopped_by_budget'])
    batch = adapter.consume(plan, budget_bytes=budget, now=now,
                            exclusive_reply_actions={p['action_id'] for p in pending})
    return batch, plan, dec


@torch.no_grad()
def _use_context(engine):
    """Freeze the original concern and real-query scope before any choice."""
    if getattr(engine, 'causal_use_arm', None) != 'C2':
        return None
    state = getattr(engine, '_program_question_state', None)
    if state is None:
        return None
    model, gp = engine.model, engine.model.gaze_pointer
    bank = model.causal_relations
    if (int(bank.identity[state.index]), int(bank.generation[state.index])) != (state.identity, state.generation):
        return None
    if state.binding is not None:
        from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints
        question = _row(model._causal_archive, state.binding.identity)
        if question is None:
            return None
        state = _with_constraints(model._causal_archive, bank.state(state.index), question)
    from scripts.ib_local.causal_use_value import queries

    facts = queries(engine, state)
    if not facts and revision_of(engine) < Revision.ACQUISITION_FUTURE:
        return None
    source = engine._read_source().reshape(1, -1)
    intent = getattr(engine, '_program_question_action', None)
    old_source = getattr(engine, '_internal_source', None)
    raw = source if intent is None or old_source is None else source + (
        intent.reshape(1, -1).to(source) - old_source.reshape(1, -1).to(source))
    return state, facts, source, raw


@torch.no_grad()
def _condition_use_values(engine, context, actions, *, response_means=None, response_gate: float = 1.0):
    from scripts.ib_local.causal_use_value import calibrated
    from scripts.ib_local.causal_relation_program import mechanism
    from scripts.ib_local.finite_use_value import expected
    from scripts.ib_local.preview_runtime import preview_scope
    state, facts, source, _ = context
    sources = source.expand_as(actions)
    with preview_scope(engine.model):
        d = mechanism(engine.model, state, sources, actions, ridge=engine.relation_ridge)
        if response_means is not None:
            g = float(response_gate)
            means = torch.stack([
                (g * y.to(mean) + (1.0 - g) * mean) if y is not None else mean
                for y, mean in zip(response_means, d['mean'], strict=True)
            ])
            d = dict(d, mean=means)
        if revision_of(engine) >= Revision.ACQUISITION_FUTURE:
            current, future = expected(engine, state, sources, actions, d, facts, return_future=True)
            values = 10*calibrated(engine, current) + float(engine.gamma)*future
        else:
            current = expected(engine, state, sources, actions, d, facts)
            values = 10*calibrated(engine, current)
    if not bool(torch.isfinite(values).all()):
        raise FloatingPointError('nonfinite pre-speech condition use')
    return values


@torch.no_grad()
def recipient_use_values(engine, cues):
    """Legacy one-object priors, using the same original finite-U context."""
    context = _use_context(engine) if cues else None
    if context is None:
        return None
    _, _, _, raw = context
    gp = engine.model.gaze_pointer
    ids = [str(c['object_id']) for c in cues]
    for cue, oid in zip(cues, ids):
        gp.ensure_object(engine, oid, f'{cue.get("label", oid)}: {cue.get("description", "")}'.encode('utf-8'))
    actions = torch.cat([gp.recipient_action(raw, gp.recipient_keys((oid,))) for oid in ids]+[raw])
    return dict(zip(ids+['none'], _condition_use_values(engine, context, actions).tolist()))


def marginal_contact_value(values, log_weights, precision):
    """Integrate native draft modes without rewarding duplication of the same draft."""
    return torch.logsumexp(log_weights + precision * values, dim=-1) / precision


def joint_condition_use(engine, *, capture=None, drafts=None, draft_selection=None, messages=(), references=None):
    """A choice-local prediction, not a callback retained across world steps.

    Proposal reads use ONLY already observed condition keys. Selected content
    still receives the original order-sensitive bodily re-read before issue.
    The approximation error is corrected by real effects and delayed credit.
    """
    context = _use_context(engine)
    if context is None:
        return None
    gp, raw = engine.model.gaze_pointer, context[3]
    if drafts is not None:
        raw, log_weights = drafts
        precision = max(float(engine.precision()), torch.finfo(raw.dtype).eps)
        boundary = getattr(engine, '_internal_boundary', None)
        if torch.is_tensor(boundary):
            context = (*context[:2], boundary.reshape(1, -1), context[3])
    shared = (shared_contact.context(engine, adapter_of(engine).store)
              if getattr(engine, 'shared_contact_mode', None) == 'act' and messages else None)
    act_gate = shared_contact.act_gate(engine) if getattr(engine, 'shared_contact_mode', None) == 'act' else 0.0
    references = references or {}
    forecasts = {}

    def responses(group):
        addressed = tuple(oid for oid in group if oid not in references)
        # The learned event is one actual responder within the addressed set.
        # Sets with ambiguous responders keep the existing joint forecast.
        if len(addressed) != 1:
            return [None] * len(raw)
        refs = tuple(references[oid] for oid in group if oid in references)
        for words in messages:
            key = addressed, refs, words
            if key not in forecasts:
                forecasts[key] = shared_contact.preview_forecast(engine, shared, addressed, words, refs)
        return [forecasts[addressed, refs, words] for words in messages]

    cache = {}
    return_cache = {}
    draft_rows = {}
    state = context[0]
    schema = revision_of(engine)
    participant = None
    if (schema >= Revision.RECIPIENT_FAMILY_USE and state.inheritance is not None) or schema >= Revision.ACTIVE_SECOND_CONTACT:
        participant = (state.binding_premises or {}).get('participant_id')
    family_prepared = False
    family_contact = None
    contact_cache = {}

    def conditioned_action(group, reference_keys):
        recipients = tuple(oid for oid in group if oid not in reference_keys)
        refs = [reference_keys[oid].to(raw) for oid in group if oid in reference_keys]
        key = (torch.nn.functional.normalize(torch.stack(refs).sum(0), dim=-1, eps=1e-6)
               if refs else None)
        return gp.recipient_action(raw, gp.recipient_keys(recipients), key)

    if capture is not None:
        @torch.no_grad()
        def retain(group, keys):
            capture.update(source=context[2].detach().clone(), neutral=raw.detach().clone(),
                           action=conditioned_action(sorted(group), keys).detach().clone())
            if draft_selection is not None:
                evaluate(group, (), keys)
                ids = tuple(sorted(set(group)))
                logits = draft_rows[ids]
                if shared is not None:
                    recipients = tuple(oid for oid in ids if oid not in references)
                    refs = tuple(references[oid] for oid in ids if oid in references)
                    if recipients and messages and all(messages):
                        # The native draft prior already scores fluency. Only the
                        # incremental evidence supplied by the chosen address enters.
                        offsets = []
                        for words in messages:
                            receipt = dict(shared, references=refs, words=words)
                            conditioned = shared_contact.expression_logp(engine, dict(receipt, recipients=recipients))
                            neutral = shared_contact.expression_logp(engine, dict(receipt, recipients=()))
                            offsets.append(act_gate * (conditioned - neutral) / len(words))
                        logits = logits + torch.stack(offsets).to(logits)
                draft_selection['logits'] = logits
        capture['retain'] = retain

    @torch.no_grad()
    def evaluate(selected_ids, proposal_ids, reference_keys):
        nonlocal family_prepared, family_contact
        sets = [tuple(selected_ids)+tuple((oid,)) for oid in proposal_ids]+[tuple(selected_ids)]
        missing = list(dict.fromkeys(tuple(sorted(set(group))) for group in sets
                                    if tuple(sorted(set(group))) not in cache))
        if missing:
            actions = torch.cat([conditioned_action(group, reference_keys) for group in missing])
            means = [y for group in missing for y in responses(group)] if shared is not None else None
            values = _condition_use_values(engine, context, actions, **(
                {'response_means': means, 'response_gate': act_gate} if means is not None else {})).reshape(len(missing), len(raw))
            # Convert the return to settlement units before adding exploratory EVSI.
            returns = values / 10 if capture is not None else None
            if schema >= Revision.ACTIVE_SECOND_CONTACT:
                contacts = []
                for group in missing:
                    refs = tuple(oid for oid in group if oid in reference_keys)
                    contacts.append([
                        (oid, *refs) for oid in group if oid not in reference_keys
                        and (participant in (None, 'open', oid) or refs)
                    ])
                unseen = list(dict.fromkeys(contact for group in contacts for contact in group
                                            if contact not in contact_cache))
                if unseen:
                    from scripts.ib_local.selective_inheritance import prepare_family_contact
                    contact_actions = torch.cat([conditioned_action(contact, reference_keys) for contact in unseen])
                    if not family_prepared:
                        family_contact = prepare_family_contact(engine, state, context[2],
                                                                candidate_actions=actions)
                        family_prepared = True
                    gains = contact_actions.new_zeros(len(contact_actions)) if family_contact is None else family_contact(contact_actions)
                    contact_cache.update(zip(unseen, gains.reshape(len(unseen), len(raw)).unbind(), strict=True))
                # The worth of using one available contact is attainable.
                # Summing two would assume distinct evidence before observing it.
                values = values + torch.stack([
                    torch.stack([contact_cache[c] for c in group]).amax(0) if group
                    else values.new_zeros(len(raw)) for group in contacts])
            else:
                addressed = [i for i, group in enumerate(missing)
                             if participant and participant != 'open' and participant in group
                             and participant not in reference_keys]
                if addressed:
                    from scripts.ib_local.selective_inheritance import prepare_family_contact
                    if not family_prepared:
                        family_contact = prepare_family_contact(engine, state, context[2])
                        family_prepared = True
                    if family_contact is not None:
                        values[addressed, 0] += family_contact(actions[addressed])
            if drafts is None:
                reduced = values[:, 0]
                if returns is not None:
                    return_cache.update(zip(missing, returns[:, 0].tolist()))
            else:
                reduced = marginal_contact_value(values, log_weights, precision)
                joint_logits = log_weights + precision * values
                draft_rows.update(zip(missing, joint_logits.unbind(), strict=True))
                if returns is not None:
                    weights = joint_logits.softmax(-1)
                    return_cache.update(zip(missing, (weights * returns).sum(-1).tolist()))
            cache.update(zip(missing, reduced.tolist()))
        values = [cache[tuple(sorted(set(group)))] for group in sets]
        if capture is not None:
            return values[:-1], values[-1], return_cache[tuple(sorted(set(selected_ids)))]
        return values[:-1], values[-1]
    return evaluate


def select_witnessed_reference(engine, adapter, ev, spans, rng, values=None):
    """Choose at most one known span, or STOP, for an addressed exchange.

    The caller supplies spans it can offer, and optional values in the same
    units for each. Dispatch and later settlement use the native decision ID.
    """
    cues = []
    for start, stop in spans:
        ref = EventReference(ev.event_id, start, stop, ev.payload_bytes[start:stop].hex())
        adapter.validate_references((ref,))
        cues.append(dict(object_id=f'{ev.event_id}/{start}/{stop}', reference=asdict(ref)))
    decision = engine.model.gaze_pointer.select_action_recipients(
        engine, cues, max_picks=1, rng=rng, budget_bytes=adapter.default_budget_bytes,
        causal_values=None if values is None else {
            **{cue['object_id']: v for cue, v in zip(cues, values, strict=True)}, 'none': 0.})
    return decision['decision_id'], tuple(EventReference(**r) for r in decision['references'])



@torch.no_grad()
def outgoing_draft_contexts(engine, budget):
    """Resolve distinct perceived partners in the body's existing question coordinates."""
    impression = getattr(engine, '_event_address_impression', None)
    q = getattr(engine.model, '_question_context', None)
    if impression is None or q is None or engine.joint_proposal_budget < 2:
        return []
    keys, weights = impression['keys'].to(q), impression['weights'].to(q)
    mapped = engine.model.encoder(torch.cat((keys, impression['mean'].to(q)[None])))
    offsets = mapped[:-1] - mapped[-1]
    limit = min(engine.joint_proposal_budget, max(2, budget))
    contexts = []
    for i in weights.argsort(descending=True, stable=True).tolist():
        if not bool(weights[i] > 0):
            break
        conditioned = q + offsets[i]
        if any(torch.allclose(conditioned, p['context']) for p in contexts):
            continue
        contexts.append(dict(object=impression['objects'][i], context=conditioned,
                             weight=weights[i]))
        if len(contexts) == limit:
            break
    return contexts if len(contexts) > 1 else []


def prepare_proposal_contact(engine, endpoints, proposals):
    """Select a route from the joint slate and return its conditional word logits."""
    cues = vars(engine).pop('_event_contact_cues')
    from scripts.ib_local.gaze_sensory import encode_sensory_batch
    gp = engine.model.gaze_pointer
    keys = encode_sensory_batch(engine, [p['words'] for p in proposals], d_model=gp.d_model, device=gp.device)
    weights = torch.stack([p['weight'] for p in proposals]).log().log_softmax(0)
    selection = {}
    prepare_recipients(engine, cues=cues, drafts=(endpoints, weights),
                       utterance_key=weights.exp() @ keys, draft_selection=selection,
                       messages=tuple(p['words'] for p in proposals))
    ids = engine._event_output_decision['intended_recipients']
    engine._current_target_participant = ids[0] if len(ids) == 1 else 'open'
    engine._event_output_decision['contact_drafts'] = len(proposals)
    return selection.get('logits', weights)


def prepare_draft_contact(engine, habit):
    """Route once after native language drafts, before evaluating actual expression options."""
    cues = vars(engine).pop('_event_contact_cues')
    drafts = [(i, words) for i, words in enumerate(engine._causal_words) if words]
    slate = utterance_key = None
    if drafts:
        from scripts.ib_local.gaze_sensory import encode_sensory_batch
        indices, messages = zip(*drafts)
        actions = torch.stack([engine._draft_actions[i] for i in indices])
        weights = habit[0, list(indices)].log_softmax(0)
        gp = engine.model.gaze_pointer
        keys = encode_sensory_batch(engine, list(messages), d_model=gp.d_model, device=gp.device)
        slate = actions, weights
        utterance_key = weights.exp() @ keys
    prepare_recipients(engine, cues=cues, drafts=slate, utterance_key=utterance_key,
                       messages=tuple(words for _, words in drafts))
    ids = engine._event_output_decision['intended_recipients']
    engine._current_target_participant = ids[0] if len(ids) == 1 else 'open'
    engine._event_output_decision['contact_drafts'] = len(drafts)
    # The proposal lottery ran before the address. Carry its slate in the
    # same issued object's coordinates as the native actor and response model.
    proposal = getattr(engine, '_boundary_proposal_slate', None)
    if proposal is not None:
        proposal['actions'] = engine.model.gaze_pointer.recipient_action(
            proposal['actions'], engine._event_recipient_keys, engine._event_reference_key).detach()


def prepare_recipients(engine, *, cues=None, drafts=None, utterance_key=None, draft_selection=None, messages=()):
    adapter = adapter_of(engine)
    outgoing, references = adapter.outgoing_cues() if cues is None else cues
    gp = engine.model.gaze_pointer
    learn_recipients = boundary_intervention.recipient_learning(engine)
    capture = {} if learn_recipients or draft_selection is not None else None
    shared_options = (dict(messages=messages, references={
        c['object_id']: EventReference(**c['reference']).content_bytes() for c in references})
        if getattr(engine, 'shared_contact_mode', None) == 'act' and messages else {})
    conditional = (joint_condition_use(engine, capture=capture, drafts=drafts, draft_selection=draft_selection,
                                       **shared_options)
                   if revision_of(engine) >= Revision.SHARED_ACQUISITION else None)
    prior = {} if conditional is not None else dict(recipient_use_values(engine, outgoing) or {})
    native_prior = dict(prior)
    budget = adapter.default_budget_bytes
    for cue in references:
        prior[cue['object_id']] = prior.get('none', 0.)
    candidates = [*outgoing, *references]
    retain = capture.pop('retain', None) if capture is not None else None
    dec = gp.select_action_recipients(engine, candidates, utterance_bytes=b'', rng=engine.rng,
                                      **({'utterance_key': utterance_key} if utterance_key is not None else {}),
                                      causal_values=prior, budget_bytes=budget,
                                      **({'conditional_values': conditional} if conditional is not None else {}),
                                      **({'retain_condition': retain} if retain is not None else {}))
    engine._issued_recipient_condition = capture if learn_recipients and capture else None
    dec['expected_use'] = native_prior
    engine._event_output_decision = dec
    # Existing language conditioning head receives the public recipient set.
    # Keep the ordered identities as the authoritative routing record.
    ids = tuple(dec['intended_recipients'])
    engine._event_recipient_keys = gp.recipient_keys(ids).detach().clone()
    if cues is None:
        keys = engine._event_recipient_keys
        engine._event_recipient_context = keys.sum(0) / len(ids) ** 0.5 if ids else None
    refs = tuple(EventReference(**r) for r in dec.get('references', ()))
    adapter.validate_references(refs)
    engine._event_reference_key = reference_action_key(engine, refs)
    if len(refs) == 1 and refs[0].payload_start == 0:
        retain_condition(engine, refs[0].event_id, refs[0].payload_end, engine._event_reference_key,
                         request_action_id=refs[0].request_action_id)
    return dec



def retain_condition(engine, event_id, payload_end, key, *, request_action_id=None):
    """Reuse one real reading/reactivation state as a bounded private address.

    This changes neither observed bytes nor evidence/credit. The event's own
    lifetime bounds the key and the actual seen prefix bounds its scope.
    """
    adapter = adapter_of(engine)
    if adapter is None or not torch.is_tensor(key):
        return
    key = key.detach().reshape(-1)
    if (key.numel() != engine.model.gaze_pointer.d_model
            or not bool(torch.isfinite(key).all()) or float(key.norm()) == 0):
        return
    adapter.store.retain_observed_condition('mengli', event_id, payload_end, key.cpu().tolist(),
                                            request_action_id=request_action_id)



@torch.no_grad()
def reference_action_key(engine, references):
    """Re-read selected known content through the same sequential body.

    The cheap pointer pool is only a proposal read. Actual expression and
    consequence prediction use the body's order-sensitive content state.
    This is a bounded memory read: no table writes, clock or new observation.
    """
    if not references:
        return None
    from scripts.ib_local.language_action import read_only_live_probs, FLOOR
    raw = b'\n'.join(r.content_bytes() for r in references)
    ids_all = np.frombuffer(raw, dtype=np.uint8).copy()
    probs_all = read_only_live_probs(engine.table, ids_all, advance_history=False)
    state = engine.recurrent.detach().clone()
    for start in range(0, len(raw), int(engine.model.max_chunk)):
        part = ids_all[start:start+int(engine.model.max_chunk)]
        probs = probs_all[start:start+len(part)]
        ids = torch.as_tensor(part.astype(np.int64), device=engine.device)[None]
        logp = torch.as_tensor(np.log(np.maximum(probs, FLOOR)), device=engine.device)[None]
        _, state, _, h, _ = engine.model.predict_observed(ids, state, logp, decode=False)
    # Native predict_observed removes the singleton batch dimension: [T,d].
    # A shared first byte is not a representation of the consumed sequence.
    terminal = h[0, -1] if h.ndim == 3 else h[-1]
    return torch.nn.functional.normalize(terminal.float(), dim=-1, eps=1e-6).detach()


def transport_take(engine, utterance):
    """Called at the native world's boundary. Receiving never dispatches."""
    adapter = adapter_of(engine)
    batch = getattr(engine, '_event_receive_batch', None)
    if batch is not None:
        social = [s for s in batch.spans if s.producer_id != 'book']
        first = batch.spans[0] if batch.spans else None
        info = dict(match=0, source='object' if social else 'text', channel='event_receive',
                    membrane_batch=batch, envelope_mask_spans=batch.global_mask_spans(),
                    mother_bytes=(social[0].byte_end if social and social[0].byte_start == 0 else 0),
                    speaker_id=first.producer_id if first else None,
                    target_object_id=first.producer_id if first else None,
                    observe_target_id=first.producer_id if first else None,
                    send_target_id=None, interaction_mode='event_receive',
                    holdout_position_fresh=True, holdout_previously_seen_bytes=0,
                    response_previously_seen_bytes=0, start=0)
        from scripts.ib_local.event_observation import batch_observation
        info.update(batch_observation(adapter, batch))
        return batch.payload, np.empty(0, np.uint8), info

    dec = engine._event_output_decision
    ids = tuple(dec['intended_recipients'])
    refs = tuple(EventReference(**r) for r in dec.get('references', ()))
    operation = 'speak' if utterance else ('point' if refs and ids else 'wait')
    scope = ('directed_public' if ids else 'public_aloud') if utterance or operation == 'point' else 'private_internal'
    if operation == 'wait':
        refs = ()
    concern = getattr(engine, '_shared_question_receipt', None) or {}
    plan = ActionPlan(decision_id=dec['decision_id'], operation=operation,
                      intended_recipients=ids, audience_scope=scope, payload_bytes=utterance,
                      parent_context_event_ids=event_participation(engine)['last_consumed'],
                      concern_id=concern.get('identity'),
                      concern_version=int(concern.get('version', 0)),
                      policy_version=dec['policy_version'], references=refs)
    contact = shared_contact.issue(engine, adapter.store, plan)
    receipt = adapter.dispatch(plan, idempotency_key=adapter.store.next_id('body_dispatch'))
    engine._issued_shared_contact = contact if receipt.get('dispatch_status') != 'internal_only' else None
    engine._event_dispatch_receipt = receipt
    engine._event_action_plan = plan
    # Freeze the real pre-response contract before the native internal path
    # clears its temporary no-observation receipt.
    engine._event_frozen_use = copy.deepcopy(getattr(engine, 'causal_use_pending', None))
    metadata = dict(getattr(adapter, '_last_dispatch_metadata', {}))
    metadata.update(reference_event_ids=[r.event_id for r in refs],
                    reference_bytes=sum(len(r.content_bytes()) for r in refs))
    return np.empty(0, np.uint8), np.empty(0, np.uint8), dict(
        match=0, source='none', channel='event_expression', self_evolution_beat=True,
        child_text=bytes(utterance).decode('utf-8', 'replace'),
        send_target_ids=list(ids), audience_scope=scope, action_id=receipt['action_id'],
        **metadata,
        interaction_mode=(('directed_speech' if ids else 'public_aloud') if utterance
                          else ('directed_point' if operation == 'point' else 'chosen_silence')),
        send_target_id=(ids[0] if len(ids) == 1 else None),
        observe_target_id='none', target_object_id=None, mother_bytes=0,
        holdout_position_fresh=False, holdout_previously_seen_bytes=0,
    )


def express(engine, directions):
    """Run the native decision and self-hearing, without entering observation-only hooks."""
    from contextlib import nullcontext
    from scripts.ib_local.navigation_direct_read import observer_reads
    from scripts.ib_local.navigation_learned_coupling import LearnedCouplingEngine, learned_quiet_prefix
    from scripts.ib_local.world_learning_cycle import world_cycle_step
    if getattr(engine, 'past_present_schema', 0):
        from scripts.ib_local.past_present_coevolution import refresh_workset
        refresh_workset(engine)
    prefix = learned_quiet_prefix(engine) if isinstance(engine, LearnedCouplingEngine) else nullcontext()
    with prefix, observer_reads(engine):
        archive = getattr(engine.model, '_causal_archive', None)
        if archive is not None:
            archive.prepare()
        engine._mother_boundary_target = None
        engine._prepare_bfss_step()
        engine._witness_readings = []
        return world_cycle_step(engine, directions, expressing=True)


def step(engine, directions, *, now=None, budget_bytes=None):
    adapter = adapter_of(engine)
    if adapter is None:
        raise RuntimeError('event world is not attached')
    adapter.poll_arrivals(now)
    participation = event_participation(engine)
    phase = participation['phase']
    saved_mode = engine.mode
    carried = pending_expressions(engine)
    # Completed no-response actions have no future external target. Preserve the
    # native previous record for internal credit, without dropping transient 502 /
    # `needs_reconciliation`, `failed`, `in_flight`, or `pending` jobs.
    for item in list(carried):
        aid = item['action_id']
        if item.get('settled'):
            if (not recipient_response_outstanding(adapter, aid)
                    and not shared_contact.awaiting_settlement(adapter.store, item)
                    and not expression_feedback.has_later_use(engine, item)):
                carried = [p for p in carried if p['action_id'] != aid]
            continue
        jobs = [j for j in adapter.store.jobs.values() if j.action_id == aid]
        reply_events = [e for e in adapter.store.events.values() if aid in e.reply_to_action_ids]
        replied = bool(reply_events)
        if not replied and all(j.status in ('completed', 'budget_paused') and not j.result_event_ids for j in jobs):
            engine.prev = item['previous']
            carried = [p for p in carried if p['action_id'] != aid]
        elif (replied
              and not any(j.status not in ('completed', 'budget_paused') for j in jobs)
              and all(adapter.store.cursors.get(('mengli', e.event_id), 0) >= len(e.payload_bytes)
                      and e.metadata.get('speech_end') != 'speaking' for e in reply_events)
              and not shared_contact.awaiting_settlement(adapter.store, item)):
            # Every reply to this action was already fully consumed and no provider job remains;
            # retire the stale waiting slot so it cannot permanently deadlock `capacity`.
            item['settled'] = True
            if (not recipient_response_outstanding(adapter, aid)
                    and not expression_feedback.has_later_use(engine, item)):
                carried = [p for p in carried if p['action_id'] != aid]
    carry_expressions(engine, carried)
    pending = active_expression(engine)
    # This is a memory/resource bound on outstanding contracts, not a prescribed
    # dialogue duration. A full queue receives until a contract can be settled.
    capacity = participation['capacity']
    pending_count = sum(not p.get('settled') for p in carried)
    if phase == 'express' and pending_count >= capacity:
        phase = 'receive'
        participation['phase'] = phase
    batch = plan = decision = None
    if phase == 'receive':
        budget = min(int(budget_bytes or adapter.default_budget_bytes), int(engine.model.max_chunk))
        batch, plan, decision = select_input(engine, adapter, budget, now)
        if batch.empty:
            if getattr(engine, 'boundary_intervention_pending', None) is not None:
                from scripts.ib_local.world_observation import read_endpoint
                boundary_intervention.observe(engine, read_endpoint(engine, engine.pending, engine.recurrent))
            gp = engine.model.gaze_pointer
            did = decision.get('decision_id')
            had_unread = any(cue['has_unread'] for cue in adapter.readable_cues(now=now))
            if had_unread and not plan.selected_object_ids and did:
                refusal = gp.settle_idle_input_refusal(did)
            else:
                gp._pending_ledger.pop(did, None)
                refusal = None
            # An empty observation is a scheduling boundary, not a zero reward.
            # With no outstanding expression the body may next initiate speech.
            participation['phase'] = 'express' if pending_count < capacity else 'receive'
            return dict(kind='event_wait', external_bytes=0, self_bytes=0, updates=0,
                        evidence_available=False, evidence_kind='pending_unmeasured',
                        event_world=dict(phase='receive', attention_decision=decision,
                                         event_ids=[], transport_only=True, idle_refusal=refusal))
        linked_ids = {aid for span in batch.spans if span.exposure_kind == 'first_exposure'
                      for aid in span.reply_to_action_ids}

        def _linked_ready(item):
            aid = item['action_id']
            if aid not in linked_ids:
                return False
            if not expression_feedback.enabled(engine) or expression_feedback.purpose(item) is None:
                return True
            has_reply_span = any(
                span.exposure_kind == 'first_exposure'
                and aid in span.reply_to_action_ids
                and span.causal_link_kind == 'reply'
                for span in batch.spans
            )
            if has_reply_span:
                return expression_feedback.completed_reply(engine, item, batch) is not None
            return True

        candidates = [p for p in carried if _linked_ready(p)]
        pending = next((p for p in candidates if not p.get('settled')), None)
        if pending is None and expression_feedback.enabled(engine):
            pending = next((p for p in candidates if p.get('settled') and p.get('decision_context')
                            and expression_feedback.completed_reply(engine, p, batch) is not None), None)
        linked_pending = pending is not None
        if linked_pending:
            carry_expressions(engine, carried, pending)
        engine._event_linked_reply = bool(linked_pending)
        engine._event_receive_batch = batch
        engine._policy_replay_fallback = False
        if not linked_pending:
            engine._joint_selection = dict(sampled=False, reason='attention_read')
            engine._joint_proposals = []
            engine._joint_proposal_replay_error = 0.0
        engine.mode = 'silence'  # No second expression or replay of already heard own bytes.
    else:
        vars(engine).pop('_boundary_proposal_slate', None)
        if revision_of(engine) >= Revision.ACTIVE_SECOND_CONTACT:
            engine._event_contact_cues = adapter.outgoing_cues()
            gp = engine.model.gaze_pointer
            impression = gp.select_action_recipients(
                engine, engine._event_contact_cues[0], impression_only=True)
            engine._event_address_impression = impression
            engine._event_recipient_context = None if impression is None else impression['mean']
            engine._event_recipient_keys = gp.recipient_keys(())
            engine._event_reference_key = None
            engine._event_output_decision = {}
        else:
            prepare_recipients(engine)
    slow_read = slow_reply = None
    if phase == 'receive' and linked_pending:
        slow_read = (pending.get('causal_use') or {}).get('slow_response_read')
        if slow_read is not None:
            from scripts.ib_local.selective_inheritance import reply_span
            schema = issued_revision(slow_read, engine)
            separate_reply = schema >= Revision.EARLIER_CONTRAST
            if separate_reply or len(batch.spans) == 1:
                slow_reply = reply_span(pending, batch, adapter.store, receipt=slow_read,
                                        require_first=not separate_reply)
                if separate_reply and slow_reply is not None:
                    engine._event_slow_reply = slow_reply
    if (phase == 'receive' and linked_pending and expression_feedback.enabled(engine)
            and expression_feedback.purpose(pending) is not None):
        complete = expression_feedback.completed_reply(engine, pending, batch)
        if complete is not None:
            slow_reply = complete
            engine._event_slow_reply = complete
    settled_before_read = bool(pending and pending.get('settled'))
    issued_reference_key = getattr(engine, '_event_reference_key', None)
    from scripts.ib_local.relation_read_adoption import issued_geometry
    try:
        with issued_geometry(engine,pending if phase == 'receive' and linked_pending else None):
            if phase == 'receive' and linked_pending:
                restore_reply_context(engine, pending)
                reply_ev = None
                if slow_reply is not None and slow_reply.event_id in adapter.store.events:
                    reply_ev = adapter.store.events[slow_reply.event_id]
                else:
                    aid_p = pending.get('action_id')
                    for sp in batch.spans:
                        if sp.exposure_kind == 'first_exposure' and aid_p in sp.reply_to_action_ids and sp.event_id in adapter.store.events:
                            reply_ev = adapter.store.events[sp.event_id]
                            break
                if reply_ev is not None:
                    engine._active_reply_event_meta = dict(
                        event_id=reply_ev.event_id,
                        action_id=pending.get('action_id'),
                        responder=reply_ev.producer_id,
                        store=adapter.store,
                    )
            row = express(engine, directions) if phase == 'express' else engine.step(directions)
            if phase == 'receive' and batch is not None and getattr(batch, 'spans', None):
                from scripts.ib_local.lifecore_open_world import observe_consumed_batch
                consumed_events = [
                    adapter.store.events[eid]
                    for eid in dict.fromkeys(
                        sp.event_id for sp in batch.spans
                        if getattr(sp, 'exposure_kind', None) == 'first_exposure'
                    )
                    if eid in adapter.store.events
                ]
                observe_consumed_batch(engine, adapter, consumed_events)
                from scripts.ib_local.lifecore_metabolism import observe_metabolism_step
                observe_metabolism_step(engine, adapter, consumed_events)
    except BaseException:
        vars(engine).pop('_boundary_recipient_observed', None)
        raise
    finally:
        vars(engine).pop('_active_open_action_call', None)
        vars(engine).pop('_active_reply_event_meta', None)
        vars(engine).pop('_reply_readouts', None)
        inheritance_read = vars(engine).pop('_event_inheritance_read', None)
        vars(engine).pop('_event_slow_reply', None)
        batch_endpoint = vars(engine).pop('_event_batch_endpoint', None)
        engine.mode = saved_mode
        engine._event_receive_batch = None
        engine._event_linked_reply = False
        engine._event_recipient_context = None
        engine._event_reference_key = None
        vars(engine).pop('_event_contact_cues', None)
        vars(engine).pop('_event_address_impression', None)

    adapter.store.clocks.body_seq += 1
    boundary_intervention.finish(engine, row)
    if phase == 'express':
        if boundary_intervention.enabled(engine):
            boundary_intervention.issue(engine)
        ctx = getattr(engine, '_gaze_boundary_context', None) or {}
        dispatch = vars(engine).pop('_event_dispatch_receipt')
        action_plan = vars(engine).pop('_event_action_plan')
        causal_use = vars(engine).pop('_event_frozen_use')
        recipient_condition = vars(engine).pop('_issued_recipient_condition', None)
        from scripts.ib_local.expression_feedback import take_issued
        expression_receipt = take_issued(engine, engine._pending_record, bytes(action_plan.payload_bytes))
        decision_context = capture_decision_context(engine)
        _strip_transient_proposal_starts(vars(engine))
        # The native expression path already computed the exact actor score
        # and self-heard once. Carry it; never reconstruct it under new weights.
        new_pending = dict(
            record=copy.deepcopy(engine._pending_record),
            words=bytes(action_plan.payload_bytes),
            previous=engine.prev,
            causal_use=causal_use,
            decision_context=decision_context,
            source=ctx.get('source'), action=ctx.get('raw_action'),
            action_id=dispatch['action_id'],
            reference_key=(None if issued_reference_key is None else issued_reference_key.detach().clone()),
        )
        contact = vars(engine).pop('_issued_shared_contact', None)
        if contact is not None:
            new_pending['shared_contact'] = contact
            shared_contact.record_prospect(
                engine, dispatch['action_id'], contact,
                concern_id=(causal_use or {}).get('unknown'),
            )
            if expression_receipt is not None and contact['words']:
                new_pending['shared_expression'] = {
                    k: contact[k] for k in ('observed', 'anchors', 'recipients', 'words', 'references', 'issued_ext_bytes')
                    if k in contact
                }
        if expression_receipt is not None and dispatch.get('dispatch_status') != 'internal_only':
            new_pending['expression_feedback'] = expression_receipt
        gp = engine.model.gaze_pointer
        keys = engine._event_recipient_keys.detach().clone()
        new_pending['recipient_keys'] = keys
        if new_pending['action'] is not None:
            with torch.no_grad():
                new_pending['conditioned_action'] = gp.recipient_action(
                    new_pending['action'], keys, issued_reference_key).detach().clone()
                if recipient_condition is not None:
                    # Preview scores stay frozen for policy credit. The response
                    # model sees the action actually issued, including its words.
                    recipient_condition.update(
                        source=new_pending['source'],
                        neutral=new_pending['action'],
                        action=new_pending['conditioned_action'],
                        by_recipient={
                            oid: gp.recipient_action(new_pending['action'], key, issued_reference_key).detach()
                            for oid, key in zip(action_plan.intended_recipients, keys.split(1), strict=True)
                        } if keys.numel() else {},
                    )
        if recipient_condition is not None and dispatch.get('dispatch_status') != 'internal_only':
            new_pending['recipient_condition'] = recipient_condition
        if dispatch.get('dispatch_status') != 'internal_only':
            open_cont = shared_contact.freeze_open_action_call(
                engine,
                adapter.store,
                action_plan,
                dispatch['action_id'],
                contact=contact,
                causal_use=causal_use,
                source=new_pending.get('source'),
                action=new_pending.get('action'),
                conditioned_action=new_pending.get('conditioned_action'),
            )
            new_pending['open_call'] = open_cont.to_dict()
            new_pending['open_call_ref'] = f"open_call:{dispatch['action_id']}"
        vars(engine).pop('_event_recipient_keys', None)
        carry_expressions(engine, carried + [new_pending], new_pending)
        engine.prev = None  # pending external credit must not be paid as immediate zero
        participation['phase'] = 'receive'
        row['event_world'] = dict(phase=phase, dispatch=dispatch,
                                 recipients=list(action_plan.intended_recipients))
        if 'contact_drafts' in engine._event_output_decision:
            row['event_world']['contact_drafts'] = engine._event_output_decision['contact_drafts']
        if 'conditioned_drafts' in engine._event_output_decision:
            row['event_world']['conditioned_drafts'] = engine._event_output_decision['conditioned_drafts']
        if revision_of(engine) >= Revision.VALIDATED_READ:
            row['three_tier_gate'] = getattr(engine, 'three_tier_gate_last', None)
        scope = ((new_pending.get('causal_use') or {}).get('selective_inheritance') or {}).get('probe_family')
        if scope:
            row['event_world']['shared_probe_targets'] = [witness['child'] for witness in scope]
    else:
        consumed = tuple(dict.fromkeys(s.event_id for s in batch.spans))
        labelled_event = (row.get('world') or {}).get('linked_reply_event_id')
        if linked_pending and pending.get('shared_contact') is None:
            # Only a consumed, causally linked actual response teaches the sent
            # address. An attention choice does not rewrite that past action.
            row['response_condition_learning'] = engine.model.gaze_pointer.learn_received_response(
                engine, pending, getattr(engine, '_mother_boundary_target', None),
                event_ids=(labelled_event,) if labelled_event is not None else consumed)
        if linked_pending:
            if row.get('evidence_available') and inheritance_read is not None:
                from scripts.ib_local.selective_inheritance import observe
                scope = observe(engine, pending, *inheritance_read)
                if scope is not None:
                    row['selective_inheritance'] = scope
                    # Finite U measures the batch endpoint. A shared correction
                    # needs that very measurement to be the linked reply.
                    if len(batch.spans) == 1:
                        from scripts.ib_local.selective_inheritance import publish_common_support
                        common = publish_common_support(engine, pending, inheritance_read[0],
                                                        row.get('causal_use') or {}, scope)
                        if common is not None:
                            scope['shared_support'] = common
            if slow_read is not None and slow_reply is not None and (labelled_event == slow_reply.event_id or len(batch.spans) == 1):
                from scripts.ib_local.slow_response_read import settle
                target = getattr(engine, '_mother_boundary_target', None)
                if target is not None:
                    result = settle(engine, slow_read, target, event=slow_reply.event_id,
                                    finite=(row.get('causal_use') or {}).get('finite_U', {}),
                                    member_version=((row.get('shared_unknown') or {}).get('revision')
                                                    or {}).get('version_after'))
                    if result is not None:
                        row['slow_response_validation'] = result
        participation['last_consumed'] = merge_last_consumed(
            participation['last_consumed'], consumed, adapter.store,
        )
        # This endpoint has already been computed by the native observation
        # path. Retain its order-sensitive understanding with the actual seen
        # prefix; next selection need not reread every historical candidate.
        endpoint = batch_endpoint if batch_endpoint is not None else getattr(engine, '_mother_boundary_target', None)
        if batch.spans and torch.is_tensor(endpoint):
            span = batch.spans[-1]
            event = adapter.store.events[span.event_id]
            end = span.original_offset + span.byte_end - span.byte_start - len(event.envelope_prefix.encode('utf-8'))
            retain_condition(engine, span.event_id, end, endpoint)
        # Attention observed the entire batch. Action feedback names only the
        # event measured by finite U when an exact linked label was selected.
        consumption_ids = tuple(s.consumption_id for s in batch.spans)
        receipt = CreditReceipt(
            settlement_id=adapter.store.next_id('settlement'),
            target_contract_id=str(engine.settlement_kind), target_version=1,
            feedback_event_ids=(labelled_event,) if labelled_event is not None else consumed,
            consumption_ids=(tuple(s.consumption_id for s in batch.spans if s.event_id == labelled_event)
                             if labelled_event is not None else consumption_ids),
            related_decision_ids=tuple(participation['calm_decisions']) + (plan.decision_id,),
            measured_value=float(row.get('metal_g', 0.0)),
            evidence_kind=('measured_external' if row.get('evidence_available') else 'unavailable'),
            units='nats_per_latent_coordinate', measured_at=adapter.store.clocks.world_time,
        )
        bound_use = expression_feedback.bind_observed_use(engine, row, carried)
        deferred = expression_feedback.deferred_decisions(engine, carried) if expression_feedback.enabled(engine) else ()
        results = adapter.deliver_credit(engine, receipt, **({'deferred_decisions': deferred} if deferred else {}))
        later_use = expression_feedback.settle_later_use(engine, row, carried)
        row.setdefault('expression_feedback', []).extend(later_use)
        row['expression_use_bindings'] = bound_use
        if getattr(engine, 'shared_contact_mode', None) and getattr(engine, 'enable_peer_scaffolds', False):
            scaffolds = shared_contact.learn_peer_scaffolds(engine, adapter.store)
            if scaffolds:
                row['peer_expression_scaffolds'] = scaffolds
        participation['calm_decisions'].clear()
        if pending is not None and linked_pending and not settled_before_read:
            prior = pending['previous']
            prior.update(g=float(row.get('metal_g', 0.0)), slot=row.get('episode_slot'),
                         evidence_available=bool(row.get('evidence_available')),
                         evidence_kind=row.get('evidence_kind', 'pending_unmeasured'))
            engine.prev = prior
        if linked_pending:
            tracks_response = any(k in pending for k in ('recipient_condition', 'expression_feedback', 'shared_contact'))
            if ((tracks_response and recipient_response_outstanding(adapter, pending['action_id']))
                    or shared_contact.awaiting_settlement(adapter.store, pending)
                    or expression_feedback.has_later_use(engine, pending)):
                pending['settled'] = True
            else:
                carried = [p for p in carried if p['action_id'] != pending['action_id']]
        # Settled actions can still teach a factual prediction. They occupy
        # the existing finite receipt capacity without blocking a new activity.
        waiting = [p for p in carried if not p.get('settled')]
        predicting = [p for p in carried if p.get('settled')
                      and (recipient_response_outstanding(adapter, p['action_id'])
                           or shared_contact.awaiting_settlement(adapter.store, p)
                           or expression_feedback.has_later_use(engine, p))]
        carried = waiting + predicting[-capacity:]
        for item in predicting:
            if (item.get('expression_use') and not recipient_response_outstanding(adapter, item['action_id'])
                    and not shared_contact.awaiting_settlement(adapter.store, item)):
                compact = dict(action_id=item['action_id'], settled=True, expression_use=item['expression_use'])
                if 'shared_expression' in item:
                    compact['shared_expression'] = item['shared_expression']
                item.clear()
                item.update(compact)
        carry_expressions(engine, carried)
        participation['phase'] = 'express' if len(waiting) < capacity else 'receive'
        if waiting and not linked_pending:
            engine.prev = None
        row['event_world'] = dict(phase=phase, event_ids=list(consumed),
                                 consumption_ids=list(consumption_ids),
                                 credit_results=results, attention_decision=decision,
                                 native_settlement=engine.settlement_kind)
    return row
