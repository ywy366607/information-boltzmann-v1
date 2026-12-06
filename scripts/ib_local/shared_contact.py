"""Learn addressed consequences through the existing 32-layer recurrent body."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.ib_local.hnet_chunking import HNetStepState, hnet_step_scope
from scripts.ib_local.language_action import FLOOR, read_only_live_probs


_activation_factory = ContextVar('shared_contact_activation_factory', default=nullcontext)


@contextmanager
def activation_scope(factory):
    token = _activation_factory.set(factory)
    try:
        yield
    finally:
        _activation_factory.reset(token)


def width(engine):
    return min(getattr(engine, 'training_chunk_bytes', None) or engine.model.max_chunk, engine.model.max_chunk)


def observed_context(store, parent_ids, actor, budget, *, before=None):
    """Follow heard replies back to the actions that elicited them, within one workset."""
    if not parent_ids:
        return b''
    read_end: dict[str, int] = {}
    for read in reversed(store.consumptions):
        if read.observer_id != actor or (before is not None and read.completed_at > before):
            continue
        if before is not None and read.first_exposure_or_revisit != 'first_exposure':
            continue
        end = int(read.payload_end)
        if end > read_end.get(read.event_id, 0):
            read_end[read.event_id] = end
    todo = list(reversed(parent_ids))
    seen = set()
    excerpts = []
    while todo and budget > 0:
        eid = todo.pop(0)
        if eid in seen or eid not in read_end or eid not in store.events:
            continue
        seen.add(eid)
        end, event = read_end[eid], store.events[eid]
        action = (store.actions.get(event.reply_to_action_ids[0])
                  if len(event.reply_to_action_ids) == 1 else None)
        related = action is not None and action.actor_id == actor and action.payload_bytes
        remaining = sum(1 for peid in todo if peid not in seen and peid in read_end and peid in store.events)
        share = max(1, budget // (1 + remaining))
        # Keep space for earlier utterances and peer anchors in the same working window.
        allowance = max(1, share // 2) if related else share
        text = (event.producer_id + ': ').encode('utf-8') + event.payload_bytes[:end]
        excerpt = text[-allowance:].decode('utf-8', 'ignore').encode('utf-8')
        excerpts.append(excerpt)
        budget -= len(excerpt) + 1
        if related and budget > 0:
            text = (actor + ': ').encode('utf-8') + action.payload_bytes
            excerpt = text[-budget:].decode('utf-8', 'ignore').encode('utf-8')
            excerpts.append(excerpt)
            budget -= len(excerpt) + 1
            todo.extend(reversed(action.parent_context_event_ids))
    return b'\n'.join(reversed(excerpts))


def context(engine, store, actor='mengli'):
    """Capture heard text and the workset identities at issue."""
    from scripts.ib_local.event_participation import event_participation

    budget = width(engine)
    observed = observed_context(store, event_participation(engine)['last_consumed'], actor, budget)
    field = getattr(engine.model.body, 'coevolution', None)
    anchors = () if field is None else field.identities()
    return dict(observed=observed, anchors=anchors)


def expression_prefix(receipt, recipients, references=()):
    addressees = ', '.join(sorted(set(recipients))).encode('utf-8')
    refs = b'\n'.join(references)
    return receipt['observed'] + b'\nTo: ' + addressees + b'\nReference: ' + refs + b'\nExpression: '


def packet(receipt, recipients, words, references=(), *, responder=None):
    addresses = sorted(set(recipients))
    source = (responder or (addresses[0] if len(addresses) == 1 else '')).encode('utf-8')
    return expression_prefix(receipt, addresses, references) + words + b'\nResponse from: ' + source + b'\n'


@contextmanager
def workset(model, anchors):
    """Use only still-available versions from the issued workset."""
    field = getattr(model.body, 'coevolution', None)
    if field is None:
        yield
        return
    allowed = set(anchors)
    original = field.valid
    indices = getattr(field, '_training_indices', None)
    cache = getattr(field, '_decode_projection_cache', None)
    read_credit = model.memory._read_credit_active
    valid = [(int(s), int(v)) in allowed for s, v in zip(field.slots_id.tolist(), field.versions.tolist(), strict=True)]
    field.valid = original & torch.tensor(valid, device=original.device, dtype=torch.bool)
    field._decode_projection_cache = None
    model.memory._read_credit_active = False
    try:
        yield
    finally:
        field.valid = original
        field._training_indices = indices
        field._decode_projection_cache = cache
        model.memory._read_credit_active = read_credit


def _sequence_logp(engine, raw: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep structured event packets invariant to transient Fast-Table writes."""
    data = bytes(raw)
    ids = torch.tensor(list(data), dtype=torch.long, device=engine.device)[None]
    logp = engine.model.encoder.weight.new_zeros((1, ids.shape[1], 256))
    return ids, logp


def _expression_table_logp(engine, raw: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """Condition byte scoring on the read-only Fast-Table prior without mutating counts."""
    table = getattr(engine, 'table', None)
    data = bytes(raw)
    if table is None or not data:
        return _sequence_logp(engine, data)
    ids = torch.tensor(list(data), dtype=torch.long, device=engine.device)[None]
    arr = np.frombuffer(data, dtype=np.uint8).copy()
    probs = read_only_live_probs(table, arr, advance_history=False)
    logp = torch.as_tensor(
        np.log(np.maximum(probs, FLOOR)),
        device=engine.device,
        dtype=engine.model.encoder.weight.dtype,
    )[None]
    return ids, logp


@torch.no_grad()
def prepare_expression_starts(engine, store, candidate_objects) -> list[dict]:
    """Encode on-manifold expression_prefix[:-1] once per candidate recipient."""
    receipt = context(engine, store)
    model = engine.model
    w_limit = width(engine)
    hnet = getattr(model.body, 'hnet_chunker', None)
    cache: dict[tuple[str, ...], dict] = {}
    out: list[dict] = []
    for obj in candidate_objects:
        key = (str(obj),) if obj else ()
        if key not in cache:
            prefix = expression_prefix(receipt, key, ())
            pre_raw = prefix[:-1]
            state = model.initial_state(1, device=engine.device)
            if pre_raw:
                all_ids, all_logp = _expression_table_logp(engine, pre_raw)
                ratio_loss = None if hnet is None else hnet._pending_ratio_loss
                try:
                    with workset(model, receipt['anchors']), hnet_step_scope(model):
                        for start in range(0, len(pre_raw), w_limit):
                            stop = min(start + w_limit, len(pre_raw))
                            _, state, _ = model.body.predict(
                                all_ids[:, start:stop],
                                state,
                                all_logp[:, start:stop],
                                decode=False,
                                endpoint=False,
                            )
                finally:
                    if hnet is not None:
                        hnet._pending_ratio_loss = ratio_loss
            cache[key] = dict(
                start_state=state.detach(),
                start_byte=int(prefix[-1]),
                history_bytes=prefix[-9:-1],
                recipients=key,
            )
        cached = cache[key]
        out.append(dict(
            start_state=cached['start_state'].clone(),
            start_byte=cached['start_byte'],
            history_bytes=cached['history_bytes'],
            recipients=cached['recipients'],
        ))
    return out


def ensure_horizon_ledger(engine) -> dict:
    """Plain-Python event-horizon ledger persisted inside engine attributes."""
    ledger = getattr(engine, 'event_horizon_ledger', None)
    if not isinstance(ledger, dict):
        ledger = dict(schema=1, pending={}, reconciled=[], paid_entitlements={}, last_donor=[])
        engine.event_horizon_ledger = ledger
    else:
        ledger.setdefault('schema', 1)
        ledger.setdefault('pending', {})
        ledger.setdefault('reconciled', [])
        ledger.setdefault('paid_entitlements', {})
        ledger.setdefault('last_donor', [])
    return ledger


def _trim_dict(d: dict, limit: int) -> None:
    while len(d) > limit:
        d.pop(next(iter(d)))


def record_prospect(engine, action_id: str, contact: dict | None, *, concern_id: str | None = None) -> None:
    if contact is None:
        return
    ledger = ensure_horizon_ledger(engine)
    aid = str(action_id)
    ledger['pending'][aid] = dict(
        action_id=aid,
        issued_ext_bytes=int(contact.get('issued_ext_bytes', 0)),
        body_sequence=int(contact.get('body_sequence', 0)),
        recipients=[str(r) for r in contact.get('recipients', ())],
        words_len=len(contact.get('words', b'')),
        concern_id=(None if concern_id is None else str(concern_id)),
    )
    _trim_dict(ledger['pending'], 64)


def record_later_use(
    engine,
    action_id: str,
    later_fact_id: str,
    benefit: float,
    delta_benefit: float,
    trunk_grad_norm: float,
    *,
    issued_ext_bytes: int | None = None,
) -> dict:
    ledger = ensure_horizon_ledger(engine)
    aid = str(action_id)
    cur_ext = int((getattr(engine, 'alif_executive_state', None) or {}).get('total_external_bytes', 0))
    match = None
    for entry in reversed(ledger['reconciled']):
        if entry.get('action_id') == aid:
            match = entry
            break
    base_ext = issued_ext_bytes
    if base_ext is None:
        base_ext = (ledger['pending'].get(aid) or {}).get('issued_ext_bytes')
    if base_ext is None and match is not None:
        base_ext = cur_ext - int(match.get('span_bytes', 0))
    total_span_bytes = max(0, cur_ext - int(cur_ext if base_ext is None else base_ext))
    item = dict(
        later_fact_id=str(later_fact_id),
        total_span_bytes=total_span_bytes,
        benefit=float(benefit),
        delta_benefit=float(delta_benefit),
        trunk_grad_norm=float(trunk_grad_norm),
    )
    if match is None:
        ledger['reconciled'].append(dict(
            event_id=None,
            action_id=aid,
            responder=None,
            span_bytes=total_span_bytes,
            elapsed_boundaries=None,
            issue_mse=None,
            arrival_mse=None,
            perspective_revision=None,
            swap_words_mse=None,
            swap_recipient_mse=None,
            word_contrast=None,
            recipient_contrast=None,
            later_uses=[item],
        ))
        del ledger['reconciled'][:-64]
    else:
        match.setdefault('later_uses', []).append(item)
    return item


def act_gate(engine) -> float:
    """Self-calibrating gate from recent pre-update contrast on the horizon ledger."""
    ledger = ensure_horizon_ledger(engine)
    recent = []
    for entry in reversed(ledger['reconciled']):
        sig = entry.get('word_contrast') if entry.get('word_contrast') is not None else entry.get('recipient_contrast')
        if sig is not None:
            recent.append(float(sig))
            if len(recent) >= 8:
                break
    if len(recent) < 2:
        return 0.5
    mean_sig = sum(recent) / len(recent)
    if mean_sig < -0.005:
        return 0.0
    return min(1.0, max(0.25, 0.5 + 25.0 * mean_sig))


def forecast(engine, receipt, recipients, words, references=(), *, responder=None):
    """Differentiate the selected event packet across bounded activation chunks.

    Each checkpoint replays the same deterministic block with its incoming
    state. No earlier life state is stored or reconstructed.
    """
    model = engine.model
    raw = packet(receipt, recipients, words, references, responder=responder)
    all_ids, all_logp = _sequence_logp(engine, raw)
    width_bytes = width(engine)
    state = model.initial_state(1, device=engine.device)
    hnet = getattr(model.body, 'hnet_chunker', None)

    def advance(carry, ids, logp, *, endpoint=False):
        ratio_loss = None if hnet is None else hnet._pending_ratio_loss
        try:
            with workset(model, receipt['anchors']), hnet_step_scope(model):
                _, following, diag = model.body.predict(ids, carry, logp, decode=False, endpoint=True)
                return diag['endpoint'] if endpoint else following
        finally:
            if hnet is not None:
                hnet._pending_ratio_loss = ratio_loss

    for start in range(0, len(raw), width_bytes):
        stop = start + width_bytes
        ids, logp = all_ids[:, start:stop], all_logp[:, start:stop]
        if stop >= len(raw):
            last = advance(state, ids, logp, endpoint=True)
        elif torch.is_grad_enabled():
            # Save only transient boundary state. Recompute block activations in
            # backward while preserving the derivative through the boundary.
            state = checkpoint(advance, state, ids, logp, use_reentrant=False)
        else:
            state = advance(state, ids, logp)
    return model.encoder(last[0, -1])


def expression_logp(engine, receipt):
    """Conditional byte score through today's decoder and recurrent body."""
    model = engine.model
    prefix = expression_prefix(receipt, receipt['recipients'], receipt.get('references', ()))
    words = receipt['words']
    if not words:
        raise ValueError('expression credit requires emitted bytes')
    raw = prefix + words[:-1]
    all_ids, all_logp = _expression_table_logp(engine, raw)
    target_start = len(prefix) - 1
    width_bytes = width(engine)
    state = model.initial_state(1, device=engine.device)
    hnet = getattr(model.body, 'hnet_chunker', None)

    def advance(carry, ids, logp, targets, offset):
        ratio_loss = None if hnet is None else hnet._pending_ratio_loss
        try:
            with workset(model, receipt['anchors']), hnet_step_scope(model):
                logits, following, _ = model.body.predict(
                    ids, carry, logp, decode=bool(targets.numel()), endpoint=True)
            score = (-F.cross_entropy(logits[0, offset:].float(), targets, reduction='sum')
                     if targets.numel() else logp.new_zeros((), dtype=torch.float32))
            return following, score
        finally:
            if hnet is not None:
                hnet._pending_ratio_loss = ratio_loss

    terms = []
    for start in range(0, len(raw), width_bytes):
        stop = min(start + width_bytes, len(raw))
        offset = max(0, target_start - start)
        ids, logp = all_ids[:, start:stop], all_logp[:, start:stop]
        targets = torch.tensor(list(words[max(0, start-target_start):max(0, stop-target_start)]),
                               dtype=torch.long, device=engine.device)
        args = (state, ids, logp, targets, offset)
        if torch.is_grad_enabled() and stop < len(raw):
            state, score = checkpoint(advance, *args, use_reentrant=False)
        else:
            state, score = advance(*args)
        if targets.numel():
            terms.append(score)
    return torch.stack(terms).sum()


@torch.no_grad()
def train_expressions(engine, examples):
    """Update the shared native score once for a batch of attributed examples."""
    if not examples:
        return []
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    store = engine.world.event_world_v21.store
    parameters = engine.params
    trunk = engine.model.body.base.layers
    trunk_ids = {id(p) for p in trunk.parameters()}
    probe = trunk[-1].o_proj.weight
    rows = []
    engine.optimizer.zero_grad(set_to_none=True)
    try:
        with protect_body_update(engine):
            for key, receipt, coefficient, row in examples:
                with torch.enable_grad(), _activation_factory.get()():
                    score = expression_logp(engine, receipt)
                    if not bool(torch.isfinite(score)):
                        raise FloatingPointError('nonfinite expression score')
                    grads = torch.autograd.grad(-coefficient * score, parameters, allow_unused=True)
                trunk_terms = [g.detach().float().square().sum() for p, g in zip(parameters, grads, strict=True)
                               if g is not None and id(p) in trunk_ids]
                norm = float(torch.stack(trunk_terms).sum().sqrt()) if trunk_terms else 0.
                if coefficient:
                    for parameter, grad in zip(parameters, grads, strict=True):
                        if grad is None:
                            continue
                        if parameter.grad is None:
                            parameter.grad = grad.detach()
                        else:
                            parameter.grad.add_(grad.detach())
                rows.append(dict(row, shared_expression_logp=float(score), trunk_grad_norm=norm,
                                 expression_credit_path='shared_event_reactivation'))

            active = [p for p in parameters if p.grad is not None]
            before = probe.detach().clone() if active else None
            if active:
                for group in engine.optimizer.param_groups:
                    torch.nn.utils.clip_grad_norm_(group['params'], 1., error_if_nonfinite=True)
                step_optimizer(engine)
            displacement = 0. if before is None else float((probe - before).norm())

        for (key, _, _, _), row in zip(examples, rows, strict=True):
            store.applied_credit_keys.add(key)
            row.update(optimizer_called=bool(active), last_trunk_projection_displacement=displacement)
        return rows
    finally:
        engine.optimizer.zero_grad(set_to_none=True)


def teach_expressions(engine, demonstrations):
    """A supplied example teaches a possible expression in a genuinely heard context."""
    store = engine.world.event_world_v21.store
    examples = {}
    for demo in demonstrations:
        parents = tuple(demo['context_event_ids'])
        recipients = tuple(sorted(set(demo['recipients'])))
        words = demo['expression'].encode('utf-8')
        if (not parents or not recipients or any(r not in store.objects for r in recipients)
                or not 0 < len(words) <= engine.max_utterance):
            raise ValueError('demonstration needs heard context, known recipients and a reachable expression')
        if any(eid not in store.events or not any(
                   r.event_id == eid and r.observer_id == 'mengli' and r.payload_end > r.payload_start
                   for r in store.consumptions) for eid in parents):
            raise ValueError('demonstration context must have been heard by MengLi')
        observed = observed_context(store, parents, 'mengli', width(engine))
        if not observed:
            raise ValueError('empty demonstration context')
        receipt = dict(observed=observed, anchors=(), recipients=recipients, words=words)
        # Use event identity for deduplication even if its consumed cursor later moves.
        digest = sha256(repr((parents, recipients, words)).encode('utf-8')).hexdigest()
        key = (parents[-1], digest, 'expression_demonstration', 1)
        if key not in store.applied_credit_keys:
            examples[key] = (key, receipt, engine.outcome_weight / len(words),
                             dict(context_event_ids=parents, recipients=recipients, bytes=len(words)))
    rows = train_expressions(engine, examples.values())
    with torch.no_grad():
        for (_, receipt, _, _), row in zip(examples.values(), rows, strict=True):
            row['shared_expression_logp_after'] = float(expression_logp(engine, receipt))
    return rows


@torch.no_grad()
def target(engine, raw):
    """Encode only the complete, actually observed reply in the native chart."""
    model = engine.model
    state = model.initial_state(1, device=engine.device)
    stream = HNetStepState()
    stream.observation_length = len(raw)
    hnet = getattr(model.body, 'hnet_chunker', None)
    ratio_loss = None if hnet is None else hnet._pending_ratio_loss
    question = getattr(model, '_question_context', None)
    model._question_context = None
    all_ids, all_logp = _sequence_logp(engine, raw)
    try:
        width_bytes = width(engine)
        with workset(model, ()), hnet_step_scope(model, stream):
            for start in range(0, len(raw), width_bytes):
                stop = start + width_bytes
                ids, logp = all_ids[:, start:stop], all_logp[:, start:stop]
                _, state, _, hidden, _ = model.predict_observed(ids, state, logp, decode=False)
    finally:
        if hnet is not None:
            hnet._pending_ratio_loss = ratio_loss
        model._question_context = question
    return model.encoder(hidden.reshape(-1, hidden.shape[-1])[-1]).detach()


def _contact_coord_sig(engine):
    from scripts.ib_local.lifecore_carriers import coord_signature

    model = engine.model
    return coord_signature((model.encoder, model.body))


def get_preview_carrier(engine):
    from scripts.ib_local.lifecore_carriers import CalibratedPreviewCarrier

    pc = getattr(engine.model, '_r2_contact_carrier', None)
    if pc is None:
        pc = CalibratedPreviewCarrier()
        object.__setattr__(engine.model, '_r2_contact_carrier', pc)
    return pc


def _contact_packet_features_and_sig(receipt, recipients, words, references=(), responder=None):
    from scripts.ib_local.lifecore_carriers import contact_preview_features

    raw = packet(receipt, recipients, words, references, responder=responder)
    anchors = tuple(receipt.get('anchors') or ())
    q_feat = contact_preview_features(
        raw,
        observed=bytes(receipt.get('observed') or b''),
        words=bytes(words or b''),
        references=tuple(bytes(r) for r in (references or ())),
        recipients=tuple(str(r) for r in (recipients or ())),
        responder=responder,
        anchors=anchors,
    )
    h = sha256(raw)
    for anc in anchors[:4]:
        if torch.is_tensor(anc):
            h.update(anc.detach().cpu().numpy().tobytes())
        else:
            h.update(repr(anc).encode('utf-8'))
    return q_feat, h.hexdigest()[:24]


def observe_preview_carrier(engine, receipt, recipients, words, references, responder, latent_out) -> None:
    if not torch.is_tensor(latent_out) or not bool(torch.isfinite(latent_out).all()):
        return
    q_feat, pkt_sig = _contact_packet_features_and_sig(receipt, recipients, words, references, responder)
    coord_key, coord_ver = _contact_coord_sig(engine)
    get_preview_carrier(engine).observe(q_feat, latent_out, pkt_sig, coord_key, coord_ver)


@torch.no_grad()
def preview_forecast(engine, receipt, recipients, words, references=(), *, responder=None):
    """Serve eligible @torch.no_grad() previews from CalibratedPreviewCarrier, falling back cleanly."""
    if torch.is_grad_enabled():
        return forecast(engine, receipt, recipients, words, references, responder=responder)
    from scripts.ib_local.lifecore_carriers import CarrierContract

    q_feat, pkt_sig = _contact_packet_features_and_sig(receipt, recipients, words, references, responder)
    coord_key, coord_ver = _contact_coord_sig(engine)
    pc = get_preview_carrier(engine)
    target_contract = CarrierContract(
        coord_version=coord_ver,
        input_space='shared_contact_packet_v1',
        obs_kind='contact_latent',
        horizon=1,
        requires_grad=False,
        carrier_kind='sufficient_primal',
    )
    out_dtype = next(engine.model.encoder.parameters()).dtype
    pred, reason = pc.try_predict(q_feat, pkt_sig, target_contract, dtype=out_dtype, device=engine.device)
    if pred is not None:
        return pred
    exact = forecast(engine, receipt, recipients, words, references, responder=responder)
    pc.observe(q_feat, exact, pkt_sig, coord_key, coord_ver)
    if reason == 'spot_check':
        pc.spot_checks += 1
    else:
        pc.fallbacks += 1
    return exact


@torch.no_grad()
def issue(engine, store, plan):
    if not getattr(engine, 'shared_contact_mode', None):
        return None
    if not plan.intended_recipients or not (plan.payload_bytes or plan.references):
        return None
    issued = context(engine, store, actor=plan.actor_id)
    issued.update(body_sequence=int(store.clocks.body_seq),
                  issued_ext_bytes=int((getattr(engine, 'alif_executive_state', None) or {}).get('total_external_bytes', 0)),
                  recipients=plan.intended_recipients, words=plan.payload_bytes,
                  references=tuple(ref.content_bytes() for ref in plan.references))
    issued['previews'] = {
        responder: preview_forecast(engine, issued, issued['recipients'], issued['words'],
                                    issued['references'], responder=responder).float().cpu()
        for responder in issued['recipients']}
    return issued


@torch.no_grad()
def freeze_open_action_call(
    engine,
    store,
    plan,
    action_id: str,
    *,
    contact: dict | None = None,
    causal_use: dict | None = None,
    source: torch.Tensor | None = None,
    action: torch.Tensor | None = None,
    conditioned_action: torch.Tensor | None = None,
):
    """Freeze one dispatched action as a persistent resumable D_exec ContinuationVal."""
    from dataclasses import replace as _dc_replace
    from scripts.ib_local.lifecore_exec import (
        Bind,
        ClosureVal,
        ContinuationVal,
        LifecycleState,
        OutcomeStatus,
        Primitive,
        Var,
        VersionRef,
        eval_term,
    )

    aid = str(action_id)
    rec_ids = tuple(str(r) for r in (getattr(plan, 'intended_recipients', ()) or ()))
    concern_id = (causal_use or {}).get('unknown') or getattr(plan, 'concern_id', None)
    concern_ver = int(getattr(plan, 'concern_version', 0) or 0)
    finite_u = (causal_use or {}).get('finite') or {}

    def _safe_list(val):
        if val is None:
            return None
        if torch.is_tensor(val):
            return val.detach().float().cpu().tolist()
        return val

    previews_raw = {}
    if isinstance(contact, dict):
        for k, v in (contact.get('previews') or {}).items():
            previews_raw[str(k)] = _safe_list(v)

    call_spec = {
        'action_id': aid,
        'actor_id': str(getattr(plan, 'actor_id', 'mengli')),
        'decision_id': str(getattr(plan, 'decision_id', '')),
        'body_sequence': int(getattr(getattr(store, 'clocks', None), 'body_seq', 0) if store is not None else 0),
        'issued_ext_bytes': int((getattr(engine, 'alif_executive_state', None) or {}).get('total_external_bytes', 0)),
        'recipients': list(rec_ids),
        'words_hex': bytes(getattr(plan, 'payload_bytes', b'') or b'').hex(),
        'references_hex': [bytes(ref.content_bytes()).hex() for ref in (getattr(plan, 'references', ()) or ())],
        'observed_hex': bytes((contact or {}).get('observed', b'') or b'').hex(),
        'anchors': [[int(s), int(v)] for s, v in ((contact or {}).get('anchors', ()) or ())],
        'concern_id': None if concern_id is None else str(concern_id),
        'concern_version': concern_ver,
        'expected_finite_u': finite_u.get('expected'),
        'before_action': list(finite_u.get('before_action') or ()),
        'source': _safe_list(source),
        'action': _safe_list(action),
        'conditioned_action': _safe_list(conditioned_action),
        'previews': previews_raw,
    }

    pinned_refs: list[VersionRef] = []
    model = getattr(engine, 'model', None)
    association = getattr(model, '_association_ref', None)
    if association is not None:
        pinned_refs.append(association)
    archive = None if model is None else getattr(model, '_causal_archive', None)
    lc_store = None
    if archive is not None:
        from scripts.ib_local.lifecore_change import (
            _archive_is_writable,
            canonical_lifecore,
            get_lifecore_store,
            hydrate_lifecore_object,
            persist_lifecore_object,
        )
        lc_store = get_lifecore_store(archive)
        if concern_id is not None:
            u_key = str(concern_id) if str(concern_id).startswith('unknown:') else f'unknown:{concern_id}'
            if u_key not in lc_store.records and getattr(archive, 'db', None) is not None:
                hydrate_lifecore_object(archive, lc_store, u_key)
            u_obj = lc_store.records.get(u_key)
            if u_obj is not None:
                pinned_refs.append(VersionRef(u_key, int(u_obj.version), pin_mode='pinned'))
        q_state = getattr(engine, '_program_question_state', None)
        rel_id = getattr(getattr(q_state, 'organization', None), 'identity', None)
        if rel_id is not None:
            r_key = f'rel_prog:{int(rel_id)}'
            if r_key not in lc_store.records and getattr(archive, 'db', None) is not None:
                hydrate_lifecore_object(archive, lc_store, r_key)
            r_obj = lc_store.records.get(r_key)
            if r_obj is not None:
                pinned_refs.append(VersionRef(r_key, int(r_obj.version), pin_mode='pinned'))
        field = getattr(getattr(model, 'body', None), 'coevolution', None)
        if field is not None and hasattr(field, 'identities'):
            for sid, ver in field.identities():
                if int(sid) < 0:
                    obj_id = lc_store.obj_by_uid.get(-int(sid))
                    if obj_id:
                        pinned_refs.append(VersionRef(obj_id, int(ver), pin_mode='pinned'))

    wait_var = f'reply:{aid}'
    provenance = {
        'action_id': aid,
        'decision_id': str(getattr(plan, 'decision_id', '')),
        'actor_id': str(getattr(plan, 'actor_id', 'mengli')),
        'recipients': list(rec_ids),
        'issued_version': 1,
        'require_verified_receipt': True,
        'open_call_ref': f'open_call:{aid}',
    }
    term = Bind(
        Var(wait_var, port='external:response'),
        '_reply',
        Primitive('settle_open_action_reply', (Var('_call_spec'), Var('_reply'))),
        bind_mode='monadic',
        port='decision',
    )
    res = eval_term(
        term,
        {
            '_call_spec': call_spec,
            '_external_wait_vars': [wait_var],
            '_open_provenance': provenance,
        },
    )
    if res.status != OutcomeStatus.AWAITING_EXTERNAL or not isinstance(res.continuation, ContinuationVal):
        raise RuntimeError(f'freeze_open_action_call expected AWAITING_EXTERNAL, got {res.status}')

    # Deduplicate pinned refs while keeping deterministic order.
    seen_r: set[tuple[str, int, str]] = set()
    uniq_refs = []
    for r in pinned_refs:
        rk = (r.obj_id, int(r.version), r.pin_mode)
        if rk not in seen_r:
            seen_r.add(rk)
            uniq_refs.append(r)
    cont = _dc_replace(res.continuation, version_refs=tuple(uniq_refs))

    obj_id = f'open_call:{aid}'
    if store is not None and aid in store.actions:
        store.actions[aid] = _dc_replace(store.actions[aid], open_call_ref=obj_id, open_call_version=1)

    if archive is not None and lc_store is not None and canonical_lifecore(archive) and _archive_is_writable(archive):
        clock_now = int(getattr(getattr(model, 'memory', None), 'clock', 0))
        holder_cl = ClosureVal(
            param='_reply',
            body=term,
            captured_env={'open_continuation': cont},
            version_refs=cont.version_refs,
            obj_id=obj_id,
            version=1,
        )
        obj = lc_store.register(
            obj_id,
            holder_cl,
            lifecycle=LifecycleState(support_state='supported', call_worth='callable', residency='hot', parent_refs=cont.version_refs),
            version=1,
            metadata={'kind': 'open_action_call', 'action_id': aid, 'recipients': list(rec_ids)},
        )
        persist_lifecore_object(archive, obj, clock=clock_now)
    return cont


def load_open_action_call(pending: dict | None, archive=None):
    """Load a persisted ContinuationVal from a pending dispatch entry or SQLite open_call head."""
    from scripts.ib_local.lifecore_exec import ContinuationVal, value_from_dict

    if not isinstance(pending, dict):
        return None
    raw_cont = pending.get('open_call')
    if isinstance(raw_cont, ContinuationVal):
        return raw_cont
    if isinstance(raw_cont, dict) and raw_cont.get('__cont__'):
        return value_from_dict(raw_cont)
    ref_id = pending.get('open_call_ref') or (
        f"open_call:{pending['action_id']}" if pending.get('action_id') else None
    )
    if ref_id and archive is not None:
        from scripts.ib_local.lifecore_change import get_lifecore_store, hydrate_lifecore_object

        store = get_lifecore_store(archive)
        obj = store.records.get(ref_id)
        if obj is None and getattr(archive, 'db', None) is not None:
            obj = hydrate_lifecore_object(archive, store, ref_id)
        if obj is not None:
            loaded = obj.closure.captured_env.get('open_continuation')
            if isinstance(loaded, ContinuationVal):
                return loaded
    return None


def mark_open_action_call_settled(
    archive,
    action_id: str,
    *,
    event_id: str | None = None,
    responder: str | None = None,
    successor_summary: dict | None = None,
    clock: int = 0,
):
    """Transition settled `open_call:<action_id>` to warm history once facts are committed."""
    if archive is None:
        return None
    from scripts.ib_local.lifecore_change import (
        _archive_is_writable,
        canonical_lifecore,
        commit_lifecore_change,
        get_lifecore_store,
        hydrate_lifecore_object,
    )
    from scripts.ib_local.lifecore_exec import EditSpec

    if not (canonical_lifecore(archive) and _archive_is_writable(archive)):
        return None
    store = get_lifecore_store(archive)
    obj_id = f'open_call:{action_id}'
    obj = store.records.get(obj_id)
    if obj is None and getattr(archive, 'db', None) is not None:
        obj = hydrate_lifecore_object(archive, store, obj_id)
    if obj is None or obj.lifecycle.residency != 'hot':
        return obj
    edit = EditSpec(
        target_id=obj_id,
        source_version=int(obj.version),
        edit_kind='update_lifecycle',
        payload={'support_state': 'supported', 'call_worth': 'deferred_uneconomical', 'residency': 'warm'},
    )
    return commit_lifecore_change(
        archive,
        store,
        edit,
        clock=int(clock),
        outcome_info={'event_id': event_id, 'responder': responder, **(successor_summary or {})},
    )


def _measured_response(store, event, action_id, issued):
    from scripts.ib_local.event_world_ledger import verify_external_reply_receipt

    ok, _reason = verify_external_reply_receipt(
        store,
        event_id=event.event_id,
        action_id=action_id,
        expected_recipients=issued['recipients'],
        actor_id='mengli',
        issued_version=1,
        learner_id='shared_contact',
        require_unused=True,
    )
    if ok:
        key = (event.event_id, action_id, 'shared_contact', 1)
        return key, issued, event.producer_id, event.payload_bytes
    return None


def awaiting_settlement(store, pending):
    issued = pending.get('shared_contact')
    return issued is not None and any(
        _measured_response(store, event, pending['action_id'], issued) is not None
        for event in store.events.values())


def completed(store, batch, pending):
    contracts = {p['action_id']: p['shared_contact'] for p in pending if p.get('shared_contact') is not None}
    if not contracts:
        return []
    # A stream can close after the last payload byte has already been read.
    # Start with fresh spans, then the owning provider's completed events.
    relevant = dict.fromkeys(span.event_id for span in batch.spans if span.exposure_kind == 'first_exposure')
    for job in store.jobs.values():
        if job.action_id in contracts and job.status == 'completed':
            relevant.update(dict.fromkeys(job.result_event_ids))
    result = []
    for eid in relevant:
        event = store.events.get(eid)
        if event is None or len(event.reply_to_action_ids) != 1:
            continue
        action_id, = event.reply_to_action_ids
        if action_id in contracts:
            item = _measured_response(store, event, action_id, contracts[action_id])
            if item is not None:
                result.append(item)
    return result


@torch.no_grad()
def _contrast_telemetry(engine, store, issued, responder, y: torch.Tensor, arrival_mse: float):
    """In the exact same issued context, measure read-only word and recipient contrasts without gradients."""
    words_alt = None
    rec_alt = None
    if store is not None:
        if len(issued.get('words', b'')) >= 12:
            for act in reversed(list(store.actions.values())):
                if (act.actor_id == 'mengli' and len(act.payload_bytes) >= 12
                        and act.payload_bytes != issued['words']):
                    words_alt = act.payload_bytes
                    break
        candidates = [oid for oid in sorted(store.objects) if oid != responder and oid != 'mengli']
        if responder != 'mother' and 'mother' in candidates:
            rec_alt = 'mother'
        elif responder != 'book' and 'book' in candidates:
            rec_alt = 'book'
        elif candidates:
            rec_alt = candidates[0]
    pred_w = (forecast(engine, issued, issued['recipients'], words_alt,
                       issued['references'], responder=responder)
              if words_alt is not None else None)
    pred_r = (forecast(engine, issued, (rec_alt,), issued['words'],
                       issued['references'], responder=rec_alt)
              if rec_alt is not None else None)
    swap_words_mse = None if pred_w is None else float(F.mse_loss(pred_w.float(), y.float()))
    swap_recipient_mse = None if pred_r is None else float(F.mse_loss(pred_r.float(), y.float()))
    word_contrast = None if swap_words_mse is None else swap_words_mse - arrival_mse
    recipient_contrast = None if swap_recipient_mse is None else swap_recipient_mse - arrival_mse
    return swap_words_mse, swap_recipient_mse, word_contrast, recipient_contrast


UNPAIRED_TRUNK_MASS = 0.02
PAIRED_DIFF_WEIGHT = 0.25
LATENT_WORD_DIFF_MIN_COS = 0.65


def _encode_donor(store, action_id, issued, responder, y: torch.Tensor, *, obs_embed: torch.Tensor | None = None) -> dict:
    aid = str(action_id)
    act = None if store is None else store.actions.get(aid)
    return dict(
        action_id=aid,
        actor_id=('mengli' if act is None else str(act.actor_id)),
        dispatched_at=(None if act is None else float(act.dispatched_at)),
        parent_ids=([] if act is None else [str(p) for p in act.parent_context_event_ids]),
        observed_hex=bytes(issued['observed']).hex(),
        obs_embed=(None if obs_embed is None else obs_embed.detach().float().cpu().reshape(-1).tolist()),
        anchors=[[int(s), int(v)] for s, v in issued.get('anchors', ())],
        recipients=[str(r) for r in issued['recipients']],
        words_hex=bytes(issued['words']).hex(),
        references_hex=[bytes(ref).hex() for ref in issued.get('references', ())],
        responder=str(responder),
        target=y.detach().float().cpu().reshape(-1).tolist(),
    )


def _decode_donor(donor: dict, ref_y: torch.Tensor):
    receipt = dict(
        observed=bytes.fromhex(donor['observed_hex']),
        anchors=tuple((int(s), int(v)) for s, v in donor.get('anchors', ())),
    )
    recipients = tuple(str(r) for r in donor['recipients'])
    words = bytes.fromhex(donor['words_hex'])
    references = tuple(bytes.fromhex(h) for h in donor.get('references_hex', ()))
    responder = str(donor['responder'])
    d_y = torch.tensor(donor['target'], device=ref_y.device, dtype=ref_y.dtype).view_as(ref_y)
    return receipt, recipients, words, references, responder, d_y


def _match_shared_donor(
    engine,
    store,
    donors: list[dict],
    action_id: str,
    issued: dict,
    responder: str,
    *,
    obs_embed: torch.Tensor | None = None,
) -> tuple[dict, bytes | None, str, float, float] | None:
    """Match one ceteris-paribus causal donor across exact word_diff, responder_diff, or latent word_diff."""
    if not donors:
        return None
    cur_aid = str(action_id)
    cur_rec = str(responder)
    cur_words_hex = bytes(issued['words']).hex()
    cur_obs = bytes(issued['observed'])
    cur_obs_hex = cur_obs.hex()
    has_refs = bool(issued.get('references'))
    act = None if store is None else store.actions.get(cur_aid)
    w_limit = width(engine)
    for donor in reversed(donors):
        d_rec = str(donor.get('responder', ''))
        d_words_hex = str(donor.get('words_hex', ''))
        d_obs_hex = str(donor.get('observed_hex', ''))
        if d_rec == cur_rec and d_words_hex != cur_words_hex:
            donor_parents = set(donor.get('parent_ids') or ())
            if act is not None and act.parent_context_event_ids and donor_parents:
                d_time = donor.get('dispatched_at')
                before = float(act.dispatched_at) if d_time is None else min(float(act.dispatched_at), float(d_time))
                for parent in reversed(act.parent_context_event_ids):
                    if parent in donor_parents:
                        cond = observed_context(store, (parent,), act.actor_id, w_limit, before=before)
                        if cond:
                            return donor, cond, 'word_diff', 1.0, 1.0
            if cur_obs and d_obs_hex == cur_obs_hex:
                return donor, cur_obs, 'word_diff', 1.0, 1.0
        elif d_rec != cur_rec and (
            str(donor.get('action_id', '')) == cur_aid
            or (cur_obs and d_obs_hex == cur_obs_hex and d_words_hex == cur_words_hex)
        ):
            shared_obs = cur_obs if cur_obs else bytes.fromhex(d_obs_hex)
            if shared_obs or has_refs:
                return donor, shared_obs, 'responder_diff', 1.0, 1.0
    if obs_embed is not None and cur_words_hex:
        cur_vec = obs_embed.detach().float().reshape(-1).cpu()
        best_sim = LATENT_WORD_DIFF_MIN_COS
        best_donor = None
        for donor in reversed(donors):
            if str(donor.get('responder', '')) != cur_rec:
                continue
            d_words_hex = str(donor.get('words_hex', ''))
            if not d_words_hex or d_words_hex == cur_words_hex:
                continue
            d_vec_raw = donor.get('obs_embed')
            if not d_vec_raw:
                continue
            d_vec = torch.tensor(d_vec_raw, dtype=cur_vec.dtype)
            if d_vec.numel() != cur_vec.numel():
                continue
            sim = float(F.cosine_similarity(cur_vec[None, :], d_vec[None, :], dim=-1).item())
            if sim >= LATENT_WORD_DIFF_MIN_COS and (best_donor is None or sim > best_sim):
                best_sim = sim
                best_donor = donor
        if best_donor is not None:
            scale = min(1.0, max(0.1, (best_sim - LATENT_WORD_DIFF_MIN_COS) / (1.0 - LATENT_WORD_DIFF_MIN_COS)))
            return best_donor, None, 'word_diff_latent', scale, best_sim
    return None


def add_gradients(engine, items):
    """Accumulate factual outcome MSE plus shared-parent same-responder causal difference coupling."""
    rows = []
    world_obj = getattr(engine, 'world', None)
    store = getattr(getattr(world_obj, 'event_world_v21', None), 'store', None)
    ledger = ensure_horizon_ledger(engine)
    cur_ext_bytes = int((getattr(engine, 'alif_executive_state', None) or {}).get('total_external_bytes', 0))
    encoder_ids = {id(p) for p in engine.model.encoder.parameters()}
    trunk = {id(p) for p in engine.model.body.base.layers.parameters()}
    for key, issued, responder, payload in items:
        y = target(engine, payload)
        with torch.no_grad():
            obs_embed = (
                None if not issued.get('observed')
                else F.normalize(target(engine, issued['observed']).detach().float().reshape(-1), dim=0, eps=1e-6)
            )
        weight = float(engine.outcome_weight) / len(items)
        matched = _match_shared_donor(
            engine, store, ledger['last_donor'], key[1], issued, responder, obs_embed=obs_embed,
        )
        pair_axis = None
        pair_similarity = None
        if matched is not None:
            donor, shared_obs, pair_axis, pair_scale, pair_similarity = matched
            d_receipt, d_rec, d_words, d_refs, d_resp, d_y = _decode_donor(donor, y)
            if shared_obs is not None:
                p_receipt = dict(issued, observed=shared_obs)
                q_receipt = dict(d_receipt, observed=shared_obs)
            else:
                p_receipt = issued
                q_receipt = d_receipt
            diff_weight = PAIRED_DIFF_WEIGHT * float(pair_scale)
            with torch.no_grad():
                p0 = forecast(engine, p_receipt, issued['recipients'], issued['words'],
                              issued['references'], responder=responder)
                q0 = forecast(engine, q_receipt, d_rec, d_words, d_refs, responder=d_resp)
                observe_preview_carrier(engine, p_receipt, issued['recipients'], issued['words'],
                                        issued['references'], responder, p0)
                observe_preview_carrier(engine, q_receipt, d_rec, d_words, d_refs, d_resp, q0)
                if bytes(p_receipt['observed']) == bytes(issued['observed']):
                    arrival_mse = float(F.mse_loss(p0.float(), y.float()))
                else:
                    pred_issued = forecast(engine, issued, issued['recipients'], issued['words'],
                                           issued['references'], responder=responder)
                    arrival_mse = float(F.mse_loss(pred_issued.float(), y.float()))
                    observe_preview_carrier(engine, issued, issued['recipients'], issued['words'],
                                            issued['references'], responder, pred_issued)
            with _activation_factory.get()():
                p_pred = forecast(engine, p_receipt, issued['recipients'], issued['words'],
                                  issued['references'], responder=responder)
                loss_1 = F.mse_loss(p_pred.float(), y.float()) + diff_weight * F.mse_loss(
                    p_pred.float() - q0.float(), y.float() - d_y.float())
            gradients_1 = torch.autograd.grad(0.5 * weight * loss_1, engine.params, allow_unused=True)
            with _activation_factory.get()():
                q_pred = forecast(engine, q_receipt, d_rec, d_words, d_refs, responder=d_resp)
                loss_2 = F.mse_loss(q_pred.float(), d_y.float()) + diff_weight * F.mse_loss(
                    q_pred.float() - p0.float(), d_y.float() - y.float())
            gradients_2 = torch.autograd.grad(0.5 * weight * loss_2, engine.params, allow_unused=True)
        else:
            with _activation_factory.get()():
                pred = forecast(engine, issued, issued['recipients'], issued['words'],
                                issued['references'], responder=responder)
                mse_pos = F.mse_loss(pred.float(), y.float())
            with torch.no_grad():
                observe_preview_carrier(engine, issued, issued['recipients'], issued['words'],
                                        issued['references'], responder, pred.detach())
            arrival_mse = float(mse_pos.detach())
            raw_grads = torch.autograd.grad(weight * mse_pos, engine.params, allow_unused=True)
            gradients_1 = [
                None if g is None else (g if id(p) in encoder_ids else UNPAIRED_TRUNK_MASS * g)
                for p, g in zip(engine.params, raw_grads, strict=True)
            ]
            gradients_2 = None
        total = 0.0
        for idx, parameter in enumerate(engine.params):
            g1 = gradients_1[idx]
            g2 = None if gradients_2 is None else gradients_2[idx]
            if g1 is None and g2 is None:
                continue
            combined = g1 if g2 is None else (g2 if g1 is None else (g1 + g2))
            if id(parameter) in trunk:
                total += float(combined.detach().float().square().sum())
            if parameter.grad is None:
                parameter.grad = combined
            else:
                parameter.grad.add_(combined)
        swap_words_mse, swap_recipient_mse, word_contrast, recipient_contrast = _contrast_telemetry(
            engine, store, issued, responder, y, arrival_mse)
        ledger['last_donor'].append(_encode_donor(store, key[1], issued, responder, y, obs_embed=obs_embed))
        del ledger['last_donor'][:-32]
        prior = issued.get('previews', {}).get(responder)
        issue_mse = None if prior is None else float(F.mse_loss(prior.to(y), y))
        perspective_revision = None if issue_mse is None else issue_mse - arrival_mse
        packet_bytes = len(packet(issued, issued['recipients'], issued['words'],
                                  issued['references'], responder=responder))
        sequence = issued.get('body_sequence')
        age = None if (sequence is None or store is None) else store.clocks.body_seq - sequence
        prospect = ledger['pending'].pop(str(key[1]), None)
        issued_ext = issued.get('issued_ext_bytes', None if prospect is None else prospect.get('issued_ext_bytes'))
        span_bytes = max(0, cur_ext_bytes - int(cur_ext_bytes if issued_ext is None else issued_ext))
        ledger['reconciled'].append(dict(
            event_id=key[0],
            action_id=key[1],
            responder=responder,
            donor_paired=bool(matched is not None),
            pair_axis=pair_axis,
            pair_similarity=pair_similarity,
            span_bytes=span_bytes,
            elapsed_boundaries=age,
            issue_mse=issue_mse,
            arrival_mse=arrival_mse,
            perspective_revision=perspective_revision,
            swap_words_mse=swap_words_mse,
            swap_recipient_mse=swap_recipient_mse,
            word_contrast=word_contrast,
            recipient_contrast=recipient_contrast,
            later_uses=[],
        ))
        del ledger['reconciled'][:-64]
        rows.append(dict(issue_mse=issue_mse,
                         elapsed_boundaries=age, span_bytes=span_bytes,
                         donor_paired=bool(matched is not None),
                         pair_axis=pair_axis,
                         pair_similarity=pair_similarity,
                         perspective_revision=perspective_revision,
                         condition_bytes=packet_bytes,
                         activation_chunks=(packet_bytes+width(engine)-1)//width(engine),
                         event_id=key[0], action_id=key[1], responder=responder,
                         mse=arrival_mse,
                         swap_words_mse=swap_words_mse,
                         swap_recipient_mse=swap_recipient_mse,
                         word_contrast=word_contrast,
                         recipient_contrast=recipient_contrast,
                         trunk_grad_norm=float(total) ** .5,
                         target_bytes=len(payload)))
    return rows


def learn_peer_scaffolds(engine, store) -> list[dict]:
    """Use completed peer turns from observational_dialogue as low-weight usable-expression priors."""
    max_words = min(96, int(getattr(engine, 'max_utterance', 128)))
    w_limit = width(engine)
    for ev in reversed(list(store.events.values())):
        if ev.metadata.get('channel') != 'observational_dialogue':
            continue
        eid = ev.event_id
        if store.cursors.get(('mengli', eid), 0) != len(ev.payload_bytes):
            continue
        key = (eid, 'observational_dialogue', 'peer_expression_scaffold', 1)
        if key in store.applied_credit_keys:
            continue
        transitions = ev.metadata.get('source_transitions') or ()
        payload = ev.payload_bytes
        turns: list[bytes] = []
        for i, tr in enumerate(transitions):
            start = int(tr.get('mask_end', tr.get('offset', 0)))
            end = int(transitions[i + 1]['offset']) if i + 1 < len(transitions) else len(payload)
            turns.append(payload[start:end].strip())
        chosen_idx = None
        fallback_idx = None
        for i in range(1, len(turns)):
            body = turns[i]
            if not (12 <= len(body) <= max_words):
                continue
            try:
                text = body.decode('utf-8')
            except UnicodeDecodeError:
                continue
            if not any(('a' <= ch <= 'z') or ('A' <= ch <= 'Z') for ch in text):
                continue
            if '?' in text:
                chosen_idx = i
                break
            if fallback_idx is None and text.endswith(('.', '!', '?')):
                fallback_idx = i
        pick = chosen_idx if chosen_idx is not None else fallback_idx
        if pick is None:
            store.applied_credit_keys.add(key)
            return []
        prev_bodies = [b for b in turns[max(0, pick - 3):pick] if b]
        if not prev_bodies:
            store.applied_credit_keys.add(key)
            return []
        observed = b'\n'.join(b'mother: ' + b for b in prev_bodies)[-w_limit:]
        observed = observed.decode('utf-8', 'ignore').encode('utf-8')
        words = turns[pick]
        if not observed or not words:
            store.applied_credit_keys.add(key)
            return []
        receipt = dict(observed=observed, anchors=(), recipients=('mother',), words=words)
        coeff = 0.025 * float(engine.outcome_weight) / len(words)
        meta = dict(event_id=eid, turn_index=pick, recipients=('mother',), bytes=len(words),
                    is_question=(b'?' in words))
        rows = train_expressions(engine, [(key, receipt, coeff, meta)])
        with torch.no_grad():
            for row in rows:
                row['shared_expression_logp_after'] = float(expression_logp(engine, receipt))
        return rows
    return []
