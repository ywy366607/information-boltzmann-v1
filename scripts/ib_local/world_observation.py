"""Actual membrane bytes, frozen suffix scores, and observed response endpoints."""
from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from scripts.ib_local.navigation_live_witness import frozen_table_logp


@dataclass(frozen=True)
class StreamPiece:
    source: str
    start: int
    end: int
    probe_start: int | None = None
    probe_end: int | None = None
    event_id: str | None = None
    mask_spans: tuple[tuple[int, int], ...] = ()
    exposure_kind: str = 'first_exposure'


INTERACTIVE_SOURCES = ('mother', 'parent', 'tool', 'object')


def observed_pieces_from_spans(batch) -> tuple[np.ndarray, list[StreamPiece]]:
    """Build single-port learning pieces strictly from a `MembraneBatch`'s event spans.

    Never stitches across distinct events/sources; handles empty batches cleanly without padding.
    """
    data = np.asarray(batch.payload, dtype=np.uint8)
    if len(data) == 0 or not getattr(batch, 'spans', ()):
        return data, []
    pieces: list[StreamPiece] = []
    for sp in batch.spans:
        s, e = int(sp.byte_start), int(sp.byte_end)
        if e <= s:
            continue
        unmasked_start = s
        for ms, me in sorted(sp.mask_spans):
            if int(ms) <= unmasked_start < int(me):
                unmasked_start = min(e, int(me))
        unmasked_len = e - unmasked_start
        if e - s == 1 or unmasked_len < 2:
            pieces.append(StreamPiece(
                source=str(sp.producer_id), start=s, end=e,
                event_id=sp.event_id, mask_spans=sp.mask_spans, exposure_kind=sp.exposure_kind,
            ))
        else:
            middle = unmasked_start + unmasked_len // 2
            pieces.append(StreamPiece(
                source=str(sp.producer_id), start=s, end=middle,
                probe_start=middle, probe_end=e,
                event_id=sp.event_id, mask_spans=sp.mask_spans, exposure_kind=sp.exposure_kind,
            ))
            pieces.append(StreamPiece(
                source=str(sp.producer_id), start=middle, end=e,
                event_id=sp.event_id, mask_spans=sp.mask_spans, exposure_kind=sp.exposure_kind,
            ))
    if pieces and (pieces[0].start != 0 or pieces[-1].end != len(data)):
        raise ValueError('membrane span partition does not match payload boundaries')
    return data, pieces


def observed_pieces(response, continuation, info):
    """Partition only actual observations, preserving every byte and its order."""
    if isinstance(info, dict) and info.get('membrane_batch') is not None:
        return observed_pieces_from_spans(info['membrane_batch'])
    data = np.concatenate((response, continuation)).astype(np.uint8, copy=False)
    src = info.get('source')
    is_interactive = src in INTERACTIVE_SOURCES
    mother = int(info.get('mother_bytes', 0)) if is_interactive else 0
    if not 0 <= mother <= len(response):
        raise ValueError('invalid actual caregiver boundary')
    fg_role = str(src) if is_interactive else 'mother'
    env_prefix = int(info.get('envelope_prefix_bytes', 0) or 0) if is_interactive else 0
    ranges = [(fg_role, 0, mother), ('ambient', mother, len(data))]
    pieces = []
    for source, start, end in ranges:
        if start == end:
            continue
        if end-start == 1:
            pieces.append(StreamPiece(source, start, end))
        elif start == 0 and is_interactive and 0 < env_prefix < end and (end - env_prefix) >= 2:
            middle = env_prefix + (end - env_prefix) // 2
            pieces.extend((StreamPiece(source, start, middle, middle, end),
                           StreamPiece(source, middle, end)))
        else:
            middle = start+(end-start)//2
            pieces.extend((StreamPiece(source, start, middle, middle, end),
                           StreamPiece(source, middle, end)))
    if not pieces or pieces[0].start != 0 or pieces[-1].end != len(data):
        raise ValueError('actual observation stream is incomplete')
    return data, pieces


def settle_sources(readings):
    """Product-of-source geometric score, reported in nats/byte per source.

    Equal source roles, rather than a manually tuned mother/background weight.
    Within each source all scored suffix bytes contribute once. A singleton
    source has no future sample and is explicitly unavailable, never zero gain.
    """
    valid = [r for r in readings if r['bytes'] > 0]
    if not valid or not all(np.isfinite(r['pre']) and np.isfinite(r['post']) for r in valid):
        raise ValueError('finite, genuinely scored future observations required')
    return float(np.mean([r['pre']-r['post'] for r in valid]))


def settle_sources_by_event(readings, *, allow_empty: bool = False) -> float:
    """Aggregate scored bytes within each `event_id` first so re-chunking never creates a 2nd reward."""
    valid = [r for r in readings if r.get('bytes', 0) > 0]
    if not valid:
        if allow_empty:
            return 0.0
        raise ValueError('finite, genuinely scored future observations required')
    if not all(np.isfinite(r['pre']) and np.isfinite(r['post']) for r in valid):
        raise ValueError('non-finite prediction score in readings')
    grouped: dict[str, tuple[float, int]] = {}
    for idx, r in enumerate(valid):
        key = str(r.get('event_id') or f'__src:{r.get("source", idx)}:{idx}')
        diff = float(r['pre'] - r['post'])
        b = int(r['bytes'])
        prev_sum, prev_b = grouped.get(key, (0.0, 0))
        grouped[key] = (prev_sum + diff * b, prev_b + b)
    per_event = [s / b for s, b in grouped.values() if b > 0]
    return float(np.mean(per_event)) if per_event else 0.0


def predict_score(engine, raw, state, logp):
    from scripts.ib_local.hnet_chunking import HNetStepState, hnet_step_scope

    ids = torch.as_tensor(raw[:-1].astype(np.int64), device=engine.device)[None]
    target = torch.as_tensor(raw[1:].astype(np.int64), device=engine.device)[None]
    with torch.no_grad():
        width = getattr(engine, 'training_chunk_bytes', 0) or ids.shape[1]
        total = ids.new_zeros((), dtype=torch.float32)
        state = state.detach()
        stream = HNetStepState()
        stream.observation_length = ids.shape[1]
        scope = hnet_step_scope(engine.model, stream) if ids.shape[1] > width else nullcontext()
        with scope:
            for start in range(0, ids.shape[1], width):
                window = slice(start, start + width)
                logits, state, _ = engine.model.predict(ids[:, window], state, logp[:, window])
                total = total + F.cross_entropy(logits.flatten(0, 1), target[:, window].flatten(), reduction='sum')
        return float(total / target.numel())



def read_endpoint(engine, last_byte, next_state):
    from scripts.ib_local.language_action import peek
    with torch.no_grad():
        ids = torch.as_tensor([[int(last_byte)]], device=engine.device)
        logp = torch.as_tensor(peek(engine.table, int(last_byte)), device=engine.device)[None, None]
        q = getattr(engine.model, '_question_context', None)
        engine.model._question_context = None
        try:
            _, _, _, endpoint, _ = engine.model.predict_observed(ids, next_state.detach(), logp, decode=False)
        finally:
            engine.model._question_context = q
    return endpoint.reshape(-1, endpoint.shape[-1])[-1].detach().clone()


@torch.no_grad()
def read_isolated_reply(engine, raw):
    """Read the pending byte and the exact linked response from the pre-batch state."""
    from scripts.ib_local.hnet_chunking import HNetStepState, hnet_step_scope

    raw = np.asarray(raw, dtype=np.uint8)
    if not len(raw):
        raise ValueError('empty linked reply')
    ids = np.concatenate((np.asarray([engine.pending], dtype=np.uint8), raw))
    logp = frozen_table_logp(engine.table, ids)
    state = engine.recurrent.detach().clone()
    q = getattr(engine.model, '_question_context', None)
    engine.model._question_context = None
    try:
        width = min(getattr(engine, 'training_chunk_bytes', 0) or engine.model.max_chunk, engine.model.max_chunk)
        stream = HNetStepState()
        stream.observation_length = len(ids)
        scope = hnet_step_scope(engine.model, stream) if len(ids) > width else nullcontext()
        with scope:
            for start in range(0, len(ids), width):
                end = start + width
                x = torch.as_tensor(ids[start:end], device=engine.device, dtype=torch.long)[None]
                lp = torch.as_tensor(logp[start:end], device=engine.device)[None]
                _, state, _, endpoint, _ = engine.model.predict_observed(x, state, lp, decode=False)
    finally:
        engine.model._question_context = q
    return endpoint.reshape(-1, endpoint.shape[-1])[-1].detach().clone()



def observe_piece(engine, directions, ids, target, logp, *, own=None, mask=None):
    """Score one real piece and measure retention in the same observation scope."""
    return bounded_objective(engine, directions, ids, target, logp, own=own, mask=mask, retention=True)


def bounded_objective(engine, directions, ids, target, logp, *, own=None, mask=None, retention=False):
    """Pass one experience through bounded graphs before its existing optimizer step.

    Gradients have a truncated horizon at compute boundaries. State, byte
    weights, experience identity and optimizer cadence continue across them.
    """
    from scripts.ib_local.native_retention_feedback import combine, measure
    from scripts.ib_local.question_language_port import observation_scope
    from scripts.ib_local.hnet_chunking import HNetStepState, hnet_step_scope

    model = engine.model
    length = ids.shape[1]
    width = getattr(engine, 'training_chunk_bytes', 0) or length

    def score(start, end, state, stream=None):
        window = slice(start, end)
        x, y, lp = ids[:, window], target[:, window], logp[:, window]
        part_mask = None if mask is None else mask[:, window]
        scope = (nullcontext() if own is None else
                 observation_scope(model, own, end-start, start=start, total=length))
        with scope:
            args = {} if part_mask is None else {'score_mask': part_mask}
            stream_start = copy(stream) if retention and stream is not None else None
            with hnet_step_scope(model, stream) if stream is not None else nullcontext():
                result = model.objective(x, y, state, lp, directions, **args)
            if retention:
                measure(engine, x, y, state, lp, result[3], part_mask, stream_start=stream_start)
        return result

    if length <= width:
        return score(0, length, engine.recurrent)

    gradients = [None] * len(engine.params)
    features, indices, weights, logits = [], [], [], []
    read_receipts = []
    retention_receipts = []
    scored = float(length if mask is None else mask.sum())
    state = engine.recurrent
    momenta = getattr(model, '_momentum_current', None)
    first_near = None
    mean_latent = 0.
    stream = HNetStepState()
    stream.observation_length = length
    try:
        for start in range(0, length, width):
            end = min(start + width, length)
            loss, state, h, diag = score(start, end, state, stream)
            count = float(end-start if mask is None else mask[:, start:end].sum())
            fraction = count / scored if scored > 0 else (end-start) / length
            if 'retention_feedback' in diag:
                retention_receipts.append((diag['retention_feedback'], count))
            loss = loss * fraction
            mean_latent += float(diag['latent']) * fraction
            features.append(h.detach())
            indices.append(diag['read_slots'].detach())
            weights.append(diag['read_weights'].detach())
            logits.append(diag['logits'].detach())
            if start == 0:
                first_near = getattr(model, '_near_outcome', None)
            if end != length:
                entries = getattr(model.memory, '_read_participation', ())
                all_gradients = torch.autograd.grad(loss, [*engine.params, *(entry.bias for entry in entries)],
                                                    allow_unused=True)
                for i, grad in enumerate(all_gradients[:len(gradients)]):
                    if grad is not None:
                        if gradients[i] is None:
                            gradients[i] = grad.detach()
                        else:
                            gradients[i].add_(grad.detach())
                for entry, grad in zip(entries, all_gradients[len(gradients):], strict=True):
                    entry.bias.grad = grad
                    read_receipts.append(entry)
                del all_gradients
                state = state.detach()
                captured = getattr(model, '_momentum_captured', None)
                if momenta is not None and captured is not None:
                    model._momentum_current = [entry[0].detach() for entry in captured]
                del loss, h, diag
    finally:
        if momenta is not None:
            model._momentum_current = momenta
    if first_near is not None:
        model._near_outcome = first_near
    if read_receipts:
        model.memory._read_participation = read_receipts + model.memory._read_participation
    if retention_receipts:
        diag['retention_feedback'] = combine(retention_receipts)
    diag.update(logits=torch.cat(logits, dim=1), read_slots=torch.cat(indices),
                read_weights=torch.cat(weights), latent=mean_latent,
                _observation_gradients=gradients)
    return loss, state, torch.cat(features), diag
