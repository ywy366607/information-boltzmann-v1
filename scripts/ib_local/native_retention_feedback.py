"""Arrived language use revises the existing bounded retention evidence.

Cut one versioned identity from the actual co-evolving workset and deep read,
then replay the same finite observation from its same physical start. This is
current read-use credit, not original-write return or a new actor reward.
"""
from contextlib import contextmanager, nullcontext
import math
import time

import torch
from torch.nn import functional as F

from scripts.ib_local.navigation_read_credit import current_law


MODES = ('off', 'observe', 'apply')


def configure(engine, mode):
    if mode not in MODES:
        raise ValueError('unknown native retention feedback mode')
    m = engine.model.memory
    if mode != 'off' and (not hasattr(engine.model.body, 'coevolution') or
            not m.consolidation_enabled or m.consolidation_rule != 'utility'):
        raise ValueError('native feedback requires the existing co-evolving utility body')
    engine.native_retention_feedback_mode = mode


@contextmanager
def without_identity(model, slot, version):
    """Remove use, not stored content; never refill the fixed read candidates."""
    memory, field = model.memory, model.body.coevolution
    previous = getattr(memory, '_retention_excluded', None)
    valid = field.valid
    memory._retention_excluded = (slot, version)
    # Replace the buffer reference, not its storage: the real backward may
    # still hold the original mask. Each workspace evolves independently.
    field.valid = valid & ~((field.slots_id == slot) & (field.versions == version))
    try:
        yield
    finally:
        field.valid = valid
        if previous is None:
            del memory._retention_excluded
        else:
            memory._retention_excluded = previous


def language_loss(logits, targets, mask=None):
    error = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction='none')
    if mask is None:
        return 10*error.mean()
    weight = mask.reshape(-1).to(error.dtype)
    return 10*(error*weight).sum()/weight.sum().clamp_min(1)


@torch.no_grad()
def measure(engine, ids, targets, start, logp, diagnostics, mask=None, *, stream_start=None):
    mode = getattr(engine, 'native_retention_feedback_mode', 'off')
    if mode == 'off':
        return
    from scripts.ib_local import phase_coupled_rhythm
    if not phase_coupled_rhythm.allow_swr_measure(engine):
        return
    model, m = engine.model, engine.model.memory
    field = model.body.coevolution
    candidates = {}
    for slot, version in field.identities():
        if slot >= 0:
            if slot < m.capacity and bool(m.occupied[slot]) and int(m.read_credit_version[slot]) == version:
                candidates[slot, version] = int(m.clock - m.last_write[slot])
        else:
            obj = current_law(m, slot, version)
            if obj is not None:
                candidates[slot, version] = int(m.clock) - int(obj.metadata.get("created_clock", m.clock))
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
    began = time.perf_counter()
    observations = []
    # Forward bridge is the same physical input as MomentumBody.objective;
    # this replay has no gradient receipt and never writes S/P or a world.
    if hasattr(model, 'head_coupling'):
        from scripts.ib_local.adaptive_hamiltonian import bridge_state
        start = bridge_state(model, start)
    devices = [ids.device] if ids.is_cuda else []
    # Parameters and stored facts are fixed for this withdrawal panel. Only
    # validity and version masks change; those are applied after projection.
    scope = nullcontext()
    decision = getattr(engine, 'decision', None)
    if ids.shape[1] > 1 and hasattr(decision, '_decode_context'):
        decision._refresh_projections()
        scope = decision._decode_context()
    with torch.random.fork_rng(devices=devices), scope:
        width = 1 if stream_start is not None else getattr(engine, 'native_replay_batch_size', 1)

        def predict():
            if stream_start is None:
                return model.predict(ids, start, logp)[0]
            from copy import copy
            from scripts.ib_local.hnet_chunking import hnet_step_scope
            with hnet_step_scope(model, copy(stream_start)):
                return model.predict(ids, start, logp)[0]

        reuse = getattr(engine, 'native_replay_reuse_actual', False)
        if reuse:
            # world_learning_cycle calls measure immediately after objective,
            # before _advance or any write. The actual logits are this exact
            # body/input/question map, already evaluated with live derivatives.
            logits = diagnostics['logits'].detach()
            error = None
        elif width > 1:
            from scripts.ib_local.native_replay_batch import logits as replay_logits
            cuts = replay_logits(engine, ids, start, logp, [(-1,-1), *candidates], batch_size=width)
            logits = next(cuts)
        else:
            logits = predict()
        if not reuse:
            error = float((logits-diagnostics['logits'].detach()).abs().max())
            torch.testing.assert_close(logits, diagnostics['logits'].detach(), rtol=2e-4, atol=2e-5)
        factual = float(language_loss(logits, targets, mask))
        def serial():
            for slot, version in candidates:
                with without_identity(model, slot, version):
                    cut = predict()
                yield cut
        if width > 1 and reuse:
            from scripts.ib_local.native_replay_batch import logits as replay_logits
            cuts = replay_logits(engine, ids, start, logp, list(candidates), batch_size=width)
        elif width <= 1:
            cuts = serial()
        for (slot,version), cut in zip(candidates, cuts):
            without = float(language_loss(cut, targets, mask))
            observations.append(dict(slot=slot, version=version, benefit=without-factual,
                age_bytes=candidates[slot, version]))
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
    diagnostics['retention_feedback'] = dict(mode=mode, observations=observations,
        factual_language_loss=factual, replay_logit_max_error=error,
        seconds=time.perf_counter()-began, scope='arrived external language, fixed coevolving workset',
        candidates=len(candidates), units='10*nats/byte', settled=False)
    if reuse:
        diagnostics['retention_feedback']['factual_source'] = 'actual objective logits before learning update'


def combine(receipts):
    """One retention settlement for the byte-weighted evidence of one read."""
    weight = sum(n for _, n in receipts)
    if not weight:
        return None
    joint = {}
    for receipt, n in receipts:
        for item in receipt['observations']:
            key = item['slot'], item['version']
            if key not in joint:
                joint[key] = dict(item, benefit=0.)
            joint[key]['benefit'] += (n / weight) * item['benefit']
    return dict(receipts[-1][0], observations=list(joint.values()), candidates=len(joint),
                factual_language_loss=sum(r['factual_language_loss'] * n for r, n in receipts) / weight,
                seconds=sum(r['seconds'] for r, _ in receipts))


def _law_retention(memory, obj):
    store = memory._lifecore_store_ref
    stats = store.usage_stats.get(obj.obj_id, {})
    if stats.get("retention_version") == obj.version:
        return stats.get("retention_moments", (0.0, 0.0, 0))
    return 0.0, 0.0, 0


def law_preference(memory, obj, *, fallback=0.0):
    first, second, steps = _law_retention(memory, obj)
    if not steps:
        return fallback
    b1, b2 = memory.read_credit_betas
    eps = memory.read_credit_eps
    unbiased_first = first / max(eps, 1 - b1 ** steps)
    unbiased_second = second / max(eps, 1 - b2 ** steps)
    return math.tanh(unbiased_first / (math.sqrt(unbiased_second) + eps))


def settle(engine, diagnostics):
    receipt = diagnostics.get('retention_feedback')
    if receipt is None:
        return
    if receipt['settled']:
        raise RuntimeError('native retention feedback already settled')
    from scripts.ib_local.experience_consolidation import (
        bounded_preference, retention_moments, settle_retention_utility,
    )
    from scripts.ib_local.lifecore_change import active_causal_lineage, record_lineage_event, update_lifecore_usage

    lin = active_causal_lineage()
    m = engine.model.memory
    observations = receipt['observations']
    episodes = [item for item in observations if item["slot"] >= 0]
    before = bounded_preference(m)
    apply = receipt['mode'] == 'apply'
    result = settle_retention_utility(m, episodes) if apply else dict(records=0, stale=0, diagnostic_only=True)
    after = bounded_preference(m)
    for item in episodes:
        slot = item['slot']
        item.update(preference_before=float(before[slot]), preference_after=float(after[slot]))
    accepted_laws = 0
    for item in observations:
        slot, version = item["slot"], item["version"]
        if slot >= 0:
            continue
        obj = current_law(m, slot, version)
        if obj is None:
            result["stale"] += 1
            continue
        before_law = law_preference(m, obj)
        if apply:
            value = float(item["benefit"])
            if not math.isfinite(value):
                raise FloatingPointError("nonfinite observed law retention utility")
            first, second, steps = _law_retention(m, obj)
            first, second = retention_moments(first, second, value, m.read_credit_betas)
            update_lifecore_usage(
                getattr(m, "_lifecore_archive_ref", None), m._lifecore_store_ref, obj.obj_id,
                clock=int(m.clock), extra_updates={
                    "retention_version": version, "retention_moments": (first, second, steps + 1),
                    **({"last_experience_id": lin["experience_id"]} if lin is not None else {}),
                },
            )
            accepted_laws += 1
        item.update(law_id=obj.obj_id, preference_before=before_law,
                    preference_after=law_preference(m, obj))
    receipt.update(result, law_records=accepted_laws, settled=True)
    if lin is not None:
        record_lineage_event(
            m,
            kind="retention_feedback",
            detail={"law_records": accepted_laws, "episode_records": len(episodes)},
        )
