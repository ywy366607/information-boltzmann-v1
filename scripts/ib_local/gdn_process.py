"""Finite lowering of the reviewed ordinary GDN association process."""
from __future__ import annotations

import torch

from scripts.ib_local.lifecore_exec import (
    Apply, Bind, ClosureVal, EditSpec, Lambda, Pair, Primitive, PrimitiveRegistry,
    ProdTy, Project, TensorTy, Value, Var, VersionRef, stage_edit, value_from_dict,
)


OBJECT_ID = 'lifecore:body:gdn:terminal-association'
LOWERED_GAINS = (0.0, 0.5, 0.75, 1.0)


def _prediction(gain=1.0, *, reassociate=False):
    s, alpha, k = (Project(Project(Var('bindings'), 0), 0),
                   Project(Project(Var('bindings'), 0), 1), Project(Var('bindings'), 1))
    read = Primitive('gdn_read', (s, k))
    if reassociate:
        read = Primitive('gdn_read', (Primitive('mul', (alpha, s)), k))
    else:
        read = Primitive('mul', (alpha, read))
    return Lambda('bindings', Primitive('mul', (Value(gain), read)))


def _body():
    x = Var('contact')
    fields = [Project(x, 0)]
    for _ in range(5):
        x = Project(x, 1)
        fields.append(Project(x, 0))
    s, alpha, beta, k, v, q = fields
    error = Primitive('sub', (v, Apply(Var('prediction'), Pair(Pair(s, alpha), k))))
    proposed = Primitive('add', (Primitive('mul', (alpha, s)),
        Primitive('mul', (beta, Primitive('gdn_outer', (k, Var('error')))))))
    next_s = Primitive('gdn_admit', (proposed, Project(x, 1)))
    return Bind(error, 'error', Bind(next_s, 'next', Pair(
        Primitive('gdn_read', (Var('next'), q)), Pair(Var('next'), Var('error')))))


def initial_closure():
    matrix = TensorTy((None, None, None, None))
    vector = TensorTy((None, None, None, 1))
    coefficient = TensorTy((None, None, 1, 1))
    dom = ProdTy(matrix, ProdTy(coefficient, ProdTy(coefficient,
        ProdTy(vector, ProdTy(vector, ProdTy(vector, TensorTy(())))))))
    pred = _prediction()
    return ClosureVal(param='contact', body=_body(),
        captured_env={'prediction': ClosureVal(param=pred.param, body=pred.body)},
        param_ty=dom, obj_id=OBJECT_ID, version=1)


def primitive_registry():
    from scripts.ib_local.gated_deltanet import admit_association_content

    registry = PrimitiveRegistry()
    registry.register('gdn_read', lambda s, k: s.transpose(-1, -2) @ k)
    registry.register('gdn_outer', lambda k, v: k @ v.transpose(-1, -2))
    registry.register('gdn_admit', lambda s, bound: admit_association_content(s, float(bound)) if float(bound) else s)
    return registry


def lower(closure):
    """Recognize a finite set of lawful subterms. Everything else stays staged."""
    from scripts.ib_local.lifecore_exec import subst_term

    base = initial_closure()
    if closure.param != base.param or closure.param_ty != base.param_ty or closure.version_refs:
        raise ValueError('body contract or dependencies changed')
    bound = closure.captured_env.get('prediction')
    for gain in LOWERED_GAINS:
        if (closure.body == base.body and isinstance(bound, ClosureVal)
                and bound == base.captured_env['prediction'] and gain == 1.0):
            return gain
        for reassociate in (False, True):
            if closure.body == subst_term(base.body, 'prediction', _prediction(gain, reassociate=reassociate)):
                return gain
    raise ValueError('no admitted lowering for this association term')


def proposal(version, gain, *, equivalent=False):
    # EditableAssociation.key_contraction for the ordinary, pre-admission step.
    if not 0.0 <= gain <= 2.0:
        raise ValueError('gain escapes the admissible contraction interval')
    if gain not in LOWERED_GAINS:
        raise ValueError('no reviewed lowering for this gain')
    return EditSpec(OBJECT_ID, int(version), 'replace_subterm', {
        'var_name': 'prediction', 'replacement': _prediction(gain, reassociate=equivalent),
    })


def _bind_layer(layer, closure):
    if layer.recurrence != 'decay_then_delta' or layer.share_size or not layer.conv_kernel:
        raise ValueError('association contract requires packed ordinary GDN')
    layer._association_gain = lower(closure)


def bind(engine, closure):
    _bind_layer(engine.model.base.layers[-1], closure)
    engine.model._association_ref = VersionRef(OBJECT_ID, closure.version, 'pinned')


def restore(engine, config):
    raw = config.get('gdn_association_binding')
    if raw is not None:
        closure = value_from_dict(raw)
        if not isinstance(closure, ClosureVal) or closure.obj_id != OBJECT_ID:
            raise ValueError('invalid checkpoint association binding')
        bind(engine, closure)
        from scripts.ib_local.past_present_coevolution import rebuild_workspace_runtime
        rebuild_workspace_runtime(engine)


def validate_archive_binding(engine, config):
    raw = config.get('gdn_association_binding')
    if raw is None:
        return
    from scripts.ib_local.lifecore_change import get_lifecore_store

    archive = engine.model._causal_archive
    store = get_lifecore_store(archive)
    ref = engine.model._association_ref
    target, _ = store.resolve(ref)
    if target is None or target.closure.to_dict() != raw:
        raise ValueError('archived association version disagrees with the body binding')


@torch.no_grad()
def observe_alternatives(engine, current, staged):
    """Ask the current body's own transition to distinguish two staged explanations."""
    from copy import copy
    import hashlib
    import numpy as np
    from scripts.ib_local.lifecore_exec import OutcomeStatus, eval_term, resume
    from scripts.ib_local.shared_contact import _expression_table_logp

    world = engine.world
    start = int(world.cursor)
    raw = np.asarray(world.data[start:start + 31], dtype=np.uint8).tobytes()
    if not raw:
        raise ValueError('an actual corpus observation is required for the edit witness')
    identity = f'corpus:{start}:{hashlib.sha256(raw).hexdigest()}'
    registry = primitive_registry()
    registry.register('association_difference', lambda observed, predicted: (observed - predicted).abs().max().item())
    waiting = Var('observed', port='internal:association-successor')
    compare = Pair(Primitive('association_difference', (waiting, Var('source_prediction'))),
                   Primitive('association_difference', (waiting, Var('candidate_prediction'))))
    opened = eval_term(compare, {'_open_provenance': {'witness_id': identity}})
    if opened.continuation is None:
        raise RuntimeError('the evidence question must remain open until observation')
    layer = engine.model.base.layers[-1]
    original = lower(current)
    changed = lower(staged)
    captured = []

    def record(_module, inputs, output):
        captured.append((inputs, output[1]))

    if layer.association_gain != original:
        raise ValueError('the physical witness must use the archived source mechanism')
    handle = layer.register_forward_hook(record)
    try:
        ids, lp = _expression_table_logp(engine, bytes((engine.pending,)) + raw)
        engine.model.body.predict(ids, engine.recurrent, lp, decode=False, endpoint=True)
    finally:
        handle.remove()
    (x, before), actual = captured[-1]
    # Both alternatives use the same observed input and incoming state.
    shadow = copy(layer)
    _, old, _ = shadow(x, before)
    _bind_layer(shadow, staged)
    _, new, _ = shadow(x, before)
    compared = resume(opened.continuation, actual, primitives=registry, supply_mode='factual',
        extra_env={'source_prediction': old, 'candidate_prediction': new})
    if compared.status != OutcomeStatus.OK:
        raise RuntimeError(f'association evidence did not close: {compared.status}')
    baseline_error, alternative_error = compared.outcome
    if baseline_error > 1e-5 or (original != changed and alternative_error <= 1e-5):
        raise ValueError('the real observation does not distinguish the candidate on this support')
    return dict(witness_id=identity, source_version=current.version, candidate_version=staged.version,
        baseline_error=baseline_error, alternative_error=alternative_error,
        authority='controlled internal observation on the copied body', consumed_bytes=len(raw))


def publish(engine, config, *, gain, equivalent=False, outcome=None):
    """A researcher publishes one reviewed edit on the copied life archive."""
    from scripts.ib_local.lifecore_change import commit_lifecore_change, get_lifecore_store, persist_lifecore_object
    from scripts.ib_local.past_present_coevolution import rebuild_workspace_runtime

    archive = engine.model._causal_archive
    store = get_lifecore_store(archive)
    clock = engine.model.memory.clock
    current = store.records.get(OBJECT_ID)
    if current is None:
        current = store.register(OBJECT_ID, initial_closure(), metadata={'kind': 'gdn_association'})
        if not persist_lifecore_object(archive, current, clock=clock):
            raise RuntimeError('association publication requires a writable life archive')
    if gain is None:
        target = current
        bind(engine, target.closure)
        rebuild_workspace_runtime(engine)
    else:
        if equivalent and gain != lower(current.closure):
            raise ValueError('an equivalent rewrite must preserve the live gain')
        edit = proposal(current.version, gain, equivalent=equivalent)
        candidate = stage_edit(store, edit)
        if not equivalent:
            outcome = observe_alternatives(engine, current.closure, candidate.closure)
        bind(engine, candidate.closure)
        try:
            rebuild_workspace_runtime(engine)
            target = commit_lifecore_change(archive, store, edit, clock=clock, outcome_info=outcome)
        except BaseException:
            bind(engine, current.closure)
            rebuild_workspace_runtime(engine)
            raise
    config['gdn_association_binding'] = target.closure.to_dict()
    return target.version
