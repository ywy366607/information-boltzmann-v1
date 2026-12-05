"""Explicit event-boundary replacement of the existing relation read geometry.

No scheduler or extra objective lives here. Runtime uses the ordinary relation
features, quadratic revision, shared imagination and real-outcome learning.
"""
from __future__ import annotations

import torch
from contextlib import contextmanager


def _expanded_bank(bank, model, capacity, evidence_budget):
    if capacity == bank.capacity and evidence_budget == bank.evidence_budget:
        return None
    fresh = type(bank)(model.memory.width, model.encoder.out_features, capacity,
                       evidence_budget, len(bank.directions),
                       bank.condition.device, bank.condition.dtype)
    if hasattr(bank, 'support_episode_ids'):
        fresh.register_buffer('support_episode_ids', torch.zeros_like(fresh.slots))
    with torch.no_grad():
        for name, old in bank.named_buffers(recurse=False):
            new = fresh._buffers.get(name)
            if new is None:
                raise ValueError(f'unrecognized persistent relation field: {name}')
            if name == 'observation_directions':
                # The final two draws are reserved; additional fact rows must
                # not reinterpret their identities or change existing draws.
                new[:, :bank.evidence_budget].copy_(old[:, :bank.evidence_budget])
                new[:, -2:].copy_(old[:, -2:])
            elif new.shape == old.shape:
                new.copy_(old)
            else:
                if len(new.shape) != len(old.shape) or any(a < b for a,b in zip(new.shape, old.shape)):
                    raise ValueError(f'relation resize would discard {name}')
                new[tuple(slice(0,n) for n in old.shape)].copy_(old)
    return fresh


def adopt(engine, config, spec, *, validate_only=False, carry_issued=False):
    """Install a native diagonal read with separately stated resource budgets.

    Called only by an explicit continuation argument or a private numerical
    integration check. Pending actions finish under the geometry that issued
    their predictions; this operation never discards them to create a boundary.
    """
    from scripts.ib_local.event_participation import pending_expressions
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis
    from scripts.ib_local.preview_runtime import _scope

    allowed = {'schema', 'kind', 'evidence_budget', 'relation_capacity', 'proposal_budget',
               'binding_budget', 'successor_budget', 'memory_topk', 'workspace_slots',
               'workspace_candidates', 'workspace_baseline', 'workspace_admission'}
    if set(spec)-allowed or spec.get('schema') != 2 or spec.get('kind') != 'native_diagonal':
        raise ValueError('expected the native diagonal relation read specification')
    model = engine.model
    bank, old = model.causal_relations, getattr(model, 'relation_basis', None)
    already_native=isinstance(old,NativeRelationBasis)
    if not validate_only and not carry_issued and (pending_expressions(engine) or getattr(engine, 'internal_pending', None) is not None
            or _scope.get() is not None):
        raise ValueError('finish issued actions before changing their relation geometry')
    if not validate_only and not carry_issued and isinstance(getattr(engine,'prev',None),dict) and engine.prev.get('actor') is not None:
        raise ValueError('settle the previous actor credit before replacing relation coordinates')
    workspace = 'workspace_slots' in spec
    if workspace:
        from scripts.ib_local.past_present_coevolution import validate_workspace_expansion
        validate_workspace_expansion(engine,spec)
    read_budget=spec.get('memory_topk',model.memory.topk)
    if isinstance(read_budget,bool) or not isinstance(read_budget,int) or not 1 <= read_budget <= model.memory.capacity:
        raise ValueError('explicit read budget must fit actual memory')
    capacity = spec.get('relation_capacity', bank.capacity)
    evidence_budget = spec.get('evidence_budget', bank.evidence_budget)
    proposal_budget = spec.get('proposal_budget', engine.joint_proposal_budget)
    binding_budget = spec.get('binding_budget', engine.binding_proposal_budget)
    successor_budget = spec.get('successor_budget', engine.successor_sample_budget)
    values = capacity, evidence_budget, proposal_budget, binding_budget, successor_budget
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values):
        raise ValueError('independent positive integer relation and action budgets required')
    if successor_budget < 2:
        raise ValueError('successor uncertainty needs at least one antithetic pair')
    if capacity < bank.capacity or evidence_budget < bank.evidence_budget:
        raise ValueError('adoption preserves existing facts and relation identities; budgets may grow')
    if evidence_budget > model.memory.capacity:
        raise ValueError('relation evidence budget exceeds actual memory capacity')
    archive = getattr(model, '_causal_archive', None)
    if archive is not None and capacity > archive.budgets['relations']:
        raise ValueError('live relations must fit the persistent relation capacity')

    # Prepare everything before mutating the continuing individual.
    w = model.encoder.weight
    module = old if already_native else NativeRelationBasis(w.shape[0], device=w.device, dtype=w.dtype)
    initialization = dict(retained_native_coordinates=True) if already_native else module.initialize(model)
    if old is not None:
        module.log_noise = old.log_noise  # same learned scale AND optimizer evidence
    fresh = _expanded_bank(bank, model, capacity, evidence_budget)
    old_order=tuple(engine.params)
    old_params = set() if old is None else {id(p) for p in old.parameters()}
    new_params = list(module.parameters())
    new_ids = {id(p) for p in new_params}
    groups = [g for g in engine.optimizer.param_groups if any(id(p) in old_params for p in g['params'])]
    if old is not None and not groups:
        raise ValueError('old relation coordinates are absent from the body optimizer')
    if len(groups) > 1:
        raise ValueError('preserve the explicit multi-group optimizer layout before adopting new coordinates')

    if validate_only:
        return dict(validated=True,read_budget=read_budget,evidence_budget=evidence_budget)
    issued = preserve_issued_geometry(engine, old, old_params-new_ids) if carry_issued else 0
    if fresh is not None:
        for name, value in fresh.named_buffers(recurse=False):
            bank._buffers[name] = value
        bank.capacity, bank.evidence_budget = capacity, evidence_budget
        if archive is not None:
            # New tensor objects can share old _version numbers. The archive
            # must serialize the new support shapes on its next normal sync.
            archive._synced_bank_versions = None
            archive._synced_relations = None
    added = False
    for group in groups:
        if already_native:
            added=True
            continue
        kept = [p for p in group['params'] if id(p) not in old_params]
        group['params'] = kept + ([] if added else new_params)
        added = True
    if not added:
        engine.optimizer.add_param_group(dict(params=new_params, lr=engine.optimizer.param_groups[0]['lr']))
    for p in list(engine.optimizer.state):
        if id(p) in old_params-new_ids:
            del engine.optimizer.state[p]
    model.relation_basis = module
    model.memory.topk=read_budget
    if config.get('native_body') is not None:
        config['native_body']=dict(config['native_body'],memory_topk=read_budget)
    workspace_receipt=None
    if workspace:
        from scripts.ib_local.past_present_coevolution import expand_workspace
        workspace_receipt=expand_workspace(engine,config,spec)
        from scripts.ib_local.past_present_coevolution import rebuild_workspace_runtime
        rebuild_workspace_runtime(engine)
    named_actor = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    engine.params = [p for _, p in named_actor]
    if hasattr(engine, 'head_mask'):
        engine.head_mask = [not n.startswith('body.') for n, _ in named_actor]
    engine.groups = (*engine.groups[:2], [p for n,p in model.named_parameters() if not n.startswith('body.')])
    # Carried covectors keep parameter identity; no old coordinate gradient
    # is assigned to a newly introduced native coordinate.
    positions={id(p):i for i,p in enumerate(engine.params)}
    memo={}
    def remap(value):
        if id(value) in memo:return memo[id(value)]
        result=value
        if isinstance(value,(tuple,list)) and len(value)==len(old_order) and all(
                g is None or (torch.is_tensor(g) and g.shape==p.shape) for p,g in zip(old_order,value)):
            mapped=[None]*len(engine.params)
            for p,g in zip(old_order,value):
                if id(p) in positions:mapped[positions[id(p)]]=g
            result=type(value)(mapped)
        elif isinstance(value,dict):
            mapped={k:remap(v) for k,v in value.items()}
            if any(mapped[k] is not value[k] for k in value):result=mapped
        elif isinstance(value,(tuple,list)):
            mapped=[remap(v) for v in value]
            if any(a is not b for a,b in zip(mapped,value)):result=type(value)(mapped)
        memo[id(value)]=result
        return result
    for name,value in list(vars(engine).items()):
        if name not in ('model','optimizer','params','groups','decision','world','table'):
            setattr(engine,name,remap(value))
    engine.shared_relation_basis_schema = 2
    engine.joint_proposal_budget = proposal_budget
    engine.binding_proposal_budget = binding_budget
    engine.successor_sample_budget = successor_budget
    config['shared_relation_basis'] = dict(schema=2, kind='native_diagonal',
        features=[2*w.shape[0], 3*w.shape[0]], initialization=initialization)
    config['causal_program'] = dict(config.get('causal_program', {}), schema=1,
                                  evidence_budget=evidence_budget, capacity=capacity)
    config['joint_world_cycle'] = dict(config.get('joint_world_cycle', {}), schema=1,
                                      proposal_budget=proposal_budget, binding_budget=binding_budget,
                                      successor_budget=successor_budget)
    if 'neural_parameters' in config:
        config['neural_parameters'] = sum(p.numel() for p in model.parameters())
    if config.get('mother_parameter_audit') is not None:
        from scripts.ib_local.continuation_config import parameter_audit
        config['mother_parameter_audit'].update(parameter_audit(engine))
    return dict(schema=2, kind='native_diagonal', initialization=initialization,
                evidence_budget=evidence_budget, relation_capacity=capacity,
                proposal_budget=proposal_budget, binding_budget=binding_budget,
                successor_budget=successor_budget, memory_topk=model.memory.topk,
                parameters=sum(p.numel() for p in module.parameters()),workspace=workspace_receipt,issued_geometries=issued)


def preserve_issued_geometry(engine, old, retired_ids):
    """Raw evidence and frozen forecasts survive a metric change independently.

    Every carried score is indexed by actual parameter identity. A retired
    coordinate may be removed only when it owns no nonzero outstanding score.
    The retained log-noise parameter keeps its optimizer moments and credit.
    """
    order=tuple(engine.params)
    def check(value):
        if isinstance(value,(list,tuple)) and len(value)==len(order) and all(
                g is None or (torch.is_tensor(g) and g.shape==p.shape) for p,g in zip(order,value)):
            if any(id(p) in retired_ids and g is not None and bool((g != 0).any())
                   for p,g in zip(order,value)):
                raise ValueError('issued score still owns a retiring relation coordinate')
            return
        if isinstance(value,dict):
            for v in value.values():check(v)
        elif isinstance(value,(list,tuple)):
            for v in value:check(v)
    for name,value in vars(engine).items():
        if name not in ('model','optimizer','params','groups','decision','world','table'):check(value)
    from scripts.ib_local.event_participation import pending_expressions
    pending=pending_expressions(engine)
    if old is None or not retired_ids:return 0
    if getattr(old,'schema',1)!=1:
        raise ValueError('issued geometry transport requires the known historical read map')
    # One shared immutable snapshot, bounded by the already-issued queue.
    weights={k:v.detach().clone() for k,v in old.state_dict().items()}
    frozen=dict(schema=1,latent=engine.model.encoder.out_features,weights=weights)
    count=0
    for receipt in pending:
        if 'relation_read_geometry' not in receipt:
            receipt['relation_read_geometry']=frozen
            count+=1
    return count


@contextmanager
def issued_geometry(engine, receipt):
    """Settle one real issued action under its retained relation read map.

    The module is local to this receive boundary. It is never registered in
    the optimizer or persisted as another body. Shared noise, encoder and
    predictors continue under their existing learning laws.
    """
    spec=(receipt or {}).get('relation_read_geometry')
    if spec is None:
        yield
        return
    from scripts.ib_local.shared_relation_basis import SharedRelationBasis
    if spec.get('schema')!=1:raise ValueError('unknown issued relation geometry')
    current=engine.model.relation_basis
    w=engine.model.encoder.weight
    # Constructor initializers must not consume the living individual's RNG.
    with torch.random.fork_rng(devices=[w.device] if w.is_cuda else []):
        old=SharedRelationBasis(spec['latent'],device=w.device,dtype=w.dtype)
    old.load_state_dict(spec['weights'])
    old.requires_grad_(False)
    old.log_noise=current.log_noise
    engine.model.relation_basis=old
    try:yield
    finally:engine.model.relation_basis=current


def apply_requested(engine, config):
    """Apply at a complete event boundary; issued laws carry their old map."""
    spec=getattr(engine,'pending_relation_read_spec',None)
    if spec is None:return None
    from scripts.ib_local.preview_runtime import _scope
    if (getattr(engine,'_rhythm_runtime',None) is not None or
        getattr(engine,'_reading_option_session',None) is not None or _scope.get() is not None):
        return dict(status='waiting_for_execution_boundary',geometry_changed=False)
    try:
        receipt=adopt(engine,config,spec,carry_issued=True)
    except ValueError as error:
        if str(error)!='issued score still owns a retiring relation coordinate':raise
        return dict(status='waiting_for_issued_coordinate_credit',geometry_changed=False)
    del engine.pending_relation_read_spec
    config.pop('pending_relation_read_spec',None)
    engine.relation_read_adoption_last=receipt
    return dict(status='applied',geometry_changed=True,receipt=receipt)


def request(engine, config, spec):
    """Expand the function-preserving field and transport already issued laws.

    Old cells, raw routes and issued forecasts stay intact. Retiring coordinates
    must own no nonzero carried score; issued responses retain their old map.
    Adoption needs a complete execution boundary, not an empty future queue.
    """
    if spec.get('schema')!=2 or spec.get('kind')!='native_diagonal':
        raise ValueError('explicit native diagonal specification required')
    existing=getattr(engine,'pending_relation_read_spec',None)
    if existing is not None and existing!=spec:
        raise ValueError('another explicit relation migration is already pending')
    adopt(engine,config,spec,validate_only=True)
    workspace=None
    if 'workspace_slots' in spec:
        from scripts.ib_local.past_present_coevolution import expand_workspace
        workspace=expand_workspace(engine,config,spec)
        from scripts.ib_local.past_present_coevolution import rebuild_workspace_runtime
        rebuild_workspace_runtime(engine)
    engine.pending_relation_read_spec=dict(spec)
    config['pending_relation_read_spec']=dict(spec)
    result=apply_requested(engine,config)
    return dict(result,workspace=workspace)
