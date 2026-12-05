"""Preserve carried action/wood state and isolate optimizer restore buffers."""
import copy

from scripts.ib_local import run_navigation_residual_wood as legacy
from scripts.ib_local.event_participation import STATE_KEY, migrate_participation
from scripts.ib_local.revision_rules import SUPPORTED_REVISIONS

CARRY = ('_wood_source', '_wood_action', '_wood_predictions', '_forecast',
         '_batch_baseline', '_wood_replay', '_pending_record',
         'draft_diagnostics', '_draft_actions')


def snapshot(engine):
    if getattr(engine.model, '_causal_archive', None) is not None:
        raise RuntimeError('use a complete disk checkpoint for the causal archive, not a hot-only snapshot')
    migrate_participation(vars(engine))
    state = legacy.snapshot(engine)
    state['engine'].update(copy.deepcopy({k:getattr(engine,k) for k in CARRY if hasattr(engine,k)}))
    return state


def restore(engine, state, *, take_table_ownership=False, table_storage=None):
    if getattr(engine.model, '_causal_archive', None) is not None:
        raise RuntimeError('restore a fresh body with its bound disk archive snapshot')
    # load_state_dict may reuse moment tensors supplied by the caller. Each
    # branch must receive its own copy, preserving the snapshot for reuse.
    # A legacy snapshot must not accidentally keep a candidate's coordinate
    # transform when reusing the same engine for an observational branch.
    for name in ('value_normalization', 'value_scale', 'reward_memory_kind', 'reward_memory_migration'):
        if name not in state['engine'] and hasattr(engine, name):
            delattr(engine, name)
    engine_state = dict(state['engine'])
    for name in ('boundary_intervention_pending', 'boundary_intervention_observed',
                 'boundary_intervention_history'):
        if name not in engine_state:
            vars(engine).pop(name, None)
    migrate_participation(engine_state)
    if STATE_KEY not in engine_state:
        vars(engine).pop(STATE_KEY, None)
    private_state = {**state, 'engine': engine_state, 'optimizer': copy.deepcopy(state['optimizer'])}
    if take_table_ownership:
        legacy.restore(engine, private_state, take_table_ownership=True, table_storage=table_storage)
    else:
        legacy.restore(engine, private_state)
    # Reconstruct the law for NEW decisions from the saved objective. Existing
    # pending RelationState snapshots retain their own issued-law revision.
    spec = state.get('config', {}).get('shared_revision_learning')
    schema = (spec.get('schema') if spec is not None else
              state.get('engine', {}).get('shared_revision_learning_schema', 0))
    if spec is not None and schema not in SUPPORTED_REVISIONS:
        raise ValueError('unknown shared revision learning contract')
    if schema:
        from scripts.ib_local.finite_use_value import configure_revision_learning
        configure_revision_learning(engine, schema=schema)
    else:
        if hasattr(engine, 'shared_revision_learning_schema'):
            del engine.shared_revision_learning_schema
        if hasattr(engine.model, '_shared_revision_learning_schema'):
            delattr(engine.model, '_shared_revision_learning_schema')
        if hasattr(engine.model, 'causal_relations'):
            engine.model.causal_relations.shared_transition_revision = 0
    from scripts.ib_local.boundary_intervention import configure
    configure(engine, state.get('config', {}))


def save(engine, output, cycle, config, **writer_options):
    migrate_participation(vars(engine))
    legacy.save_checkpoint(engine, output, cycle, config, carry=CARRY, **writer_options)
