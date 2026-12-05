"""Resolve continuation options at the boundary where they take effect.

Explicit runtime choices override the inherited profile. A strict reference
run sets its own declared runtime profile. An absent setting falls through
to the restored engine or the existing component default.
"""
from __future__ import annotations


def resolve_caregiver_context(config, args, cycle):
    """Resolve a provider context before constructing or contacting a provider."""
    context = config.get('mother_context_harness')
    requested = args.mother_context
    endpoint, session = args.mother_harness_url, args.mother_session
    if requested == 'dsh':
        from scripts.ib_local.mengli_harness.mengli_world_client import (
            DEFAULT_ENDPOINT, DEFAULT_SETTINGS, branch_for_output,
        )
        prior = context or {}
        context = dict(prior) if prior.get('kind') == 'dsh' else dict(
            schema=2, kind='dsh', settings=dict(DEFAULT_SETTINGS),
            migrated_at_cycle=cycle, previous_harness=prior,
            scope='official persistent caregiver session and token-pressure memory compaction',
            world_change='mother retains summaries plus recent raw dialogue; summaries never feed the child')
        context['endpoint_url'] = endpoint or context.get('endpoint_url', DEFAULT_ENDPOINT)
        context['branch_id'] = session or context.get('branch_id') or branch_for_output(args.output)
    elif requested == 'segmented':
        if context is not None and context.get('kind') == 'dsh':
            raise ValueError('a committed DSH world cannot silently drop its caregiver memory')
        if context is None:
            context = dict(schema=1, kind='segmented',
                segment_turns=16, anchor_turns=4, max_context_chars=12000,
                migrated_at_cycle=cycle,
                scope='fixed leading caregiver instructions; append-only actual dialogue segments; provider KV telemetry',
                world_change='mother sees up to four anchor turns plus sixteen appended turns, not sliding six')
    if (endpoint or session) and requested != 'dsh':
        if context is None or context.get('kind') != 'dsh':
            raise ValueError('DSH endpoint/session options require a DSH caregiver world')
        context = dict(context)
        context['endpoint_url'] = endpoint or context['endpoint_url']
        context['branch_id'] = session or context['branch_id']
    if context is not None:
        config['mother_context_harness'] = context
    return context

def configure_checkpoint_options(config, args, *, strict=False):
    """Resolve the compression policy and the disk workspace for the restored body."""
    level = getattr(args, 'checkpoint_compression_level', None)
    backend = 'isal' if strict else getattr(args, 'checkpoint_compressor', None)
    workers = 2 if strict else getattr(args, 'checkpoint_compression_workers', None)
    if level is not None:
        config['checkpoint_compression_level'] = level
    if backend is not None or workers is not None or 'checkpoint_compressor' in config:
        from scripts.ib_local.mother_checkpoint import configure_compression
        configure_compression(config, backend=backend, workers=workers)
    table_directory = getattr(args, 'table_storage', None)
    if table_directory is None and (config.get('causal_archive') is not None or
                                    getattr(args, 'causal_storage', None) is not None):
        table_directory = args.output / 'fast_table_work'
    return table_directory


def configure_replay_runtime(engine, config, args, *, strict=False):
    """Prefer the explicit width, then the saved width, then the engine default."""
    width = getattr(args, 'native_replay_batch_size', None)
    reuse = getattr(args, 'reuse_objective_logits', False)
    if not (strict or width is not None or reuse or 'native_replay_runtime' in config):
        return
    if strict:
        width, reuse = 8, True
    elif width is None and 'batch_size' not in config.get('native_replay_runtime', {}):
        width = getattr(engine, 'native_replay_batch_size', None)
    from scripts.ib_local.native_replay_batch import configure

    configure(engine, config, batch_size=width, reuse_actual=True if reuse else None)


def configure_runtime(engine, config, args, start_cycle, *, strict=False):
    """Apply execution and evaluation settings after all explicit body migrations."""
    if 'identity_preview_revision' in config:
        engine.model.identity_preview_revision = int(config['identity_preview_revision'])
    if config.get('causal_use_value') is not None:
        from scripts.ib_local.causal_use_value import configure as configure_causal_use
        configure_causal_use(engine, config['causal_use_value']['arm'])
    if strict:
        config['epistemic_value'] = dict(config.get('epistemic_value') or {}, schema=5,
                                         word_execution='native_anchor')
        config['native_word_runtime'] = dict(schema=2, mode='batch', batch_size=4)
        config['native_amortization'] = dict(schema=1, seed=201120, planner='action_batch',
                                             correction='decision_budget', root_native_correction='observe')
        config['persistent_rhythm'] = dict(schema=1, interleave=True)
    if config.get('epistemic_value', {}).get('schema') in (1,2,3,4,5,6) or getattr(engine,'epistemic_value_schema',0) in (1,2,3,4,5,6):
        from scripts.ib_local.epistemic_value_reference import configure as configure_epistemic_value
        configure_epistemic_value(engine,schema=config.get('epistemic_value',{}).get('schema',
            getattr(engine,'epistemic_value_schema',1)),
            word_execution=config.get('epistemic_value',{}).get('word_execution','historical'))
    word_runtime = config.get('native_word_runtime', {})
    word_mode = word_runtime.get('mode', 'serial')
    if word_mode not in ('serial', 'batch'):
        raise ValueError('unknown native word execution runtime')
    engine.native_word_runtime = word_mode
    engine.model._preview_batch_enabled = (word_runtime.get('schema', 1) >= 2
                                           or getattr(engine, 'epistemic_value_schema', 0) >= 6)
    if config.get('successor_quadrature') is not None:
        from scripts.ib_local.native_residual_quadrature import configure as configure_quadrature
        configure_quadrature(engine, config['successor_quadrature'])
    if config.get('native_amortization') is not None:
        from scripts.ib_local.native_amortized_decision import configure as configure_amortization
        configure_amortization(engine, config['native_amortization'])
    if config.get('bounded_reading_option') is not None:
        from scripts.ib_local.bounded_reading_option import configure as configure_reading
        spec = config['bounded_reading_option']
        configure_reading(engine, max_blocks=spec['max_blocks'], surprise_excess=spec['surprise_excess'],
                          hippocampal_anchor_scale=spec.get('hippocampal_anchor_scale', 0.0))
    if config.get('persistent_rhythm') is not None:
        from scripts.ib_local.persistent_rhythm import configure as configure_rhythm
        configure_rhythm(engine, interleave=config['persistent_rhythm']['interleave'])
    if config.get('event_credit') is not None:
        from scripts.ib_local.identified_event_credit import configure as configure_event_credit
        configure_event_credit(engine, config['event_credit']['mode'])
    if config.get('native_retention_feedback') is not None:
        from scripts.ib_local.native_retention_feedback import configure as configure_retention_feedback
        configure_retention_feedback(engine, config['native_retention_feedback']['mode'])
    if config.get('relation_retention_use') is not None:
        from scripts.ib_local.relation_retention_use import configure as configure_relation_use
        configure_relation_use(engine,config['relation_retention_use']['mode'],
                               schema=int(config['relation_retention_use'].get('schema',1)))
    if getattr(args, 'reference_use', False) or config.get('reference_use') == 1:
        from scripts.ib_local.reference_use import configure as configure_reference_use
        configure_reference_use(engine, config)
    if config.get('retention_scope_prior') is not None:
        from scripts.ib_local.retention_scope_prior import configure as configure_scope_prior
        configure_scope_prior(engine, config['retention_scope_prior']['mode'])
    if getattr(args, 'speech_only', False):
        config['speech_only'] = True
    if config.get('speech_only'):
        if getattr(engine, 'variable_expression_schema', None) != 1:
            raise ValueError('speech-only requires the unified variable expression path')
        engine.model._expression_speech_only = True
    from scripts.ib_local.continuation_schedule import configure_validation_schedule
    validation_schedule = configure_validation_schedule(
        config, start_cycle, args.validate_every, args.validation_bytes,
    )
    configure_replay_runtime(engine, config, args, strict=strict)
    if strict or getattr(args, 'fused_decode_step', False) or config.get('decode_runtime', {}).get('fused_step', False):
        from scripts.ib_local.scoped_decision_graph import configure_fused_step
        configure_fused_step(engine, config)
    if strict:
        from information_boltzmann.budgeted_adamw import BudgetedAdamW
        from scripts.ib_local.optimizer_policy import configure_wiener_gate
        if isinstance(engine.optimizer, BudgetedAdamW):
            configure_wiener_gate(engine, config, True)
        if 'learnable_precision_scales' not in config:
            from scripts.ib_local.learnable_precision_scales import configure as configure_scales
            spec = dict(schema=1, ridge=True, temperature=True)
            configure_scales(engine, spec, initialize=False)
            config['learnable_precision_scales'] = spec
        engine.native_direct_question = True
        engine.native_factorized_endpoints = True
        engine.native_shared_utter_preview = True
        engine.policy_proposal_batch_size = 4
    return validation_schedule


def parameter_audit(engine):
    """Describe all live parameters after runtime setup and migration."""
    optimized = {id(p) for group in engine.optimizer.param_groups for p in group['params']}
    named = list(engine.model.named_parameters())
    return dict(
        total=sum(p.numel() for _, p in named),
        trainable=sum(p.numel() for _, p in named if p.requires_grad),
        trainable_in_optimizer=sum(p.numel() for _, p in named if p.requires_grad and id(p) in optimized),
        trainable_missing_from_optimizer=[name for name, p in named if p.requires_grad and id(p) not in optimized],
        frozen=[name for name, p in named if not p.requires_grad],
    )
