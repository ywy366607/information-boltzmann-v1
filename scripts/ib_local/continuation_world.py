"""Restore the chosen text or caregiver boundary from the complete saved world."""
from __future__ import annotations

import json

from scripts.ib_local.continuation_config import resolve_caregiver_context
from scripts.ib_local.mother_reply_world import MotherReplyWorld, StrictToddlerMother


def prepare_world(engine, config, args, provider_state, is_mother, start_cycle, source_sha, fused, provider_factory=None):
    """Restore the selected boundary; text mode never constructs an API provider."""
    world_source = getattr(args, 'world_source', None) or config.get('world_source', 'mother')
    if world_source == 'text':
        from scripts.ib_local.natural_text_world import NaturalTextWorld, append_source
        manifest_path = getattr(args, 'natural_text_manifest', None)
        if manifest_path is not None and config.get('natural_text_corpus') is not None:
            supplied = json.loads(manifest_path.read_text(encoding='utf-8'))
            if supplied['train_sha256'] != config['natural_text_corpus']['train_sha256']:
                raise ValueError('cannot replace an inherited natural-text source')
        elif manifest_path is not None:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            manifest['prefix_bytes'] = len(engine.world.data)
            engine.world = append_source(engine.world, manifest)
            provider_state = {**provider_state, **engine.world.checkpoint_state_dict()}
            config['natural_text_corpus'] = manifest
        old_navigation = config.get('text_navigation_policy',
            provider_state.get('text_navigation_policy', 'legacy'))
        navigation = getattr(args, 'text_navigation', None) or old_navigation
        if navigation != old_navigation:
            config.setdefault('text_navigation_migrations', []).append(dict(
                from_policy=old_navigation, to_policy=navigation, at_cycle=start_cycle,
                source_sha256=source_sha,
                retained='same body, optimizer, memories, pending participation and world cursor',
                meaning='world law changes at this observed boundary; past observations are not rewritten'))
        config['text_navigation_policy'] = navigation
        engine.world = NaturalTextWorld(engine.world, provider_state,
                                       config.get('natural_text_corpus'), navigation_policy=navigation)
        engine.episodic_wood_mode = args.mode
        previous = config.get('world_source', 'mother')
        config.update(world_source='text', mother_fused=fused)
        if previous != 'text':
            config['world_source_migration'] = dict(from_source=previous, to_source='text',
                at_cycle=start_cycle, source_sha256=source_sha,
                retained='same parameters, Adam, S/P, memory, causal archive, pending credit and mother history',
                boundary='real suffix-navigation text response; no API, no synthetic caregiver or SFT')
        return config.get('mother_context_harness')
    if world_source != 'mother':
        raise ValueError('unknown world source')
    inherited_policy = provider_state.get('mother_ambient_policy','quiet') if is_mother else 'reply'
    inherited_mother_policy = config.get('mother_policy', 'legacy')
    context = resolve_caregiver_context(config, args, start_cycle)
    world_type=MotherReplyWorld
    if context is not None:
        from scripts.ib_local.mother_context_harness import ContextCachedMother,ContextMotherWorld
        world_type=ContextMotherWorld
        if context.get('schema')==2 and context.get('kind')=='dsh':
            from scripts.ib_local.mengli_harness.mengli_world_client import DshMother
            provider=DshMother(endpoint_url=context['endpoint_url'],branch_id=context['branch_id'],
                settings=context['settings'],policy=inherited_mother_policy,
                provenance=dict(source_checkpoint=str(args.checkpoint.resolve()),
                                source_sha256=source_sha,cycle=start_cycle))
        elif context.get('schema')==1 and context.get('kind')=='segmented':
            provider=ContextCachedMother(shared_cache=args.shared_cache,policy=inherited_mother_policy,
                **{k:context[k] for k in ('segment_turns','anchor_turns','max_context_chars')})
        else:
            raise ValueError('unknown mother context harness')
    else:
        provider = StrictToddlerMother(shared_cache=args.shared_cache, policy=inherited_mother_policy)
    family_state = provider_state.get('mother_provider_state', {}).get('family_caregiver')
    if provider_factory is not None or family_state is not None:
        if provider_factory is None:
            from scripts.ib_local.mengli_harness.family_provider import FamilyCaregiver
            provider_factory = FamilyCaregiver
        provider = provider_factory(provider)
    engine.world = world_type(engine.world, provider,
        history=provider_state.get('mother_history',6),ambient_policy=inherited_policy)
    if is_mother:
        engine.world.load_state_dict(provider_state)
    if context is not None and context.get('kind')=='dsh':
        provider.inherit_world_history(engine.world.transcript)
    chosen_mother_policy = args.mother_policy or inherited_mother_policy
    if chosen_mother_policy != inherited_mother_policy:
        if (chosen_mother_policy in ('umwelt_mother_v3', 'umwelt_mother_v3_en')
                and hasattr(provider, 'migrate_policy')):
            provider.migrate_policy(chosen_mother_policy, reset_history=True)
        else:
            provider.set_policy(chosen_mother_policy)
        config['mother_policy_migration'] = dict(from_policy=inherited_mother_policy,
            to_policy=chosen_mother_policy, at_cycle=start_cycle,
            reset_history=chosen_mother_policy in ('umwelt_mother_v3', 'umwelt_mother_v3_en'),
            scope='caregiver instructions and prompt-keyed cache; preserve transcript and individual')
    if context is not None and context.get('kind')=='dsh':
        context['settings']=dict(provider.settings)
        context['cache_scope']='service-owned exact Chat Completions wire cache under data/harness'
        config['mother_harness_origin_ref']=(None if provider.checkpoint_ref is None
                                             else dict(provider.checkpoint_ref))
    chosen_policy = args.ambient_policy or inherited_policy
    engine.world.ambient_policy = chosen_policy
    engine.episodic_wood_mode = args.mode
    config.update(mother_mode=args.mode, mother_history=engine.world.history,
                  mother_policy=chosen_mother_policy,
                  mother_source='DeepSeek contingent reply plus inherited ambient continuation',
                  mother_holdout='ambient continuation, not a held-out mother reply',
                  mother_ambient_policy=chosen_policy,
                  mother_ambient_migration=dict(from_policy=inherited_policy,to_policy=chosen_policy,
                                                at_cycle=start_cycle),
                  mother_shared_cache=('DSH service exact-wire cache under data/harness'
                    if context is not None and context.get('kind')=='dsh' else
                    None if args.shared_cache is None else str(args.shared_cache)),
                  mother_legacy_cache_argument=(str(args.shared_cache) if args.shared_cache is not None
                    and context is not None and context.get('kind')=='dsh' else None),
                  mother_origin_sha256=source_sha, mother_origin_cycle=start_cycle,
                  mother_comparison='blocked suppresses the qualified experience-to-choice contribution only',
                  mother_fused=fused)
    config['world_source'] = 'mother'
    return context
