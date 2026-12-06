"""Explicit historical body interventions, isolated from normal continuation."""
from __future__ import annotations

import json


MIGRATION_ARGUMENTS = ('align_question_boundary', 'bfss_dynamics', 'bfss_quiet_mode', 'bound_question_shadow', 'causal_program', 'gain_clipping', 'generative_relations', 'head_coupling', 'internal_rollout', 'joint_question_update', 'joint_world_cycle', 'momentum_wood', 'mother_boundary', 'mother_shadow', 'persistent_question', 'question_context', 'question_parent_carry', 'relation_wood', 'repair_gain_units', 'shadow_candidates', 'shadow_mode', 'shadow_preview')


def internal_mode_config(config, mode, cycle, allow_change=False):
    """Record an explicit intervention; preserve all learned calibration/state."""
    old = config.get('internal_rollout', {})
    previous = old.get('mode', mode)
    if previous != mode and not allow_change:
        raise ValueError('internal rollout mode change requires --allow-internal-mode-change')
    result = dict(old, schema=1, mode=mode, target='next actual decision boundary',
                  depth=2, transition_weight=.1,
                  migrated_at_cycle=old.get('migrated_at_cycle', cycle))
    if previous != mode:
        result['mode_interventions'] = list(old.get('mode_interventions', [])) + [
            dict(from_mode=previous, to_mode=mode, at_cycle=cycle,
                 scope='suppress new continuation-to-choice offset only')]
    return result


def has_requested_migrations(args):
    return any(getattr(args, key, None) not in (None, False) for key in MIGRATION_ARGUMENTS)


def validate_native_engine(engine):
    if engine.__class__.__name__ not in ('DirectReadGainEngine', 'InternalRolloutEngine', 'MomentumEngine', 'MomentumWoodEngine', 'RelationWoodEngine', 'QuestionContextEngine', 'ShadowPreviewEngine', 'MotherBoundaryEngine', 'PersistentQuestionEngine', 'CausalProgramEngine', 'LearnedCouplingEngine', 'JointCycleEngine', 'JointLearnedCycleEngine', 'GenerativeCycleEngine', 'GenerativeLearnedCycleEngine', 'PastPresentEngine'):
        raise RuntimeError('expected inherited direct-read navigation individual')


def prepare_inherited_body(engine, config, args, start_cycle):
    if has_requested_migrations(args):
        apply_requested_migrations(engine, config, args, start_cycle)
    else:
        validate_native_engine(engine)


def apply_requested_migrations(engine, config, args, start_cycle):
    if args.question_parent_carry and config.get('question_parent_carry') is None:
        if not (getattr(engine, 'mother_shadow_enabled', False) and
                getattr(engine, 'joint_question_update', False)):
            raise ValueError('question parent carry requires the existing joint mother-shadow body')
        engine.question_parent_carry = True
        config['question_parent_carry'] = dict(schema=1, migrated_at_cycle=start_cycle,
            scope='retain the actual versioned parent mother observation in the next bounded receipt')
    validate_native_engine(engine)
    if args.internal_rollout:
        from scripts.ib_local.navigation_internal_rollout import configure_internal_rollout
        internal_config = internal_mode_config(config, args.internal_rollout, start_cycle,
                                              args.allow_internal_mode_change)
        if engine.__class__.__name__ in ('MomentumEngine', 'MomentumWoodEngine', 'RelationWoodEngine', 'QuestionContextEngine', 'ShadowPreviewEngine'):
            if args.internal_rollout != engine.internal_mode:
                raise ValueError('change internal mode before migrating S/P dynamics')
        else:
            configure_internal_rollout(engine, args.internal_rollout)
        config['internal_rollout'] = internal_config
    if args.bfss_dynamics and config.get('bfss_dynamics') is None:
        from scripts.ib_local.navigation_bfss_dynamics import configure_momentum
        configure_momentum(engine)
        config['bfss_dynamics'] = dict(schema=1, enabled=True, dt=engine.bfss_dt,
            frequency=engine.bfss_frequency, coupling=engine.bfss_coupling,
            steps=engine.bfss_steps, migrated_at_cycle=start_cycle,
            initialization='zero P; all existing S and history preserved',
            coordinate_assumption='common key/value basis within each layer')
    if args.bfss_quiet_mode is not None:
        if config.get('bfss_dynamics') is None:
            raise ValueError('quiet-mode intervention requires a migrated S/P individual')
        old = engine.bfss_enabled
        engine.bfss_enabled = args.bfss_quiet_mode == 'enabled'
        spec = config['bfss_dynamics'] = dict(config['bfss_dynamics'])
        spec['enabled'] = engine.bfss_enabled
        if old != engine.bfss_enabled:
            spec['interventions'] = list(spec.get('interventions', [])) + [dict(
                at_cycle=start_cycle, from_enabled=old, to_enabled=engine.bfss_enabled,
                scope='quiet S/P motion only; continue actual S/P event writes')]
    if args.momentum_wood and config.get('momentum_wood') is None:
        from scripts.ib_local.navigation_momentum_wood import configure_momentum_wood
        configure_momentum_wood(engine)
        config['momentum_wood'] = dict(schema=1, migrated_at_cycle=start_cycle,
            initialization='zero output preserves prior decision transition',
            query='each layer q_proj applied to the shared decision feature',
            receipt='decision-time P read, qualified by actual episode version',
            label='actual next decision boundary')
    if args.relation_wood and config.get('relation_wood') is None:
        from scripts.ib_local.navigation_relation_wood import configure_relation_wood
        configure_relation_wood(engine)
        config['relation_wood'] = dict(schema=1, ridge=engine.relation_ridge,
            scale=engine.relation_scale, migrated_at_cycle=start_cycle,
            evidence='unmerged version-valid actual decision-boundary pairs',
            operator='per-query local dual ridge residual, current encoder',
            target_exclusion='exclude own episode from real boundary loss')
    if args.question_context and config.get('question_context') is None:
        from scripts.ib_local.navigation_question_context import configure_question_context
        configure_question_context(engine)
        config['question_context'] = dict(schema=1, migrated_at_cycle=start_cycle,
            query='local relation residual before draft, source=action=current decision feature',
            conditioning='same additive learned byte-logit bias during decision and action replay',
            receipt='pre-draft slots, versions, valid mask, and context',
            initialization='zero output; original policy preserved at migration')
    if args.shadow_preview and config.get('shadow_preview') is None:
        from scripts.ib_local.navigation_shadow_preview import configure_shadow_preview
        configure_shadow_preview(engine)
        config['shadow_preview'] = dict(schema=1, samples=engine.shadow_samples, mode='observe',
            migrated_at_cycle=start_cycle, scope='diagnostic only, no choice offset',
            outcomes='historical action-conditioned residual candidates, uncalibrated')
    if args.shadow_mode is not None:
        if config.get('shadow_preview') is None:
            raise ValueError('shadow mode requires shadow preview')
        old_mode = engine.shadow_mode
        engine.shadow_mode = args.shadow_mode
        spec = config['shadow_preview'] = dict(config['shadow_preview'], mode=args.shadow_mode)
        if old_mode != args.shadow_mode:
            spec['interventions'] = list(spec.get('interventions', [])) + [dict(
                at_cycle=start_cycle, from_mode=old_mode, to_mode=args.shadow_mode,
                scope='calibrated shadow continuation contribution to choice')]
    if args.shadow_candidates is not None:
        if config.get('shadow_preview') is None:
            raise ValueError('candidate migration requires shadow preview')
        from scripts.ib_local.navigation_shadow_preview import migrate_shadow_candidates
        old_kind = engine.shadow_candidate_kind
        migrate_shadow_candidates(engine, args.shadow_candidates)
        spec = config['shadow_preview'] = dict(config['shadow_preview'], candidate_kind=args.shadow_candidates)
        if old_kind != args.shadow_candidates:
            spec['interventions'] = list(spec.get('interventions', [])) + [dict(
                at_cycle=start_cycle, from_candidates=old_kind, to_candidates=args.shadow_candidates,
                scope='center historical candidate residuals; preserve old calibration separately')]
    if args.mother_boundary and config.get('mother_boundary') is None:
        from scripts.ib_local.navigation_mother_boundary import configure_mother_boundary
        configure_mother_boundary(engine)
        config['mother_boundary'] = dict(schema=1, migrated_at_cycle=start_cycle,
            target='actual mother-reply end before ambient continuation',
            evidence='bounded versioned real episode, shared transition and relation',
            q='mother residual applied before drafting', initialization='zero output')
    if args.persistent_question and config.get('persistent_question') is None:
        from scripts.ib_local.navigation_persistent_question import configure_persistent_question
        configure_persistent_question(engine)
        config['persistent_question'] = dict(schema=1, migrated_at_cycle=start_cycle,
            role='observed mother outcome', identity='episode slot and write version',
            evidence='pre-draft relation receipt with version validation',
            initialization='zero contribution; original state and navigation preserved')
    if args.bound_question_shadow and config.get('bound_question_shadow') is None:
        if engine.__class__.__name__ != 'PersistentQuestionEngine':
            raise ValueError('bound shadow requires the persistent-question body')
        from scripts.ib_local.navigation_direct_read import gain_state
        engine.bound_question_shadow = True
        # The candidate changed; do not reuse calibration learned for the
        # previous unrestricted local relation.
        if not hasattr(engine, 'shadow_gain_archive'):
            engine.shadow_gain_archive = []
        engine.shadow_gain_archive.append(dict(kind='before_bound_question', state=engine.shadow_gain_state))
        engine.shadow_gain_state = gain_state(engine.wood_decay)
        if engine.internal_pending is not None and 'shadow_forecast' in engine.internal_pending:
            engine.internal_pending['pre_bound_shadow_forecast'] = engine.internal_pending.pop('shadow_forecast')
        config['bound_question_shadow'] = dict(schema=1, migrated_at_cycle=start_cycle,
            receipt='current pre-draft retained relation, exact versions',
            calibration='new; preceding shadow calibration archived',
            scope='same local ridge solve with imagined boundary evidence; not full Adam')
    if args.joint_question_update and config.get('joint_question_update') is None:
        if engine.__class__.__name__ != 'PersistentQuestionEngine' or not getattr(engine, 'bound_question_shadow', False):
            raise ValueError('joint relation update requires the bound-question shadow')
        from scripts.ib_local.navigation_direct_read import gain_state
        engine.joint_question_update = True
        if not hasattr(engine, 'shadow_gain_archive'):
            engine.shadow_gain_archive = []
        engine.shadow_gain_archive.append(dict(kind='before_joint_question', state=engine.shadow_gain_state))
        engine.shadow_gain_state = gain_state(engine.wood_decay)
        if engine.internal_pending is not None and 'shadow_forecast' in engine.internal_pending:
            engine.internal_pending['pre_joint_shadow_forecast'] = engine.internal_pending.pop('shadow_forecast')
        config['joint_question_update'] = dict(schema=1, migrated_at_cycle=start_cycle,
            actual='version-valid observed next decision boundary, including mother and ambient',
            imagined='additional candidate next boundary, never committed',
            operation='same bounded local ridge solve; not an Adam shadow',
            calibration='new; earlier calibration and pending forecast archived')
    if args.align_question_boundary and config.get('align_question_boundary') is None:
        if engine.__class__.__name__ != 'PersistentQuestionEngine' or not getattr(engine, 'joint_question_update', False):
            raise ValueError('boundary alignment requires joint-question update')
        from scripts.ib_local.navigation_direct_read import gain_state
        engine.align_question_boundary = True
        engine.shadow_gain_archive.append(dict(kind='before_boundary_alignment', state=engine.shadow_gain_state))
        engine.shadow_gain_state = gain_state(engine.wood_decay)
        if engine.internal_pending is not None and 'shadow_forecast' in engine.internal_pending:
            engine.internal_pending['pre_alignment_shadow_forecast'] = engine.internal_pending.pop('shadow_forecast')
        config['align_question_boundary'] = dict(schema=1, migrated_at_cycle=start_cycle,
            scope='capture once before pre-draft relation and shadow preview',
            calibration='new; earlier calibration and pending forecast archived')
    if args.mother_shadow and config.get('mother_shadow') is None:
        from scripts.ib_local.navigation_shadow_preview import enable_mother_shadow
        enable_mother_shadow(engine)
        config['mother_shadow'] = dict(schema=1, migrated_at_cycle=start_cycle,
            evidence='versioned mother-end observation before ambient input',
            operation='same local ridge solve for real and imagined mother evidence',
            calibration='new; earlier calibration and pending forecast archived',
            continuation='mother-end latent through existing continuation; approximation')
    if args.gain_clipping and config.get('gain_clipping') is None:
        from scripts.ib_local.navigation_gain_clipping import configure_gain_clipping
        configure_gain_clipping(engine)
        config['gain_clipping'] = dict(schema=1, migrated_at_cycle=start_cycle,
            limit='three times prior clipped absolute innovation EMA',
            initial_scale='median absolute historical prequential innovation, last 32 unmerged records',
            scope='wood evidence gain base update only; raw gains and other channels remain unchanged',
            initial_value=float(engine.model.wood_evidence.gain_innovation_scale))
    if args.causal_program and config.get('causal_program') is None:
        from scripts.ib_local.navigation_causal_program import migrate_causal_program
        migrate_causal_program(engine)
        config['causal_program'] = dict(schema=1, migrated_at_cycle=start_cycle,
            relation_capacity=engine.model.causal_relations.capacity,
            evidence_budget=engine.model.causal_relations.evidence_budget,
            roles=['condition', 'subject=continuing body', 'action', 'mother', 'decision'],
            program=['body transition', 'mother response', 'shared evidence U', 'ambient transport', 'continuation'],
            uncertainty='normal-inverse-gamma residual operator in current body coordinates',
            calibration='new internal and shadow scores; previous history and pending labels retained',
            information='conditional operator quadrature diagnostic, no extra question reward')
    if args.head_coupling is not None:
        if config.get('learned_head_coupling') is not None:
            if config['learned_head_coupling']['kind'] != args.head_coupling:
                raise ValueError('cannot reinterpret an existing learned interaction')
        else:
            from scripts.ib_local.navigation_learned_coupling import configure_learned_coupling
            configure_learned_coupling(engine,args.head_coupling,calibrate=True)
            config['learned_head_coupling']=dict(schema=1,kind=args.head_coupling,
                migrated_at_cycle=start_cycle,
                learning='same real response loss and policy replay, one differentiable quiet prefix',
                retained='S/P, original weights and Adam, causal relations, world, pending credit',
                initialization='exact reference potential' if args.head_coupling=='weighted' else
                               'positive attention energy; initial force norm matched on inherited S',
                charge='original Q not assumed conserved for learned potentials')
    if (getattr(args, 'joint_world_cycle', False) and config.get('joint_world_cycle') is not None
            and config['joint_world_cycle']['proposal_budget'] != args.proposal_budget):
        raise ValueError('cannot silently change the saved joint proposal budget')
    if getattr(args, 'joint_world_cycle', False) and config.get('joint_world_cycle') is None:
        from scripts.ib_local.navigation_joint_cycle import migrate_joint_cycle
        migrate_joint_cycle(engine, args.proposal_budget)
        config['joint_world_cycle'] = dict(schema=1,proposal_budget=args.proposal_budget,
            migrated_at_cycle=start_cycle,settlement='world_stream',
            observations='same actual caregiver prefix and ambient stream, every byte learned once',
            utility='mean source-role joint predictive improvement on still-unlearned suffixes',
            planning='multiple concrete utterances through the same evidence U and continuation',
            internal='input-free S/P continuation; no prescribed goal or cadence',
            retained='all original parameters, Adam, S/P, episode evidence and actual pending credit')
        config['common_settlement'] = 'world_stream'
    if getattr(args, 'generative_relations', False) and config.get('generative_relations') is None:
        from scripts.ib_local.navigation_generative_cycle import configure_generative_cycle
        configure_generative_cycle(engine)
        config['generative_relations'] = dict(schema=1, migrated_at_cycle=start_cycle,
            grammar='shared response/transport/body-transition/continuation programs',
            binding='condition, action or response open role; same learned selector for internal work',
            revision='same finite evidence U, functional scope sharing/refutation',
            actor='all binding and internal choices join the original delayed policy trace',
            preserved='original parameters, Adam, S/P, world, facts and pending credit')
    if getattr(args, 'repair_gain_units', False) and config.get('gain_units') is None:
        from scripts.ib_local.navigation_gain_units import configure_gain_units
        configure_gain_units(engine)
        config['gain_units'] = dict(schema=1, repaired_at_cycle=start_cycle,
            critic_scale=100., wood_scale=10., raw_scale=1.,
            repair='TD bootstrap divided by critic scale; wood logits converted before critic precision',
            retained='all old weights, optimizer, calibration, real gains, history and pending participation',
            previous='legacy bootstrap used /10 with a 100*g critic; effective discount was 10*gamma')


def attach_persistent_archive(engine, config, args):
    """Reopen the bound archive or attach the explicitly requested fresh workspace."""
    archive_manifest = config.get('causal_archive')
    archive_directory = getattr(args, 'causal_storage', None)
    if archive_manifest is not None or archive_directory is not None:
        from scripts.ib_local.causal_archive import attach_archive
        budgets = archive_manifest['budgets'] if archive_manifest is not None else dict(
            episodes=getattr(args, 'causal_episode_capacity', 65536),
            relations=getattr(args, 'causal_relation_capacity', 65536), max_bytes=512*1024*1024)
        attach_archive(engine, archive_directory or args.output/'causal_work', manifest=archive_manifest,
                       episode_capacity=budgets['episodes'], relation_capacity=budgets['relations'],
                       max_bytes=budgets['max_bytes'])
        if 'gdn_association_binding' in config:
            from scripts.ib_local.gdn_process import validate_archive_binding
            validate_archive_binding(engine, config)


def configure_relation_state(engine, config, args, start_cycle, *, revision_schema=None):
    """Reinstate saved relation laws and apply upgrades in dependency order."""
    if config.get('shared_unknowns') is not None or getattr(args,'shared_unknowns',False):
        from scripts.ib_local.shared_unknown_bindings import configure_shared_unknowns
        configure_shared_unknowns(engine)
        if config.get('question_evidence_chain') is not None or int(getattr(engine, 'question_chain_schema', 0) or 0) >= 1:
            from scripts.ib_local.question_evidence_chain import ensure_tables
            ensure_tables(engine.model._causal_archive)
        if config.get('shared_unknowns') is None:
            config['shared_unknowns'] = dict(schema=1,migrated_at_cycle=start_cycle,
                capacity=engine.model._causal_archive.budgets['relations'],
                evidence_budget=engine.model.causal_relations.evidence_budget,
                identity='typed open port and exact known premises; explicit recall preserves the question',
                storage='same causal SQLite; raw premises and versioned real episode references',
                learning='same current encoder, typed mechanism, U and delayed actor; no new reward')
    if getattr(args,'shared_relation_basis',False) and config.get('shared_relation_basis') is None:
        from scripts.ib_local.shared_relation_basis import configure_shared_relation_basis
        receipt=configure_shared_relation_basis(engine,initialize=True)
        config['shared_relation_basis']=dict(schema=1,features=[4,5],
            migrated_at_cycle=start_cycle,initialization=receipt,
            semantics='learned common role coordinates; same bounded posterior/U throughout navigation',
            noise='learned pooled real-evidence prior, no local unit reset',
            retained='all original parameters and Adam, S/P, actual facts, world and pending participation')
    if getattr(args, 'relation_read_spec', None) is not None:
        from scripts.ib_local.relation_read_adoption import request as adopt
        adopt(engine, config, json.loads(args.relation_read_spec.read_text(encoding='utf-8')))
    if (config.get('joint_relation_update') is not None or getattr(args,'joint_relation_update',False)
            or getattr(args,'unified_relation_evidence',False) or getattr(args,'qualified_delayed_evidence',False)):
        from scripts.ib_local.joint_relation_update import configure_joint_relation_update
        spec=config.get('joint_relation_update')
        inherited_revision=(spec or {}).get('implementation_revision',1)
        revision=(4 if getattr(args,'qualified_delayed_evidence',False) else
                  max(3,inherited_revision) if getattr(args,'unified_relation_evidence',False) else
                  max(2,inherited_revision) if getattr(args,'joint_relation_update',False) else inherited_revision)
        configure_joint_relation_update(engine,revision=revision)
        if config.get('joint_relation_update') is None:
            from scripts.ib_local.joint_relation_update import seed_actual_uses
            journal=args.checkpoint.parent/'metrics.jsonl'
            rows=(json.loads(s) for s in journal.read_text(encoding='utf-8').splitlines() if s.strip())
            dependencies=seed_actual_uses(engine,rows)
            config['joint_relation_update']=dict(schema=1,migrated_at_cycle=start_cycle,
                dependencies=dependencies,
                variables='versioned shared unknown -> bounded dependent relation uses',
                organization='same shared coordinates and noise prior as prediction',
                overlap='normalized precision quadratic solve at the same bound decision port')
        old_revision=config['joint_relation_update'].get('implementation_revision',1)
        if old_revision!=revision:
            config['joint_relation_update']['implementation_migration']=dict(
                source_cycle=start_cycle,previous=old_revision,current=revision,
                change=('delayed target exclusion follows committed fact identity; recycled addresses keep old participants'
                        if revision>=4 else 'canonical fact IDs for prediction, organization, replay and persistent commit'
                        if revision>=3 else 'accepted sharing propagates variable uses; D-optimal common role retention'))
        config['joint_relation_update']['implementation_revision']=revision
    if revision_schema is None and getattr(args, 'shared_revision_learning', False):
        revision_schema = 7
    if revision_schema is not None:
        from scripts.ib_local.finite_use_value import configure_revision_learning
        configure_revision_learning(engine, config, schema=revision_schema)
    else:
        from scripts.ib_local.revision_rules import revision_of
        if revision_of(engine):
            from scripts.ib_local.finite_use_value import ensure_revision_archive
            ensure_revision_archive(engine, revision_of(engine))
    reference_write_cap = getattr(args, 'relation_reference_write_cap', None)
    if reference_write_cap is not None or 'relation_reference_write_cap' in config:
        from scripts.ib_local.joint_relation_update import configure_reference_write_cap
        configure_reference_write_cap(engine, config, reference_write_cap)


def apply_body_extensions(engine, config, args, start_cycle):
    """Apply requested topology changes and bind the effective optimizer policy."""
    if getattr(args, 'content_question', False) and config.get('content_question') is None:
        from scripts.ib_local.question_language_port import configure_content_question
        configure_content_question(engine)
        config['content_question'] = dict(schema=1,migrated_at_cycle=start_cycle,
            transition='question-conditioned feature modulation before the existing GDN injection layer',
            scope='pending preparation and self-hearing; direct byte bias only on speech outputs',
            learning='same real response CE, latent losses and actual delayed draft policy credit',
            retained='all inherited weights, Adam, continuous S/P, facts, world and pending credit')
    if getattr(args, 'grow_body', None) is not None:
        if config.get('body_growth') is not None:
            raise ValueError('this individual already has the declared growth')
        from scripts.ib_local.navigation_body_growth import configure_body_growth
        growth = json.loads(args.grow_body.read_text(encoding='utf-8'))
        spec = dict(schema=1, backbone=growth['backbone'], seed=111435,
                    source_cycle=start_cycle, feature_width=engine.model.memory.width,
                    mapping='duplicate heads/channels, split weights, identity depth, learned stable fact bridges')
        # Read-only numerical admission precedes the irreversible learning path.
        from scripts.ib_local.navigation_growth_admission import grow_with_checks
        receipt = grow_with_checks(engine, spec)
        config['body_growth'] = spec
        config['bfss_dynamics']['coupling'] = engine.bfss_coupling
        config['neural_parameters'] = receipt['parameters']
        (args.output/'growth_admission.json').write_text(
            json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if getattr(args,'variable_expression',False):
        if config.get('variable_expression') is not None:
            raise ValueError('variable expression already inherited')
        from scripts.ib_local.variable_expression import configure_variable_expression
        configure_variable_expression(engine)
        archive=getattr(engine.model,'_causal_archive',None)
        attachment=None
        if archive is not None:
            from scripts.ib_local.causal_archive import grow_utterance_attachment
            attachment=grow_utterance_attachment(archive)
        config['variable_expression']=dict(schema=1,cap=128,
            migrated_at_cycle=start_cycle,stopping='learned content and remaining-budget handover',
            reward='inherited actual source learning progress; no length reward',attachment=attachment)
    if getattr(args, 'past_present_coevolution', None) is not None:
        if config.get('past_present_coevolution') is not None:
            raise ValueError('co-evolution already inherited; do not migrate twice')
        from scripts.ib_local.past_present_coevolution import configure_coevolution
        spec = json.loads(args.past_present_coevolution.read_text(encoding='utf-8'))
        receipt = configure_coevolution(engine, spec)
        config['past_present_coevolution'] = dict(spec, migrated_at_cycle=start_cycle,
            source_checkpoint=str(args.checkpoint),
            semantics='versioned actual anchors; causal contextual field through all depth/time cells',
            learning='same actual language, latent, outcome and delayed policy objectives',
            retained='physical S/P, trained parameters, Adam, evidence, world and pending participation')
        config['neural_parameters'] = receipt['total_parameters']
        (args.output/'coevolution_admission.json').write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    from scripts.ib_local.optimizer_policy import configure as configure_optimizer
    configure_optimizer(engine, config, getattr(args, 'optimizer_policy', None), start_cycle)
    if getattr(args, 'adaptive_dynamics', False) and config.get('adaptive_dynamics') is None:
        from scripts.ib_local.adaptive_hamiltonian import configure as configure_adaptive
        configure_adaptive(engine)
        config['adaptive_dynamics'] = dict(schema=1, adopted_at_cycle=start_cycle,
            features='per-head positive frequency, boundary-context gain, positive strength, invariant pair attention',
            credit='exact local quiet sensitivities to first true response and actual action-score replay',
            scope='no lifetime weight Jacobian; fixed numerical dt; same real losses')
        config['neural_parameters'] = sum(p.numel() for p in engine.model.parameters())


def adopt_spectrum(engine, config, args, start_cycle, source_sha):
    """Complete the explicit spectrum admission at an empty journal boundary."""
    if not getattr(args, 'adaptive_spectrum', False):
        return False
    if config.get('adaptive_dynamics') is None or config.get('adaptive_frequency_spectrum') is not None:
        raise ValueError('spectrum requires existing adaptive dynamics and a single explicit migration')
    journal_path = args.output/'events.autonomous.pending.jsonl'
    if journal_path.exists():
        from scripts.ib_local.event_journal import complete_jsonl
        records = complete_jsonl(journal_path)
        if len(records) != 1 or records[0]['base_cycle'] != engine.autonomous_event_clock:
            raise ValueError('recover and save all pending events before changing the spectrum')
    from scripts.ib_local.adaptive_spectrum import admit
    receipt = admit(engine)
    config['adaptive_frequency_spectrum'] = dict(receipt, adopted_at_cycle=start_cycle,
        source_sha256=source_sha)
    (args.output/'spectrum_admission.json').write_text(json.dumps(
        config['adaptive_frequency_spectrum'], indent=2)+'\n', encoding='utf-8')
    return True


def configure_event_scheduler(engine, config, args, start_cycle):
    """Restore or explicitly adopt autonomous event scheduling."""
    if getattr(args, 'autonomous_events', False) or config.get('autonomous_events') is not None:
        from scripts.ib_local.autonomous_cycle import configure as configure_autonomous
        configure_autonomous(engine)
        config.setdefault('autonomous_events', dict(schema=1, adopted_at_cycle=start_cycle,
            scheduling='independent internal, release, actual boundary events',
            credit='bounded existing-selector score; same real delayed actor settlement',
            no_input='no new bytes, facts, external clock, gain or optimizer update',
            forced_world_cadence=False))
