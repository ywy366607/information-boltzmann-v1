"""Continue the 6 Nov navigation individual in the existing mother world.

The caller chooses an output directory; the source is never overwritten.
Saving follows every committed interaction. Failures propagate without
turning a failed external API request into a fabricated silent observation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.ib_local.mother_checkpoint import save
from scripts.ib_local.life_card import export_live
from scripts.ib_local.run_causal_water_reply import sha256_file
from scripts.ib_local.continuation_migrations import internal_mode_config
from scripts.ib_local.life_runtime import prepare_continuation as assemble_continuation, prepare_world
from scripts.native_policy_activation_storage import (
    add_storage_arguments, configure_runtime_storage, event_storage, storage_options)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('E:/cgb_causal_wood_20261106/direct_pair_replay_fixed/train_real_causal/last.pt.gz')


def continuation_parser(*, for_loading=False):
    """Shared CLI defaults; the owner uses exactly the existing restore options."""
    p = argparse.ArgumentParser(description=__doc__)
    add_storage_arguments(p)
    p.add_argument('--checkpoint', type=Path, default=SOURCE)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cycles', type=int, required=not for_loading)
    p.add_argument('--mode', choices=('real','blocked'), default='real')
    p.add_argument('--speech-only', action='store_true',
                   help='keep episodic reads, but expose only silence and generated speech')
    p.add_argument('--device', choices=('cuda','cpu'), default='cuda',
                   help='explicit execution backend; CPU can validate the same complete model')
    p.add_argument('--table-storage', type=Path,
                   help='directory for a private disk-backed fast-table workspace')
    p.add_argument('--causal-storage', type=Path,
                   help='enable a unified SSD episode/relation archive with a private work file')
    p.add_argument('--causal-episode-capacity', type=int, default=65536)
    p.add_argument('--causal-relation-capacity', type=int, default=65536)
    p.add_argument('--generative-relations', action='store_true',
                   help='explicit whole-loop typed binding/program/evidence/internal-work migration')
    p.add_argument('--shared-unknowns', action='store_true',
                   help='persist typed questions and actual constraints across relation identities')
    p.add_argument('--content-question', action='store_true',
                   help='explicit recurrent question conditioning and speech/listening scope repair')
    p.add_argument('--grow-body', type=Path,
                   help='explicit function-preserving deep/width growth configuration')
    p.add_argument('--variable-expression',action='store_true',
                   help='learn content/budget-conditioned handover, up to 128 bytes')
    p.add_argument('--past-present-coevolution', type=Path,
                   help='explicit all-layer causal retrieved-field migration specification')
    p.add_argument('--admit-only',action='store_true',
                   help='save the complete migrated individual without calling the world or updating it')
    p.add_argument('--autonomous-events', action='store_true',
                   help='explicit independent internal/release/world event scheduling; same learned selector')
    p.add_argument('--adaptive-dynamics', action='store_true',
                   help='learn per-head timescales and invariant content coupling with bounded quiet sensitivities')
    p.add_argument('--adaptive-spectrum', action='store_true',
                   help='explicit actual-state admission of log-spaced clocks and fixed phase-ellipse scale')
    p.add_argument('--resume-output',action='store_true',
                   help='resume this output directory from its own last complete checkpoint')
    p.add_argument('--profile-first-event',action='store_true',
                   help='record actual end-to-end Python dispatch/wait costs for one real event')
    p.add_argument('--learning-audit-cycles',type=int,default=0,
                   help='observe this many original events, then remove all learning audit hooks')
    p.add_argument('--learning-audit-output',type=Path,
                   help='new JSON report for bounded per-layer learning observation')
    p.add_argument('--checkpoint-compression-level',type=int,choices=range(0,10),
                   help='explicit lossless compression policy; 0 favors commit speed')
    p.add_argument('--checkpoint-compressor', choices=('gzip', 'isal'),
                   help='saved lossless execution policy; isal uses bounded parallel compression')
    p.add_argument('--checkpoint-compression-workers', type=int, choices=(1,2,4),
                   help='explicit isal worker count; inherited on restore')
    p.add_argument('--checkpoint-every', type=int, default=1,
                   help='complete snapshot cadence; text-only durable event recovery between snapshots')
    p.add_argument('--shared-revision-learning', action='store_true',
                   help='learn shared revision from strict earlier real supports, consolidate useful corrections and compose witnessed goals (schema 7)')
    p.add_argument('--optimizer-policy', choices=('adamw','budgeted','cgb_cpd'),
                   help='explicit boundary adoption; otherwise inherit the saved optimizer')
    p.add_argument('--repair-gain-units', action='store_true',
                   help='explicit repair of raw-gain/wood/critic units; preserve inherited weights and moments')
    p.add_argument('--ambient-policy', choices=('reply','quiet'),
                   help='explicit event-boundary migration of inherited ambient navigation')
    p.add_argument('--world-source', choices=('mother', 'text'),
                   help='explicit external boundary migration; text disables every caregiver API call')
    p.add_argument('--text-navigation', choices=('legacy', 'stable_context_v1'),
                   help='explicit stable world-address migration; otherwise inherit the saved rule')
    p.add_argument('--natural-text-manifest', type=Path,
                   help='append-only natural-text supply; preserve all previous byte addresses')
    p.add_argument('--mother-policy', choices=('legacy', 'responsive', 'responsive_v2', 'responsive_v3'),
                   help='explicit event-boundary caregiver strategy migration')
    p.add_argument('--shared-cache', type=Path, help='bounded shared actual-reply audit cache')
    p.add_argument('--mother-context', choices=('segmented', 'dsh'),
                   help='explicit caregiver-context migration; otherwise inherit the checkpoint')
    p.add_argument('--mother-harness-url', help='loopback URL of the official DSH mother service')
    p.add_argument('--mother-session', help='independent DSH branch identity; otherwise inherit it')
    p.add_argument('--life-card', type=Path,
                   help='explicit saved-snapshot card path under data/harness/life; DSH defaults to a branch card')
    p.add_argument('--fused-decode-step', action='store_true',
                   help='FP32 five-kernel original one-byte GDN execution; inherit on restore')
    p.add_argument('--native-replay-batch-size', type=int, choices=(1,2,4,8),
                   help='bounded private read-only trajectories; preserve each versioned mask')
    p.add_argument('--reuse-objective-logits', action='store_true',
                   help='reuse actual objective logits for arrived-language factual use')
    p.add_argument('--stop-file', type=Path, help='finish the current event then stop if this file exists')
    p.add_argument('--internal-rollout', choices=('observe', 'real'),
                   help='explicit long-head migration to actual next-decision boundaries')
    p.add_argument('--allow-internal-mode-change', action='store_true',
                   help='record a research control; keep inherited body/world/calibration')
    p.add_argument('--bfss-dynamics', action='store_true',
                   help='explicitly migrate existing internal rollout to matrix momentum')
    p.add_argument('--bfss-quiet-mode', choices=('enabled', 'disabled'),
                   help='record a decision-boundary intervention; real P writes continue')
    p.add_argument('--momentum-wood', action='store_true',
                   help='add trainable action-time P read to existing wood transition')
    p.add_argument('--relation-wood', action='store_true',
                   help='construct local transition relations from actual boundary evidence')
    p.add_argument('--question-context', action='store_true',
                   help='condition utterance on a pre-draft local relation query')
    p.add_argument('--shadow-preview', action='store_true',
                   help='observe bounded imagined relation updates; no policy delivery')
    p.add_argument('--shadow-mode', choices=('observe', 'real'),
                   help='explicitly select calibrated shadow contribution to choice')
    p.add_argument('--shadow-candidates', choices=('raw', 'centered'),
                   help='explicit candidate generation migration at a decision boundary')
    p.add_argument('--mother-boundary', action='store_true',
                   help='learn the observed end-of-mother-reply boundary in the same body')
    p.add_argument('--persistent-question', action='store_true',
                   help='retain bounded versioned pre-draft relation receipts')
    p.add_argument('--bound-question-shadow', action='store_true',
                   help='use the retained relation receipt for shadow updates')
    p.add_argument('--joint-question-update', action='store_true',
                   help='include the actual retained next boundary in both real and shadow relation solves')
    p.add_argument('--align-question-boundary', action='store_true',
                   help='capture actual next boundary before both draft and shadow')
    p.add_argument('--mother-shadow', action='store_true',
                   help='use versioned mother-end evidence in the shared shadow relation')
    p.add_argument('--question-parent-carry', action='store_true',
                   help='carry the reactivated real mother evidence into the next fixed-size question receipt')
    p.add_argument('--causal-program', action='store_true',
                   help='execute the shared typed relation, posterior revision, and mother/ambient planning graph')
    p.add_argument('--head-coupling', choices=('weighted','free'),
                   help='learn per-layer head interaction through actual language replay')
    p.add_argument('--joint-world-cycle', action='store_true',
                   help='joint source-aware learning, concrete language search and internal continuation')
    p.add_argument('--proposal-budget', type=int, default=4,
                   help='finite concrete language proposals for an explicit joint-cycle migration')
    p.add_argument('--validate-every', type=int, default=0,
                   help='optional fixed independent sidecars; zero preserves legacy runner')
    p.add_argument('--validation-bytes', type=int, default=8192)
    p.add_argument('--mother-validation', type=Path,
                   default=ROOT/'results/cgb_mother_continuation_20261110/validation/mother_validation.bin')
    p.add_argument('--gain-clipping', action='store_true',
                   help='bound only gain forecast innovations using prior observed scale')
    p.add_argument('--shared-relation-basis',action='store_true',
                   help='explicit shared four/five-coordinate causal mechanism migration')
    p.add_argument('--relation-read-spec', type=Path,
                   help='explicit settled-boundary native relation metric and independent resource specification')
    p.add_argument('--joint-relation-update',action='store_true',
                   help='joint scope U, persistent variable dependencies and legal output reconciliation')
    p.add_argument('--relation-reference-write-cap', type=int, choices=(6, 7, 8),
                   help='private quota for real relation reference writes only')
    p.add_argument('--reference-use', action='store_true',
                   help='retain shared references by their later predictive use')
    p.add_argument('--unified-relation-evidence',action='store_true',
                   help='explicit revision 3: same stable facts for prediction, organization and commit')
    p.add_argument('--qualified-delayed-evidence',action='store_true',
                   help='explicit revision 4: delayed target exclusion by committed fact identity')
    return p


def prepare_continuation(args, *, provider_factory=None, resume_output=False, publish_initial=True):
    # Historical runners can still supply their publication callbacks.
    return assemble_continuation(
        args, provider_factory=provider_factory, resume_output=resume_output,
        publish_initial=publish_initial, save_checkpoint=save, publish_card=export_live, root=ROOT,
    )


def main():
    args = continuation_parser().parse_args()
    loaded = prepare_continuation(args,resume_output=args.resume_output)
    engine, config, start_cycle = loaded.engine, loaded.config, loaded.cycle
    if torch.device(engine.device).type == 'cuda':
        configure_runtime_storage(engine, args.output/'activations', **storage_options(args))
    if args.admit_only:
        print(json.dumps(dict(status='admitted_without_training',cycle=start_cycle,
            parameters=sum(p.numel() for p in engine.model.parameters()),
            checkpoint=str(args.output/'last.pt.gz'),world_calls=0,optimizer_updates=0)),flush=True)
        return
    evaluation = None
    validation_schedule = loaded.validation_schedule
    if validation_schedule is not None:
        from scripts.ib_local.run_language_navigation_v2 import validate
        validation_bytes = validation_schedule['bytes_each']
        raw=np.load(ROOT/'data/ib_owt_10000/validation.npy',mmap_mode='r')
        token_offset=json.loads((ROOT/'data/ib_owt_10000/tokenizer.json').read_text())['offset']
        raw=np.asarray(raw[:2*(262144+validation_bytes+1)])
        owt=(raw[raw>=token_offset]-token_offset)[262144:262144+validation_bytes+1].astype(np.uint8)
        mom=np.frombuffer(args.mother_validation.read_bytes(),dtype=np.uint8)[:validation_bytes+1]
        if len(owt)!=validation_bytes+1 or len(mom)!=validation_bytes+1:
            raise ValueError('fixed validation data too short')
        text_manifest=config.get('natural_text_corpus')
        fineweb=None
        if text_manifest is not None:
            import hashlib
            raw_text=Path(text_manifest['validation_path']).read_bytes()
            if hashlib.sha256(raw_text).hexdigest()!=text_manifest['validation_sha256']:
                raise ValueError('natural text validation source changed')
            fineweb=np.frombuffer(raw_text,dtype=np.uint8)[:validation_bytes+1]
            if len(fineweb)!=validation_bytes+1:
                raise ValueError('natural text validation too short')
        def evaluation():
            contribution = {}
            if config.get('world_source') == 'text':
                from scripts.audit_language_contribution import language_contribution
                contribution['owt'] = language_contribution(engine.model,engine.table,owt)
            scores = dict(owt_nll=(contribution['owt']['full_nll'] if contribution else
                                  validate(engine.model,engine.table,owt)),
                        mother_nll=validate(engine.model,engine.table,mom),
                        bytes_each=validation_bytes,
                        scope='fixed cold sidecars; no gradient or live-state reset; no navigation during sidecar')
            if fineweb is not None:
                if contribution:
                    contribution['fineweb'] = language_contribution(engine.model,engine.table,fineweb)
                    scores['fineweb_nll'] = contribution['fineweb']['full_nll']
                else:
                    scores['fineweb_nll']=validate(engine.model,engine.table,fineweb)
            if contribution: scores['language_contribution'] = contribution
            return scores
        initial_name=(f'resume_validation_{start_cycle}.json' if args.resume_output
                      else 'initial_validation.json')
        (args.output/initial_name).write_text(json.dumps(evaluation(),indent=2),encoding='utf-8')
    if config.get('autonomous_events') is not None:
        from scripts.ib_local.autonomous_runtime import run as run_autonomous
        return run_autonomous(args, loaded, evaluation, ROOT)
    from scripts.ib_local.body_weight_update import count_optimizer_updates
    with count_optimizer_updates(engine) as actual_updates:
        return _run_continuation(args, loaded, evaluation, actual_updates)


def _run_continuation(args, loaded, evaluation, actual_updates):
    from scripts.ib_local.continuation_schedule import validation_due

    engine, config, start_cycle = loaded.engine, loaded.config, loaded.cycle
    life_card, life_branch = loaded.life_card, loaded.life_branch
    source, source_sha = loaded.source, loaded.source_sha
    start = time.perf_counter()
    completed = 0
    learning_audit = None
    if args.learning_audit_cycles:
        if args.learning_audit_cycles < 1 or args.learning_audit_output is None:
            raise ValueError('positive learning audit budget and explicit output required')
        from scripts.ib_local.learning_dynamics_audit import LearningDynamicsAudit
        learning_audit = LearningDynamicsAudit(engine.model,engine.optimizer,
            args.learning_audit_output,args.learning_audit_cycles)
    if config.get('body_growth') is not None and not hasattr(engine,'growth_optimizer_updates'):
        prior_rows=[]
        prior_path=args.output/'metrics.jsonl'
        if args.resume_output and prior_path.exists():
            prior_rows=[json.loads(line) for line in prior_path.read_text(encoding='utf-8').splitlines() if line]
        engine.growth_optimizer_updates=sum(r.get('updates',0) for r in prior_rows if r.get('cycle',0)<=start_cycle)
        engine.growth_external_bytes=sum(r.get('external_bytes',0) for r in prior_rows if r.get('cycle',0)<=start_cycle)
    if config.get('native_body') is not None:
        from scripts.ib_local.native_navigation_body import restore_birth_counters, record_birth_event
        restore_birth_counters(engine,start_cycle,args.output/'metrics.jsonl')
    if args.checkpoint_every < 1:
        raise ValueError('checkpoint cadence must be positive')
    journal = None
    if args.checkpoint_every > 1 or (args.output/'events.pending.jsonl').exists():
        if config.get('world_source') != 'text':
            raise ValueError('event journal recovery requires the deterministic natural-text world')
        from scripts.ib_local.event_journal import EventJournal, execution_digest, rng_digest, complete_jsonl
        # A new output has already published its OWN complete snapshot. Its
        # config/branch/optimizer metadata can differ from the ancestor file.
        # Bind recovery to that published file, not the ancestor's SHA.
        anchor_sha = getattr(loaded,'checkpoint_sha',source_sha)
        if anchor_sha is None: anchor_sha = sha256_file(args.output/'last.pt.gz')
        journal = EventJournal(args.output, cycle=start_cycle, checkpoint_sha=anchor_sha,
                               code_sha=execution_digest(ROOT), config=config)
        if len(journal.pending) > args.cycles:
            raise ValueError('requested continuation ends before recorded pending events')
        # Recovery is execution of the already recorded observations, before
        # any new world action. Never silently skip a failed receipt.
        metrics = complete_jsonl(args.output/'metrics.jsonl')
        last_logged = max((r.get('cycle', 0) for r in metrics), default=start_cycle)
        for item in list(journal.pending):
            before = rng_digest()
            updates = actual_updates.value
            fallback_before=getattr(engine, '_batched_replay_fallbacks', 0)
            with event_storage(engine):
                row = engine.step(torch.randn(engine.model.encoder.out_features,32,device=engine.device))
            from scripts.ib_local.variable_expression import release_fallback_cache
            replay_cache_release=release_fallback_cache(engine,fallback_before)
            row['updates'] = actual_updates.value-updates
            if config.get('native_body') is not None:
                record_birth_event(engine, row)
            if config.get('body_growth') is not None:
                engine.growth_optimizer_updates += row['updates']
                engine.growth_external_bytes += row['external_bytes']
            journal.verify(item, row, before, rng_digest())
            if item['cycle'] > last_logged:
                restored_row = dict(item['row'], cycle=item['cycle'], recovered_from_event_journal=True)
                with (args.output/'metrics.jsonl').open('a', encoding='utf-8') as history:
                    history.write(json.dumps(restored_row,ensure_ascii=False)+'\n')
                    history.flush()
            completed += 1
        if completed:
            journal.bind(config, start_cycle+completed)
            committed_sha = save(engine, args.output, start_cycle+completed, config)
            journal.reset(start_cycle+completed, committed_sha)
            if life_card is not None:
                export_live(engine, checkpoint=args.output/'last.pt.gz', config=config,
                    cycle=start_cycle+completed, row=row, output=life_card['path'],
                    branch_id=life_branch, committed_sha=committed_sha)
    with (args.output/'metrics.jsonl').open('a' if args.resume_output else 'w',encoding='utf-8') as log:
        last_saved_cycle = start_cycle+completed
        last_row = None
        for i in range(completed, args.cycles):
            if args.stop_file is not None and args.stop_file.exists():
                break
            before_updates=actual_updates.value
            event_start=time.perf_counter()
            rng_before = rng_digest() if journal is not None else None
            profiler=None
            if args.profile_first_event and i==0:
                import cProfile
                profiler=cProfile.Profile();profiler.enable()
            if getattr(engine,'pending_relation_read_spec',None) is not None:
                from scripts.ib_local.relation_read_adoption import apply_requested
                apply_requested(engine,config)
            fallback_before=getattr(engine, '_batched_replay_fallbacks', 0)
            with event_storage(engine):
                row = engine.step(torch.randn(engine.model.encoder.out_features,32,device=engine.device))
            from scripts.ib_local.variable_expression import release_fallback_cache
            replay_cache_release=release_fallback_cache(engine,fallback_before)
            if profiler is not None:
                import pstats
                profiler.disable()
                profiler.dump_stats(str(args.output/'first_event.prof'))
                with (args.output/'first_event_profile.txt').open('w',encoding='utf-8') as profile_log:
                    pstats.Stats(profiler,stream=profile_log).sort_stats('cumulative').print_stats(65)
            event_seconds=time.perf_counter()-event_start
            row['updates']=actual_updates.value-before_updates
            row['cumulative_optimizer_updates']=actual_updates.value
            if config.get('native_body') is not None:
                record_birth_event(engine,row)
            if config.get('body_growth') is not None:
                engine.growth_optimizer_updates+=row['updates']
                engine.growth_external_bytes+=row['external_bytes']
                row['since_growth_updates']=engine.growth_optimizer_updates
                row['since_growth_external_bytes']=engine.growth_external_bytes
            cycle = start_cycle+i+1
            if journal is not None:
                journal.append(cycle, row, rng_before, rng_digest())
            # Every result has a durable receipt. Complete checkpoints and
            # hash-bound life cards share one publication boundary.
            save_start=time.perf_counter()
            due = (cycle-last_saved_cycle >= args.checkpoint_every or i+1 == args.cycles or
                   (args.stop_file is not None and args.stop_file.exists()) or
                   (evaluation is not None and validation_due(cycle, validation_schedule)))
            committed_sha = None
            if due:
                if journal is not None: journal.bind(config, cycle)
                committed_sha = save(engine,args.output,cycle,config)
                last_saved_cycle = cycle
                if journal is not None: journal.reset(cycle, committed_sha)
            row['runtime']=dict(event_seconds=event_seconds,
                checkpoint_seconds=time.perf_counter()-save_start,
                complete_checkpoint_cycle=last_saved_cycle, durable_event_cycle=cycle,
                external_bytes_per_event_second=row.get('external_bytes',0)/event_seconds,
                replay_fallback_cache_release=replay_cache_release,
                cuda_allocated_mib=torch.cuda.memory_allocated()/2**20 if engine.device.type=='cuda' else None,
                cuda_reserved_mib=torch.cuda.memory_reserved()/2**20 if engine.device.type=='cuda' else None,
                cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if engine.device.type=='cuda' else None,
                cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if engine.device.type=='cuda' else None)
            if due:
                from scripts.ib_local.optimizer_policy import diagnostics
                row['optimizer_plasticity'] = diagnostics(engine)
            if life_card is not None and due:
                export_live(engine, checkpoint=args.output/'last.pt.gz', config=config,
                            cycle=cycle, row=row, output=life_card['path'], branch_id=life_branch,
                            committed_sha=committed_sha)
            if evaluation is not None and validation_due(cycle, validation_schedule,
                                                         final=i+1==args.cycles):
                row['fixed_validation']=evaluation()
            row.update(cycle=cycle, mode=args.mode, elapsed_seconds=time.perf_counter()-start)
            log.write(json.dumps(row,ensure_ascii=False)+'\n')
            log.flush()
            if learning_audit is not None and learning_audit.active:
                learning_audit.finish_event(cycle,row)
            completed += 1
            last_row = row
            print(json.dumps({k:row.get(k) for k in
                ('cycle','choice','self_bytes','metal_g','wood_target','water_credit_records','world')},
                ensure_ascii=True),flush=True)
        # A STOP arriving between events still publishes the latest complete
        # organism; not just its most recent periodic snapshot.
        if last_saved_cycle < start_cycle+completed:
            cycle = start_cycle+completed
            if journal is not None: journal.bind(config, cycle)
            committed_sha = save(engine,args.output,cycle,config)
            if journal is not None: journal.reset(cycle, committed_sha)
            if life_card is not None:
                export_live(engine, checkpoint=args.output/'last.pt.gz', config=config,
                    cycle=cycle, row=last_row, output=life_card['path'], branch_id=life_branch,
                    committed_sha=committed_sha)
    if learning_audit is not None:
        learning_audit.close()
    (args.output/'completed.json').write_text(json.dumps(dict(status='complete' if completed==args.cycles else 'stopped',
        cycles=completed,requested_cycles=args.cycles,
        source_sha256=source_sha, final_cycle=start_cycle+completed,source=source),
        ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
