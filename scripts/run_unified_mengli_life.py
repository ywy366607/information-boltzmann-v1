"""Unified high-throughput MengLi life runner with existing DSH Mother & biofeedback mirror.

Combines:
  - Champion H-Net 4+24+4 + PhaseSpaceBoltzmann + RootLatentPlanning +
    LearnableAlifRhythm + 1600B calm flow (~350+ B/s, ~2.44 GiB peak VRAM),
  - Single UnifiedWorldPort (1 UTF-8 body boundary, zero extra body heads),
  - Existing DSH Mother (`FamilyCaregiver` + `DshMother` on `127.0.0.1:8902`)
    with adaptive developmental parenting plan, third-person bodily mirroring,
    `mirror_visible` / `book_only` perspective alternation, live human/guest
    inbox preemption, optional Chinese sidecar storybook stream, and
    cache-hit + compaction telemetry.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')

import numpy as np
import torch

PROJECT = Path('D:/information-boltzmann-v1').resolve()
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.ib_local.life_evaluation import (
    CLASSIC_TEXT_SPEC,
    FRESH_FACTS,
    FRESH_TEXT_SPEC,
    evaluate_checkpoint,
    sha256_file,
    write_json,
)


from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.revision_rules import Revision, SUPPORTED_REVISIONS


DEFAULT_CHAMPION = Path('D:/mengli-alif-hnet-1600b-flux-30min-20261124/body/last.pt.gz').resolve()
DEFAULT_HARNESS_URL = 'http://127.0.0.1:8902'


def _load_or_lock_eval_facts(engine, work_dir: Path):
    """Load the locked 64-fact anchor, or deterministically lock one from the body's relation bank."""
    candidates = [
        FRESH_FACTS,
        (PROJECT / 'data/eval/locked_eval_facts_64.pt').resolve(),
        (work_dir / 'locked_eval_facts_64.pt').resolve(),
    ]
    for path in candidates:
        if path.exists():
            return torch.load(path, map_location=engine.device, weights_only=False)

    from dataclasses import replace as _dc_replace
    from scripts.ib_local.causal_use_value import queries as _use_queries

    bank = engine.model.causal_relations
    all_indices = sorted(
        (i for i in range(bank.capacity) if int(bank.identity[i]) > 0),
        key=lambda i: int(bank.identity[i]),
    )
    fresh = []
    with torch.no_grad():
        for i in all_indices:
            st = bank.state(i)
            facts = tuple(_use_queries(engine, st))
            if not facts:
                continue
            st = _dc_replace(st, constraints=facts, evidence_bound=True, extra=(), organization=None, variable_uses=())
            for f in facts:
                fresh.append((st, f))
                if len(fresh) == 64:
                    break
            if len(fresh) == 64:
                break
    save_path = (work_dir / 'fallback_eval_facts_64.pt').resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fresh, save_path)
    print(f'[WARN] Locked external 64-fact anchor missing; using work-local fallback ({save_path.name}).', flush=True)
    return torch.load(save_path, map_location=engine.device, weights_only=False)


def calculate(text: str) -> str:
    """An ordinary world-side service with a small exact input language."""
    match = re.fullmatch(r'\s*([+-]?\d{1,6})\s*([+*/-])\s*([+-]?\d{1,6})\s*[?=]?\s*', text)
    if match is None:
        return 'Give me two numbers and an operation, for example 8 + 5.'
    left, op, right = match.groups()
    x, y = Fraction(int(left)), Fraction(int(right))
    if op == '/' and not y:
        return 'Division by zero is undefined.'
    result = {'+': x+y, '-': x-y, '*': x*y}.get(op)
    if result is None:
        result = x/y
    return f'{left} {op} {right} = {result}'


def _restore_unified_state_if_present(port, base_world, *, skip_dsh_session: bool = False,
                                     resume_growth_world: bool = False) -> bool:
    """Restore any inherited DSH/unified state carried inside `base_world.retained`.

    When `skip_dsh_session=True` (`--fresh-mother-session`), restores the port's
    storybook cursor and developmental plan while starting a clean DSH Mother
    conversation session (breaking any accumulated long-context opening lock-in).
    """
    retained = getattr(base_world, 'retained', None)
    if not isinstance(retained, dict):
        return False
    has_unified = 'mother_unified_port' in retained or 'mother_provider_state' in retained
    if not has_unified:
        return False
    merged = base_world.state_dict()
    merged.update(retained)
    if skip_dsh_session:
        merged.pop('mother_provider_state', None)
        merged.pop('mother_transcript', None)
    port.load_state_dict(merged, resume_growth_world=resume_growth_world)
    return True


def _git_head_sha() -> str | None:
    try:
        res = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def main():
    # UTF-8 is also the native world boundary; redirected Windows logs must
    # preserve the same characters, including an undecodable-byte marker.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    whole_run_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boundary-intervention', action='store_true',
                        help='learn native successor action effects from randomized v21 expression')
    parser.add_argument('--shared-boundary-intervention', action='store_true',
                        help='learn which successor effects transfer between observed contexts')
    parser.add_argument('--recipient-boundary-intervention', action='store_true',
                        help='learn recipient-set consequences and settle against the issued prefix value')
    parser.add_argument('--repair-observation-log', type=Path, default=None)
    parser.add_argument('--shared-revision-learning', action='store_true',
                        help='learn shared revision from strict earlier real supports, consolidate useful corrections and compose witnessed goals (schema 7)')
    parser.add_argument('--shared-revision-learning-schema', type=int, choices=range(Revision.FORWARD_ADAPTATION, SUPPORTED_REVISIONS.stop),
                        help='select the shared revision rule at this continuation boundary')
    parser.add_argument('--source', type=Path, default=DEFAULT_CHAMPION)
    parser.add_argument('--gdn-association', choices=('bind', 'equivalent', 'probe'),
                        help='stage and publish one reviewed terminal GDN term in this copied life')
    parser.add_argument('--native-process-state', action='store_true',
                        help='replace the parallel working recurrence with conditional inputs to the physical body')
    parser.add_argument('--work', type=Path, default=Path('D:/mengli-unified-life-20261124'))
    parser.add_argument('--temp-root', type=Path, default=Path('D:/mengli-unified-life-tmp'))
    parser.add_argument('--report', type=Path, default=PROJECT / 'results/published/cgb_unified_life_20261124.json')
    parser.add_argument('--budget-seconds', type=float, default=600.0)
    parser.add_argument('--max-mother-turns', type=int, default=0,
                        help='If >0, stop cleanly once this many DSH Mother turns complete (great for smoke tests)')
    parser.add_argument('--mother-request-budget', type=int,
                        help='Limit new Mother speech jobs for this run; 0 clears the inherited local limit')
    parser.add_argument('--eval-every-seconds', type=float, default=0.0)
    parser.add_argument('--eval-paired-chunk-bytes', type=int, default=640,
                        help='Optional paired FLUX chunk size alongside historical 128B anchor (0=off)')
    parser.add_argument('--eval-paired-every', type=int, default=2,
                        help='Run paired chunk-size FLUX probe at t=0 and every N periodic probes (default 2)')
    parser.add_argument('--save-every-seconds', type=float, default=300.0)

    # Existing DSH Mother Umwelt bridge & Membrane scheduling (NOT a second Mother).
    parser.add_argument('--umwelt-bridge-url', '--mother-harness-url', dest='mother_harness_url',
                        type=str, default=DEFAULT_HARNESS_URL,
                        help='Loopback URL of MengLi Membrane Bridge (default http://127.0.0.1:8902)')
    parser.add_argument('--branch-id', type=str, default=None)
    parser.add_argument('--no-mother', action='store_true', help='Disable DSH Mother (local storybook + inbox/tools only)')
    parser.add_argument('--mother-cooldown', type=int, default=3,
                        help='Min executive spikes between Mother turns when MengLi speaks')
    parser.add_argument('--mother-max-gap', type=int, default=8,
                        help='Max executive spikes before Mother checks in even during quiet reading')
    parser.add_argument('--mirror-ratio', type=float, default=0.7,
                        help='Fraction of Mother turns with bodily mirror visible (rest are book_only)')
    parser.add_argument('--accompany-minutes', type=float, default=0.0,
                        help='Optional natural day-rhythm: minutes Mother stays in co-reading before stepping away (0=always present)')
    parser.add_argument('--solo-minutes', type=float, default=0.0,
                        help='Optional natural day-rhythm: minutes of solo book-navigation reading when Mother steps away')
    parser.add_argument('--book-floor-default', action='store_true',
                        help='Optional Policy B: route unaddressed speech on Book Floor to book navigation even while Mother is present')
    parser.add_argument('--no-gaze-pointer', action='store_true',
                        help='Disable biological O(1) GazeObjectPointer (fall back to host presence/floor routing)')
    parser.add_argument('--enable-other-world', action='store_true',
                        help='Opt-in: enable persistent per-object stateful response predictor inside GazeObjectPointer (default OFF)')
    parser.add_argument('--context-baseline', action='store_true',
                        help='Enable strictly pre-decision context-conditioned TD baseline b(H_t) for main policy credit')
    parser.add_argument('--no-question-chain-v2', action='store_true',
                        help='Disable Option-1 question_evidence_chain upgrade (legacy shared_unknown behavior)')
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument('--event-world-v21', action='store_true', default=True,
                          help='Use the event-driven Umwelt (default)')
    protocol.add_argument('--legacy-world', action='store_false', dest='event_world_v21',
                          help='Replay the historical synchronous Umwelt protocol')
    parser.add_argument('--optimizer-policy', type=str, default='inherit',
                        choices=['inherit', 'budgeted', 'cgb_cpd'],
                        help='Optimizer plasticity execution policy (inherit, budgeted, or cgb_cpd schema 3)')
    parser.add_argument('--encoder-subspace-metric', action='store_true',
                        help='Enable support-restricted closed-form encoder subspace proximal & anchor projection')
    parser.add_argument('--no-encoder-subspace-metric', action='store_true',
                        help='Disable automatic encoder subspace metric when running cgb_cpd')
    parser.add_argument('--encoder-drift-budget', type=float, default=1e-4,
                        help='Trust-region encoder drift budget epsilon when encoder subspace metric is enabled')
    parser.add_argument('--care-plan', type=str, default=None,
                        help='Optional explicit user parenting plan overriding adaptive stage plans')
    parser.add_argument('--context-tokens', type=int, default=65536,
                        choices=[8192, 32768, 65536, 131072, 262144, 524288],
                        help='DSH Mother context window budget (default 65536 -> ~52K real trigger, retain 6144; most economical against cache-hit cost)')
    parser.add_argument('--fresh-mother-session', action='store_true',
                        help='Start a fresh Mother session at --context-tokens & --mother-policy instead of inheriting a legacy 8K session ref')
    parser.add_argument('--mother-policy', type=str, default='umwelt_mother_v1',
                        choices=['umwelt_mother_v1', 'umwelt_mother_v2', 'umwelt_mother_v2_en',
                                 'umwelt_mother_v3', 'umwelt_mother_v3_en', 'responsive_v3'],
                        help='Mother constitutional system persona for fresh sessions (umwelt_mother_v3 / umwelt_mother_v3_en enable PEER/CROWD & variation-set teaching)')
    parser.add_argument('--reflect-every-turns', type=int, default=24,
                        help='Trigger periodic Five-Element Mother Agent reflection & plan review every N Mother turns (0=off)')
    parser.add_argument('--mother-notes', type=Path, default=PROJECT / 'data/harness/mother_notes.md',
                        help='Markdown growth diary where Mother appends periodic MengLi-model reflections')
    parser.add_argument('--mother-reply-tokens', type=int, default=None,
                        help='Optional output budget per Mother generation (V3 defaults to 4096)')
    parser.add_argument('--inbox-file', type=Path, default=None,
                        help='Optional append-only JSONL inbox for live parent/guest messages during the run')
    parser.add_argument('--chinese-corpus', type=Path, default=None,
                        help='Optional UTF-8 Chinese natural-text storybook file interleaved on calm reading')
    parser.add_argument('--separate-bookmarks', action=argparse.BooleanOptionalAction, default=None,
                        help='Give each reader a private place in the same book and let Mother initiate on reunion')
    parser.add_argument('--english-corpus', type=Path, default=None,
                        help='Optional clean English prose/story .bin sidecar replacing noisy FineWeb book chunks')
    parser.add_argument('--chinese-mix-ratio', type=float, default=0.35,
                        help='Fraction of calm reading pieces drawn from --chinese-corpus when provided')
    parser.add_argument('--chinese-val-file', type=Path, default=None,
                        help='Optional held-out Chinese validation.bin for tracking 8192B Chinese NLL flux')
    parser.add_argument('--dialogue-demo-corpus', type=Path, default=None,
                        help='Optional JSONL multi-role observational dialogue & tool-demo corpus (source headers masked)')
    parser.add_argument('--dialogue-demo-ratio', type=float, default=None,
                        help='Fraction of calm pieces drawn from --dialogue-demo-corpus when provided')

    # Champion H-Net + ALIF + PSB + RLP defaults.
    parser.add_argument('--piece-bytes', type=int, default=1600)
    parser.add_argument('--isolate-discovered-relations', action=argparse.BooleanOptionalAction, default=None,
                        help='Exclude legacy discovered residuals from both training and action readout')
    parser.add_argument('--shared-contact', choices=('off', 'learn', 'act'),
                        help='Use the shared body to learn addressed outcomes, optionally also for action previews')
    parser.add_argument('--peer-expression-scaffolds', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable separate expression updates drawn from observational dialogue')
    parser.add_argument('--expression-demonstrations', type=Path,
                        help='Optional JSONL expressions tied to events already heard by this individual')
    parser.add_argument('--training-chunk-bytes', type=int, default=480,
                        help='Maximum byte positions per training graph, independent of the membrane read')
    parser.add_argument('--expression-feedback', action=argparse.BooleanOptionalAction, default=None,
                        help='Learn emitted byte structure from its actually read replies')
    parser.add_argument('--gpu-act-mb', type=int, default=768,
                        help='Tiered GPU activation budget in MiB (768 MiB leaves safe WDDM/commit headroom on 4 GiB GPUs)')
    parser.add_argument('--calm-lr-scale', type=float, default=-1.0)
    parser.add_argument('--extra-hippocampal-steps', type=int, default=-1)
    parser.add_argument('--hnet-target-ratio', type=float, default=4.0)
    parser.add_argument('--hnet-ratio-weight', type=float, default=0.25)
    parser.add_argument('--skip-final-eval', action='store_true')
    parser.add_argument('--bind-dashboard', action='store_true',
                        help='Bind this live run to the MengLi HTML terminal (data/harness/workbench/training-observer.json)')
    parser.add_argument('--save-on-mother-turn', action='store_true',
                        help='Also publish checkpoint + life_card after each Mother/Parent turn so the HTML terminal updates live')
    parser.add_argument('--english-v21', action='store_true',
                        help='Use English prose and observed dialogue with the v21 English caregiver')
    parser.add_argument('--growth-world', action='store_true',
                        help='Enter the adaptive shared home, or continue its saved state')
    parser.add_argument('--calculator', action=argparse.BooleanOptionalAction, default=None,
                        help='Mount a local exact calculator as a regular world object')
    parser.add_argument('--report-plasticity-groups', action='store_true',
                        help='Include per-group optimizer telemetry (does not affect learning)')
    args = parser.parse_args()
    if args.training_chunk_bytes != 0 and args.training_chunk_bytes < 2:
        parser.error('--training-chunk-bytes must be at least 2, or 0 for an unsplit graph')
    if args.growth_world:
        args.english_v21 = True
    if args.english_v21:
        if not args.event_world_v21:
            parser.error('--english-v21 uses the event-driven Umwelt')
        if args.chinese_corpus or args.no_gaze_pointer:
            parser.error('--english-v21 requires English sources and the v21 gaze pointer')
        args.english_corpus = args.english_corpus or PROJECT/'data/cgb_english_clean_prose_20261125/train.bin'
        args.dialogue_demo_corpus = args.dialogue_demo_corpus or PROJECT/'data/cgb_english_dialogue_20261128/dialogues.jsonl'
        if args.mother_policy == 'umwelt_mother_v1':
            args.mother_policy = 'umwelt_mother_v2_en'
        args.event_world_v21 = True
    if args.mother_reply_tokens is not None and args.mother_reply_tokens <= 0:
        parser.error('--mother-reply-tokens must be positive')
    if args.mother_request_budget is not None and (
        args.mother_request_budget < 0 or not args.event_world_v21 or args.no_mother
    ):
        parser.error('--mother-request-budget requires a nonnegative count and an enabled event-world Mother')

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    spool_dir = (args.temp_root or work).resolve() / 'spool'
    os.environ['CGB_CHECKPOINT_SPOOL'] = str(spool_dir)
    spool_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    temp_dir = Path(tempfile.mkdtemp(prefix='run_tmp-', dir=args.temp_root or work))
    source = args.source.resolve()
    print(f'[UNIFIED] Loading champion source {source.name}...', flush=True)
    revision_schema = args.shared_revision_learning_schema
    if revision_schema is None and args.shared_revision_learning:
        revision_schema = 7
    loaded = load_strict_engine(source, work, temp_dir=temp_dir, warm_runtime=True,
                                revision_schema=revision_schema)
    source_sha = loaded.source_sha
    engine, config = loaded.engine, loaded.config
    if args.gdn_association:
        from scripts.ib_local.gdn_process import publish
        gain = {'bind': None, 'equivalent': 1.0, 'probe': 0.75}[args.gdn_association]
        version = publish(engine, config, gain=gain, equivalent=args.gdn_association == 'equivalent')
        print(f'[UNIFIED] Terminal GDN uses association version {version}', flush=True)
    engine.training_chunk_bytes = args.training_chunk_bytes
    requested_feedback = args.expression_feedback
    if requested_feedback is None:
        requested_feedback = config.get('unified_world_port', {}).get('expression_feedback', False)
    engine.learn_expression_feedback = bool(args.event_world_v21 and requested_feedback)
    from scripts.ib_local import boundary_intervention, shared_contact
    if (args.boundary_intervention or args.shared_boundary_intervention
            or args.recipient_boundary_intervention or boundary_intervention.enabled(engine)):
        if not args.event_world_v21:
            parser.error('boundary intervention requires the v21 event world')
        boundary_intervention.configure(engine, config, adopt=args.boundary_intervention,
                                        share=args.shared_boundary_intervention,
                                        recipients=args.recipient_boundary_intervention)
    cycle = int(loaded.cycle)
    prior_world = config.get('unified_world_port', {})
    engine.enable_peer_scaffolds = (args.peer_expression_scaffolds if args.peer_expression_scaffolds is not None
                                    else bool(prior_world.get('peer_expression_scaffolds', False)))
    engine.shared_contact_mode = args.shared_contact or prior_world.get('shared_contact', 'off')
    if engine.shared_contact_mode == 'off':
        engine.shared_contact_mode = None
    if engine.shared_contact_mode and not args.event_world_v21:
        parser.error('--shared-contact requires the v21 event world')
    if args.expression_demonstrations is not None and not engine.shared_contact_mode:
        parser.error('--expression-demonstrations requires --shared-contact learn or act')
    isolate_relations = args.isolate_discovered_relations
    if isolate_relations is None:
        isolate_relations = prior_world.get('isolate_discovered_relations', bool(engine.shared_contact_mode))
    engine._isolate_discovered_relations = engine.model._isolate_discovered_relations = isolate_relations
    if args.native_process_state:
        from scripts.ib_local.past_present_coevolution import adopt_native_state
        migration = adopt_native_state(engine, config)
        if migration is not None:
            print(f'[UNIFIED] Adopted native process state: {migration}', flush=True)
    restored_ledger = prior_world.get('event_horizon_ledger')
    if engine.shared_contact_mode and isinstance(restored_ledger, dict):
        engine.event_horizon_ledger = json.loads(json.dumps(restored_ledger))
    if args.calculator is None:
        args.calculator = bool(prior_world.get('calculator', False))
    if args.calculator and not args.event_world_v21:
        parser.error('--calculator requires the event-driven Umwelt')
    if not args.english_v21:
        for field in ('english_corpus', 'chinese_corpus', 'dialogue_demo_corpus'):
            if getattr(args, field) is None and prior_world.get(field):
                setattr(args, field, Path(prior_world[field]))

    if args.separate_bookmarks is None:
        args.separate_bookmarks = bool(prior_world.get('separate_bookmarks', False))
    if not args.event_world_v21 and prior_world.get('event_world_v21'):
        parser.error('an event-driven checkpoint must resume with the event-driven Umwelt')
    if args.event_world_v21 and args.no_gaze_pointer:
        parser.error('--no-gaze-pointer requires --legacy-world')
    if args.separate_bookmarks:
        if not args.event_world_v21:
            parser.error('--separate-bookmarks uses the event-driven Umwelt')
        if args.english_corpus is None:
            parser.error('--separate-bookmarks requires --english-corpus or --english-v21')
        args.event_world_v21 = True

    from scripts.ib_local import alif_executive as alif
    from scripts.ib_local import gaze_pointer as gaze_mod
    from scripts.ib_local import hnet_chunking as hnet_mod
    from scripts.ib_local import learnable_alif_rhythm as lar
    from scripts.ib_local import phase_space_boltzmann as psb
    from scripts.ib_local import root_latent_planning as rlp
    from scripts.ib_local.mengli_harness.family_provider import FamilyCaregiver
    from scripts.ib_local.mengli_harness.mengli_world_client import (
        DEFAULT_MOTHER_SPEECH_TOKENS, MOTHER_SPEECH_POLICIES,
        DEFAULT_SETTINGS, SETTINGS_32K, SETTINGS_64K, SETTINGS_128K, SETTINGS_256K, SETTINGS_512K,
        DshMother, branch_for_output,
    )
    from scripts.ib_local.mother_checkpoint import save as save_ckpt
    from scripts.ib_local.unified_world_port import UnifiedWorldPort
    from scripts.native_policy_activation_storage import activation_storage, policy_storage

    calm_lr_scale = math.sqrt(args.piece_bytes / 640.0) if args.calm_lr_scale < 0 else float(args.calm_lr_scale)
    extra_h_steps = max(0, int(round(args.piece_bytes / 640.0)) - 1) if args.extra_hippocampal_steps < 0 else int(args.extra_hippocampal_steps)

    alif.configure(
        engine, config,
        piece_bytes=args.piece_bytes,
        calm_lr_scale=calm_lr_scale,
        extra_hippocampal_steps=extra_h_steps,
    )
    lar.configure(engine, config)
    psb.configure(engine, config, initialize=not psb.enabled(engine))
    rlp.configure(engine, config)
    hnet_mod.configure(
        engine, config,
        enc_layers=4, dec_layers=4,
        target_ratio=args.hnet_target_ratio,
        ratio_loss_weight=args.hnet_ratio_weight,
    )
    if not args.no_gaze_pointer:
        gaze_mod.configure(engine, config, enable_other_world=bool(args.enable_other_world))
    if not args.no_question_chain_v2 and hasattr(engine, 'shared_unknown_schema'):
        from scripts.ib_local import question_evidence_chain as qchain_mod
        qchain_mod.configure(engine, config)
    if args.optimizer_policy != 'inherit':
        from scripts.ib_local import optimizer_policy as opt_pol
        opt_pol.configure(engine, config, args.optimizer_policy, cycle)
    use_esm = bool(args.encoder_subspace_metric or (args.optimizer_policy == 'cgb_cpd' and not args.no_encoder_subspace_metric))
    esm_mod = None
    if use_esm:
        from scripts.ib_local import encoder_subspace_metric as esm_mod
        esm_mod.configure(engine, config, drift_budget=float(args.encoder_drift_budget), post_step=True)
    from scripts.ib_local import plasticity_contract as p_contract
    p_contract.ensure_state(engine, config)
    seeded_anchors = (
        len(engine.encoder_subspace_metric_state.get('anchors', []))
        if hasattr(engine, 'encoder_subspace_metric_state') else 0
    )
    opt_kind = str((config.get('optimizer_plasticity') or {}).get('kind', 'budgeted'))
    gb_mode = str(engine.plasticity_contract_state.get('group_budget_mode', 'observe'))
    git_head = _git_head_sha()
    print(f'[UNIFIED] ESM anchors seeded={seeded_anchors} | plasticity_group_budget_mode={gb_mode} | optimizer={opt_kind}', flush=True)
    if args.context_baseline:
        engine.context_baseline_schema = 1
        if not isinstance(getattr(engine, 'context_baselines', None), dict):
            engine.context_baselines = {}
    elif not hasattr(engine, 'context_baseline_schema'):
        engine.context_baseline_schema = 0
        if not isinstance(getattr(engine, 'context_baselines', None), dict):
            engine.context_baselines = {}

    base_world = engine.world
    retained = getattr(base_world, 'retained', None) or {}
    saved_event_world = (retained.get('mother_unified_port') or {}).get('event_world_v21') or {}
    leaving_growth = saved_event_world.get('growth_world') is not None and not args.growth_world
    if (not args.event_world_v21
            and (retained.get('mother_unified_port') or {}).get('event_world_v21') is not None):
        parser.error('an event-driven checkpoint must resume with the event-driven Umwelt')
    saved_dsh_settings = ((retained.get('mother_provider_state') or {}).get('dsh_harness') or {}).get('settings')
    settings_map = {
        8192: DEFAULT_SETTINGS,
        32768: SETTINGS_32K,
        65536: SETTINGS_64K,
        131072: SETTINGS_128K,
        262144: SETTINGS_256K,
        524288: SETTINGS_512K,
    }
    chosen_settings = dict(settings_map[int(args.context_tokens)])
    saved_dsh_policy = (retained.get('mother_provider_state') or {}).get('policy')
    chosen_policy = args.mother_policy
    # If resuming an older session without --fresh-mother-session, preserve its model/temp/max_tokens/policy
    # while permitting a clean upward OR downward --context-tokens profile resize (e.g. 512K -> 64K for cost).
    if not args.fresh_mother_session and isinstance(saved_dsh_settings, dict):
        if int(args.context_tokens) == int(saved_dsh_settings.get('context_tokens', 0)):
            chosen_settings = dict(saved_dsh_settings)
        else:
            resized = dict(settings_map[int(args.context_tokens)])
            for k in ('model', 'temperature', 'max_tokens'):
                if k in saved_dsh_settings:
                    resized[k] = saved_dsh_settings[k]
            chosen_settings = resized
        if isinstance(saved_dsh_policy, str) and saved_dsh_policy:
            chosen_policy = saved_dsh_policy
    else:
        # An edition's output limit is a caregiver policy, not a context-window profile.
        chosen_settings.pop('max_tokens', None)
    if args.mother_reply_tokens is not None:
        chosen_settings['max_tokens'] = args.mother_reply_tokens
    elif chosen_policy in MOTHER_SPEECH_POLICIES:
        chosen_settings['max_tokens'] = max(chosen_settings.get('max_tokens', 0), DEFAULT_MOTHER_SPEECH_TOKENS)

    caregiver = None
    branch_id = args.branch_id or branch_for_output(work / 'body')
    if not args.no_mother:
        dsh = DshMother(
            endpoint_url=args.mother_harness_url,
            branch_id=branch_id,
            policy=chosen_policy,
            settings=chosen_settings,
            max_retries=3,
            provenance=dict(
                source_checkpoint=str(source),
                source_sha256=source_sha,
                source_cycle=int(cycle),
                mode='mengli_umwelt_v2',
                context_tokens=int(chosen_settings['context_tokens']),
            ),
        )
        caregiver = FamilyCaregiver(dsh)

    port = UnifiedWorldPort(
        base_world,
        caregiver=caregiver,
        mother_cooldown=args.mother_cooldown,
        mother_max_gap=args.mother_max_gap,
        mirror_ratio=args.mirror_ratio,
        auto_commit=False,
        inbox_path=args.inbox_file,
        sidecar_corpus=args.chinese_corpus,
        sidecar_mix_ratio=(args.chinese_mix_ratio if args.chinese_corpus is not None else 0.0),
        english_corpus=args.english_corpus,
        separate_bookmarks=args.separate_bookmarks,
        dialogue_demo_corpus=args.dialogue_demo_corpus,
        dialogue_demo_ratio=(0.12 if args.dialogue_demo_ratio is None else args.dialogue_demo_ratio),
        user_plan_text=args.care_plan,
        respond_on_child_speech=(not args.book_floor_default),
    )
    restored_prior = _restore_unified_state_if_present(
        port, base_world, skip_dsh_session=args.fresh_mother_session or leaving_growth,
        resume_growth_world=args.growth_world,
    )
    if args.care_plan is not None:
        port.set_user_plan(args.care_plan)
    if port.dialogue_demo is not None and args.dialogue_demo_ratio is not None:
        port.dialogue_demo_ratio = args.dialogue_demo_ratio
    port.books.reconcile_legacy_edition(prior_world.get('english_corpus'), retained.get('mother_unified_port') or {})
    if args.no_mother and port.mother_present:
        port.leave_scene('mother')
    engine.plasticity_contract_state['report_groups'] = args.report_plasticity_groups
    port.attach_engine(engine)
    if args.repair_observation_log is not None:
        from scripts.ib_local.event_observation import repair_observation_history
        correction = repair_observation_history(port, args.repair_observation_log)
        (work / "observation_correction.json").write_text(json.dumps(correction, ensure_ascii=False, indent=2), encoding="utf-8")
    event_adapter = None
    if args.event_world_v21:
        # The inherited base corpus is also readable when no sidecar is mounted.
        port.ambient_book_in_calm = bool(prior_world.get(
            'ambient_book_in_calm', not prior_world.get('event_world_v21')))
        event_adapter = port.attach_event_world_v21()
        event_adapter.stream_mother = not args.no_mother and chosen_policy in MOTHER_SPEECH_POLICIES
        if args.mother_request_budget is not None:
            event_adapter.api_budget_calls = (
                event_adapter.api_calls_used + args.mother_request_budget if args.mother_request_budget else 0
            )
            event_adapter.budget_exhausted = False
        event_adapter.bind_outbox_journal(work / "event_outbox.jsonl")
        if event_adapter.store.clocks.mode != 'live':
            event_adapter.store.clocks.mode = 'live'
            event_adapter._last_monotonic = time.monotonic()
        edition = port.english_sidecar
        former = (retained.get('mother_unified_port') or {}).get('book_streams', {}).get('english', {})
        if edition is not None and edition.sections and former.get('sha256') != edition.sha256:
            event_adapter.adopt_reading_edition(edition.sha256)
    engine.world = port
    if args.growth_world and (event_adapter is None or port.separate_bookmarks):
        parser.error('the growth world uses the v21 shared reading port')
    entering_growth = args.growth_world and event_adapter.growth is None
    if entering_growth:
        event_adapter.enter_growth_world()
    if entering_growth or leaving_growth:
        from scripts.ib_local.event_world_runtime import carry_expressions
        from scripts.ib_local.event_participation import event_participation
        # Moving rooms ends the previous room's pending effects without paying
        # them from the new world, while retaining all learned body parameters.
        carry_expressions(engine, [])
        participation = event_participation(engine)
        participation.update(phase='receive', last_consumed=(), calm_decisions=[])
        gp = getattr(engine.model, 'gaze_pointer', None)
        if gp is not None:
            for entry in gp._pending_ledger.values():
                gp._close_return_trace(entry)
                entry['return_closed'] = True
        engine.prev = None
        vars(engine).pop('boundary_intervention_pending', None)
        vars(engine).pop('boundary_intervention_observed', None)
    if args.calculator:
        port.register_tool('calculator', calculate,
                           description='A calculator is here. Give it an expression like 8 + 5 to get the result.')
        if not any(event.producer_id == 'tool:calculator' and event_adapter.store.in_current_scene(event)
                   for event in event_adapter.store.events.values()):
            event_adapter.commit_external_message(
                producer_id='tool:calculator', text='I am a calculator. Tell me something like 8 + 5.',
            )
    config['mother_mode'] = 'real'
    if not args.no_mother:
        config['mother_context_harness'] = dict(
            schema=2,
            kind='dsh',
            branch_id=branch_id,
            endpoint_url=args.mother_harness_url,
            settings=dict(caregiver.automatic.settings),
        )
        config['mother_policy'] = caregiver.automatic.policy
    from scripts.ib_local.body_mirror import MIRROR_VERSION
    config['unified_world_port'] = dict(
        schema=1,
        branch_id=branch_id,
        mirror_version=MIRROR_VERSION,
        mother_enabled=(not args.no_mother),
        separate_bookmarks=args.separate_bookmarks,
        mother_harness_url=(None if args.no_mother else args.mother_harness_url),
        mother_cooldown=int(args.mother_cooldown),
        mother_max_gap=int(args.mother_max_gap),
        reflect_every_turns=int(args.reflect_every_turns),
        stream_mother=bool(event_adapter and event_adapter.stream_mother),
        mother_request_budget=args.mother_request_budget,
        mirror_ratio=float(args.mirror_ratio),
        english_corpus=(None if args.english_corpus is None else str(args.english_corpus.resolve())),
        chinese_corpus=(None if args.chinese_corpus is None else str(args.chinese_corpus.resolve())),
        chinese_val_file=(None if args.chinese_val_file is None else str(args.chinese_val_file.resolve())),
        chinese_mix_ratio=float(port.sidecar_mix_ratio),
        dialogue_demo_corpus=(None if args.dialogue_demo_corpus is None else str(args.dialogue_demo_corpus.resolve())),
        dialogue_demo_ratio=float(port.dialogue_demo_ratio),
        context_baseline_schema=int(getattr(engine, 'context_baseline_schema', 0)),
        question_chain_v2=bool(not args.no_question_chain_v2 and getattr(engine, 'question_chain_schema', 0) >= 1),
        optimizer_policy_kind=opt_kind,
        encoder_subspace_metric=bool(use_esm),
        encoder_subspace_metric_anchors=int(seeded_anchors),
        plasticity_group_budget_mode=gb_mode,
        mother_notes=str(args.mother_notes.resolve()),
        git_head=git_head,
        restored_prior_port_state=restored_prior,
        event_world_v21=bool(args.event_world_v21),
        ambient_book_in_calm=bool(getattr(port, 'ambient_book_in_calm', False)),
        growth_world=bool(event_adapter is not None and event_adapter.growth is not None),
        calculator=bool(args.calculator),
        training_chunk_bytes=engine.training_chunk_bytes,
        expression_feedback=engine.learn_expression_feedback,
        shared_contact=engine.shared_contact_mode or 'off',
        peer_expression_scaffolds=engine.enable_peer_scaffolds,
        isolate_discovered_relations=isolate_relations,
    )

    # Activation storage hooks identical to champion runner (bounded GPU & host commit for 4 GiB Windows WDDM).
    activation_options = dict(
        mode='tiered',
        gpu_budget_bytes=int(args.gpu_act_mb) * 1024 * 1024,
        host_budget_bytes=512 * 1024 * 1024,
    )
    if getattr(engine, 'native_replay_batch_size', 0) > 4:
        engine.native_replay_batch_size = 4
    world_act_dir = temp_dir / 'world'
    policy_act_dir = temp_dir / 'policy'
    if engine.shared_contact_mode:
        def contact_storage():
            return activation_storage(engine.params, temp_dir / 'shared_contact', **activation_options)
    original_policy = engine._policy_grad
    had_policy_attr = '_policy_grad' in vars(engine)
    original_objective = engine.model.objective
    had_obj_attr = 'objective' in vars(engine.model)
    hooks = [None]

    def wrapped_policy(*a, **kw):
        with policy_storage(engine.params, policy_act_dir, **activation_options):
            return original_policy(*a, **kw)

    def wrapped_objective(*a, **kw):
        if hooks[0] is not None:
            with hooks[0]():
                return original_objective(*a, **kw)
        return original_objective(*a, **kw)

    engine._policy_grad = wrapped_policy
    engine.model.objective = wrapped_objective

    start_cycle = int(cycle)
    start_ext_bytes = int(engine.alif_executive_state['total_external_bytes'])
    start_spikes = int(engine.alif_executive_state['executive_spikes'])
    start_calms = int(engine.alif_executive_state['calm_pieces'])
    start_mother_turns = int(port.mother_turns)
    recent_self_nlls: list[float] = []
    recent_self_cons_gs: list[float] = []
    recent_mother_nlls: list[float] = []

    flux_probe_count = 0

    def _run_flux_probe(life_s: float, *, force_paired: bool = False) -> dict:
        nonlocal flux_probe_count
        from scripts.ib_local.wood_policy_measurement import segments, score
        from scripts.ib_local.life_evaluation import evaluate_facts as eval_facts
        probe_idx = flux_probe_count
        flux_probe_count += 1
        hnet = getattr(engine.model.body, 'hnet_chunker', None)
        saved_hnet = None
        if hnet is not None:
            saved_hnet = (
                int(hnet.calls), float(hnet.last_boundary_rate),
                float(hnet.last_compression_ratio), float(hnet.last_ratio_loss),
                float(hnet.mean_boundary_rate_ema), bool(hnet.calibrated),
            )
        fresh_segs = segments(FRESH_TEXT_SPEC)
        classic_segs = segments(CLASSIC_TEXT_SPEC)
        cn_res = None
        cn_segs = None
        if args.chinese_val_file is not None and args.chinese_val_file.exists():
            cn_path = args.chinese_val_file.resolve()
            cn_size = cn_path.stat().st_size
            step = max(2048, (cn_size - 2049) // 4)
            cn_spec = dict(
                path=str(cn_path),
                sha256=sha256_file(cn_path),
                starts=[0, step, 2 * step, 3 * step],
                bytes_per_segment=2048,
                total_scored_bytes=8192,
            )
            cn_segs = segments(cn_spec)
        facts_payload = _load_or_lock_eval_facts(engine, work)
        paired_chunk_bytes = int(args.eval_paired_chunk_bytes)
        run_paired = (
            paired_chunk_bytes > 0
            and paired_chunk_bytes != 128
            and (force_paired or probe_idx == 0 or (probe_idx % max(1, int(args.eval_paired_every)) == 0))
        )
        paired_fresh = None
        paired_classic = None
        paired_cn = None
        try:
            with torch.no_grad():
                fresh_res = score(engine, fresh_segs, chunk_size=128)
                classic_res = score(engine, classic_segs, chunk_size=128)
                if cn_segs is not None:
                    cn_res = score(engine, cn_segs, chunk_size=128)
                if run_paired:
                    paired_fresh = score(engine, fresh_segs, chunk_size=paired_chunk_bytes)
                    paired_classic = score(engine, classic_segs, chunk_size=paired_chunk_bytes)
                    if cn_segs is not None:
                        paired_cn = score(engine, cn_segs, chunk_size=paired_chunk_bytes)
                facts_res = eval_facts(engine, facts_payload)
        finally:
            del facts_payload
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
        if hnet is not None and saved_hnet is not None:
            hnet.calls.fill_(saved_hnet[0])
            hnet.last_boundary_rate.fill_(saved_hnet[1])
            hnet.last_compression_ratio.fill_(saved_hnet[2])
            hnet.last_ratio_loss.fill_(saved_hnet[3])
            hnet.mean_boundary_rate_ema.fill_(saved_hnet[4])
            hnet.calibrated.fill_(saved_hnet[5])
        comb = 0.5 * (fresh_res['mean_nll'] + classic_res['mean_nll'])
        paired_info = None
        if paired_fresh is not None and paired_classic is not None:
            p_comb = 0.5 * (paired_fresh['mean_nll'] + paired_classic['mean_nll'])
            paired_info = dict(
                chunk_bytes=int(paired_fresh.get('chunk_size', paired_chunk_bytes)),
                combined_16384_nll=float(p_comb),
                fresh_8192_nll=float(paired_fresh['mean_nll']),
                classic_8192_nll=float(paired_classic['mean_nll']),
                chinese_8192_nll=(None if paired_cn is None else float(paired_cn['mean_nll'])),
                delta_en_vs_128=float(p_comb - comb),
                delta_cn_vs_128=(
                    None if (paired_cn is None or cn_res is None)
                    else float(paired_cn['mean_nll'] - cn_res['mean_nll'])
                ),
            )
        pb_diag = psb.diagnostics(engine) if psb.enabled(engine) else None
        pt = dict(
            life_seconds=round(life_s, 2),
            run_external_bytes=int(engine.alif_executive_state['total_external_bytes']) - start_ext_bytes,
            cycle=int(cycle),
            chunk_bytes=128,
            combined_16384_nll=float(comb),
            fresh_8192_nll=float(fresh_res['mean_nll']),
            classic_8192_nll=float(classic_res['mean_nll']),
            chinese_8192_nll=(None if cn_res is None else float(cn_res['mean_nll'])),
            paired_chunk=paired_info,
            fresh_64_facts_score=float(facts_res['mean_score']),
            fresh_64_facts_mse=float(facts_res['mean_mse']),
            mother_turns=int(port.mother_turns),
            provider_hit_rate=port.telemetry_summary().get('provider_hit_rate'),
            phase_boltzmann=pb_diag,
        )
        gp_diag = gaze_mod.diagnostics(engine) if gaze_mod.enabled(engine) else None
        owm_ema = (gp_diag.get('other_world_model') if isinstance(gp_diag, dict) else None) or {}
        pt['other_world_model'] = owm_ema
        pt['recent_self_speech_nll'] = (round(float(np.mean(recent_self_nlls)), 4) if recent_self_nlls else None)
        pt['recent_self_cons_g'] = (round(float(np.mean(recent_self_cons_gs)), 5) if recent_self_cons_gs else None)
        pt['recent_mother_nll'] = (round(float(np.mean(recent_mother_nlls)), 4) if recent_mother_nlls else None)
        cn_str = '' if cn_res is None else f' cn_8KB={cn_res["mean_nll"]:.4f}'
        paired_str = ''
        if paired_info is not None:
            p_cn_str = (
                f' cn={paired_info["chinese_8192_nll"]:.4f}({paired_info["delta_cn_vs_128"]:+.4f})'
                if paired_info['chinese_8192_nll'] is not None else ''
            )
            paired_str = (
                f' | c{paired_info["chunk_bytes"]}: en={paired_info["combined_16384_nll"]:.4f}'
                f'({paired_info["delta_en_vs_128"]:+.4f}){p_cn_str}'
            )
        print(f'  [FLUX @ {life_s:6.1f}s | +{pt["run_external_bytes"]:6d}B | mother={port.mother_turns}] '
              f'16KB_NLL={comb:.6f}{cn_str} 64facts={pt["fresh_64_facts_score"]:.6f} '
              f'mse={pt["fresh_64_facts_mse"]:.4f} hit={pt["provider_hit_rate"]}{paired_str}', flush=True)
        m_owm = owm_ema.get('mother') or {}
        b_owm = owm_ema.get('book') or {}
        if pt['recent_self_speech_nll'] is not None or m_owm or b_owm:
            s_part = (
                f'self_nll={pt["recent_self_speech_nll"]} cons_g={pt["recent_self_cons_g"]}'
                if pt['recent_self_speech_nll'] is not None or pt['recent_self_cons_g'] is not None else 'self=n/a'
            )
            m_part = (
                f'mother(nll={pt["recent_mother_nll"]} pred_mse={m_owm.get("pred_mse")} '
                f'gain={m_owm.get("gain"):+.5f} gate={m_owm.get("gate_mean")} shift={m_owm.get("action_shift")})'
                if m_owm else f'mother(nll={pt["recent_mother_nll"]})'
            )
            b_part = (
                f'book(pred_mse={b_owm.get("pred_mse")} gain={b_owm.get("gain"):+.5f} gate={b_owm.get("gate_mean")})'
                if b_owm else 'book=n/a'
            )
            print(f'  [3-MODEL @ {life_s:6.1f}s] {s_part} | {m_part} | {b_part}', flush=True)
        # Immediately persist every FLUX validation point so early/cooperative stop never loses probe history.
        try:
            with (work / 'flux_trajectory.jsonl').open('a', encoding='utf-8') as ff:
                ff.write(json.dumps(pt, ensure_ascii=False) + '\n')
                ff.flush()
        except Exception:
            pass
        return pt

    flux_trajectory = []
    if args.eval_every_seconds > 0.0:
        flux_trajectory.append(_run_flux_probe(0.0))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    from scripts.ib_local.life_card import card_config_for, export_live, identity_for
    body_dir = work / 'body'
    body_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = body_dir / 'metrics.jsonl'
    guard_path = work / 'guard_status.json'
    life_card_path = None

    def _write_guard(status: str) -> None:
        if not args.bind_dashboard:
            return
        payload = dict(
            schema=1,
            status=status,
            pid=os.getpid(),
            child_pid=os.getpid(),
            updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        )
        tmp_g = guard_path.with_suffix('.tmp.json')
        tmp_g.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp_g, guard_path)

    def _safe_json_value(v):
        if v is None or isinstance(v, (bool, int, str)):
            return v
        if isinstance(v, float):
            return v if math.isfinite(v) else None
        if isinstance(v, np.generic):
            return _safe_json_value(v.item())
        if isinstance(v, np.ndarray):
            return v.tolist() if v.size <= 64 else None
        if torch.is_tensor(v):
            return v.detach().cpu().tolist() if v.numel() <= 64 else None
        if isinstance(v, dict):
            return {str(k): _safe_json_value(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_safe_json_value(val) for val in v]
        return str(v)

    def _publish_live_checkpoint(last_row: dict | None = None) -> str:
        # Temporarily unwrap local closures so torch.save never tries to pickle them.
        cur_policy = getattr(engine, '_policy_grad', None)
        cur_obj = getattr(engine.model, 'objective', None)
        restore_policy = (cur_policy is wrapped_policy)
        restore_obj = (cur_obj is wrapped_objective)
        if restore_policy:
            if had_policy_attr:
                engine._policy_grad = original_policy
            elif '_policy_grad' in vars(engine):
                delattr(engine, '_policy_grad')
        if restore_obj:
            if had_obj_attr:
                engine.model.objective = original_objective
            elif 'objective' in vars(engine.model):
                delattr(engine.model, 'objective')
        horizon_ledger = getattr(engine, 'event_horizon_ledger', None)
        if isinstance(horizon_ledger, dict):
            config['unified_world_port']['event_horizon_ledger'] = json.loads(json.dumps(horizon_ledger))
        try:
            ckpt_sha = save_ckpt(engine, body_dir, cycle, config)
        finally:
            if restore_policy:
                engine._policy_grad = wrapped_policy
            if restore_obj:
                engine.model.objective = wrapped_objective
        if args.bind_dashboard and life_card_path is not None:
            write_json(body_dir / 'config.json', _safe_json_value(config))
            export_live(
                engine,
                checkpoint=body_dir / 'last.pt.gz',
                config=config,
                cycle=cycle,
                row=last_row,
                output=life_card_path,
                branch_id=branch_id,
                committed_sha=ckpt_sha,
            )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ckpt_sha

    if args.bind_dashboard:
        ident = identity_for(config, source_sha)
        config['life_identity'] = ident
        lc_cfg = card_config_for(config, branch_id)
        config['life_card'] = lc_cfg
        life_card_path = Path(lc_cfg['path'])
        _write_guard('running')
        _publish_live_checkpoint(None)
        obs_path = PROJECT / 'data/harness/workbench/training-observer.json'
        obs_payload = dict(
            schema=1,
            run_id=branch_id,
            individual_id=ident['individual_id'],
            branch_id=branch_id,
            body=str(body_dir),
            life_card=str(life_card_path),
            guard_status=str(guard_path),
            segments=[str(body_dir)],
            storage_roots=list(dict.fromkeys([str(work)] +
                ([] if args.inbox_file is None else [str(args.inbox_file.resolve().parent)]))),
            inbox_file=(None if args.inbox_file is None else str(args.inbox_file.resolve())),
            start_cycle=int(start_cycle),
            target_cycle=None,
        )
        tmp_obs = obs_path.with_suffix('.tmp.json')
        tmp_obs.write_text(json.dumps(obs_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp_obs, obs_path)
        print(f'[UNIFIED] Bound live HTML dashboard -> {obs_path} (card={life_card_path.name})', flush=True)

    events_path = work / 'events.jsonl'
    stop_request_json = work / 'stop_request.json'
    stop_request_flag = work / 'STOP'
    stop_reason: list[str] = []

    def _on_stop_signal(signum, _frame):
        if not stop_reason:
            stop_reason.append(f'signal:{signum}')
            print(f'\n[UNIFIED] Cooperative stop requested ({stop_reason[0]}); finishing current cycle and saving...', flush=True)

    for _sig_name in ('SIGINT', 'SIGTERM'):
        _sig = getattr(signal, _sig_name, None)
        if _sig is not None:
            try:
                signal.signal(_sig, _on_stop_signal)
            except Exception:
                pass

    def _check_cooperative_stop() -> str | None:
        if stop_reason:
            return stop_reason[0]
        if stop_request_json.exists():
            try:
                req = json.loads(stop_request_json.read_text(encoding='utf-8'))
                r = str(req.get('reason') or 'stop_request.json')
            except Exception:
                r = 'stop_request.json'
            stop_reason.append(r)
            return r
        if stop_request_flag.exists():
            stop_reason.append('STOP_file')
            return 'STOP_file'
        return None

    dialogue_log = []
    expression_demonstrations = []
    if args.expression_demonstrations is not None:
        demonstrations = [json.loads(line) for line in args.expression_demonstrations.read_text(
            encoding='utf-8-sig').splitlines() if line.strip()]
        with shared_contact.activation_scope(contact_storage):
            expression_demonstrations = shared_contact.teach_expressions(engine, demonstrations)
    t_start = time.perf_counter()
    pause_seconds = 0.0
    next_eval_at = float(args.eval_every_seconds) if args.eval_every_seconds > 0.0 else float('inf')
    next_save_at = float(args.save_every_seconds) if args.save_every_seconds > 0.0 else float('inf')
    calm_times, exec_times = [], []
    last_exec_row = None

    def _life_elapsed() -> float:
        return (time.perf_counter() - t_start) - pause_seconds

    try:
        with events_path.open('w', encoding='utf8') as ev_f, metrics_path.open('a', encoding='utf8') as met_f:
            while _life_elapsed() < float(args.budget_seconds):
                if _check_cooperative_stop() is not None:
                    break
                if args.max_mother_turns > 0 and (port.mother_turns - start_mother_turns) >= args.max_mother_turns:
                    break

                if not args.no_mother:
                    elapsed = _life_elapsed()
                    for notice in port.advance_scene(elapsed, accompany_minutes=args.accompany_minutes,
                                                     solo_minutes=args.solo_minutes):
                        print(f'  [UMWELT @ {elapsed:6.1f}s | cyc={cycle}] {notice}', flush=True)
                    if args.max_mother_turns > 0 and port.mother_turns - start_mother_turns >= args.max_mother_turns:
                        break

                t_step = time.perf_counter()
                if not bool(engine.alif_executive_state['pending_spike']) and (
                    port.has_pending_interrupt()
                    or (not args.event_world_v21 and port.has_followup_opportunity())
                ):
                    engine.alif_executive_state['pending_spike'] = True
                    engine.alif_executive_state['external_interrupt'] = True
                is_spike = bool(engine.alif_executive_state['pending_spike'])
                if is_spike:
                    port.set_cycle_hint(cycle + 1)

                if getattr(engine,'pending_relation_read_spec',None) is not None:
                    from scripts.ib_local.relation_read_adoption import apply_requested
                    apply_requested(engine,config)
                hooks[0] = lambda: activation_storage(engine.params, world_act_dir, **activation_options)
                try:
                    if engine.shared_contact_mode:
                        with shared_contact.activation_scope(contact_storage):
                            sub_events, row = alif.step_body(engine)
                    else:
                        sub_events, row = alif.step_body(engine)
                finally:
                    hooks[0] = None
                step_dt = time.perf_counter() - t_step

                if row.get('kind') in ('event_wait', 'calm_wait_empty'):
                    # A transport poll is not a body cycle or training update.
                    # Yield wall time; keep provider polling and cooperative stop responsive.
                    time.sleep(min(0.25, max(0.0, float(args.budget_seconds) - _life_elapsed())))
                    cur_life = _life_elapsed()
                    if cur_life >= next_save_at and not (event_adapter and event_adapter.mother_speaking):
                        t_s0 = time.perf_counter()
                        _publish_live_checkpoint(last_exec_row)
                        pause_seconds += time.perf_counter() - t_s0
                        next_save_at += float(args.save_every_seconds)
                    continue

                commit_info = None
                if row.get('kind') == 'calm_sensory_piece':
                    calm_times.append(step_dt)
                else:
                    cycle += 1
                    exec_times.append(step_dt)
                    commit_info = port.commit_pending_turn(
                        metal_g=row.get('metal_g'),
                        evidence_available=row.get('evidence_available', True),
                    )
                    learning_trace = port.record_learning_trace(row, cycle=cycle)
                    # In v21, sending and hearing are separate. Review after a
                    # receive step, when actual exposure is available to the team.
                    reflection_boundary = (
                        learning_trace['situation']['activity'] == 'receive' if args.event_world_v21
                        else bool(commit_info and commit_info.get('committed') == 'mother')
                    )
                    if args.reflect_every_turns > 0 and reflection_boundary:
                        try:
                            refl = port.maybe_reflect_and_adapt(
                                reflect_every_turns=args.reflect_every_turns,
                                cycle=cycle,
                                recent_flux=(flux_trajectory[-1] if flux_trajectory else None),
                                notes_path=args.mother_notes,
                                work_dir=work,
                                elapsed_seconds=_life_elapsed(),
                                enable_agent_tools=True,
                                max_tool_rounds=3,
                            )
                            if refl is not None:
                                print(
                                    f'  [MOTHER REFLECTION #{refl["reflection_index"]} | cyc={cycle} | '
                                    f'plan_updated={refl["plan_updated"]} (v{refl["plan_version"]})]\n'
                                    f'    model: {refl["mengli_model"]}\n'
                                    f'    note : {refl["progress_note"]}',
                                    flush=True,
                                )
                        except Exception as refl_err:
                            print(f'  [MOTHER REFLECTION SKIPPED] {refl_err}', flush=True)
                    if isinstance(row.get('self_speech_nll'), (int, float)) and math.isfinite(float(row['self_speech_nll'])):
                        recent_self_nlls.append(float(row['self_speech_nll']))
                        del recent_self_nlls[:-64]
                    se_info = row.get('self_evolution')
                    if isinstance(se_info, dict) and isinstance(se_info.get('self_cons_g'), (int, float)) and int(se_info.get('self_cons_samples', 0)) > 0:
                        recent_self_cons_gs.append(float(se_info['self_cons_g']))
                        del recent_self_cons_gs[:-64]
                    if isinstance(row.get('mother_response_nll'), (int, float)) and float(row['mother_response_nll']) > 0:
                        recent_mother_nlls.append(float(row['mother_response_nll']))
                        del recent_mother_nlls[:-64]
                    metric_row = _safe_json_value(dict(
                        row,
                        gaze_credit=(commit_info.get('gaze') if isinstance(commit_info, dict) else None),
                        learning_trace=learning_trace,
                        phase_boltzmann=(psb.diagnostics(engine) if psb.enabled(engine) else None),
                        cycle=int(cycle),
                        elapsed_seconds=round(_life_elapsed(), 3),
                        spoke=bool(row.get('self_bytes', 0)),
                    ))
                    met_f.write(json.dumps(metric_row, ensure_ascii=False) + '\n')
                    met_f.flush()
                    last_exec_row = metric_row

                world_info = row.get('world') or {}
                channel = world_info.get('channel', 'unknown')
                if channel in ('dsh_mother', 'live_participant', 'tool') or bool(world_info.get('child_text')) or bool(world_info.get('mother_reply')):
                    t_sum = port.telemetry_summary()
                    hr = t_sum.get('provider_hit_rate')
                    hr_str = 'n/a' if hr is None else f'{100.0 * hr:.1f}%'
                    t_hit = world_info.get('caregiver_cache_hit_tokens')
                    t_miss = world_info.get('caregiver_cache_miss_tokens')
                    turn_hr = (
                        float(t_hit) / float(t_hit + t_miss)
                        if isinstance(t_hit, (int, float)) and isinstance(t_miss, (int, float)) and (t_hit + t_miss) > 0
                        else None
                    )
                    turn_hr_str = 'n/a' if turn_hr is None else f'{100.0 * turn_hr:.1f}%'
                    sample = dict(
                        cycle=int(cycle),
                        life_seconds=round(_life_elapsed(), 2),
                        channel=channel,
                        speaker=world_info.get('speaker'),
                        speaker_id=world_info.get('speaker_id'),
                        addressee_id=world_info.get('addressee_id'),
                        is_action_consequence=world_info.get('is_action_consequence'),
                        source_transitions=world_info.get('source_transitions'),
                        perspective_mode=world_info.get('perspective_mode'),
                        care_stage=world_info.get('care_stage'),
                        care_plan_version=world_info.get('care_plan_version'),
                        utterance_kind=world_info.get('utterance_kind'),
                        mirror_excerpt=world_info.get('mirror_excerpt'),
                        child_text=world_info.get('child_text'),
                        reply_text=world_info.get('mother_reply'),
                        metal_g=(None if row.get('metal_g') is None else float(row['metal_g'])),
                        cache_hit_tokens=t_hit,
                        cache_miss_tokens=t_miss,
                        turn_hit_rate=turn_hr,
                        provider_hit_rate=hr,
                        caregiver_source=world_info.get('caregiver_source'),
                        summary_version=t_sum.get('summary_version'),
                        stage_changed=(bool(commit_info.get('stage_changed')) if commit_info else False),
                    )
                    dialogue_log.append(sample)
                    print(
                        f'  [{channel} | cyc={cycle} | t={sample["life_seconds"]:5.1f}s | '
                        f'mode={sample["perspective_mode"] or "-"} | v={sample["care_plan_version"] or "-"} | '
                        f'src={sample["caregiver_source"] or "-"} | turn_hit={turn_hr_str} | cum_hit={hr_str} | '
                        f'comp={t_sum.get("summary_version")}]\n'
                        f'    stumble: {sample["mirror_excerpt"] or "-"}\n'
                        f'    mengli : {sample["child_text"] or "(silent)"}\n'
                        f'    reply  : {sample["reply_text"]}',
                        flush=True,
                    )

                rec = dict(
                    cycle=int(cycle),
                    life_seconds=round(_life_elapsed(), 3),
                    step_seconds=round(step_dt, 4),
                    kind=row.get('kind', 'executive_spike'),
                    external_bytes=int(row.get('external_bytes', 0)),
                    response_nll=float(row.get('response_nll', 0.0)),
                    metal_g=(None if row.get('metal_g') is None else float(row['metal_g'])),
                    channel=channel,
                    speaker_id=world_info.get('speaker_id'),
                    addressee_id=world_info.get('addressee_id'),
                    is_action_consequence=world_info.get('is_action_consequence'),
                    source_transitions=world_info.get('source_transitions'),
                    perspective_mode=world_info.get('perspective_mode'),
                    care_stage=world_info.get('care_stage'),
                    care_plan_version=world_info.get('care_plan_version'),
                    mother_bytes=int(world_info.get('mother_bytes', 0)),
                    sub_events=len(sub_events),
                )
                ev_f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                ev_f.flush()

                cur_life = _life_elapsed()
                if cur_life >= next_eval_at:
                    t_p0 = time.perf_counter()
                    flux_trajectory.append(_run_flux_probe(cur_life))
                    pause_seconds += time.perf_counter() - t_p0
                    next_eval_at += float(args.eval_every_seconds)

                should_save_now = (
                    (cur_life >= next_save_at)
                    or (args.bind_dashboard and channel in ('live_participant', 'reply_to_parent', 'call_parent'))
                    or (args.save_on_mother_turn and channel == 'dsh_mother')
                )
                if should_save_now and not (event_adapter and event_adapter.mother_speaking):
                    t_s0 = time.perf_counter()
                    _publish_live_checkpoint(last_exec_row)
                    pause_seconds += time.perf_counter() - t_s0
                    if cur_life >= next_save_at:
                        next_save_at += float(args.save_every_seconds)
                        print(f'  [SAVE @ {cur_life:6.1f}s | cyc={cycle}] saved periodic checkpoint.', flush=True)
        if event_adapter and event_adapter.mother_speaking:
            event_adapter.finish_mother_speech(interrupt=True)
    except BaseException:
        _write_guard('failed')
        raise
    finally:
        if had_policy_attr:
            engine._policy_grad = original_policy
        elif '_policy_grad' in vars(engine):
            delattr(engine, '_policy_grad')
        if had_obj_attr:
            engine.model.objective = original_objective
        elif 'objective' in vars(engine.model):
            delattr(engine.model, 'objective')

    life_seconds = _life_elapsed()
    peak_vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    t_save0 = time.perf_counter()
    try:
        ckpt_sha = _publish_live_checkpoint(last_exec_row)
    except BaseException:
        _write_guard('failed')
        raise
    stopped_early = bool(stop_reason)
    _write_guard('stopped' if stopped_early else 'completed')
    if stopped_early:
        write_json(work / 'stop_receipt.json', dict(
            status='stopped',
            reason=stop_reason[0],
            pid=os.getpid(),
            checkpoint_cycle=int(cycle),
            checkpoint_sha256=ckpt_sha,
            stop_time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        ))
        print(f'[UNIFIED] Cooperative stop saved complete checkpoint cyc={cycle} (sha={ckpt_sha[:12]}).', flush=True)
    save_seconds = time.perf_counter() - t_save0
    ckpt_path = body_dir / 'last.pt.gz'

    run_ext_bytes = int(engine.alif_executive_state['total_external_bytes']) - start_ext_bytes
    run_spikes = int(engine.alif_executive_state['executive_spikes']) - start_spikes
    run_calms = int(engine.alif_executive_state['calm_pieces']) - start_calms
    port_summary = port.telemetry_summary()
    alif_diag = alif.diagnostics(engine)
    hnet_diag = hnet_mod.diagnostics(engine)
    esm_diag_summary = None
    if esm_mod is not None and esm_mod.enabled(engine):
        raw_esm = esm_mod.diagnostics(engine) or {}
        esm_diag_summary = {k: v for k, v in raw_esm.items() if k != 'anchors'}
    p_st = getattr(engine, 'plasticity_contract_state', None)
    plasticity_diag = (
        dict(
            schema=p_st.get('schema'),
            group_budget_mode=p_st.get('group_budget_mode', 'observe'),
            settled_count=int(p_st.get('settled_count', 0)),
            group_budgets=p_contract.current_group_budgets(engine),
            last_settled_feedback=p_st.get('last_settled_feedback'),
        )
        if isinstance(p_st, dict) else None
    )
    # Free live body before independent restore eval.
    del engine, loaded, port
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_out = None
    restore_exact = None
    if not args.skip_final_eval:
        eval_out = evaluate_checkpoint(ckpt_path, work, chinese_val_file=args.chinese_val_file)
        alif_r = eval_out.get('alif_restored') or {}
        restore_exact = (
            int(eval_out['cycle']) == int(cycle)
            and int(alif_r.get('executive_spikes', -1)) == int(alif_diag['executive_spikes'])
            and int(alif_r.get('calm_pieces', -1)) == int(alif_diag['calm_pieces'])
            and int(alif_r.get('total_external_bytes', -1)) == int(alif_diag['total_external_bytes'])
        )

    full_wall_seconds = time.perf_counter() - whole_run_started
    report = dict(
        schema=1,
        source=dict(path=str(source), sha256=source_sha, cycle=start_cycle),
        output=dict(checkpoint=str(ckpt_path), sha256=ckpt_sha, cycle=int(cycle)),
        provenance=dict(
            git_head=git_head,
            source_sha256=source_sha,
            mother_notes=str(args.mother_notes.resolve()),
            esm_seeded_anchors=int(seeded_anchors),
            plasticity_group_budget_mode=gb_mode,
        ),
        config=config.get('unified_world_port'),
        encoder_subspace_metric=_safe_json_value(esm_diag_summary),
        expression_demonstrations=expression_demonstrations,
        plasticity_contract=_safe_json_value(plasticity_diag),
        timing=dict(
            full_wall_seconds=full_wall_seconds,
            full_wall_scope='entry_through_load_life_waits_saves_and_final_evaluation',
            life_seconds=round(life_seconds, 3),
            save_seconds=round(save_seconds, 3),
            peak_vram_gib=round(peak_vram_gib, 4),
            run_external_bytes=int(run_ext_bytes),
            bytes_per_second=round(run_ext_bytes / max(life_seconds, 1e-6), 2),
            run_calm_pieces=int(run_calms),
            run_executive_spikes=int(run_spikes),
            mean_calm_seconds=(round(float(np.mean(calm_times)), 4) if calm_times else None),
            mean_exec_seconds=(round(float(np.mean(exec_times)), 4) if exec_times else None),
        ),
        unified_port=port_summary,
        hnet=hnet_diag,
        flux_trajectory=flux_trajectory,
        dialogue_samples=dialogue_log[-32:],
        evaluation=eval_out,
        restore_exact=restore_exact,
    )
    write_json(args.report, report)
    shutil.rmtree(temp_dir, ignore_errors=True)

    print('\n=== UNIFIED MENGLI LIFE SUMMARY ===', flush=True)
    print(f'  life={life_seconds:.2f}s | +{run_ext_bytes}B ({report["timing"]["bytes_per_second"]:.2f} B/s) | '
          f'VRAM={peak_vram_gib:.3f} GiB', flush=True)
    print(f'  mother_turns={port_summary["mother_turns"]} '
          f'(mirror={port_summary["mirror_visible_turns"]}, book_only={port_summary["book_only_turns"]}) | '
          f'stage={port_summary["care_stage"]} (v{port_summary["care_plan_version"]}) | '
          f'hit_rate={port_summary["provider_hit_rate"]} | compactions={port_summary["summary_version"]}', flush=True)
    gp_sum = port_summary.get('gaze_pointer')
    if isinstance(gp_sum, dict):
        print(f'  gaze_pointer: params={gp_sum["param_count"]} | steps={gp_sum["step_count"]} | '
              f'entropy={gp_sum["mean_entropy"]} | counts={gp_sum["target_counts"]} | g_ema={gp_sum["target_g_ema"]}', flush=True)
    if eval_out is not None:
        print(f'  16KB_NLL={eval_out["combined_16384_mean_nll"]:.6f} | '
              f'64facts={eval_out["fresh_64_facts"]["mean_score"]:.6f} '
              f'(mse={eval_out["fresh_64_facts"]["mean_mse"]:.4f}) | restore_exact={restore_exact}', flush=True)
    print(f'  report={args.report}', flush=True)


if __name__ == '__main__':
    main()
