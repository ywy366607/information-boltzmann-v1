"""Assemble a saved body, its world, and its runtime settings."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.ib_local import gdn_fused
from scripts.ib_local.life_card import identity_for, branch_id_for, card_config_for, export_live, sha256_file
from scripts.ib_local.mother_checkpoint import save
from scripts.ib_local.causal_water_body import build
from scripts.ib_local.continuation_config import configure_checkpoint_options, configure_runtime, parameter_audit
from scripts.ib_local.continuation_migrations import (
    adopt_spectrum, apply_body_extensions, attach_persistent_archive, configure_event_scheduler,
    configure_relation_state, prepare_inherited_body,
)
from scripts.ib_local.continuation_world import prepare_world as prepare_world

ROOT = Path(__file__).resolve().parents[2]


def prepare_continuation(args, *, provider_factory=None, resume_output=False, publish_initial=True,
                         strict=False, revision_schema=None,
                         save_checkpoint=save, publish_card=export_live, root=ROOT):
    """Restore the complete existing individual once, without running a cycle.

    CLI callers retain the new-directory requirement. The persistent owner may
    resume its own latest output, never replace an unrelated existing branch.
    """
    resuming = args.output.exists()
    if (publish_initial and args.cycles < 1) or (resuming and not resume_output):
        raise ValueError('positive cycles and new output directory required')
    if resuming and args.checkpoint.resolve() != (args.output/'last.pt.gz').resolve():
        raise ValueError('existing output must resume its own latest checkpoint')
    args.output.mkdir(parents=True, exist_ok=resuming)
    torch.set_num_threads(1)
    fused = gdn_fused.enable()
    source_sha = sha256_file(args.checkpoint)
    metadata_path=args.checkpoint.parent/'last.metadata.json'
    metadata=json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else None
    use_metadata=(metadata is not None and metadata.get('schema')==1
                  and metadata.get('checkpoint_sha256')==source_sha)
    if use_metadata:
        config,world_state,start_cycle=metadata['config'],metadata['mother_world'],int(metadata['cycle'])
        saved=None
    else:
        from scripts.ib_local.compressed_checkpoint import checkpoint_stream
        with checkpoint_stream(args.checkpoint) as f:
            saved = torch.load(f, map_location='cpu', weights_only=False)
        config, world_state, start_cycle = saved['config'], saved['world'], int(saved['cycle'])
    config = copy.deepcopy(config)
    table_directory = configure_checkpoint_options(config, args, strict=strict)
    is_mother = 'mother_transcript' in world_state
    if is_mother and config.get('mother_mode') != args.mode:
        raise ValueError('cannot silently change an existing mother individual mode')
    if publish_initial and not use_metadata and (config.get('body_growth') is not None or config.get('native_body') is not None):
        cached=dict(schema=1,checkpoint_sha256=source_sha,cycle=start_cycle,
            config=saved['config'], mother_world={
                k: v.cpu().numpy() if torch.is_tensor(v) else v
                for k, v in world_state.items() if k.startswith('mother_')
            })
        temporary=metadata_path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(cached,ensure_ascii=False)+'\n',encoding='utf-8')
        temporary.replace(metadata_path)
    del world_state
    engine, _, _, source, restored_world = build(
        args.checkpoint, device=getattr(args, 'device', 'cuda'),
        table_storage=table_directory, allow_external_archive=config.get('causal_archive') is not None,
        return_world_state=True, checkpoint_state=saved, checkpoint_sha=source_sha,
    )
    del saved
    port_config = config.get('unified_world_port') or {}
    if 'isolate_discovered_relations' in port_config:
        isolated = bool(port_config['isolate_discovered_relations'])
        engine._isolate_discovered_relations = engine.model._isolate_discovered_relations = isolated
    # Always restore the authoritative world carried by the same full payload
    # as the body. The hash-bound metadata can deliberately omit optimizer
    # state and must never overwrite its complete nested fields.
    provider_state = {k:(v.cpu().numpy() if torch.is_tensor(v) else v)
                      for k,v in restored_world.items()}
    del restored_world
    prepare_inherited_body(engine, config, args, start_cycle)
    if args.shared_cache:
        args.shared_cache.parent.mkdir(parents=True, exist_ok=True)
    context = prepare_world(engine, config, args, provider_state, is_mother,
                            start_cycle, source_sha, fused, provider_factory)
    config['life_identity'] = identity_for(config, source_sha)
    life_branch = branch_id_for(config, args.output/'last.pt.gz')
    life_card = None
    if args.life_card is not None or config.get('life_card') or (context or {}).get('kind') == 'dsh':
        life_card = config['life_card'] = card_config_for(config, life_branch, args.life_card)
    attach_persistent_archive(engine, config, args)
    configure_relation_state(engine, config, args, start_cycle, revision_schema=revision_schema)
    apply_body_extensions(engine, config, args, start_cycle)
    spectrum_changed = adopt_spectrum(engine, config, args, start_cycle, source_sha)
    configure_event_scheduler(engine, config, args, start_cycle)
    validation_schedule = configure_runtime(engine, config, args, start_cycle, strict=strict)
    config['mother_parameter_audit'] = parameter_audit(engine)
    card = None
    checkpoint_sha = source_sha if resuming else None
    if publish_initial and (not resuming or spectrum_changed):
        checkpoint_sha = save_checkpoint(engine, args.output, start_cycle, config)
        (args.output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        if spectrum_changed:
            from scripts.ib_local.event_journal import EventJournal, execution_digest
            # Migration admitted only a complete empty journal above. Replace
            # its anchor after the new complete checkpoint, never drop events.
            (args.output/'events.autonomous.pending.jsonl').unlink(missing_ok=True)
            EventJournal(args.output, cycle=engine.autonomous_event_clock,
                checkpoint_sha=checkpoint_sha, code_sha=execution_digest(root), config=config,
                filename='events.autonomous.pending.jsonl', config_key='autonomous_event_journal')
        if life_card is not None:
            card = publish_card(engine, checkpoint=args.output/'last.pt.gz', config=config,
                        cycle=start_cycle, output=life_card['path'], branch_id=life_branch,
                        committed_sha=checkpoint_sha)
    return SimpleNamespace(engine=engine, config=config, cycle=start_cycle,
        output=args.output, life_card=life_card, life_branch=life_branch,
        life_card_data=card, source=source, source_sha=source_sha,
        checkpoint_sha=checkpoint_sha, validation_schedule=validation_schedule)


def load_text_engine(checkpoint: Path, output: Path, *, table_storage: Path, causal_storage: Path,
                     strict: bool = False, revision_schema: int | None = None):
    """Restore into a local text world for the life runner or a saved-state evaluation."""
    request = SimpleNamespace(
        checkpoint=checkpoint, output=output, mode='real', world_source='text',
        table_storage=table_storage, causal_storage=causal_storage, autonomous_events=True,
        shared_cache=None, life_card=None, validate_every=0, validation_bytes=8192,
    )
    return prepare_continuation(request, publish_initial=False, strict=strict, revision_schema=revision_schema)


def load_strict_engine(ckpt: Path, work: Path, *, temp_dir: Path, warm_runtime: bool = True,
                       revision_schema: int | None = None):
    loaded = load_text_engine(ckpt, work / 'body', table_storage=temp_dir / 'table',
                              causal_storage=work / 'causal', strict=True, revision_schema=revision_schema)
    engine = loaded.engine
    if warm_runtime:
        from scripts.ib_local.table_branch import table_branch
        from scripts.ib_local.language_action import peek
        from scripts.ib_local.navigation_live_witness import frozen_table_logp
        readonly = np.frombuffer(bytes((int(engine.pending), int(engine.pending))), dtype=np.uint8)
        for raw in (readonly, readonly.copy()):
            with table_branch(engine.table) as branch:
                branch.run_credit(raw, max_window=1)
                peek(branch, int(raw[-1]))
            frozen_table_logp(engine.table, raw)

    return loaded
