"""Numerical check of grounded references in a restored real body; no world dispatch."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import torch
from scripts.ib_local.event_world_ledger import EventReference

from scripts.check_shared_event_consequence_body import file_hash, tree_hash


def run(args):
    from scripts.ib_local.life_runtime import load_strict_engine
    from scripts.ib_local.event_world_runtime import prepare_recipients, reference_action_key
    from scripts.ib_local.event_participation import pending_expressions
    from scripts.ib_local.navigation_internal_rollout import next_boundary_prediction

    torch.set_num_threads(1)
    if args.work.exists() and any(args.work.iterdir()):
        raise FileExistsError(args.work)
    args.work.mkdir(parents=True, exist_ok=True)
    source_sha = file_hash(args.source)
    code_files = (
        'event_world_ledger.py', 'event_world_adapter.py', 'event_world_runtime.py',
        'gaze_pointer.py', 'gaze_sensory.py', 'hnet_chunking.py',
        'navigation_internal_rollout.py', 'navigation_question_context.py', 'navigation_settlement.py',
        'self_evolution.py', 'world_learning_cycle.py', 'world_observation.py',
        'unified_world_port.py', 'world_dialogue.py', 'world_port_checkpoint.py',
        'world_source.py', 'world_streams.py',
    )
    code_dir = Path(__file__).resolve().parent / 'ib_local'
    code_before = {name: file_hash(code_dir / name) for name in code_files}
    tick = time.perf_counter()
    loaded = load_strict_engine(args.source, args.work/'restore', temp_dir=args.work/'runtime', warm_runtime=False)
    engine = loaded.engine
    model = engine.model
    model.eval()
    load_seconds = time.perf_counter()-tick
    print(f'Loaded {loaded.cycle}; numerical reference read only; no dispatch.', flush=True)
    # The strict body loader deliberately restores a no-provider text world.
    # Rebuild only the retained event surface, without restoring Mother or API
    # clients. These are actual saved events, not invented probe observations.
    from scripts.ib_local.unified_world_port import UnifiedWorldPort
    base_world = engine.world
    saved_port = base_world.retained.get('mother_unified_port', {})
    saved_events = saved_port.get('event_world_v21')
    if not isinstance(saved_events, dict):
        raise RuntimeError('source contains no retained v21 event surface')
    port = UnifiedWorldPort(base_world, caregiver=None)
    port.presence_roster = {
        oid: dict(label=o['label'], description=o.get('description', ''), kind='object')
        for oid, o in saved_events['store']['objects'].items() if o['presence'] == 'present'}
    port.attach_engine(engine)
    adapter = port.attach_event_world_v21()
    adapter.load_state_dict(saved_events)
    engine.world = port
    refs = adapter.store.observed_references('mengli', adapter.default_budget_bytes,
                                             adapter.store.clocks.world_time)
    if len(refs) < 2:
        raise RuntimeError('need two already consumed real events, without creating new observations')
    exchanges = [r for r in refs if r.request_action_id is not None]
    selected = (refs[0], exchanges[-1] if exchanges else refs[-1])
    protected = lambda: tree_hash((pending_expressions(engine), engine.internal_pending,
                                   engine.recurrent, engine.pending, model.memory.clock))
    protected_before = protected()
    model_before = {k: tree_hash(v) for k,v in model.state_dict().items()}
    history_before = int(engine.table.history)
    keys, times = [], []
    for ref in selected:
        adapter.store.validate_reference(ref, 'mengli', adapter.store.clocks.world_time)
        if model.encoder.weight.is_cuda:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        keys.append(reference_action_key(engine, (ref,)))
        if model.encoder.weight.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter()-tick)
    literal_keys, envelope_keys = [], []
    for ref in selected:
        literal = EventReference(ref.event_id, ref.payload_start, ref.payload_end, ref.payload_hex)
        envelope = ref.content_bytes()
        packet = EventReference(ref.event_id, 0, len(envelope), envelope.hex())
        literal_keys.append(reference_action_key(engine, (literal,)))
        envelope_keys.append(reference_action_key(engine, (packet,)))
    model_after_read = {k: tree_hash(v) for k,v in model.state_dict().items()}
    changed_read_state = [k for k in model_before if model_before[k] != model_after_read[k]]
    readonly_exact = (not changed_read_state and protected_before == protected()
                      and history_before == int(engine.table.history))
    raw = engine._read_source().detach().reshape(1, -1)
    gp = model.gaze_pointer
    recipient = gp.recipient_keys(('mother',)) if 'mother' in gp.fingerprints else gp.recipient_keys(())
    with torch.no_grad():
        actions = torch.cat([gp.recipient_action(raw, recipient, key) for key in keys])
        predictions = next_boundary_prediction(model, raw.expand_as(actions), actions)
    policy_before = copy.deepcopy(gp.export_dynamic_state())
    random_before = copy.deepcopy(engine.rng.bit_generator.state)
    tick = time.perf_counter()
    decision = prepare_recipients(engine)
    if model.encoder.weight.is_cuda:
        torch.cuda.synchronize()
    preparation_seconds = time.perf_counter()-tick
    selection = dict(recipient_ids=list(decision['intended_recipients']),
                     reference_event_ids=[r['event_id'] for r in decision.get('references', ())],
                     reference_bytes=sum(len(EventReference(**r).content_bytes()) for r in decision.get('references', ())),
                     decision_id=decision['decision_id'])
    gp.load_dynamic_state(policy_before)
    engine.rng.bit_generator.state = random_before
    for field in ('_event_reference_key', '_event_recipient_keys', '_event_recipient_context', '_event_output_decision'):
        vars(engine).pop(field, None)
    report = dict(source=str(args.source), source_sha256=source_sha, source_cycle=loaded.cycle,
        code_sha256={name: file_hash(code_dir / name) for name in code_files},
        parameters=sum(p.numel() for p in model.parameters()),
        observed_exchange_candidates=len(exchanges),
        checked_request_action_ids=[r.request_action_id for r in selected],
        observed_reference_candidates=len(refs), checked_event_ids=[r.event_id for r in selected],
        checked_reference_bytes=[len(r.content_bytes()) for r in selected],
        semantic_read_seconds=times, load_seconds=load_seconds,
        preparation_seconds=preparation_seconds, real_policy_selection=selection,
        restored_event_surface_only=True, providers_restored=False,
        terminal_feature='last temporal feature of native [T,d] or [1,T,d]',
        content_key_distance=float((keys[0]-keys[1]).norm()),
        content_contrast_resolved=not torch.allclose(keys[0], keys[1], rtol=1e-5, atol=1e-7),
        literal_reply_key_distance=float((literal_keys[0]-literal_keys[1]).norm()),
        transport_prose_key_distance=float((envelope_keys[0]-envelope_keys[1]).norm()),
        conditioned_action_distance=float((actions[0]-actions[1]).norm()),
        boundary_forecast_distance=float((predictions[0]-predictions[1]).norm()),
        semantic_read_model_recurrent_pending_table_exact=readonly_exact,
        semantic_read_changed_model_fields=changed_read_state,
        original_pending_recurrent_clock_exact=protected_before == protected(),
        source_unchanged=source_sha == file_hash(args.source),
        optimizer_updates=0, world_steps=0, paid_calls=0,
        meaning='production content/address conditions and original causal state; no dialogue or scaling capability claim')
    report['production_code_frozen'] = report['code_sha256'] == code_before
    if not report['production_code_frozen']:
        raise RuntimeError('production code changed during numerical check')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    model._causal_archive.close()
    if not (readonly_exact and report['original_pending_recurrent_clock_exact'] and report['source_unchanged']):
        raise AssertionError('reference read changed protected causal state')
    if not (torch.isfinite(predictions).all() and report['content_contrast_resolved']):
        raise AssertionError('missing or nonfinite content condition')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        args.work.mkdir(parents=True, exist_ok=True)
        (args.work/'failure.json').write_text(json.dumps(dict(error=repr(error)), indent=2), encoding='utf-8')
        raise
