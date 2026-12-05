"""One continuing OWT body/world loop with explicit retrieved-record credit.

Scale diagnostics precede a single-seed comparison. All arms restore the same
complete individual; frozen-policy read interventions do not act on the world.
"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.ib_local import gdn_fused
from scripts.ib_local.causal_water_body import (
    ReplyTopicWorld, WaterReplyEngine, build, configure_components, to_device,
)
from scripts.ib_local.life_card import sha256_file
from scripts.ib_local.navigation_checkpoint import restore, save, snapshot
from scripts.ib_local.navigation_settlement import configure_settlement, configure_reward_memory
from scripts.ib_local.navigation_read_credit import configure_read_credit
from scripts.ib_local.run_language_navigation_v2 import validate


def resume_check(engine):
    """Two executions of one complete transition, then restore its start."""
    initial = snapshot(engine)
    first = engine.step(torch.randn(64, 32, device=engine.device))
    tensors = {k:v.detach().clone() for k,v in engine.model.state_dict().items() if torch.is_tensor(v)}
    table = engine.table.state_dict()
    world = engine.world.state_dict()
    restore(engine, initial)
    second = engine.step(torch.randn(64, 32, device=engine.device))
    max_error = max(float((v-tensors[k]).abs().max()) for k,v in engine.model.state_dict().items()
                    if torch.is_tensor(v) and v.is_floating_point() and v.numel())
    same_table = all(np.array_equal(v,table['arrays'][k]) for k,v in engine.table.state_dict()['arrays'].items())
    same_world = np.array_equal(world['seen'],engine.world.seen)
    same_metrics = all(first[k] == second[k] for k in ('choice','utterance_hex','metal_g','read_credit'))
    restore(engine, initial)
    assert max_error == 0 and same_table and same_world and same_metrics
    del initial, tensors, table, world
    gc.collect()
    return dict(max_model_error=max_error, same_table=same_table, same_world=same_world,
                same_metrics=same_metrics, restored_to_start=True)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    fused = gdn_fused.enable()
    engine, raw, offset, source = build(args.checkpoint)
    if args.credit is None:
        args.credit = (engine.model.memory.read_credit_rule
                       if engine.model.memory.read_credit_enabled else 'off')
    # Common to every arm: the new reward contract is not the experimental variable.
    configure_settlement(engine, 'continuation_joint')
    configure_reward_memory(engine, 'observed')
    configure_read_credit(engine.model.memory, args.credit, engine.optimizer.param_groups[0])
    engine.model.memory.read_credit_diagnostics = True
    valid = np.asarray(raw[:2*(args.validation_offset+args.validation_bytes+1)])
    valid = (valid[valid >= offset]-offset)[args.validation_offset:
        args.validation_offset+args.validation_bytes+1].astype(np.uint8)
    del raw
    paths = [Path(__file__), Path(__file__).with_name('causal_water_body.py')] + [Path('scripts/ib_local')/(name+'.py') for name in (
        'navigation_read_credit', 'navigation_retrieval', 'navigation_checkpoint',
        'navigation_settlement', 'latent_navigation_v3', 'latent_navigation_v2',
        'language_navigation_v2', 'language_navigation_kanli_v4',
        'language_navigation_kanli_v4b', 'language_navigation_kanli_v4c',
        'language_navigation_kanli_v4l', 'language_navigation_kanli_v4m',
        'language_navigation_kanli_v4p', 'language_navigation_kanli_v4q',
        'language_navigation_kanli_v4t', 'language_navigation_kanli_v4i',
        'language_navigation_kanli_v4k', 'run_language_navigation_v2', 'table_branch')]
    cfg = dict(stage='causal water in the complete real OWT reply loop', source=source,
        credit=args.credit, cycles=args.cycles, phase=args.phase, seed=11, fused=fused,
        topic_window=engine.world.window, source_raw_bounds=source['source_raw_bounds'],
        read_preference_rule=engine.model.memory.read_credit_rule,
        read_preference_optimizer=dict(lr=engine.model.memory.read_credit_lr,
            betas=engine.model.memory.read_credit_betas, eps=engine.model.memory.read_credit_eps),
        common_settlement='continuation_joint', common_reward_memory='observed',
        objective_migration=engine.settlement_migration,
        gain_migration=engine.reward_memory_migration,
        validation_bytes=len(valid)-1, validation_offset=args.validation_offset,
        validation_sha256=hashlib.sha256(valid.tobytes()).hexdigest(),
        validation='independent validation file, cold-state adaptive table/memory sidecar; live state unchanged',
        parameter_count=sum(p.numel() for p in engine.model.parameters()),
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        decision='scale phase measures delivery, not capability; train phase fixed budget, not claimed convergence')
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    if args.resume_check:
        checked = resume_check(engine)
        (args.output/'resume_check.json').write_text(json.dumps(checked,indent=2),encoding='utf-8')
        print('RESUME', json.dumps(checked), flush=True)
    initial = validate(engine.model, engine.table, valid)
    (args.output/'initial.json').write_text(json.dumps(dict(validation_nll=initial)), encoding='utf-8')
    print('START', args.phase, args.credit, initial, flush=True)
    updates, step = [0], engine.optimizer.step
    def counted(*a, **kw):
        updates[0] += 1
        return step(*a, **kw)
    engine.optimizer.step = counted
    rows, start = [], time.perf_counter()
    prefix = [] if args.verify_prefix is None else [json.loads(line) for line in
                                                   args.verify_prefix.read_text().splitlines()]
    with (args.output/'metrics.jsonl').open('w', encoding='utf-8') as log:
        for cycle in range(args.cycles):
            row = engine.step(torch.randn(64, 32, device=engine.device))
            row.update(cycle=source['cycle']+cycle+1, new_cycle=cycle+1,
                       cumulative_optimizer_updates=updates[0], seconds=time.perf_counter()-start)
            if cycle < len(prefix):
                differences = [k for k,v in prefix[cycle].items() if k != 'seconds' and row.get(k) != v]
                if differences:
                    raise AssertionError(f'prior execution differs at {cycle+1}: {differences}')
            if (cycle+1) % args.validate_every == 0 or cycle+1 == args.cycles:
                row['validation_nll'] = validate(engine.model, engine.table, valid)
                if args.phase == 'train':
                    enabled = engine.model.memory.read_credit_enabled
                    try:
                        engine.model.memory.read_credit_enabled = False
                        row['validation_no_read_credit_nll'] = validate(engine.model, engine.table, valid)
                    finally:
                        engine.model.memory.read_credit_enabled = enabled
            log.write(json.dumps(row)+'\n'); log.flush(); rows.append(row)
            if cycle < 4 or (cycle+1) % 32 == 0:
                print('STEP', cycle+1, row['choice'], row['water_preference_abs_max'],
                      row['water_direct_choice_tv'], row.get('validation_nll'), flush=True)
    summary = dict(phase=args.phase, credit=args.credit, cycles=len(rows),
        verified_prior_prefix_cycles=min(len(prefix), len(rows)),
        optimizer_updates=updates[0], external_bytes=sum(r['external_bytes'] for r in rows),
        self_bytes=sum(r['self_bytes'] for r in rows), validation_initial=initial,
        validation_final=rows[-1]['validation_nll'],
        direct_choice_tv_max=max(r['water_direct_choice_tv'] for r in rows),
        direct_choice_tv_sum=sum(r['water_direct_choice_tv'] for r in rows),
        preference_abs_max=max(r['water_preference_abs_max'] for r in rows),
        max_policy_replay_error=max(r['policy_replay_max_error'] for r in rows),
        mean_joint_progress=float(np.mean([r['joint_progress'] for r in rows])),
        choices={kind:sum(r['choice']==kind for r in rows) for kind in ('silence','generate','reuse')},
        seconds=time.perf_counter()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if args.phase == 'train':
        save(engine, args.output, source['cycle']+args.cycles, cfg)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('RESULT', json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=('scale','train'), default='scale')
    p.add_argument('--credit', choices=('off','mean','adam'),
                   help='Default: preserve the restored individual\'s credit rule')
    p.add_argument('--cycles', type=int, default=8)
    p.add_argument('--validation-bytes', type=int, default=4096)
    p.add_argument('--validation-offset', type=int, default=0)
    p.add_argument('--validate-every', type=int, default=64)
    p.add_argument('--resume-check', action='store_true')
    p.add_argument('--verify-prefix', type=Path)
    run(p.parse_args())


if __name__ == '__main__':
    main()
