"""Read-only actual-body check of learned-law / witnessed-goal composition.

Restores an independent local runtime; no optimizer step, world dispatch or
paid caregiver call. Explicit IDs select already real operands for the check,
not an autonomous behavior experiment or a scaling measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from scripts.check_shared_event_consequence_body import tree_hash
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.finite_use_value import configure_revision_learning, revision_training_loss
from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints, _evidence, candidates
from scripts.ib_local.causal_relation_program import Port
from scripts.ib_local.preview_runtime import preview_scope
from scripts.ib_local.causal_use_value import queries

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def main(args):
    start = time.perf_counter()
    source_hash = digest(args.source)
    args.work.mkdir(parents=True, exist_ok=False)
    loaded = load_strict_engine(args.source, args.work, temp_dir=args.work/'runtime', warm_runtime=False)
    engine = loaded.engine
    model, archive = engine.model, engine.model._causal_archive
    original_predict = model.predict_observed
    model_before, optimizer_before = tree_hash(model.state_dict()), tree_hash(engine.optimizer.state_dict())
    writes = archive.db.total_changes
    try:
        parent = _row(archive, args.parent)
        if parent is None:
            raise ValueError('requested learned relation no longer retained')
        goal = _evidence(archive, int(args.goal.split(':')[1]))[0]
        state = _with_constraints(archive, engine._program_question_state, parent)
        source = engine._internal_source.reshape(1, -1)
        engine._program_question_state = state
        engine._current_target_participant = parent['payload']['participant_id']
        engine._active_concern = dict(unknown_id=args.parent)
        model.predict_observed = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('extra backbone execution'))
        elapsed = {5: [], 6: []}
        menus = {}
        with torch.no_grad():
            for cycle in range(args.repeats+1):
                # Alternate order after warmup; each menu has a fresh preview scope.
                for schema in ((5, 6) if cycle % 2 == 0 else (6, 5)):
                    configure_revision_learning(engine, loaded.config, schema=schema)
                    if str(engine.device).startswith('cuda'): torch.cuda.synchronize()
                    tick = time.perf_counter()
                    with preview_scope(model):
                        menu = candidates(engine, state, source, source, goal.outcome, goal.fact_id,
                                          retained_packet=None)
                    if str(engine.device).startswith('cuda'): torch.cuda.synchronize()
                    if cycle: elapsed[schema].append(time.perf_counter()-tick)
                    menus[schema] = menu
        old, new = menus[5], menus[6]
        assert [p['signature'] for p in new[:len(old)]] == [p['signature'] for p in old]
        added = [p for p in new if p['payload'].get('application', {}).get('goal') == args.goal]
        assert len(added) == 1
        call = added[0]
        assert call['role'] == Port.ACTION and call['state'].constraints == ()
        parent_ids = [f.fact_id for f in call['state'].inherited]
        assert args.goal not in parent_ids and parent_ids
        options = torch.cat((source, *[source+f.action-f.source for f in call['state'].inherited]))[:engine.binding_proposal_budget]
        assert any(torch.equal(call['action'], item[None]) for item in options)
        engine._program_question_state = call['state']
        replay = queries(engine, call['state'])[:engine.replay_batch]
        # Only real PARENT facts supply labels; the new desired goal is NOT an observation.
        assert all(f.fact_id != args.goal for f in replay)
        engine.optimizer.zero_grad(set_to_none=True)
        loss, learned = revision_training_loss(engine, source[0], call['action'][0], None, replay)
        loss.backward()
        names = [name for name, p in model.named_parameters()
                 if p.grad is not None and bool((p.grad != 0).any())]
        engine.optimizer.zero_grad(set_to_none=True)
        report = dict(
            source=str(args.source), source_sha256=source_hash, parameters=sum(p.numel() for p in model.parameters()),
            parent=args.parent, goal=args.goal, goal_kind='previously observed raw response operand',
            menu_sizes={str(k): len(v) for k, v in menus.items()}, application=call['payload']['application'],
            inherited_actual_facts=parent_ids, own_actual_facts=0,
            concrete_action_index=call['binding_alternative']['index'],
            concrete_action_candidates=call['binding_alternative']['count'],
            learning_queries=[f.fact_id for f in replay], replay_learning=learned,
            gradient_parameters=names,
            seconds={str(k): dict(samples=v, median=statistics.median(v)) for k, v in elapsed.items()},
            component_protocol='one warmup, alternating 5/6 order, fresh immutable preview per menu; not whole-life throughput',
            model_unchanged=tree_hash(model.state_dict()) == model_before,
            optimizer_unchanged=tree_hash(engine.optimizer.state_dict()) == optimizer_before,
            sql_unchanged=archive.db.total_changes == writes,
            source_unchanged=digest(args.source) == source_hash,
            optimizer_steps=0, world_calls=0,
            scope='actual-body application/inference/replay/gradient check; explicit real operands; not autonomous selection or C_epsilon result',
            full_verification_seconds=time.perf_counter()-start,
            code_sha256={name: digest(ROOT/name) for name in (
                'scripts/ib_local/shared_unknown_bindings.py','scripts/ib_local/finite_use_value.py',
                'scripts/ib_local/navigation_generative_cycle.py')})
        assert all(report[k] for k in ('model_unchanged','optimizer_unchanged','sql_unchanged','source_unchanged'))
        assert names
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        model.predict_observed = original_predict
        archive.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--goal', required=True)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1: parser.error('at least one timing repeat required')
    main(args)
