"""One private numerical update on an existing real body; no world execution."""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def tree_hash(value):
    h = hashlib.sha256()
    def visit(v):
        h.update(type(v).__name__.encode())
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str((v.dtype, v.shape)).encode())
            h.update(v.tobytes())
        elif is_dataclass(v):
            for field in fields(v):
                h.update(field.name.encode())
                visit(getattr(v, field.name))
        elif isinstance(v, dict):
            for key in sorted(v, key=repr):
                visit(key)
                visit(v[key])
        elif isinstance(v, (tuple, list)):
            for item in v:
                visit(item)
        else:
            h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def run(args):
    from scripts.ib_local.life_runtime import load_strict_engine
    from scripts.ib_local.event_participation import pending_expressions
    from scripts.ib_local.causal_relation_program import Port, mechanism
    from scripts.ib_local.relation_evidence import mechanism_evidence
    from scripts.ib_local.joint_response import predictive_score

    torch.set_num_threads(1)
    if args.work.exists() and any(args.work.iterdir()):
        raise FileExistsError(args.work)
    args.work.mkdir(parents=True, exist_ok=True)
    source_hash = file_hash(args.source)
    start = time.perf_counter()
    loaded = load_strict_engine(args.source, args.work / 'restore',
                               temp_dir=args.work / 'runtime', warm_runtime=False)
    engine, model = loaded.engine, loaded.engine.model
    model.eval()
    load_seconds = time.perf_counter() - start
    print(f'loaded cycle {loaded.cycle}; numerical history replay only', flush=True)
    pending_before = tree_hash((pending_expressions(engine), engine.internal_pending))
    recurrent_before = tree_hash((engine.recurrent, engine.pending, model.memory.clock))
    states = [p['decision_context']['_program_question_state'] for p in pending_expressions(engine)
              if p.get('decision_context', {}).get('_program_question_state') is not None]
    if not states:
        states = [engine._program_question_state]
    choice = None
    for state in states:
        facts = [f for f in mechanism_evidence(model, state, Port.MOTHER)
                 if f.observed and not f.encoded and f.fact_id]
        if facts:
            choice = state, facts[-1]
            break
    if choice is None:
        raise ValueError('source has no identified real response for numerical replay')
    state, fact = choice
    kept = mechanism_evidence(model, state, Port.MOTHER, exclude_fact=fact.fact_id)
    if any(item.fact_id == fact.fact_id for item in kept):
        raise AssertionError('target leaked into its own response support')
    selected = {n: p for n, p in model.named_parameters()
                if n.startswith(('encoder.', 'long_predictor.', 'relation_basis.'))}
    weights_before = {n: p.detach().clone() for n, p in selected.items()}
    engine.optimizer.zero_grad(set_to_none=True)
    if model.encoder.weight.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    d = mechanism(model, state, fact.source, fact.action, ridge=engine.relation_ridge,
                  exclude_fact=fact.fact_id)
    label = model.encoder(fact.outcome).detach()
    loss = -predictive_score(model, d, label).mean()
    loss.backward()
    gradients = {n: float(p.grad.norm()) for n, p in selected.items() if p.grad is not None}
    if not gradients or not all(np.isfinite(g) for g in gradients.values()):
        raise AssertionError('missing or nonfinite real consequence gradients')
    torch.nn.utils.clip_grad_norm_(engine.params, 1.)
    engine.optimizer.step()
    if model.encoder.weight.is_cuda:
        torch.cuda.synchronize()
    learning_seconds = time.perf_counter() - start
    changes = {n: float((p.detach() - weights_before[n]).norm()) for n, p in selected.items()}
    report = dict(source=str(args.source), source_sha256=source_hash, source_cycle=loaded.cycle,
        parameters=sum(p.numel() for p in model.parameters()), target_fact=fact.fact_id,
        target_excluded=True, loss=float(loss.detach()), gradients=gradients, parameter_changes=changes,
        pending_count=len(pending_expressions(engine)),
        pending_exact=(pending_before == tree_hash((pending_expressions(engine), engine.internal_pending))),
        recurrent_pending_clock_exact=(recurrent_before == tree_hash((engine.recurrent, engine.pending, model.memory.clock))),
        source_unchanged=(source_hash == file_hash(args.source)), load_seconds=load_seconds,
        numerical_update_seconds=learning_seconds, private_optimizer_updates=1,
        world_steps=0, paid_calls=0, official_optimizer_updates=0,
        meaning='production predictor gradient and executed inherited optimizer on recorded real evidence; not a capability experiment')
    if not (report['pending_exact'] and report['recurrent_pending_clock_exact'] and report['source_unchanged']):
        raise AssertionError('numerical replay changed protected causal state')
    if not any(value > 0 for value in changes.values()):
        raise AssertionError('no executed parameter displacement')
    (args.work / 'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('work', type=Path)
    run(parser.parse_args())
