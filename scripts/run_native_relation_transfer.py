"""Fixed-evidence transfer of MengLi's actual relation read on natural dialogue.

Research entry point only. The life checkpoint, its pending actions, optimizer
and world are never advanced. Only independent copies of the relation basis
learn; the production posterior and score are used without a replacement head.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from information_boltzmann.budgeted_adamw import BudgetedAdamW
from scripts.ib_local.causal_relation_program import posterior, log_score
from scripts.ib_local.shared_relation_basis import NativeRelationBasis


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def speaker_partition(name):
    bucket = int(hashlib.sha256(name.casefold().strip().encode()).hexdigest(), 16) % 10
    return 'train' if bucket < 6 else ('dev' if bucket < 8 else 'test')


@torch.no_grad()
def historical_native_prior(model):
    """Calibrate before this experiment; future history sizes stay meaningful."""
    weight = model.encoder.weight
    native = NativeRelationBasis(model.encoder.out_features,
                                device=weight.device, dtype=weight.dtype)
    receipt = native.initialize(model)
    native.log_noise.copy_(model.relation_basis.log_noise)
    return native.cpu(), receipt


def select_dialogues(corpus, cursor, limits):
    """Whole conversations and named speakers are disjoint across partitions.

    Scan the entire earlier prefix for duplicates, even though it is not used
    for learning. No sorting by an outcome or by any model score occurs here.
    """
    result = {key: [] for key in limits}
    seen = set()
    for line_number, line in enumerate(Path(corpus).open(encoding='utf8')):
        scene = json.loads(line)
        turns = scene['turns']
        fingerprint = hashlib.sha256(json.dumps(
            [t['text'].strip() for t in turns], ensure_ascii=False).encode()).hexdigest()
        duplicate = fingerprint in seen
        seen.add(fingerprint)
        if line_number < cursor or duplicate or scene['scene'] != 'soda_en':
            continue
        # Six or more sequential triples leave at least four prefix facts and
        # two later probes. This is a data eligibility rule, not a body limit.
        if len(turns) < 8 or any(not t['text'].strip() for t in turns):
            continue
        partitions = {speaker_partition(t['speaker']) for t in turns}
        if len(partitions) != 1:
            continue
        partition, = partitions
        if len(result[partition]) < limits[partition]:
            result[partition].append(dict(line=line_number, fingerprint=fingerprint,
                speakers=sorted({t['speaker'].casefold().strip() for t in turns}), turns=turns))
    for key, count in limits.items():
        if len(result[key]) != count:
            raise ValueError(f'insufficient speaker-disjoint {key} dialogues: {len(result[key])}/{count}')
    return result


@torch.no_grad()
def encode_dialogues(engine, scenes):
    """Encode complete actual turns, from a fresh common state per dialogue.

    Context is the previous turn endpoint, action the next speaker's endpoint,
    response the following endpoint. Later response vectors never select or
    weight support. Frozen fast-table reads perform no corpus assimilation.
    """
    from scripts.ib_local.navigation_live_witness import frozen_table_logp
    from scripts.ib_local.world_streams import MultiSourceEventStream
    m = engine.model
    rows = []
    for index, scene in enumerate(scenes):
        observations = [(MultiSourceEventStream._format_header(t['speaker']) +
                         t['text'].strip() + '\n').encode() for t in scene['turns']]
        raw = b''.join(observations)
        state = m.initial_state(1, device=engine.device)
        outputs = []
        for observed in observations:
            ids = torch.tensor(list(observed), device=engine.device)[None]
            lp = torch.as_tensor(frozen_table_logp(engine.table,
                np.frombuffer(observed, np.uint8).copy()), device=engine.device)[None]
            for offset in range(0, len(observed), m.max_chunk):
                sl = slice(offset, offset + m.max_chunk)
                _, state, _, hidden, _ = m.predict_observed(ids[:, sl], state, lp[:, sl], decode=False)
            outputs.append(hidden.reshape(-1, m.memory.width)[-1])
        hidden = torch.stack(outputs)
        z = m.encoder(hidden)
        source, action, outcome = z[:-2], z[1:-1], z[2:]
        base = m.long_predictor(torch.cat((source, action), -1))
        base = base + m.mother_from_boundary(base)
        rows.append(dict(line=scene['line'], fingerprint=scene['fingerprint'],
            speakers=scene['speakers'], wire_bytes=len(raw),
            s=source.cpu(), a=action.cpu(), y=(outcome-base).cpu(),
            support_end_turn=list(range(2, len(z)-2)),
            probe_end_turn=list(range(len(z)-2, len(z)))))
        if (index + 1) % 32 == 0:
            print(f'encoded {index+1}/{len(scenes)} conversations', flush=True)
    return rows


def prefix_query(row, k):
    """The last two consequences are sealed probes; earlier facts are a prefix."""
    n = len(row['s']) - 2
    if not 0 <= k <= n:
        raise ValueError('support crosses the sealed probe boundary')
    return (row['s'][:k], row['a'][:k], row['y'][:k],
            row['s'][-2:], row['a'][-2:], row['y'][-2:])


def predict(basis, row, k, ridge):
    s, a, y, qs, qa, truth = prefix_query(row, k)
    if k == 0:
        return torch.zeros_like(truth), None, truth
    d = posterior(basis(s, a), y, basis(qs, qa), ridge,
                  noise_prior=basis.noise(mother=True))
    return d['mean'], d, truth


def sustained_cost(errors, threshold):
    """Right-censored if no attained prefix stays below the fixed threshold."""
    keys = sorted(errors)
    return next((k for i, k in enumerate(keys)
                 if all(errors[j] <= threshold for j in keys[i:])), None)


@torch.no_grad()
def evaluate(basis, rows, ridge, epsilon):
    reports = []
    started = time.perf_counter()
    for row in rows:
        errors, scores = {}, {}
        denominator = float(row['y'][-2:].square().mean())
        for k in range(len(row['s']) - 1):
            mean, distribution, truth = predict(basis, row, k, ridge)
            errors[k] = float((mean-truth).square().mean()) / max(denominator, 1e-12)
            scores[k] = None if distribution is None else float(log_score(distribution, truth).mean())
        reports.append(dict(line=row['line'], normalized_mse=errors, log_score=scores,
            neural_mse=denominator, c_epsilon=sustained_cost(errors, epsilon),
            max_support=max(errors)))
    by_k = {k: float(np.mean([r['normalized_mse'][k] for r in reports if k in r['normalized_mse']]))
            for k in sorted({k for r in reports for k in r['normalized_mse']})}
    return dict(n=len(rows), attained=sum(r['c_epsilon'] is not None for r in reports),
        normalized_mse=by_k, seconds=time.perf_counter()-started, rows=reports)


def fit_segment(basis, optimizer, rows, ridge, passes, seed):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    losses = []
    for _ in range(passes):
        for index in rng.permutation(len(rows)):
            row = rows[index]
            k = len(row['s']) - 2
            _, distribution, truth = predict(basis, row, k, ridge)
            loss = -log_score(distribution, truth).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError('nonfinite production relation score')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    return dict(updates=len(losses), seconds=time.perf_counter()-start,
        loss_start=float(np.mean(losses[:min(32, len(losses))])),
        loss_end=float(np.mean(losses[-min(32, len(losses)):])) )


def run(args):
    from scripts.ib_local.life_runtime import load_strict_engine
    from scripts.ib_local.learnable_precision_scales import effective_ridge
    torch.set_num_threads(1)
    source_sha = sha256(args.source)
    metadata = json.loads(args.source.with_name('last.metadata.json').read_text('utf8'))
    cursor = int(metadata['mother_world']['mother_unified_port']['dialogue_cursor'])
    scenes = select_dialogues(args.corpus, cursor,
                             dict(train=args.history, dev=args.dev, test=args.test))
    if args.work.exists() and any(args.work.iterdir()):
        raise FileExistsError(args.work)
    args.work.mkdir(parents=True, exist_ok=True)
    manifest = {key: [{k:v for k,v in row.items() if k != 'turns'} for row in rs]
                for key,rs in scenes.items()}
    (args.work/'split.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print('sealed splits', {k:len(v) for k,v in scenes.items()}, flush=True)
    load_start = time.perf_counter()
    loaded = load_strict_engine(args.source, args.work/'restore',
                               temp_dir=args.work/'runtime', warm_runtime=False)
    engine, model = loaded.engine, loaded.engine.model
    model.eval()
    legacy = copy.deepcopy(model.relation_basis).cpu()
    ridge = float(torch.as_tensor(effective_ridge(model, engine.relation_ridge)).detach())
    opt_group = next(g for g in engine.optimizer.param_groups
                     if any(p is model.relation_basis.log_noise for p in g['params']))
    opt_options = {k:opt_group[k] for k in ('lr','betas','eps','weight_decay','tile_size',
        'allocation','cooling','wiener_gate') if k in opt_group}
    # Only the read law is studied. The inherited observation scale is frozen
    # in both arms; mean error and production score are reported separately.
    opt_options.update(weight_decay=0., fused=False)
    native, calibration = historical_native_prior(model)
    load_seconds = time.perf_counter()-load_start
    encode_start = time.perf_counter()
    try:
        data = {key:encode_dialogues(engine, rows) for key,rows in scenes.items()}
        torch.save(dict(data=data, legacy=legacy.state_dict(), native=native.state_dict(),
                        ridge=ridge, optimizer_options=opt_options), args.work/'encoded.pt')
    finally:
        model._causal_archive.close()
    encode_seconds = time.perf_counter()-encode_start
    report = dict(source=str(args.source), source_sha256=source_sha, source_cycle=loaded.cycle,
        corpus=str(args.corpus), corpus_sha256=sha256(args.corpus), source_cursor=cursor,
        calibration=dict(**calibration, source='valid memories in the source checkpoint',
                         current_corpus_exposures_for_initialization=0),
        protocol=dict(history=args.history, dev=args.dev, test=args.test,
            passes=args.passes, seeds=args.seeds, epsilon=args.epsilon,
            threshold='held-out consequence MSE <= epsilon times fixed neural-only MSE; sustained over remaining prefixes',
            holdout='last two consequences per complete conversation; disjoint named speakers and full dialogue hashes',
            learning='only copied relation read parameters; frozen neural encoder, backbone, noise and table',
            interpretation='fixed-evidence response-latent transfer; no active acquisition or whole-life capability claim'),
        costs=dict(load_seconds=load_seconds, encode_seconds=encode_seconds,
                   wire_bytes={k:sum(r['wire_bytes'] for r in v) for k,v in data.items()}),
        optimizer=opt_options, ridge=ridge, arms={})
    for name, original in [('inherited_legacy', legacy), ('native_diagonal', native)]:
        for seed in args.seeds:
            basis = copy.deepcopy(original)
            basis.log_noise.requires_grad_(False)
            optimizer = BudgetedAdamW([p for p in basis.parameters() if p.requires_grad], **opt_options)
            trajectory = []
            previous = 0
            updates, seconds = 0, 0.
            for n in sorted({0, min(64,args.history), min(128,args.history), min(256,args.history), args.history}):
                if n:
                    cost = fit_segment(basis, optimizer, data['train'][previous:n], ridge,
                                       args.passes, seed+previous)
                    updates += cost['updates']; seconds += cost['seconds']
                point = dict(history_conversations=n, optimizer_updates=updates, learning_seconds=seconds,
                    dev=evaluate(basis, data['dev'], ridge, args.epsilon),
                    test=evaluate(basis, data['test'], ridge, args.epsilon))
                trajectory.append(point)
                print(name, seed, n, 'attained', point['test']['attained'], '/', args.test,
                      'errors', point['test']['normalized_mse'], flush=True)
                previous = n
            report['arms'][f'{name}_{seed}'] = trajectory
            torch.save(dict(basis=basis.state_dict(), optimizer=optimizer.state_dict()),
                       args.work/f'{name}_{seed}.pt')
    report.update(source_unchanged=sha256(args.source)==source_sha,
                  world_steps=0, paid_api_calls=0, main_body_optimizer_updates=0)
    (args.work/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--history', type=int, default=512)
    parser.add_argument('--dev', type=int, default=48)
    parser.add_argument('--test', type=int, default=48)
    parser.add_argument('--passes', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261128, 20261129])
    parser.add_argument('--epsilon', type=float, default=.95)
    run(parser.parse_args())
