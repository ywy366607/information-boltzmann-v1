"""Paired execution of residual methods. No new environment or new reward."""
import argparse
import json
import pickle
from collections import Counter
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from time import perf_counter, process_time

from .domain_study import Direct, Sites, Uses, archive, environment, module
from .residual import Residual


def build(C, row, mode):
    start, seed, law = (row[k] for k in ('start', 'seed', 'law'))
    initial = [i for i in range(3) if i != start]
    losses = {t: (start+t//6) % 3 for t in range(6, 48, 6)}
    uses = Uses(Sites(C, row['world'], (0, 1, 2), grow=True))
    args = (uses, initial, losses, environment(seed, law, initial))
    return Direct(*args) if mode == 'direct' else Residual(*args, mode=mode)


def pack(agent):
    return pickle.dumps((agent.contract(), agent.freeze()), protocol=5)


def run(agent, rows, mode):
    start = perf_counter()
    cpu = process_time()
    flow = agent.p.play(rows, makers=agent)
    runtime = process_time()-cpu
    elapsed = perf_counter()-start
    stats = Counter(wall=elapsed, cpu=runtime, streams=1, steps=len(rows),
                    cert=flow['stats']['cert'], cost=flow['stats']['cost'],
                    paid=sum(bool(x['parents']) for x in agent.log),
                    reopens=agent.relations.reopens)
    if mode != 'direct':
        stats.update(agent.stats)
        for x, r, step in zip(agent.log, agent.records, flow['trace'], strict=True):
            if x['t'] >= 24:
                stats['later_closed'] += r['closed']
                stats['later_paid_closed'] += r['closed'] and bool(x['parents'])
            if r['closed']:
                stats['closed_work'] += bool(x['parents'] or step['ops'])
                if r['entry'] >= 0 and agent.records[r['entry']]['composed']:
                    stats['composed_work'] += bool(x['parents'] or step['ops'])
            if x['parents'] and step['ops']:
                stats['paid_answer'] += 1
        if mode not in ('teacher', 'frozen'):
            stats['final_bytes'] = len(pack(agent))
    else:
        stats['paid_answer'] = sum(bool(x['parents'] and step['ops'])
                                   for x, step in zip(agent.log, flow['trace'], strict=True))
    return flow, stats


def sample(agent, flow, t):
    x, r, s = agent.log[t], agent.records[t], flow['trace'][t]
    return {**r, **{k: x[k] for k in ('parents', 'receipt', 'before', 'after', 'keep', 'writes')},
            **{k: s[k] for k in ('g', 'cue', 'ops', 'wallet', 'answer', 'cost')},
            'forecast': sorted(x['counts'].items(), key=lambda p: str(p[0]))}


def study():
    base = Path(__file__).resolve().parents[3]
    ref = base/'results/published/v_gob_trails_20261213.json'
    sources = [ref, *sorted(Path(__file__).parent.glob('*.py'))]
    def hashes():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = hashes()
    conditions = json.loads(ref.read_bytes())
    assert len({tuple(x[k] for k in ('world', 'seed', 'law', 'start'))
                for x in conditions}) == len(conditions) == 720
    summaries, packages, examples = [], {}, {}
    totals, heldout = {}, {}
    with archive(module) as m:
        C = m.C
        for world, group in groupby(conditions, key=lambda x: x['world']):
            library, blob, test = None, None, False
            for seed, block in groupby(group, key=lambda x: x['seed']):
                if seed >= 27208 and not test:
                    assert seed == 27208
                    begin = perf_counter()
                    blob = pickle.dumps(library, protocol=5)
                    # Round-trip only bytes generated locally by this process.
                    library = pickle.loads(blob)
                    packages[world] = dict(bytes=len(blob), encode_decode=perf_counter()-begin,
                                           sha256=sha256(blob).hexdigest())
                    test = True
                assert test == (seed >= 27208)
                rows = C.run(C.Planner(world, 'cold'), world, 'cold', seed)['rows']
                for condition in block:
                    key = {k: condition[k] for k in ('world', 'seed', 'law', 'start')}
                    summary = dict(**key, modes={})
                    modes = ['direct', 'woven', 'separate', 'tick', 'erase', 'exact',
                             'frozen' if test else 'teacher']
                    offset = len(summaries) % len(modes)
                    traces = {}
                    for mode in modes[offset:]+modes[:offset]:
                        actor = build(C, key, mode)
                        if mode in ('teacher', 'frozen'):
                            if library is None:
                                library = actor.contract(), actor.freeze()
                            actor.share(*library)
                        flow, stats = run(actor, rows, mode)
                        assert stats['cert'] == condition['cert'] and stats['cost'] == condition['cost']
                        assert stats['reopens'] == condition['reopens']
                        traces[mode] = flow, actor.log
                        if mode in ('woven', 'frozen'):
                            for x, r in zip(actor.log, actor.records, strict=True):
                                t = r['t']
                                tag = None
                                if r['closed'] and x['parents'] and flow['trace'][t]['ops']:
                                    tag = mode+'_active'
                                elif r['entry'] is not None and r['reopen'] and r['post_misses']:
                                    tag = mode+'_refuted'
                                elif x['parents'] and r['old_hits'] and not r['post_misses'] and x['writes']:
                                    tag = mode+'_middle'
                                if tag and tag not in examples:
                                    steps = [t]
                                    if r['entry'] is not None and r['entry'] >= 0:
                                        steps.insert(0, r['entry'])
                                    examples[tag] = dict(**key, steps=[sample(actor, flow, j) for j in steps])
                            if (world, seed, condition['law'], condition['start']) == ('uniform', 27210, 'dihedral', 2):
                                examples[mode+'_peak'] = dict(**key, steps=[sample(actor, flow, j) for j in range(39,42)])
                        totals.setdefault(mode, Counter()).update(stats)
                        if test:
                            heldout.setdefault(mode, Counter()).update(stats)
                        summary['modes'][mode] = {k: stats[k] for k in (
                            'wall','cert','cost','closed','paid_closed_answer','paid','entry_solve',
                            'tail_formed','commands_formed','later_closed','final_bytes')}
                    for mode, pair in traces.items():
                        assert pair == traces['direct'], (key, mode)
                    summaries.append(summary)
                if seed in (27207, 27215):
                    print(world, seed, len(summaries), flush=True)
            assert blob == pickle.dumps(library, protocol=5), 'transfer modified the frozen methods'
            C.Planner.solve.cache_clear()
    assert len(summaries) == 720 and manifest == hashes()
    return dict(sources=manifest, packages=packages, totals=totals, heldout=heldout,
                examples=examples, rows=summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    result = study()
    with out.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, separators=(',', ':'))
        f.write('\n')
    for name, counts in result['totals'].items():
        print(name, counts['closed'], counts['paid_closed_answer'], counts['wall'])
