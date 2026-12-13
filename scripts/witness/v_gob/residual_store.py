"""Portable data-only methods. Export and check in separate processes.

The strict runner has the execution ports, public targets and relation reads.
It has no Uses object, no route enumeration, and no solver fallback.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json

from .domain_study import Sites, archive, environment, module
from .residual import Branch, Residual
from .residual_study import build, pack


BASE = Path(__file__).resolve().parents[3]/'results/published'
REPORT = BASE/'v_gob_residual_20261213.json'


def encode(node):
    if node.ask is None:
        return [None, node.result, node.use]
    return [node.ask, [[k, encode(child)] for k, child in node.edges.items()]]


def tup(item):
    return tuple(map(tup, item)) if isinstance(item, list) else item


def decode(item):
    if item[0] is None:
        return Branch(result=tup(item[1]), at=-1, use=tup(item[2]))
    return Branch(ask=tup(item[0]), edges={k: decode(v) for k, v in item[1]})


def dump(contract, methods):
    starts, tails, code = methods
    return [contract, [[k, encode(v)] for k, v in starts.items()],
            [[k, encode(v)] for k, v in tails.items()], list(code.items())]


def load(data):
    contract, starts, tails, code = data
    return tup(contract), ({tup(k): decode(v) for k, v in starts},
                           {tup(k): decode(v) for k, v in tails},
                           {tup(k): tup(v) for k, v in code})


def export():
    data = json.loads(REPORT.read_bytes())
    saved = {}
    with archive(module) as m:
        C = m.C
        for w, expected in data['packages'].items():
            lib = None
            rows = {s: C.run(C.Planner(w, 'cold'), w, 'cold', s)['rows'] for s in range(27200, 27208)}
            for case in data['rows']:
                if case['world'] != w or case['seed'] not in rows:
                    continue
                a = build(C, case, 'teacher')
                if lib is None:
                    lib = a.contract(), a.freeze()
                a.share(*lib)
                a.p.play(rows[case['seed']], makers=a)
            assert sha256(pack(a)).hexdigest() == expected['sha256']
            saved[w] = dump(*lib)
            C.Planner.solve.cache_clear()
    return dict(schema=1, methods=saved)


class Missing(Exception):
    pass


class Strict(Residual):
    def allowed(self):
        raise Missing(self.phase)

    def price(self, *args):
        raise AssertionError('original pricing solver entered')


def disabled(*args, **kwargs):
    raise AssertionError('route construction entered')


def check(path):
    payload = path.read_bytes()
    data = json.loads(payload)
    assert data['schema'] == 1
    summary, totals = {}, Counter()
    expected = json.loads(REPORT.read_bytes())
    with archive(module) as m:
        C = m.C
        for w in expected['packages']:
            lib = load(data['methods'][w])
            cases = [x for x in expected['rows'] if x['world'] == w and x['seed'] >= 27208]
            rows = {s: C.run(C.Planner(w, 'cold'), w, 'cold', s)['rows'] for s in range(27208, 27216)}
            stats, complete = Counter(), []
            for case in cases:
                seed, law, start = (case[k] for k in ('seed', 'law', 'start'))
                sites = Sites(C, w, (0, 1, 2), grow=True)
                sites.paths = disabled
                iface = SimpleNamespace(p=sites, tasks=tuple(product(C.S.TARGETS, C.S.CUES)))
                initial = [i for i in range(3) if i != start]
                a = Strict(iface, initial, {t:(start+t//6)%3 for t in range(6, 48, 6)},
                           environment(seed, law, initial), mode='frozen')
                a.share(*lib)
                stats['streams'] += 1
                try:
                    flow = sites.play(rows[seed], makers=a)
                except Missing as miss:
                    stats['first_miss_'+str(miss)] += 1
                    assert case['modes']['frozen']['closed'] < 48
                else:
                    assert a.stats['closed'] == 48
                    stats.update(complete=1, paid=sum(bool(r['parents']) for r in a.log),
                                 cert=flow['stats']['cert'], cost=flow['stats']['cost'],
                                 with_answer=int(bool(flow['stats']['cert'])),
                                 with_payment=int(any(r['parents'] for r in a.log)))
                    complete.append([seed, law, start, flow['stats']['cert']])
                    assert case['modes']['frozen']['closed'] == 48
                    # The original solver is constructed for a separate oracle only
                    # AFTER strict execution has terminated.
                    ref = build(C, case, 'direct')
                    assert flow == ref.p.play(rows[seed], makers=ref) and a.log == ref.log
                stats['prefix_steps'] += len(a.log)
            totals.update(stats)
            summary[w] = dict(stats=stats, complete=complete)
            C.Planner.solve.cache_clear()
    assert totals['streams'] == 360
    return dict(bytes=len(payload), sha256=sha256(payload).hexdigest(), totals=totals, worlds=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('export', 'check'))
    parser.add_argument('program', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.mode == 'export':
        result = export()
        out = args.program
    else:
        if args.report is None:
            parser.error('check requires --report')
        result = check(args.program)
        out = args.report
        print(result['totals'])
    with out.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, separators=(',', ':'))
        f.write('\n')
