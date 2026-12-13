"""Replay the same-receipt contrast, removing one read only at the post cut."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import pickle

from .action_domains import Read
from .domain_study import archive, module
from .residual_study import build, pack, sample


class Hide:
    def __init__(self, source, pair):
        self.source, self.pair = source, pair

    def __contains__(self, pair):
        return pair != self.pair and pair in self.source

    def __getitem__(self, pair):
        return None if pair == self.pair else self.source[pair]


def replay(C, case, library, target, rows, omit=None, direct=False):
    a = build(C, case, 'direct' if direct else 'frozen')
    if not direct:
        a.share(*library)
    retain, value = a.retain, a.value
    probe = {}

    def observed(q, g, cue, cash, made):
        if len(a.log) == target:
            assert q.relations.width == 1
            read = Read(q, q.root)
            slots = a.live
            probe.update(live=dict(slots), g=g, cue=cue, cash=cash, made=made,
                         observations=[(pair, read[tuple(slots[i] for i in pair)])
                                       for pair in permutations(slots, 2)])
        return retain(q, g, cue, cash, made)

    def price(items, cash, make, g, cue, table, offers=None):
        if len(a.log) == target and offers is not None and omit is not None:
            pair = tuple(items[i] for i in omit)
            assert table[pair] == 0
            table = Hide(table, pair)
        result = value(items, cash, make, g, cue, table, offers)
        if len(a.log) == target and offers is not None:
            probe['scores'] = list(offers.items())
        return result

    a.retain, a.value = observed, price
    flow = a.p.play(rows, makers=a)
    return a, flow, probe


def study():
    base = Path(__file__).resolve().parents[3]/'results/published'
    ref = json.loads((base/'v_gob_residual_20261213.json').read_bytes())
    paths = json.loads((base/'v_gob_residual_cross_20261213.json').read_bytes())
    evidence = {}
    with archive(module) as m:
        C = m.C
        for name, item in paths['examples'].items():
            if not name.startswith('different_keep_'):
                continue
            old, new = item['old'], item['current']
            world = old['world']
            cases = [x for x in ref['rows'] if x['world'] == world and x['seed'] < 27208]
            inputs = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows']
                      for s in {*range(27200, 27208), new['seed']}}
            library = None
            for case in cases:
                trainer = build(C, case, 'teacher')
                if library is None:
                    library = trainer.contract(), trainer.freeze()
                trainer.share(*library)
                trainer.p.play(inputs[case['seed']], makers=trainer)
            blob = pack(trainer)
            assert sha256(blob).hexdigest() == ref['packages'][world]['sha256']
            library = pickle.loads(blob)
            actors = {}
            evidence[world] = {}
            t = old['t']
            for label, case, omit in [('original', old, None), ('read_cut', old, (1, 2)),
                                      ('other_history', new, None)]:
                j = case['t']
                args = C, case, library, j, inputs[case['seed']], omit
                a, flow, info = replay(*args)
                plain, uncompiled, _ = replay(*args, direct=True)
                assert flow == uncompiled and a.log == plain.log
                assert pack(a) == blob
                actors[label] = a, flow, info
                evidence[world][label] = dict(seed=case['seed'], t=j, inputs=info, stats=flow['stats'],
                    steps=[sample(a, flow, k) for k in range(j, j+3)])
            a, f, first = actors['original']
            cut, alt, minus = actors['read_cut']
            _, _, second = actors['other_history']
            assert all(first[k] == second[k] for k in ('g', 'cue', 'cash', 'made'))
            assert first['live'].keys() == second['live'].keys()
            differences = {k for k, v in first['observations'] if dict(second['observations'])[k] != v}
            assert differences == {(1, 2)} and minus['scores'] == second['scores']
            assert f['trace'][:t+1] == alt['trace'][:t+1] and a.log[:t] == cut.log[:t]
            assert {k for k in a.log[t] if a.log[t][k] != cut.log[t][k]} == {'keep'}
            assert (a.log[t]['keep'], cut.log[t]['keep']) == ((1, 2), (0, 2))
            assert not a.log[t+1]['parents'] and cut.log[t+1]['parents']
            assert f['trace'][t+2]['answer'] is not None and alt['trace'][t+2]['answer'] is None
            C.Planner.solve.cache_clear()
    assert evidence
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    result = study()
    with out.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    for name, cases in result.items():
        print(name, [(k, v['stats']['cert'], v['steps'][0]['closed']) for k,v in cases.items()])
