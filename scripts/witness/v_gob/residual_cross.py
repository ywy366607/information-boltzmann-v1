"""Cut only the right to join two residual leaves not previously used together.

Record donor co-occurrence with the final frozen library (a conservative test).
The audit never selects a source entry by world, seed, hidden state or receipt.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import argparse
import json
import pickle

from .domain_study import archive, module
from .residual import Residual, Unformed, bind, follow
from .residual_study import build, pack, sample


def number(roots):
    order = {}
    def visit(node):
        if node.ask is None:
            order[id(node)] = len(order)
        else:
            for sub in node.edges.values():
                visit(sub)
    for root in roots.values():
        visit(root)
    return order


class Cross(Residual):
    """Read-only instrumentation on the frozen execution; no donor receipt replay."""
    def __init__(self, like, library, index, permit=None):
        initial = list(like.live)
        super().__init__(like.uses, initial, like.losses, like.issue, mode='frozen')
        self.share(*library)
        self.entries, self.ends = index
        self.permit = permit
        self.cuts = set()
        self.joined = []

    def plan(self, q, g, cue, cash):
        self.head, self.suffix = None, set()
        decision = super().plan(q, g, cue, cash)
        if self.record['entry'] is not None:
            root = self.starts[self.entrance(g, cue, cash)]
            def read(term):
                possible = q.answers(bind(term, self.live))
                assert len(possible) == 1
                return next(iter(possible))
            self.head = self.entries[id(follow(root, read))]
        return decision

    def value(self, items, cash, make, g, cue, table, offers=None):
        if not self.plain and self.phase == 'settle' and self.head is not None:
            mask = sum(1 << i for i in items)
            fee, ops = self.commands(mask, cash, g, cue, make)
            root = self.tails.get((mask, cash-fee+self.p.C.BONUS*bool(ops)))
            leaf = follow(root, lambda p: table[items[p[0]], items[p[1]]])
            if leaf is not None:
                tail = self.ends[id(leaf)]
                self.suffix.add(tail)
                if self.permit is not None and (self.head, tail) not in self.permit:
                    self.cuts.add(self.t)
                    # Only disallow this connection. Existing paid product stays.
                    raise Unformed('new combination removed in this control')
        return super().value(items, cash, make, g, cue, table, offers)

    def select(self, *args):
        result = super().select(*args)
        self.joined.append([(self.head, k) for k in sorted(self.suffix)])
        if self.record['closed']:
            assert self.joined[-1] and self.head is not None
        return result


def study():
    base = Path(__file__).resolve().parents[3]
    report = base/'results/published/v_gob_residual_20261213.json'
    data = json.loads(report.read_bytes())
    for name, expected in data['sources'].items():
        source = (Path(__file__).parent if name.endswith('.py') else report.parent)/name
        assert sha256(source.read_bytes()).hexdigest() == expected
    counts, examples, summary = Counter(), {}, {}
    with archive(module) as m:
        C = m.C
        for world, cases in groupby(data['rows'], key=lambda x: x['world']):
            block = list(cases)
            sources, tests = block[:72], block[72:]
            assert all(x['seed'] < 27208 for x in sources)
            assert all(x['seed'] >= 27208 for x in tests)
            schedules = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows']
                         for s in range(27200, 27216)}
            lib = None
            for x in sources:
                a = build(C, x, 'teacher')
                if lib is None:
                    lib = a.contract(), a.freeze()
                a.share(*lib)
                a.p.play(schedules[x['seed']], makers=a)
            blob = pack(a)
            assert sha256(blob).hexdigest() == data['packages'][world]['sha256']
            lib = pickle.loads(blob)  # process-local round trip
            index = number(lib[1][0]), number(lib[1][1])
            def replay(x, permit=None):
                a = Cross(build(C, x, 'frozen'), lib, index, permit)
                return a, a.p.play(schedules[x['seed']], makers=a)

            seen, starts, ends = set(), {}, {}
            complete_starts, complete_ends = set(), set()
            prior_keep, at_receipt = defaultdict(set), defaultdict(set)
            readouts = defaultdict(set)
            donor = {}
            def leaves(node):
                if node.ask is None:
                    yield node
                for child in node.edges.values():
                    yield from leaves(child)
            normalized = {index[1][id(v)]: v.result for root in lib[1][1].values()
                          for v in leaves(root)}
            def origin(x, t):
                return {**{k: x[k] for k in ('world', 'seed', 'law', 'start')}, 't': t}
            for x in sources:
                a, _ = replay(x)
                for t, links in enumerate(a.joined):
                    # Count even partial use before fallback, making novelty harder.
                    if a.records[t]['entry'] is not None and links:
                        starts.setdefault(links[0][0], origin(x, t))
                    for p, v in links:
                        seen.add((p, v))
                        ends.setdefault(v, origin(x, t))
                        if a.records[t]['closed']:
                            complete_starts.add(p)
                            complete_ends.add(v)
                            prior_keep[p].add(a.log[t]['keep'])
                            at_receipt[p, a.log[t]['receipt']].add(a.log[t]['keep'])
                            readouts[p].add(normalized[v])
                            donor.setdefault((p, a.log[t]['receipt']), (x, t))
            world_stats = Counter()
            for x in tests:
                a, flow = replay(x)
                cut, alternate = replay(x, seen)
                assert alternate == flow and cut.log == a.log, x
                assert a.stats['closed'] == x['modes']['frozen']['closed']
                world_stats.update(streams=1, steps=len(a.log), paid=x['modes']['frozen']['paid'],
                                   paid_answer=a.stats['paid_closed_answer'],
                                   fallback_after_cut=cut.stats['fallback_tail'],
                                   fallback_before_cut=a.stats['fallback_tail'])
                for t, (r, s, e, links) in enumerate(zip(a.records, a.log, flow['trace'],
                                                        a.joined, strict=True)):
                    active, answer = bool(s['parents']), bool(e['ops'])
                    world_stats['active_late'] += active and t >= 24
                    world_stats['active_t0'] += active and t == 0
                    if active and r['closed']:
                        world_stats['active_closed'] += 1
                        world_stats['active_closed_late'] += t >= 24
                        world_stats['active_closed_after_start'] += t > 0
                        world_stats['active_closed_t0'] += t == 0
                        world_stats['produced_then_used'] += any(born == t for born, _ in s['writes'])
                        world_stats['produced_then_parent'] += any(t in (other['parents'] or ())
                                                              for other in a.log[t+1:])
                        world_stats['changed_prediction'] += None not in s['counts'] and s['receipt'] not in s['counts']
                    if not r['closed']:
                        continue
                    new = [p for p in links if p not in seen]
                    assert bool(new) == (t in cut.cuts) == (not cut.records[t]['closed'])
                    world_stats['closed'] += 1
                    if not new:
                        continue
                    isolated = all(p in starts and v in ends for p, v in new)
                    world_stats['new'] += 1
                    world_stats['new_both_seen'] += isolated
                    world_stats['new_work'] += active or answer
                    world_stats['new_active'] += active
                    world_stats['new_active_answer'] += active and answer
                    world_stats['new_active_both_seen'] += active and isolated
                    world_stats['new_active_answer_both_seen'] += active and isolated and answer
                    world_stats['new_active_used'] += active and any(born == t for born, _ in s['writes'])
                    world_stats['new_active_after_start'] += active and t > 0
                    p, v = new[0]
                    both = all(i in complete_starts and j in complete_ends for i, j in new)
                    world_stats['new_complete_origins'] += both
                    world_stats['new_with_prior_head'] += bool(prior_keep[p])
                    world_stats['different_readout'] += bool(prior_keep[p]) and any(
                        normalized[j] not in readouts[i] for i, j in new)
                    world_stats['different_keep'] += bool(prior_keep[p]) and s['keep'] not in prior_keep[p]
                    matches = at_receipt[p, s['receipt']]
                    world_stats['same_receipt'] += bool(matches)
                    world_stats['different_keep_same_receipt'] += bool(matches) and s['keep'] not in matches
                    if matches and s['keep'] not in matches:
                        original, k = donor[p, s['receipt']]
                        old, old_flow = replay(original)
                        examples['different_keep_'+str(counts['different_keep_same_receipt']+
                                                       world_stats['different_keep_same_receipt'])] = dict(
                            old={**origin(original, k), 'action': sample(old, old_flow, k)},
                            current={**origin(x, t), 'action': sample(a, flow, t)},
                            old_keeps=sorted(matches), new_links=new, both=both)
                    if active and answer:
                        key = 'two_donors' if isolated else 'other_new'
                        if key not in examples or (examples[key]['t'] == 0 and t > 0):
                            p, v = new[0]
                            examples[key] = dict(**origin(x, t), action=sample(a, flow, t),
                                                 head_origin=starts.get(p), tail_origin=ends.get(v),
                                                 new_links=new, cut_at_post=cut.records[t]['post_misses'],
                                                 prior_keep=sorted(prior_keep[p]),
                                                 same_receipt_keep=sorted(matches))
            assert pickle.dumps(lib, protocol=5) == blob
            counts.update(world_stats)
            summary[world] = dict(world_stats, observed_pairs=len(seen))
            print(world, counts['new_active'], flush=True)
            C.Planner.solve.cache_clear()
    return dict(counts=counts, examples=examples, worlds=summary,
                experiment_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                input_sha256=sha256(report.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    result = study()
    with out.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(result['counts'])

