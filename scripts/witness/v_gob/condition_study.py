"""Same formation and held-out schedules as residual_study, in separate processes."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from .condition_discovery import train, thaw
from .condition_inquiry import paired
from .action_domains import Read
from .residual import bind, Residual
from .residual_store import (BASE, REPORT, Strict, Missing, archive, build, disabled,
                             environment, load, module, Sites, tup)


SOURCE = BASE / 'v_gob_residual_methods_20261213.json'


def hashes():
    paths = [SOURCE, REPORT] + [Path(__file__).with_name(x+'.py') for x in (
        'condition_discovery', 'condition_inquiry', 'residual', 'action_domains', 'purpose',
        'local_relations', 'residual_store', 'placement')]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


def form():
    old = json.loads(SOURCE.read_bytes())['methods']
    # Formation reads only the previously archived methods, no evaluation streams.
    fit, details, shadows = {}, {}, {}
    with archive(module) as m:
        for w, frozen in old.items():
            start = perf_counter()
            actor = build(m.C, dict(world=w, seed=27200, law='cyclic', start=0), 'teacher')
            fit[w], stats, examples, shadows[w] = train(actor, load(frozen))
            details[w] = dict(stats=stats, examples=examples, wall=perf_counter()-start)
            print(w, details[w]['wall'], stats['entry_joint'], flush=True)
    return dict(schema=1, sources=hashes(), methods=fit, formation=details, audit=shadows)


def save(target, data):
    with target.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, separators=(',', ':'))


def shadow(a, controls, counter, examples, case):
    """On single-history cuts ask what the two weaker rules would allow.

    Match every rule (even when several disagree), count cuts once per
    control. No weak rule can affect a choice. Read a fresh query view.
    """
    from .action_domains import Queries

    def inspect(phase, key, actual, q, slots):
        if q.d.count[q.root] != 1:
            return
        counter[phase + '_singleton'] += 1
        rows = controls[phase].get(key, ())
        if not rows:
            return
        observer = Queries(q.relations)
        query = Read(observer, observer.root)

        def answer(term):
            return query[bind(term, slots)]

        for label, choices in rows:
            matched = False
            tag = phase + '_' + label
            for guard, targets in choices:
                if all(answer(term) == expected for term, expected in guard):
                    matched = True
                    if any(effect != actual for effect in targets):
                        counter[tag + '_wrong'] += 1
                        examples.setdefault(tag, dict(case=case, t=len(a.log), key=key,
                            guard=guard, targets=targets, actual=actual, live=list(slots.items())))
                        break
            counter[tag + '_matches'] += int(matched)

    plan, retain = a.plan, a.retain

    def preview(q, g, cue, cash):
        decision = plan(q, g, cue, cash)
        act, common, split = decision
        positions = {v: k for k, v in a.live.items()}
        proxy = SimpleNamespace(p=a.p, live=a.live, commands=a.uses.answer)
        key = Residual.entrance(proxy, g, cue, cash)
        action = None if act is None else bind(act, positions)
        inspect('entry', key, (action, common, split), q, a.live)
        return decision

    def settle(q, g, cue, cash, made):
        if q.d.count[q.root] == 1:
            offers = {}
            a.value(a.live, cash, made, g, cue, Read(q, q.root), offers)
            mask = sum(1 << i for i in a.live)
            fee, ops = a.uses.answer(mask, cash, g, cue, made)
            key = mask, cash-fee+a.p.C.BONUS*bool(ops)
            cost = fee + made*a.p.gate
            actual = tuple((k, v[1], v[2], v[3]+cost) for k, v in offers.items())
            inspect('tail', key, actual, q, a.live)
        return retain(q, g, cue, cash, made)

    a.plan, a.retain = preview, settle


def strict(C, case, lib, rows):
    world, seed, law, start = (case[k] for k in ('world', 'seed', 'law', 'start'))
    sites = Sites(C, world, (0, 1, 2), grow=True)
    sites.paths = disabled
    iface = SimpleNamespace(p=sites, tasks=tuple(product(C.S.TARGETS, C.S.CUES)))
    live = [i for i in range(3) if i != start]
    a = Strict(iface, live, {t: (start+t//6) % 3 for t in range(6, 48, 6)},
               environment(seed, law, live), mode='frozen')
    a.share(*lib)
    try:
        flow = sites.play(rows, makers=a)
    except Missing:
        return len(a.log), None
    return len(a.log), (flow, a.log)


def test_sealed(bundle):
    if bundle['schema'] != 1 or bundle['sources'] != hashes():
        raise ValueError("formation sources differ")
    previous = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    total, details, examples, changes = {}, {}, {}, []
    inquiry, forks, ablation, mistakes = Counter(), [], Counter(), {}
    for name in ('original', 'equal', 'wide'):
        total[name] = Counter()
    with archive(module) as m:
        C = m.C
        for w, guards in bundle['methods'].items():
            prior = load(old[w])
            weak = {phase: dict(tup(v)) for phase, v in bundle['audit'][w].items()}
            compile_start = perf_counter()
            libs = dict(original=prior, equal=thaw(tup(guards), prior[1][2], True),
                        wide=thaw(tup(guards), prior[1][2]))
            compile_wall = perf_counter() - compile_start
            cases = [r for r in previous if r['world'] == w and r['seed'] >= 27208]
            inputs = {s: C.run(C.Planner(w, 'cold'), w, 'cold', s)['rows']
                      for s in range(27208, 27216)}
            stats = {k: Counter() for k in libs}
            for i, case in enumerate(cases):
                rows = inputs[case['seed']]
                ref = build(C, case, 'direct')
                key = {k: case[k] for k in ('world', 'seed', 'law', 'start')}
                shadow(ref, weak, ablation, mistakes, key)
                goal = ref.p.play(rows, makers=ref), ref.log
                counts, trial = paired(C, case, rows, libs['wide'], goal)
                inquiry.update(counts)
                if trial:
                    forks.append(dict(**key, **trial))
                order = list(libs)
                offset = i % len(order)
                saved = {}
                for k in order[offset:]+order[:offset]:
                    lib = libs[k]
                    a = build(C, case, 'frozen')
                    a.share(*lib)
                    start = perf_counter()
                    flow = a.p.play(rows, makers=a)
                    s = stats[k]
                    s['play_seconds'] += perf_counter()-start
                    assert (flow, a.log) == goal, (key, k)
                    if k == 'original':
                        assert a.stats['closed'] == case['modes']['frozen']['closed']
                    s.update(streams=1, steps=len(a.log), complete=int(a.stats['closed'] == 48),
                             cert=flow['stats']['cert'], cost=flow['stats']['cost'],
                             reopens=a.relations.reopens)
                    saved[k] = a.records
                    for x, r, step in zip(a.log, a.records, flow['trace'], strict=True):
                        paid, old_enough = bool(x['parents']), x['t'] >= 24
                        s['entry'] += r['entry'] is not None
                        s['post'] += not r['post_misses']
                        s['closed'] += r['closed']
                        s['paid'] += paid
                        s['paid_closed'] += paid and r['closed']
                        s['paid_success'] += paid and bool(step['ops']) and r['closed']
                        s['late_paid'] += paid and old_enough
                        s['late_paid_closed'] += paid and old_enough and r['closed']
                        s['paid_entry'] += paid and r['entry'] is not None
                        s['paid_post'] += paid and not r['post_misses']
                        s['reopened_closed'] += r['reopen'] and r['closed']
                        s['multiple_closed'] += x['before'] > 1 and r['closed']
                    if k == 'wide':
                        n, out = strict(C, case, lib, rows)
                        assert n == next((r['t'] for r in a.records if not r['closed']), 48)
                        assert (out is None and n < 48) or out == goal
                        s['strict_prefix'] += n
                        s['strict_complete_paid'] += n == 48 and any(x['parents'] for x in a.log)
                        s['strict_complete_cert'] += n == 48 and bool(flow['stats']['cert'])
                deltas = []
                for t, x in enumerate(ref.log):
                    hit = [saved[k][t]['closed'] for k in libs]
                    assert hit == sorted(hit)
                    if not hit[0] and hit[-1]:
                        deltas.append(t)
                        if x['parents'] and t >= 24:
                            kind = 'equality' if hit[1] else 'broadened'
                            examples.setdefault(kind, dict(**key, t=t, entry_before=saved['original'][t],
                                step=goal[0]['trace'][t], parents=x['parents'], receipt=x['receipt'],
                                keep=x['keep'], width=x['before']))
                changes.append(dict(**key, extra=deltas))
            for k in libs:
                total[k].update(stats[k])
            details[w] = dict(counts=stats, compiled_seconds=compile_wall)
            C.Planner.solve.cache_clear()
    assert total['wide']['streams'] == 360 and total['original']['paid_closed'] == 426
    return dict(totals=total, by_world=details, cases=changes, late_examples=examples,
                weak_control=ablation, weak_examples=mistakes, active=inquiry, forks=forks,
                rules_bytes=len(json.dumps(bundle['methods'], separators=(',', ':')).encode()),
                origin_bytes=SOURCE.stat().st_size,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('form', 'check'))
    p.add_argument('bundle', type=Path)
    p.add_argument('--report', type=Path)
    args = p.parse_args()
    if args.mode == 'form':
        save(args.bundle, form())
    else:
        if not args.report:
            p.error('check requires --report')
        blob = args.bundle.read_bytes()
        bundle = json.loads(blob)
        result = test_sealed(bundle)
        result.update(bytes=len(blob), sha256=sha256(blob).hexdigest(),
                      formation=bundle['formation'], sources=hashes())
        save(args.report, result)
        print(result['totals'])

