"""Recheck the original finite contracts, with the original query policy on a miss."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from ..v_gob import condition_discovery as cd
from ..v_gob.condition_study import BASE, REPORT, SOURCE, archive, build, hashes, load, module, tup
from ..v_gob.residual import Residual, Unformed, bind
from ..v_gob.condition_inquiry import Question, Inquiry
from .continuation import specialize


class Joint(Residual):
    # In the first arm, leave conflicts to the original solver. In the other
    # arms, resume from the same prices with the inherited public probe.
    resume = False
    probe = False
    def entrance(self, *args):
        self.key = super().entrance(*args)
        return self.key

    def enter(self, q, g, cue, cash):
        self.key = None
        try:
            return super().enter(q, g, cue, cash)
        except Unformed:
            if self.key not in self.tables:
                raise
            verdict, offers = specialize(q, self.live, self.tables[self.key], with_offers=True)
            self.record.update(joint=verdict.accepted, rejected=len(verdict.rejected))
            if not verdict.accepted:
                if not self.resume:
                    raise
                inquiry = Question(q.relations)
                inquiry.tick, inquiry.audit, inquiry.intervene = self.t, self.audit, self.probe
                prices = {(None if a is None else bind(a, self.live)):row for a,row in offers.items()}
                decision = inquiry.decide(prices, True)
                assert not decision[1]
                self.record['entry'] = -1
                return decision
            self.record['entry'] = -1
            act = verdict.program
            return (None if act is None else bind(act, self.live)), True, 0


def form(C, world, prior):
    # Reuse the intermediate prices already produced by cd.train. They are
    # reconstructed exclusively on the old formation split, before deployment.
    a = build(C, dict(world=world, seed=27200, law='cyclic', start=0), 'teacher')
    assert a.contract() == prior[0]
    effects = cd.Effects(a.uses)
    tables = {}
    for key, root in prior[1][0].items():
        if not key[-1]:
            continue
        g, cue = cd.first(root).use[:2]
        a.plain = True
        a.live = {s:s for s in key[0]}
        assert a.entrance(g, cue, key[1]) == key
        tables[key] = effects.contest(key, g, cue)
    return tables, effects.stats


def run():
    bundle = json.loads((BASE/'v_gob_condition_guards_20261213.json').read_bytes())
    if bundle['sources'] != hashes():
        raise ValueError('incompatible formation')
    old = json.loads(SOURCE.read_bytes())['methods']
    cases = json.loads(REPORT.read_bytes())['rows']
    tally, observations, worlds = Counter(), {}, {}
    with archive(module) as m:
        C = m.C
        for world, guards in bundle['methods'].items():
            tc = perf_counter()
            prior = load(old[world])
            tables, formed = form(C, world, prior)
            formation = perf_counter()-tc
            library = cd.thaw(tup(guards), prior[1][2])
            rows = {s:C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows']
                    for s in range(27208,27216)}
            totals = Counter()
            for case in cases:
                if case['world'] != world or case['seed'] not in rows:
                    continue
                idx = tuple(case[k] for k in ('world','seed','law','start'))
                schedule = rows[case['seed']]
                ref = build(C, case, 'direct')
                expected = ref.p.play(schedule, makers=ref), ref.log
                base = build(C, case, 'frozen')
                a = Joint(base.uses, list(base.live), base.losses, base.issue, mode='frozen')
                a.tables = tables
                for name, actor in [('old', base), ('joint', a)]:
                    actor.share(*library)
                    flow = actor.p.play(schedule, makers=actor)
                    assert (flow, actor.log) == expected, idx
                    totals[name+'_complete'] += all(r['closed'] for r in actor.records)
                totals.update(streams=1, steps=len(a.log), cost=flow['stats']['cost'],
                              cert=flow['stats']['cert'], reopens=a.relations.reopens)
                for probe in (False, True):
                    fresh = build(C, case, 'frozen')
                    arm = Joint(fresh.uses, list(fresh.live), fresh.losses, fresh.issue, mode='frozen')
                    arm.tables, arm.resume, arm.probe, arm.audit = tables, True, probe, []
                    arm.share(*library)
                    if probe:
                        other = build(C, case, 'frozen')
                        refq = Inquiry(other.uses, list(other.live), other.losses, other.issue, mode='frozen')
                        refq.intervene, refq.audit = True, []
                        refq.share(*library)
                        check = refq.p.play(schedule, makers=refq), refq.log
                    else:
                        check = expected
                    trace = arm.p.play(schedule, makers=arm)
                    assert (trace, arm.log) == check
                    name = 'probe' if probe else 'resume'
                    totals[name+'_paid_closed'] += arm.stats['closed_issue']
                    totals[name+'_complete'] += all(r['closed'] for r in arm.records)
                    totals[name+'_late'] += sum(
                        bool(x['parents']) and x['t'] >= 24 and r['closed']
                        for x,r in zip(arm.log,arm.records,strict=True))
                    totals[name+'_cert'] += trace['stats']['cert']
                    totals[name+'_cost'] += trace['stats']['cost']
                    totals[name+'_different'] += arm.log != ref.log
                    totals[name+'_resumed'] += len(arm.audit)
                for x, r, prev in zip(a.log, a.records, base.records, strict=True):
                    assert prev['closed'] <= r['closed']
                    paid = bool(x['parents'])
                    if 'joint' in r:
                        assert r['joint'] == x['shared'] and prev['entry'] is None
                        totals['new_entry'] += r['joint']
                        totals['robust_fallback'] += not r['joint']
                        totals['earlier_rejected'] += r['rejected']
                        totals['new_whole'] += r['closed']
                        observations[idx+(x['t'],)] = (r['joint'], r['closed'], x['shared'])
                    if paid:
                        totals['paid'] += 1
                        for name, rec in [('old',prev),('joint',r)]:
                            totals[name+'_paid_closed'] += rec['closed']
                            if x['t'] >= 24:
                                totals[name+'_late_paid_closed'] += rec['closed']
                        totals['late_paid'] += x['t'] >= 24
            C.Planner.solve.cache_clear()
            tally.update(totals)
            worlds[world] = dict(totals=totals, formed=formed, keys=len(tables),
                                 seconds=formation, cells=sum(len(v) for t in tables.values() for v in t.values()))
            print(world, totals, flush=True)
    # No old cut labels or outcomes were given to the public policy.
    old_cuts = json.loads((BASE/'lifecore_assembly_audit_20261213.json').read_bytes())['held_out']['missed']['cuts']
    cross = Counter()
    for row in old_cuts:
        idx = tuple(row[k] for k in ('world','seed','law','start','t'))
        accepted, closed, shared = observations[idx]
        assert shared == row['common']
        tag = 'already' if row['cover'] in ('one_box','same_program_union') else ('gap' if shared else 'conflict')
        cross[tag] += 1
        cross[tag+'_hit'] += accepted
        cross[tag+'_whole'] += closed
    assert tally['streams'] == 360 and len(old_cuts) == 67
    return dict(totals=tally, archived_cuts=cross, worlds=worlds,
                files={f.name:sha256(f.read_bytes()).hexdigest() for f in
                       [Path(__file__),Path(__file__).with_name('continuation.py'),SOURCE,REPORT,
                        BASE/'lifecore_assembly_audit_20261213.json',BASE/'v_gob_condition_guards_20261213.json']})


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    result=run()
    print(result['totals'],result['archived_cuts'])
    with Path(sys.argv[1]).open('x', encoding='utf8') as out:
        json.dump(result, out, indent=2)

