import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.witness.v_gob.action_domains import Direct
from scripts.witness.v_gob.condition_discovery import (
    Effects,
    Intervention,
    defeats,
    discover,
    first,
    thaw,
)
from scripts.witness.v_gob.condition_inquiry import paired
from scripts.witness.v_gob.domain_study import Sites, archive, environment, module
from scripts.witness.v_gob.purpose import Purpose
from scripts.witness.v_gob.residual_store import BASE, Missing, Strict, load, tup
from scripts.witness.v_gob.residual_study import build


GUARDS = BASE / 'v_gob_condition_guards_20261213.json'
DISCOVERY = BASE / 'v_gob_condition_discovery_20261213.json'
METHODS = BASE / 'v_gob_residual_methods_20261213.json'
RESIDUAL = BASE / 'v_gob_residual_20261213.json'


@pytest.fixture(scope='module')
def world():
    with archive(module) as m:
        try:
            yield m.C
        finally:
            m.C.Planner.solve.cache_clear()


@pytest.fixture(scope='module')
def bundles():
    guards = json.loads(GUARDS.read_bytes())
    discovery = json.loads(DISCOVERY.read_bytes())
    methods = json.loads(METHODS.read_bytes())['methods']
    residual = json.loads(RESIDUAL.read_bytes())['rows']
    return guards, discovery, methods, residual


def schedule(C, key):
    w = key['world']
    return C.run(C.Planner(w, 'cold'), w, 'cold', key['seed'])['rows']


def prohibit(*args, **kwargs):
    raise AssertionError('solver or route enumeration entered during sealed execution')


def cut_search(patch, actor):
    patch.setattr(Direct, 'plan', prohibit)
    patch.setattr(Direct, 'price', prohibit)
    patch.setattr(Purpose, 'value', prohibit)
    patch.setattr(actor.uses, 'answer', prohibit)
    patch.setattr(actor.uses, 'future', prohibit)
    patch.setattr(actor.uses, 'routes', {})
    patch.setattr(actor.p, 'paths', prohibit)


def test_joint_read_counterexample_beats_singleton_perturbation(world, bundles):
    _, _, methods, _ = bundles
    prior = load(methods['rich'])
    actor = build(world, dict(world='rich', seed=27200, law='cyclic', start=0), 'teacher')
    actor.plain = True
    effects = Effects(actor.uses)

    key = ((1, 2), 11, (True, 6), ((True, 6), (True, 5)))
    root = prior[1][0][key]
    g, cue = first(root).use[:2]
    actor.live = {1: 1, 2: 2}
    tables = effects.contest(key, g, cue)
    target = ((1, 2), True, 0)
    bad = list(defeats(tables, target[0]))

    trace = {
        (1, 2): 0,
        (2, 1): None,
        ((1, 2), 1): 1,
        (1, (1, 2)): 2,
        ((1, 2), 2): 0,
        (2, (1, 2)): 1,
    }
    assert len(trace) == 6

    def eval_choice(edited):
        def ask(k):
            return edited.get(k)
        winner = max(tables, key=lambda a: Direct.price(actor, a, Intervention(ask), g, cue, 11))
        return winner, True, 0

    assert eval_choice(trace) == target

    # Even allowing unread queries outside trace to vary arbitrarily,
    # bad contains only one singleton trace-difference: (0,).
    keys = tuple(trace)
    singleton_diffs = {
        tuple(i for i, k in enumerate(keys) if k in cell and trace[k] not in cell[k])
        for cell in bad
    }
    assert {d for d in singleton_diffs if len(d) == 1} == {(0,)}

    # Jointly editing trace indices (1, 3) (with unread (2, 1) follow-ups completed)
    # flips the optimal action order (1, 2) -> (2, 1).
    joint = dict(trace)
    joint[(2, 1)] = 0
    joint[(1, (1, 2))] = None
    joint[(1, (2, 1))] = 2
    joint[(2, (2, 1))] = 1
    assert eval_choice(joint) == ((2, 1), True, 0)

    guard, failures = discover(trace, bad, lambda e: eval_choice(e) != target)
    assert guard == (((1, 2), 0), ((2, 1), None))
    assert (0,) in failures and (1, 3) in failures


def test_passive_and_singleton_weak_guards_fail_on_held_out_cuts(world, bundles):
    _, discovery, _, _ = bundles
    wc = discovery['weak_control']
    assert wc['entry_passive_wrong'] == 151 and wc['tail_passive_wrong'] == 168
    assert wc['entry_single_wrong'] == 14 and wc['tail_single_wrong'] == 3

    for kind, expected_actual in (
        ('entry_passive', ((2, 1), True, 0)),
        ('entry_single', (None, True, 0)),
    ):
        ex = discovery['weak_examples'][kind]
        case = ex['case']
        ref = build(world, case, 'direct')
        ref.p.play(schedule(world, case), makers=ref)
        step = ref.log[ex['t']]
        assert step['before'] == 1
        positions = {h: s for s, h in ex['live']}
        actual_tpl = None if step['parents'] is None else tuple(positions[h] for h in step['parents'])
        assert (actual_tpl, step['shared'], step['split']) == expected_actual == tup(ex['actual'])
        assert all(tup(t) != expected_actual for t in ex['targets'])


def test_broadened_branch_executes_late_paid_composition_with_solver_removed(world, bundles, monkeypatch):
    guards, _, methods, _ = bundles
    prior = load(methods['uniform'])
    raw = tup(guards['methods']['uniform'])
    equal_lib = thaw(raw, prior[1][2], True)
    wide_lib = thaw(raw, prior[1][2], False)

    key = dict(world='uniform', seed=27210, law='dihedral', start=2)
    rows = schedule(world, key)
    ref = build(world, key, 'direct')
    expected = ref.p.play(rows, makers=ref)

    for lib, hit_24 in ((prior, False), (equal_lib, False), (wide_lib, True)):
        actor = build(world, key, 'frozen')
        actor.share(*lib)
        select = actor.select

        def guarded_select(t, *args, _actor=actor, _select=select, _hit=hit_24):
            if t == 24 and _hit:
                with monkeypatch.context() as m:
                    cut_search(m, _actor)
                    m.setattr(_actor, 'sealed', True)
                    return _select(t, *args)
            return _select(t, *args)

        actor.select = guarded_select
        assert actor.p.play(rows, makers=actor) == expected
        assert actor.log == ref.log
        assert actor.records[24]['closed'] is hit_24
        assert actor.log[24]['parents'] == (12, 18) and actor.log[24]['receipt'] == 1


def test_strict_runner_completes_stream_where_original_aborts(world, bundles, monkeypatch):
    guards, discovery, methods, residual = bundles
    by_key = {(x['world'], x['seed'], x['law'], x['start']): x for x in residual}
    chosen = None
    for c in discovery['cases']:
        k = (c['world'], c['seed'], c['law'], c['start'])
        old_closed = by_key[k]['modes']['frozen']['closed']
        if old_closed < 48 and old_closed + len(c['extra']) == 48:
            trial_ref = build(world, c, 'direct')
            trial_ref.p.play(schedule(world, c), makers=trial_ref)
            if any(r['parents'] for r in trial_ref.log):
                chosen = c, old_closed
                break
    assert chosen is not None
    case, _ = chosen
    w, seed, law, start = case['world'], case['seed'], case['law'], case['start']
    first_miss = min(case['extra'])

    prior = load(methods[w])
    wide_lib = thaw(tup(guards['methods'][w]), prior[1][2], False)
    rows = schedule(world, case)
    ref = build(world, case, 'direct')
    expected = ref.p.play(rows, makers=ref)

    def run_strict(lib):
        sites = Sites(world, w, (0, 1, 2), grow=True)
        sites.paths = prohibit
        iface = SimpleNamespace(p=sites, tasks=tuple(product(world.S.TARGETS, world.S.CUES)))
        initial = [i for i in range(3) if i != start]
        actor = Strict(iface, initial, {t: (start + t // 6) % 3 for t in range(6, 48, 6)},
                       environment(seed, law, initial), mode='frozen')
        actor.share(*lib)
        with monkeypatch.context() as m:
            m.setattr(Direct, 'plan', prohibit)
            m.setattr(Direct, 'price', prohibit)
            m.setattr(Purpose, 'value', prohibit)
            out = sites.play(rows, makers=actor)
        return out, actor

    with pytest.raises(Missing):
        run_strict(prior)

    out, actor = run_strict(wide_lib)
    assert first_miss < 48
    assert actor.stats['closed'] == 48
    assert out == expected and actor.log == ref.log
    assert any(r['parents'] for r in actor.log)


def test_objection_guided_inquiry_reduces_worst_objections_and_saves_payment(world, bundles):
    guards, _, methods, _ = bundles
    prior = load(methods['uniform'])
    wide_lib = thaw(tup(guards['methods']['uniform']), prior[1][2], False)

    case = dict(world='uniform', seed=27211, law='unstructured', start=2)
    rows = schedule(world, case)
    ref = build(world, case, 'direct')
    goal = ref.p.play(rows, makers=ref), ref.log

    counts, fork = paired(world, case, rows, wide_lib, goal)
    assert counts['changed'] == 1 and counts['different_plan'] == 1
    assert fork is not None and fork['t'] == 45
    assert fork['before']['width'] == 12 and fork['before']['prior'] == 5
    assert fork['before']['old'] == (44, 43) and fork['before']['trial'] == (44, 30)
    assert fork['before']['price_old'][:2] == (5, 4)
    assert fork['before']['price_trial'][:2] == (3, 4)
    assert fork['net_cert'] == 0 and fork['net_cost'] == -2
    old_tail, new_tail = fork['paths']
    assert old_tail[1]['parents'] == (45, 30) and new_tail[1]['parents'] is None
