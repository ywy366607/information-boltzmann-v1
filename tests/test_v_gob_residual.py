from pathlib import Path
import json
import pickle

import pytest

from scripts.witness.v_gob.action_domains import Direct
from scripts.witness.v_gob.domain_study import archive, module
from scripts.witness.v_gob.purpose import Purpose
from scripts.witness.v_gob.residual import Unformed
from scripts.witness.v_gob.residual_study import build, pack


@pytest.fixture(scope='module')
def world():
    with archive(module) as m:
        try:
            yield m.C
        finally:
            m.C.Planner.solve.cache_clear()


def schedule(C, key):
    w = key['world']
    return C.run(C.Planner(w, 'cold'), w, 'cold', key['seed'])['rows']


def prohibit(*args, **kwargs):
    raise AssertionError('attempt to re-solve a retained branch')


def cut_search(patch, actor):
    patch.setattr(Direct, 'plan', prohibit)
    patch.setattr(Direct, 'price', prohibit)
    patch.setattr(Purpose, 'value', prohibit)
    patch.setattr(actor.uses, 'answer', prohibit)
    patch.setattr(actor.uses, 'future', prohibit)
    patch.setattr(actor.uses, 'routes', {})
    patch.setattr(actor.p, 'paths', prohibit)


def test_rebind_after_refutation_with_solver_removed(world, monkeypatch):
    key = dict(world='uniform', seed=27201, law='dihedral', start=0)
    rows = schedule(world, key)
    actor = build(world, key, 'woven')
    baseline = build(world, key, 'direct')
    expected = baseline.p.play(rows, makers=baseline)
    select = actor.select

    def use(t, *args):
        if t != 36:
            return select(t, *args)
        with monkeypatch.context() as m:
            cut_search(m, actor)
            m.setattr(actor, 'sealed', True)
            return select(t, *args)

    actor.select = use
    assert actor.p.play(rows, makers=actor) == expected
    assert actor.log == baseline.log
    assert actor.records[18]['composed'] and actor.records[18]['reopen']
    assert actor.log[18]['counts'] == {0: 1} and actor.log[18]['receipt'] == 2
    assert actor.records[36]['entry'] == 18 and actor.records[36]['pre_reopen'] == 1
    assert actor.log[36]['parents'] == (24, 31) and actor.log[36]['receipt'] == 0
    assert expected['trace'][18]['ops'] != expected['trace'][36]['ops']


def test_enter_after_paid_issue_and_erase_the_whole_entrance(world, monkeypatch):
    # Only data is transferred. Donor, recipient, and the reference have
    # independent environments, receipt diagrams and live constructors.
    report = (Path(__file__).resolve().parents[1] /
              'results/published/v_gob_residual_20261213.json')
    cases = json.loads(report.read_bytes())['rows']
    lib = None
    for x in cases:
        if x['world'] != 'rich' or x['seed'] >= 27208:
            continue
        a = build(world, x, 'teacher')
        if lib is None:
            lib = a.contract(), a.freeze()
        a.share(*lib)
        a.p.play(schedule(world, x), makers=a)
    blob = pack(a)
    key = dict(world='rich', seed=27208, law='dihedral', start=2)
    rows = schedule(world, key)
    actor = build(world, key, 'frozen')
    actor.share(*pickle.loads(blob))
    baseline = build(world, key, 'direct')
    expected = baseline.p.play(rows, makers=baseline)
    select, issue, retain = actor.select, actor.issue, actor.retain
    charged = []

    def once(t, parents):
        charged.append(t)
        return issue(t, parents)

    def middle(q, g, cue, cash, made):
        if actor.t != 8:
            return retain(q, g, cue, cash, made)
        assert actor.live[1] == 8 and made == 1
        with monkeypatch.context() as m:
            m.setattr(actor, 'starts', {})
            m.setattr(actor, 'plan', prohibit)
            m.setattr(actor, 'issue', prohibit)
            m.setattr(actor.relations, 'observe', prohibit)
            return retain(q, g, cue, cash, made)

    def use(t, *args):
        if t != 8:
            return select(t, *args)
        with monkeypatch.context() as m:
            cut_search(m, actor)
            return select(t, *args)

    actor.select, actor.issue, actor.retain = use, once, middle
    assert actor.p.play(rows, makers=actor) == expected
    assert actor.log == baseline.log
    assert actor.records[8]['closed'] and actor.log[8]['parents'] == (0, 7)
    assert [h for h, op in actor.log[8]['writes']] == [8, 8]
    assert charged.count(8) == 1 and len(charged) == len(set(charged))
    assert pack(actor) == blob
    other = build(world, dict(key, world='scarce'), 'frozen')
    with pytest.raises(ValueError):
        other.share(*pickle.loads(blob))


def test_interval_on_every_archived_task_and_budget(world):
    checked = 0
    for w in ('rich', 'expensive'):
        a = build(world, dict(world=w, seed=27200, law='cyclic', start=2), 'woven')
        for g, cue in a.uses.tasks:
            for rights in range(8):
                for original_make in (0, 1):
                    for funds in (world.CAP, 1):
                        a.code.clear()
                        a.sealed = False
                        a.commands(rights, funds, g, cue, original_make)
                        a.sealed = True
                        for tools in range(8):
                            for cash in range(world.CAP+1):
                                for make in (0, 1):
                                    try:
                                        got = a.commands(tools, cash, g, cue, make)
                                    except Unformed:
                                        continue
                                    assert a.uses.answer(tools, cash, g, cue, make) == got
                                    checked += 1
    assert checked > 10000


def test_widening_never_installs_a_hypothetical_product(world):
    key = dict(world='uniform', seed=27210, law='dihedral', start=2)
    rows = schedule(world, key)
    original = build(world, key, 'direct')
    expected = original.p.play(rows, makers=original)
    for mode in ('woven', 'erase', 'tick', 'separate'):
        actor = build(world, key, mode)
        assert actor.p.play(rows, makers=actor) == expected
        assert actor.log == original.log
        assert actor.log[39]['after'] == 479 and actor.log[39]['receipt'] == 2
        assert actor.log[40]['parents'] == (36, 39)


def test_frozen_decision_depends_on_one_repair_read_and_changes_later_life(world):
    from scripts.witness.v_gob.residual_read_cut import replay
    from scripts.witness.v_gob.residual_store import BASE, load

    payload = json.loads((BASE/'v_gob_residual_methods_20261213.json').read_bytes())
    library = load(payload['methods']['rich'])
    case = dict(world='rich', seed=27204, law='cyclic', start=0)
    args = world, case, library, 7, schedule(world, case)
    a, normal, original = replay(*args)
    b, altered, changed = replay(*args, omit=(1, 2))
    assert a.records[7]['closed'] and b.records[7]['closed']
    assert normal['trace'][:8] == altered['trace'][:8]
    assert dict(original['scores'])[1, 2][2] == 39
    assert dict(changed['scores'])[1, 2][2] == 15
    assert a.log[7]['keep'] == (1, 2) and b.log[7]['keep'] == (0, 2)
    assert normal['trace'][9]['answer'] == 0 and altered['trace'][9]['answer'] is None


def test_without_search_from_start_to_end(world, monkeypatch):
    from itertools import product
    from types import SimpleNamespace
    from scripts.witness.v_gob.residual_store import BASE, Strict, Sites, environment, load

    payload = json.loads((BASE/'v_gob_residual_methods_20261213.json').read_bytes())
    w, s, b = 'rich', 27208, 2
    sites = Sites(world, w, (0, 1, 2), grow=True)
    args = dict(world=w, seed=s, start=b, law='cyclic')
    rows = schedule(world, args)
    iface = SimpleNamespace(p=sites, tasks=tuple(product(world.S.TARGETS, world.S.CUES)))
    a = Strict(iface, [0, 1], {t: (b+t//6) % 3 for t in range(6, 48, 6)},
               environment(s, 'cyclic', [0, 1]), mode='frozen')
    a.share(*load(payload['methods'][w]))
    monkeypatch.setattr(Direct, 'plan', prohibit)
    monkeypatch.setattr(Purpose, 'value', prohibit)
    monkeypatch.setattr(sites, 'paths', prohibit)
    out = sites.play(rows, makers=a)
    assert a.stats['closed'] == 48 and out['stats']['cert'] == 11
    assert any(row['parents'] for row in a.log)
