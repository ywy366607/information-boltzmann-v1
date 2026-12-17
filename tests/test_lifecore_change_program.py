"""Executable contracts for the native paid operator consumer."""
import json
from itertools import product

import pytest

from scripts.witness.lifecore_kernel.change_program import (
    ID, apply, bind, compile_word, encode, packet_binding, projected_rule, recover_generator, reopen,
)
from scripts.witness.lifecore_kernel.change_program_study import check
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter
from test_lifecore_phase6_cumulative import runtime


@pytest.mark.parametrize("block,rules", [(0, {0: (1,-1,0)}), (1, {0:(0,0,0),1:(1,0,-1)})])
def test_automatic_change_and_transport(block, rules):
    meter = ComputeMeter(10**7)
    for length in range(1, 5):
        for word in product(rules, repeat=length):
            frozen = compile_word(word, rules, 8, meter)
            moved = reopen(frozen, rules, 8, meter)
            assert moved == compile_word(word, rules, None, meter)
            extracted = recover_generator(moved, word, meter)
            for d in set(word):
                recovered = {tuple(row[:-1]): row[-1] for row in extracted[str(d)]}
                assert recovered == compile_word([d], rules, None, meter)
                # The actual consumer of the newly recovered rule can be
                # another method, with no copy of the old compilation trace.
                assert apply(recovered, moved, meter) == compile_word(word+(d,), rules, None, meter)
            assert bind(moved, 8) == frozen
            for n in (1, 3):
                value = bind(moved, n)
                if not block or n == 1:
                    check(value, n, word, block)
                if len(set(word)) == 1:
                    assert tuple(projected_rule(value, word, n, rules[word[0]])) == rules[word[0]]
            left = compile_word(word[:1], rules, None, meter)
            right = compile_word(word[1:], rules, None, meter)
            assert apply(right, left, meter) == moved
            assert apply(moved, ID, meter) == moved


def test_transport_is_not_commutative_replacement():
    meter = ComputeMeter(1000)
    da = {(0,0,0,1,0):1}
    a = {(1,0,0,0,0):1}
    assert apply(da, a, meter) != apply(a, da, meter)
    with pytest.raises(ValueError, match='unproved'):
        projected_rule(da, [0], 8, (1,-1,0))


def test_native_reopen_rejection_and_burn(runtime, tmp_path):
    import witness_use as W
    _, Body, Port, U, _ = runtime
    b, port = Body(tmp_path/'native'), Port(tmp_path/'file')
    b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
    port.register('contract', W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md')

    def read(n):
        b.grant(512)
        t = b.issue('contract', n)
        b.dispatch(port,t)
        assert b.commit(port,t)
        return t

    try:
        t = read(8)
        assert b.change_use(t, [1]) is None
        assert b.change_use(t, [0,0], budget=1) is None
        assert not b.continuations('change_method')
        assert json.loads(b.c.execute("SELECT detail FROM lease WHERE kind='change-use' ORDER BY seq DESC").fetchone()[0])['aborted']
        assert b.change_use(t, [0,0])
        old, = b.continuations('change_method')
        assert b.change_use(t, [0,0]) is None
        b.close()
        b = Body(tmp_path/'native')
        assert b.continuations('change_method')[0].content() == old.content()
        u = read(16)
        assert b.change_use(t, [0,0]) is None
        assert packet_binding(b,16,b.certified_rules()[0]) is None
        moved = b.change_use(u,[0,0])
        assert moved
        assert packet_binding(b,24,b.certified_rules()[0]) is not None
        new, = b.continuations('change_method')
        assert encode(bind({tuple(r[:-1]):r[-1] for r in new.payload['op']},8)) == old.payload['op']
        assert new.payload['parent'] is not None
        assert new.payload['n'] is None
        pending = b.issue('contract', 8)
        assert b.change_use(u,[0]) is None
        b.dispatch(port,pending)
        with b.c:
            b.c.execute('BEGIN IMMEDIATE')
            b.material.release('continuation','rel:native')
        assert packet_binding(b,8,b.certified_rules()[0]) is None
        assert b.commit(port,pending)
        assert not b.c.execute("SELECT 1 FROM native_compute_log WHERE ticket=? AND stage LIKE 'method:%'",(pending,)).fetchone()
        assert b.material.burn_journal.totals()['unreconciled_fee'] == 0
    finally:
        b.close()
        port.c.close()


def test_generated_rows_and_work_certificate():
    from scripts.witness.lifecore_kernel.change_program import factored_rows, expand_rows, work_pair
    for n in (1,8,24):
        for order in range(1,13):
            m = ComputeMeter(10**6)
            rows = factored_rows(order,[],m)
            actual = expand_rows(rows,n,m)
            assert m.spent == sum(work_pair(order))
            assert actual == compile_word([0]*order,{0:(1,-1,0)},n,m)
            assert factored_rows(order,rows[:2],m)==rows


def test_bound_composition_contains_every_lower_and_extends():
    from scripts.witness.lifecore_kernel.change_program import factored_rows, expand_rows, work_pair
    m = ComputeMeter(10**6)
    rows = factored_rows(12,[],m)
    for n in (1,8,24):
        for old in range(1,13):
            parent = dict(word=[0]*old,op=encode(expand_rows(rows[:old+1],n,m)))
            for r in range(1,13):
                full = expand_rows(rows[:r+1],n,m)
                start = m.spent
                assert expand_rows(rows[:r+1],n,m,parent)==full
                g,b = work_pair(min(old,r))
                assert work_pair(r)[1]-(m.spent-start)==b-g-1


@pytest.mark.parametrize("hit",[True,False])
def test_effect_suffix_requires_later_evidence_and_reopens(hit):
    from scripts.witness.lifecore_kernel.change_program import revise_use_rule
    m = ComputeMeter(100)
    first = dict(ticket='a')
    history = [(hit,5),(not hit,7),(not hit,3)]
    assert revise_use_rule({},history,m,first)==((),history)
    later = [(hit,8)]+history
    approved = dict(ticket='b')
    g,support = revise_use_rule(first,later,m,approved)
    assert approved['tested']=='a' and g and support==later[:2]
    ablated = dict(ticket='b')
    assert revise_use_rule(first,later,m,ablated,cut=True)==((),later)
    assert approved==ablated
    contrary = [(not hit,4)]+later[:3]
    reopened = dict(ticket='c')
    assert revise_use_rule(approved,contrary,m,reopened)==((),contrary)
    assert reopened['tested']=='b' and reopened['forecast'][0]!=approved['forecast'][0]


def test_native_revised_support_survives_restart_and_changes_next_cost(runtime,tmp_path):
    from scripts.witness.lifecore_kernel.change_economy_study import run, SCHEDULE
    arms = [run(runtime[1:],tmp_path/m,m,SCHEDULE,False)
            for m in ('successor','cut_successor')]
    live, cut = [a['events'] for a in arms]
    assert arms[0]['state_loss']==arms[1]['state_loss']
    assert [e['output'] for e in live]==[e['output'] for e in cut]
    assert [e['choice'] for e in live[:3]]==[e['choice'] for e in cut[:3]]
    assert live[3]['tested']==live[2]['ticket']
    assert live[3]['forecast_loss']==cut[3]['forecast_loss']
    assert live[3]['choice']=='recipe' and cut[3]['choice']=='bound'
    assert live[4]['consume']==live[3]['publish']
    assert live[4]['fee'] < cut[4]['fee']
    assert sum(arms[0]['economy']['costs'].values()) < sum(arms[1]['economy']['costs'].values())
    ordinary = run(runtime[1:],tmp_path/'ordinary',None,SCHEDULE,False)
    assert ordinary['state_loss']==arms[0]['state_loss']
    assert all(e['credit'] for e in ordinary['events'])
    assert 'change-use' not in ordinary['economy']['costs']


def test_only_later_uses_can_validate_a_conditional_forecast():
    from scripts.witness.lifecore_kernel.change_program import validate_forecast
    meter = ComputeMeter(100)
    old = dict(forecast=[1,1], prior=[1,3])
    assert not validate_forecast({},True,meter,{})
    assert validate_forecast(old,True,meter,{})
    assert not validate_forecast(old,False,meter,{})
    assert meter.spent == 4


def test_condition_discovery_keeps_conflicting_successors():
    from scripts.witness.lifecore_kernel.change_program import learned_support
    m = ComputeMeter(100)
    x,y,z = (8,3),(16,4),(16,3)
    guard, uses = learned_support(x,[x,x,y,x,z],m)
    assert guard == (0,)
    assert uses == [(True,3),(False,4)]
    assert m.spent == 4


@pytest.mark.parametrize('form',['always','open_only','discard'])
def test_paid_forms_reopen_and_feed_general_program(runtime,tmp_path,form):
    import witness_use as W
    _,Body,Port,U,_ = runtime
    b,port = Body(tmp_path/'body'),Port(tmp_path/'port')
    b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
    port.register('contract',W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md')
    def read():
        b.grant(512)
        t = b.issue('contract',8)
        b.dispatch(port,t)
        assert b.commit(port,t)
        return t
    try:
        t = read()
        assert b.change_use(t,[0]*3,mode=form)
        assert b.change_use(t,[0]*3,mode=form) is None
        b.close()
        b = Body(tmp_path/'body')
        assert bool(b.continuations('change_method')) == (form!='discard')
        out = b.change_use(read(),[0]*4,mode='learn')
        check(out['op'],8,[0]*4)
        assert b.change_use(read(),[0]*2,mode='discard')
        assert not b.continuations('change_method')
        assert b.material.burn_journal.totals()['unreconciled_fee']==0
    finally:
        b.close()
        port.c.close()
