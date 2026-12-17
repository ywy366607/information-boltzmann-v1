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
