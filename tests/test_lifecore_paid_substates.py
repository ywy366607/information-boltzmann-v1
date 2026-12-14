"""Real existing scope-lattice regression (run inside information-boltzmann-v1)."""
from fractions import Fraction as F
from itertools import product
from scripts.witness.lifecore_kernel.future_use import (
    Program, scope_residual_value, _scope_memo_key, _read_paid_substate_bound,
)
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter


def test_paid_substate_exact_layer_and_upper_envelope():
    rows = [('en', 8, 1), ('zh', 8, 1)]
    menu = [Program('', 0, False, 0, F(0), (F(0), F(0))),
            Program('', 0, True, 0, -F(1, 256), (F(1, 2), F(1, 2)))]
    a = ('en', 'quotient', 8, (F(1),)*3, (F(1),)*3, 0)
    b = ('zh', 'quotient', 8, (F(3, 4),)*3, (F(3, 4),)*3, 0)
    root = (a, b)
    checked = 0
    for h, d, revoke, fold in product((1, 4, 16), (1, 2), (False, True), (False, True)):
        if revoke and d != 1:
            continue
        p, wide, price, comp, wallet, emp, lim = F(1, 2), F(1, 2), F(1, 256), 2, 500, {}, 3
        def solve(st, depth, meter, memo=None):
            return scope_residual_value(st, h, depth, p, rows, menu, wide, price,
                                        comp, wallet, emp, h, meter, revoke_after_use=revoke,
                                        allow_fold=fold, memo=memo, return_bounds=True,
                                        max_bound_visits=lim)
        memo = {}
        solve(root, d, ComputeMeter(10000), memo)
        for target in ((a,), (b,)):
            key = _scope_memo_key(target, h, p, wallet, rows, menu, wide, price,
                                  comp, emp, revoke, fold, True)
            m = ComputeMeter(1)
            shared = _read_paid_substate_bound(memo, key, d, lim, m)
            assert shared is not None and m.spent == 1
            cold, _ = solve(target, d, ComputeMeter(10000))
            full, _ = solve(target, lim, ComputeMeter(10000))
            assert shared[0] == cold and shared[1] >= full
            assert _read_paid_substate_bound(memo, key, d, lim, ComputeMeter(0)) is None
            for i in range(1, len(key)):
                changed = list(key); changed[i] = ('changed', i)
                assert _read_paid_substate_bound(memo, tuple(changed), d, lim, ComputeMeter(1)) is None
            assert _read_paid_substate_bound(memo, key, d+1, lim+1, ComputeMeter(1)) is None
            checked += 1
    assert checked == 36
