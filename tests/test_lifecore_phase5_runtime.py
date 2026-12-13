"""Phase 5 contract & counterexample tests:
1. Pre-execution `ComputeMeter` inside `Material.produce_metered` (no compute before admission);
2. `LC14` value-shift counterexample (`Q_old(b) = -1` vs `Q_new(b) = 3b - 2`) blocking stale merge;
3. `LC17 + LC20` symbolic polynomial certification reducing actual matrix products (`10->7`, `5->4`)
   and clean lesion/rebirth without artificial price discounts;
4. `LC16` variable read granularity & world-shift recovery (`cap: 3 -> 1 -> 3`);
5. `LC22` continuous bilingual UTF-8 byte-stream slice smoke test with ledger reconciliation.
"""
from fractions import Fraction
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.metered_material import (
    N_BLOCK,
    ComputeMeter,
    MeteredMaterial,
    certify_gate_relation_metered,
    certify_public_tree_metered,
    certify_symbolic_identity,
    condition_interface_belief,
    merge_value_safe_region,
    metered_body_type,
    relational_apply,
    relational_compile_packet,
    revalidate_region_under_new_value,
    transport_interface_belief,
)
from scripts.witness.lifecore_kernel.phase5_confluence_study import EN_CORPUS, ZH_CORPUS, reconcile_v5
from scripts.witness.v_gob.requirements import Stock


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root, _ = unpack(tmp_path_factory.mktemp('pinned_phase5'))
    before = list(sys.path)
    archive_root = (Path(__file__).resolve().parents[1] / 'lean' / '纯粹数学模型').resolve()
    stashed = {}
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, '__file__', None)
        if file and Path(file).resolve().is_relative_to(archive_root):
            stashed[name] = sys.modules.pop(name)
    try:
        yield root, *metered_body_type(root)
    finally:
        sys.path[:] = before
        for name, mod in list(sys.modules.items()):
            file = getattr(mod, '__file__', None)
            if file and Path(file).resolve().is_relative_to(root.resolve()):
                del sys.modules[name]
        sys.modules.update(stashed)


def test_metered_material_blocks_compute_before_admission():
    conn = sqlite3.connect(':memory:', isolation_level=None)
    conn.row_factory = sqlite3.Row
    mat = MeteredMaterial(conn)
    charges = []
    calls = [0]

    def _emit_zero(meter):
        calls[0] += 1
        meter.spend(1, 'never')
        return 'ok'

    ok, res, m0, fee = mat.produce_metered(
        'zero', 'plan-cert', 0, 0, 0,
        wallet_now=50, tail_stock=Stock(0, 50),
        max_escrow_cash=4, work_units_per_cash=8,
        charge_fn=lambda k, f, d: charges.append((k, f)),
        emit_fn=_emit_zero,
    )
    assert (ok, res, m0.spent, fee, calls[0], len(charges)) == (False, None, 0, 0, 0, 0)

    def _emit_mid_abort(meter):
        calls[0] += 1
        meter.spend(3, 'partial')
        meter.spend(10, 'too_much')
        return 'never'

    ok2, res2, m2, fee2 = mat.produce_metered(
        'abort', 'plan-cert', 0, 0, 0,
        wallet_now=51, tail_stock=Stock(0, 50),
        max_escrow_cash=1, work_units_per_cash=8,
        charge_fn=lambda k, f, d: charges.append((k, f)),
        emit_fn=_emit_mid_abort,
    )
    assert (ok2, res2, m2.spent, fee2, calls[0]) == (False, None, 3, 1, 1)
    assert charges == [('plan-cert', 1)]
    conn.close()


def test_lc14_value_shift_counterexample_blocks_stale_merge():
    def m_old(b: int):
        pc, ph = Fraction(b, 1000), Fraction(1000 - b, 1000)
        app = [['c', pc, Fraction(-1), 18, 2, None], ['h', ph, Fraction(-1), 18, 2, None]] if 0 < b < 1000 else [['c' if b == 1000 else 'h', Fraction(1), Fraction(-1), 18, 2, None]]
        skp = [['c', pc, Fraction(0), 16, 0, None], ['h', ph, Fraction(0), 16, 0, None]] if 0 < b < 1000 else [['c' if b == 1000 else 'h', Fraction(1), Fraction(0), 16, 0, None]]
        return {'apply': app, 'skip': skp}

    def m_new(b: int):
        pc, ph = Fraction(b, 1000), Fraction(1000 - b, 1000)
        app = [['c', pc, Fraction(1), 18, 2, None], ['h', ph, Fraction(-2), 18, 2, None]] if 0 < b < 1000 else [['c' if b == 1000 else 'h', Fraction(1), Fraction(1 if b == 1000 else -2), 18, 2, None]]
        skp = [['c', pc, Fraction(0), 16, 0, None], ['h', ph, Fraction(0), 16, 0, None]] if 0 < b < 1000 else [['c' if b == 1000 else 'h', Fraction(1), Fraction(0), 16, 0, None]]
        return {'apply': app, 'skip': skp}

    c_old = dict(
        certify_public_tree_metered(m_old, ('apply', 'skip'), 250, 16, 'ev1', 'g', extra_anchor=False),
        lo=250, hi=750,
    )
    c_new = certify_public_tree_metered(m_new, ('apply', 'skip'), 250, 16, 'ev2', 'g', extra_anchor=False)
    assert c_old['action'] == 'skip' and c_new['action'] == 'skip'
    assert c_old['shape'] == c_new['shape'] and c_old['need'] == c_new['need']
    assert merge_value_safe_region(c_new, c_old)[1] is False

    ok_rev, _, refuted_pts = revalidate_region_under_new_value(c_old, m_new, ('apply', 'skip'), 16, 'ev2')
    assert ok_rev is False and refuted_pts == [750]


def test_lc17_symbolic_certification_and_true_product_reduction(runtime, tmp_path):
    assert certify_symbolic_identity(0, 0, (1, -1, 0)) is True
    assert certify_symbolic_identity(0, 1, (1, -1, 0)) is False
    assert certify_symbolic_identity(1, 0, (1, -1, 0)) is False

    root, Body, AdaptivePort, U, _A = runtime
    P = U.P
    rules_str, _ = certify_gate_relation_metered('contract', 65, b'abcdefgh', np.zeros(2), P, ComputeMeter(500))
    rules = {int(k): tuple(v) for k, v in rules_str.items()}
    assert rules == {0: (1, -1, 0)}
    op_cold, p_cold, b_cold = relational_compile_packet('contract', 65, b'abcdefgh', np.zeros(2), {}, P)
    op_cert, p_cert, b_cert = relational_compile_packet('contract', 65, b'abcdefgh', np.zeros(2), rules, P)
    assert p_cold == 80 and p_cert == 56 and b_cert < b_cold
    s0, j0 = np.zeros(U.SHAPE), np.zeros((P.H, 2, P.D, P.D))
    sc, jc, ac = relational_apply(s0, j0, op_cold)
    sr, jr, ar = relational_apply(s0, j0, op_cert)
    assert ac == 5 and ar == 4
    np.testing.assert_allclose(sc, sr, atol=1e-13, rtol=0)
    np.testing.assert_allclose(jc, jr, atol=1e-13, rtol=0)

    # Live lesion & rebirth check
    bp, pp = tmp_path / 'rel_b', tmp_path / 'rel_p'
    b, port = Body(bp), AdaptivePort(pp)
    b.init('adaptive_unified', 'factored')
    port.register('contract', root / 'research/v219_closure/FINAL_CONTRACT.zh.md')
    try:
        b.grant(1000)
        t1 = b.issue('contract', 8)
        b.dispatch(port, t1)
        assert b.commit(port, t1)
        assert b.certified_rules() == {0: (1, -1, 0)}

        b.c.execute('BEGIN IMMEDIATE')
        b.material.release('continuation', 'rel:native')
        b.c.commit()
        assert b.certified_rules() == {}

        t2 = b.issue('contract', 8)
        b.dispatch(port, t2)
        assert b.commit(port, t2)
        rows = b.c.execute('SELECT rule_active, total_products FROM rel_metrics ORDER BY seq').fetchall()
        assert rows[1]['rule_active'] == 0 and rows[1]['total_products'] > 70
        assert b.certified_rules() == {0: (1, -1, 0)}
    finally:
        b.c.close()
        port.c.close()


def test_lc16_variable_read_and_world_shift_recovery(runtime, tmp_path):
    p_post1 = condition_interface_belief(np.array([0.05, 0.95]), 1)
    assert abs(float(p_post1[1])) == 0.0
    p_drift = transport_interface_belief(p_post1)
    assert 0.05 <= float(p_drift[1]) <= 0.08

    root, Body, AdaptivePort, U, _A = runtime
    P = U.P
    bp, pp = tmp_path / 'iface_b', tmp_path / 'iface_p'
    b, port = Body(bp), AdaptivePort(pp)
    b.init('adaptive_unified', 'factored')
    port.register('contract', root / 'research/v219_closure/FINAL_CONTRACT.zh.md')
    try:
        port.world_cap(3)
        b.grant(400)
        blk1, _ = b.choose_read_blocks('contract', int(b.state()[0]['wallet']), P.SAFE + 150)
        assert blk1 >= 2
        t1 = b.issue('contract', blk1 * N_BLOCK)
        b.dispatch(port, t1)
        assert b.commit(port, t1)

        # World shifts to cap=1 short read -> subsequent wide read hits cap=1 and drops belief!
        port.world_cap(1)
        b.grant(400)
        blk2, _ = b.choose_read_blocks('contract', int(b.state()[0]['wallet']), P.SAFE + 150)
        assert blk2 == 3
        t2 = b.issue('contract', blk2 * N_BLOCK)
        b.dispatch(port, t2)
        assert b.commit(port, t2)
        b.grant(400)
        blk3, b3 = b.choose_read_blocks('contract', int(b.state()[0]['wallet']), P.SAFE + 150)
        assert b3 < 100 and blk3 == 1
        assert int(b.state()[0]['wallet']) >= P.SAFE
    finally:
        b.c.close()
        port.c.close()


def test_lc22_continuous_utf8_bilingual_slice_smoke(runtime, tmp_path):
    _root, Body, AdaptivePort, U, _A = runtime
    P = U.P
    assert EN_CORPUS.exists() and ZH_CORPUS.exists()
    bp, pp = tmp_path / 'lc22_b', tmp_path / 'lc22_p'
    b, port = Body(bp), AdaptivePort(pp)
    b.init('adaptive_unified', 'factored')
    port.register('en_reader', EN_CORPUS)
    port.register('zh_prose', ZH_CORPUS)
    try:
        port.world_cap(3)
        for rnd in range(1, 9):
            b.grant(360)
            src = 'en_reader' if rnd % 2 == 1 else 'zh_prose'
            tail_st, _ = b._resolve_duty_tail_stock_metered(None, int(b.state()[0]['version']), 500, allow_charge=False)
            blk, _ = b.choose_read_blocks(src, int(b.state()[0]['wallet']), tail_st.cash)
            tk = b.issue(src, blk * N_BLOCK)
            b.dispatch(port, tk)
            assert b.commit(port, tk)
        assert b.submit('life:8', 'zh_prose') == 'pending'
        assert b.fulfill('life:8')[0] == 'done'
        fin = reconcile_v5(b, P)
        assert fin['minimum'] >= P.SAFE
        assert b.c.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
    finally:
        b.c.close()
        port.c.close()
