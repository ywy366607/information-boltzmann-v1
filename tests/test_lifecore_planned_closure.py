"""Phase 4 contract tests for LC24 full V21.35 dependency closure, LC19 strict
pre-execution compute metering & interrupted partial recovery, LC13/14 strict
interior belief-region merging, unknown-context protection in `discover`,
causal triadic learning admission without future leak, symmetric shadow
counterfactual verification, and V20.6/9 4-mask Shapley joint variation.
"""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.generative_closure import (
    CLOSURE_MODEL,
    RIGHT_POLICY_SCOPE,
    body_type,
    certify_public_tree,
    discover_unknown_protected_guards,
    merge_interior_region,
    shapley_four_mask,
)
from scripts.witness.lifecore_kernel.strict_budget_partition import (
    BudgetExhausted,
    ComputeMeter,
    WORK_UNITS_PER_CASH,
    verify_interrupted_partial_recovery_counterexample,
)
from scripts.witness.lifecore_kernel.unified_material import Organization
from scripts.witness.lifecore_kernel.v2135_full_rerun import (
    CONFLUENCE_MANIFEST,
    UPSTREAM_MANIFEST,
    _verify_manifest_file,
    audit_dependencies,
    unpack_v2135_tree,
)


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root, _ = unpack(tmp_path_factory.mktemp('pinned_generative_closure'))
    before = list(sys.path)
    archive_root = (Path(__file__).resolve().parents[1] / 'lean' / '纯粹数学模型').resolve()
    stashed = {}
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, '__file__', None)
        if file and Path(file).resolve().is_relative_to(archive_root):
            stashed[name] = sys.modules.pop(name)
    try:
        yield root, *body_type(root)
    finally:
        sys.path[:] = before
        for name, mod in list(sys.modules.items()):
            file = getattr(mod, '__file__', None)
            if file and Path(file).resolve().is_relative_to(root.resolve()):
                del sys.modules[name]
        sys.modules.update(stashed)


def test_v2135_upstream_manifest_and_115_dependency_hashes(tmp_path):
    c_rec = _verify_manifest_file(CONFLUENCE_MANIFEST, 5)
    u_rec = _verify_manifest_file(UPSTREAM_MANIFEST, 6)
    assert len(c_rec) == 5 and len(u_rec) == 6

    unpack_v2135_tree(tmp_path)
    deps = audit_dependencies(tmp_path)
    assert deps['v2135_total_verified'] == 115
    assert deps['v2135_missing_count'] == 0
    assert deps['v2135_mismatch_count'] == 0
    assert deps['v2134_upstream']['verified'] == 10
    assert len(deps['v2134_upstream']['unbundled_metadata']) == 1


def test_strict_preexecution_budget_zero_and_interrupted_recovery():
    m = ComputeMeter(quota=8, reserve_fallback=1)
    m.spend(7, 'leaf_eval')
    assert m.spent == 7 and m.cash_fee() == 1
    with pytest.raises(BudgetExhausted):
        m.spend(1, 'bdd_split')
    # Reserved fallback unit remains spendable ONLY with `allow_reserved=True`!
    m.spend(1, 'fallback_op', allow_reserved=True)
    assert m.spent == 8 and m.cash_fee() == 1
    with pytest.raises(BudgetExhausted):
        m.spend(1, 'fallback_op', allow_reserved=True)

    res = verify_interrupted_partial_recovery_counterexample()
    assert res['zero_escrow_units'] == 0
    assert res['zero_escrow_steps'] == 48
    assert res['tight_budget_exhausted_steps'] > 0
    assert res['tight_partial_unknown_actions'] > 0
    assert res['tight_resumed_from_partial'] > 0
    assert res['tight_org_fee'] > 0


def test_lc14_strict_interior_belief_merge_and_contract_guards():
    def make_menu(r_contract: Fraction, r_history: Fraction, edit_fee: int = 2, safe: int = 64):
        def menu_at(b: int):
            pc = Fraction(b, 1000)
            ph = Fraction(1000 - b, 1000)
            apply_e, skip_e = [], []
            for s, w, r in (('contract', pc, r_contract), ('history', ph, r_history)):
                if w > 0:
                    apply_e.append([s, w, r, safe + edit_fee, edit_fee, None])
                    skip_e.append([s, w, Fraction(0), safe, 0, None])
            return {'apply': apply_e, 'skip': skip_e}
        return menu_at

    # 1. Valid interior merge `[300, 500]` + `[500, 600]` -> `[300, 600]` when both branches negative.
    m_neg = make_menu(Fraction(-3, 100), Fraction(-2, 100))
    c1 = certify_public_tree(m_neg, ('apply', 'skip'), 300, 64, 'sig_a', extra_anchor=True)
    c2 = certify_public_tree(m_neg, ('apply', 'skip'), 600, 64, 'sig_a', extra_anchor=True)
    assert c1['action'] == 'skip' and (c1['lo'], c1['hi']) == (300, 500)
    assert c2['action'] == 'skip' and (c2['lo'], c2['hi']) == (500, 600)
    merged, did_m = merge_interior_region(c2, c1)
    assert did_m and (merged['lo'], merged['hi']) == (300, 600)

    # 2. Boundary supports `0` and `1000` MUST NOT merge with interior `[250, 600]`!
    c0 = certify_public_tree(m_neg, ('apply', 'skip'), 0, 64, 'sig_a', extra_anchor=True)
    c1000 = certify_public_tree(m_neg, ('apply', 'skip'), 1000, 64, 'sig_a', extra_anchor=True)
    assert (c0['lo'], c0['hi']) == (0, 0) and (c1000['lo'], c1000['hi']) == (1000, 1000)
    assert merge_interior_region(c0, merged)[1] is False
    assert merge_interior_region(c1000, merged)[1] is False

    # 3. Same action name (`'apply'`) and equal endpoint scalar value, but different fee / `need` MUST NOT merge!
    m_pos_cheap = make_menu(Fraction(5, 100), Fraction(5, 100), edit_fee=2)
    m_pos_dear = make_menu(Fraction(5, 100), Fraction(5, 100), edit_fee=6)
    cp1 = certify_public_tree(m_pos_cheap, ('apply', 'skip'), 300, 64, 'sig_p', extra_anchor=True)
    cp2 = certify_public_tree(m_pos_dear, ('apply', 'skip'), 600, 64, 'sig_p', extra_anchor=True)
    assert cp1['action'] == cp2['action'] == 'apply'
    assert cp1['value'] == cp2['value']
    assert cp1['need'] != cp2['need']
    assert merge_interior_region(cp2, cp1)[1] is False


def test_unknown_context_protection_and_causal_use_direction():
    # `(history, init, d0_pos)` is refuted; `(contract, utf8, d0_pos)` is admitted; remaining 10 cells UNKNOWN.
    refuted = {(1, 0, 0)}
    admitted = {(0, 2, 0)}
    universe = {(s, pc, d) for s in (0, 1) for pc in (0, 1, 2) for d in (0, 1)}
    unknown = universe - refuted - admitted
    guards = discover_unknown_protected_guards(refuted, admitted, unknown)
    assert len(guards) == 1
    guard, _ = guards[0]
    # Must NOT drop `source == 1` or `edit_dir == 0`, because `(0, 0, 0)` and `(1, 0, 1)` are UNKNOWN!
    assert guard == ((0, 1), (1, 0), (2, 0))
    for u in unknown:
        assert not all(u[idx] == val for idx, val in guard)

    # Directional `c_use` conflict: edit helps `'history'` (`+0.04`), hurts `'contract'` (`-0.06`).
    def conflict_menu(b: int):
        pc = Fraction(b, 1000)
        ph = Fraction(1000 - b, 1000)
        return {
            'apply': [
                ['contract', pc, Fraction(-6, 100), 66, 2, None],
                ['history', ph, Fraction(4, 100), 66, 2, None],
            ],
            'skip': [
                ['contract', pc, Fraction(0), 64, 0, None],
                ['history', ph, Fraction(0), 64, 0, None],
            ],
        }

    low_b = certify_public_tree(conflict_menu, ('apply', 'skip'), 200, 64, 'conflict', extra_anchor=True)
    high_b = certify_public_tree(conflict_menu, ('apply', 'skip'), 800, 64, 'conflict', extra_anchor=True)
    assert low_b['action'] == 'apply'    # At 20% contract / 80% history: E = -0.012 + 0.032 = +0.020 > 0
    assert high_b['action'] == 'skip'    # At 80% contract / 20% history: E = -0.048 + 0.008 = -0.040 < 0


def test_unified_continuation_real_produce_shadow_probe_and_joint_shapley(runtime, tmp_path):
    # 1. Exact 4-mask Shapley algebra check.
    jf = shapley_four_mask(l00=5.20, l10=5.30, l01=5.10, l11=5.35)
    assert abs(jf['d1'] - 0.10) < 1e-12
    assert abs(jf['d2'] - (-0.10)) < 1e-12
    assert abs(jf['d12'] - 0.15) < 1e-12
    assert abs(jf['gamma'] - 0.15) < 1e-12  # Non-additive interaction `Gamma_12 = +0.15 != 0`!
    assert abs((jf['g_hat1'] + jf['g_hat2']) - jf['d12']) < 1e-12

    # 2. Live `GenerativeClosureBody` single-table `'continuation'`, atomic rollback, & shadow counterfactual!
    root, Body, U, _ = runtime
    P = U.P
    f_contract = root / 'research/v219_closure/FINAL_CONTRACT.zh.md'
    f_history = root / 'research/v2128_live_economy/README.zh.md'

    class FaultPlanCert(Body):
        def charge(self, kind, fee, detail):
            super().charge(kind, fee, detail)
            if kind == 'plan-cert':
                raise RuntimeError('injected_plan_cert_fault')

    bp = tmp_path / 'gc_body'
    b, p = Body(bp), P.Port(tmp_path / 'gc_port')
    b.init('gen_closure', 'factored')
    p.register('contract', f_contract)
    p.register('history', f_history)
    try:
        b.grant(2000)
        t1 = b.issue('contract', 8)
        b.dispatch(p, t1)
        assert b.commit(p, t1)
        t2 = b.issue('history', 8)
        b.dispatch(p, t2)
        assert b.commit(p, t2)

        # Inject fault during `plan-cert` on `t3`: verify atomic rollback leaves DB untouched.
        t3 = b.issue('contract', 8)
        b.dispatch(p, t3)
        b.c.close()
        b = FaultPlanCert(bp)
        before_dump = list(b.c.iterdump())
        with pytest.raises(RuntimeError, match='injected_plan_cert_fault'):
            b.commit(p, t3)
        assert not b.c.in_transaction and list(b.c.iterdump()) == before_dump

        # Reopen clean `Body` and verify single `'continuation'` kind + shadow probe on skipped `postgate`.
        b.c.close()
        b = Body(bp)
        assert b.commit(p, t3)
        kinds = {r['kind'] for r in b.c.execute('SELECT DISTINCT kind FROM organization')}
        assert kinds <= {'continuation'}

        b.c.execute('BEGIN IMMEDIATE')
        for ev_id, r_src in ((801, 'contract'), (801, 'history'), (802, 'contract'), (802, 'history')):
            for p_cls in ('init', 'ascii', 'utf8'):
                for ed_dir in ('d0_pos', 'd0_neg'):
                    b.c.execute(
                        'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                        'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                        'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (f'seed:{ev_id}:{r_src}:{p_cls}:{ed_dir}', ev_id, 1, 2, 1, 'seed', 'observed', -0.05, -0.05,
                         None, None, -0.5, 'history', p_cls, ed_dir, r_src, 'utf8', 500, '{}'),
                    )
        tail_st = b._resolve_duty_tail_stock(None, 3, 500)[0]
        b._compile_edit_policies(t3, 3, 500, tail_st)
        b.c.commit()
        assert len(b.continuations('edit_policy')) > 0

        for step_i in range(12):
            if step_i % 2 == 0:
                b.grant(512)
            src = 'history' if step_i % 2 == 0 else 'contract'
            tk = b.issue(src, 8)
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        postgates = b.c.execute("SELECT COUNT(*) FROM credit WHERE reason='postgate'").fetchone()[0]
        shadows = b.c.execute(
            "SELECT COUNT(*) FROM evidence WHERE status='observed' AND edit_applied=0"
        ).fetchone()[0]
        assert postgates > 0 and shadows > 0
    finally:
        b.c.close()
        p.c.close()
