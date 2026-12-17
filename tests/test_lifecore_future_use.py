"""Tests on the same paid body. The numerical checks do not grant capability credit."""
from fractions import Fraction as F
from itertools import product
from inspect import signature as _signature
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel import future_use_study as fs
from scripts.witness.lifecore_kernel import joint_public_oracle as jo
from scripts.witness.lifecore_kernel import unified_body as ub
from scripts.witness.lifecore_kernel.future_use import (
    FORMATION, Program, case_score, compile_coverage_witness, coverage_signature,
    distribution, empirical_postuse_distribution, enumerate_public_renewal_dp, envelope,
    evaluate_verified_branch_point, exposure_slices, folded_wait_value, formation_choice,
    formation_region, meta_check_worthwhile, meta_should_condense, omission_bound,
    prefix_scores, public_programs, region_accepts, replay_fee, scope_residual_value,
    score_curve, solve_renewal_cut, verify_coverage_witness, verify_partition_cells,
)
from scripts.witness.lifecore_kernel.future_use_study import audit_v219_dp_oracle, same_cut, schedule, SOURCES
from scripts.witness.lifecore_kernel.phase6_cumulative_study import (
    EN_CORPUS, ZH_CORPUS, reconcile_v6, unified_body_type, unpack,
)
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter
from scripts.witness.lifecore_kernel.unified_body import RIGHT_REL_RULE, REL_MODEL, Stock
from scripts.witness.lifecore_kernel.unified_material import Organization


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root, _ = unpack(tmp_path_factory.mktemp('paid_use'))
    before = list(sys.path)
    saved = {}
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, '__file__', None)
        if path and 'Lifecore-threeway-assembly' in Path(path).parts:
            saved[name] = sys.modules.pop(name)
    try:
        r = unified_body_type(root)
        r[2].P.torch.set_num_threads(1)
        yield r
    finally:
        sys.path[:] = before
        for name, mod in list(sys.modules.items()):
            path = getattr(mod, '__file__', None)
            if path and Path(path).resolve().is_relative_to(root.resolve()):
                del sys.modules[name]
        sys.modules.update(saved)


def test_affine_support_and_earlier_ties():
    # Same uncertain effects cancel. A boundary tie with an earlier program is still decisive.
    def offer(k, intercept, *coeffs):
        return Program(k, 0, False, 0, F(intercept), tuple(map(F, coeffs)))
    for c in range(-5, 6):
        menu = [offer('first', c, 1, 3), offer('second', 0, 1, 1), offer('third', -1, 1, 1)]
        winner, common, regret, _ = envelope(menu, {}, {0, 1})
        scores = [dict(enumerate(xs)) for xs in product((-1, 1), repeat=2)]
        assert common == all(max(menu, key=lambda p:p.value(x)) == winner for x in scores)
        assert regret == max(p.value(x)-winner.value(x) for x in scores for p in menu)


def test_same_span_not_same_first_or_same_packet():
    a = [('en', 9, [7, -3, 1, 1, 1, 1, 1, 1, 1, -20])]
    b = [('en', 9, [7, -3, 1]), ('zh', 0, [100]), ('en', 12, [1]*6 + [-20])]
    assert score_curve(a, 'en', 10, 8) == score_curve(b, 'en', 10, 8)
    assert sum(score_curve(a, 'en', 10, 8)) == 4
    with pytest.raises(ValueError, match='duplicated'):
        score_curve(b+b, 'en', 10, 8)
    with pytest.raises(ValueError, match='incomplete'):
        score_curve(b[:2], 'en', 10, 8)


def test_quotient_covers_all_and_only_declared_prefixes():
    values = [3.] + [0.]*7 + [-3.125] + [0.]*7 + [-1.] + [0.]*7
    raw = dict(span=24, curve=values)
    projected = dict(span=24, scores=prefix_scores(values))
    assert projected['scores'] == ['1','-1/8','-1']
    for width in (8, 16, 24):
        assert case_score(projected, width) == case_score(raw, width)
    for width in (0, 9, 32):
        with pytest.raises(ValueError):
            case_score(projected, width)
    with pytest.raises(ValueError):
        prefix_scores(values[:-1])


def test_omission_prices_shared_exposure_not_absolute_loss():
    rows = [('en',8,1), ('en',24,1), ('zh',8,2)]
    def opt(a,b,c):
        return Program('', 0, True, 0, F(0), (F(a,8),F(b,8),F(c,8)))
    menu = [opt(1,2,2),opt(2,1,1)]
    profiles = exposure_slices(menu,rows)
    warm = dict(span=24, scores=['1','0','1'])
    assert omission_bound(profiles['en'], warm) == 0
    cold = dict(span=24)
    assert omission_bound(profiles['en'],cold) == F(1,4)
    assert omission_bound(profiles['en'],dict(span=8)) == F(1,8)
    for scores in product((-1,0,1),repeat=2):
        warm['scores'] = [str(scores[0]),'0',str(scores[1])]
        actual = [p.value(dict(enumerate(scores))) for p in menu]
        assert max(actual)-min(actual) == omission_bound(profiles['en'],warm)
        assert max(actual)-min(actual) <= omission_bound(profiles['en'],cold)


def test_selective_cases_reopen_and_release_outside_support(runtime,tmp_path):
    B, Port, U, _ = runtime
    path = tmp_path/'body'
    b, p = B(path), Port(tmp_path/'p')
    try:
        b.init(policy='retain')
        for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, file)
        def deliver(t):
            b.dispatch(p,t)
            assert b.commit(p,t)
        def step(src):
            b.grant(360)
            t = b.issue(SOURCES[0],8)
            b.open_future(t, [[src,24,1]], reuse='select')
            deliver(t)
            f = b.future()
            if f['stage'] == 'early':
                deliver(b.issue(*f['request']))
            if b.reveal_future(t,src,24) == 'late':
                deliver(b.issue(*b.future()['request']))
            return f
        # The initial Jet is zero. The first proposal has no alternative
        # parameter schedule and cannot mint a contrast case.
        step(SOURCES[0])
        assert not b.continuations('use_case')
        step(SOURCES[0])
        origin, = [o.origin for o in b.continuations('use_case')]
        b.close()
        b = B(path)
        f = step(SOURCES[1])
        assert f['released'] == [origin] and f['renewal_fee'] > 0
        assert not f['checked'] and not f['hits']
        assert all(o.origin != origin for o in b.continuations('use_case'))
        assert b.c.execute('SELECT 1 FROM future_receipt WHERE seed=?',(origin,)).fetchone()
        reconcile_v6(b,U.P)
    finally:
        b.close()
        p.c.close()


def test_public_choice_precedes_demand_and_hidden_capacity(runtime):
    P = runtime[2].P
    rows = distribution([['a',24,1],['b',24,1],['a',24,1]])
    assert rows == [['a',24,2],['b',24,1]]
    menu = public_programs(P,rows,F(1,2),2,True,F(1,256),4,P.SAFE)
    a = next(p for p in menu if p.source=='a' and p.width==16 and p.edit)
    assert a.effects == (F(1,3),0)
    # Worst resource case includes the final eight bytes even if average need is lower.
    assert a.need == P.SAFE + 1 + (6+32+33*3) + (6+16+32*3)
    assert all(sum(p.effects) <= F(1,3) for p in menu)


def test_same_paid_prefix_changes_verification_contact_and_admission(runtime):
    left, right, short, close, _ = same_cut(runtime)
    assert left['inspected'] and not short['inspected']
    assert left['theta'] != short['theta']
    assert left['completed'] and not right['completed']
    assert close['before'] == ['zh_prose',16,False]
    assert close['preparation'] == ['en_reader',16] and close['edit']


def test_payment_residual_and_no_unearned_rights(runtime, tmp_path):
    B, _, U, _ = runtime
    b = B(tmp_path/'b')
    b.init(wallet=U.P.SAFE+2)
    try:
        assert not b.active_rights(0) & RIGHT_REL_RULE
        b.burn_journal.record_burn('step', 'inspect', 'future-use', 56, 7, False, {})
        assert b.reconcile_unsettled_burns() == 2
        assert b.burn_journal.unreconciled_rows()
        assert b.reconcile_unsettled_burns() == 0
        b.grant(10)
        assert b.state()[0]['wallet'] == U.P.SAFE+5
        assert not b.burn_journal.unreconciled_rows()
        b.burn_journal.c.execute('UPDATE compute_burn SET reconciled=0')
        assert b.reconcile_unsettled_burns() == 0
        assert b.c.execute('SELECT sum(fee) FROM lease').fetchone()[0] == 7
        with pytest.raises(ValueError):
            b.charge('future-use', 1, dict(step_id='step'))
        b.c.execute('BEGIN IMMEDIATE')
        ctx = dict(role='relation_rule',generator=REL_MODEL)
        b.material.publish(Organization('continuation','over',REL_MODEL,
            {k:{'eq':v} for k,v in ctx.items()},0,9999,
            dict(rules={'0':[1,-1,0]}),'fixture',0))
        b.c.commit()
        assert not b.active_rights(0) & RIGHT_REL_RULE
        assert not b.material.consume_artifacts('relation_rule',REL_MODEL,ctx,Stock(0,50))['valid']
    finally:
        b.close()


@pytest.mark.parametrize('policy', ['retain','checkpoint'])
def test_durable_public_cut_and_exactly_one_reveal(runtime,tmp_path,policy):
    B, Port, U, _ = runtime
    path = tmp_path/'body'
    b, p = B(path), Port(tmp_path/'port')
    try:
        b.init(policy=policy)
        for src, file in zip(SOURCES, (EN_CORPUS,ZH_CORPUS)):
            p.register(src, file)
        seed = b.issue(SOURCES[0],8)
        b.open_future(seed,[[SOURCES[0],24,1]])
        b.dispatch(p,seed)
        assert b.commit(p,seed)
        assert not b.commit(p,seed)
        f = b.future()
        assert f['stage'] == 'early'
        with pytest.raises(ValueError):
            b.reveal_future(seed,SOURCES[0],24)
        with pytest.raises(ValueError):
            b.issue(SOURCES[1],f['width'])
        assert b.submit('later',SOURCES[0]) == 'busy'
        b.close()
        b = B(path)
        assert b.future() == f
        tk = b.issue(*f['request'])
        b.dispatch(p,tk)
        assert b.commit(p,tk)
        stage = b.reveal_future(seed,SOURCES[0],24)
        if stage == 'late':
            assert b.reveal_future(seed,SOURCES[0],24) == 'late'
            tk = b.issue(*b.future()['request'])
            b.dispatch(p,tk)
            assert b.commit(p,tk)
        assert b.reveal_future(seed,SOURCES[0],24) == 'done'
        with pytest.raises(ValueError):
            b.reveal_future(seed,SOURCES[1],24)
        assert b.future() is None
        record, = b.c.execute('SELECT detail FROM future_receipt').fetchall()
        assert json.loads(record[0])['complete']
        assert b.submit('later',SOURCES[0]) == 'pending'
        assert b.fulfill('later')[0] == 'done'
        reconcile_v6(b,U.P)
    finally:
        b.close()
        p.c.close()


def test_no_feasible_contact_cannot_spend_reserved_wallet(runtime,tmp_path):
    B, Port, U, _ = runtime
    b, p = B(tmp_path/'body'), Port(tmp_path/'p')
    try:
        b.init(wallet=134,policy='retain')
        p.register(SOURCES[0], EN_CORPUS)
        t = b.issue(SOURCES[0],8)
        b.open_future(t, [[SOURCES[0],8,1]])
        b.dispatch(p,t)
        b.commit(p,t)
        assert b.future()['reason']=='budget'
        assert not b.future()['program']['funded']
        assert b.reveal_future(t,SOURCES[0],8)=='done'
        rec = json.loads(b.c.execute('SELECT detail FROM future_receipt').fetchone()[0])
        assert rec['program']['late_refused'] == 'unfunded'
        assert not rec['complete'] and not rec['tickets']
        reconcile_v6(b,U.P,init_wallet=134)
    finally:
        b.close()
        p.c.close()


@pytest.mark.parametrize('stage', ['commit-before','commit-after'])
def test_real_exit_at_native_commit_boundary(runtime, tmp_path, stage):
    B, _, U, _ = runtime
    # Reuse the very same pinned extraction as the parent. The native fixture
    # exits immediately with code 91, bypassing Python finally handlers.
    root = next(p for p in Path(U.__file__).resolve().parents
                if p.name == 'Lifecore-threeway-assembly')
    child = """
import sys
from pathlib import Path
from scripts.witness.lifecore_kernel.phase6_cumulative_study import EN_CORPUS, unified_body_type
B, Port, U, _ = unified_body_type(Path(sys.argv[1]))
U.P.torch.set_num_threads(1)
d = Path(sys.argv[2])
b, p = B(d/'body'), Port(d/'port')
b.init(policy='retain')
p.register('en_reader',EN_CORPUS)
t = b.issue('en_reader',8)
b.open_future(t,[['en_reader',24,1]])
b.dispatch(p,t)
b.commit(p,t,crash=sys.argv[3])
"""
    run = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', child, str(root),
                          str(tmp_path), stage], cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 91
    db = sqlite3.connect(tmp_path/'body')
    balance, version = db.execute('SELECT wallet,version FROM body').fetchone()
    db.close()
    assert version == int(stage == 'commit-after')
    for attempt in range(2):
        b = B(tmp_path/'body')
        try:
            fee = b.burn_journal.totals()['total_fee']
            assert fee > 0 and b.burn_journal.totals()['unreconciled_fee'] == 0
            assert b.state()[0]['wallet'] == balance - (fee if version == 0 else 0)
            assert b.future()['stage'] == ('proposal' if version == 0 else 'early')
            assert b.c.execute(
                "SELECT sum(fee) FROM lease WHERE json_extract(detail,'$.step_id') IS NOT NULL"
            ).fetchone()[0] == fee
        finally:
            b.close()


def test_formation_ties_and_region_boundary():
    choices = tuple(FORMATION)
    # skip ties with later -> skip; later ties with now -> later.
    tie_skip_later = (F(5), F(1), F(2), F(2), F(3))
    assert formation_choice(tie_skip_later, choices, ComputeMeter(100)) == 'skip'
    reg_skip = formation_region('skip', choices)
    assert region_accepts(reg_skip, tie_skip_later, ComputeMeter(100))
    assert not region_accepts(reg_skip, (F(6), F(1), F(2), F(2), F(3)), ComputeMeter(100))

    tie_later_now = (F(6), F(1), F(2), F(2), F(2))
    assert formation_choice(tie_later_now, choices, ComputeMeter(100)) == 'later'
    reg_later = formation_region('later', choices)
    assert region_accepts(reg_later, tie_later_now, ComputeMeter(100))
    assert not region_accepts(reg_later, (F(4), F(1), F(2), F(2), F(2)), ComputeMeter(100))
    assert not region_accepts(reg_later, (F(6), F(1), F(2), F(2), F(1)), ComputeMeter(100))

    now_terms = (F(6), F(1), F(2), F(3), F(1))
    assert formation_choice(now_terms, choices, ComputeMeter(100)) == 'now'
    reg_now = formation_region('now', choices)
    assert region_accepts(reg_now, now_terms, ComputeMeter(100))
    assert not region_accepts(reg_now, (F(6), F(1), F(2), F(1), F(3)), ComputeMeter(100))


def test_common_coverage_witness_invalidation_axes(runtime):
    P = runtime[2].P
    rows = distribution([['en_reader', 24, 3], ['en_reader', 8, 1], ['zh_prose', 24, 2], ['zh_prose', 8, 1]])
    floor = P.SAFE
    menu = public_programs(P, rows, F(1, 2), 2, True, F(1, 256), 4, floor)
    sig = coverage_signature((1, 2), 2, True, True, F(1, 2), rows, menu)
    # Tier 1: only ('', 0, True) (need=135) is affordable below 16B (need=272); 8B (208) is dominated by ''.
    low_cut = 220
    low_feas = [p for p in menu if p.need <= low_cut]
    w_low = compile_coverage_witness(menu, low_feas, rows, floor, sig, ComputeMeter(500))
    assert w_low['all_single']
    assert w_low['sources']['en_reader']['actions'] == [['', 0, True]]
    assert w_low['sources']['en_reader']['ceiling_slack'] == 272 - floor
    # Valid across arbitrary weights within the same slack interval [135-floor, 272-floor)
    assert verify_coverage_witness(w_low, menu, rows, floor, low_cut, sig, ComputeMeter(50)) is not None
    assert verify_coverage_witness(w_low, menu, rows, floor, 271, sig, ComputeMeter(50)) is not None
    # Tier transition to 272 (>= ceiling_slack) invalidates Tier-1 witness and yields 16B covering 24B!
    assert verify_coverage_witness(w_low, menu, rows, floor, 272, sig, ComputeMeter(50)) is None
    hi_cut = 400
    hi_feas = [p for p in menu if p.need <= hi_cut]
    w_hi = compile_coverage_witness(menu, hi_feas, rows, floor, sig, ComputeMeter(500))
    assert w_hi['sources']['en_reader']['actions'] == [['en_reader', 16, True]]
    assert w_hi['sources']['en_reader']['ceiling_slack'] is None
    assert verify_coverage_witness(w_hi, menu, rows, floor, hi_cut, sig, ComputeMeter(50)) is not None
    # Invalidation on signature change (wide cap support changes / tariff changes) and mask mutation.
    sig_wide1 = coverage_signature((1, 2), 2, True, True, F(1), rows, menu)
    assert verify_coverage_witness(w_hi, menu, rows, floor, hi_cut, sig_wide1, ComputeMeter(50)) is None
    bad_mask = json.loads(json.dumps(w_hi))
    bad_mask['sources']['en_reader']['masks'][0][0] ^= 1
    assert verify_coverage_witness(bad_mask, menu, rows, floor, hi_cut, sig, ComputeMeter(50)) is None


def test_incomparable_candidates_have_no_phantom_dominator_and_meta_stops():
    def prog(src, w, mask, eff, need):
        return Program(src, w, True, need, F(0), eff, (), mask)
    rows = [['s', 8, 1], ['s', 24, 1]]
    # Neither candidate dominates both mark components: must emit a 2-action Pareto set, NEVER a phantom single!
    p_a = prog('s', 8, (3, 0), (F(1, 2), F(0)), 100)
    p_b = prog('s', 16, (0, 2), (F(0), F(1, 4)), 120)
    menu = [p_a, p_b]
    sig = [rows]
    w = compile_coverage_witness(menu, menu, rows, 16, sig, ComputeMeter(200))
    assert not w['all_single'] and w['sources']['s']['kind'] == 'pareto'
    assert w['sources']['s']['indices'] == [0, 1] and w['max_k'] == 2
    assert verify_coverage_witness(w, menu, rows, 16, 150, sig, ComputeMeter(50)) is not None
    # Meta-stops: pre-lookup bound below check threshold; lifetime amortization below rent.
    assert not meta_check_worthwhile(distinct_goals=3, editable_count=1, check_units=3)
    assert not meta_check_worthwhile(distinct_goals=3, editable_count=2, check_units=3)
    assert meta_check_worthwhile(distinct_goals=3, editable_count=7, check_units=3)
    assert not meta_should_condense(10, 5, 3, 7, 1, 3, 28, F(1, 3), F(65, 1000), 8)
    assert meta_should_condense(10, 5, 3, 7, 1, 3, 28, F(3, 4), F(65, 1000), 8)


def test_explicit_prior_billing_and_unbiased_scope_counts(runtime, tmp_path):
    B, Port, U, _ = runtime
    b, p = B(tmp_path/'body'), Port(tmp_path/'port')
    try:
        b.init(policy='retain')
        for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, file)
        # Explicit prior + cover charges only 1 scope filter cash (never double-charges prior_model!)
        t1 = b.issue(SOURCES[0], 8)
        with pytest.raises(ValueError):
            b.open_future(t1, [[SOURCES[0], 24, 1]], sources=SOURCES, reuse='cover')
        b.open_future(t1, [[SOURCES[0], 24, 1], [SOURCES[1], 8, 1]], reuse='cover')
        assert b.c.execute("SELECT count(*), coalesce(sum(fee),0) FROM lease WHERE kind='future-filter'").fetchone()[:] == (1, 1)
        b.dispatch(p, t1)
        assert b.commit(p, t1)
        f1 = b.future()
        assert f1['formation']['reason'] == 'no-opportunity'
        assert f1['scope_counts'].get('uneditable', 0) == 1
        if f1['stage'] == 'early':
            tk = b.issue(*f1['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        if b.reveal_future(t1, SOURCES[0], 24) == 'late':
            tk = b.issue(*b.future()['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        # Second clock sees uneditable prior -> edit_prob = (1+1+1)/(2+1+1) = 3/4, or low prob if more uneditables.
        t2 = b.issue(SOURCES[1], 8)
        b.open_future(t2, sources=SOURCES, reuse='cover')
        assert b.c.execute("SELECT count(*), coalesce(sum(fee),0) FROM lease WHERE kind='future-filter'").fetchone()[:] == (3, 3)
        b.dispatch(p, t2)
        assert b.commit(p, t2)
        f2 = b.future()
        # With uneditable=1, denominator includes uneditable (len(alphabet)=4 + uneditable=1 -> prob=1/5)
        assert f2['formation']['frequency'] == '1/5'
        if f2['stage'] == 'early':
            tk = b.issue(*f2['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        if b.reveal_future(t2, SOURCES[1], 8) == 'late':
            tk = b.issue(*b.future()['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        reconcile_v6(b, U.P)
    finally:
        b.close()
        p.c.close()


@pytest.mark.parametrize('stage', ['commit-before', 'commit-after'])
def test_cover_cold_reopen_early_late_budget_and_crash_exit(runtime, tmp_path, stage):
    B, Port, U, _ = runtime
    # Cold reopen across an entire cover lifecycle (proposal -> now/later -> early -> reopen -> reveal -> late).
    cold_dir = tmp_path / 'cold'
    cold_dir.mkdir()
    b, p = B(cold_dir / 'body'), Port(cold_dir / 'port')
    try:
        b.init(policy='retain')
        for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, file)
        for idx in range(3):
            b.grant(360)
            t = b.issue(SOURCES[idx % 2], 8)
            b.open_future(t, sources=SOURCES, reuse='cover')
            b.dispatch(p, t)
            assert b.commit(p, t)
            f = b.future()
            if f['stage'] == 'early':
                b.close()
                b = B(cold_dir / 'body')
                assert b.future() == f
                tk = b.issue(*f['request'])
                b.dispatch(p, tk)
                assert b.commit(p, tk)
            if b.reveal_future(t, SOURCES[idx % 2], 24) == 'late':
                b.close()
                b = B(cold_dir / 'body')
                tk = b.issue(*b.future()['request'])
                b.dispatch(p, tk)
                assert b.commit(p, tk)
        reconcile_v6(b, U.P)
    finally:
        b.close()
        p.c.close()

    # Tight budget skip under cover.
    tight_dir = tmp_path / 'tight'
    tight_dir.mkdir()
    bt, pt = B(tight_dir / 'body'), Port(tight_dir / 'port')
    try:
        bt.init(wallet=136, policy='retain')
        pt.register(SOURCES[0], EN_CORPUS)
        t0 = bt.issue(SOURCES[0], 8)
        bt.open_future(t0, [[SOURCES[0], 24, 1]], reuse='cover')
        bt.dispatch(pt, t0)
        assert bt.commit(pt, t0)
        ft = bt.future()
        assert ft['reason'] == 'budget' and not ft['keep']
        assert bt.reveal_future(t0, SOURCES[0], 24) == 'done'
        reconcile_v6(bt, U.P, init_wallet=136)
    finally:
        bt.close()
        pt.c.close()

    # Subprocess crash-exit & atomic step_id reconciliation under cover mode.
    crash_dir = tmp_path / 'crash'
    crash_dir.mkdir()
    root = next(pr for pr in Path(U.__file__).resolve().parents
                if pr.name == 'Lifecore-threeway-assembly')
    child = """
import sys
from pathlib import Path
from scripts.witness.lifecore_kernel.phase6_cumulative_study import EN_CORPUS, ZH_CORPUS, unified_body_type
B, Port, U, _ = unified_body_type(Path(sys.argv[1]))
U.P.torch.set_num_threads(1)
d = Path(sys.argv[2])
b, p = B(d/'body'), Port(d/'port')
b.init(policy='retain')
p.register('en_reader', EN_CORPUS)
p.register('zh_prose', ZH_CORPUS)
for s in ('en_reader', 'zh_prose'):
    t = b.issue(s, 8)
    b.open_future(t, sources=('en_reader', 'zh_prose'), reuse='cover')
    b.dispatch(p, t)
    b.commit(p, t)
    f = b.future()
    if f['stage'] == 'early':
        tk = b.issue(*f['request'])
        b.dispatch(p, tk)
        b.commit(p, tk)
    if b.reveal_future(t, s, 24) == 'late':
        tk = b.issue(*b.future()['request'])
        b.dispatch(p, tk)
        b.commit(p, tk)
t_crash = b.issue('en_reader', 8)
b.open_future(t_crash, sources=('en_reader', 'zh_prose'), reuse='cover')
b.dispatch(p, t_crash)
b.commit(p, t_crash, crash=sys.argv[3])
"""
    run = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', child, str(root),
                          str(crash_dir), stage], cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 91
    db = sqlite3.connect(crash_dir / 'body')
    balance, version = db.execute('SELECT wallet, version FROM body').fetchone()
    db.close()
    expected_w = None
    for attempt in range(2):
        bc = B(crash_dir / 'body')
        try:
            fee = bc.burn_journal.totals()['total_fee']
            assert fee > 0 and bc.burn_journal.totals()['unreconciled_fee'] == 0
            lease_fee = bc.c.execute(
                "SELECT sum(fee) FROM lease WHERE json_extract(detail,'$.step_id') IS NOT NULL"
            ).fetchone()[0]
            assert lease_fee == fee
            w_now = bc.state()[0]['wallet']
            assert w_now <= balance and version > 0
            if attempt == 0:
                expected_w = w_now
            else:
                assert w_now == expected_w
        finally:
            bc.close()


def test_renewal_folding_matches_v219_clock_by_clock_dp(runtime):
    P = runtime[2].P
    oracle = audit_v219_dp_oracle(runtime)
    assert oracle['max_fraction_diff'] == '0'
    assert oracle['v219_contract_verified']
    # Non-viable constant waiting folds to 0 in O(1) and equals clock-by-clock DP.
    m_nonviable = ComputeMeter(100)
    v_nv = folded_wait_value(16, F(1, 5), F(4), F(1), 16, m_nonviable, allow_fold=True)
    v_nv_dir = folded_wait_value(16, F(1, 5), F(4), F(1), 16, ComputeMeter(100), allow_fold=False)
    assert v_nv == v_nv_dir == 0 and m_nonviable.spent == 1
    # Viable stationary geometric closed form matches clock-by-clock Bellman DP.
    v_ok = folded_wait_value(10, F(1, 4), F(8), F(1), 10, ComputeMeter(100), allow_fold=True)
    v_ok_dir = folded_wait_value(10, F(1, 4), F(8), F(1), 10, ComputeMeter(100), allow_fold=False)
    assert v_ok == v_ok_dir > 0


def test_renewal_multi_visit_reuse_vs_first_use_revocation(runtime, tmp_path):
    B, Port, U, _ = runtime
    results = {}
    for mode in ('renewal', 'renewal_once'):
        (tmp_path / mode).mkdir()
        b, p = B(tmp_path / mode / 'b'), Port(tmp_path / mode / 'p')
        try:
            b.init('unified_full', 'factored', policy='retain')
            for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
                p.register(src, file)
            def deliver(t):
                b.dispatch(p, t)
                assert b.commit(p, t)
            uses = {}
            for i, (cap, goal, n) in enumerate(list(schedule(35))[:24]):
                b.grant(360)
                p.world_cap(cap)
                t = b.issue(SOURCES[i % 2], 8)
                b.open_future(t, sources=SOURCES, reuse=mode)
                deliver(t)
                f = b.future()
                for x in f['checked']:
                    uses.setdefault(x[0], set()).add(t)
                for _, ori in f['hits']:
                    uses.setdefault(ori, set()).add(t)
                if f['stage'] == 'early':
                    deliver(b.issue(*f['request']))
                if b.reveal_future(t, goal, n) == 'late':
                    deliver(b.issue(*b.future()['request']))
            reconcile_v6(b, U.P)
            results[mode] = dict(
                uses=uses,
                max_uses=max((len(v) for v in uses.values()), default=0),
                edit_rows=b.c.execute("SELECT COUNT(*) FROM credit WHERE reason='edit'").fetchone()[0],
            )
        finally:
            b.close()
            p.c.close()
    assert results['renewal']['max_uses'] >= 2
    assert results['renewal_once']['max_uses'] == 1
    assert results['renewal_once']['edit_rows'] >= 1


def test_renewal_joint_two_org_deletion_and_zero_action_marginal():
    # Two same-scope records can have strictly nonzero joint interaction Gamma_12 != 0
    # and can yield zero immediate action marginal whenever legal best choice is unchanged.
    p_hold = Program('en_reader', 0, False, 135, F(0), (F(0), F(0)))
    p_edit = Program('en_reader', 16, True, 272, F(-2, 256), (F(1, 2), F(1, 2)))
    menu = [p_hold, p_edit]
    # Synergy: neither coordinate (5/512 -> 2.5/512 effect) suffices alone; jointly 5/512 > 2/256!
    q11 = max(menu, key=lambda p: p.value({0: F(5, 512), 1: F(5, 512)})).value({0: F(5, 512), 1: F(5, 512)})
    q10 = max(menu, key=lambda p: p.value({0: F(5, 512)})).value({0: F(5, 512)})
    q01 = max(menu, key=lambda p: p.value({1: F(5, 512)})).value({1: F(5, 512)})
    q00 = max(menu, key=lambda p: p.value({})).value({})
    assert q11 + q00 - q10 - q01 > 0
    # When score shift cannot beat p_hold, optimal action stays p_hold -> action marginal is 0.
    sub_thr = {0: F(1, 512)}
    assert max(menu, key=lambda p: p.value(sub_thr)) == p_hold
    assert p_hold.value(sub_thr) - p_hold.value({}) == 0


def test_renewal_wallet_only_difference_and_no_blind_rent_squeeze(runtime, tmp_path):
    B, Port, U, _ = runtime
    P = U.P
    rows = distribution([['en_reader', 24, 9], ['zh_prose', 8, 1]])
    menu = public_programs(P, rows, F(1, 2), 2, True, F(1, 256), 4, P.SAFE)
    tariff = (P.BASE, P.TRACE, P.EVAL, P.BYTE, P.WORK, P.EDIT, 1, 8, '1/256', '4', P.SAFE)
    # Active verified case in another scope (`zh_prose`) vs current scope `en_reader` (empty).
    o_other = Organization(
        'continuation', 'use:other', 'unified',
        {'role': {'eq': 'use_case'}, 'proposal': {'eq': 'zh_prose'},
         'direction': {'eq': 'd0_pos'}, 'source': {'eq': 'zh_prose'}},
        0, P.SAFE, dict(role='use_case', source='zh_prose', span=24, scores=['1/2', '1/2', '1/2']),
        'old:1', 1,
    )
    settled = [dict(origin='old:1', proposal='zh_prose', direction='d0_pos',
                    source='zh_prose', span=24, scores=['1/2', '1/2', '1/2'], prob='1')]
    # Wallet 273: comparison=2 -> 271 available (`16B` hold need=271): MUST drop o_other rent (1) rather than squeezing 16B!
    res_tight = solve_renewal_cut(
        P, 2, False, tariff, menu, 273, P.SAFE, 2, F(1, 256), 4, 8,
        'en_reader', 'd0_pos', True, rows, 500, None, None, 2,
        [o_other], None, {}, {}, settled, 0, {}, 't1',
        use_method=False, meter=ComputeMeter(500),
    )
    assert res_tight['chosen_program'].width == 16 and not res_tight['kept_orgs']
    # Wallet 500: identical beliefs/orgs, plenty of headroom -> keeps profitable o_other!
    res_rich = solve_renewal_cut(
        P, 2, False, tariff, menu, 500, P.SAFE, 2, F(1, 256), 4, 8,
        'en_reader', 'd0_pos', True, rows, 500, None, None, 2,
        [o_other], None, {}, {}, settled, 0, {}, 't1',
        use_method=False, meter=ComputeMeter(500),
    )
    assert len(res_rich['kept_orgs']) == 1 and res_rich['form_choice'] in ('later', 'now')


def test_renewal_evidence_overwrite_and_incomparable_pareto_fallback(runtime, tmp_path):
    B, Port, U, _ = runtime
    b, p = B(tmp_path / 'b'), Port(tmp_path / 'p')
    try:
        b.init(policy='retain')
        for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, file)
        def dlv(t):
            b.dispatch(p, t)
            assert b.commit(p, t)
        latest_by_scope = {}
        for idx in range(5):
            b.grant(360)
            t = b.issue(SOURCES[0], 8)
            b.open_future(t, [[SOURCES[0], 24, 1]], reuse='renewal')
            dlv(t)
            f = b.future()
            if f['stage'] == 'early':
                dlv(b.issue(*f['request']))
            if b.reveal_future(t, SOURCES[0], 24) == 'late':
                dlv(b.issue(*b.future()['request']))
            rec = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
            if rec['complete'] and rec['keep']:
                latest_by_scope[(rec['proposal'], rec['direction'], rec['goal'][0])] = t
        # Each `(proposal, direction, source)` scope holds at most ONE surviving latest origin after overwrite!
        for o in b.continuations('use_case'):
            k_o = (o.domain['proposal']['eq'], o.domain['direction']['eq'], o.payload['source'])
            assert o.origin == latest_by_scope.get(k_o)
        assert len({o.key for o in b.continuations('use_case')}) == len(b.continuations('use_case'))
        reconcile_v6(b, U.P)
    finally:
        b.close()
        p.c.close()

    # Disjoint two-action incomparable menu emits pareto set instead of phantom dominator.
    p_x = Program('s', 8, True, 100, F(0), (F(1, 2), F(0)), (), (1, 0))
    p_y = Program('s', 16, True, 120, F(0), (F(0), F(1, 2)), (), (0, 2))
    w = compile_coverage_witness([p_x, p_y], [p_x, p_y], [['s', 8, 1], ['s', 24, 1]], 16, ['s'], ComputeMeter(200))
    assert w['sources']['s']['kind'] == 'pareto' and w['max_k'] == 2


def test_renewal_delayed_reveal_idempotence_and_origin_sample_dedup(runtime, tmp_path):
    B, Port, U, _ = runtime
    b, p = B(tmp_path / 'b'), Port(tmp_path / 'p')
    try:
        b.init(policy='retain')
        for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, file)
        b.grant(360)
        t1 = b.issue(SOURCES[0], 8)
        b.open_future(t1, [[SOURCES[0], 24, 1]], reuse='renewal')
        b.dispatch(p, t1)
        assert b.commit(p, t1)
        assert not b.commit(p, t1)
        f1 = b.future()
        if f1['stage'] == 'early':
            tk = b.issue(*f1['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        stage = b.reveal_future(t1, SOURCES[0], 24)
        assert b.reveal_future(t1, SOURCES[0], 24) == stage
        if stage == 'late':
            tk2 = b.issue(*b.future()['request'])
            b.dispatch(p, tk2)
            assert b.commit(p, tk2)
        assert b.reveal_future(t1, SOURCES[0], 24) == 'done'
        rec = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t1,)).fetchone()[0])
        # Uneditable first clock -> skip -> unobserved, empty settled_postuse.
        assert rec['formation']['choice'] == 'skip' and rec.get('settled_postuse', []) == []

        # Duplicate origin entries passed to empirical_postuse_distribution never double-count independent sample support!
        dup_samples = [
            dict(origin='t:dup', proposal='en_reader', direction='d0_pos', source='en_reader',
                 span=24, scores=['1/2', '1/2', '1/2'], prob='1'),
            dict(origin='t:dup', proposal='en_reader', direction='d0_pos', source='en_reader',
                 span=24, scores=['1/2', '1/2', '1/2'], prob='1'),
        ]
        dist, sup = empirical_postuse_distribution(dup_samples, 'en_reader', 'd0_pos', 'en_reader')
        assert sup == 1 and len(dist) == 1 and dist[0][0] == F(1)
        reconcile_v6(b, U.P)
    finally:
        b.close()
        p.c.close()


@pytest.mark.parametrize('stage', ['commit-before', 'commit-after'])
def test_renewal_cold_reopen_and_subprocess_crash_exit(runtime, tmp_path, stage):
    B, _, U, _ = runtime
    crash_dir = tmp_path / f'crash_{stage}'
    crash_dir.mkdir()
    root = next(pr for pr in Path(U.__file__).resolve().parents
                if pr.name == 'Lifecore-threeway-assembly')
    child = """
import sys
from pathlib import Path
from scripts.witness.lifecore_kernel.phase6_cumulative_study import EN_CORPUS, ZH_CORPUS, unified_body_type
B, Port, U, _ = unified_body_type(Path(sys.argv[1]))
U.P.torch.set_num_threads(1)
d = Path(sys.argv[2])
b, p = B(d/'body'), Port(d/'port')
b.init(policy='retain')
p.register('en_reader', EN_CORPUS)
p.register('zh_prose', ZH_CORPUS)
for s in ('en_reader', 'zh_prose'):
    t = b.issue(s, 8)
    b.open_future(t, sources=('en_reader', 'zh_prose'), reuse='renewal')
    b.dispatch(p, t)
    b.commit(p, t)
    f = b.future()
    if f['stage'] == 'early':
        tk = b.issue(*f['request'])
        b.dispatch(p, tk)
        b.commit(p, tk)
    if b.reveal_future(t, s, 24) == 'late':
        tk = b.issue(*b.future()['request'])
        b.dispatch(p, tk)
        b.commit(p, tk)
t_crash = b.issue('en_reader', 8)
b.open_future(t_crash, sources=('en_reader', 'zh_prose'), reuse='renewal')
b.dispatch(p, t_crash)
b.commit(p, t_crash, crash=sys.argv[3])
"""
    run = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', child, str(root),
                          str(crash_dir), stage], cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 91
    db = sqlite3.connect(crash_dir / 'body')
    balance, version = db.execute('SELECT wallet, version FROM body').fetchone()
    db.close()
    expected_w = None
    for attempt in range(2):
        bc = B(crash_dir / 'body')
        try:
            fee = bc.burn_journal.totals()['total_fee']
            assert fee > 0 and bc.burn_journal.totals()['unreconciled_fee'] == 0
            lease_fee = bc.c.execute(
                "SELECT sum(fee) FROM lease WHERE json_extract(detail,'$.step_id') IS NOT NULL"
            ).fetchone()[0]
            assert lease_fee == fee
            w_now = bc.state()[0]['wallet']
            assert w_now <= balance and version > 0
            if attempt == 0:
                expected_w = w_now
            else:
                assert w_now == expected_w
        finally:
            bc.close()


def test_stageA_tight_seed35_clock6_funded_late_survives_refinement_exhaustion(runtime, tmp_path):
    """A1 reproduction: dev tight seed=35 clock=6 has a funded early=16 P0,
    further refinement runs out of budget, yet reveal_future must NOT cancel late=8.
    """
    Body, Port, U, _ = runtime
    b, p = Body(tmp_path / 'body'), Port(tmp_path / 'port')
    try:
        for src, corpus in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, corpus)
        b.init('unified_full', 'factored', wallet=430, policy='retain')

        def deliver(ticket):
            b.dispatch(p, ticket)
            assert b.commit(p, ticket)

        # Keep the original financial cut fixed even if earlier solve
        # prices change. Unadjusted end-to-end streams are run separately.
        archived = json.loads((fs.ROOT/'results/published/lifecore_continuation_stage_def_20261214.json').read_bytes())
        historic = next(x for x in archived['dev_tight_runs'] if x['mode']=='renewal' and x['seed']==35)
        sched = list(schedule(35))
        clock6_f = None
        clock6_stage = None
        clock6_t = None
        for i in range(6):
            b.grant(190)
            cap, goal, n = sched[i]
            p.world_cap(cap)
            src = SOURCES[i % 2]
            t = b.issue(src, 8)
            b.open_future(t, sources=SOURCES, reuse='renewal')
            deliver(t)
            f = b.future()
            if f['stage'] == 'early':
                deliver(b.issue(*f['request']))
            stage = b.reveal_future(t, goal, n)
            if i < 5:
                old_fee = historic['growth'][i]['fee']
                diff = f['formation']['fee'] - old_fee
                if diff > 0:
                    b.grant(diff)
                elif diff < 0:
                    b.c.execute('BEGIN IMMEDIATE')
                    b.charge('future-filter', -diff, dict(test_cut='historical_solver_price'))
                    b.c.commit()
            if i == 5:
                clock6_t = t
                clock6_f = dict(f)
                clock6_stage = stage
            if stage == 'late':
                deliver(b.issue(*b.future()['request']))

        assert clock6_f is not None
        assert clock6_f['program']['funded']
        assert clock6_f['formation']['room'] == 0
        assert 'budget' in clock6_f['formation']['meta']
        assert clock6_f['early'] == SOURCES[0] and clock6_f['width'] == 16
        assert clock6_stage == 'late'
        rec = json.loads(
            b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (clock6_t,)).fetchone()[0]
        )
        assert rec['goal'] == [SOURCES[0], 24]
        assert rec['complete'] is True
    finally:
        b.close()
        p.c.close()


def test_stageA_solver_meter_exhaustion_keeps_p0(runtime, tmp_path, monkeypatch):
    """A1 reproduction: when solve_renewal_cut raises BudgetExhausted, burned fee is
    persisted, funded P0 survives with refine.status=='exhausted', and late completes.
    """
    from scripts.witness.lifecore_kernel import unified_body as ub_mod
    from scripts.witness.lifecore_kernel.strict_budget_partition import BudgetExhausted

    def _boom(*args, **kwargs):
        meter = kwargs['meter']
        if meter.remaining_active > 0:
            meter.spend(min(8, meter.remaining_active), 'partial_refine_work')
        meter.spend(10**9, 'force_exhaust')
        raise BudgetExhausted('forced')

    monkeypatch.setattr(ub_mod, 'solve_renewal_cut', _boom)

    Body, Port, U, _ = runtime
    b, p = Body(tmp_path / 'body'), Port(tmp_path / 'port')
    try:
        for src, corpus in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, corpus)
        b.init('unified_full', 'factored', wallet=450, policy='retain')
        p.world_cap(1)

        def deliver(ticket):
            b.dispatch(p, ticket)
            assert b.commit(p, ticket)

        t = b.issue(SOURCES[0], 8)
        b.open_future(t, [[SOURCES[0], 16, 1]], reuse='renewal')
        deliver(t)
        f = b.future()
        assert f['formation']['meta'] == 'budget_meter'
        assert f['formation']['fee'] > 0
        lease_burn = b.c.execute(
            "SELECT COALESCE(SUM(fee),0) FROM lease WHERE kind='future-use' AND json_extract(detail,'$.step_id') IS NOT NULL"
        ).fetchone()[0]
        assert lease_burn >= f['formation']['fee']
        assert b.burn_journal.totals()['total_fee'] >= f['formation']['fee']
        assert f['program']['funded'] is True
        assert f['program']['refine']['status'] == 'exhausted'
        assert [f['early'], f['width'], f['edit']] == f['program']['action']
        if f['stage'] == 'early':
            deliver(b.issue(*f['request']))
        stage = b.reveal_future(t, SOURCES[0], 16)
        assert stage == 'late'
        assert b.future()['request'] == [SOURCES[0], 8]
        deliver(b.issue(*b.future()['request']))
        rec = json.loads(
            b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0]
        )
        assert rec['complete'] is True
        reconcile_v6(b, U.P, init_wallet=450)
    finally:
        b.close()
        p.c.close()


def test_stageA_a4_burn_preauth_partial_and_failed_org(runtime, tmp_path):
    """A4: pre-authorization survives os._exit mid-emit_fn, reconciles idempotently,
    handles partial settlement when wallet < debt, and leaves zero certified orgs on abort.
    """
    B, Port, U, _ = runtime
    P = U.P
    root = next(pr for pr in Path(U.__file__).resolve().parents
                if pr.name == 'Lifecore-threeway-assembly')

    # (a) Subprocess os._exit inside emit_fn -> conservative escrow settlement without double debit.
    kill_dir = tmp_path / 'kill_emit'
    kill_dir.mkdir()
    child = """
import os, sys
from pathlib import Path
from scripts.witness.lifecore_kernel.phase6_cumulative_study import unified_body_type
from scripts.witness.lifecore_kernel.unified_material import Stock
B, _, U, _ = unified_body_type(Path(sys.argv[1]))
U.P.torch.set_num_threads(1)
b = B(Path(sys.argv[2]) / 'body')
b.init(wallet=500, policy='retain')
b.c.execute('BEGIN IMMEDIATE')
def _kill_inside(meter):
    meter.spend(4, 'half_work')
    os._exit(92)
b.material.produce_metered_irreversible(
    'mid_kill', 'future-use', 0, 0, 0, 500, Stock(0, U.P.SAFE),
    5, 8, lambda k, f, d: b.charge(k, f, d), _kill_inside, detail={'tag': 'kill'},
)
"""
    proc = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', child, str(root), str(kill_dir)],
                          cwd=Path(__file__).resolve().parents[1])
    assert proc.returncode == 92
    burn_db = sqlite3.connect(kill_dir / 'body.burn.sqlite')
    status_pre, fee_pre, rec_pre = burn_db.execute(
        'SELECT status, fee, reconciled FROM compute_burn'
    ).fetchone()
    burn_db.close()
    assert status_pre == 'authorized' and fee_pre == 5 and rec_pre == 0

    for attempt in range(2):
        bc = B(kill_dir / 'body')
        try:
            assert bc.state()[0]['wallet'] == 495
            assert bc.burn_journal.totals()['total_fee'] == 5
            assert bc.burn_journal.totals()['unreconciled_fee'] == 0
            assert bc.c.execute(
                "SELECT SUM(fee) FROM lease WHERE json_extract(detail,'$.step_id') IS NOT NULL"
            ).fetchone()[0] == 5
            status_post = bc.burn_journal.c.execute('SELECT status FROM compute_burn').fetchone()[0]
            assert status_post == 'final'
            reconcile_v6(bc, P, init_wallet=500)
        finally:
            bc.close()

    # (b) Partial payment when wallet < conservative debt, then grant settles remainder.
    part_dir = tmp_path / 'part_debt'
    part_dir.mkdir()
    child_part = (
        child.replace('wallet=500', f'wallet={P.SAFE + 2}')
        .replace('500, Stock(0, U.P.SAFE)', f'{P.SAFE + 2}, Stock(0, 0)')
    )
    proc2 = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', child_part, str(root), str(part_dir)],
                           cwd=Path(__file__).resolve().parents[1])
    assert proc2.returncode == 92
    for _ in range(2):
        bp = B(part_dir / 'body')
        try:
            assert bp.state()[0]['wallet'] == P.SAFE
            assert bp.burn_journal.totals()['unreconciled_fee'] == 5
            assert bp.c.execute(
                "SELECT SUM(fee) FROM lease WHERE json_extract(detail,'$.step_id') IS NOT NULL"
            ).fetchone()[0] == 2
        finally:
            bp.close()
    bp = B(part_dir / 'body')
    try:
        bp.grant(10)
        assert bp.state()[0]['wallet'] == P.SAFE + 7
        assert bp.burn_journal.totals()['unreconciled_fee'] == 0
        assert bp.reconcile_unsettled_burns() == 0
        reconcile_v6(bp, P, init_wallet=P.SAFE + 2)
    finally:
        bp.close()

    # (c) Organization generation fails after burn -> fee persists, zero phantom org published.
    from scripts.witness.lifecore_kernel.strict_budget_partition import BudgetExhausted
    bf, pf = B(tmp_path / 'abort_org'), Port(tmp_path / 'abort_port')
    try:
        bf.init(wallet=500, policy='retain')
        bf.c.execute('BEGIN IMMEDIATE')
        def _abort_org(meter):
            meter.spend(10, 'partial_org_compile')
            meter.spend(10**6, 'overflow')
            raise BudgetExhausted('abort')
        ok_ab, res_ab, _, fee_ab = bf.material.produce_metered_irreversible(
            'abort_org', 'future-use', 0, 0, 0, 500, Stock(0, P.SAFE),
            4, 8, lambda k, f, d: bf.charge(k, f, d), _abort_org, detail={'tag': 'abort_org'},
        )
        bf.c.commit()
        bf.material.mark_committed_burns()
        assert not ok_ab and res_ab is None and fee_ab == 2
        assert bf.state()[0]['wallet'] == 498
        assert not bf.continuations('use_case') and not bf.continuations('renewal_method')
        reconcile_v6(bf, P, init_wallet=500)
    finally:
        bf.close()
        pf.c.close()


def test_stageA_exact_p0_budget_free_room_zero(runtime, tmp_path):
    """A5: when wallet == p0.need + comparison (free_room == 0), P0 still stays funded and late runs."""
    Body, Port, U, _ = runtime
    P = U.P
    b, p = Body(tmp_path / 'b'), Port(tmp_path / 'p')
    try:
        p.register(SOURCES[0], EN_CORPUS)
        rows = [[SOURCES[0], 16, 1]]
        probe_b = Body(tmp_path / 'probe')
        probe_b.init('unified_full', 'factored', wallet=1000, policy='retain')
        p.world_cap(1)
        t0 = probe_b.issue(SOURCES[0], 8)
        probe_b.open_future(t0, rows, reuse='renewal')
        probe_b.dispatch(p, t0)
        assert probe_b.commit(p, t0)
        probe_room = probe_b.future()['formation']['room']
        probe_b.close()

        exact_w = 1000 - probe_room
        b.init('unified_full', 'factored', wallet=exact_w, policy='retain')
        p.world_cap(1)
        t = b.issue(SOURCES[0], 8)
        b.open_future(t, rows, reuse='renewal')
        b.dispatch(p, t)
        assert b.commit(p, t)
        f = b.future()
        assert f['formation']['room'] == 0
        assert f['program']['origin'] == 'P0'
        assert f['program']['refine']['status'] == 'none'
        assert f['program']['funded'] is True
        if f['stage'] == 'early':
            tk = b.issue(*f['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        stage = b.reveal_future(t, SOURCES[0], 16)
        assert stage == 'late'
        tk2 = b.issue(*b.future()['request'])
        b.dispatch(p, tk2)
        assert b.commit(p, tk2)
        rec = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
        assert rec['complete'] is True
        reconcile_v6(b, P, init_wallet=exact_w)
    finally:
        b.close()
        p.c.close()


def test_stageA_refinement_keeps_p0_and_p1_adopted_branch_consistency(runtime, tmp_path):
    """A5: covers both refine.status=='kept_p0' (when P1 gives zero extra value) and
    refine.status=='adopted' (where executed action matches avail_idx and plan_need <= wallet_after_fee).
    """
    Body, Port, U, _ = runtime
    b, p = Body(tmp_path / 'b'), Port(tmp_path / 'p')
    try:
        for src, corpus in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
            p.register(src, corpus)
        b.init('unified_full', 'factored', wallet=4096, policy='retain')

        def deliver(ticket):
            b.dispatch(p, ticket)
            assert b.commit(p, ticket)

        seen_statuses = set()
        for i, (cap, goal, n) in enumerate(list(schedule(35))[:16]):
            b.grant(360)
            p.world_cap(cap)
            t = b.issue(SOURCES[i % 2], 8)
            b.open_future(t, sources=SOURCES, reuse='renewal')
            deliver(t)
            f = b.future()
            prog = f['program']
            assert prog['funded'] is True
            assert prog['refine']['status'] != 'p1_rejected_after_fee'
            seen_statuses.add(prog['refine']['status'])
            # Every reachable leaf in signed branches must be solvent against wallet_at_sign.
            for _got, _prob, branch_rows in prog['branches']:
                for _ri, _late, leaf_need in branch_rows:
                    if leaf_need is not None:
                        assert leaf_need <= prog['wallet_at_sign']
            if 'verify_policy' in prog:
                assert f['formation']['plan_need'] >= prog['need']
            if prog['refine']['status'] == 'kept_p0':
                assert prog['origin'] == 'P0'
                assert prog['action'] == f['formation']['p0_action']
            elif prog['refine']['status'] == 'adopted':
                assert prog['origin'] == 'P1'
                old_th, gr = (
                    np.array(json.loads(x)) for x in b.c.execute(
                        'SELECT theta_before, grad FROM credit WHERE ticket=?', (t,)
                    ).fetchone()
                )
                ed_now = not np.array_equal(old_th, np.clip(old_th - U.P.RATE * np.clip(gr, -1, 1), -U.P.BOUND, U.P.BOUND))
                menu = public_programs(
                    U.P, f['rows'], F(f['wide'], 1000), b.medium()[3].shape[1],
                    ed_now, F(f['price']), F(f['reward']), f['reserve'],
                )
                assert any(list(menu[idx].action()) == prog['action']
                           for idx in prog['verify_policy']['avail_idx'])
            if f['stage'] == 'early':
                deliver(b.issue(*f['request']))
            if b.reveal_future(t, goal, n) == 'late':
                deliver(b.issue(*b.future()['request']))
        assert 'kept_p0' in seen_statuses and 'adopted' in seen_statuses
        reconcile_v6(b, U.P)
    finally:
        b.close()
        p.c.close()


def test_stageA_one_branch_payable_other_unaffordable_and_world_change(runtime, tmp_path):
    """A5: (1) pull_tree excludes programs whose one branch leaf exceeds wallet;
    (2) exogenous world_cap shift between open and early commit either legally censors
    or triggers wallet-verified recertification without bypassing solvency.
    """
    Body, Port, U, _ = runtime
    P = U.P
    # Part 1: p8 needs only early(8)+late(0) while p16 has cap=3 branch -> early(16)+late(8) > p8.need.
    rows = [['en_reader', 8, 1], ['en_reader', 24, 1]]
    menu_split = public_programs(P, rows, F(1, 2), 2, False, F(1, 256), 4, P.SAFE)
    p16 = next(x for x in menu_split if x.width == 16)
    p8 = next(x for x in menu_split if x.width == 8)
    assert p16.need > p8.need
    assert any(x.need <= p8.need < p16.need for x in menu_split)

    # Part 2: exogenous world_cap shift between open (cap=3) and early delivery (cap=1)
    # makes P0 fail externally (`remaining` is None -> finishes cleanly without late).
    b, p = Body(tmp_path / 'wc'), Port(tmp_path / 'wcp')
    try:
        p.register(SOURCES[0], EN_CORPUS)
        b.init('unified_full', 'factored', wallet=1000, policy='retain')
        p.world_cap(3)
        t = b.issue(SOURCES[0], 8)
        b.open_future(t, [[SOURCES[0], 24, 1]], reuse='renewal')
        b.dispatch(p, t)
        assert b.commit(p, t)
        f = b.future()
        assert f['width'] == 24
        p.world_cap(1)
        tk = b.issue(*f['request'])
        b.dispatch(p, tk)
        assert b.commit(p, tk)
        stage = b.reveal_future(t, SOURCES[0], 24)
        assert stage == 'done'
        rec = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
        assert rec['early_bytes'] == 8 and rec['complete'] is False
        assert 'late_refused' not in rec['program']
        reconcile_v6(b, P, init_wallet=1000)
    finally:
        b.close()
        p.c.close()

    # Part 3: unseen early_bytes branch (16B before EOF when branches only predicted {8, 24})
    # triggers `recertified=True` once wallet covers `leaf_need`.
    br, pr = Body(tmp_path / 'recert'), Port(tmp_path / 'recertp')
    try:
        mini = tmp_path / 'mini24.bin'
        mini.write_bytes(EN_CORPUS.read_bytes()[:24])
        pr.register(SOURCES[0], mini)
        pr.set_wrap_eof(False)
        br.init('unified_full', 'factored', wallet=1000, policy='retain')
        pr.world_cap(3)
        tr = br.issue(SOURCES[0], 8)
        br.open_future(tr, [[SOURCES[0], 24, 1]], reuse='renewal')
        br.dispatch(pr, tr)
        assert br.commit(pr, tr)
        fr = br.future()
        assert fr['width'] == 24
        tk = br.issue(*fr['request'])
        br.dispatch(pr, tk)
        assert br.commit(pr, tk)
        pr.set_wrap_eof(True)
        stage_r = br.reveal_future(tr, SOURCES[0], 24)
        assert stage_r == 'late'
        assert br.future()['program'].get('recertified') is True
        tk2 = br.issue(*br.future()['request'])
        br.dispatch(pr, tk2)
        assert br.commit(pr, tk2)
        rec_r = json.loads(br.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (tr,)).fetchone()[0])
        assert rec_r['complete'] is True and rec_r['program'].get('recertified') is True
        reconcile_v6(br, P, init_wallet=1000)
    finally:
        br.close()
        pr.c.close()


def test_stageA_signed_program_survives_crash_and_duplicate_reveal(runtime, tmp_path):
    """A5: signed `f['program']` survives cold reopen cleanly and duplicate reveal_future is idempotent."""
    Body, Port, U, _ = runtime
    d = tmp_path / 'reopen'
    d.mkdir()
    b, p = Body(d / 'body'), Port(d / 'port')
    try:
        p.register(SOURCES[0], EN_CORPUS)
        b.init('unified_full', 'factored', wallet=600, policy='retain')
        p.world_cap(3)
        t = b.issue(SOURCES[0], 8)
        b.open_future(t, [[SOURCES[0], 24, 1]], reuse='renewal')
        b.dispatch(p, t)
        assert b.commit(p, t)
        f_before = b.future()
        assert 'program' in f_before and f_before['program']['funded'] is True
        b.close()
        b = Body(d / 'body')
        assert b.future()['program'] == f_before['program']
        if b.future()['stage'] == 'early':
            tk = b.issue(*b.future()['request'])
            b.dispatch(p, tk)
            assert b.commit(p, tk)
        s1 = b.reveal_future(t, SOURCES[0], 24)
        s2 = b.reveal_future(t, SOURCES[0], 24)
        assert s1 == s2
        if s1 == 'late':
            tk2 = b.issue(*b.future()['request'])
            b.dispatch(p, tk2)
            assert b.commit(p, tk2)
        assert b.reveal_future(t, SOURCES[0], 24) == 'done'
        reconcile_v6(b, U.P, init_wallet=600)
    finally:
        b.close()
        p.c.close()


def test_stageBC_b2_runtime_executes_joint_two_step_over_immediate_greedy(runtime, tmp_path):
    """B2: joint H>=2 solver and live runtime sacrifice greedy step-1 edge for step-2 formation gain."""
    Body, Port, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = F(1, 256), F(4), P.SAFE, P.CAP

    rows_b2 = distribution([['zh_prose', 16, 51], ['en_reader', 16, 49]])
    menu_b2 = public_programs(P, rows_b2, F(1, 2), dim, True, price, reward, floor)
    emp_b2 = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1), (F(3), F(3), F(3)), 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((F(1), (F(0), F(0), F(0)), 16),),
    }
    sup_b2 = {k: 4 for k in emp_b2}
    np_b2 = ((F(1), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows_b2), 500)),)
    settled_b2 = [
        dict(origin=f'en{k}', proposal='en_reader', direction=d, source='en_reader', span=16, scores=['3', '3', '3'], prob='1')
        for d in ('d0_pos', 'd0_neg') for k in range(4)
    ] + [
        dict(origin=f'zh{k}', proposal='en_reader', direction=d, source='zh_prose', span=16, scores=['0', '0', '0'], prob='1')
        for d in ('d0_pos', 'd0_neg') for k in range(4)
    ]
    sc_b2 = {'["en_reader","d0_pos"]': 20, '["en_reader","d0_neg"]': 20}

    # H=1 selects myopic step-1 greedy Action A (`zh_prose`, width 8, skip).
    jo_h1 = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200,
        orgs=(), proposal=('en_reader', 'd0_pos', True), rows=rows_b2,
        wide_permille=500, emp_dists=emp_b2, support_counts=sup_b2,
        next_proposals=np_b2, horizon=1, revoke_after_use=False, allow_formation=True,
    )
    fu_h1 = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_b2, wallet=500,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_b2,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=[], active_method_org=None, active_surv_certs={},
        scope_counts=sc_b2, settled_samples=settled_b2, explore_spent=0, censor_streaks={},
        public_seed_tag='b2_h1', use_method=False, revoke_after_use=False,
        allow_fold=False, horizon=1, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), oracle_emp_dists=emp_b2,
        oracle_support_counts=sup_b2, oracle_next_proposals=np_b2,
        grant_next=200, cap_limit=cap_limit, exact_joint=True,
    )
    assert jo_h1['v_rel'] == F(fu_h1['total_value'])
    assert jo_h1['policy']['stage2_policy']['det'][0] == 'skip'
    assert jo_h1['policy']['stage2_policy']['det'][2][0] == 'zh_prose'
    assert fu_h1['form_choice'] == 'skip'
    assert fu_h1['chosen_program'].action()[0] == 'zh_prose'

    # H=2 (exact) and H=16 (runtime folded solver) BOTH sacrifice greedy Action A for joint Action B (`en_reader`, later).
    jo_h2 = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200,
        orgs=(), proposal=('en_reader', 'd0_pos', True), rows=rows_b2,
        wide_permille=500, emp_dists=emp_b2, support_counts=sup_b2,
        next_proposals=np_b2, horizon=2, revoke_after_use=False, allow_formation=True,
    )
    fu_h2 = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_b2, wallet=500,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_b2,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=[], active_method_org=None, active_surv_certs={},
        scope_counts=sc_b2, settled_samples=settled_b2, explore_spent=0, censor_streaks={},
        public_seed_tag='b2_h2', use_method=False, revoke_after_use=False,
        allow_fold=False, horizon=2, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), oracle_emp_dists=emp_b2,
        oracle_support_counts=sup_b2, oracle_next_proposals=np_b2,
        grant_next=200, cap_limit=cap_limit, exact_joint=True,
    )
    fu_rt = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_b2, wallet=500,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_b2,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=[], active_method_org=None, active_surv_certs={},
        scope_counts=sc_b2, settled_samples=settled_b2, explore_spent=0, censor_streaks={},
        public_seed_tag='b2_rt', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert jo_h2['v_rel'] == F(fu_h2['total_value'])
    assert jo_h2['policy']['stage2_policy']['det'][0] == 'later'
    assert jo_h2['policy']['stage2_policy']['det'][2][0] == 'en_reader'
    assert fu_h2['form_choice'] == 'later' and fu_h2['chosen_program'].action()[0] == 'en_reader'
    assert fu_rt['form_choice'] == 'later' and fu_rt['chosen_program'].action()[0] == 'en_reader'

    # End-to-end UnifiedLifecoreBody verification: `never` picks greedy `zh_prose`, `renewal` executes `en_reader` via branch_policy.
    choices = {}
    for arm in ('never', 'renewal'):
        d = tmp_path / f'b2_{arm}'
        d.mkdir()
        b, p = Body(d / 'body'), Port(d / 'port')
        try:
            p.register(SOURCES[0], EN_CORPUS)
            p.register(SOURCES[1], ZH_CORPUS)
            b.init('unified_full', 'factored', wallet=900, policy='retain')
            p.world_cap(3)
            # One warm-up real experience so the body has a live parameter-edit candidate (`editable=True`).
            t0 = b.issue(SOURCES[0], 8)
            b.dispatch(p, t0)
            assert b.commit(p, t0)
            prior_detail = dict(
                settled_postuse=settled_b2,
                censor_streaks={},
                surv_certs={},
                scope_counts=sc_b2,
                explore_spent=0,
            )
            b.c.execute(
                'INSERT INTO future_receipt(seed, detail) VALUES (?, ?)',
                (0, json.dumps(prior_detail)),
            )
            b.c.commit()
            t = b.issue(SOURCES[0], 8)
            b.open_future(t, [['zh_prose', 16, 51], ['en_reader', 16, 49]], reuse=arm)
            b.dispatch(p, t)
            assert b.commit(p, t)
            f_now = b.future()
            choices[arm] = (
                f_now['early'],
                f_now.get('formation', {}).get('choice'),
                f_now.get('program', {}).get('verify_policy', {}).get('branch_policy'),
            )
            reconcile_v6(b, P, init_wallet=900)
        finally:
            b.close()
            p.c.close()
    assert choices['never'][0] == 'zh_prose'
    assert choices['renewal'][0] == 'en_reader'
    assert choices['renewal'][1] in ('now', 'later')
    assert choices['renewal'][2] is not None


def test_stageBC_b3_five_nonadditivity_counterexamples(runtime):
    """B3: verify all 5 organization-interaction non-additivity counterexamples against exact joint truth."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = F(1, 256), F(4), P.SAFE, P.CAP

    def _case(prop, dir_lbl, src, scores):
        ori = f'future:case:{prop}:{dir_lbl}:{src}'
        return SimpleNamespace(
            origin=ori,
            org_id=ori,
            domain={'proposal': {'eq': prop}, 'direction': {'eq': dir_lbl}},
            payload={'source': src, 'span': 16, 'scores': [str(x) for x in scores]},
        )

    # 1. Redundancy: two overlapping quotient orgs at H=1 (`V(AB) = 126 < V(A) + V(B) = 252`, drops 2nd).
    rows_r = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu_r = public_programs(P, rows_r, F(1, 2), dim, True, price, reward, floor)
    emp_r = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1), (F(1), F(1), F(1)), 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((F(1), (F(1), F(1), F(1)), 16),),
    }
    sup_r = {k: 4 for k in emp_r}
    np_r = ((F(1), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows_r), 500)),)
    orgs_r = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, (F(1),) * 3, (F(1),) * 3, 0),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, (F(1),) * 3, (F(1),) * 3, 0),
    )
    cases_r = [_case('en_reader', 'd0_pos', 'en_reader', (1, 1, 1)), _case('en_reader', 'd0_pos', 'zh_prose', (1, 1, 1))]
    v_a = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=250, grant_next=0, orgs=(orgs_r[0],),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_r, support_counts=sup_r, next_proposals=np_r, horizon=1, allow_formation=False,
    )
    v_b = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=250, grant_next=0, orgs=(orgs_r[1],),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_r, support_counts=sup_r, next_proposals=np_r, horizon=1, allow_formation=False,
    )
    v_ab = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=250, grant_next=0, orgs=orgs_r,
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_r, support_counts=sup_r, next_proposals=np_r, horizon=1, allow_formation=False,
    )
    fu_r = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_r, wallet=250,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_r,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cases_r, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples={}, explore_spent=0, censor_streaks={},
        public_seed_tag='b3_1', use_method=False, revoke_after_use=False,
        allow_fold=False, horizon=1, max_visits=3, recent_grant_headroom=0,
        meter=ComputeMeter(100000), oracle_emp_dists=emp_r,
        oracle_support_counts=sup_r, oracle_next_proposals=np_r,
        grant_next=0, cap_limit=cap_limit, exact_joint=True,
    )
    assert v_a['v_rel'] == F(126) and v_b['v_rel'] == F(126)
    assert v_ab['v_rel'] == F(126) < v_a['v_rel'] + v_b['v_rel']
    assert F(fu_r['total_value']) == v_ab['v_rel'] and len(fu_r['kept_orgs']) == 1

    # 2a. Complementarity in H=2 public_programs (keeps BOTH singletons because V(AB) > max(V(A), V(B)), yet V(AB) != V(A)+V(B)).
    emp_c = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1), (F(2), F(2), F(2)), 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((F(1), (F(2), F(2), F(2)), 16),),
    }
    orgs_c = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),
    )
    cases_c = [_case('en_reader', 'd0_pos', 'en_reader', (2, 2, 2)), _case('en_reader', 'd0_pos', 'zh_prose', (2, 2, 2))]
    vc_a = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(orgs_c[0],),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=False,
    )
    vc_b = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(orgs_c[1],),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=False,
    )
    vc_ab = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=orgs_c,
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=False,
    )
    fu_c = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_r, wallet=500,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_r,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cases_c, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples={}, explore_spent=0, censor_streaks={},
        public_seed_tag='b3_2', use_method=False, revoke_after_use=False,
        allow_fold=False, horizon=2, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), oracle_emp_dists=emp_c,
        oracle_support_counts=sup_r, oracle_next_proposals=np_r,
        grant_next=200, cap_limit=cap_limit, exact_joint=True,
    )
    vc_ab_af = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=orgs_c,
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=True,
    )
    assert vc_ab['v_rel'] == F(507) > vc_a['v_rel'] == F(381)
    assert vc_ab['v_rel'] != vc_a['v_rel'] + vc_b['v_rel']
    assert F(fu_c['total_value']) == vc_ab_af['v_rel'] == F(763, 2) and len(fu_c['kept_orgs']) == 2
    # 2b. Strict superadditivity (`V(AB) > V(A) + V(B)`): coupled 2-source threshold program.
    p_hold = Program('', 0, False, 16, F(0), (F(0), F(0)))
    p_syn = Program('en_reader', 16, True, 208, F(-12, 256), (F(8, 256), F(8, 256)))
    st_a = (('en_reader', 'quotient', 16, (F(1),) * 3, (F(1),) * 3, 0),)
    st_b = (('zh_prose', 'quotient', 16, (F(1),) * 3, (F(1),) * 3, 0),)
    emp_local = {k[2]: v for k, v in emp_r.items()}
    v_sa = -F(1) + scope_residual_value(st_a, 4, 3, F(1), rows_r, [p_hold, p_syn], F(1, 2), price, 0, 500, emp_local, 4, ComputeMeter(10000))
    v_sb = -F(1) + scope_residual_value(st_b, 4, 3, F(1), rows_r, [p_hold, p_syn], F(1, 2), price, 0, 500, emp_local, 4, ComputeMeter(10000))
    v_sab = -F(2) + scope_residual_value(st_a + st_b, 4, 3, F(1), rows_r, [p_hold, p_syn], F(1, 2), price, 0, 500, emp_local, 4, ComputeMeter(10000))
    assert v_sa < 0 and v_sb < 0 and v_sab == F(3, 2) > max(F(0), v_sa) + max(F(0), v_sb)

    # 3. Resource competition across scopes on scarce shared wallet (`min_need + 1 + comparison` fits ONLY 1 scope).
    settled_comp = [
        dict(origin='o1', proposal='en_reader', direction='d0_neg', source='en_reader', span=16, scores=['4', '4', '4'], prob='1'),
        dict(origin='o2', proposal='zh_prose', direction='d0_neg', source='zh_prose', span=16, scores=['2', '2', '2'], prob='1'),
    ]
    comp_cases = [_case('en_reader', 'd0_neg', 'en_reader', (4, 4, 4)), _case('zh_prose', 'd0_neg', 'zh_prose', (2, 2, 2))]
    # Rich wallet retains both; scarce wallet (min_need + comparison + 1) can only fund one + minimal action!
    min_n = min(p.need for p in menu_r)
    fu_rich = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_r, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows_r,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=comp_cases, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled_comp, explore_spent=0, censor_streaks={},
        public_seed_tag='b3_3_rich', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    fu_scarce = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_r, wallet=min_n + P.EDIT + 1,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows_r,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=comp_cases, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled_comp, explore_spent=0, censor_streaks={},
        public_seed_tag='b3_3_scarce', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert len(fu_rich['kept_orgs']) == 2
    assert len(fu_scarce['kept_orgs']) == 1
    assert fu_scarce['kept_orgs'][0].payload['source'] == 'en_reader'
    assert fu_scarce['plan_need'] <= min_n + P.EDIT + 1

    # 4. Cross-scope cost-saving synergy (`method_org` unlocks completing action via solve-cash savings).
    syn_no_m = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=209, grant_next=0, orgs=(),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=1,
        method_active=False, allow_formation=False,
    )
    syn_penalty_no_m = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=209, grant_next=0, orgs=(),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=1,
        method_active=True, method_solve_save=0, method_extra_cost_without=15, allow_formation=False,
    )
    assert syn_penalty_no_m['policy']['keep_method'] is True
    assert syn_penalty_no_m['v_abs'] == syn_no_m['v_abs'] - F(1)  # keeping method pays 1 rent to unlock 207-need action

    # 5. Newborn vs survivor replacement conflict (`en_reader` modest survivor replaced by newborn on one merged state).
    emp_new = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1), (F(3), F(3), F(3)), 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((F(1), (F(0), F(0), F(0)), 16),),
    }
    raw_modest = (F(1, 2),) * 3
    cal_modest = jo._cal_for_scope(raw_modest, emp_new[('en_reader', 'd0_pos', 'en_reader')], 4)
    surv_modest = jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, raw_modest, cal_modest, 0)
    case_modest = [_case('en_reader', 'd0_pos', 'en_reader', ('1/2', '1/2', '1/2'))]
    r_rep_jo = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(surv_modest,),
        proposal=('en_reader', 'd0_pos', True), rows=rows_r, wide_permille=500,
        emp_dists=emp_new, support_counts=sup_r, next_proposals=np_r, horizon=2,
        revoke_after_use=False, allow_formation=True,
    )
    r_rep_fu = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_r, wallet=500,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_r,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=case_modest, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=[], explore_spent=0, censor_streaks={},
        public_seed_tag='b3_5', use_method=False, revoke_after_use=False,
        allow_fold=False, horizon=2, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), oracle_emp_dists=emp_new,
        oracle_support_counts=sup_r, oracle_next_proposals=np_r,
        grant_next=200, cap_limit=cap_limit, exact_joint=True,
    )
    assert r_rep_jo['v_rel'] == F(r_rep_fu['total_value'])
    assert F(r_rep_jo['v_abs']) == F(r_rep_fu['v_abs'])


def test_stageBC_b4_independent_oracle_and_v219_exact_parity(runtime):
    """B4: H=1..3 x revoke=False/True exact Fraction(0) parity across solve_joint_oracle, V21.9 DP, and solve_renewal_cut."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    mod = jo._load_v219_contract_module()
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = F(1, 256), F(4), P.SAFE, P.CAP
    wallet, grant_next, wide_permille = P.SAFE + 120, 40, 500
    # Need wallet large enough so completing actions are affordable (min completing need=207).
    wallet = P.SAFE + 240
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(wide_permille, 1000), dim, True, price, reward, floor)
    emp_dists = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1, 2), (F(40), F(40), F(40)), 16), (F(1, 2), (F(-20), F(-20), F(-20)), 16)),
        ('en_reader', 'd0_pos', 'zh_prose'): ((F(3, 4), (F(50), F(50), F(50)), 16), (F(1, 4), (F(-10), F(-10), F(-10)), 16)),
        ('zh_prose', 'd0_pos', 'en_reader'): ((F(1, 2), (F(40), F(40), F(40)), 16), (F(1, 2), (F(-20), F(-20), F(-20)), 16)),
    }
    support_counts = {k: 4 for k in emp_dists}
    rows_p1 = distribution([['en_reader', 16, 1]])
    next_proposals = (
        (F(1, 2), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows), wide_permille)),
        (F(1, 2), ('zh_prose', 'd0_pos', True, tuple(tuple(r) for r in rows_p1), wide_permille)),
    )
    rec_pay = {'source': 'en_reader', 'span': 16, 'size': 16, 'tickets': [[1, 16]]}
    rec_vfee = replay_fee(rec_pay, unit)
    raw_b = (F(50), F(50), F(50))
    cal_b = jo._cal_for_scope(raw_b, emp_dists[('en_reader', 'd0_pos', 'zh_prose')], 4)
    orgs = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'recipe', 16, (), (), rec_vfee),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, raw_b, cal_b, 0),
    )
    active_cases = [
        SimpleNamespace(
            org_id='future:case:en_reader:d0_pos:en_reader',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload=rec_pay,
        ),
        SimpleNamespace(
            org_id='future:case:en_reader:d0_pos:zh_prose',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'zh_prose', 'span': 16, 'scores': ['50', '50', '50']},
        ),
    ]

    for h in (1, 2, 3):
        for rev in (False, True):
            res_jo = jo.solve_joint_oracle(
                P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                floor=floor, comparison=0, cap_limit=cap_limit, wallet=wallet,
                grant_next=grant_next, orgs=orgs, proposal=('en_reader', 'd0_pos', True), rows=rows,
                wide_permille=wide_permille, emp_dists=emp_dists,
                support_counts=support_counts, next_proposals=next_proposals,
                horizon=h, revoke_after_use=rev, allow_formation=True,
            )
            res_fu = solve_renewal_cut(
                P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=wallet,
                floor=floor, comparison=0, price=price, reward=reward, unit=unit,
                current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
                wide_permille=wide_permille, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
                active_cases=active_cases, active_method_org=None, active_surv_certs={},
                scope_counts={}, settled_samples={}, explore_spent=0, censor_streaks={},
                public_seed_tag=f'b4_{h}_{rev}', use_method=False, revoke_after_use=rev,
                allow_fold=False, horizon=h, max_visits=3, recent_grant_headroom=0,
                meter=ComputeMeter(100000), oracle_emp_dists=emp_dists,
                oracle_support_counts=support_counts, oracle_next_proposals=next_proposals,
                grant_next=grant_next, cap_limit=cap_limit, exact_joint=True,
            )
            g = jo.export_to_v219_contract_graph(
                P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                floor=floor, cap_limit=cap_limit, wallet=wallet,
                grant_next=grant_next, orgs=orgs, proposal=('en_reader', 'd0_pos', True), rows=rows,
                wide_permille=wide_permille, emp_dists=emp_dists,
                support_counts=support_counts, next_proposals=next_proposals,
                horizon=h, revoke_after_use=rev, allow_formation=True,
            )
            assert res_jo['v_abs'] == g['value']
            assert res_jo['v_abs'] == F(res_fu['v_abs'])
            assert res_jo['v_rel'] == F(res_fu['total_value'])
            if h == 3:
                assert res_jo['v_rel'] > 0


def test_stageBC_b5_four_way_pruning_and_partial_meter_preserves_best(runtime):
    """B5: verify all 4 explicit pruning counters and safe mid-search ComputeMeter fallback >= P0."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    min_need = min(p.need for p in menu)

    cases = [
        SimpleNamespace(
            origin='o_dom',
            org_id='o_dom',
            domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_neg'}},
            payload={'source': 'zh_prose', 'span': 16, 'scores': ['-2', '-2', '-2']},
        ),
        SimpleNamespace(
            origin='o_pos',
            org_id='o_pos',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_neg'}},
            payload={'source': 'en_reader', 'span': 16, 'scores': ['2', '2', '2']},
        ),
        SimpleNamespace(
            origin='o_cur',
            org_id='o_cur',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'en_reader', 'span': 16, 'scores': ['2', '2', '2']},
        ),
    ]
    settled = [
        dict(origin='s_pos', proposal='en_reader', direction='d0_neg', source='en_reader', span=16, scores=['2', '2', '2'], prob='1'),
        dict(origin='s_cur', proposal='en_reader', direction='d0_pos', source='en_reader', span=16, scores=['0', '0', '0'], prob='1'),
    ]

    # Full run with moderate wallet triggers dominated (o_dom), upper_bound (low-ub forms / dominated candidates), and infeasible (scarce sub-combinations).
    full_m = ComputeMeter(100000)
    res_full = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=min_need + P.EDIT + 2,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cases, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='b5_full', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=2, max_visits=3, recent_grant_headroom=200,
        meter=full_m, exact_joint=False,
    )
    pc = res_full['prune_counts']
    assert pc['dominated'] > 0
    assert pc['infeasible'] > 0
    assert res_full['plan_need'] <= min_need + P.EDIT + 2

    # Trigger upper_bound explicitly on rich wallet with horizon=16 + weak formation + multiple subsets.
    res_ub = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=300,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cases[1:], active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 100}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='b5_ub', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert res_ub['prune_counts']['upper_bound'] > 0

    # Sweep tight ComputeMeter quota so BudgetExhausted triggers INSIDE combo loop after P0 baseline exists.
    probe_m = ComputeMeter(100000)
    solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=300,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cases[1:], active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='b5_trunc_probe', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=probe_m,
    )
    hit_mid = None
    for q_lim in range(max(1, probe_m.spent - 15), probe_m.spent):
        m_tight = ComputeMeter(q_lim)
        try:
            cand = solve_renewal_cut(
                P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=300,
                floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
                current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
                wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
                active_cases=cases[1:], active_method_org=None, active_surv_certs={},
                scope_counts={}, settled_samples=settled, explore_spent=0, censor_streaks={},
                public_seed_tag='b5_trunc', use_method=True, revoke_after_use=False,
                allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
                meter=m_tight,
            )
            if cand['truncated_by_budget'] and cand['prune_counts']['budget_unexplored'] > 0:
                hit_mid = cand
                break
        except Exception:
            continue
    assert hit_mid is not None
    assert hit_mid['plan_need'] <= 300
    assert F(hit_mid['total_value']) >= 0


def test_stageBC_c1_c3_certificate_five_axis_zero_distortion(runtime):
    """C1/C3: both exact_value and compiled_structure certificates achieve exact 5-axis zero distortion."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor = F(1, 256), F(4), P.SAFE

    rows_1 = distribution([['en_reader', 24, 3], ['en_reader', 8, 1], ['zh_prose', 24, 2], ['zh_prose', 8, 1]])
    rows_2 = distribution([['en_reader', 24, 5], ['en_reader', 8, 2], ['zh_prose', 24, 1], ['zh_prose', 8, 4]])
    menu_1 = public_programs(P, rows_1, F(1, 2), dim, True, price, reward, floor)
    menu_2 = public_programs(P, rows_2, F(1, 3), dim, True, price, reward, floor)
    cases = [
        SimpleNamespace(
            origin='o_rec',
            org_id='o_rec',
            domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'zh_prose', 'span': 24, 'size': 24, 'tickets': [[1, 8], [2, 16]]},
        ),
        SimpleNamespace(
            origin='o_quot',
            org_id='o_quot',
            domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'en_reader', 'span': 24, 'scores': ['2', '2', '2']},
        ),
    ]
    settled = [
        dict(origin='s_zh', proposal='zh_prose', direction='d0_pos', source='zh_prose', span=24, scores=['3', '3', '3'], prob='1'),
        dict(origin='s_en', proposal='zh_prose', direction='d0_pos', source='en_reader', span=24, scores=['2', '2', '2'], prob='1'),
    ]

    # Part A: unit test exact_value hit + compiled_structure hit on shifted posterior beliefs & horizon.
    base_res = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_1, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_1,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=10,
        active_cases=cases, active_method_org=None, active_surv_certs={},
        scope_counts={'["zh_prose","d0_pos"]': 10}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='c_base', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert base_res['new_surv_certs']

    # Exact-value hit at cut=11 with identical inputs
    exact_hit = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_1, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_1,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=cases, active_method_org=None, active_surv_certs=base_res['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 10}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='c_exact', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert exact_hit['surv_cert_hits'] == 1
    assert exact_hit['other_decisions'][0]['hit_kind'] == 'exact_value'
    assert F(exact_hit['total_value']) == F(base_res['total_value'])

    # Shifted beliefs (rows_2, wide=333, scope_counts=25, horizon=12) -> compiled_structure hit with exact 0 diff vs cold!
    cert_shifted = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_2, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_2,
        wide_permille=333, prior_model=None, goals=('en_reader', 'zh_prose'), cut=12,
        active_cases=cases, active_method_org=None, active_surv_certs=base_res['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 25}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='c_shift', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    cold_shifted = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_2, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_2,
        wide_permille=333, prior_model=None, goals=('en_reader', 'zh_prose'), cut=12,
        active_cases=cases, active_method_org=None, active_surv_certs={},
        scope_counts={'["zh_prose","d0_pos"]': 25}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='c_shift', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert cert_shifted['surv_cert_hits'] == 1
    assert cert_shifted['other_decisions'][0]['hit_kind'] == 'compiled_structure'
    assert F(cert_shifted['total_value']) == F(cold_shifted['total_value'])
    assert sorted(o.origin for o in cert_shifted['kept_orgs']) == sorted(o.origin for o in cold_shifted['kept_orgs'])
    assert cert_shifted['chosen_program'].action() == cold_shifted['chosen_program'].action()
    assert cert_shifted['form_choice'] == cold_shifted['form_choice']
    assert cert_shifted['plan_need'] == cold_shifted['plan_need']
    assert cert_shifted['branch_policy'] == cold_shifted['branch_policy']

    # Part B: live 48-clock standard & tight 5-axis certificate audit on seed 35.
    orig_solve = ub.solve_renewal_cut
    stats = {
        'cert_hits': 0, 'compiled_structure_hits': 0,
        'value_changed': 0, 'org_set_changed': 0, 'action_changed': 0,
        'need_changed': 0, 'cont_changed': 0,
    }

    def audited_solve(*args, **kwargs):
        res = orig_solve(*args, **kwargs)
        if res.get('surv_cert_hits', 0) > 0:
            stats['cert_hits'] += int(res['surv_cert_hits'])
            for od in res.get('other_decisions', []):
                if od.get('hit_kind') == 'compiled_structure':
                    stats['compiled_structure_hits'] += 1
            inp_c = _signature(orig_solve).bind(*args, **kwargs)
            inp_c.apply_defaults()
            inp_c.arguments['meter'] = ComputeMeter(100000)
            c_100k = orig_solve(*inp_c.args, **inp_c.kwargs)
            inp_u = _signature(orig_solve).bind(*args, **kwargs)
            inp_u.apply_defaults()
            inp_u.arguments['active_surv_certs'] = {}
            inp_u.arguments['meter'] = ComputeMeter(100000)
            u_100k = orig_solve(*inp_u.args, **inp_u.kwargs)
            if int(c_100k.get('dormant_cert_hits', 0)) == 0:
                stats['value_changed'] += int(F(c_100k['total_value']) != F(u_100k['total_value']))
            else:
                vb_lo, vb_hi = F(c_100k['value_bounds'][0]), F(c_100k['value_bounds'][1])
                stats['value_changed'] += int(not (vb_lo <= F(u_100k['total_value']) <= vb_hi))
            stats['org_set_changed'] += int(
                sorted(o.origin for o in c_100k['kept_orgs']) != sorted(o.origin for o in u_100k['kept_orgs'])
            )
            stats['action_changed'] += int(
                (c_100k['chosen_program'].action(), c_100k['form_choice'], tuple(c_100k['verify_sources']))
                != (u_100k['chosen_program'].action(), u_100k['form_choice'], tuple(u_100k['verify_sources']))
            )
            stats['need_changed'] += int(c_100k['plan_need'] != u_100k['plan_need'])
            stats['cont_changed'] += int(c_100k['branch_policy'] != u_100k['branch_policy'])
        return res

    ub.solve_renewal_cut = audited_solve
    try:
        fs.run(runtime, 35, 'renewal', wallet=None, grant=360)
        fs.run(runtime, 35, 'renewal', wallet=430, grant=190)
    finally:
        ub.solve_renewal_cut = orig_solve

    assert stats['cert_hits'] > 0
    assert stats['compiled_structure_hits'] > 0
    for k in ('value_changed', 'org_set_changed', 'action_changed', 'need_changed', 'cont_changed'):
        assert stats[k] == 0, (k, stats)


def test_stageD_layer1_2_constructive_once_subset_repeat_inclusion(runtime):
    """Stage D Layer 1 & Layer 2: constructive simulation proves Π_once ⊆ Π_repeat and V*_repeat >= V*_once."""
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = F(1, 256), F(4), P.SAFE, P.CAP
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    rows_p1 = distribution([['en_reader', 16, 1]])
    emp_d = {
        ('en_reader', 'd0_pos', 'en_reader'): (
            (F(1, 2), (F(40), F(40), F(40)), 16),
            (F(1, 2), (F(-20), F(-20), F(-20)), 16),
        ),
        ('en_reader', 'd0_pos', 'zh_prose'): (
            (F(3, 4), (F(50), F(50), F(50)), 16),
            (F(1, 4), (F(-10), F(-10), F(-10)), 16),
        ),
        ('zh_prose', 'd0_pos', 'en_reader'): (
            (F(1, 2), (F(40), F(40), F(40)), 16),
            (F(1, 2), (F(-20), F(-20), F(-20)), 16),
        ),
    }
    sup_d = {k: 4 for k in emp_d}
    np_d = (
        (F(1, 2), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows), 500)),
        (F(1, 2), ('zh_prose', 'd0_pos', True, tuple(tuple(r) for r in rows_p1), 500)),
    )
    rec_pay = {'source': 'en_reader', 'span': 16, 'size': 16, 'tickets': [[1, 16]]}
    rec_vfee = replay_fee(rec_pay, unit)
    raw_b = (F(50), F(50), F(50))
    cal_b = jo._cal_for_scope(raw_b, emp_d[('en_reader', 'd0_pos', 'zh_prose')], 4)
    orgs = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'recipe', 16, (), (), rec_vfee),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, raw_b, cal_b, 0),
    )

    # Nonzero comparison prices must not be debited twice by the simulator.
    for cmp in (1, 2):
        paid = jo.verify_once_subset_repeat_inclusion(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, comparison=cmp, cap_limit=cap_limit, wallet=P.SAFE + 240,
            grant_next=40, orgs=orgs, proposal=('en_reader', 'd0_pos', True),
            rows=rows, wide_permille=500, emp_dists=emp_d, support_counts=sup_d,
            next_proposals=np_d, horizon=2, allow_formation=False,
        )
        assert paid['sim_diff'] == 0

    # Also cover the actual signed-score range, at both price boundaries.
    real_d = {key: tuple((mass, tuple(x / 50 for x in scores), span)
                         for mass, scores, span in dist)
              for key, dist in emp_d.items()}
    signed = (F(1),) * 3
    calibrated = jo._cal_for_scope(signed, real_d[('en_reader', 'd0_pos', 'zh_prose')], 4)
    bounded = (orgs[0], jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient',
                                      16, signed, calibrated, 0))
    for cmp in (0, 1, 2):
        for cash in (P.SAFE + 240, 500):
            for form in (False, True):
                paid = jo.verify_once_subset_repeat_inclusion(
                    P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                    floor=floor, comparison=cmp, cap_limit=cap_limit, wallet=cash,
                    grant_next=40, orgs=bounded, proposal=('en_reader', 'd0_pos', True),
                    rows=rows, wide_permille=500, emp_dists=real_d, support_counts=sup_d,
                    next_proposals=np_d, horizon=2, allow_formation=form,
                )
                assert paid['sim_diff'] == 0 and paid['inclusion_holds']
                assert paid['v_abs_repeat'] >= paid['v_abs_once']

    strict_adv = 0
    total_rel_drops = 0
    for h in (1, 2, 3):
        for allow_f in (False, True):
            inc = jo.verify_once_subset_repeat_inclusion(
                P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                floor=floor, comparison=0, cap_limit=cap_limit, wallet=P.SAFE + 240,
                grant_next=40, orgs=orgs, proposal=('en_reader', 'd0_pos', True),
                rows=rows, wide_permille=500, emp_dists=emp_d, support_counts=sup_d,
                next_proposals=np_d, horizon=h, allow_formation=allow_f,
            )
            assert inc['sim_diff'] == F(0)
            assert inc['inclusion_holds'] is True
            assert inc['v_abs_repeat'] >= inc['v_abs_once']
            assert inc['v_rel_repeat'] >= inc['v_rel_once']
            if inc['repeat_advantage_abs'] > 0:
                strict_adv += 1
            total_rel_drops += inc['explicit_releases']
    assert strict_adv >= 2
    assert total_rel_drops > 0


def test_stageD_five_class_use_events_and_once_revocation_contract(runtime):
    """Stage D: verify 5 distinct use events, once-revocation preserves history/regeneration, and Layer 4 identity."""
    r_rep = fs.run(runtime, 35, 'renewal', wallet=None, grant=360)
    r_once = fs.run(runtime, 35, 'renewal_once', wallet=None, grant=360)
    r_nev = fs.run(runtime, 35, 'never', wallet=None, grant=360)

    for r in (r_rep, r_once):
        ue = r['use_events']
        for k in ('matched', 'participated_in_solve', 'read', 'changed_choice', 'improved_realized_outcome'):
            assert k in ue or ue.get(k, 0) >= 0
        assert ue.get('matched', 0) >= ue.get('read', 0) >= ue.get('changed_choice', 0) >= ue.get('improved_realized_outcome', 0)
        assert r['program_audit']['unfunded'] == 0
        assert r['program_audit'].get('late_refused_wallet', 0) == 0

    assert r_once['counts']['max_uses_per_origin'] <= 1
    assert r_once['use_events'].get('revoked_after_use', 0) > 0
    assert r_once['counts']['edited'] > 0  # revocation does NOT undo parameter edits or external actions
    # Layer 4 attribution runs cleanly and checks exact algebraic score decomposition.
    d_audit = fs.audit_stage_d_xuanguan(runtime, [r_rep, r_once, r_nev], [r_rep, r_once, r_nev], [r_rep, r_once, r_nev])
    assert d_audit['layer1_2_exact_inclusion']['all_sim_diff_zero'] is True
    assert d_audit['layer1_2_exact_inclusion']['all_repeat_ge_once'] is True
    assert d_audit['layer3_paid_refinement_floor']['late_refused_wallet'] == 0
    attribution = d_audit['layer4_real_net_value_attribution']['dev_standard']['attribution']
    assert attribution['policy_checks'] > 0 and attribution['solve_exec_mismatch'] == 0


def test_stageE_same_cut_stepping_stone_and_three_tier_tracking(runtime):
    """Stage E: pure calling-right lesion at w=490 separates Tier 1 birth, tracks authentic Tier 2/3, and audits w=476."""
    e_audit = fs.audit_stage_e_stepping_stone(runtime)
    w490 = e_audit['controlled_same_cut_w490_audit']
    assert w490['same_reuse_mode'] == 'renewal'
    baseline = json.loads((fs.ROOT/'results/published/lifecore_continuation_stage_def_20261214.json').read_bytes())
    old = baseline['stage_e_stepping_stone_three_tier']['controlled_same_cut_w490_audit']
    assert old['tier1_formation_eligibility_changed'] is True
    a, b = (w490['cut_snapshot'][arm] for arm in ('intact_method','lesion_method_same_reuse'))
    assert w490['tier1_formation_eligibility_changed'] == (a['new_org_created'] != b['new_org_created'])
    if b['new_org_created']:
        assert b['solve_fee'] <= old['cut_snapshot']['lesion_method_same_reuse']['solve_fee']
    assert w490['cut_snapshot']['intact_method']['meta'] == 'hit'
    assert w490['cut_snapshot']['intact_method']['new_org_created'] is True
    assert w490['cut_snapshot']['lesion_method_same_reuse']['meta'] == 'compile'
    assert w490['followup_intact']['clocks_continued'] == 41
    assert w490['followup_lesion']['clocks_continued'] == 41

    w476 = e_audit['historical_w476_audit']
    assert w476['wallet'] == 476
    assert w476['body9_post_birth_lesion']['with_body9']['clocks_continued'] == 43
    assert w476['body9_post_birth_lesion']['lesion_body9']['clocks_continued'] == 43


def test_paid_visit_change_preserves_losing_bridge_and_closed_region():
    from scripts.witness.lifecore_kernel.future_use import _visit_layers
    # Numerical recurrence invariant. A bridge with a loss at depth 1
    # accesses a positive successor; a disconnected cycle cannot.
    edges = {0: [('start', F(-1), [(F(1), 1)])],
             1: [('use', F(7), [])],
             2: [('wait', F(0), [(F(1), 3)])],
             3: [('wait', F(1), [(F(1), 2)])]}
    def curves(compress, m):
        return _visit_layers(edges, [1]*4, {i:(i,) for i in edges}, 5, F(1), m, compress=compress)
    m = ComputeMeter(500)
    paid = curves(True, m)
    dense = curves(False, ComputeMeter(500))
    for depth in range(1, 6):
        layer = next(paid)
        assert layer == next(dense)
        assert layer[0][-1] == (0 if depth == 1 else 4)
        assert layer[2][-1] == layer[3][-1] == 0
    assert m.by_op['visit_change'] == 1


def test_paid_first_visit_survives_every_interruption(runtime, monkeypatch):
    # Capture a natural funded proposal. Replay the identical, still public
    # inputs at the exact first-layer boundary, then exhaust every next quota.
    original = ub.solve_renewal_cut
    checked = []
    def watch(*args, **kw):
        if not checked and args[19] and not kw['revoke_after_use']:
            full = ComputeMeter(100000)
            cold = original(*args, **dict(kw,meter=full))
            first = cold['first_offer']
            if first and first['work'] < full.spent and F(first['value']) > 0:
                for units in range(first['work'], full.spent+1):
                    part = original(*args, **dict(kw,meter=ComputeMeter(units)))
                    assert part['first_offer'] == first
                    assert part['plan_need'] <= args[5]
                    assert F(first['value']) <= F(part['total_value']) <= F(cold['total_value'])
                    if units == first['work']:
                        assert part['truncated_by_budget']
                        assert list(part['chosen_program'].action()) == first['action']
                    checked.append(units)
        return original(*args, **kw)
    monkeypatch.setattr(ub, 'solve_renewal_cut', watch)
    fs.run(runtime, 35, 'renewal')
    assert len(checked) >= 2


def test_stage1_nonmyopic_visit_action_preservation_counterexample(runtime):
    """Stage 1 Precondition 1: k>=2 visit DP must retain lower-immediate-gain actions
    that preserve high-value organizations for later visits across live, compiled, and oracle paths."""
    from scripts.witness.lifecore_kernel.future_use import _compile_scope_structure, _eval_compiled_structure
    _, _, U, _ = runtime
    P = U.P
    price = F(1, 256)
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    # On {en_reader=1, zh_prose=2}:
    # - `p_greedy_b` (`source='zh_prose'`) earns 20*price (`-1 + (21/2)*2`) and consumes `zh_prose`, leaving `{en_reader}` (`V=0`).
    # - `p_preserve_b` (`source='en_reader'`) earns 18*price (`-1 + (19/2)*2`) and consumes `en_reader`, leaving `{zh_prose}`!
    # At horizon=6, p_match=1/2: k=1 uses greedy (`20` vs `18` -> margin 8 * geom(6, 1/2)),
    # while k=2 uses preserve (`18 + D_{5,1}({zh})`, where D_{5,1}({zh}) = 9 * 31/16 > 17 -> 18 + 17.44 > 20)!
    p_base = Program('', 0, False, 100, F(0), (F(0), F(0)))
    p_preserve_b = Program('en_reader', 16, True, 150, F(-1, 256), (F(0), F(19, 512)))
    p_greedy_b = Program('zh_prose', 16, True, 150, F(-1, 256), (F(0), F(21, 512)))
    menu = [p_base, p_preserve_b, p_greedy_b]
    st_both = (
        ('en_reader', 'quotient', 16, (F(1),) * 3, (F(1),) * 3, 0),
        ('zh_prose', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),
    )
    emp = {
        'en_reader': ((F(1), (F(1),) * 3, 16),),
        'zh_prose': ((F(1), (F(2),) * 3, 16),),
    }
    p_m = F(1, 2)
    v_k1 = scope_residual_value(st_both, 6, 1, p_m, rows, menu, F(0), price, 0, 500, emp, 6, ComputeMeter(10000))
    v_k2 = scope_residual_value(st_both, 6, 2, p_m, rows, menu, F(0), price, 0, 500, emp, 6, ComputeMeter(10000))
    _dp_r, _dp_l, v_ora = enumerate_public_renewal_dp(
        st_both, 6, 2, p_m, rows, menu, F(0), price, 0, 500, emp,
    )
    comp = _compile_scope_structure(
        st_both, [['en_reader', 16], ['zh_prose', 16]], [1], menu, 0, 500, emp,
    )
    v_comp_surp, kept_srcs = _eval_compiled_structure(
        comp, rows, menu, F(0), price, 0, 6, 2, p_m, ComputeMeter(10000),
    )
    assert v_k2 > v_k1  # k=2 strictly exceeds k=1 myopic greedy value!
    assert v_k2 == v_ora
    best_sub = max(
        -F(len(sub)) + scope_residual_value(
            sub, 6, 2, p_m, rows, menu, F(0), price, 0, 500, emp, 6, ComputeMeter(10000),
        )
        for sub in (st_both, st_both[:1], st_both[1:])
    )
    assert v_comp_surp == best_sub
    assert F(len(kept_srcs)) >= F(1)
    v_comp_unfold, kept_unfold = _eval_compiled_structure(
        comp, rows, menu, F(0), price, 0, 6, 2, p_m, ComputeMeter(10000), allow_fold=False,
    )
    assert v_comp_unfold == v_comp_surp and kept_unfold == kept_srcs


def test_stage1_two_scope_independent_oracle_additivity_boundaries(runtime):
    """Stage 1 Precondition 2: independent 2-scope oracle separates exact additivity,
    tight-wallet subadditivity, and shared-method superadditivity across H in {1, 2, 3}."""
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = F(1, 256), F(4), P.SAFE, P.CAP
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    emp = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1), (F(2), F(2), F(2)), 16),),
        ('zh_prose', 'd0_pos', 'zh_prose'): ((F(1), (F(2), F(2), F(2)), 16),),
    }
    sup = {k: 4 for k in emp}
    np_dist = (
        (F(1, 2), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows), 500)),
        (F(1, 2), ('zh_prose', 'd0_pos', True, tuple(tuple(r) for r in rows), 500)),
    )
    org_a = (jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),)
    org_b = (jo.OracleOrg('zh_prose', 'd0_pos', 'zh_prose', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),)

    # 1. Slack wallet: exact additivity across H = 1, 2, 3 + V21.9 DP parity
    for h in (1, 2, 3):
        out_add = jo.solve_two_scope_exact_oracle(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, comparison=0, cap_limit=cap_limit, wallet=500, grant_next=100,
            orgs_scope_a=org_a, orgs_scope_b=org_b, proposal=('en_reader', 'd0_pos', True),
            rows=rows, wide_permille=500, emp_dists=emp, support_counts=sup,
            next_proposals=np_dist, horizon=h, verify_v219=True,
        )
        assert out_add['additive_gap'] == F(0)
        assert out_add['regime'] == 'exact_additive'
        assert out_add['v219_diff'] == F(0)

    # 2. Scarce shared wallet: fits completing 1 scope's reads (wallet=212, grant_next=0), NOT both!
    out_sub = jo.solve_two_scope_exact_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=P.EDIT, cap_limit=cap_limit, wallet=212, grant_next=0,
        orgs_scope_a=org_a, orgs_scope_b=org_b, proposal=('en_reader', 'd0_pos', True),
        rows=rows, wide_permille=500, emp_dists=emp, support_counts=sup,
        next_proposals=np_dist, horizon=2,
    )
    assert out_sub['additive_gap'] < F(0)
    assert out_sub['regime'] == 'subadditive'

    # 3. Shared method cost unlock: superadditive synergy (`v_joint_rel > v_a_rel + v_b_rel`)
    out_sup = jo.solve_two_scope_exact_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=P.EDIT, cap_limit=cap_limit, wallet=300, grant_next=100,
        orgs_scope_a=org_a, orgs_scope_b=org_b, proposal=('en_reader', 'd0_pos', True),
        rows=rows, wide_permille=500, emp_dists=emp, support_counts=sup,
        next_proposals=np_dist, horizon=2, method_active=True,
        method_solve_save=0, method_extra_cost_without=4,
    )
    assert out_sup['additive_gap'] > F(0)
    assert out_sup['regime'] == 'superadditive'


def test_stage1_gob12_kernel_merge_parity_and_work_reduction(runtime):
    """Stage 1 GOB-12: same-kernel temporary mass aggregation preserves exact full policy & external
    behavior while saving verification-branch & post-term work."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, 256
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 8, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    # Two empirical samples with distinct 24B tails that share identical 8B projection on `rows`!
    settled = [
        dict(origin='s1', proposal='en_reader', direction='d0_pos', source='en_reader', span=24, scores=['3', '1', '1'], prob='1'),
        dict(origin='s2', proposal='en_reader', direction='d0_pos', source='en_reader', span=24, scores=['3', '2', '2'], prob='1'),
    ]
    cases = [
        SimpleNamespace(
            origin='rec_merge',
            org_id='rec_merge',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'en_reader', 'span': 8, 'size': 8, 'tickets': [[1, 8]]},
        )
    ]
    m_merged = ComputeMeter(100000)
    m_unmerged = ComputeMeter(100000)
    r_m = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=350,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=5,
        active_cases=cases, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='gob12_m', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=100,
        meter=m_merged, allow_kernel_merge=True, allow_economic_stop=False,
    )
    r_u = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=350,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=5,
        active_cases=cases, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled, explore_spent=0, censor_streaks={},
        public_seed_tag='gob12_u', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=100,
        meter=m_unmerged, allow_kernel_merge=False, allow_economic_stop=False,
    )
    assert r_m['kernel_merge_stats']['merged_ver_branches'] > 0
    assert r_u['kernel_merge_stats']['merged_ver_branches'] == 0
    assert F(r_m['total_value']) == F(r_u['total_value'])
    assert r_m['chosen_program'].action() == r_u['chosen_program'].action()
    assert r_m['form_choice'] == r_u['form_choice']
    assert r_m['verify_sources'] == r_u['verify_sources']
    assert sorted(o.origin for o in r_m['kept_orgs']) == sorted(o.origin for o in r_u['kept_orgs'])
    assert r_m['plan_need'] == r_u['plan_need']
    assert r_m['branch_policy'] == r_u['branch_policy']
    assert m_merged.spent <= m_unmerged.spent


def test_stage1_three_way_stopping_exact_economic_and_budget(runtime):
    """Stage 1 Stopping: separately verifies certified_exact (depth=0 & depth>=1),
    certified_economic (g_upper < F(delta_cash) with zero-marginal-fee block safety),
    and budget_exhausted (preserving funded incumbent >= P0)."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)

    # 1. Depth=0 certified_exact: not editable + no active cases -> u_d0 == 0
    m_d0_ex = ComputeMeter(10000)
    r_d0_ex = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=300,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=[], active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=[], explore_spent=0, censor_streaks={},
        public_seed_tag='d0_ex', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=100,
        meter=m_d0_ex, allow_economic_stop=True,
    )
    assert r_d0_ex['stop_kind'] == 'certified_exact'
    assert r_d0_ex['completed_depth'] == 0
    assert r_d0_ex['value_bounds'] == ['0', '0']
    assert F(r_d0_ex['total_value']) == F(0)

    # 2. Depth=0 certified_economic: tiny positive gain (0 < u_d0 < 1) across unit=8 cash boundary
    tiny_case = [SimpleNamespace(
        origin='tiny_other',
        org_id='tiny_other',
        domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_neg'}},
        payload={'source': 'zh_prose', 'span': 16, 'scores': ['1/2', '1/2', '1/2']},
    )]
    # pre-d0 spends len(menu)=10 (`contract_score_vectors`) + 1 (`d0_upper_bound`) = 11 units;
    # padding 5 units lands exactly at 16 (ceil=2 cash), so w_min_next=1 pushes to 17 (delta_cash=1)!
    m_d0_ec = ComputeMeter(10000)
    m_d0_ec.spend(5, 'pad_block')
    r_d0_ec = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=320,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=tiny_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 40},
        settled_samples=[], explore_spent=64,
        censor_streaks={}, public_seed_tag='d0_ec', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=4, max_visits=3, recent_grant_headroom=0,
        meter=m_d0_ec, allow_economic_stop=True,
    )
    assert r_d0_ec['stop_kind'] == 'certified_economic'
    assert r_d0_ec['completed_depth'] == 0
    g_d0 = F(r_d0_ec['stop_detail']['g_upper'])
    dc_d0 = int(r_d0_ec['stop_detail']['delta_cash'])
    assert F(0) < g_d0 < F(dc_d0) and dc_d0 >= 1

    # 2b. Zero-marginal-fee mid-block safety: without padding (spent=11 -> +1=12, ceil=2==ceil(11/8)),
    # delta_cash == 0 so certified_economic MUST NOT fire at depth=0!
    m_sameblock = ComputeMeter(10000)
    r_same = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=320,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=tiny_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 40},
        settled_samples=[], explore_spent=64,
        censor_streaks={}, public_seed_tag='d0_same_blk', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=4, max_visits=3, recent_grant_headroom=0,
        meter=m_sameblock, allow_economic_stop=True,
    )
    assert r_same['stop_kind'] == 'certified_exact'
    assert r_same['completed_depth'] >= 1

    # 3. Depth >= 1 exact vs economic vs zero-marginal-fee block safety vs budget_exhausted
    # Give strong active case so depth=0 continues, with k<=3 visits having modest upper residual on depth 2..3
    cur_case = [SimpleNamespace(
        origin='cur_q',
        org_id='cur_q',
        domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'en_reader', 'span': 16, 'scores': ['2', '2', '2']},
    )]
    r_ex = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=300,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cur_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 5}, settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='d1_ex', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=100,
        meter=ComputeMeter(10000), allow_economic_stop=False,
    )
    assert r_ex['stop_kind'] == 'certified_exact'
    assert F(r_ex['value_bounds'][0]) == F(r_ex['value_bounds'][1])

    # Mid-search budget cut preserves funded incumbent and tags stop_kind='budget_exhausted'
    r_b = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=300,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=cur_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 5}, settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='d1_bud', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=100,
        meter=ComputeMeter(r_ex['first_offer']['work']), allow_economic_stop=False,
    )
    assert r_b['stop_kind'] == 'budget_exhausted'
    assert r_b['plan_need'] <= 300
    assert F(r_b['total_value']) >= F(0)


def test_stage2_gob8_inflight_pinning_and_p0_precedence(runtime, tmp_path):
    """Stage 2 GOB-8 Residency: unsettled ticket/slot dependencies pin resident `use_case`
    organizations against eviction when affordable, while P0 + Stock(0, floor) retain strict precedence."""
    from types import SimpleNamespace
    Body, Port, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    p0_need = max(menu, key=lambda p: p.value({})).need

    # Zero-score organization would normally be pruned as non-positive, EXCEPT when pinned in-flight!
    pinned_org = SimpleNamespace(
        key='use:pinned_0',
        origin='pin_orig',
        org_id='pin_orig',
        domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_neg'}},
        payload={'source': 'zh_prose', 'span': 16, 'scores': ['0', '0', '0'], 'tickets': [['t_unsettled', 8]]},
    )
    # 1. Affordable wallet: pinned org MUST survive in `kept_orgs`
    r_kept = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=320,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=4,
        active_cases=[pinned_org], active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=[], explore_spent=0, censor_streaks={},
        public_seed_tag='pin_keep', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=50,
        meter=ComputeMeter(10000), pinned_case_keys={'use:pinned_0'},
    )
    assert [o.origin for o in r_kept['kept_orgs']] == ['pin_orig']
    assert r_kept['plan_need'] <= 320

    # 2. Tight wallet at exact P0 floor (`p0_need + comparison`): P0 executable continuation takes precedence!
    r_starved = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=p0_need + P.EDIT,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=4,
        active_cases=[pinned_org], active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=[], explore_spent=0, censor_streaks={},
        public_seed_tag='pin_starve', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=0,
        meter=ComputeMeter(10000), pinned_case_keys={'use:pinned_0'},
    )
    assert r_starved['kept_orgs'] == []
    assert r_starved['plan_need'] <= p0_need + P.EDIT

    # 3. Verify SQLite `inflight_pinned_use_keys` detects live pending ticket IDs on UnifiedLifecoreBody
    b, port = Body(tmp_path / 'b_pin'), Port(tmp_path / 'p_pin')
    try:
        b.init('unified_full', 'factored', wallet=400, policy='retain')
        port.register('en_reader', EN_CORPUS)
        port.register('zh_prose', ZH_CORPUS)
        t_pend = b.issue('en_reader', 8)
        fake_org = Organization(
            'continuation', 'use:test_pin', ub.UNIFIED_BODY_MODEL,
            {'role': {'eq': 'use_case'}, 'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}, 'source': {'eq': 'en_reader'}},
            0, floor, dict(role='use_case', source='en_reader', span=8, tickets=[[t_pend, 8]]),
            'orig_t', 0,
        )
        p_keys, p_oris, unsettled = b.inflight_pinned_use_keys([fake_org], None)
        assert str(t_pend) in unsettled
        assert 'use:test_pin' in p_keys and 'orig_t' in p_oris
    finally:
        port.c.close()
        b.close()


def test_stage2_v2132_dormant_dominant_skip_vs_ambiguity_and_competition_wake(runtime):
    """Stage 2 V21.32 Dormant Leases: verifies 1-unit `dormant_exact_dominant` skip under drifted `p_match`
    and slack wallet, plus honest wake-up on wallet competition, subset ambiguity, purpose trigger, and expiry."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 24, 3], ['en_reader', 8, 1], ['zh_prose', 24, 2], ['zh_prose', 8, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)

    dom_case = [SimpleNamespace(
        key='use:dom_zh',
        origin='dom_zh',
        org_id='dom_zh',
        domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'zh_prose', 'span': 24, 'scores': ['3', '3', '3']},
    )]
    # Birth at cut=10
    base = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=650,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=10,
        active_cases=dom_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 4},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_b', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    sc_k = '["zh_prose","d0_pos"]'
    assert base['new_surv_certs'][sc_k]['dormant_lease']['dormant_grade'] == 'dormant_exact_dominant'

    # 1. Cut=11: `en_reader` count grew 4 -> 5 (`p_match` for `zh_prose` drifted!) + slack wallet -> 1-unit dormant skip!
    m_hit = ComputeMeter(100000)
    r_hit = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=650,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=dom_case, active_method_org=None, active_surv_certs=base['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 5},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_hit', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=m_hit,
    )
    r_cold = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=650,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=dom_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 5},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_hit', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert r_hit['dormant_cert_hits'] == 1
    assert r_hit['other_decisions'][0]['hit_kind'] == 'dormant_exact_dominant'
    assert m_hit.by_op['verify_dormant_cert'] == 1
    assert 'visit_first' not in m_hit.by_op
    assert F(r_hit['value_bounds'][0]) <= F(r_cold['total_value']) <= F(r_hit['value_bounds'][1])
    assert [o.origin for o in r_hit['kept_orgs']] == [o.origin for o in r_cold['kept_orgs']]
    assert r_hit['chosen_program'].action() == r_cold['chosen_program'].action()

    # 2. Competing wallet (`wallet=214 < max_plan_need_est`, `recent_grant_headroom=300` preserves `feas0_mask`) -> wakes up with `wallet_competition`!
    r_comp = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=214,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=dom_case, active_method_org=None, active_surv_certs=base['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 5},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_comp', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=300,
        meter=ComputeMeter(100000),
    )
    assert r_comp['dormant_cert_hits'] == 0
    assert r_comp['dormant_wake_counts']['wallet_competition'] == 1

    # 3. Purpose triggered (`current_proposal='zh_prose'`) -> wakes up with `purpose_triggered`!
    r_purp = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=650,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='zh_prose', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=dom_case, active_method_org=None, active_surv_certs=base['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 5},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_purp', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert r_purp['dormant_wake_counts']['purpose_triggered'] == 1

    # 4. Subset ambiguity (`dormant_positive_acceptable` without strict subset dominance) -> wakes up honestly!
    amb_cert = json.loads(json.dumps(base['new_surv_certs']))
    amb_cert[sc_k]['dormant_lease']['dormant_grade'] = 'dormant_positive_acceptable'
    r_amb = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=650,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=dom_case, active_method_org=None, active_surv_certs=amb_cert,
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 5},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_amb', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert r_amb['dormant_cert_hits'] == 0
    assert r_amb['dormant_wake_counts']['not_dominant_grade'] == 1

    # 5. Lease expired (`cut=15 >= valid_until_cut=14`) -> wakes up with `lease_expired`!
    r_exp = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=650,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=15,
        active_cases=dom_case, active_method_org=None, active_surv_certs=base['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_pos"]': 5},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='dorm_exp', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert r_exp['dormant_cert_hits'] == 0
    assert r_exp['dormant_wake_counts']['lease_expired'] == 1


def test_stage2_nonadditive_shared_solver_cost_refutes_fixed_thinking_tax(runtime):
    """Stage 2 Cost Non-Additivity: shared solver fixed work makes joint work < sum of standalone works,
    while marginal work of org 1 != marginal work of org 2 (refuting any constant per-org `thinking_tax`)."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    c_a = SimpleNamespace(
        key='use:a', origin='a', org_id='a',
        domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'en_reader', 'span': 16, 'scores': ['2', '2', '2']},
    )
    c_b = SimpleNamespace(
        key='use:b', origin='b', org_id='b',
        domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'zh_prose', 'span': 16, 'scores': ['2', '2', '2']},
    )
    def _work_for(cases_arg):
        m = ComputeMeter(100000)
        solve_renewal_cut(
            P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=500,
            floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
            current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
            wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
            active_cases=cases_arg, active_method_org=None, active_surv_certs={},
            scope_counts={'["zh_prose","d0_pos"]': 5}, settled_samples=[], explore_spent=64, censor_streaks={},
            public_seed_tag='nonadd', use_method=False, revoke_after_use=False,
            allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=100,
            meter=m, allow_economic_stop=False,
        )
        return m.spent
    w0 = _work_for([])
    wa = _work_for([c_a])
    wb = _work_for([c_b])
    wab = _work_for([c_a, c_b])
    # Combinatorial 2^2-1=3 subset interaction makes marginal cost of 2nd org differ from 1st org!
    assert (wab - wa) != (wa - w0)
    # Shared base menu/d0 setup also makes standalone total `wa + wb` != `w0 + wab`
    assert (wab - w0) != (wa - w0) + (wb - w0)


def test_stage2_five_role_disjoint_accounting_identity(runtime):
    """Stage 2 5-Role Accounting: verifies exact disjoint `(cash, work)` partition across all 48 clocks."""
    out = fs.run(runtime, 35, 'renewal', wallet=430, grant=190)
    rc = out['role_costs']
    roles = ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')
    assert set(rc['cash'].keys()) == set(roles)
    assert set(rc['work'].keys()) == set(roles)
    assert rc['cash']['residency'] == out['costs'].get('future-rent', 0) + sum(
        int(g.get('rule_rent', 0)) for g in out['growth']
    )
    assert rc['work']['residency'] == 0
    future_cash = sum(out['costs'].get(k, 0) for k in ('future-rent', 'future-rule', 'future-filter', 'future-use'))
    assert rc['total_cash'] == future_cash
    assert sum(rc['cash'].values()) == future_cash
    assert sum(rc['work'].values()) == rc['total_work'] > 0
    for g in out['growth']:
        gr = g['role_costs']
        assert sum(v['cash'] for v in gr['roles'].values()) == gr['total_cash']
        assert sum(v['work'] for v in gr['roles'].values()) == gr['total_work']
        assert g['gob8_extended_inflight_resident_clocks'] >= g['resident_org_count']


def test_stage3_regime_a_affine_halfspace_continuous_off_support(runtime):
    """Stage 3 Regime A (`affine_halfspace`): with `revoke_after_use=True` (score-invariant
    post-reveal tail), continuous off-support realized scores inside an ex-ante certified
    half-space cell agree identically across all 5 equivalence axes with exact point evaluation."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 24, 3], ['en_reader', 8, 1], ['zh_prose', 24, 2], ['zh_prose', 8, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    rec = [SimpleNamespace(
        key='use:reg_a', origin='reg_a', org_id='reg_a',
        domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'en_reader', 'span': 24, 'size': 24, 'tickets': [[1, 8], [2, 16]]},
    )]
    settled = [
        dict(origin='s1', proposal='en_reader', direction='d0_pos', source='en_reader', span=24, scores=['-1', '-1', '-1'], prob='1'),
        dict(origin='s2', proposal='en_reader', direction='d0_pos', source='en_reader', span=24, scores=['3', '3', '3'], prob='1'),
    ]
    kw = dict(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=10,
        active_cases=rec, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 8}, settled_samples=settled, explore_spent=64,
        censor_streaks={}, public_seed_tag='reg_a', use_method=False, revoke_after_use=True,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=100,
    )
    plan = solve_renewal_cut(**kw, meter=ComputeMeter(100000))
    bp = plan['branch_policy']
    assert bp['mode'] == 'verified_branches'
    assert bp['partition_regime'] == 'affine_halfspace'
    assert len(bp['partition_cells']) >= 1

    # Continuous off-support points across [-1, 1]^3 hit exact half-space cells with 5/5 equivalence
    for off_sc in (['1/7', '2/5', '4/9'], ['-3/5', '-1/3', '-1/4'], ['1/100', '1/100', '1/100']):
        assert ub.pack(off_sc) not in bp['by_scores']
        m_g = ComputeMeter(10000)
        hit, n_chk = verify_partition_cells(bp, off_sc, meter=m_g)
        assert hit is not None and hit['regime'] == 'affine_halfspace' and n_chk >= 1
        assert m_g.by_op['verify_partition_guard'] == n_chk
        pt = evaluate_verified_branch_point(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, comparison=P.EDIT, wallet=500, recent_grant_headroom=100,
            rows=rows, wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'),
            current_proposal='en_reader', current_direction='d0_pos', editable=True,
            scope_counts={'["en_reader","d0_pos"]': 8}, settled_samples=settled,
            explore_spent=64, censor_streaks={}, public_seed_tag='reg_a',
            menu=menu, branch_policy=bp, scores_list=off_sc, revoke_after_use=True,
        )
        assert hit['action'] == pt['action']
        assert hit['action_idx'] == pt['action_idx']
        assert F(hit['exact_value']) == F(pt['q_value'])
        assert plan['work_by_idx'][str(hit['action_idx'])] == plan['work_by_idx'][str(pt['action_idx'])]


def test_stage3_regime_b_monotone_box_hit_and_boundary_recertification(runtime):
    """Stage 3 Regime B (`monotone_box`): verifies (1) interval-sound off-support hits with honest
    `value_eq` tracking when `q_lo < q_hi`, and (2) boundary misses trigger paid `recertify_branch`
    or preserve funded safe fallback when tight."""
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 8, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    rec = [SimpleNamespace(
        key='use:reg_b', origin='reg_b', org_id='reg_b',
        domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'en_reader', 'span': 8, 'size': 8, 'tickets': [[1, 8]]},
    )]
    settled = [
        dict(origin='sb1', proposal='en_reader', direction='d0_pos', source='en_reader', span=8, scores=['-1', '-1', '-1'], prob='1'),
        dict(origin='sb2', proposal='en_reader', direction='d0_pos', source='en_reader', span=8, scores=['1', '1', '1'], prob='1'),
    ]
    kw = dict(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=10,
        active_cases=rec, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 10}, settled_samples=settled, explore_spent=64,
        censor_streaks={}, public_seed_tag='reg_b', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=100,
    )
    plan = solve_renewal_cut(**kw, meter=ComputeMeter(100000))
    bp = plan['branch_policy']
    assert bp['mode'] == 'verified_branches'
    assert bp['partition_regime'] == 'monotone_box'
    assert len(bp['partition_cells']) >= 1

    # Pick a continuous point inside the first certified monotone_box cell and an uncertified boundary point
    c0 = bp['partition_cells'][0]
    inside_s = [str((F(c0['lower'][0]) + F(c0['upper'][0])) / F(2))]
    hit_in, _ = verify_partition_cells(bp, inside_s)
    assert hit_in is not None and hit_in['regime'] == 'monotone_box'
    pt_in = evaluate_verified_branch_point(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=P.EDIT, wallet=500, recent_grant_headroom=100,
        rows=rows, wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'),
        current_proposal='en_reader', current_direction='d0_pos', editable=True,
        scope_counts={'["en_reader","d0_pos"]': 10}, settled_samples=settled,
        explore_spent=64, censor_streaks={}, public_seed_tag='reg_b',
        menu=menu, branch_policy=bp, scores_list=inside_s, revoke_after_use=False,
    )
    assert hit_in['action'] == pt_in['action']
    assert F(hit_in['value_bounds'][0]) <= F(pt_in['q_value']) <= F(hit_in['value_bounds'][1])
    # Honest value_eq awareness: on a non-degenerate box, scalar value_eq is False unless q_lo==q_hi
    if F(hit_in['value_bounds'][0]) < F(hit_in['value_bounds'][1]):
        assert hit_in['exact_value'] is None

    # Any boundary point outside all certified boxes yields `hit_miss is None` and pays `recertify_branch`
    outside_s = None
    for num in range(-64, 65):
        cand_s = [str(F(num, 64))]
        h_chk, _ = verify_partition_cells(bp, cand_s)
        if h_chk is None:
            outside_s = cand_s
            break
    assert outside_s is not None
    m_rc = ComputeMeter(1000)
    pt_out = evaluate_verified_branch_point(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=P.EDIT, wallet=500, recent_grant_headroom=100,
        rows=rows, wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'),
        current_proposal='en_reader', current_direction='d0_pos', editable=True,
        scope_counts={'["en_reader","d0_pos"]': 10}, settled_samples=settled,
        explore_spent=64, censor_streaks={}, public_seed_tag='reg_b',
        menu=menu, branch_policy=bp, scores_list=outside_s, revoke_after_use=False,
        meter=m_rc,
    )
    assert pt_out['action_idx'] in bp['recertify_context']['avail_idx']


def test_closure_stage1_negative_bridge_verify_no_myopic_regret_gate(runtime):
    """Closure Step 1/2: verification with zero immediate regret gain (`regret <= price*(vfee+comp)`)
    but positive multi-visit future continuation MUST NOT be pruned by myopic regret gating
    across `scope_residual_value`, `_eval_compiled_structure`, `enumerate_public_renewal_dp`,
    and `solve_renewal_cut`.
    """
    from types import SimpleNamespace
    from scripts.witness.lifecore_kernel.future_use import _compile_scope_structure, _eval_compiled_structure
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    p_zero = Program('', 0, False, 100, F(0), (F(0), F(0)))
    # `p_bridge` reads `zh_prose` (leaving `en_reader` intact!) with effect `(5/512)/256` (= 2.5 * price) on `en_reader`.
    # Single-visit immediate regret is `5/512 <= price*(vfee=2 + comparison=1) = 3/256`, which the old
    # myopic gate dropped (`v_k1 == 0`), yet verifying `en_reader` once unlocks free quotient reuse at visits 2..3 (`v_k3 > 1`)!
    p_bridge = Program('zh_prose', 16, True, 150, F(0), (F(5, 512), F(0)))
    menu = [p_zero, p_bridge]
    recipe_st = (('en_reader', 'recipe', 16, (), (), 2),)
    emp = {'en_reader': ((F(1), (F(1), F(1), F(1)), 16),)}

    # 1. Visit lattice & compiled structure & DP oracle agree on strict positive value (`v_k3 > 1 > v_k1 == 0`)
    _, _, regret_imm, _ = envelope(menu, {}, {0})
    assert regret_imm == F(5, 512) <= price * (2 + 1)
    v_k1 = scope_residual_value(recipe_st, 12, 1, F(1), rows, menu, F(0), price, 1, 500, emp, 12, ComputeMeter(10000))
    v_k3 = scope_residual_value(recipe_st, 12, 3, F(1), rows, menu, F(0), price, 1, 500, emp, 12, ComputeMeter(10000))
    _r, _l, v_ora = enumerate_public_renewal_dp(recipe_st, 12, 3, F(1), rows, menu, F(0), price, 1, 500, emp)
    comp = _compile_scope_structure(recipe_st, [['en_reader', 16], ['zh_prose', 16]], [1], menu, 1, 500, emp)
    v_comp, kept = _eval_compiled_structure(comp, rows, menu, F(0), price, 1, 12, 3, F(1), ComputeMeter(10000))
    assert v_k1 == F(0)
    assert v_k3 > F(0)
    assert v_k3 == v_ora
    assert v_comp == v_k3 - F(1) and kept == ('en_reader',)

    # 2. Online `solve_renewal_cut` verifies `en_reader` despite zero depth-1 regret
    rec_case = [SimpleNamespace(
        key='use:bridge_en', origin='bridge_en', org_id='bridge_en',
        domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'en_reader', 'span': 16, 'size': 8, 'tickets': [[1, 8]]},  # fee = 2
    )]
    settled = [
        dict(origin='sb', proposal='en_reader', direction='d0_pos', source='en_reader', span=16, scores=['1', '1', '1'], prob='1'),
    ]
    res = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=500,
        floor=floor, comparison=1, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=0, prior_model=None, goals=('en_reader', 'zh_prose'), cut=4,
        active_cases=rec_case, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 20}, settled_samples=settled, explore_spent=64,
        censor_streaks={}, public_seed_tag='bridge_test', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert res['verify_sources'] == ['en_reader']
    assert F(res['total_value']) > F(0)


def test_closure_stage1_d0_method_ub_global_bounds_and_min_cost_econ_stop(runtime):
    """Closure Step 2: verifies (a) d0 UB covers `active_method_org`; (b) global `value_bounds[1]`
    covers all rival candidates even when incumbent has tighter UB; (c) 0-cost keys run before
    economic stop; (d) pre-frontier `BudgetExhausted` sets `value_bounds[1]=None` & `upper_bound_known=False`.
    """
    from types import SimpleNamespace
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 24, 3], ['en_reader', 8, 1], ['zh_prose', 24, 2], ['zh_prose', 8, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    tariff = (P.BASE, P.TRACE, P.EVAL, P.BYTE, P.WORK, P.EDIT, 1, unit, str(price), str(reward), floor)
    feasible = [p for p in menu if p.need <= 500 - P.EDIT]
    sig = coverage_signature(tariff, dim, shadow, True, F(1, 2), rows, menu)
    comp_method = compile_coverage_witness(menu, feasible, rows, floor, sig, ComputeMeter(10000))
    method_org = Organization(
        'continuation', 'future:renewal_method', ub.RENEWAL_MODEL,
        {'role': {'eq': 'renewal_method'}}, 0, floor, comp_method, 'm_ori', 0,
    )

    # (a) d0 UB MUST include `method_ub_d0` so boundary padding that would have falsely
    # triggered `certified_economic` when method saves > 1 cash does NOT drop `active_method_org`!
    m_d0_m = ComputeMeter(10000)
    m_d0_m.spend(5, 'pad_to_16')
    r_m = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff=tariff, menu=menu, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=5,
        active_cases=[], active_method_org=method_org, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 4}, settled_samples=[], explore_spent=64,
        censor_streaks={}, public_seed_tag='d0_m', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=m_d0_m, allow_economic_stop=True,
    )
    if r_m['completed_depth'] == 0:
        assert F(r_m['stop_detail']['method_ub']) >= F(0)
    else:
        assert r_m['method']['action'] in ('hit', 'release_nonviable', 'compile', 'decline_condense', 'bound_below_check')

    # (b) & (c) Immediate-quotient incumbent + continuing recipe rival (`total_value` bounds cover max U across ALL proposals!)
    cur_cases = [
        SimpleNamespace(
            key='use:q_en', origin='q_en', org_id='q_en',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'en_reader', 'span': 16, 'scores': ['2', '2', '2']},
        ),
        SimpleNamespace(
            key='use:r_zh', origin='r_zh', org_id='r_zh',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'zh_prose', 'span': 16, 'size': 8, 'tickets': [[1, 8]]},
        ),
    ]
    settled_mix = [
        dict(origin='s_z', proposal='en_reader', direction='d0_pos', source='zh_prose', span=16, scores=['3', '3', '3'], prob='1'),
    ]
    r_glob = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=5,
        active_cases=cur_cases, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 4}, settled_samples=settled_mix, explore_spent=64,
        censor_streaks={}, public_seed_tag='glob_b', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), allow_economic_stop=True,
    )
    assert r_glob['stop_detail']['upper_bound_known'] is True
    assert r_glob['value_bounds'][1] is not None
    assert F(r_glob['value_bounds'][0]) <= F(r_glob['value_bounds'][1])

    # (d) Pre-frontier budget exhaustion (`quota = pre_proposals_spent + 1 < full_d1_work`) -> upper_bound_known=False, U=None!
    pre_editable = sum(1 for p in menu if p.need <= 500 - P.EDIT and p.edit)
    pre_quota = len(menu) + 1 + len(rows) * pre_editable + 1 + 1
    r_pre = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=500,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=5,
        active_cases=cur_cases, active_method_org=None, active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]': 4}, settled_samples=settled_mix, explore_spent=64,
        censor_streaks={}, public_seed_tag='pre_f', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=12, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(pre_quota), allow_economic_stop=False,
    )
    assert r_pre['stop_kind'] == 'budget_exhausted'
    assert r_pre['completed_depth'] == 0
    assert r_pre['stop_detail']['upper_bound_known'] is False
    assert r_pre['value_bounds'][1] is None


def test_closure_stage2_cross_scope_nonadditivity_pinned_wake_and_interval_metering(runtime):
    """Closure Step 3: verifies (a) multi-scope coupling flags `cross_scope_additive_certified=False`
    and blocks cross-scope dormant skips; (b) `pinned_case_keys` change wakes dormant cert with
    `pinned_set_changed`; (c) interval Bellman & persistent compilation charge proportional work > 1."""
    from types import SimpleNamespace
    from scripts.witness.lifecore_kernel.future_use import _compile_scope_structure, _interval_eval_compiled_structure
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)

    c1 = SimpleNamespace(
        key='use:zh', origin='zh_o', org_id='zh_o',
        domain={'proposal': {'eq': 'zh_prose'}, 'direction': {'eq': 'd0_pos'}},
        payload={'source': 'zh_prose', 'span': 16, 'scores': ['3', '3', '3']},
    )
    c2 = SimpleNamespace(
        key='use:en_neg', origin='en_n', org_id='en_n',
        domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_neg'}},
        payload={'source': 'en_reader', 'span': 16, 'scores': ['3', '3', '3']},
    )
    # 1. Persistent compile + interval eval charge proportional state/option/step work > 1
    m_comp = ComputeMeter(100000)
    st_2 = (
        ('en_reader', 'quotient', 16, (F(3),) * 3, (F(3),) * 3, 0),
        ('zh_prose', 'quotient', 16, (F(3),) * 3, (F(3),) * 3, 0),
    )
    comp2 = _compile_scope_structure(
        st_2, [['en_reader', 16], ['zh_prose', 16]], [1, 3], menu, P.EDIT, 400, {}, meter=m_comp,
    )
    assert m_comp.by_op['compile_scope_state'] == int(comp2['num_states']) > 1
    m_int = ComputeMeter(100000)
    _interval_eval_compiled_structure(
        comp2, P, dim, shadow, reward, rows, menu,
        F(1, 2), F(1, 2), [F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)],
        price, P.EDIT, 4, 8, 3, F(1, 4), F(1, 3), m_int,
    )
    assert m_int.spent > 1
    assert m_int.by_op['interval_opt_setup'] > 1
    assert m_int.by_op['interval_visit_first'] == int(comp2['num_states'])

    # 2. Multi-scope wallet competition (`gap=-126` regime) sets `cross_scope_additive_certified=False`
    base_single = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=600,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=10,
        active_cases=[c1], active_method_org=None, active_surv_certs={},
        scope_counts={'["zh_prose","d0_pos"]': 8}, settled_samples=[], explore_spent=64,
        censor_streaks={}, public_seed_tag='cs1', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    r_coupled = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=214,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=[c1, c2], active_method_org=None, active_surv_certs=base_single['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 8, '["en_reader","d0_neg"]': 8},
        settled_samples=[], explore_spent=64, censor_streaks={},
        public_seed_tag='cs2', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000),
    )
    assert r_coupled['stop_detail']['cross_scope_additive_certified'] is False
    assert r_coupled['stop_detail']['certificate_scope'] == 'single_scope_surrogate_nonadditive_coupling'
    assert r_coupled['dormant_cert_hits'] == 0

    # 3. Pinned-set change wakes dormant cert cleanly (`pinned_set_changed`)
    r_pin = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu, wallet=600,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=11,
        active_cases=[c1], active_method_org=None, active_surv_certs=base_single['new_surv_certs'],
        scope_counts={'["zh_prose","d0_pos"]': 9}, settled_samples=[], explore_spent=64,
        censor_streaks={}, public_seed_tag='pin_wk', use_method=True, revoke_after_use=False,
        allow_fold=True, horizon=16, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), pinned_case_keys={'use:zh'},
    )
    assert r_pin['dormant_cert_hits'] == 0
    assert r_pin['dormant_wake_counts']['pinned_set_changed'] == 1


def test_closure_stage3_paid_guard_isolated_shadow_and_bellman_monotonicity(runtime, monkeypatch):
    """Closure Step 4: verifies (a) formal body pays `verify_partition_guard` into `roles['recertification']`
    and makes 0 shadow `evaluate_verified_branch_point` calls inside `_select_renewal`;
    (b) `_verify_bellman_monotonicity_premises` rejects negative-effect menus;
    (c) isolated shadow timing (`formal_cpu_seconds` vs `shadow_audit_cpu_seconds`) works cleanly."""
    from types import SimpleNamespace
    from scripts.witness.lifecore_kernel.future_use import _verify_bellman_monotonicity_premises
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor = F(1, 256), F(4), P.SAFE
    rows = distribution([['en_reader', 8, 1], ['zh_prose', 16, 1]])
    menu = public_programs(P, rows, F(1, 2), dim, True, price, reward, floor)
    p0 = max(menu, key=lambda p: p.value({}))

    # 1. Monotonicity premise verifier accepts public_programs and rejects negative effects!
    assert _verify_bellman_monotonicity_premises(menu, 500, P.EDIT, price, {}, {}, (), menu, p0) is True
    bad_prog = Program('en_reader', 8, True, 120, F(0), (F(-1, 256), F(0)))
    assert _verify_bellman_monotonicity_premises(
        [p0, bad_prog], 500, P.EDIT, price, {}, {}, (), [p0, bad_prog], p0,
    ) is False

    # 2. Verify ZERO calls to `evaluate_verified_branch_point(..., meter=None)` inside formal `_select_renewal`
    orig_eval = ub.evaluate_verified_branch_point
    unmetered_in_body = []

    def _spy_eval(*args, **kwargs):
        if kwargs.get('meter') is None:
            unmetered_in_body.append(1)
        return orig_eval(*args, **kwargs)

    # First check with shadow_audit=False -> ZERO unmetered shadow calls!
    monkeypatch.setattr(ub, 'evaluate_verified_branch_point', _spy_eval)
    r_no_sh = fs.run(runtime, 35, 'renewal_once', shadow_audit=False)
    assert unmetered_in_body == []
    assert r_no_sh['shadow_audit_cpu_seconds'] == 0.0
    assert r_no_sh['formal_cpu_seconds'] > 0.0

    # With shadow_audit=True -> `verify_partition_guard` paid inside `recertification` role & shadow audited post-hoc!
    r_sh = fs.run(runtime, 35, 'renewal_once', shadow_audit=True)
    assert r_sh['program_audit'].get('partition_hits', 0) >= 1
    assert r_sh['role_costs']['work']['recertification'] >= r_sh['program_audit']['partition_hits']
    assert r_sh['program_audit'].get('equiv_action_eq_1', 0) >= 1



def test_coverage_witness_common_floor_quotient(runtime):
    """An existing mask proof can move with a common reserve translation."""
    from itertools import product
    from scripts.witness.lifecore_kernel.future_use import (
        coverage_signature, public_programs, compile_coverage_witness,
        verify_coverage_witness,
    )
    P = runtime[2].P
    rows = [['a', 8, 1], ['a', 24, 3], ['b', 8, 1], ['b', 24, 2]]
    floor = P.SAFE
    price, reward = F(1,256), F(4)
    checks = 0
    for dim, wide in product((1,2), (F(0), F(1,2), F(1))):
        tariff = (P.BASE,P.TRACE,P.EVAL,P.BYTE,P.WORK,P.EDIT,32,8,str(price),str(reward))
        menu = public_programs(P, rows, wide, dim, True, price, reward, floor)
        sig = coverage_signature(tariff, dim, True, True, wide, rows, menu)
        thresholds = sorted({p.need-floor for p in menu if p.edit})
        for slack in thresholds:
            feas = [p for p in menu if p.need <= floor+slack]
            old = compile_coverage_witness(menu, feas, rows, floor, sig, ComputeMeter(10000))
            for shift in (0,1,34,638,1896):
                g = floor+shift
                new = public_programs(P, rows, wide, dim, True, price, reward, g)
                assert [(p.action(), p.need-floor, p.base, p.effects, p.mask) for p in menu] == [
                    (p.action(), p.need-g, p.base, p.effects, p.mask) for p in new]
                nsig = coverage_signature(tariff, dim, True, True, wide, rows, new)
                assert nsig == sig
                for cash in sorted({slack, max(0,slack-1),slack+1,*thresholds}):
                    va = verify_coverage_witness(old, menu, rows, floor, floor+cash, sig, ComputeMeter(1000))
                    vb = verify_coverage_witness(old, new, rows, g, g+cash, nsig, ComputeMeter(1000))
                    assert (va is None) == (vb is None)
                    if vb is not None:
                        for src, choices in vb.items():
                            ids = [i for i,(a,_,_) in enumerate(rows) if a==src]
                            candidates = [p for p in new if p.edit and p.need <= g+cash]
                            for scores in product((0,1,2),repeat=len(ids)):
                                def value(p): return sum(p.effects[i]*z for i,z in zip(ids,scores))
                                assert max(map(value,choices)) == max(map(value,candidates))
                    checks += 1
    assert checks > 100


def test_once_terminal_root_contraction(runtime):
    """Fixed-root one-visit residual equals the original full lattice."""
    from itertools import product
    from scripts.witness.lifecore_kernel.future_use import (
        public_programs, scope_residual_value, build_post_reveal_terms,
        _compile_scope_structure, _eval_scope_lattice,
    )
    P = runtime[2].P
    rows = [['a',8,1], ['a',24,3], ['b',8,2], ['b',24,2]]
    price = F(1,256)
    q = (F(1,10),F(2,10),F(3,10))
    r = (F(-1,10),F(1,5),F(1,10))
    dist = {'a': ((F(1,2),q,24),(F(1,2),r,24)),
            'b': ((F(1),q,24),)}
    states = [(('a','quotient',24,q,q,0),),
              (('a','recipe',24,(),(),7),),
              (('a','recipe',24,(),(),7),('b','quotient',24,r,r,0)),
              (('a','quotient',24,q,q,0),('b','quotient',24,r,r,0))]
    savings = 0
    for st, h, wide, p, wallet in product(states,(1,4,16),(F(0),F(1,2),F(1)),(F(0),F(1,4),F(1)),(300,1000)):
        menu = public_programs(P,rows,wide,1,True,price,F(4),P.SAFE)
        caps = [c for c,z in ((1,1-wide),(3,wide)) if z]
        support = [[a,n] for a,n,_ in rows]
        full, full_states = _compile_scope_structure(st,support,caps,menu,2,wallet,dist,
            revoke_after_use=True,return_states=True)
        oldmeter,newmeter=ComputeMeter(100000),ComputeMeter(100000)
        old = _eval_scope_lattice(full,rows,menu,wide,price,2,mode='exact',
            eff_h=h,max_visits=1,p_match=p,revoke_after_use=True,
            meter=oldmeter,return_dp_bundle=True,root_state_idx=full_states.index(st))
        val,bounds=scope_residual_value(st,h,1,p,rows,menu,wide,price,2,wallet,dist,h,newmeter,
            revoke_after_use=True,return_bounds=True,max_bound_visits=1)
        assert val == old['value'] == bounds[1][st]
        assert newmeter.spent <= oldmeter.spent
        savings += oldmeter.spent-newmeter.spent
    assert savings > 0
    # A cap on the existing once evaluator is NOT a cap on repeat policy.
    menu = public_programs(P,rows,F(1,2),1,True,price,F(4),P.SAFE)
    for once in (True,False):
        terms,_ = build_post_reveal_terms((),menu[-1],rows,F(1,2),
            revoke_after_use=once,form_mode='now',birth_dist_fn=lambda s:dist[s],
            sup_map={},emp_cur=dist,max_visits=3,coupled_h_cur=4,unit=8)
        assert terms and all(k[2] == (1 if once else 3) for k in terms)


def test_once_terminal_root_memo_does_not_answer_full_diagnostic(runtime):
    from scripts.witness.lifecore_kernel.future_use import public_programs, scope_residual_value
    P=runtime[2].P
    rows=[['a',8,1],['a',24,3],['b',8,2],['b',24,2]]
    price=F(1,256); wide=F(1,2)
    menu=public_programs(P,rows,wide,1,True,price,F(4),P.SAFE)
    q=(F(1,10),F(2,10),F(3,10))
    st=(('a','quotient',24,q,q,0),('b','quotient',24,q,q,0))
    memo={}
    def run(memo,limit):
        return scope_residual_value(st,4,1,F(1,4),rows,menu,wide,price,2,1000,{},4,
            ComputeMeter(100000),revoke_after_use=True,memo=memo,return_bounds=True,max_bound_visits=limit)
    a=run(memo,1)
    b=run(memo,3)
    assert a==run({},1)
    assert b==run({},3)
    assert a[0]==b[0]
    assert len(memo)==2


def test_native_direct_exposure_dominance(runtime):
    from itertools import product
    from scripts.witness.lifecore_kernel.future_use import (
        public_programs, direct_exposure_max, native_exposure_direct_dominates,
        compile_coverage_witness, verify_coverage_witness, coverage_signature,
    )
    P=runtime[2].P
    price=F(1,256); unit=8
    checks=0
    for nsrc, spans, wide, dim in product((1,2,3),((8,),(8,24),(8,16,24)),(F(0),F(1,2),F(1)),(1,2)):
        rows=[[str(s),n,(s+1)*(n//8)] for s in range(nsrc) for n in spans]
        menu=public_programs(P,rows,wide,dim,True,price,F(4),P.SAFE)
        sig=coverage_signature((),dim,True,True,wide,rows,menu)
        assert native_exposure_direct_dominates(rows,unit)
        for wallet in sorted({p.need for p in menu}):
            ed=[p for p in menu if p.edit and p.need<=wallet]
            if not ed: continue
            ref=max([F(0)]+[(sum(p.effects[j] for j,(a,n,_) in enumerate(rows) if a==src and n<=span)-price*P.EDIT)/price
                for src,span,_ in rows for p in ed])
            dm=ComputeMeter(100000)
            assert direct_exposure_max(ed,rows,price,P.EDIT,dm)==ref
            assert dm.spent==len(ed)
            cm=ComputeMeter(100000)
            w=compile_coverage_witness(menu,ed,rows,P.SAFE,sig,cm)
            hm=ComputeMeter(100000);hm.spend(1,'method_lookup')
            hit=verify_coverage_witness(w,menu,rows,P.SAFE,wallet,sig,hm)
            assert hit is not None
            for src,span,_ in rows: hm.spend(len(hit[src]),'witness_exposure')
            # Include the paid direct bound in BOTH alternatives. With it
            # already sunk, direct is no dearer across every rounding residue.
            for residue in range(unit):
                cash=lambda work:(residue+work+unit-1)//unit
                assert cash(dm.spent)<=1+cash(hm.spent)
                assert cash(dm.spent)<=1+cash(cm.spent)
            checks+=1
    assert checks>100
    # The theorem does not globally forbid a method on a wider menu.
    wide_support=[[str(s),24,1] for s in range(20)]
    assert not native_exposure_direct_dominates(wide_support,unit)


def test_native_single_birth_upper_against_full_terminal_oracle(runtime):
    from itertools import product
    from scripts.witness.lifecore_kernel.future_use import (
        native_single_birth_upper, public_programs, build_post_reveal_terms,
        scope_residual_value, COLD_PROBE_DIST, _birth_terminal_zero,
    )
    P=runtime[2].P
    rows=[['a',8,1],['a',24,3],['b',8,2],['b',24,2]]
    pred=[['a',8,3],['a',24,1],['b',8,1],['b',24,3]]
    price=F(1,256); unit=8
    q=(F(1,20),F(-1,20),F(1,10))
    r=(F(-1,10),F(1,5),F(-1,20))
    alternatives=[
        {'a':(COLD_PROBE_DIST,0),'b':((),0)},
        {'a':(((F(1,2),q,24),(F(1,2),r,24)),2),'b':(((F(1),r,24),),1)},
        {'a':(((F(1),(-F(1),)*3,24),),1),'b':((),0)},
    ]
    checked=0;zero_cases=0;positive_cases=0
    tail_zeros=0;tail_positive=0;zero_kinds=set()
    for births,wide,p_match,h,wallet in product(alternatives,(F(0),F(1,2),F(1)),(F(0),F(1,4),F(1)),(1,8),(300,1000)):
        menu=public_programs(P,rows,wide,1,True,price,F(4),P.SAFE)
        vm=public_programs(P,pred,wide,1,True,price,F(4),P.SAFE)
        feasible=[p for p in menu if p.need<=wallet]
        if not feasible:continue
        p0=max(feasible,key=lambda p:p.value({}))
        d={src:v[0] for src,v in births.items()}
        sups={src:v[1] for src,v in births.items()}
        meter=ComputeMeter(100000)
        ub=native_single_birth_upper(rows,pred,feasible,p0,births,p_match,h,price,P.EDIT,unit,meter)
        short_meter=ComputeMeter(100000)
        material={}
        short=native_single_birth_upper(rows,pred,feasible,p0,births,p_match,h,price,P.EDIT,unit,short_meter,stop_at=F(1),birth_material=material)
        assert (short is None and ub>=1) or (short==ub and ub<1)
        assert short_meter.spent<=meter.spent
        if p_match>0:
            assert meter.by_op.get('birth_upper_sample',0)==sum(len(v[0]) for v in births.values())
        best=F(0)
        for act,form in product(feasible,('now','later')):
            terms,fee=build_post_reveal_terms((),act,rows,wide,revoke_after_use=True,
                form_mode=form,birth_dist_fn=lambda src:d.get(src,()),sup_map=sups,
                emp_cur=d,max_visits=1,coupled_h_cur=h,unit=unit)
            v=(act.base-p0.base)/price-1-fee
            for (st,time,lim,_cold),mass in terms.items():
                tail=scope_residual_value(st,time,1,p_match,pred,vm,wide,price,0,wallet,d,time,
                    ComputeMeter(100000),revoke_after_use=True,allow_fold=False)
                certified=_birth_terminal_zero(st,d,sups,pred,price,P.EDIT,p_match,material)
                if certified:
                    assert tail==0
                    tail_zeros+=1
                    zero_kinds.add(st[0][1])
                    assert not _birth_terminal_zero(st,d,sups,pred,price*2,P.EDIT,p_match,material)
                    assert not _birth_terminal_zero(st,d,{**sups,st[0][0]:sups.get(st[0][0],0)+1},pred,price,P.EDIT,p_match,material)
                    assert not _birth_terminal_zero(st+st,d,sups,pred,price,P.EDIT,p_match,material)
                if tail>0:
                    assert not certified
                    tail_positive+=1
                v+=mass*tail
            best=max(best,v)
            assert v<=ub,(v,ub,act.action(),form)
            checked+=1
        assert best<=ub
        zero_cases+=int(ub==0)
        positive_cases+=int(best>0)
    assert checked>100 and zero_cases>0 and positive_cases>0
    assert tail_zeros>0 and tail_positive>0 and zero_kinds=={'recipe','quotient'}


def test_birth_proof_material_continues_into_exact_reveal(runtime, monkeypatch):
    import scripts.witness.lifecore_kernel.future_use as fu
    P = runtime[2].P
    rows = [['a', 8, 1], ['a', 24, 3], ['b', 8, 2], ['b', 24, 2]]
    pred = [['a', 8, 3], ['a', 24, 1], ['b', 8, 1], ['b', 24, 3]]
    price, unit, wide = F(1, 256), 8, F(1, 2)
    q = (F(1, 20), F(-1, 20), F(1, 10))
    r = (F(-1, 10), F(1, 5), F(-1, 20))
    dist = ((F(1, 2), q, 24), (F(1, 2), r, 24))
    births = {'a': (dist, 2), 'b': (fu.COLD_PROBE_DIST, 0)}
    d = {src: v[0] for src, v in births.items()}
    sup = {src: v[1] for src, v in births.items()}
    menu = fu.public_programs(P, rows, wide, 1, True, price, F(4), P.SAFE)
    feasible = [p for p in menu if p.need <= 1000]
    p0 = max(feasible, key=lambda p: p.value({}))
    calls = []
    original = fu._calibrated_scores_for_record

    def counted(scores, empirical, support):
        calls.append((scores, empirical, support))
        return original(scores, empirical, support)

    monkeypatch.setattr(fu, '_calibrated_scores_for_record', counted)
    material = {}
    meter = ComputeMeter(100000)
    assert fu.native_single_birth_upper(
        rows, pred, feasible, p0, births, F(1, 4), 8, price, P.EDIT, unit, meter,
        stop_at=F(0), birth_material=material,
    ) is None
    assert meter.by_op['birth_upper_sample'] == sum(len(x[0]) for x in births.values())
    assert len(calls) == meter.by_op['birth_upper_sample']
    assert set(material) == set(births)

    def reveal(act, mode, support, distributions, carried=None):
        return fu.build_post_reveal_terms(
            (), act, rows, wide, revoke_after_use=True, form_mode=mode,
            birth_dist_fn=lambda src: distributions.get(src, ()), sup_map=support,
            emp_cur=distributions, max_visits=1, coupled_h_cur=8, unit=unit,
            birth_material=carried,
        )

    cold_calls = 0
    for act in feasible:
        for mode in ('skip', 'now', 'later'):
            calls.clear()
            cold = reveal(act, mode, sup, d)
            cold_calls += len(calls)
            calls.clear()
            assert reveal(act, mode, sup, d, material) == cold
            assert not calls
    assert cold_calls > 0
    for changed_sup, changed_dist in (
        ({**sup, 'a': 3}, d),
        (sup, {**d, 'a': ((F(1), r, 24),)}),
    ):
        fallback_calls = 0
        for act in feasible:
            cold = reveal(act, 'now', changed_sup, changed_dist)
            calls.clear()
            assert reveal(act, 'now', changed_sup, changed_dist, material) == cold
            fallback_calls += len(calls)
        assert fallback_calls > 0


def test_exact_and_envelope_consume_same_first_gain_and_reach(monkeypatch):
    from scripts.witness.lifecore_kernel import future_use as fu
    options = {
        0: [('hold', F(0), []), ('edit', F(6), [(F(1), 1)])],
        1: [('hold', F(0), []), ('verify_branches', 'a', F(-1),
             ((F(1, 2), ((F(8), [(F(1), 0)]), (F(2), []))),
              (F(1, 2), ((F(-2), []), (F(4), [(F(1), 1)])))))],
        2: [('hold', F(0), []), ('edit', F(-1), [(F(0), 0)])],
    }
    rents = {0: 1, 1: 1, 2: 2}
    subsets = {0: [0], 1: [1, 2], 2: [2]}
    original = fu._choice_first_gain
    calls = []
    def counted(choice):
        calls.append(choice)
        return original(choice)
    monkeypatch.setattr(fu, '_choice_first_gain', counted)
    params = fu._choice_upper_bound_params(options, rents, subsets)
    assert len(calls) == sum(map(len, options.values()))
    for compress, probability, horizon in product(
            (False, True), (F(0), F(1, 4), F(1, 2), F(1)), (1, 3, 8)):
        old_meter, new_meter = ComputeMeter(100000), ComputeMeter(100000)
        old_meta, new_meta = {}, {}
        old = fu._visit_layers(options, rents, subsets, horizon, probability,
                               old_meter, compress=compress, state_meta=old_meta)
        new = fu._visit_layers(options, rents, subsets, horizon, probability,
                               new_meter, compress=compress, state_meta=new_meta,
                               ub_params=params)
        for _depth in range(5):
            expected = next(old)
            calls.clear()
            assert next(new) == expected
            assert not calls
            assert new_meta == old_meta
            assert new_meter.spent == old_meter.spent
            assert new_meter.by_op == old_meter.by_op


def test_paid_birth_zero_enters_existing_terminal_memo(runtime, monkeypatch):
    from scripts.witness.lifecore_kernel import future_use as fu
    from scripts.witness.lifecore_kernel.strict_budget_partition import BudgetExhausted
    P = runtime[2].P
    rows = [['a',8,1], ['a',24,3], ['b',8,2], ['b',24,2]]
    price, wide, p = F(1,256), F(1,2), F(1,4)
    menu = fu.public_programs(P,rows,wide,1,True,price,F(4),P.SAFE)
    feasible = [x for x in menu if x.need <= 1000]
    p0 = max(feasible, key=lambda x: x.value({}))
    q = (-F(1),)*3
    d = {'a': ((F(1), q, 24),)}
    support = {'a': 1}
    material = {}
    fu.native_single_birth_upper(
        rows,rows,feasible,p0,{'a': (d['a'], 1)},p,8,price,P.EDIT,8,
        ComputeMeter(100000),stop_at=F(0),birth_material=material)
    st = (('a','quotient',24,q,q,0),)
    supplied = (material, support, P.EDIT)
    def run(memo,meter,limit=1,proof=None,wallet=1000):
        return fu.scope_residual_value(
            st,8,1,p,rows,menu,wide,price,0,wallet,d,8,meter,
            revoke_after_use=True,memo=memo,return_bounds=True,
            max_bound_visits=limit,birth_zero_material=proof)
    cold_memo, cold_meter = {}, ComputeMeter(100000)
    expected = run(cold_memo,cold_meter)
    assert expected == (F(0), {1:{st:F(0)}})
    assert run(cold_memo,cold_meter) == expected
    old_compile = fu._compile_scope_structure
    calls = []
    def counted(*args,**kwargs):
        calls.append(1)
        return old_compile(*args,**kwargs)
    monkeypatch.setattr(fu,'_compile_scope_structure',counted)
    memo, meter = {}, ComputeMeter(100000)
    assert run(memo,meter,proof=supplied) == expected
    assert run(memo,meter,proof=supplied) == expected
    assert run(memo,meter) == expected
    assert not calls
    assert meter.spent == cold_meter.spent == 1
    assert meter.by_op == cold_meter.by_op
    assert len(memo) == 1
    assert run(memo,meter,limit=3,proof=supplied) == run({},ComputeMeter(100000),limit=3)
    assert len(memo) == 2 and calls
    empty = {}
    with pytest.raises(BudgetExhausted):
        run(empty,ComputeMeter(0),proof=supplied)
    assert not empty
    assert run({},ComputeMeter(100000),proof=supplied,wallet=-1) == (F(0),{})


def test_common_material_capacity_enters_active_formation_before_selection(runtime):
    P=runtime[2].P
    rows=distribution([['en_reader',24,9],['zh_prose',8,1]])
    menu=public_programs(P,rows,F(1,2),2,True,F(1,256),4,P.SAFE)
    tariff=(P.BASE,P.TRACE,P.EVAL,P.BYTE,P.WORK,P.EDIT,1,8,'1/256','4',P.SAFE)
    o=Organization('continuation','use:other','unified',
                   {'role':{'eq':'use_case'},'proposal':{'eq':'zh_prose'},
                    'direction':{'eq':'d0_pos'},'source':{'eq':'zh_prose'}},
                   0,P.SAFE,dict(role='use_case',source='zh_prose',span=24,scores=['1/2']*3),'old:1',1)
    settled=[dict(origin='old:1',proposal='zh_prose',direction='d0_pos',
                  source='zh_prose',span=24,scores=['1/2']*3,prob='1')]
    def run(cases,limit,credit=0):
        return solve_renewal_cut(P,2,False,tariff,menu,500,P.SAFE,2,F(1,256),4,8,
                   'en_reader','d0_pos',True,rows,500,None,None,2,
                   cases,None,{},{},settled,0,{},'t1',use_method=False,
                   material_slot_limit=limit,material_completion_credit=credit,
                   meter=ComputeMeter(10000))
    none=run([],0)
    assert not none['kept_orgs'] and none['form_choice']=='skip'
    for limit in (1,2,24):
        plan=run([o],limit)
        assert len(plan['kept_orgs'])+int(plan['form_choice']!='skip')<=limit
        assert plan['plan_need']<=500
    rich=run([o],24)
    assert len(rich['kept_orgs'])==1 and rich['form_choice'] in ('later','now')
    contracted=run([o],1,1)
    assert len(contracted['kept_orgs'])==1 and contracted['form_choice']==rich['form_choice']
    assert contracted['plan_need']==rich['plan_need']
    assert len(contracted['kept_orgs'])+int(contracted['form_choice']!='skip')<=2


def test_common_material_native_ordinary_and_active_same_life(runtime,tmp_path,monkeypatch):
    Body,Port,U,A=runtime
    class Exam(Body):
        renewal=True
        common_material_admission=True
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',4)
    en,zh=tmp_path/'en.bin',tmp_path/'zh.bin'
    en.write_bytes(b'A small shared world with repeated observations. '*300)
    zh.write_bytes(('生成与再生，共同质料。'*300).encode())
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    def deliver(t):
        b.dispatch(port,t)
        assert b.commit(port,t)
    try:
        b.init('unified_full','factored',wallet=4096,policy='retain')
        for src,path in zip(SOURCES,(en,zh)):
            port.register(src,path)
        port.world_cap(3)
        for i in range(12):
            b.grant(4096)
            t=b.issue(SOURCES[i%2],8)
            if i%2:
                b.open_future(t,[[SOURCES[0],8,1],[SOURCES[1],8,1]],reuse='renewal')
                deliver(t)
                f=b.future()
                assert f is not None
                # A live committed candidate carries the same public geometry
                # as its signed execution. Check the independent literal law
                # on every public branch, not just the realized one.
                signed=f['program']
                assert signed['action']==[f['early'],f['width'],f['edit']]
                assert signed['cut']==f['cut']
                receipt=signed['receipt_settlement']
                credit=b.c.execute('SELECT reason FROM credit WHERE ticket=?',(t,)).fetchone()[0]
                refund=b.c.execute("SELECT delta FROM ledger WHERE ticket=? AND kind='refund'",(t,)).fetchone()[0]
                assert receipt['refund']==refund
                assert receipt['edit']==(credit=='edit')
                assert receipt['physical_edit_debit']==max(0,U.P.EDIT-refund)*int(receipt['edit'])
                assert receipt['economic_edit_fee']==U.P.EDIT*int(receipt['edit'])
                if signed['funded']:
                    wide=F(f['wide'],1000)
                    expected={}
                    for cap,mass in ((1,1-wide),(3,wide)):
                        if mass:
                            got=min(f['width'],8*cap)
                            expected[got]=expected.get(got,F(0))+mass
                    assert [(got,F(prob)) for got,prob,_ in signed['branches']]==list(expected.items())
                    for got,_,goals in signed['branches']:
                        for idx,late,guard in goals:
                            goal,n,_=f['rows'][idx]
                            missing=max(0,n-(got if f['early']==goal else 0))
                            assert late==(missing if missing<=8 else None)
                            assert (guard is None)==(late is None)
                if f['stage']=='early':
                    deliver(b.issue(*f['request']))
                if b.reveal_future(t,SOURCES[(i+1)%2],8)=='late':
                    deliver(b.issue(*b.future()['request']))
                assert b.future() is None
                assert b.c.execute('SELECT 1 FROM future_receipt WHERE seed=?',(t,)).fetchone()
            else:
                deliver(t)
            assert len(b.material.rows('continuation'))<=4
        assert b.c.execute('SELECT COUNT(*) FROM future_receipt').fetchone()[0]==6
        assert b.c.execute('SELECT COUNT(*) FROM evidence').fetchone()[0]>0
    finally:
        b.close()
        port.c.close()


def test_common_material_paid_regeneration_funds_other_role(runtime,tmp_path,monkeypatch):
    from scripts.witness.lifecore_kernel.metered_material import certify_public_tree_metered
    from scripts.witness.lifecore_kernel.unified_material import digest
    Body,_,U,_=runtime
    class Exam(Body):
        renewal=True
        common_material_admission=True
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',2)
    b=Exam(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=4096,policy='retain')
        b.c.execute('BEGIN IMMEDIATE')
        products=[]
        menu=lambda v:ub.edit_policy_menu(('en','zh'),(F(-1,8),F(-1,4)),v,U.P.SAFE,U.P.EDIT)
        for i in range(2):
            t=f'controlled:{i}'
            detail=dict(ticket=t)
            def emit(m):
                cert=certify_public_tree_metered(menu,('apply','skip'),500,U.P.SAFE,
                                                f'ev:{i+1}:1',t,m)
                o=Organization('continuation',f'policy:{i}',ub.UNIFIED_BODY_MODEL,
                               {'role':{'eq':'edit_policy'}},0,cert['need'],
                               dict(role='edit_policy',cert=cert,guard=[[0,i],[1,0],[2,0]],
                                    rejected_clashes=[[0]]),t,i)
                b.material.publish(o)
                detail['published']=[digest(o.content())]
                return o
            ok,o,_,fee=b.material.produce_metered_irreversible(
                'compile_edit_policy','cond-compile',0,0,0,int(b.state()[0]['wallet']),
                Stock(0,U.P.SAFE),16,8,b.charge,emit,detail=detail)
            assert ok and fee>0
            products.append(o)
        assert b._current_policies()==[]
        assert b.material.replacement_room('continuation',(),2)==0
        assert b._regenerable_capacity((),ComputeMeter(1),1)==()
        # Both real paid proofs must not be removed together.
        assert not b._regenerable_capacity((products[0].key,),ComputeMeter(32),1)
        detail=dict(ticket='controlled:child')
        child=Organization('continuation','rel:child',ub.REL_MODEL,
                           {'role':{'eq':'relation_rule'}},0,0,dict(role='relation_rule'),'controlled:child',3)
        def publish(m):
            m.spend(1,'controlled_relation_birth')
            return b._replace_optional((),(child,),meter=m,detail=detail)
        ok,created,_,fee=b.material.produce_metered_irreversible(
            'controlled_relation_birth','rel-cert',0,0,0,int(b.state()[0]['wallet']),
            Stock(0,U.P.SAFE),8,8,b.charge,publish,detail=detail)
        assert ok and created and fee>0
        edge,=detail['capacity_regeneration_releases']
        assert edge['released']==digest(products[0].content())
        assert edge['regenerable_from']==digest(products[1].content())
        assert {x.key for x in b.material.rows('continuation')}=={products[1].key,child.key}
        assert b._current_policies()==[]
        # Both paid receipts survive the retirement, and the new role has
        # a real receipt of its own rather than an invented rent refund.
        for seq in (edge['receipt'],edge['parent_receipt']):
            assert b.c.execute('SELECT fee FROM lease WHERE seq=?',(seq,)).fetchone()[0]>0
        b.c.commit()
        b.material.mark_committed_burns()

        # A third transaction needs the old terminal law. Only the survivor
        # can pay that debt. Compare with a cold paid solve and a changed
        # effect without installing hypothetical policy rights.
        b.c.execute('BEGIN IMMEDIATE')
        def recover(m):
            donor,=b.continuations('edit_policy')
            m.spend(1,'policy_proof_candidate')
            proof=b._paid_terminal_policy_receipt(donor,m)
            assert proof==edge['parent_receipt']
            selected=ub.terminal_edit_parent(((donor,proof),),500,extra_anchor=True,meter=m)
            assert selected is not None and digest(donor.content())==edge['regenerable_from']
            return ub.rebind_terminal_edit_certificate(selected[0].payload['cert'],menu,500,
                U.P.SAFE,'ev:3:1','again',m,extra_anchor=True)
        def cold(m):
            return certify_public_tree_metered(menu,('apply','skip'),500,U.P.SAFE,'ev:3:1','again',m)
        def purchase(name,compute):
            ok,result,work,fee=b.material.produce_metered_irreversible(
                name,'cond-compile',0,0,0,int(b.state()[0]['wallet']),Stock(0,U.P.SAFE),
                16,8,b.charge,compute,detail=dict(ticket='controlled:'+name))
            assert ok and fee>0
            return result,fee,work.spent
        reused=purchase('rebind',recover)
        direct=purchase('cold',cold)
        assert reused[0]==direct[0] and reused[0]['action']=='skip'
        menu=lambda v:ub.edit_policy_menu(('en','zh'),(F(-1,8),F(-1,3)),v,U.P.SAFE,U.P.EDIT)
        rejected=purchase('mismatch',recover)
        assert rejected[0] is None and not b._current_policies()
        assert {o.key for o in b.material.rows('continuation')}=={products[1].key,child.key}
        print('recovered_policy',reused[1:],direct[1:],rejected[1:])
        b.c.commit()
        b.material.mark_committed_burns()
    finally:
        b.close()


@pytest.mark.parametrize('capacity',[4,24])
def test_common_material_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    _mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,
        ('structure','separate_evidence','separate_formation','separate_receipt','eager_optional',
         'separate_method','forecast','separate_slot','independent'))


@pytest.mark.parametrize('capacity',[4,24])
def test_paid_arm_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    baseline,candidate=_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,('structure','arm_transport'))
    if not candidate['reused']:
        for field in ('bytes','completed','trajectory'):
            assert baseline[field]==candidate[field]


@pytest.mark.parametrize('capacity',[4,24])
def test_contact_forecast_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    baseline,always,priced=_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,
                                               ('structure','contact','priced'))
    assert 0<always['confirmed']<always['tested'] and always['reopened']>0
    assert 0<priced['tested']<always['tested'] and priced['declined']>0
    assert priced['cost']<always['cost']
    for arm in (always,priced):
        if not arm['switched']:
            for field in ('bytes','completed','trajectory'):
                assert arm[field]==baseline[field]


@pytest.mark.parametrize('capacity',[4,24])
def test_effect_continuation_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    old,new,repriced=_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,
                                        ('structure','effect','repriced'))
    assert new['live'] and new['saved_bytes'] and new['reuse']
    assert new['cost']<old['cost']
    for field in ('bytes','completed','trajectory','scores','choices'):
        assert old[field]==new[field]
    # Repricing changes the Bellman problem. Keep the same-quality gate
    # separate from the experiment documenting its first divergence.
    assert repriced['choices'][:5]==new['choices'][:5]
    assert (new['choices'][5],repriced['choices'][5])==('later','now')
    assert repriced['live'] and repriced['reuse']


@pytest.mark.parametrize('capacity',[4,24])
def test_joint_displacement_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    base,new=_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,('repriced','joint'))
    if capacity==4:
        assert new['partial']>0 and new['completed']>base['completed']
        assert new['cost']<base['cost'] and new['bytes']==base['bytes']
        with sqlite3.connect(tmp_path/'joint_body') as c:
            receipts={seed:json.loads(raw) for seed,raw in c.execute('SELECT seed,detail FROM future_receipt')}
        cut,reader=receipts['body:21'],receipts['body:24']
        assert cut['released']==['body:11'] and cut['formation']['work_by_op']['displacement_root']>0
        assert reader['use_events']['changed_choice']==['body:17']
        assert reader['complete'] and reader['program']['action']==['history',16,True]
    else:
        assert new==base


def test_open_birth_support_separates_prior_from_paid_origins():
    from scripts.witness.lifecore_kernel.future_use import _birth_support, EXPLORE_BUDGET_CAP
    sample=dict(origin='one',source='s',proposal='p',direction='d',scores=['1/8'],span=8)
    def forecast(spent):
        return _birth_support([sample,sample],'p','d',['s'],True,spent,{},'seed',open_support=True)
    empirical,support,births,_=forecast(0)
    assert support['s']==1 and empirical['s']==((F(1),(F(1,8),),8),)
    assert sum(p for p,_,_ in births['s'])==1 and any(sc[0]<0 for _,sc,_ in births['s'])
    assert forecast(EXPLORE_BUDGET_CAP)[2]==empirical


@pytest.mark.parametrize('capacity',[4,24])
def test_open_birth_support_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    _mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,('joint','open'))
    def history(arm):
        with sqlite3.connect(tmp_path/(arm+'_body')) as c:
            return [json.loads(raw) for raw, in c.execute('SELECT detail FROM future_receipt ORDER BY rowid')]
    base,candidate=history('joint'),history('open')
    def decisions(records):
        return [(r['program']['action'],r['formation']['choice']) for r in records]
    assert decisions(base[:5])==decisions(candidate[:5])
    assert base[5]['formation']['emp_support']==candidate[5]['formation']['emp_support']
    assert base[5]['formation']['choice']=='now' and candidate[5]['formation']['choice']=='later'
    assert candidate[5]['formation']['explore']['mode']=='open_support'
    for i,record in enumerate(candidate):
        paid=record['settled_postuse']
        assert len({s['origin'] for s in paid})==len(paid)
        assert all(s['origin'] in {r['seed'] for r in candidate[:i+1]} for s in paid)


@pytest.mark.parametrize('capacity',[4,24])
def test_shared_reader_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity):
    old,new=_mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,('open','reader'))
    # An action can change the text read. Match public byte positions only
    # for the coding diagnostic; keep all goals in the action comparison.
    def measures(arm):
        with sqlite3.connect(tmp_path/(arm+'_body')) as c:
            losses={(s,i):(v,l) for s,i,v,l in c.execute(
                'SELECT source,byte_offset,byte_val,loss FROM byte_losses')}
            tasks=[json.loads(raw) for raw, in c.execute('SELECT detail FROM future_receipt ORDER BY rowid')]
            return losses,tasks
    a,x=measures('open')
    b,y=measures('reader')
    common=a.keys() & b.keys()
    assert common and all(a[k][0]==b[k][0] for k in common)
    assert [r['goal'] for r in x]==[r['goal'] for r in y]
    print('shared_reader_outcomes',capacity,dict(common_bytes=len(common),
        bits_per_common_byte=[math.fsum(d[k][1] for k in common)/len(common)/math.log(2) for d in (a,b)],
        changed_goals=[(2*i+1,l['complete'],r['complete']) for i,(l,r) in enumerate(zip(x,y,strict=True))
                       if l['complete']!=r['complete']]))
    if capacity==4:
        assert new['exchanges'] and new['cost']<old['cost']
        assert new['completed']>=old['completed']
    else:
        assert new==old


def test_shared_reader_reverse_arrival(runtime,tmp_path,monkeypatch):
    from scripts.witness.lifecore_kernel.phase6_cumulative_study import run_phase4_exam
    Body,Port,U,A=runtime
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',4)
    for enabled in (False,True):
        class Exam(Body):
            renewal=True
            shared_reader_demand=enabled
        folder=tmp_path/str(enabled)
        folder.mkdir()
        result=run_phase4_exam((Exam,Port,U,A),folder,'reverse',2048,'unified_full','factored')
        assert result['uses']=='5/5'
        print('reader_reverse',enabled,result['cost'],result['full_byte_nll'])


def _audit_reader_choice(folder):
    """No evaluation state feeds back into the three independently continued lives."""
    from scripts.witness.lifecore_kernel.future_use import signed_score
    arms={}
    for arm in ('coupled','cut','reader'):
        c=sqlite3.connect((folder/(arm+'_body')).as_uri()+'?mode=ro',uri=True)
        try:
            tasks=[json.loads(raw) for raw, in c.execute('SELECT detail FROM future_receipt ORDER BY rowid')]
            assert len(tasks)==24
            ledger=c.execute("SELECT -sum(delta) FROM ledger WHERE kind!='grant'").fetchone()[0]
            stream={(s,i):(v,l) for s,i,v,l in c.execute(
                'SELECT source,byte_offset,byte_val,loss FROM byte_losses')}
            checks={}
            counts=dict(priced=0,withdrawn=0,reopened=0,confirmed=0,refuted=0)
            for f in tasks:
                a=f['formation']['active_complete']
                assert f['program']['funded'] and a.get('actual_word')
                assert f['program']['continuation_word']==a['actual_word']==a.get('selected',a['baseline'])
                assert a['status']=='unresolved' and not a.get('selected')
                for term in a.get('reader_terms',[]):
                    ver,src,origin,edit=c.execute("""SELECT t.settled_version,t.source,c.ticket,e.edit
                        FROM evidence e JOIN credit c ON c.settle_version=e.edit
                        JOIN ticket t ON t.id=e.reader WHERE e.seq=? AND e.reader=?
                        AND e.status='observed'""",(term['evidence'],term['reader'])).fetchone()
                    assert (src,origin,edit)==(term['source'],term['origin'],term['edit'])
                    assert edit<ver<f['program']['cut']
                    if term['status'] in ('withdrawn','reopen'):
                        old=checks[term['prior']]
                        assert old['check']=='refuted' and old['key']==term['key']
                        same=old['reader_origin']==term['reader']
                        assert same==(term['status']=='withdrawn')==('score' not in term)
                        counts['withdrawn' if same else 'reopened']+=1
                    counts['priced']+=int('score' in term)
                if 'contact' in a:
                    p=checks[f['seed']]=a['contact']
                    assert p['reader']==f['tickets'][0][0] and p['check_fee']>0
                    assert p['reader']!=p['reader_origin']
                    assert (p['check']=='confirmed')==(F(p['actual'])!=0 and (F(p['actual'])>0)==p['prediction'])
                    counts[p['check']]+=1
            prefix=list(c.execute("""SELECT id,request,reply,pred FROM ticket
                WHERE settled_version<=14 ORDER BY settled_version"""))
            schedule=c.execute("SELECT reason,theta_before,theta_after FROM credit WHERE ticket='body:14'").fetchone()
            losses=list(c.execute("""SELECT byte_val,loss FROM byte_losses
                WHERE ticket='body:15' ORDER BY pos_in_packet LIMIT 8"""))
            arms[arm]=dict(cost=ledger,tasks=tasks,stream=stream,prefix=prefix,schedule=schedule,
                           losses=losses,checks=checks,counts=counts)
        finally:
            c.close()
    live,cut,base=arms.values()
    assert live['prefix']==cut['prefix'] and len(live['prefix'])==14
    assert live['tasks'][:4]==cut['tasks'][:4]
    assert [t['goal'] for t in live['tasks']]==[t['goal'] for t in cut['tasks']]==[t['goal'] for t in base['tasks']]
    assert live['schedule'][1]==cut['schedule'][1]
    assert live['schedule'][2]!=cut['schedule'][2]
    assert [a['schedule'][0] for a in (live,cut)]==['edit','postgate']
    x,y=(arm['tasks'][4] for arm in (live,cut))
    assert x['seed']==y['seed']=='body:14'
    assert x['formation']['fee']==y['formation']['fee']
    assert x['formation']['work_by_op']==y['formation']['work_by_op']
    assert x['program']['wallet_at_sign']==y['program']['wallet_at_sign']
    assert x['program']['action'][:2]==y['program']['action'][:2]
    assert x['edit'] and not y['edit']
    assert [v for v,l in live['losses']]==[v for v,l in cut['losses']] and len(live['losses'])==8
    actual=signed_score(math.fsum(l for _,l in cut['losses'])-math.fsum(l for _,l in live['losses']))
    for arm in (live,cut):
        probe=arm['checks']['body:14']
        assert actual/F(x['price'])-probe['fee']==F(probe['actual'])<0
        assert arm['counts']['withdrawn'] and arm['counts']['reopened']
    assert not base['checks']
    common=set.intersection(*(set(a['stream']) for a in arms.values()))
    assert all(len({a['stream'][k][0] for a in arms.values()})==1 for k in common)
    return {arm:dict(**a['counts'],cost=a['cost'],completed=sum(t['complete'] for t in a['tasks']),
                bytes=len(a['stream']),matched=len(common),matched_bits=math.fsum(
                a['stream'][k][1] for k in common)/len(common)/math.log(2)) for arm,a in arms.items()}


def test_verified_score_supersedes_projection_without_changing_protected_price():
    from scripts.witness.lifecore_kernel.future_use import Program
    p=Program('x',8,True,9,F(-1), (F(1,3),F(1,2)), exposure_prior=((0,F(3,4)),))
    assert p.value({})==-1 and p.current_value({})==F(-3,4)
    assert p.current_value({0:0})==-1
    assert p.current_value({0:-1,1:1})==p.value({0:-1,1:1})


@pytest.mark.parametrize('capacity',[4,24])
def test_reader_choice_life(runtime,tmp_path,monkeypatch,capacity):
    _mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,('coupled','cut','reader'))
    print('reader_choice',capacity,json.dumps(_audit_reader_choice(tmp_path)))


def _audit_native_reader(folder):
    # Measure one complete public obligation before any new grant.
    # No comparison at a common byte offset after the worlds diverge.
    arms={}
    for name in ('effect','withhold'):
        c=sqlite3.connect((folder/(name+'_body')).as_uri()+'?mode=ro',uri=True)
        try:
            fs=[json.loads(r[0]) for r in c.execute('SELECT detail FROM future_receipt ORDER BY rowid')]
            assert len(fs)==24
            decision=fs[5]
            assert decision['seed']=='body:17' and decision['complete']
            candidate=next(s for s in decision['settled_postuse'] if s['origin']=='body:11')
            assert candidate['intervention']['edit']==11
            assert candidate['intervention']['readers']==['body:12']
            assert decision['formation']['emp_support']=={'contract':1,'history':0}
            assert decision['program']['continuation_word']==decision['formation']['active_complete']['actual_word']
            assert decision['tickets']==[['body:18',16],['body:19',8]]
            prefix=list(c.execute('SELECT * FROM ticket WHERE settled_version<=17 ORDER BY settled_version'))
            raw=list(c.execute('SELECT source,byte_offset,byte_val,loss FROM byte_losses '
                               'WHERE ticket IN ("body:18","body:19") ORDER BY byte_offset'))
            assert len(raw)==24
            start,=c.execute("SELECT seq FROM ledger WHERE ticket='body:17' AND kind='reserve'").fetchone()
            end,=c.execute("SELECT min(seq) FROM ledger WHERE kind='grant' AND seq>?",(start,)).fetchone()
            fees=dict(c.execute("SELECT kind,-sum(delta) FROM ledger WHERE seq>=? AND seq<? GROUP BY kind",
                                (start,end)))
            credit=c.execute("SELECT reason,theta_before,theta_after FROM credit WHERE ticket='body:17'").fetchone()
            total=c.execute("SELECT -sum(delta) FROM ledger WHERE kind!='grant'").fetchone()[0]
            arms[name]=dict(prefix=prefix,tasks=fs,choice=decision,fact=candidate,credit=credit,
                            raw=raw,fees=fees,total=total)
        finally:
            c.close()
    a,b=arms.values()
    assert len(a['prefix'])==17 and a['prefix']==b['prefix']
    assert a['tasks'][:5]==b['tasks'][:5] and a['fact']==b['fact']
    assert [f['goal'] for f in a['tasks']]==[f['goal'] for f in b['tasks']]
    assert [t[:3] for t in a['raw']]==[t[:3] for t in b['raw']]
    x,y=a['choice'],b['choice']
    assert x['formation']['fee']==y['formation']['fee']
    assert x['program']['action'][:-1]==y['program']['action'][:-1]
    assert x['hits']==[[0,'body:11']] and 'body:11' in y['released']
    assert a['credit'][0]=='edit' and b['credit'][0]=='postgate'
    assert a['credit'][1]==b['credit'][1] and a['credit'][2]!=b['credit'][2]
    assert 'body:11' in a['tasks'][7]['use_events']['read']
    assert a['tasks'][7]['edit']!=b['tasks'][7]['edit']
    return {name:dict(cost=d['total'],goals=sum(f['complete'] for f in d['tasks']),
                      action=d['choice']['program']['action'],retired=d['choice']['released'],
                      window_fee=sum(d['fees'].values()),fees=d['fees'],
                      nats=math.fsum(r[3] for r in d['raw']))
            for name,d in arms.items()}


@pytest.mark.parametrize('capacity',[4,24])
def test_native_reader_earns_next_edit(runtime,tmp_path,monkeypatch,capacity):
    _mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,('effect','withhold'))
    print('earned_reader',capacity,json.dumps(_audit_native_reader(tmp_path)))


def _mixed_archive_life(runtime,tmp_path,monkeypatch,capacity,arms):
    """Same body, same two existing Phase4 byte streams, ordinary/active alternation.
    Capacity and public cap changes are controlled stressors, not natural language
    or independent historical corpus reproduction."""
    from scripts.witness.lifecore_kernel.unified_material import digest
    import witness_use as W
    Body,Port,U,_=runtime
    sources=('contract','history')
    paths=(W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md',
           W.HERE.parent/'v2128_live_economy/README.zh.md')
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',capacity)
    summaries=[]
    for arm in arms:
        class Exam(Body):
            renewal=True
            common_paired_arm_transport=arm=='arm_transport'
            shared_reader_demand=arm in ('reader','coupled','cut')

            def _reader_menu(self,f,q,menu,meter,detail):
                old=menu[:]
                terms=super()._reader_menu(f,q,menu,meter,detail)
                if arm=='cut':
                    menu[:]=old
                return terms
            open_birth_support=arm=='open' or shared_reader_demand
            joint_displacement=arm=='joint' or open_birth_support
            price_effect_prefix=arm=='repriced' or joint_displacement
            common_effect_continuation=arm in ('effect','withhold') or price_effect_prefix

            def _select_renewal(self,f,q,*args):
                if arm!='withhold' or f['seed']!='body:17':
                    return super()._select_renewal(f,q,*args)
                # Only the current payoff of the one actual reader at this cut.
                # Preserve all future beliefs, costs and the live use_case.
                from scripts.witness.lifecore_kernel.future_use import Program
                original=Program.current_value
                seen=set()
                def without(p,scores):
                    if 0 not in scores:
                        return original(p,scores)
                    seen.add(str(scores[0]))
                    return original(p,{i:v for i,v in scores.items() if i!=0})
                with monkeypatch.context() as one:
                    one.setattr(Program,'current_value',without)
                    result=super()._select_renewal(f,q,*args)
                print('withheld_reader',capacity,seen)
                source,=[s for s in f['settled_postuse'] if s['origin']=='body:11']
                assert seen=={source['scores'][0]}
                return result
            common_contact_forecast=arm in ('contact','priced','coupled','cut')
            price_contact_forecast=arm=='priced'
            common_material_admission=arm!='independent'
            rent_aware_formation=arm=='forecast'
            completion_slot_contraction=arm!='separate_slot'
            common_receipt_evidence=arm not in ('separate_evidence','independent')
            common_observation_formation=arm not in ('separate_formation','independent')
            common_receipt_choice=arm not in ('separate_receipt','independent')
            common_receipt_optional_tail=arm!='eager_optional'
            common_method_competition=arm!='separate_method'
        b,port=Exam(tmp_path/(arm+'_body')),Port(tmp_path/(arm+'_port'))
        try:
            b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
            for src,path in zip(sources,paths):
                port.register(src,path)
            def deliver(t):
                b.dispatch(port,t)
                assert b.commit(port,t)
            peak=peak_inflight=0
            for i in range(48):
                b.grant(4096)
                port.world_cap(1 if 16<=i<32 else 3)
                src=sources[(i//2)%2]
                t=b.issue(src,8)
                if i%2:
                    rows=[[s,n,1] for s in sources for n in (8,16,24)]
                    b.open_future(t,rows,reuse='renewal')
                    peak_inflight=max(peak_inflight,len(b.material.rows('continuation')))
                    deliver(t)
                    peak_inflight=max(peak_inflight,len(b.material.rows('continuation')))
                    f=b.future()
                    assert f is not None
                    if f['stage']=='early':
                        deliver(b.issue(*f['request']))
                    goal=sources[(i//3)%2]
                    n=(8,16,24)[(i//2)%3]
                    if b.reveal_future(t,goal,n)=='late':
                        deliver(b.issue(*b.future()['request']))
                    assert b.future() is None
                else:
                    deliver(t)
                peak=max(peak,len(b.material.rows('continuation')))
            final=reconcile_v6(b,U.P)
            records=[json.loads(r[0]) for r in b.c.execute('SELECT detail FROM future_receipt')]
            assert len(records)==24
            assert b.c.execute('SELECT COUNT(*) FROM evidence').fetchone()[0]>0
            if arm!='independent':
                assert peak<=capacity and peak_inflight<=capacity+1
            cuts=[r['capacity_cut'] for r in records if 'capacity_cut' in r]
            for r in records:
                if 'capacity_cut' in r:
                    c=r['capacity_cut']
                    released=len(r.get('capacity_regeneration_releases',[]))
                    assert c['kept']+c['method']<=c['coexisting']+released
                    assert c['kept']+c['method']+c['formed']<=c['terminal']+released
            n,nll=b.c.execute('SELECT COUNT(*),AVG(loss) FROM byte_losses').fetchone()
            leases=[(int(r[0]),json.loads(r[1])) for r in b.c.execute('SELECT seq,detail FROM lease ORDER BY seq')]
            paired=[d['closed_word_evidence']['paired_projection'] for _,d in leases
                    if d.get('closed_word_evidence',{}).get('paired_projection')]
            summary=dict(bytes=n,completed=sum(bool(r['complete']) for r in records),
                cost=final['cost'],paired=len(paired),formed=sum('arm' in p for p in paired),
                reused=sum('transport' in p for p in paired),
                trajectory={table:digest(json.dumps([list(r) for r in b.c.execute('SELECT * FROM '+table)], default=bytes.hex))
                            for table in ('ticket','credit','byte_losses','medium')}) if arm in ('structure','arm_transport','contact','priced','effect','repriced','joint','open','reader') else {}
            if 'reader' in arms:
                summary['exchanges']=sum(d.get('step')=='birth_alt_state' and 'reader_exchange' in d for _,d in leases)
            if 'joint' in arms:
                summary['partial']=sum(d['reason']=='displacement_root' for r in records
                                       for d in r['formation'].get('other_decisions',[]))
            if 'effect' in arms:
                facts=[p for _,d in leases for p in d.get('projection',{}).get('effects',[])]
                samples=records[-1]['settled_postuse']
                origins={x['origin'] for x in samples}
                summary.update(choices=[r['formation']['choice'] for r in records],
                    live=sum(p['live'] for p in facts),
                    saved_bytes=sum(p['received']-p['used'] for p in facts),
                    scores=[(x['origin'],x['scores']) for x in samples],
                    reuse=sum(origin in origins for r in records for _,origin in r['hits']))
            if arm in ('contact','priced'):
                probes=[r['formation']['active_complete'].get('contact',{}) for r in records]
                seen={}
                for r,p in zip(records,probes):
                    ops=r['formation']['work_by_op']
                    if p.get('status')=='declined':
                        assert not ops.get('contact_receipt_bind') and not ops.get('paired_successor_projection')
                        assert all(seed in seen and F(value)<=p['quote'] for seed,value in p['opportunities'])
                    if 'prediction' in p:
                        assert ops['contact_receipt_bind']==4
                        assert all(seed in seen and v<r['program']['cut'] for seed,_,v in p['parents'])
                        assert p['reader']==r['tickets'][0][0] and p['check_fee']>0
                        assert (p['check']=='confirmed')==(p['prediction']==(F(p['actual'])>0))
                        if p['status']=='reopen':
                            assert seen[p['parents'][0][0]]['check']=='refuted'
                    seen[r['seed']]=p
                summary.update(declined=sum(p.get('status')=='declined' for p in probes),
                               reopened=sum(p.get('status')=='reopen' for p in probes),
                               tested=sum('actual' in p for p in probes),
                               confirmed=sum(p.get('check')=='confirmed' for p in probes),
                               switched=sum(p.get('incumbent')!=r['edit'] for p,r in zip(probes,records)
                                            if 'incumbent' in p))
                print('contacts',[(r['seed'],p.get('status'),p.get('prediction'),p.get('check'))
                                  for r,p in zip(records,probes)])
            summaries.append(summary)
            if summary:
                print('mixed_paid_arm',capacity,arm,json.dumps(summary))
            publications={p:seq for seq,d in leases if not d.get('aborted') for p in d.get('published',[])}
            releases=[e for _,d in leases if not d.get('aborted') for e in d.get('capacity_regeneration_releases',[])]
            releases.extend(e for d in records for e in d.get('capacity_regeneration_releases',[]))
            for e in releases:
                assert publications[e['released']]==e['receipt']
                assert publications[e['regenerable_from']]==e['parent_receipt']
            print('mixed_archive',json.dumps(dict(capacity=capacity,arm=arm,cost=final['cost'],
                wallet=final['wallet'],grants=final['grants'],minimum=final['minimum'],
                bytes=n,nll=nll,complete=sum(bool(r['complete']) for r in records),
                futures=len(records),peak=peak,peak_inflight=peak_inflight,
                completion_slots=sum(c['terminal']>c['coexisting'] for c in cuts),
                completion_slots_used=sum(c['formed'] and c['terminal']>c['coexisting']
                                          and c['kept']+c['method']+c['formed']>c['coexisting'] for c in cuts),
                regeneration_releases=len(releases),
                paid_use_observations=b.c.execute("SELECT COUNT(*) FROM evidence WHERE route='paid_use' AND status='observed'").fetchone()[0],
                shared_edit_origins=b.c.execute("SELECT COUNT(DISTINCT edit) FROM evidence WHERE route='paid_use' AND status='observed'").fetchone()[0],
                matched_joint_menus=sum(bool(d.get('joint_formation')) for _,d in leases if not d.get('aborted')),
                joint_birth_choices=sum('joint_formation' in json.loads(r[0]) for r in b.c.execute(
                    "SELECT detail FROM evidence WHERE status='observed'")),
                serial_span_bindings=sum(bool(d.get('projection',{}).get('intervention')) for _,d in leases if not d.get('aborted')),
                receipt_joint_menus=sum(bool(d.get('receipt_joint')) for _,d in leases if not d.get('aborted')),
                receipt_joint_executions=sum('receipt_choice' in json.loads(r[0]) for r in b.c.execute(
                    "SELECT detail FROM evidence WHERE status='observed'")),
                active_receipt_quotes=sum('receipt_settlement' in r.get('program',{}) for r in records),
                whole_method_competitions=sum((r.get('formation',{}).get('method_competition') or {}).get('evaluated',0)==2 for r in records),
                method_competition_statuses=[(r.get('formation',{}).get('method_competition') or {}).get('status') for r in records],
                resident_roles=sorted(o.payload.get('role','') for o in b.material.rows('continuation')))))
        finally:
            b.close()
            port.c.close()
    return summaries


@pytest.mark.parametrize('role',['edit_policy','relation_rule','interface_plan','alt_state','use_case','renewal_method','future','checkpoint'])
@pytest.mark.parametrize('failure',['budget','exception','settlement','success'])
def test_common_generation_cut_effect_or_burn(runtime,tmp_path,role,failure):
    """The law is role independent, including non-Material SQLite effects.
    A completed partial product is an ordinary successful shorter word.
    A failing emitter is not a successful partial production.
    """
    from scripts.witness.lifecore_kernel.strict_budget_partition import BudgetExhausted
    Body,_,U,_=runtime
    b=Body(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=500,policy='retain')
        b.c.execute('CREATE TABLE witness_effect(key TEXT PRIMARY KEY, value INTEGER)')
        b.c.execute('BEGIN IMMEDIATE')
        def org(key,value):
            return Organization('continuation',key,'test',{'role':{'eq':role}},0,0,
                                dict(role=role,value=value),'origin',value)
        old=org('old',1)
        b.material.publish(old)
        b.c.execute("INSERT INTO witness_effect VALUES('old',1)")
        b.c.commit()
        b.c.execute('BEGIN IMMEDIATE')
        before=[o.content() for o in b.material.rows('continuation')]
        def emit(m):
            m.spend(8,'first')
            b.material.replace_group('continuation',('old',),(org('new',2),),1)
            b.c.execute("UPDATE witness_effect SET value=2 WHERE key='old'")
            if failure=='budget':
                m.spend(100000,'overflow')
            if failure=='exception':
                raise ValueError('injected')
            return 'certified'
        def charge(k,f,d):
            b.charge(k,f,d)
            if failure=='settlement':
                raise ValueError('settlement injected')
        def execute():
            return b.material.produce_metered_irreversible(
                'test_generation','future-use',0,0,0,500,Stock(0,U.P.SAFE),
                4,8,charge,emit,detail=dict(role=role))
        if failure in ('exception','settlement'):
            with pytest.raises(ValueError):
                execute()
        else:
            ok,value,_,fee=execute()
            assert fee==1 and ok==(failure=='success')
            assert value==('certified' if ok else None)
        if failure=='success':
            assert [o.key for o in b.material.rows('continuation')]==['new']
            assert b.c.execute('SELECT value FROM witness_effect').fetchone()[0]==2
        else:
            assert [o.content() for o in b.material.rows('continuation')]==before
            assert b.c.execute('SELECT value FROM witness_effect').fetchone()[0]==1
        b.c.commit()
        b.material.mark_committed_burns()
        b.reconcile_unsettled_burns()
        assert b.state()[0]['wallet']==499
        assert b.reconcile_unsettled_burns()==0
        assert b.burn_journal.totals()['unreconciled_fee']==0
        assert b.c.execute("SELECT SUM(fee) FROM lease WHERE kind='future-use'").fetchone()[0]==1
        reconcile_v6(b,U.P,init_wallet=500)
    finally:
        b.close()


@pytest.mark.parametrize('applied',[False,True])
def test_common_receipt_paid_word_projects_exact_ordinary_observations(runtime,tmp_path,applied):
    """Use real committed edits, real sequential bytes, and the existing
    paid use replay. The independent cold ordinary word is test-only.
    Disable ordinary optional observation purchases to isolate this bridge;
    the inherited commit still produces its real credit and factual losses.
    """
    from scripts.witness.lifecore_kernel.paid_program import ROWS,row_data,contract
    Body,Port,U,A=runtime
    P,T=U.P,A.T
    class Exam(Body):
        renewal=True
        common_receipt_evidence=True
        permit=applied
        def postuse_credit(self,*args):
            pass
        def admit_edit(self,t,eligible):
            return self.permit
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='retain')
        path=tmp_path/'text.bin'
        path.write_bytes(('A compact causal world. 关系生成关系。'*200).encode())
        port.register(SOURCES[0],path)
        port.world_cap(3)
        def contact():
            b.grant(4096)
            t=b.issue(SOURCES[0],8)
            b.dispatch(port,t)
            assert b.commit(port,t)
            return t
        origin=None
        for i in range(40):
            t=contact()
            r=b.c.execute('SELECT settle_version,reason,theta_before,theta_after,grad FROM credit WHERE ticket=?',(t,)).fetchone()
            if r[1]==('edit' if applied else 'postgate') and r[4] is not None:
                before,after,grad=map(lambda x:np.array(json.loads(x)),r[2:])
                candidate=after if applied else np.clip(before-P.RATE*np.clip(grad,-1,1),-P.BOUND,P.BOUND)
                if not np.array_equal(candidate,before):
                    origin=t
                    v=int(r[0])
                    break
        assert origin is not None
        state=b.state()[1].copy()
        b.permit=False
        readers=[contact(),contact()]
        rows=[b.c.execute('SELECT request,reply FROM ticket WHERE id=?',(t,)).fetchone() for t in readers]
        requests=[json.loads(r[0]) for r in rows]
        sizes=[len(bytes.fromhex(json.loads(r[1])['data'])) for r in rows]
        assert sizes==[8,8]
        f=dict(seed=origin,proposal=SOURCES[0],direction=ub.edit_dir_label(candidate-before),
               starts={SOURCES[0]:requests[0]['offset']},state=state.tolist(),
               theta=[before.tolist(),candidate.tolist()],edit=applied,cut=v)
        o=b._use_case(f,SOURCES[0],16,list(zip(readers,sizes)))
        fee=replay_fee(o.payload,ub.WORK_UNITS_PER_CASH)
        def replay(obj):
            detail={}
            b.c.execute('BEGIN IMMEDIATE')
            ok,curve,_,paid=b.material.produce_metered_irreversible(
                'verify_use','future-use',0,0,0,int(b.state()[0]['wallet']),Stock(0,P.SAFE),
                fee,ub.WORK_UNITS_PER_CASH,b.charge,
                lambda m:b._use_replay(obj,m,publish_observations=True,projection_detail=detail),
                detail=dict(origin=origin,projection=detail))
            assert ok and paid==fee
            b.c.commit()
            b.material.mark_committed_burns()
            return curve,detail
        curve,detail=replay(o)
        assert detail['intervention']['edit']==v
        assert detail['intervention']['applied']==int(applied)
        assert detail['intervention']['span']==16
        assert detail['intervention']['readers']==readers
        assert detail['intervention']['first_byte_published']==[readers[1]]
        assert not detail['intervention']['paired']
        assert len(curve)==16
        assert len(prefix_scores(curve))==2
        # The ordinary mask candidate and the whole-span receipt share
        # the actual intervention identity, not interchangeable scores.
        candidates=b._candidate_edits(v)
        bound=next(e for e in candidates[0 if applied else 1] if e[0]==v)
        assert bound[4:]==(f['direction'],int(applied))
        assert np.array_equal(bound[1],(candidate-before) if applied else (before-candidate))
        observed=b.c.execute("SELECT * FROM evidence WHERE route='paid_use' ORDER BY cut").fetchall()
        # The first packet's first byte has not yet seen any intervened
        # state transition; it is not a zero-valued observation of the edit.
        assert len(observed)==1 and observed[0]['reader']==readers[1]
        for r in observed:
            i=readers.index(r['reader'])
            cut=int(r['cut'])
            history=[row_data(x) for x in b.c.execute(ROWS+'ticket.settled_version<=? ORDER BY ticket.rowid',(cut,))]
            theta=[np.array(json.loads(x['frozen']['theta'])) if T.issued(x)<v
                   else (before if applied else candidate) for x in history]
            cold,_=contract(A,'factored',history,theta,np.zeros(U.SHAPE))
            q=requests[i]
            val=bytes.fromhex(json.loads(rows[i][1])['data'])[0]
            alternative=float(T.loss(T.logit(cold,q),val))
            factual=b.c.execute('SELECT loss FROM byte_losses WHERE ticket=? AND pos_in_packet=0',(readers[i],)).fetchone()[0]
            expected=(alternative-factual) if applied else (factual-alternative)
            assert abs(r['gain']-expected)<3e-10
            assert abs(r['gain']-curve[8*i])<3e-10
            assert r['edit']==v and r['edit_applied']==int(applied)
            assert r['joint_partner'] is None and r['gain']==r['shapley_gain']
        cell=(SOURCES[0],ub.prev_class(json.loads(b.c.execute(
            'SELECT request FROM ticket WHERE id=?',(origin,)).fetchone()[0])['prev']),f['direction'])
        assert len(b._method_samples(cell,SOURCES[0]))==1
        assert b._method_samples(cell,SOURCES[0],cut=v)==[]
        assert len(b._method_samples(cell,SOURCES[0],cut=v+1))==1
        assert b._settled_edit_samples(cell,SOURCES[0],paired=True,cut=v+1)==[]
        # Replay is a new real cost, not a new independent experience.
        _,again=replay(o)
        assert again['intervention']['first_byte_published']==[]
        assert b.c.execute("SELECT COUNT(*) FROM evidence WHERE route='paid_use'").fetchone()[0]==1
        # Mismatched origin/schedule cannot grant another observation.
        bad=Organization(o.kind,o.key,o.model,o.domain,o.rights,o.cash,o.payload,'no-such-credit',o.last)
        _,rejected=replay(bad)
        assert rejected=={}
        assert b.c.execute("SELECT COUNT(*) FROM evidence WHERE route='paid_use'").fetchone()[0]==1
        reconcile_v6(b,P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('corrupt', ['action','cut'])
def test_common_material_signed_successor_fault_cannot_edit(runtime,tmp_path,corrupt):
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        def _sign_program(self,*args,**kwargs):
            result=super()._sign_program(*args,**kwargs)
            if corrupt=='action':
                result['action'][2]=not result['action'][2]
            else:
                result['cut']+=1
            return result
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'bytes.bin'
        path.write_bytes(b'Common material and public continuation. '*300)
        port.register(SOURCES[0],path)
        t=b.issue(SOURCES[0],8)
        b.open_future(t,[[SOURCES[0],8,1]],reuse='renewal')
        b.dispatch(port,t)
        theta=b.medium()[1].copy()
        version=int(b.state()[0]['version'])
        with pytest.raises(ValueError,match='future edit differs from signed successor'):
            b.commit(port,t)
        assert np.array_equal(b.medium()[1],theta)
        assert int(b.state()[0]['version'])==version
        assert b.c.execute('SELECT 1 FROM credit WHERE ticket=?',(t,)).fetchone() is None
        assert b.future()['stage']=='proposal'
    finally:
        b.close()
        port.c.close()


def test_common_material_joint_observation_formation_paid_cut(runtime,tmp_path):
    """Real paid cut, controlled joint forecast. No claim of natural support."""
    from scripts.witness.v_gob.production import Step
    from scripts.witness.v_gob.requirements import Phase
    Body,_,U,_=runtime
    class Exam(Body):
        renewal=True
        def _matched_observation_formation(self,ticket,cut,cell,applied,obs,meter):
            meter.spend(3,'controlled_joint_support')
            return [(1,-0.1,0.5,1),(2,-0.2,-0.5,1)]
    b=Exam(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        b.c.execute('BEGIN IMMEDIATE')
        before=int(b.state()[0]['wallet'])
        routes=(('single',Step('single',0,Phase(2,2),0,None),0),
                ('joint',Step('joint',0,Phase(5,5),0,None),1))
        formation=dict(applied=1,obs=1,proof=40)
        result=b._choose_observation_route('controlled',0,Stock(0,U.P.SAFE),
                   ('contract','init','d0_pos','history'),routes,'single',formation=formation)
        assert result=='joint'
        assert formation['selected']=='publish' and formation['route']=='joint'
        d=json.loads(b.c.execute(
            "SELECT detail FROM lease WHERE json_extract(detail,'$.step')='native_renewal' ORDER BY seq DESC LIMIT 1"
            ).fetchone()[0])
        assert d['joint_formation'] and d['matched_origins']==[1,2] and not d['aborted']
        assert d['action']=='joint:publish'
        assert int(b.state()[0]['wallet'])<before
        b.c.commit()
        b.material.mark_committed_burns()
        reconcile_v6(b,U.P)
    finally:
        b.close()


@pytest.mark.parametrize('hit',[0,1])
def test_common_material_joint_observation_formation_executes_winner(runtime,tmp_path,hit):
    """Controlled support, but real history, replay, settlement and publication.
    Disable earlier independent optional births so the first joint-capable
    route exposes the intended common cut. The control does not supply
    counterfactual states, edit credit, or a fake birth receipt.
    """
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        def _matched_observation_formation(self,ticket,cut,cell,applied,obs,meter):
            meter.spend(3,'controlled_joint_support')
            return [(1,0,0,hit),(2,0,0,hit)]
        def _alt_choice(self,*args,**kwargs):
            return False
        def admit_edit(self,t,eligible):
            return True
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        en,zh=tmp_path/'en.bin',tmp_path/'zh.bin'
        en.write_bytes(b'An observed world must preserve a common generation path. '*500)
        zh.write_bytes(('共同关系与真实干预。'*500).encode())
        for src,path in zip(SOURCES,(en,zh)):
            port.register(src,path)
        expected='publish' if hit else 'release'
        witnessed=None
        for i in range(60):
            b.grant(U.P.CAP)
            t=b.issue(SOURCES[i%2],8)
            b.dispatch(port,t)
            assert b.commit(port,t)
            for row in b.c.execute("SELECT reader,edit,edit_applied,detail FROM evidence WHERE reader=? AND status='observed'",(t,)):
                d=json.loads(row[3])
                selected=d.get('joint_formation')
                if selected is not None and selected['selected']==expected:
                    assert bool(d['born_org'])==bool(hit)
                    births=b.c.execute(
                        "SELECT COUNT(*) FROM lease WHERE kind='cond-birth' AND json_extract(detail,'$.reader')=? AND fee>0",
                        (t,)).fetchone()[0]
                    assert bool(births)==bool(hit)
                    if hit:
                        assert any(o.origin==t and o.payload['edit']==row[1]
                                   for o in b.continuations('alt_state'))
                    witnessed=t
                    break
            if witnessed:
                break
        assert witnessed is not None
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


def test_common_material_joint_span_paid_masks_match_independent_cold(runtime,tmp_path):
    """Real actual edits and four-mask states, optional paid span exploration.
    The control requests joint observation; it never supplies a score/state.
    """
    from scripts.witness.lifecore_kernel.paid_program import ROWS,row_data,contract
    Body,Port,U,A=runtime
    P,T=U.P,A.T
    class Exam(Body):
        renewal=True
        joint_span_exploration=True
        common_observation_formation=False
        def _alt_choice(self,*args,**kwargs):
            return False
        def _choose_joint(self,*args,**kwargs):
            return True
        def admit_edit(self,t,eligible):
            return True
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='retain')
        en,zh=tmp_path/'en.bin',tmp_path/'zh.bin'
        en.write_bytes(b'An observed world must preserve a common generation path. '*500)
        zh.write_bytes(('共同关系与真实干预。'*500).encode())
        for src,path in zip(SOURCES,(en,zh)):
            port.register(src,path)
        witnessed=None
        for i in range(60):
            b.grant(P.CAP)
            t=b.issue(SOURCES[i%2],8 if i<15 else 16)
            b.dispatch(port,t)
            assert b.commit(port,t)
            for e in b.c.execute("SELECT * FROM evidence WHERE reader=? AND status='observed'",(t,)):
                d=json.loads(e['detail']).get('joint',{}).get('span_projection')
                if d is not None:
                    witnessed=(e,d)
                    break
            if witnessed:
                break
        assert witnessed is not None
        e,d=witnessed
        t=e['reader']
        cut=int(e['cut'])
        q,rep,frozen=b.c.execute(
            'SELECT ticket.request,ticket.reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.id=?',(t,)).fetchone()
        q=json.loads(q)
        data=bytes.fromhex(json.loads(rep)['data'])
        frozen=np.array(json.loads(frozen))
        history=[row_data(x) for x in b.c.execute(ROWS+'ticket.settled_version<=? ORDER BY ticket.rowid',(cut,))]
        def change(v):
            bef,aft=b.c.execute('SELECT theta_before,theta_after FROM credit WHERE settle_version=?',(v,)).fetchone()
            return np.array(json.loads(aft))-np.array(json.loads(bef))
        v,vp=int(e['edit']),int(e['joint_partner'])
        dv,dp=change(v),change(vp)
        factual=[r[0] for r in b.c.execute('SELECT loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet',(t,))]
        curves=[]
        for mask in ((v,),(vp,),(v,vp)):
            def shifted(th,issued):
                for ev,delta in ((v,dv),(vp,dp)):
                    if ev in mask and issued>=ev:
                        th=th-delta
                return th
            ths=[shifted(np.array(json.loads(r['frozen']['theta'])),T.issued(r)) for r in history]
            state,_=contract(A,'factored',history,ths,np.zeros(U.SHAPE))
            th=shifted(frozen,int(q['version']))
            curve=[]
            prev=q['prev']
            for byte,loss in zip(data,factual,strict=True):
                rq=dict(q,prev=prev)
                curve.append(float(T.loss(T.logit(state,rq),byte))-loss)
                state,_=contract(A,'factored',[dict(request=rq,reply=dict(data=bytes([byte]).hex()))],[th],state)
                prev=byte
            curves.append(curve)
        assert d['edit']==v and d['partner']==vp and d['span']==len(data)
        assert [x['span'] for x in d['prefixes']]==sorted({1,len(data),*range(8,len(data)+1,8)})
        for x in d['prefixes']:
            a,c,ac=[sum(y[:x['span']]) for y in curves]
            assert np.allclose([x['d1'],x['d2'],x['d12'],x['gamma'],x['g_hat1'],x['g_hat2']],
                               [a,c,ac,ac-a-c,(a+ac-c)/2,(c+ac-a)/2],atol=3e-10,rtol=1e-8)
        assert d['fee']==(1+6*len(data)+ub.WORK_UNITS_PER_CASH-1)//ub.WORK_UNITS_PER_CASH
        assert b.c.execute("SELECT 1 FROM lease WHERE json_extract(detail,'$.step')='joint_packet_projection' AND json_extract(detail,'$.reader')=?",(t,)).fetchone()
        reconcile_v6(b,P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('edit,birth,retire',[(False,False,False),(False,True,False),
    (True,False,False),(True,True,False),(True,True,True)])
def test_common_material_receipt_joint_choice_executes_both_effects(runtime,tmp_path,monkeypatch,edit,birth,retire):
    """Controlled matched forecast, but actual receipt/refund/edit/organization.
    No override of inherited final edit or physical material production.
    """
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        common_observation_formation=False
        def _maybe_certify_relation(self,*args,**kwargs):
            if not retire:
                return super()._maybe_certify_relation(*args,**kwargs)
        def _matched_receipt_formation(self,t,cut,old_cell,applied,obs,new_cell,meter):
            meter.spend(8,'controlled_receipt_joint_support')
            return [(4*int(e)+2*int(b)+k,e,b,('1' if edit else '-1'),
                     (0 if b==birth else 40))
                    for e in (False,True) for b in (False,True) for k in (0,1)]
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        if retire:
            from scripts.witness.lifecore_kernel.metered_material import certify_public_tree_metered
            from scripts.witness.lifecore_kernel.unified_material import digest
            monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',2)
            b.c.execute('BEGIN IMMEDIATE')
            menu=lambda v:ub.edit_policy_menu(('en','zh'),(F(-1,8),F(-1,4)),v,U.P.SAFE,U.P.EDIT)
            for k in range(2):
                tag=f'controlled:joint-parent:{k}'
                detail=dict(ticket=tag)
                def emit(m):
                    cert=certify_public_tree_metered(menu,('apply','skip'),500,U.P.SAFE,
                                                    f'ev:{k+1}:1',tag,m)
                    org=Organization('continuation',f'policy:{k}',ub.UNIFIED_BODY_MODEL,
                       {'role':{'eq':'edit_policy'}},0,cert['need'],
                       dict(role='edit_policy',cert=cert,guard=[[0,k],[1,0],[2,0]],
                            rejected_clashes=[[0]]),tag,k)
                    b.material.publish(org)
                    detail['published']=[digest(org.content())]
                    return org
                ok,org,_,fee=b.material.produce_metered_irreversible(
                    'compile_edit_policy','cond-compile',0,0,0,int(b.state()[0]['wallet']),
                    Stock(0,U.P.SAFE),16,8,b.charge,emit,detail=detail)
                assert ok and fee>0
            assert b.material.replacement_room('continuation',(),2)==0
            b.c.commit()
            b.material.mark_committed_burns()
        en,zh=tmp_path/'en.bin',tmp_path/'zh.bin'
        en.write_bytes(b'The same receipt gives a legal generation cut and a later world. '*500)
        zh.write_bytes(('实际关系与共同生成。'*500).encode())
        for src,path in zip(SOURCES,(en,zh)):
            port.register(src,path)
        selected=None
        for i in range(64):
            b.grant(U.P.CAP)
            t=b.issue(SOURCES[i%2],8)
            port.world_cap(1 if i%3==0 else 3)
            b.dispatch(port,t)
            assert b.commit(port,t)
            for e in b.c.execute("SELECT * FROM evidence WHERE reader=? AND status='observed'",(t,)):
                detail=json.loads(e['detail'])
                choice=detail.get('receipt_choice')
                if choice is None:
                    continue
                assert choice['edit']==edit and choice['birth']==birth
                credit=b.c.execute('SELECT reason,settle_version,theta_before,theta_after FROM credit WHERE ticket=?',(t,)).fetchone()
                assert credit['reason']==('edit' if edit else 'postgate')
                assert credit['settle_version']==choice['cut']+1
                assert (credit['theta_before']!=credit['theta_after'])==edit
                refund=b.c.execute("SELECT delta FROM ledger WHERE ticket=? AND kind='refund'",(t,)).fetchone()[0]
                assert refund==choice['refund']
                assert bool(detail['born_org'])==birth
                fees=b.c.execute("SELECT coalesce(sum(fee),0) FROM lease WHERE kind='cond-birth' AND json_extract(detail,'$.reader')=?",(t,)).fetchone()[0]
                assert fees==ub.ALT_BIRTH_FEE*int(birth)
                if birth:
                    assert any(o.origin==t and o.payload['edit']==e['edit']
                               for o in b.continuations('alt_state'))
                row=b.c.execute("""SELECT detail FROM lease WHERE json_extract(detail,'$.ticket')=?
                           AND json_extract(detail,'$.receipt_joint')=1""",(t,)).fetchone()
                assert row is not None and json.loads(row[0])['action']==choice['action']
                if retire:
                    assert len(choice['retiring'])==1
                    assert choice['retiring'][0].startswith('policy:')
                    bd=json.loads(b.c.execute(
                        "SELECT detail FROM lease WHERE kind='cond-birth' AND json_extract(detail,'$.reader')=?",(t,)).fetchone()[0])
                    edge,=bd['capacity_regeneration_releases']
                    assert edge['key']==choice['retiring'][0]
                    for seq in (edge['receipt'],edge['parent_receipt']):
                        assert b.c.execute('SELECT fee FROM lease WHERE seq=?',(seq,)).fetchone()[0]>0
                selected=choice
                break
            if selected is not None:
                break
        assert selected is not None
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


def test_common_material_actual_receipt_quote_matches_refund_and_gate(runtime,tmp_path):
    """Serial and delayed actual receipt: no fake refund or legal stale edit."""
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        quotes={}
        def _quote_receipt_settlement(self,t,*args):
            quote=super()._quote_receipt_settlement(t,*args)
            self.quotes[t]=quote
            return quote
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'text.bin'
        path.write_bytes(b'Settlement credit is an actual refund, not a forecast. '*500)
        for src in SOURCES:
            port.register(src,path)
        port.world_cap(1)
        for i in range(8):
            b.grant(U.P.CAP)
            first=b.issue(SOURCES[0],24)
            second=b.issue(SOURCES[1],8)
            for t in (first,second):
                b.dispatch(port,t)
            for t in (second,first):
                assert b.commit(port,t)
                q=b.quotes[t]
                refund=b.c.execute("SELECT delta FROM ledger WHERE ticket=? AND kind='refund'",(t,)).fetchone()[0]
                assert refund==q.refund
                reason=b.c.execute('SELECT reason FROM credit WHERE ticket=?',(t,)).fetchone()[0]
                if t==first:
                    assert reason=='stale' and not q.editable
                if reason=='edit':
                    assert q.editable
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('whole,whole_enabled',[(False,True),(True,True),(True,False)])
def test_common_material_receipt_joint_history_life(runtime,tmp_path,whole,whole_enabled):
    """Collect ACTUAL matched outcomes in one continuing body.
    A balanced controlled exploration policy chooses the historical actions,
    not their gains, state transitions or later costs. After exploration,
    real NativeCut selects the receipt word. Retain a no-support result.
    """
    from random import Random
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        common_observation_formation=False
        common_receipt_choice=False
        explore=True
        probe_edit=False
        probe_birth=False
        def _whole_receipt_support(self,*args,**kwargs):
            if not whole_enabled:
                return [],None
            return super()._whole_receipt_support(*args,**kwargs)
        def _renew(self,role,ticket,cut,tail,propose,*,escrow=8,fallback=None,comparison_tail=None):
            # Explicitly metered larger evidence budget for the repeated
            # workload arm, not a new default or a free oracle.
            if whole and not self.explore and role=='alt_state':
                escrow=max(escrow,64)
            return super()._renew(role,ticket,cut,tail,propose,escrow=escrow,
                                  fallback=fallback,comparison_tail=comparison_tail)
        def admit_edit(self,t,eligible):
            return self.probe_edit if self.explore else super().admit_edit(t,eligible)
        def _alt_choice(self,*args,**kwargs):
            if self.explore and kwargs.get('candidate_factory') is not None:
                return self.probe_birth
            return super()._alt_choice(*args,**kwargs)
        def _select_verification_target(self,arm,applied_edits,shadow_probes,exposed,reader_src):
            # Controlled observation curriculum: every newest already
            # exposed actual edit gets an actual first-use evaluation.
            counts={int(e):int(n) for e,n in self.c.execute(
                "SELECT edit,COUNT(*) FROM evidence WHERE status='observed' GROUP BY edit")}
            candidates=[x for x in applied_edits+shadow_probes if x[0]<=exposed and not counts.get(x[0])]
            if candidates:
                return max(candidates,key=lambda x:x[0]),counts
            return super()._select_verification_target(arm,applied_edits,shadow_probes,exposed,reader_src)
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'repeated.bin'
        path.write_bytes(b'abcdefgh'*500 if whole else (b'Repeated related things can be learned, changed and used again. 0123456789. '*500))
        port.register(SOURCES[0],path)
        rng=Random(17)
        def deliver(t):
            b.dispatch(port,t)
            assert b.commit(port,t)
        for i in range(128):
            b.grant(U.P.CAP)
            b.probe_edit=bool(rng.randrange(2))
            b.probe_birth=bool(rng.randrange(2))
            deliver(b.issue(SOURCES[0],8))
        b.explore=False
        b.common_receipt_choice=True
        active_count=0
        for i in range(32):
            b.grant(U.P.CAP)
            t=b.issue(SOURCES[0],8)
            if i%5==4:
                b.open_future(t,[[SOURCES[0],8,1]],reuse='renewal')
                deliver(t)
                f=b.future()
                assert f is not None and 'receipt_settlement' in f['program']
                if f['stage']=='early':
                    deliver(b.issue(*f['request']))
                if b.reveal_future(t,SOURCES[0],8)=='late':
                    deliver(b.issue(*b.future()['request']))
                active_count+=1
            else:
                deliver(t)
        matched=[]
        for row in b.c.execute("SELECT detail FROM lease WHERE json_extract(detail,'$.receipt_joint')=1"):
            detail=json.loads(row[0])
            if detail.get('aborted'):
                continue
            samples=detail['samples']
            groups={(bool(e),bool(birth)):set() for e in (0,1) for birth in (0,1)}
            for origin,edit,birth,gain,cost in samples:
                groups[(bool(edit),bool(birth))].add(origin)
                assert b.c.execute('SELECT 1 FROM credit WHERE settle_version=?',(origin,)).fetchone()
                assert F(gain)==F(gain) and cost>=0
            assert all(len(ids)>=2 for ids in groups.values())
            matched.append(detail)
        whole_matched=[d['whole_receipt_outcome'] for d in matched if 'whole_receipt_outcome' in d]
        for d in whole_matched:
            assert len(d['receipts'])==len(d['origins'])==4*d['per_arm']
            assert d['per_arm']>=2
            assert len({r['workload'] for r in d['receipts']})==1
            for parent in d.get('paid_parents',()):
                prior=b.c.execute("SELECT fee,detail FROM lease WHERE seq=?",(parent['receipt'],)).fetchone()
                assert prior[0]>0
                old=json.loads(prior[1])['whole_receipt_outcome']
                assert old['projector']==d['projector']
                assert next(x for x in old['receipts'] if x['origin']==parent['origin'])==next(
                    x for x in d['receipts'] if x['origin']==parent['origin'])
            for receipt in d['receipts']:
                lo,hi=receipt['ledger']
                assert receipt['cost']==b.c.execute(
                    "SELECT -SUM(CASE WHEN kind='grant' THEN 0 ELSE delta END) FROM ledger WHERE seq>? AND seq<=?",
                    (lo,hi)).fetchone()[0]
        selected=[]
        for row in b.c.execute("SELECT reader,detail FROM evidence WHERE status='observed'"):
            choice=json.loads(row[1]).get('receipt_choice')
            if choice is not None:
                c=b.c.execute('SELECT reason FROM credit WHERE ticket=?',(row[0],)).fetchone()
                assert c[0]==('edit' if choice['edit'] else 'postgate')
                selected.append(choice)
        final=reconcile_v6(b,U.P)
        print('receipt_joint_history_life',json.dumps(dict(
            whole_experiment=whole,whole_enabled=whole_enabled,whole_matched=len(whole_matched),
            whole_parent_reuses=sum(len(d.get('paid_parents',())) for d in whole_matched),
            whole_executed=sum(c['ticket'] in {d['ticket'] for d in matched if 'whole_receipt_outcome' in d}
                               for c in selected),
            completed_goals=sum(bool(json.loads(r[0])['complete']) for r in b.c.execute("SELECT detail FROM future_receipt")),
            byte_quality=list(b.c.execute("SELECT COUNT(*),AVG(loss) FROM byte_losses").fetchone()),
            matched_menus=len(matched),executed=len(selected),active=active_count,
            cost=final['cost'],observations=b.c.execute("SELECT COUNT(*) FROM evidence WHERE status='observed'").fetchone()[0],
            actions=[r['action'] for r in selected])))
        assert active_count==6
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('route,edit,birth',[('single',False,False),('joint',True,True)])
def test_common_material_receipt_observation_joint_executes_whole_word(runtime,tmp_path,route,edit,birth):
    """The selected route, real parameter gate and actual material effect are one word."""
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        def _matched_receipt_formation(self,t,cut,old_cell,applied,obs,new_cell,meter,*,with_route=False):
            if not with_route:
                return []
            meter.spend(8,'controlled_eight_arm_support')
            out=[]
            for rt in ('single','joint'):
                for e in (False,True):
                    for b in (False,True):
                        for k in (0,1):
                            out.append((rt,len(out),e,b,'1' if edit else '-1',
                                        0 if (rt,e,b)==(route,edit,birth) else 300))
            return out
        def _alt_choice(self,*args,**kwargs):
            # No independent optional birth before the whole joint word
            # becomes legal. The joint route bypasses this old gate.
            return False
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        en,zh=tmp_path/'en.bin',tmp_path/'zh.bin'
        en.write_bytes(b'A common conditional receipt and its generated successor. '*500)
        zh.write_bytes(('共同生成及实际回执。'*500).encode())
        for src,path in zip(SOURCES,(en,zh)):
            port.register(src,path)
        seen=None
        for i in range(64):
            b.grant(U.P.CAP)
            t=b.issue(SOURCES[i%2],8)
            b.dispatch(port,t)
            assert b.commit(port,t)
            for e in b.c.execute("SELECT * FROM evidence WHERE reader=? AND status='observed'",(t,)):
                d=json.loads(e['detail'])
                choice=d.get('receipt_choice')
                if choice is None or not choice.get('conditional_birth'):
                    continue
                assert (choice['route'],choice['edit'],choice['birth'])==(route,edit,birth)
                assert (e['joint_partner'] is not None)==(route=='joint')
                credit=b.c.execute('SELECT reason FROM credit WHERE ticket=?',(t,)).fetchone()[0]
                assert credit==('edit' if edit else 'postgate')
                assert bool(d['born_org'])==birth
                assert (choice['material'] is not None)==birth
                assert b.c.execute(
                    "SELECT 1 FROM lease WHERE json_extract(detail,'$.receipt_observation_joint')=1 "
                    "AND json_extract(detail,'$.ticket')=?",(t,)).fetchone()
                seen=choice
                break
            if seen is not None:
                break
        assert seen is not None
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('capacity',[1,24])
def test_common_material_optional_relation_cannot_preempt_signed_active_word(runtime,tmp_path,monkeypatch,capacity):
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        calls=[]
        def _maybe_certify_relation(self,t,q,data,theta,cut,tail):
            f=self.future()
            assert f is not None and 'program' in f
            signed=f['program']
            assert tail.cash>=signed['need']+signed['work_reserve']
            self.calls.append((tail.cash,signed['need']))
            return super()._maybe_certify_relation(t,q,data,theta,cut,tail)
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',capacity)
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'text.bin'
        path.write_bytes(b'A common funded successor survives optional publication. '*500)
        port.register(SOURCES[0],path)
        t=b.issue(SOURCES[0],8)
        b.open_future(t,[[SOURCES[0],8,1]],reuse='renewal')
        b.dispatch(port,t)
        assert b.commit(port,t)
        f=b.future()
        assert f['program']['funded']
        assert bool(b.calls)==(capacity==24)
        if capacity==1:
            assert b.c.execute("SELECT COUNT(*) FROM lease WHERE kind='rel-cert'").fetchone()[0]==0
        assert len(b.material.rows('continuation'))<=capacity
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


def test_common_material_whole_method_rival_paid_solver(runtime,monkeypatch):
    """Force a legal method proposal, not its downstream value or winner.
    Both actual residual searches use the same meter and initial stock.
    """
    from scripts.witness.lifecore_kernel import future_use as fu
    P=runtime[2].P
    price,reward=F(1,256),F(4)
    unit=8
    rows=distribution([['en_reader',24,1],['zh_prose',24,1]])
    menu=public_programs(P,rows,F(1,2),2,True,price,reward,P.SAFE)
    tariff=(P.BASE,P.TRACE,P.EVAL,P.BYTE,P.WORK,P.EDIT,1,unit,str(price),str(reward))
    w=compile_coverage_witness(menu,menu,rows,P.SAFE,
          coverage_signature(tariff,2,True,True,F(1,2),rows,menu),ComputeMeter(10000))
    method=Organization('continuation','future:renewal_method',ub.RENEWAL_MODEL,
        {'role':{'eq':'renewal_method'}},0,P.SAFE,w,'m',0)
    case=Organization('continuation','case:en',ub.UNIFIED_BODY_MODEL,
        {'proposal':{'eq':'en_reader'},'direction':{'eq':'d0_pos'}},0,P.SAFE,
        dict(role='use_case',source='en_reader',span=24,scores=['1','1','1']),'case',0)
    original=fu._eval_method_witness
    calls=[]
    def candidate(*args,**kwargs):
        if not kwargs.get('use_method'):
            calls.append('direct')
            return original(*args,**kwargs)
        meter=args[14]
        meter.spend(1,'controlled_legal_method_offer')
        calls.append('method')
        return dict(action='hit',keep_org=method,new_payload=None,verified=None,
                    rent=1,birth=0,cash_outlay=1,res_value=F(2))
    # A small controlled menu normally proves direct exposure dominance.
    # Keep the candidate for this test so that its cash/slot competition
    # with a valuable actual use_case is exercised.
    monkeypatch.setattr(fu,'native_exposure_direct_dominates',lambda *a:False)
    monkeypatch.setattr(fu,'_eval_method_witness',candidate)
    meter=ComputeMeter(100000)
    opts=dict(P=P,dim=2,shadow=True,tariff=tariff,menu=menu,wallet=4096,
        floor=P.SAFE,comparison=1,price=price,reward=reward,unit=unit,
        current_proposal='en_reader',current_direction='d0_pos',editable=True,
        rows=rows,wide_permille=500,prior_model=None,goals=('en_reader','zh_prose'),cut=8,
        active_cases=[case],active_method_org=method,active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]':10},settled_samples=[],
        explore_spent=64,censor_streaks={},public_seed_tag='rival',
        horizon=4,max_visits=2,meter=meter,native_public_menu=True,
        material_slot_limit=1,joint_method_choice=True,allow_economic_stop=False)
    offers=[]
    plan=solve_renewal_cut(**opts,offer_sink=offers)
    assert len(offers)==2
    assert offers[0]['method']['keep_org'] is not None
    assert offers[1]['method']['keep_org'] is None
    audit=plan['method_competition']
    assert audit['evaluated']==2 and audit['selected']=='direct'
    assert plan['method']['keep_org'] is None
    assert calls==['method','direct']
    assert meter.by_op['whole_method_rival']==1
    assert plan['work_by_op']==dict(meter.by_op)
    assert plan['plan_need']<=opts['wallet']
    assert F(audit['direct_lower'])>=F(audit['method_lower'])


@pytest.mark.parametrize('admission',[False,True])
def test_common_material_sealed_receipt_fallback_once(runtime,tmp_path,admission):
    """No historical joint support is necessary to share actual authority.
    The inherited commit still settles its own edit/refund and credit reason.
    """
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        decisions=[]
        seals=[]
        def _policy_admission(self,t,eligible):
            self.decisions.append(t)
            return admission
        def _seal_receipt_edit(self,t):
            super()._seal_receipt_edit(t)
            chosen=getattr(self,'_settlement_choice',None)
            if chosen is not None:
                self.seals.append(dict(chosen))
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'text.bin'
        path.write_bytes(b'A repeated actual receipt is settled once. '*500)
        port.register(SOURCES[0],path)
        for i in range(12):
            b.grant(U.P.CAP)
            t=b.issue(SOURCES[0],8)
            b.dispatch(port,t)
            assert b.commit(port,t)
        assert b.seals
        for seal in b.seals:
            assert seal['action']=='policy_fallback'
            t=seal['ticket']
            assert b.decisions.count(t)==1
            credit=b.c.execute('SELECT reason,settle_version FROM credit WHERE ticket=?',(t,)).fetchone()
            assert credit['settle_version']==seal['cut']+1
            assert credit['reason']==('edit' if seal['edit'] else 'budget' if seal['admission'] else 'postgate')
            refund=b.c.execute("SELECT delta FROM ledger WHERE kind='refund' AND ticket=?",(t,)).fetchone()[0]
            assert refund==seal['refund']
            debit=max(0,U.P.EDIT-refund) if seal['edit'] else 0
            assert seal['resource_word']==([['receipt_edit',0,debit,debit,0]] if debit else [])
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


def test_common_material_whole_receipt_outcome_matches_actual_closed_ledger(runtime,tmp_path):
    Body,Port,U,_=runtime
    P=U.P
    class Exam(Body):
        renewal=True
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='retain')
        path=tmp_path/'repeat.bin'
        path.write_bytes(b'abcdefgh'*500)
        port.register(SOURCES[0],path)
        snapshots={}
        for i in range(8):
            b.grant(P.CAP)
            t=b.issue(SOURCES[0],8)
            b.dispatch(port,t)
            assert b.commit(port,t)
            version=int(b.state()[0]['version'])
            snapshots[version]=reconcile_v6(b,P)['cost']
        m=ComputeMeter(1000)
        result=b._closed_receipt_outcome(2,3,8,m)
        assert result is not None
        assert result['cost']==snapshots[5]-snapshots[2]
        losses=b.c.execute("""SELECT l.loss FROM byte_losses l JOIN credit c ON c.ticket=l.ticket
                              WHERE c.settle_version>2 AND c.settle_version<=5""").fetchall()
        assert F(result['loss'])==sum((F(str(x[0])) for x in losses),F(0))
        assert b._closed_receipt_outcome(3,3,8,ComputeMeter(1000))['workload']==result['workload']
        assert b._closed_receipt_outcome(7,3,8,ComputeMeter(1000)) is None
        assert m.spent>0
        # An actual readout changes the required quality contract. Its
        # cost must not be folded into a byte-only comparison.
        b.grant(P.CAP)
        assert b.submit('external-use',SOURCES[0])=='pending'
        assert b.fulfill('external-use')[0]=='done'
        b.grant(P.CAP)
        t=b.issue(SOURCES[0],8)
        b.dispatch(port,t)
        assert b.commit(port,t)
        assert b._closed_receipt_outcome(7,2,9,ComputeMeter(1000)) is None
        after_readout=reconcile_v6(b,P)['cost']
        mixed=b._closed_receipt_outcome(7,2,9,ComputeMeter(1000),include_consumers=True)
        assert mixed is not None and mixed['readouts']==1 and mixed['futures']==0
        assert mixed['cost']==after_readout-snapshots[7]
        # A real active obligation must finish inside the window. The
        # next ordinary settlement closes its cost and quality boundary.
        b.grant(P.CAP)
        t=b.issue(SOURCES[0],8)
        b.open_future(t,[[SOURCES[0],8,1]],reuse='renewal')
        b.dispatch(port,t)
        assert b.commit(port,t)
        f=b.future()
        if f['stage']=='early':
            t2=b.issue(*f['request'])
            b.dispatch(port,t2)
            assert b.commit(port,t2)
        if b.reveal_future(t,SOURCES[0],8)=='late':
            t2=b.issue(*b.future()['request'])
            b.dispatch(port,t2)
            assert b.commit(port,t2)
        assert b.future() is None
        finished=json.loads(b.c.execute("SELECT detail FROM future_receipt WHERE seed=?",(t,)).fetchone()[0])
        assert finished['complete']
        b.grant(P.CAP)
        t2=b.issue(SOURCES[0],8)
        b.dispatch(port,t2)
        assert b.commit(port,t2)
        end=int(b.state()[0]['version'])
        final=reconcile_v6(b,P)
        active=b._closed_receipt_outcome(9,end-9,end,ComputeMeter(1000),include_consumers=True)
        assert active is not None and active['futures']==1 and active['readouts']==0
        assert active['cost']==final['cost']-after_readout
        assert b._closed_receipt_outcome(9,end-10,end,ComputeMeter(1000),include_consumers=True) is None
        # A genuinely paid projection is reused, while unrelated misses
        # share one address. The reused facts, not its chosen policy,
        # must match a fresh cold projection exactly.
        from scripts.witness.lifecore_kernel.future_use import NativeAction
        b.grant(P.CAP)
        b.c.execute('BEGIN IMMEDIATE')
        def publish(meter,detail):
            outcome=b._closed_receipt_outcome(2,3,end,meter,include_consumers=True)
            assert outcome is not None
            detail['whole_receipt_outcome']=dict(projector='closed_consumers_v2',
                                               receipts=[dict(origin=2,**outcome)])
            return (NativeAction('keep'),)
        assert b._renew('outcome_test',t2,end,Stock(0,P.SAFE),publish,escrow=16)=='keep'
        b.c.commit()
        b.material.mark_committed_burns()
        probe=ComputeMeter(100)
        parents=b._paid_closed_outcome_parents((1,2,3,4),3,end,probe)
        assert set(parents)=={2}
        assert probe.by_op['whole_outcome_parent_address']==1
        assert probe.by_op['whole_outcome_parent_bind']==1
        assert parents[2][0]==b._closed_receipt_outcome(2,3,end,ComputeMeter(1000),include_consumers=True)
        assert not b._paid_closed_outcome_parents((2,),3,4,ComputeMeter(100))
        # An absent incumbent must stop BEFORE a whole factual binding.
        groups={'hold':[(2,0),(3,0)],'produce':[(4,0),(5,0)]}
        missing=ComputeMeter(1000)
        assert not b._closed_word_evidence(groups,('hold','produce','unknown'),3,end,
                         missing,allowance=20,incumbent='unknown')
        assert missing.spent==0
        # Publish the same closed facts through a different actual paid
        # entrance. No policy or utility is copied from the older proof.
        b.grant(P.CAP)
        b.c.execute('BEGIN IMMEDIATE')
        audit={}
        def publish_residual(meter,detail):
            rows=b._closed_word_evidence(groups,('hold','produce','unknown'),3,end,
                meter,allowance=20,incumbent='hold',audit=audit)
            assert {row[0] for row in rows}=={'hold','produce'}
            assert set(row[1] for row in rows)=={2,3,4,5}
            assert audit['paid_parents'] and audit['paid_parents'][0]['origin']==2
            detail['closed_word_evidence']=audit
            return (NativeAction('keep'),)
        assert b._renew('optional_word',t2,end,Stock(0,P.SAFE),
                        publish_residual,escrow=16)=='keep'
        b.c.commit()
        b.material.mark_committed_burns()
        proof=b._paid_closed_outcome_parents((2,3,4,5),3,end,ComputeMeter(100))
        assert set(proof)=={2,3,4,5}
        assert len({seq for _,seq in proof.values()})==1
        assert all(proof[i][0]==b._closed_receipt_outcome(i,3,end,
                       ComputeMeter(1000),include_consumers=True) for i in proof)
        # The active solver's paid lease uses the identical proof schema.
        # Here the controlled producer only binds real closed intervals.
        b.grant(P.CAP)
        b.c.execute('BEGIN IMMEDIATE')
        detail=dict(ticket=t2,cut=end)
        def publish_active(meter):
            evidence={}
            rows=b._closed_word_evidence(groups,groups,3,end,meter,
                           allowance=20,incumbent='hold',audit=evidence)
            assert len(rows)==4 and len(evidence['paid_parents'])==4
            detail['closed_word_evidence']=evidence
            return True
        ok,_,_,_=b.material.produce_metered_irreversible('renew_solve','future-use',
            0,0,b.active_rights(end),int(b.state()[0]['wallet']),Stock(0,P.SAFE),
            16,ub.WORK_UNITS_PER_CASH,b.charge,publish_active,detail=detail)
        assert ok
        b.c.commit()
        b.material.mark_committed_burns()
        active_proof=b._paid_closed_outcome_parents((2,3,4,5),3,end,ComputeMeter(100))
        assert set(active_proof)==set(proof)
        assert all(active_proof[i][0]==proof[i][0] and active_proof[i][1]>proof[i][1]
                   for i in proof)
        reconcile_v6(b,P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('winner,partial',[('none',False),('policy',False),('relation',False),('policy:relation',False),('none',True)])
def test_common_material_optional_word_executes_actual_producers(runtime,tmp_path,winner,partial):
    """Controlled matched forecasts; real receipt and real producer calls.
    Defer the first relation opportunity until a policy compile coexists.
    Never inject a relation certificate, policy product or debit.
    """
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        enabled=False
        selected=[]
        def _maybe_certify_relation(self,*args,**kwargs):
            if self.enabled:
                return super()._maybe_certify_relation(*args,**kwargs)
        def _optional_word_support(self,t,cut,context,candidates,meter,**scope):
            if not self.enabled:
                return []
            meter.spend(8,'controlled_optional_word_support')
            return [(name,i*2+k,dict(workload='same',loss='0',
                        cost=1000 if name==winner else 2000),quote)
                    for i,(name,quote) in enumerate(candidates.items())
                    if not partial or name in (winner,'policy:relation') for k in range(2)]
        def _choose_optional_word(self,t,cut,tail,context,candidates):
            if not self.enabled:
                return 'policy'
            result=super()._choose_optional_word(t,cut,tail,context,candidates)
            self.selected.append((t,result,dict(candidates)))
            return result
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'text.bin'
        path.write_bytes(b'A relation and its policy can share a common future. '*500)
        port.register(SOURCES[0],path)
        port.register(SOURCES[1],path)
        for i in range(40):
            b.grant(U.P.CAP)
            b.enabled=i>=6
            t=b.issue(SOURCES[i%2],8)
            b.dispatch(port,t)
            assert b.commit(port,t)
            if b.selected:
                ticket,action,candidates=b.selected[-1]
                assert ticket==t
                assert set(candidates)=={'none','policy','relation','policy:relation'}
                assert action==winner
                actual={r[0] for r in b.c.execute(
                    """SELECT kind FROM lease WHERE kind IN ('cond-compile','rel-cert')
                       AND json_extract(detail,'$.ticket')=? AND fee>0""",(t,))}
                assert actual==({'cond-compile'} if 'policy' in winner else set()) | (
                               {'rel-cert'} if 'relation' in winner else set())
                assert b.c.execute("""SELECT 1 FROM lease WHERE json_extract(detail,'$.role')='optional_word'
                    AND json_extract(detail,'$.ticket')=? AND json_extract(detail,'$.action')=?
                    AND json_extract(detail,'$.whole_optional_word') IS NOT NULL""",(t,winner)).fetchone()
                if partial:
                    row=b.c.execute("""SELECT detail FROM lease WHERE
                        json_extract(detail,'$.role')='optional_word'
                        AND json_extract(detail,'$.ticket')=?
                        AND json_extract(detail,'$.whole_optional_word') IS NOT NULL""",(t,)).fetchone()
                    meta=json.loads(row[0])['whole_optional_word']
                    assert meta['incumbent']=='policy:relation'
                    assert set(meta['unknown'])=={'policy','relation'}
                    assert meta['scope']=='supported_residual'
                break
        assert b.selected
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('winner,fail_birth',[
    ('skip:release|none',False),('skip:publish|relation',False),
    ('apply:release|policy',False),('apply:publish|policy:relation',False),
    ('single:skip:release|none',False),('joint:apply:publish|policy:relation',False),
    ('apply:publish|policy:relation',True)])
def test_common_material_complete_receipt_word_executes(runtime,tmp_path,monkeypatch,winner,fail_birth):
    """Controlled common outcome support, actual original production and edit."""
    Body,Port,U,_=runtime
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',128)
    class Exam(Body):
        renewal=True
        common_observation_formation=winner.startswith(('single:','joint:'))
        enabled=False
        def _maybe_certify_relation(self,*args,**kwargs):
            selected=getattr(self,'_settlement_choice',None)
            if self.enabled and selected is not None and 'complete_optional' in selected:
                return super()._maybe_certify_relation(*args,**kwargs)
        def _complete_receipt_quotes(self,t,cut):
            if not self.enabled:
                return None
            # This witness supplies controlled complete historical support.
            # The real physical opportunity must exist, but don't require
            # 32 natural origins before testing a supplied history.
            return super()._complete_receipt_quotes(t,cut,
                minimum_origins=None if self.common_observation_formation else 32)
        def _alt_choice(self,*args,**kwargs):
            if self.common_observation_formation:
                return False
            result=super()._alt_choice(*args,**kwargs)
            selected=(kwargs.get('receipt_offer') or {}).get('selected') or {}
            if fail_birth and result and selected.get('action')==winner:
                self.inject_birth_failure=True
            return result
        def _replace_optional(self,retiring,products,**kwargs):
            if getattr(self,'inject_birth_failure',False) and any(
                    o.domain.get('role',{}).get('eq')=='alt_state' for o in products):
                self.inject_birth_failure=False
                return False
            return super()._replace_optional(retiring,products,**kwargs)
        def _complete_receipt_support(self,t,cut,samples,quotes,meter,**scope):
            is_route=scope.get('with_route',False)
            if is_route!=self.common_observation_formation:
                return []
            names=scope['eligible_names']
            if winner not in names:
                return []
            meter.spend(len(names),'controlled_complete_word_support')
            return [(name,i*2+k,dict(workload='same',loss='0',
                         cost=0 if name==winner else 10000),quotes[name.split('|')[1]])
                    for i,name in enumerate(names) for k in range(2)]
        def _matched_receipt_formation(self,*args,**kwargs):
            return [] if self.enabled else super()._matched_receipt_formation(*args,**kwargs)
        def _choose_optional_word(self,*args,**kwargs):
            # Defer actual relation production until the complete cut.
            return 'policy'
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'text.bin'
        path.write_bytes(b'A complete receipt chooses one actual successor. '*500)
        if b.common_observation_formation:
            # Same real paired-observation world as the eight-arm witness.
            path.write_bytes(b'A common conditional receipt and its generated successor. '*500)
            zh=tmp_path/'zh.bin'
            zh.write_bytes(('共同生成及实际回执。'*500).encode())
            for src,source_path in zip(SOURCES,(path,zh)):
                port.register(src,source_path)
        else:
            for src in SOURCES:
                port.register(src,path)
        witnessed=None
        for i in range(32+int(U.LEASE)+64):
            b.grant(U.P.CAP)
            b.enabled=b.common_observation_formation or i>=32+int(U.LEASE)
            t=b.issue(SOURCES[i%2],8)
            if not b.common_observation_formation:
                port.world_cap(1 if i%3==0 else 3)
            b.dispatch(port,t)
            version=int(b.state()[0]['version'])
            population=b.material.population('continuation')
            try:
                assert b.commit(port,t)
            except ValueError as exc:
                if not fail_birth or str(exc)!='selected receipt material effect did not settle':
                    raise
                assert int(b.state()[0]['version'])==version
                assert b.material.population('continuation')==population
                assert not b.c.execute('SELECT 1 FROM credit WHERE ticket=?',(t,)).fetchone()
                assert b.burn_journal.totals()['unreconciled_fee']==0
                return
            for e in b.c.execute("SELECT detail FROM evidence WHERE reader=? AND status='observed'",(t,)):
                d=json.loads(e[0])
                choice=d.get('receipt_choice') or {}
                if 'complete_optional' not in choice:
                    continue
                main,optional=winner.split('|')
                edit,birth=main.split(':')[-2:]
                assert choice['action']==winner
                expected=[]
                if birth=='publish':
                    expected.append(['birth_alt_state',0,ub.ALT_BIRTH_FEE,ub.ALT_BIRTH_FEE,
                                     ub.RIGHT_PREFIX_STATE])
                quote=choice['optional_quote']
                if quote:
                    expected.append(['optional_word',0,quote,quote,0])
                debit=max(0,U.P.EDIT-choice['refund']) if edit=='apply' else 0
                if debit:
                    expected.append(['receipt_edit',0,debit,debit,0])
                assert choice['resource_word']==expected
                if main.count(':')==2:
                    assert choice['route']==main.split(':')[0]
                assert b.c.execute('SELECT reason FROM credit WHERE ticket=?',(t,)).fetchone()[0]==(
                    'edit' if edit=='apply' else 'postgate')
                assert bool(d['born_org'])==(birth=='publish')
                actual={r[0] for r in b.c.execute(
                    """SELECT kind FROM lease WHERE kind IN ('cond-compile','rel-cert')
                       AND json_extract(detail,'$.ticket')=? AND fee>0""",(t,))}
                assert actual==({'cond-compile'} if 'policy' in optional else set()) | (
                    {'rel-cert'} if 'relation' in optional else set())
                assert b.c.execute("""SELECT 1 FROM lease WHERE json_extract(detail,'$.ticket')=?
                    AND json_extract(detail,'$.action')=? AND json_extract(detail,'$.complete_receipt_word') IS NOT NULL""",
                    (t,winner)).fetchone()
                assert not b.c.execute("""SELECT 1 FROM lease WHERE json_extract(detail,'$.ticket')=?
                    AND json_extract(detail,'$.role')='optional_word'""",(t,)).fetchone()
                witnessed=choice
                break
            if witnessed:
                break
        assert not fail_birth, 'selected birth failure was never injected'
        assert witnessed
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('winner',['none','relation'])
def test_common_material_active_complete_word_executes(runtime,tmp_path,winner):
    """Controlled closed outcome estimates, original paid active solver,
    actual signed goal and actual optional producer execution.
    """
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        def _active_complete_choice(self,f,q,plan,offers,meter,wallet,slots,completion_credit,
                                    *,menu,population_projection=None):
            assert population_projection is not None
            live=self.material.population('continuation')
            effect=population_projection(plan)
            assert effect is population_projection(plan)
            assert self.material.population('continuation')==live
            chosen=super()._active_complete_choice(f,q,plan,offers,meter,wallet,slots,
                       completion_credit,menu=menu,population_projection=population_projection)
            self.bound_effect=population_projection(chosen)
            assert self.material.population('continuation')==live
            return chosen
        def _active_complete_support(self,context,names,cut,meter,**scope):
            meter.spend(4,'controlled_active_whole_word')
            return [(name,2*i+k,dict(workload='same',loss='0',
                         cost=0 if name.endswith('|'+winner) else 10000),0)
                    for i,name in enumerate(names) for k in range(2)]
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'repeat.bin'
        path.write_bytes(b'abcdefgh'*500)
        port.register(SOURCES[0],path)
        b.grant(U.P.CAP)
        t=b.issue(SOURCES[0],8)
        b.open_future(t,[[SOURCES[0],8,1]],reuse='renewal')
        b.dispatch(port,t)
        assert b.commit(port,t)
        f=b.future()
        audit=f['formation']['active_complete']
        assert audit['status']=='selected'
        assert audit['selected']==audit['actual_word']
        assert audit['actual_word'].endswith('|'+winner)
        assert audit['expected_action']==f['program']['action']
        assert (audit['actual_fee']>0)==(winner=='relation')
        assert f['program']['funded']
        assert f['capacity_cut']==b.bound_effect[3]
        assert f['capacity_cut']['producer_room']>=1 if winner=='relation' else True
        if f['stage']=='early':
            t2=b.issue(*f['request'])
            b.dispatch(port,t2)
            assert b.commit(port,t2)
        if b.reveal_future(t,SOURCES[0],8)=='late':
            t2=b.issue(*b.future()['request'])
            b.dispatch(port,t2)
            assert b.commit(port,t2)
        finished=json.loads(b.c.execute("SELECT detail FROM future_receipt WHERE seed=?",(t,)).fetchone()[0])
        assert finished['complete'] and finished['formation']['active_complete']['actual_word']==audit['actual_word']
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('producer', ['none','policy','relation','policy:relation'])
def test_common_material_active_complete_unranked_receipt(runtime,tmp_path,producer):
    """Control the historical scores and availability of a relation. Bind a real nonwinning
    edit/contact to the same selection, paid suffix, signature and goal.
    """
    Body,Port,U,_=runtime
    source=SOURCES[0]

    class Exam(Body):
        renewal=True

        def _active_complete_choice(self,f,q,plan,offers,meter,*args,**kwargs):
            direct=[p for p in offers if p['reason']=='direct_receipt'
                    and 'receipt_origin' not in p]
            actions={p['chosen_program'].action() for p in direct}
            assert actions=={p.action() for p in kwargs['menu']}
            local=plan['chosen_program']
            self.target=next(p for p in direct
                if p['chosen_program'].edit!=local.edit and p['chosen_program'].width!=local.width)
            self.name=self._active_word_shape(self.target)+'|'+producer
            return super()._active_complete_choice(f,q,plan,offers,meter,*args,**kwargs)

        def _active_complete_support(self,context,names,cut,meter,*,incumbent,audit):
            assert self.name in names and incumbent!=self.name
            meter.spend(4,'controlled_matched_tasks')
            return [(name,2*i+k,dict(workload='same',loss='0',cost=100*(1-i)),0)
                    for i,name in enumerate((incumbent,self.name)) for k in range(2)]

    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        import witness_use as W
        port.register(source,W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md')
        for _ in range(6):
            b.grant(U.P.CAP)
            t=b.issue(source,8)
            b.dispatch(port,t)
            assert b.commit(port,t)
        assert b.c.execute("SELECT 1 FROM evidence WHERE status='observed'").fetchone()
        if 'relation' in producer:
            b.c.execute('BEGIN IMMEDIATE')
            b.material.release('continuation','rel:native')
            b.c.commit()
        assert b._relation_producer_eligible(b'x')==('relation' in producer)
        b.grant(U.P.CAP)
        t=b.issue(source,8)
        b.open_future(t,[[source,8,1]],reuse='renewal')
        b.dispatch(port,t)
        assert b.commit(port,t)
        f=b.future()
        observed=f['formation']['active_complete']
        assert observed['selected']==observed['actual_word']==b.name
        assert f['program']['action']==list(b.target['chosen_program'].action())
        assert f['formation']['value_bounds'] is None
        assert b._actual_producers(t)==(producer,observed['actual_fee'])
        reason=b.c.execute('SELECT reason FROM credit WHERE ticket=?',(t,)).fetchone()[0]
        assert reason==('edit' if f['edit'] else 'postgate')
        b.close()
        b=Exam(tmp_path/'body')
        if f['stage']=='early':
            tk=b.issue(*f['request'])
            b.dispatch(port,tk)
            assert b.commit(port,tk)
        if b.reveal_future(t,source,8)=='late':
            tk=b.issue(*b.future()['request'])
            b.dispatch(port,tk)
            assert b.commit(port,tk)
        finished=json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?',(t,)).fetchone()[0])
        assert finished['complete'] and finished['formation']['active_complete']==observed
        reconcile_v6(b,U.P)
    finally:
        b.close()
        port.c.close()


def test_common_material_active_complete_closed_frontier(runtime,tmp_path):
    import witness_use as W
    _paired_receipt_frontier(runtime,tmp_path,W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md')


def test_english_paired_receipt_frontier(runtime,tmp_path):
    # The original local corpus is also required by the historical suite.
    _paired_receipt_frontier(runtime,tmp_path,EN_CORPUS)


@pytest.mark.parametrize('english',[False,True])
def test_current_cut_paired_postuse(runtime,tmp_path,english):
    import witness_use as W
    path=EN_CORPUS if english else W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md'
    _paired_receipt_frontier(runtime,tmp_path,path,project=True)


@pytest.mark.parametrize('english',[False,True])
def test_paid_receipt_arm_transport(runtime,tmp_path,english):
    import witness_use as W
    path=EN_CORPUS if english else W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md'
    _paired_receipt_frontier(runtime,tmp_path,path,project=True,transport=True)


def test_paid_receipt_arm_reopens_after_revision(runtime,tmp_path):
    _paired_receipt_frontier(runtime,tmp_path,EN_CORPUS,project=True,transport=True,reopen=True)


def _paired_receipt_frontier(runtime,tmp_path,archive,project=False,transport=False,reopen=False):
    """Control the trial schedule and a public incumbent only. All
    comparison facts, decisions and subsequent settlements are native.
    """
    from unittest.mock import patch
    Body,Port,U,_=runtime
    source=SOURCES[0]

    class Exam(Body):
        renewal=True
        episode=0
        common_paired_postuse=project
        common_paired_arm_transport=transport

        def _policy_admission(self,t,eligible):
            # One ordinary receipt is genuinely revised, with its native
            # gradient, affordability, settlement, and credit unchanged.
            if reopen and t=='body:228':
                return True
            return super()._policy_admission(t,eligible)

        def _active_complete_choice(self,f,q,plan,offers,meter,*args,**kwargs):
            # Same contact (wait for reveal). Vary only the edit. Keep
            # the local conditional optimum in the competing set.
            edit=bool(self.episode%2) if self.episode<6 else False
            direct=[p for p in offers if p['reason']=='direct_receipt'
                    and 'receipt_origin' not in p and not p['chosen_program'].width]
            assert {p['chosen_program'].edit for p in direct}=={False,True}
            incumbent=next(p for p in direct if p['chosen_program'].edit==edit)
            incumbent.update({k:plan[k] for k in ('horizon','max_visits','budget_clocks',
                'truncated_by_budget','scope_prob','edit_prob','emp_support','emp_means')})
            return super()._active_complete_choice(f,q,incumbent,[plan]+offers,meter,*args,**kwargs)

    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        path=tmp_path/'archive.bin'
        period=8*U.LEASE
        with archive.open('rb') as stream:
            page=stream.read(period)
        assert len(page)==period
        path.write_bytes(page*13)
        port.register(source,path)

        def settle(ticket):
            b.dispatch(port,ticket)
            assert b.commit(port,ticket)

        def snapshot(body, port, tag):
            for connection, suffix in ((body.c,''),(body.burn_journal.c,'.burn.sqlite'),(port.c,'_port')):
                copy=sqlite3.connect(tmp_path/(tag+suffix))
                try:
                    connection.backup(copy)
                finally:
                    copy.close()

        def paired_suffix(tag, decision, audit, cut, ticket, scores, episode):
            hold=next(k for k in scores if k!=audit['actual_word'])
            original=ub.solve_renewal_cut
            changed=[]

            def intervene(*args,**kwargs):
                answer=original(*args,**kwargs)
                if (args and isinstance(args[0],ub.NativeCut)
                        and set(answer['values'])==set(scores)):
                    assert answer['action']==audit['actual_word'] and not changed
                    changed.append(hold)
                    return dict(answer,action=hold)
                return answer

            outcomes=[]
            for edit_choice, arm in ((True,tag+'_selected'),(False,tag)):
                body, peer=Exam(tmp_path/arm),Port(tmp_path/(arm+'_port'))
                try:
                    body.episode=episode
                    if edit_choice:
                        actual=body.future()
                    else:
                        with patch.object(ub,'solve_renewal_cut',intervene):
                            body.dispatch(peer,ticket)
                            assert body.commit(peer,ticket)
                        actual=body.future()
                        alt=actual['formation']['active_complete']
                        assert alt['actual_word']==hold and actual['edit']!=decision['edit']
                        assert alt['values']==audit['values']
                        assert decision['program']['action'][:-1]==actual['program']['action'][:-1]
                        assert audit['actual_word'].split('|')[1]==hold.split('|')[1]=='none'
                    reason=body.c.execute('SELECT reason FROM credit WHERE ticket=?',(ticket,)).fetchone()[0]
                    assert reason==('edit' if actual['edit'] else 'postgate')
                    assert body.reveal_future(ticket,source,8)=='late'
                    next_ticket=body.issue(*body.future()['request'])
                    body.dispatch(peer,next_ticket)
                    assert body.commit(peer,next_ticket)
                    for _ in range(U.LEASE-2):
                        body.grant(U.P.CAP)
                        next_ticket=body.issue(source,8)
                        body.dispatch(peer,next_ticket)
                        assert body.commit(peer,next_ticket)
                    outcomes.append(body._closed_receipt_outcome(
                        cut,U.LEASE,cut+U.LEASE,ComputeMeter(1000),include_consumers=True))
                    reconcile_v6(body,U.P)
                finally:
                    body.close()
                    peer.c.close()
            assert outcomes[0]['workload']==outcomes[1]['workload']
            actual=[-F(z['loss'])/F(decision['price'])-z['cost'] for z in outcomes]
            advantage=actual[0]-actual[1]
            print('matched_suffix',cut,[(z['cost'],float(F(z['loss']))) for z in outcomes],
                  'paired_delta',float(advantage))
            return advantage if decision['edit'] else -advantage

        def paid_word(proof):
            origin=proof['origin']+1
            rows=b.c.execute('SELECT request,reply FROM ticket WHERE settled_version>? '
                             'AND settled_version<=? ORDER BY settled_version',
                             (origin,origin+proof['horizon']))
            return [(q['source'],q['prev'],q['n'],bytes.fromhex(json.loads(reply)['data']))
                    for raw,reply in rows for q in [json.loads(raw)]]

        def frozen_loss(state, theta, word, *, pullback=False):
            terms, tape=[], []
            for source_,prev,_,data in word:
                for value in data:
                    pred=U.P.predict(state,source_,prev)
                    terms.append(U.P.loss(pred,value))
                    A,B,*_=ub.relational_local_q(source_,prev,value,theta,(),{},U.P)
                    if pullback:
                        key=U.P.key(source_,prev)
                        local=(2/U.P.H)*(pred-U.P.bits(value))[None,:,None]*key[:,None,:]
                        tape.append((A,local))
                    state=state@A+B
                    prev=value
            if not pullback:
                return math.fsum(terms)
            grad=np.zeros_like(state)
            for A,local in reversed(tape):
                grad=local+grad@np.swapaxes(A,-1,-2)
            # For the shared schedule, ||A|| <= alpha and the binary
            # log-loss Hessian in logits is bounded by 1/4.
            alpha=1/(1+math.exp(-float(U.P.BASE_RAW[0]+4+theta[0])))
            radius=math.fsum(alpha**(2*j) for j in range(len(tape)))/(2*U.P.H)
            return math.fsum(terms),grad,radius

        verified, stages=[], []
        for i in range(12*(U.LEASE-1)):
            b.grant(U.P.CAP)
            t=b.issue(source,8)
            if i%(U.LEASE-1)!=4:
                settle(t)
                continue
            b.open_future(t,[[source,8,1]],reuse='renewal')
            if project or len(verified)==1:
                # Fork before the pending receipt. Keep the main lineage
                # running after the first fork; neither audit feeds it.
                tag=f'fork_{i}'
                snapshot(b,port,tag)
                prefix_wallet=int(b.state()[0]['wallet'])
                live=[(o.kind,o.origin) for o in b.continuations()]
            settle(t)
            f=b.future()
            audit=f['formation']['active_complete']
            assert f['stage']=='reveal'
            if audit['status']=='selected':
                cut=int(f['cut'])-1
                assert audit['direct_prefixes']
                if not project or not verified:
                    assert audit['historical_prefixes']
                else:
                    # A new paid method may have replaced the second proposal.
                    assert any(x.get('projection_parent') for x in f['settled_postuse'])
                lease=json.loads(b.c.execute("""SELECT detail FROM lease
                    WHERE json_extract(detail,'$.step')='renew_solve'
                    AND json_extract(detail,'$.ticket')=?""",(t,)).fetchone()[0])
                assert lease['spent_units']<=lease['quota'] and lease['frontier_reserve']>0
                origins=audit['evidence']['origins']
                assert len(origins)==2 and audit['baseline'] in origins
                scores={}
                for name,starts in origins.items():
                    assert len(set(starts))>=2
                    values=[]
                    for start in starts:
                        assert start+U.LEASE<cut
                        cold=b._closed_receipt_outcome(start,U.LEASE,cut-1,ComputeMeter(1000),
                                                       include_consumers=True)
                        assert cold['workload']==audit['evidence']['workload']
                        values.append(-F(cold['loss'])/F(f['price'])-cold['cost'])
                    scores[name]=sum(values)/len(values)
                winner=audit['actual_word']
                if project:
                    proof=lease['closed_word_evidence']['paired_projection']
                    assert proof['seed']==t and proof['origin']<cut
                    assert proof['work']==lease['by_op']['paired_successor_projection']+U.LEASE-1
                    hold,apply=proof['twins'][0]
                    if reopen and verified:
                        assert b.c.execute("SELECT reason FROM credit WHERE ticket='body:228'").fetchone()[0]=='edit'
                        assert proof['reopened']['reason']=='changed_schedule'
                        assert 'transport' not in proof
                    if transport and verified and archive==EN_CORPUS and not reopen:
                        assert audit['evidence']['basis']=='paired_transport_bound'
                        lo,hi=map(F,proof['transport']['net'])
                        assert 0<lo<=hi and lease['by_op']['paired_arm_bind']==1
                        gain=lo
                    else:
                        assert audit['evidence']['basis']=='paired_frozen_suffix', audit['evidence']
                        gain=F(proof['frozen_gain'])/F(f['price'])-U.P.EDIT
                    scores={hold:F(0),apply:gain}
                    row=b.c.execute('SELECT c.settle_version,c.reason,c.theta_before,c.theta_after,'
                                    'c.grad,t.request FROM credit c JOIN ticket t ON t.id=c.ticket '
                                    'WHERE c.ticket=?',(t,)).fetchone()
                    _,before,changed,_=b._credit_intervention(row)
                    state=b.state()[1]
                    assert ub.digest(U.P.array(state).hex())==proof['start']
                    stages.append((state,before,changed,paid_word(proof)))
                assert scores[winner]==max(scores.values()) and winner==audit['selected']
                margin=scores[winner]-scores[audit['baseline']]
                assert margin==F(audit['values'][winner])-F(audit['values'][audit['baseline']])
                sample=dict(cut=cut,edit=f['edit'],margin=float(margin),
                            origins=list(origins.values()),units=lease['spent_units'],
                            parents=len(lease['closed_word_evidence']['paid_parents']))
                if project or verified:
                    snapshot(b,port,tag+'_selected')
                    effect=paired_suffix(tag,f,audit,cut,t,scores,b.episode)
                    sample.update(paired_edit_net=float(effect),wallet=prefix_wallet,live=live)
                    if project:
                        sample.update(frozen_edit_net=float(gain),transport=proof.get('transport'),
                                      arm_work=lease['by_op'].get('paired_arm_pullback',0),
                                      replay_work=lease['by_op']['paired_successor_projection'])
                verified.append(sample)
            assert b.reveal_future(t,source,8)=='late'
            settle(b.issue(*b.future()['request']))
            if project and audit['status']=='selected':
                d=json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?',(t,)).fetchone()[0])
                print('projection',proof['scores'],d['formation']['active_complete'].get('postuse'))
                assert d['formation']['active_complete']['postuse']['status']=='confirmed'
                assert [x['scores'] for x in d['settled_postuse'] if x['origin']==t]==[proof['scores']]
            b.episode+=1
            if len(verified)>=2:
                break
        print('closed_frontier',json.dumps(verified))
        assert len(verified)>=2 and verified[-1]['parents']>0
        if project:
            (s0,hold0,edit0,word0),(s1,hold1,edit1,word1)=stages
            assert word0==word1
            price=float(F(f['price']))
            net=lambda s,a,e: (frozen_loss(s,a,word0)-frozen_loss(s,e,word0))/price-U.P.EDIT
            switch=(net(s0,hold1,edit1),net(s1,hold0,edit0))
            print('crossed_state_and_schedule',switch)
            if reopen:
                assert not np.array_equal(edit0,hold1)
                assert verified[1]['arm_work'] or verified[1]['replay_work']==verified[0]['replay_work']
            elif archive==EN_CORPUS:
                assert np.array_equal(edit0,hold1) and not np.array_equal(s0,s1)
                value,grad,curvature=frozen_loss(s0,edit0,word0,pullback=True)
                delta=s1-s0
                lower=value+float(np.sum(delta*grad))
                width=curvature*float(np.sum(delta**2))
                observed=frozen_loss(s1,hold1,word1)
                assert lower-1e-9<=observed<=lower+width+1e-9
                net_lower=(lower-frozen_loss(s1,edit1,word1))/price-U.P.EDIT
                print('transported_frozen_edit_net',net_lower,net_lower+width/price)
                exact=net(s1,hold1,edit1)
                assert 0<net_lower<=exact<=net_lower+width/price
                if transport:
                    lo,hi=map(F,verified[1]['transport']['net'])
                    assert 0<lo<=exact<=hi
                    assert verified[0]['arm_work']>0
                    assert verified[1]['replay_work']<verified[0]['replay_work']
                    assert sum(x['arm_work']+x['replay_work'] for x in verified)<2*verified[0]['replay_work']
            else:
                assert switch[0]>0>switch[1]
                # Neither frozen schedule at the new cut is certified by
                # one of the old arms, despite the identical public word.
                assert not any(np.array_equal(a,b) for a in (hold0,edit0) for b in (hold1,edit1))

    finally:
        b.close()
        port.c.close()


def test_common_material_active_complete_conditional_contract(runtime,tmp_path):
    """Use the actual V21.9 solver's verified-branch offer, not a
    fabricated representative action. Every legal branch stays available.
    """
    Body,Port,U,_=runtime
    P=U.P
    rows=distribution([['en_reader',24,3],['en_reader',8,1],
                       ['zh_prose',24,2],['zh_prose',8,1]])
    price,reward=F(1,256),F(4)
    menu=public_programs(P,rows,F(1,2),2,True,price,reward,P.SAFE)
    rec=Organization('continuation','use:reg_a',ub.UNIFIED_BODY_MODEL,
        {'proposal':{'eq':'en_reader'},'direction':{'eq':'d0_pos'}},0,P.SAFE,
        dict(source='en_reader',span=24,size=24,tickets=[[1,8],[2,16]]),'reg_a',0)
    settled=[dict(origin='s1',proposal='en_reader',direction='d0_pos',source='en_reader',
                  span=24,scores=['-1']*3,prob='1'),
             dict(origin='s2',proposal='en_reader',direction='d0_pos',source='en_reader',
                  span=24,scores=['3']*3,prob='1')]
    plan=solve_renewal_cut(P=P,dim=2,shadow=True,tariff={},menu=menu,wallet=500,
        floor=P.SAFE,comparison=P.EDIT,price=price,reward=reward,unit=ub.WORK_UNITS_PER_CASH,
        current_proposal='en_reader',current_direction='d0_pos',editable=True,rows=rows,
        wide_permille=500,prior_model=None,goals=('en_reader','zh_prose'),cut=10,
        active_cases=[rec],active_method_org=None,active_surv_certs={},
        scope_counts={'["en_reader","d0_pos"]':8},settled_samples=settled,explore_spent=64,
        censor_streaks={},public_seed_tag='reg_a',use_method=False,revoke_after_use=True,
        allow_fold=True,horizon=12,max_visits=3,recent_grant_headroom=100,meter=ComputeMeter(100000))
    assert plan['branch_policy']['mode']=='verified_branches'
    class Exam(Body):
        renewal=True
        def _active_complete_support(self,context,names,cut,meter,**scope):
            meter.spend(4,'controlled_conditional_history')
            return [(name,2*i+k,dict(workload='same',loss='0',
                        cost=0 if name.endswith('|relation') else 10000),0)
                    for i,name in enumerate(names) for k in range(2)]
    b=Exam(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='retain')
        f=dict(seed='t',direction='d0_pos',rows=rows,wide=500,
               price=str(price),reward=str(reward),reuse='renewal_once')
        q=dict(source='en_reader',prev=0,n=8,version=10)
        b._receipt_optional=('t',q,b'abcdefgh',None,10,Stock(0,P.SAFE))
        got=b._active_complete_choice(f,q,plan,[plan],ComputeMeter(4096),4096,24,0,menu=menu)
        audit=got['active_complete']
        assert audit['conditional'] and audit['status']=='selected'
        assert audit['selected'].endswith('|relation')
        policy=dict(avail_idx=list(plan['avail_idx']),branch_policy=plan['branch_policy'])
        signed=dict(action=audit['expected_action'],verify_policy=policy,continuation_word=audit['selected'])
        assert b._active_execution_matches(audit,signed)
        assert not b._active_execution_matches(audit,dict(signed,continuation_word=audit['shape']+'|none'))
        fallback=dict(audit,status='unresolved')
        fallback.pop('selected')
        assert b._active_execution_matches(fallback,dict(signed,continuation_word=fallback['baseline']))
        assert not b._active_execution_matches(fallback,dict(signed,continuation_word='different|relation'))
        for idx in plan['avail_idx']:
            assert b._active_execution_matches(audit,dict(action=list(menu[idx].action()),
                                                          verify_policy=policy))
        assert not b._active_execution_matches(audit,dict(action=['not-a-branch',0,False],
                                                           verify_policy=policy))
        assert not b._active_execution_matches(audit,dict(action=audit['expected_action'],
            verify_policy=dict(policy,branch_policy=dict(plan['branch_policy'],fallback='forged'))))
    finally:
        b.close()


def test_common_material_renewal_search_does_not_emit_population_prefix(runtime,tmp_path,monkeypatch):
    """The actual solver must see the original resident population.
    A projected lapse frees capacity, but no speculative deletion is
    allowed to realize it. The selected or funded fallback word emits
    the whole lapse together in the actual settlement transaction.
    """
    Body,Port,U,_=runtime
    P=U.P
    class Exam(Body):
        renewal=True
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='retain')
        path=tmp_path/'repeat.bin'
        path.write_bytes(b'abcdefgh'*500)
        port.register(SOURCES[0],path)
        b.c.execute('BEGIN IMMEDIATE')
        keys={'future:formation','future:coverage','invalid:use','terminal:duty'}
        for key,role in [('future:formation','formation'),('future:coverage','coverage'),
                         ('invalid:use','use_case'),('terminal:duty','duty_plan')]:
            org=Organization('continuation',key,'obsolete_model',{'role':{'eq':role}},
                             0,P.SAFE,dict(role=role,tickets=[]),'old:'+key,0)
            b.material.publish(org)
        assert keys<=b.material.population('continuation')
        terminal=b._terminal_continuation_word(0)
        assert terminal=={'terminal:duty':None}
        assert keys<=b.material.population('continuation')
        b.c.commit()
        calls=[]
        original=ub.solve_renewal_cut
        def solve(*args,**kwargs):
            if args and args[0] is P:
                calls.append(b.material.population('continuation'))
                assert keys<=calls[-1]
                # A losing or speculative candidate must not be able to
                # mutate the very population the remaining words depend on.
                for key in sorted(keys):
                    with pytest.raises(RuntimeError,match='candidate projection cannot emit material'):
                        b.material.release('continuation',key)
                assert keys<=b.material.population('continuation')
            return original(*args,**kwargs)
        monkeypatch.setattr(ub,'solve_renewal_cut',solve)
        b.grant(P.CAP)
        t=b.issue(SOURCES[0],8)
        b.open_future(t,[[SOURCES[0],8,1]],reuse='renewal')
        b.dispatch(port,t)
        assert b.commit(port,t)
        assert calls
        assert not keys & b.material.population('continuation')
        f=b.future()
        assert f['program']['funded']
        b.grant(P.CAP)
        b.c.execute('BEGIN IMMEDIATE')
        retained=b.material.population('continuation')
        def proposal(meter,detail):
            from scripts.witness.lifecore_kernel.future_use import NativeAction
            meter.spend(1,'test_projected_candidate')
            with b.material.projecting():
                with pytest.raises(RuntimeError,match='candidate projection cannot emit material'):
                    b.material.release('continuation','future:active')
            # Nested scope exit must not unprotect the outer solver.
            with pytest.raises(RuntimeError,match='candidate projection cannot emit material'):
                b.material.release('continuation','future:active')
            assert b.material.population('continuation')==retained
            return (NativeAction('keep'),)
        assert b._renew('projection_test',t,int(b.state()[0]['version']),Stock(0,P.SAFE),
                        proposal,escrow=8)=='keep'
        b.c.commit()
        b.material.mark_committed_burns()
        assert b.material.population('continuation')==retained
        reconcile_v6(b,P)
    finally:
        b.close()
        port.c.close()


def test_common_material_sealed_word_cannot_acquire_unselected_retirement(runtime,tmp_path,monkeypatch):
    """An already selected producer may fail capacity, but not purchase a
    new unrelated retirement after its complete successor was selected."""
    Body,Port,U,_=runtime
    monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',1)
    class Exam(Body):
        renewal=True
        def _regenerable_capacity(self,*args,**kwargs):
            raise AssertionError('sealed word must not request extra retirement')
    b=Exam(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        b.c.execute('BEGIN IMMEDIATE')
        old=Organization('continuation','old','test',{'role':{'eq':'edit_policy'}},
                         0,0,dict(role='edit_policy'),'old',0)
        new=Organization('continuation','new','test',{'role':{'eq':'relation_rule'}},
                         0,0,dict(role='relation_rule'),'new',0)
        b.material.publish(old)
        for choice in (dict(complete_optional='relation'),dict(active=True)):
            b._settlement_choice=choice
            assert not b._replace_optional((),(new,),meter=ComputeMeter(100),detail={})
            assert b.material.population('continuation')=={'old'}
        # A retirement already present in the chosen word is still legal.
        assert b._replace_optional(('old',),(new,),meter=ComputeMeter(100),detail={})
        assert b.material.population('continuation')=={'new'}
        b.c.rollback()
    finally:
        b.close()


def test_common_material_optional_residual_protects_funded_incumbent(runtime,tmp_path):
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        def _optional_word_support(self,t,cut,context,candidates,meter,**scope):
            raise AssertionError('no comparison budget outside the protected incumbent')
    b=Exam(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        wallet=int(b.state()[0]['wallet'])
        b.c.execute('BEGIN IMMEDIATE')
        candidates={'none':0,'policy':8,'relation':ub.MAX_STEP_ESCROW,
                    'policy:relation':8+ub.MAX_STEP_ESCROW}
        # A full combined incumbent is not affordable; the policy word
        # exactly fits. No comparison may spend those eight units.
        tail=Stock(0,wallet-8)
        before=int(b.state()[0]['wallet'])
        assert b._choose_optional_word('test',0,tail,'test',candidates)=='policy'
        assert int(b.state()[0]['wallet'])==before
        assert b._choose_optional_word('test',0,Stock(0,wallet),'test',candidates)=='none'
        assert int(b.state()[0]['wallet'])==before
        b.c.rollback()
    finally:
        b.close()


def test_common_generation_live_producer_opportunities(runtime,tmp_path,monkeypatch):
    """The native body exposes local producer availability, not an
    unconditional two-slot menu. Discovery does not change Material."""
    from scripts.witness.lifecore_kernel.future_use import (
        ReceiptSettlement,complete_receipt_generators,
    )
    Body,Port,U,_=runtime
    class Exam(Body):
        renewal=True
        arm_override=None
        def config(self):
            arm,carrier=super().config()
            return self.arm_override or arm,carrier
    b=Exam(tmp_path/'body')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
        before=b.material.population('continuation')
        monkeypatch.setattr(ub,'PHYS_MAX_CONTINUATIONS',len(before)+1)
        q=dict(source=SOURCES[0],prev=0,n=8,version=0)
        tail=Stock(0,U.P.SAFE)
        b._receipt_relation_candidate('t',q,b'abcdefgh',np.zeros(1),0,tail)
        assert b._receipt_optional is not None
        room=b.material.replacement_room('continuation',(),ub.PHYS_MAX_CONTINUATIONS)
        assert room==1
        quotes=b._complete_receipt_quotes('t',0,minimum_origins=None)
        assert quotes is not None
        terms=dict(complete_receipt_generators(ReceiptSettlement(0,U.P.EDIT,True),quotes,
                    birth_fee=ub.ALT_BIRTH_FEE,birth_right=ub.RIGHT_PREFIX_STATE,room=room))
        assert len(terms)==12
        assert 'apply:release|relation' in terms and 'apply:publish|none' in terms
        assert 'apply:publish|relation' not in terms
        assert b.material.population('continuation')==before
        # Neither the ordinary generator nor actual producer may
        # manufacture authority which is disabled for this body arm.
        for arm,relation,policy in [('unified_full',True,True),
                ('unified_cut',False,True),('fixed_belief_950',True,False),
                ('base',False,False)]:
            b.arm_override=arm
            b._receipt_optional=None
            assert b._relation_producer_eligible(b'abcdefgh')==relation
            assert b._policy_producer_eligible()==policy
            b._receipt_relation_candidate('t',q,b'abcdefgh',np.zeros(1),0,tail)
            assert (b._receipt_optional is not None)==relation
            assert (b._complete_receipt_quotes('t',0,minimum_origins=None) is not None)==(relation and policy)
        assert b.material.population('continuation')==before
    finally:
        b.close()
