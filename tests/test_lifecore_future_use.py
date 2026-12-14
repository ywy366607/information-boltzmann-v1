"""Tests on the same paid body. The numerical checks do not grant capability credit."""
from fractions import Fraction as F
from itertools import product
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.future_use import (
    FORMATION, Program, case_score, compile_coverage_witness, coverage_signature,
    distribution, empirical_postuse_distribution, enumerate_public_renewal_dp, envelope,
    exposure_slices, folded_wait_value, formation_choice, formation_region,
    meta_check_worthwhile, meta_should_condense, omission_bound, prefix_scores,
    public_programs, region_accepts, scope_residual_value, score_curve,
    solve_renewal_cut, verify_coverage_witness,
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
            if i == 5:
                clock6_t = t
                clock6_f = dict(f)
                clock6_stage = stage
            if stage == 'late':
                deliver(b.issue(*b.future()['request']))

        assert clock6_f is not None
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

