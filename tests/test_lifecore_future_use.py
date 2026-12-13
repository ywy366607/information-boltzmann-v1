"""Tests on the same paid body. The numerical checks do not grant capability credit."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from scripts.witness.lifecore_kernel.future_use import (
    Program, distribution, envelope, public_programs, score_curve,
)
from scripts.witness.lifecore_kernel.future_use_study import same_cut, SOURCES
from scripts.witness.lifecore_kernel.phase6_cumulative_study import (
    EN_CORPUS, ZH_CORPUS, reconcile_v6, unified_body_type, unpack,
)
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
        assert b.reveal_future(t,SOURCES[0],8)=='done'
        rec = json.loads(b.c.execute('SELECT detail FROM future_receipt').fetchone()[0])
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
