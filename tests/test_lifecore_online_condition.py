"""Contract tests for LC04 / LC10 / LC11 / LC21 online conditional programs."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.online_partition import (
    ANSWERS,
    OnlinePartition,
    _insert_trace,
    _partition_with_tree,
)
from scripts.witness.lifecore_kernel.paid_condition import (
    COND_BIRTH,
    COND_LEASE,
    COND_MAINT,
    body_type,
)
from scripts.witness.v_gob.condition_study import archive, build, load, module, REPORT, SOURCE
from scripts.witness.v_gob.local_relations import LocalRelations
from scripts.witness.v_gob.action_domains import Queries
from scripts.witness.v_gob.residual import Branch


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root, _ = unpack(tmp_path_factory.mktemp('pinned_online'))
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


def test_online_read_tree_folding_and_stream_parity():
    stats = dict(leaves_born=0, nodes_folded=0)
    tree = Branch()
    for val in ANSWERS:
        tree, _ = _insert_trace(tree, [(('t', 0), val), (('u', 1), 1)], 0, (42,), 1, stats)
    # After 4 leaves, child ('u', 1) wasn't folded (only ans=1 populated); fill all 4 on ans=0.
    for val in ANSWERS:
        tree, _ = _insert_trace(tree, [(('t', 0), 0), (('u', 1), val)], 0, (42,), 2, stats)
    assert stats['nodes_folded'] >= 1
    assert tree.edges[0].ask is None and tree.edges[0].result == (42,)

    rel = LocalRelations([0, 1])
    q = Queries(rel)
    cells, missing = _partition_with_tree(q, {0: -1, 1: -2}, Branch(result=(7,)))
    assert cells == {(7,): q.root} and missing == []

    # Verify one full 48-step held-out stream matches Direct oracle with online bank + expiry.
    cases = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    case = next(c for c in cases if c['world'] == 'uniform' and c['seed'] >= 27208)
    with archive(module) as m:
        C = m.C
        prior = load(old[case['world']])
        rows = C.run(C.Planner(case['world'], 'cold'), case['world'], 'cold', case['seed'])['rows']
        ref = build(C, case, 'direct')
        expected = ref.p.play(rows, makers=ref), ref.log
        base = build(C, case, 'frozen')
        arm = OnlinePartition(
            base.uses, list(base.live), base.losses, base.issue,
            mode='frozen', bank={}, policy_mode='online', lease_steps=6,
        )
        arm.share(*prior)
        flow = arm.p.play(rows, makers=arm)
        assert (flow, arm.log) == expected
        assert arm.stats['cond_expired'] > 0
        C.Planner.solve.cache_clear()


def test_late_hole_invalidation_and_corrupt_rejection(runtime, tmp_path):
    root, Body, U, A = runtime
    P, T = U.P, A.T
    f_contract = root / 'research/v219_closure/FINAL_CONTRACT.zh.md'
    f_history = root / 'research/v2128_live_economy/README.zh.md'

    def setup(sub):
        bp, pp = tmp_path / (sub + '_body'), tmp_path / (sub + '_port')
        b, p = Body(bp), P.Port(pp)
        b.init('cond_reuse', 'factored')
        p.register('contract', f_contract)
        p.register('history', f_history)
        b.grant(2000)
        return b, p

    # Part 1: Corrupt digest & lease expiry both fall back cleanly to valid proof+rebuild.
    b, p = setup('corrupt')
    try:
        for _ in range(2):
            for src in ('contract', 'history'):
                t = b.issue(src, 8)
                b.dispatch(p, t)
                assert b.commit(p, t)
        prog = b.cond_info(2)
        assert prog is not None
        # Corrupt S_alt blob without mutating digest (`t5`, `obs_index=2` for edit=2).
        b.c.execute('UPDATE cond_program SET S_alt=zeroblob(length(S_alt)) WHERE edit=2')
        t_corrupt = b.issue('contract', 8)
        b.dispatch(p, t_corrupt)
        assert b.commit(p, t_corrupt)
        ev = dict(b.c.execute("SELECT * FROM evidence WHERE reader=? AND edit=2", (t_corrupt,)).fetchone())
        assert ev['status'] == 'observed' and ev['route'] != 'cond'
        assert json.loads(ev['detail'])['invalidated'] == 'invalidated_corrupt'

        # Re-test expiration beyond COND_LEASE (`t6`, `obs_index=3` for edit=2).
        b.c.execute('UPDATE cond_program SET expires=? WHERE edit=2', (b.state()[0]['version'] - 1,))
        t_exp = b.issue('history', 8)
        b.dispatch(p, t_exp)
        assert b.commit(p, t_exp)
        ev_exp = dict(b.c.execute("SELECT * FROM evidence WHERE reader=? AND edit=2", (t_exp,)).fetchone())
        assert json.loads(ev_exp['detail'])['expired_on_scan'] >= 1
    finally:
        b.c.close()
        p.c.close()

    # Part 2: Late out-of-order receipt filling a prefix hole inside `cond_program` forces `invalidated_late_hole`.
    b, p = setup('hole')
    try:
        # `t1` settles at v=1. Then `t_hole` (`history`, rowid=2) is issued at v=1 and kept pending (`cut=1 < 2`).
        t1 = b.issue('contract', 8)
        b.dispatch(p, t1)
        assert b.commit(p, t1)
        t_hole = b.issue('history', 8)
        b.dispatch(p, t_hole)
        # Commit 3 `'contract'` tickets (rowids 3,4,5) -> settles edit=2 and births `cond_program(2)` at front=3 (rows=[1,3,4]).
        for _ in range(3):
            t = b.issue('contract', 8)
            b.dispatch(p, t)
            assert b.commit(p, t)
        assert b.cond_info(2) is not None and b.cond_info(2)['front'] == 3
        # Settle `t_hole` (`rowid=2`, `settled_version=5 > front=3`); since cut=1<2 it preserves obs_count=1 and opens a hole in rows[:3]!
        assert b.commit(p, t_hole)
        t_after = b.issue('contract', 8)
        b.dispatch(p, t_after)
        assert b.commit(p, t_after)
        ev_hole = dict(b.c.execute("SELECT * FROM evidence WHERE reader=? AND edit=2", (t_after,)).fetchone())
        assert ev_hole['status'] == 'observed' and ev_hole['route'] != 'cond'
        assert json.loads(ev_hole['detail'])['invalidated'] == 'invalidated_late_hole'
        # Verify rebuilt gain matches independent cold reference.
        rows_db = [
            dict(
                ticket=x['id'], request=json.loads(x['request']),
                reply=json.loads(x['reply']), frozen=dict(theta=x['theta']),
            )
            for x in b.c.execute(
                'SELECT ticket.id,ticket.request,ticket.reply,frozen.theta FROM ticket '
                'JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.settled_version<=? ORDER BY ticket.rowid',
                (ev_hole['cut'],),
            )
        ]
        rows_ord = sorted(rows_db, key=T.num)
        c = b.c.execute('SELECT * FROM credit WHERE settle_version=2').fetchone()
        delta = np.array(json.loads(c['theta_after'])) - np.array(json.loads(c['theta_before']))
        factual, alt = (A.cold_reference(rows_ord, [(2, delta)], (flag,))[0] for flag in (0, 1))
        q_after = json.loads(b.c.execute('SELECT request FROM ticket WHERE id=?', (t_after,)).fetchone()[0])
        raw_after = bytes.fromhex(json.loads(b.c.execute('SELECT reply FROM ticket WHERE id=?', (t_after,)).fetchone()[0])['data'])
        expected_gain = T.loss(T.logit(alt, q_after), raw_after[0]) - T.loss(T.logit(factual, q_after), raw_after[0])
        assert abs(ev_hole['gain'] - expected_gain) < 3e-11
    finally:
        b.c.close()
        p.c.close()


def test_atomic_rollback_short_by_one_and_dense_parity(runtime, tmp_path):
    root, Body, U, _ = runtime
    P = U.P
    f_contract = root / 'research/v219_closure/FINAL_CONTRACT.zh.md'

    class FaultBirth(Body):
        def charge(self, kind, fee, detail):
            super().charge(kind, fee, detail)
            if kind == 'cond-birth':
                raise RuntimeError('injected_birth')

    # Rollback test (`t1`=zero, `t2`=edit 2, `t3`=cut 2 unexposed, `t4`=cut 3 cond-birth)
    bp = tmp_path / 'rb_body'
    b, p = Body(bp), P.Port(tmp_path / 'rb_port')
    b.init('cond_reuse', 'factored')
    p.register('contract', f_contract)
    try:
        for _ in range(3):
            t = b.issue('contract', 8)
            b.dispatch(p, t)
            assert b.commit(p, t)
        t4_rb = b.issue('contract', 8)
        b.dispatch(p, t4_rb)
        b.c.close()
        b = FaultBirth(bp)
        before = list(b.c.iterdump())
        with pytest.raises(RuntimeError, match='injected_birth'):
            b.commit(p, t4_rb)
        assert not b.c.in_transaction and list(b.c.iterdump()) == before
        b.c.close()
        b = Body(bp)
        assert b.commit(p, t4_rb) and b.cond_info(2) is not None
    finally:
        b.c.close()
        p.c.close()

    # Short-by-1 test on cond-maint & dense parity on the next receipt
    results = {}
    for idx, carrier in enumerate(('factored', 'dense')):
        b, p = Body(tmp_path / f'car_{carrier}_b'), P.Port(tmp_path / f'car_{carrier}_p')
        b.init('cond_duty', carrier)
        p.register('contract', f_contract)
        try:
            b.grant(2000)
            for _ in range(4):
                t = b.issue('contract', 8)
                b.dispatch(p, t)
                assert b.commit(p, t)
            assert b.cond_info(2) is not None
            # Drain wallet so remaining above duty_floor is exactly `scan + COND_MAINT + build_inc - 1`
            t4 = b.issue('contract', 8)
            b.dispatch(p, t4)
            req = json.loads(b.c.execute('SELECT request FROM ticket WHERE id=?', (t4,)).fetchone()[0])
            cut = req['version']
            scan = 1 + 2 * cut
            front = b.cond_info(2)['front']
            # `rows[front:cut]` has 0 new rows when front == cut? Wait: cut=3, front=2 -> 1 row * (2*8+1) = 17
            work_inc = sum(
                2 * len(bytes.fromhex(json.loads(r['reply'])['data'])) + 1
                for r in b.c.execute('SELECT reply FROM ticket WHERE rowid>? AND rowid<=?', (front, cut))
            )
            needed = scan + COND_MAINT + work_inc
            if idx == 0:
                excess = b.state()[0]['wallet'] - b.floor() - (needed - 1)
                b.c.execute('BEGIN IMMEDIATE')
                b.charge('test_drain', excess, {})
                b.c.commit()
                assert b.commit(p, t4)
                ev = dict(b.c.execute("SELECT * FROM evidence WHERE reader=? AND edit=2", (t4,)).fetchone())
                assert ev['status'] == 'cond-budget'
                # Now grant 200 units and test next ticket succeeding via `cond`!
                b.grant(200)
                t5 = b.issue('contract', 8)
                b.dispatch(p, t5)
                assert b.commit(p, t5)
                ev5 = dict(b.c.execute("SELECT * FROM evidence WHERE reader=? AND edit=2", (t5,)).fetchone())
                assert ev5['status'] == 'observed' and ev5['route'] == 'cond'
                results[carrier] = ev5
            else:
                excess = b.state()[0]['wallet'] - b.floor() - (needed - 1)
                b.c.execute('BEGIN IMMEDIATE')
                b.charge('test_drain', excess, {})
                b.c.commit()
                assert b.commit(p, t4)
                b.grant(200)
                t5 = b.issue('contract', 8)
                b.dispatch(p, t5)
                assert b.commit(p, t5)
                ev5 = dict(b.c.execute("SELECT * FROM evidence WHERE reader=? AND edit=2", (t5,)).fetchone())
                results[carrier] = ev5
        finally:
            b.c.close()
            p.c.close()
    assert results['factored']['route'] == results['dense']['route'] == 'cond'
    assert abs(results['factored']['gain'] - results['dense']['gain']) < 3e-10
