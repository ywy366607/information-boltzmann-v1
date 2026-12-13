"""Contract tests for V21.35 Material closure, genuine first_common, and real-wallet billing."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.continuation import first_common
from scripts.witness.lifecore_kernel.unified_material import (
    COND_BIRTH,
    MODEL_TAG,
    Material,
    Organization,
    body_type,
    digest,
    prefix_digest,
)
from scripts.witness.lifecore_kernel.v2135_confluence_audit import verify_manifest
from scripts.witness.lifecore_kernel.wallet_partition_study import LEASE_STEPS, WalletPartition
from scripts.witness.v_gob.condition_study import REPORT, SOURCE, archive, build, load, module
from scripts.witness.v_gob.production import Step
from scripts.witness.v_gob.requirements import Phase, Stock


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root, _ = unpack(tmp_path_factory.mktemp('pinned_material'))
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


def test_v2135_manifest_and_material_lifecycle():
    rec = verify_manifest()
    assert len(rec) == 5

    conn = sqlite3.connect(':memory:', isolation_level=None)
    conn.row_factory = sqlite3.Row
    mat = Material(conn)
    step = Step('cert', 1, Phase(10, 4), 0, lambda: 'built')
    assert mat.produce(step, Stock(1, 9), Stock(0, 6)) == (False, None)
    assert mat.produce(step, Stock(1, 10), Stock(0, 6)) == (True, 'built')

    org = Organization(
        'rule', 'r1', MODEL_TAG,
        {'source': {'eq': 'history'}, 'prev_cls': {'in': ['init', 'utf8']}},
        0, 50, {'rule': {1: 'a'}}, 't1', 1,
    )
    conn.execute('BEGIN IMMEDIATE')
    mat.publish(org)
    conn.commit()
    assert mat.find('rule', MODEL_TAG, {'source': 'history', 'prev_cls': 'utf8'}, Stock(0, 50))[0][1] is True
    assert mat.find('rule', MODEL_TAG, {'source': 'contract', 'prev_cls': 'utf8'}, Stock(0, 50)) == []
    with pytest.raises(RuntimeError):
        mat.release('rule', 'r1')
    conn.execute('BEGIN IMMEDIATE')
    mat.release('rule', 'r1')
    conn.commit()
    assert mat.rows('rule') == []
    conn.close()


def test_genuine_first_common_rejects_guard_prefix_and_duty_shortage(runtime, tmp_path):
    root, Body, U, _ = runtime
    P = U.P
    f_contract = root / 'research/v219_closure/FINAL_CONTRACT.zh.md'
    b, p = Body(tmp_path / 'mat_body'), P.Port(tmp_path / 'mat_port')
    b.init('cond_policy', 'factored')
    p.register('contract', f_contract)
    try:
        b.grant(2000)
        for _ in range(4):
            t = b.issue('contract', 8)
            b.dispatch(p, t)
            assert b.commit(p, t)
        orgs = b.material.rows('counterfactual')
        assert len(orgs) == 1
        org = orgs[0]
        # Guard mismatch check: falsifying mask 1->0 leaves only {base} in D_org so `first_common` rejects `org`.
        support = frozenset({(0,), (1,)})
        bad_guards = [[[[0, 0]], org.payload['recipes_meta']['base']]]
        d_bad = b._mask_supported_by_guards(support, bad_guards, org.payload['recipes_meta'], [], 2, np.zeros(2))
        assert d_bad == frozenset({(0,)})
        verdict = first_common(support, lambda u, w, _op: u - w, [(('org', org), d_bad), (('cold', 0), support)])
        assert verdict.accepted and verdict.program == ('cold', 0)
        assert verdict.rejected == ((('org', org), frozenset({(1,)})),)

        # Corrupt S_alt digest forces invalidation & fallback rebuild cleanly.
        bad_payload = dict(org.payload, S_digest='0' * 64)
        tampered = Organization(
            org.kind, org.key, org.model, org.domain, org.rights, org.cash,
            bad_payload, org.origin, org.last,
        )
        b.c.execute('BEGIN IMMEDIATE')
        b.material.publish(tampered)
        b.c.commit()
        t5 = b.issue('contract', 8)
        b.dispatch(p, t5)
        assert b.commit(p, t5)
        ev = dict(b.c.execute('SELECT * FROM evidence WHERE reader=?', (t5,)).fetchone())
        assert ev['status'] == 'observed' and ev['route'] != 'org'
        assert json.loads(ev['detail'])['invalidated'] == 'invalidated_prefix_or_digest'
    finally:
        b.c.close()
        p.c.close()


def test_unified_material_changes_revision_and_atomic_rollback(runtime, tmp_path):
    root, Body, U, _ = runtime
    P = U.P
    f_contract = root / 'research/v219_closure/FINAL_CONTRACT.zh.md'
    f_history = root / 'research/v2128_live_economy/README.zh.md'

    # Atomic rollback test on `cond-birth`
    class FaultBirth(Body):
        def charge(self, kind, fee, detail):
            super().charge(kind, fee, detail)
            if kind == 'cond-birth':
                raise RuntimeError('injected_mat_birth')

    bp = tmp_path / 'rb_mat'
    b, p = Body(bp), P.Port(tmp_path / 'rb_port')
    b.init('cond_policy', 'factored')
    p.register('contract', f_contract)
    p.register('history', f_history)
    try:
        b.grant(2000)
        for _ in range(3):
            t = b.issue('contract', 8)
            b.dispatch(p, t)
            assert b.commit(p, t)
        t4 = b.issue('contract', 8)
        b.dispatch(p, t4)
        b.c.close()
        b = FaultBirth(bp)
        before = list(b.c.iterdump())
        with pytest.raises(RuntimeError, match='injected_mat_birth'):
            b.commit(p, t4)
        assert not b.c.in_transaction and list(b.c.iterdump()) == before
        b.c.close()
        b = Body(bp)
        assert b.commit(p, t4) and len(b.material.rows('counterfactual')) == 1

        # Verify `admit_edit` responds dynamically to published `revision_scope` organizations.
        t_h = b.issue('history', 8)
        b.dispatch(p, t_h)
        assert b.admit_edit(t_h, 1) is True
        scope = Organization(
            'revision_scope', 'refute:history:init', MODEL_TAG,
            {'model': {'eq': MODEL_TAG}, 'source': {'eq': 'history'}, 'prev_cls': {'in': ['init', 'ascii', 'utf8']}},
            0, 0, {'guard': [[0, 1]], 'cnt': 3, 'gsum': -0.05}, t4, 4,
        )
        b.c.execute('BEGIN IMMEDIATE')
        b.material.publish(scope)
        b.c.commit()
        assert b.admit_edit(t_h, 1) is False
        assert b.admit_edit(t_h, 2 * P.LAG) is True  # exploration probe allowed
        assert b.commit(p, t_h)
    finally:
        b.c.close()
        p.c.close()


def test_wallet_partition_bills_real_sites_wallet_safely():
    cases = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    case = next(c for c in cases if c['world'] == 'uniform' and c['seed'] >= 27208)
    with archive(module) as m:
        C = m.C
        prior = load(old[case['world']])
        rows = C.run(C.Planner(case['world'], 'cold'), case['world'], 'cold', case['seed'])['rows']
        b0 = build(C, case, 'frozen')
        free = WalletPartition(
            b0.uses, list(b0.live), b0.losses, b0.issue,
            mode='frozen', bank={}, billing_mode='free_oracle_ref',
            lease_steps=LEASE_STEPS, use_starts=False, learn_tails=True,
        )
        free.share(prior[0], ({}, {}, {}))
        f_free = free.p.play(rows, makers=free)

        b1 = build(C, case, 'frozen')
        paid = WalletPartition(
            b1.uses, list(b1.live), b1.losses, b1.issue,
            mode='frozen', bank={}, billing_mode='org_paid_adaptive',
            lease_steps=LEASE_STEPS, use_starts=False, learn_tails=True,
        )
        paid.share(prior[0], ({}, {}, {}))
        f_paid = paid.p.play(rows, makers=paid)
        assert paid.stats['wallet_total_org_fee'] > 0
        assert all(step['wallet'] >= C.RES for step in f_paid['trace'])
        assert f_paid['stats']['cost'] >= f_free['stats']['cost']
        C.Planner.solve.cache_clear()
