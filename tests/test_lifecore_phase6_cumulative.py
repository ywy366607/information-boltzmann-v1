"""Phase 6 Cumulative Contract & Counterexample Suite on ONE `UnifiedLifecoreBody`.

Proves ALL historical and new contracts hold simultaneously on the single canonical
`unified_body_type` factory:
1. `LC17` native replacement in `refine()` (`rank1` beta + `full` alpha/beta) and
   `recover_alpha()` (`alpha`) with `<= 1e-12` parity, real `slot.op` byte shrink,
   mid-stream lesion/rebirth, and zero discarded shadow computation;
2. `LC19` step-by-step replay `ComputeMeter` and rollback/crash-surviving
   `IrreversibleBurnJournal` reconciling back into `wallet` + `ledger` + `lease`;
3. `LC14` call-time `evidence_version` invalidation (`stale_policy_audit`) when
   recompilation is skipped/unfunded, plus multi-cell guard common-interval
   intersection (`intersect_guard_certificates`);
4. `LC16` action-compatible observation likelihood (`n_received = min(req, cap)`),
   zero zero-sum posteriors (`req=2, seen=2 -> [0,1]`), and clean separation of
   `eof` / `changed` / `unavailable` / `eof_truncated`;
5. Simultaneous cumulative pass on ONE `UnifiedLifecoreBody` of Phase 4 (`5/5`
   obligations, `wait=0`, 4-mask `Gamma_12`, `alt_state` org hits, `duty_plan`,
   `LC20` `consumes` DAG), Phase 5 (`LC16` `3->1->3` world shift + native `LC17`
   drop), and `LC22` full-byte causal prequential NLL with native `en_reader`/`zh_prose`.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.metered_material import N_BLOCK
from scripts.witness.lifecore_kernel.phase6_cumulative_study import (
    EN_CORPUS,
    ZH_CORPUS,
    reconcile_v6,
    run_phase4_exam,
    run_phase5_world_shift_native,
)
from scripts.witness.lifecore_kernel.strict_budget_partition import BudgetExhausted, ComputeMeter
from scripts.witness.lifecore_kernel.unified_body import (
    UNIFIED_BODY_MODEL,
    certify_gate_relation_v6,
    condition_interface_belief_v6,
    decode_rel_op,
    encode_rel_op,
    intersect_guard_certificates,
    relational_apply_q,
    relational_compile_packet_for_q,
    unified_body_type,
)
from scripts.witness.lifecore_kernel.unified_material import Organization, Stock


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root, _ = unpack(tmp_path_factory.mktemp('pinned_phase6'))
    before = list(sys.path)
    archive_root = (Path(__file__).resolve().parents[1] / 'lean' / '纯粹数学模型').resolve()
    stashed = {}
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, '__file__', None)
        if file and Path(file).resolve().is_relative_to(archive_root):
            stashed[name] = sys.modules.pop(name)
    try:
        yield root, *unified_body_type(root)
    finally:
        sys.path[:] = before
        for name, mod in list(sys.modules.items()):
            file = getattr(mod, '__file__', None)
            if file and Path(file).resolve().is_relative_to(root.resolve()):
                del sys.modules[name]
        sys.modules.update(stashed)


def test_closed_frontier_direct_jet_from_original_history(runtime):
    """LC07/17: test a no-macro append on actual V21.31 receipts.

    Kernel acceptance only. Do not enable this in refine until native slot,
    transaction, work accounting and cumulative replay equivalence pass.
    """
    import gzip
    import json
    from zipfile import ZipFile
    from scripts.witness.lifecore_kernel import unified_body as ub
    root, _, _, U, T_assembly = runtime
    T, P = T_assembly.T, U.P
    checked = 0
    with ZipFile(root/'inputs/MengLi-V21.31-causal-continuation-delta.zip') as archive:
        for name in sorted(archive.namelist()):
            if not (Path(name).name.startswith('sequential_') and name.endswith('_merged.json.gz')):
                continue
            rows = json.loads(gzip.decompress(archive.read(name)))['rows']
            rank = np.asarray(rows[0]['actual']['J']).shape[1]
            dirs = () if rank == 0 else (1,) if rank == 1 else (0,1)
            S = np.zeros(U.SHAPE)
            J = np.zeros((P.H, rank, P.D, P.D))
            known = []
            rules, b1 = {}, {}
            for row in rows:
                q, data = row['request'], T.data(row)
                assert known == list(range(1,T.num(row)))
                th = np.asarray(json.loads(row['frozen']['theta']))
                if not known and data:
                    raw, raw_b1, _ = ub.certify_gate_relation_v6(q['source'], q['prev'], data, th, P)
                    rules = {int(k): tuple(v) for k,v in raw.items()}
                    b1 = {int(k): tuple(v) for k,v in raw_b1.items()}
                for r0,r1 in (({},{}),(rules,b1)):
                    M, cp, _ = ub.relational_compile_packet_for_q(q['source'],q['prev'],data,th,dirs,r0,P,r1)
                    expect_S,expect_J,ap = ub.relational_apply_q(S,J,M)
                    s,j,prior = S.copy(),J.copy(),S.copy()
                    zero = np.zeros((P.H,0,P.D,P.D))
                    prev = q['prev']
                    work = 0
                    for val in data:
                        assert abs(float(P.loss(P.predict(s,q['source'],prev),val))
                                   -float(P.loss(P.predict(prior,q['source'],prev),val))) < 3e-11
                        atom = ub.relational_local_q(q['source'],prev,val,th,dirs,r0,P,r1)
                        s,j,n = ub.relational_apply_q(s,j,atom)
                        work += n
                        prior,_,_ = ub.relational_apply_q(prior,zero,(atom[0],atom[1],(),()))
                        prev = val
                    assert np.max(np.abs(s-expect_S),initial=0) < 3e-11
                    assert np.max(np.abs(j-expect_J),initial=0) < 3e-11
                    assert work <= cp+ap+len(data)
                S = np.asarray(row['actual']['S'])
                J = np.asarray(row['actual']['J']).reshape(P.H,rank,P.D,P.D)
                known.append(T.num(row))
                checked += 1
    assert checked == 96


def test_common_jet_atom_state_readout(runtime, monkeypatch):
    # Exercise the actual packet compiler, not a new dynamics or proxy loss.
    from scripts.witness.lifecore_kernel import unified_body as ub
    _, _, _, U, _ = runtime
    P = U.P
    th = np.array([0.1, -0.25])
    pkt = '书页abc'.encode('utf-8')
    rules_raw, b1_raw, _ = ub.certify_gate_relation_v6('contract', 65, pkt, th, P)
    rules = {int(k): tuple(v) for k, v in rules_raw.items()}
    b1 = {int(k): tuple(v) for k, v in b1_raw.items()}
    initial = np.random.default_rng(21).normal(size=U.SHAPE) * 0.01
    dummy = np.zeros((P.H, 0, P.D, P.D))
    original = ub.relational_local_q
    for dirs in ((0,), (1,), (0,1)):
        for r0, r1 in (({}, {}), (rules, b1)):
            state = initial.copy()
            expected = []
            prev = 65
            for val in pkt:
                expected.append(float(P.loss(P.predict(state,'contract',prev),val)))
                state = ub.relational_apply_q(state,dummy,original('contract',prev,val,th,(),{},P))[0]
                prev = val
            old_op, old_products, old_size = ub.relational_compile_packet_for_q('contract',65,pkt,th,dirs,r0,P,r1)
            calls, losses = [], []
            shared = initial.copy()
            def count(*args, **kwargs):
                calls.append(1)
                return original(*args, **kwargs)
            def observe(prev, val, loc):
                nonlocal shared
                losses.append(float(P.loss(P.predict(shared,'contract',prev),val)))
                shared = ub.relational_apply_q(shared,dummy,(loc[0],loc[1],(),()))[0]
            with monkeypatch.context() as m:
                m.setattr(ub,'relational_local_q',count)
                op, products, size = ub.relational_compile_packet_for_q(
                    'contract',65,pkt,th,dirs,r0,P,r1,observe_local=observe)
            assert len(calls) == len(pkt)
            assert losses == expected and np.array_equal(shared,state)
            assert ub.encode_rel_op(op) == ub.encode_rel_op(old_op)
            assert (products,size) == (old_products,old_size)


def test_lc17_native_refine_and_recover_alpha_exact_equivalence_and_product_drop(runtime):
    _root, Body, Port, U, _A = runtime
    P = U.P
    th = np.array([0.1, -0.25])
    pkt = b'lifecore'
    r0_s, r1_s, _ = certify_gate_relation_v6('contract', 65, pkt, th, P)
    r0 = {int(k): tuple(v) for k, v in r0_s.items()}
    r1 = {int(k): tuple(v) for k, v in r1_s.items()}
    assert r0 == {0: (1, -1, 0)}

    # Check exact parity vs `P.compile_packet` & `P.apply` across `rank1` `(1,)` and `full` `(0,1)`
    for Q, dirs in [(P.basis('rank1'), (1,)), (P.basis('full'), (0, 1))]:
        ref_t, _ = P.compile_packet('contract', 65, pkt, th, Q)
        S0, J0 = np.zeros(U.SHAPE), np.zeros((P.H, len(dirs), P.D, P.D))
        sr_ref, jr_ref = P.apply(S0, J0, ref_t)

        op_cold, p_cold, b_cold = relational_compile_packet_for_q('contract', 65, pkt, th, dirs, {}, P)
        op_cert, p_cert, b_cert = relational_compile_packet_for_q('contract', 65, pkt, th, dirs, r0, P, r1)
        sc, jc, ac_cold = relational_apply_q(S0, J0, op_cold)
        sr, jr, ac_cert = relational_apply_q(S0, J0, op_cert)
        rt = decode_rel_op(encode_rel_op(op_cert), len(dirs), P.H, P.D)
        sr2, jr2, _ = relational_apply_q(S0, J0, rt)

        assert max(
            float(np.max(np.abs(sc - sr_ref))),
            float(np.max(np.abs(jc - jr_ref))),
            float(np.max(np.abs(sr - sr_ref))),
            float(np.max(np.abs(jr - jr_ref))),
            float(np.max(np.abs(sr2 - sr_ref))),
            float(np.max(np.abs(jr2 - jr_ref))),
        ) <= 1e-12
        if dirs == (0, 1):
            assert (p_cold, p_cert) == (80, 56)
            assert (ac_cold, ac_cert) == (5, 4)
            assert b_cert < b_cold


def test_lc19_stepwise_meter_and_irreversible_burn_across_rollback_and_reopen(runtime, tmp_path):
    _root, Body, _Port, U, _A = runtime
    P = U.P

    # 1. Step-by-step replay meter halts BEFORE exceeding quota
    meter = ComputeMeter(quota=5, reserve_fallback=0)
    with pytest.raises(BudgetExhausted):
        relational_compile_packet_for_q(
            'contract', 65, b'lifecore', np.array([0.1, -0.2]), (0, 1), {}, P,
            meter=meter, per_row_units=1, per_byte_units=2,
        )
    assert meter.spent == 5

    # 2. Irreversible burn persists across unexpected DB transaction rollback AND reconciles on reopen!
    bp = tmp_path / 'burn_body'
    b = Body(bp)
    try:
        b.init('unified_full', 'factored', wallet=500)
        b.c.execute('BEGIN IMMEDIATE')
        with pytest.raises(RuntimeError):
            try:
                b.material.produce_metered_irreversible(
                    'rollback_work', 'plan-cert', 0, 0, 0,
                    wallet_now=500, tail_stock=Stock(0, 100),
                    max_escrow_cash=4, work_units_per_cash=8,
                    charge_fn=lambda k, f, d: b.charge(k, f, d),
                    emit_fn=lambda m: (m.spend(12, 'work'), (_ for _ in ()).throw(RuntimeError('boom'))),
                    detail=dict(tag='rollback'),
                )
            except BaseException:
                b.c.rollback()
                raise
        assert int(b.state()[0]['wallet']) == 500
        assert b.burn_journal.totals()['unreconciled_fee'] == 2
    finally:
        b.close()

    b2 = Body(bp)
    try:
        fin = reconcile_v6(b2, P, init_wallet=500)
        assert fin['wallet'] == 498 and fin['costs']['plan-cert'] == 2
        assert fin['burn']['unreconciled_fee'] == 0
    finally:
        b2.close()


def test_lc14_stale_certificate_rejected_and_multicell_guard_intersection(runtime, tmp_path):
    _root, Body, _Port, _U, _A = runtime
    b = Body(tmp_path / 'stale_body')
    try:
        b.init('unified_full', 'factored', wallet=400)
        b.c.execute('BEGIN IMMEDIATE')
        stale_cert = dict(
            context_tag='guard:0=0_1=0_2=0', evidence_version='ev:1:1',
            menu_sig='sig_1', lo=100, hi=900, action='skip', shape=['skip', []], need=16,
        )
        b.material.publish(Organization(
            'continuation', 'policy:stale_test', UNIFIED_BODY_MODEL,
            {
                'role': {'eq': 'edit_policy'}, 'source': {'eq': 'contract'},
                'prev_cls': {'eq': 'init'}, 'edit_dir': {'eq': 'd0_pos'},
                'belief': {'interval': [100, 900]},
            },
            0, 16, dict(role='edit_policy', action='skip', cert=stale_cert), 't0', 1,
        ))
        b.c.execute(
            "INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,"
            "value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,belief_permille,detail) "
            "VALUES('r1',1,1,2,1,'cold','observed',-0.1,-0.1,-0.1,'contract','init','d0_pos','contract','init',500,'{}')"
        )
        b.c.execute(
            "INSERT INTO ticket(id,source,request,pred,fee,status,reply,settled_version) "
            "VALUES('t_h','history','{\"id\":\"t_h\",\"source\":\"history\",\"prev\":-1,\"version\":1}',"
            "'[0.5]',10,'ok','{}',1)"
        )
        b.c.execute(
            "INSERT INTO ticket(id,source,request,pred,fee,status,reply,settled_version) "
            "VALUES('t_probe','contract','{\"id\":\"t_probe\",\"source\":\"contract\",\"prev\":-1,\"version\":2}',"
            "'[0.5]',10,'pending',NULL,NULL)"
        )
        b.c.commit()
        # Ev version (`ev:1:1`) != current (`ev:1:1` vs `ev:1:1`? Insert 2nd row to make `ev:2:2`)
        b.c.execute(
            "INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,"
            "value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,belief_permille,detail) "
            "VALUES('r2',2,1,2,1,'cold','observed',-0.1,-0.1,-0.1,'contract','init','d0_pos','history','init',500,'{}')"
        )
        assert b.admit_edit('t_probe', 1) is True
        assert int(b.c.execute('SELECT COUNT(*) FROM stale_policy_audit').fetchone()[0]) == 1
    finally:
        b.close()

    ok_ov, c_ov, _, _ = intersect_guard_certificates(
        ((0, 1), (1, 0)),
        {(1, 0, 0): dict(cert=dict(lo=250, hi=500, shape=['skip'], need=16)),
         (1, 0, 1): dict(cert=dict(lo=500, hi=750, shape=['skip'], need=16))},
        set(), set(), 500, 16, 'ev:x', dims=(2, 1, 2),
    )
    assert ok_ov and (c_ov['lo'], c_ov['hi']) == (500, 500)

    ok_dj, _, rsn_dj, _ = intersect_guard_certificates(
        ((0, 1), (1, 0)),
        {(1, 0, 0): dict(cert=dict(lo=200, hi=400, shape=['skip'], need=16)),
         (1, 0, 1): dict(cert=dict(lo=600, hi=800, shape=['skip'], need=16))},
        set(), set(), 300, 16, 'ev:x', dims=(2, 1, 2),
    )
    assert not ok_dj and rsn_dj == 'disjoint_or_out_of_range'


def test_lc16_action_compatible_observation_no_zero_posterior_and_eof_separation():
    p0 = np.array([0.4, 0.6])
    p22, t22 = condition_interface_belief_v6(p0, req_blocks=2, seen_bytes=16, status='ok')
    assert t22 == 'updated' and np.allclose(p22, [0.0, 1.0])

    p11, t11 = condition_interface_belief_v6(p0, req_blocks=1, seen_bytes=8, status='ok')
    assert t11 == 'uninformative' and np.allclose(p11, p0)

    p21, t21 = condition_interface_belief_v6(p0, req_blocks=2, seen_bytes=8, status='ok')
    assert t21 == 'updated' and np.allclose(p21, [1.0, 0.0])

    for st, trunc in [('eof', False), ('changed', False), ('unavailable', False), ('ok', True)]:
        p_nc, t_nc = condition_interface_belief_v6(p0, req_blocks=2, seen_bytes=0 if st != 'ok' else 8, status=st, eof_truncated=trunc)
        assert np.allclose(p_nc, p0) and t_nc.startswith('non_capacity_')

    with pytest.raises(ValueError):
        condition_interface_belief_v6(p0, req_blocks=2, seen_bytes=24, status='ok')


def test_single_unified_body_passes_phase4_and_phase5_and_lc22_fair_nll(runtime, tmp_path, monkeypatch):
    rt_four = (runtime[1], runtime[2], runtime[3], runtime[4])
    for sub in ('p4', 'p5_cut', 'p5_full', 'p5_les'):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    # Inspect actual publication on the existing life stream, not an invented
    # dependency graph. Evidence can descend from an alt_state without the
    # policy compiler consuming that state's currently resident payload.
    from scripts.witness.lifecore_kernel.unified_body import UnifiedArtifactMaterial
    original_publish = UnifiedArtifactMaterial.publish
    policy_publications = []
    def check_publication(material, org):
        if org.payload.get('role') == 'edit_policy':
            policy_publications.append(org.key)
            assert all(ref['role'] != 'alt_state' for ref in org.payload.get('consumes', []))
        return original_publish(material, org)
    with monkeypatch.context() as m:
        m.setattr(UnifiedArtifactMaterial, 'publish', check_publication)
        p4 = run_phase4_exam(rt_four, tmp_path / 'p4', 'sequential', 512, 'unified_full', 'factored')
    assert policy_publications, 'lineage check must exercise actual policy publication'
    assert p4['uses'] == '5/5' and p4['wait_grants'] == 0
    assert p4['org_hits'] > 0 and p4['nonadditive_joint'] > 0
    assert p4['lc20_consumes_links'] > 0 and p4['recover_alpha_products'] < 4875

    p5_cut = run_phase5_world_shift_native(rt_four, tmp_path / 'p5_cut', 'unified_cut', 320, policy='retain')
    p5_full = run_phase5_world_shift_native(rt_four, tmp_path / 'p5_full', 'unified_full', 320, policy='retain')
    p5_lesion = run_phase5_world_shift_native(rt_four, tmp_path / 'p5_les', 'unified_full', 320, policy='retain', lesion_round=10)
    assert p5_full['uses'] == '4/4' and p5_full['shift_b_adapt_rounds'] == 2 and p5_full['shift_c_recover_rounds'] == 3
    assert p5_full['refine_products'] < p5_cut['refine_products']
    assert p5_full['refine_slot_bytes'] < p5_cut['refine_slot_bytes']
    assert p5_lesion['lesion_event']['released'] >= 1 and p5_lesion['rebuilt_rule_after_lesion'] is True

    # Verify full-byte prequential logging on natural bilingual corpus with ZERO parity source remapping
    Body, Port, U, _A = rt_four
    P = U.P
    b, port = Body(tmp_path / 'biling_b'), Port(tmp_path / 'biling_p')
    try:
        b.init('unified_full', 'factored', wallet=P.CAP, policy='retain')
        port.register('en_reader', EN_CORPUS)
        port.register('zh_prose', ZH_CORPUS)
        for rnd in range(1, 13):
            b.grant(360)
            src = 'en_reader' if rnd % 2 == 1 else 'zh_prose'
            blk, _ = b.choose_read_blocks(src, int(b.state()[0]['wallet']), P.SAFE + 200)
            tk = b.issue(src, blk * N_BLOCK)
            b.dispatch(port, tk)
            assert b.commit(port, tk)
        fin = reconcile_v6(b, P)
        n_bytes = int(b.c.execute('SELECT COUNT(*) FROM byte_losses').fetchone()[0])
        assert n_bytes == sum(r['seen_bytes'] for r in b.c.execute('SELECT seen_bytes FROM interface_state'))
        ev_srcs = {r[0] for r in b.c.execute('SELECT DISTINCT reader_source FROM evidence')}
        assert ev_srcs.issubset({'en_reader', 'zh_prose'}) and fin['cost'] > 0
    finally:
        b.close()
        port.c.close()


@pytest.mark.parametrize('carrier', ['factored', 'dense'])
@pytest.mark.parametrize('schedule', ['sequential', 'reverse'])
@pytest.mark.parametrize('policy', ['checkpoint', 'retain'])
def test_certified_checkpoint_quote_single_read(runtime, tmp_path, carrier, schedule, policy, monkeypatch):
    """Native candidate: one bound seed, same quote and readout, no archive table."""
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root, Body, Port, U, _A = runtime
    P = U.P
    bp = tmp_path/'body'
    b, port = Body(bp), Port(tmp_path/'port')
    try:
        b.init('unified_full', carrier, wallet=P.CAP, policy=policy)
        sources = {
            'contract': root/'research/v219_closure/FINAL_CONTRACT.zh.md',
            'history': root/'research/v2128_live_economy/README.zh.md',
        }
        for source, path in sources.items():
            port.register(source, path)
        def issue(source):
            ticket = b.issue(source, 8)
            b.dispatch(port, ticket)
            return ticket
        def settle():
            b.grant(512)
            if schedule == 'reverse':
                for t in reversed([issue(s) for s in sources]):
                    assert b.commit(port, t)
            else:
                for s in sources:
                    assert b.commit(port, issue(s))
        def absent():
            assert not b.c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive'").fetchone()
        absent()
        for i in range(3):
            settle()
            front = b.state()[0]['version']
            uid = f'quote:{i}'
            assert b.submit(uid, 'contract') == 'pending'
            raw = cm.raw(b, U)
            for f in range(front+U.LEASE+3):
                for cut in (False, True):
                    want_start, want_origin = 0, None
                    if policy == 'checkpoint' and raw is not None and not cut and 0 <= f-raw['front'] <= U.LEASE:
                        want_start, want_origin = raw['front'], raw['origin']
                    work = 0 if policy == 'retain' else b.c.execute(
                        'SELECT COALESCE(SUM(2*events.n+1),0) FROM events JOIN ticket ON events.ticket=ticket.id WHERE ticket.rowid>? AND ticket.rowid<=?',
                        (want_start, f)).fetchone()[0]
                    assert b.plan_use(dict(front=f), cut) == (work, want_start, want_origin)
            calls = []
            original = b.archive_row
            def count(cut):
                calls.append(cut)
                return original(cut)
            with monkeypatch.context() as mp:
                mp.setattr(b, 'archive_row', count)
                result = b.fulfill(uid)
                assert result[0] == 'done' and calls == [front]
                assert b.fulfill(uid) == result and calls == [front]
            absent()
            b.close()
            b = Body(bp)
            absent()
        if policy == 'checkpoint':
            raw = cm.raw(b, U)
            assert raw is not None
            # Emulate the exact previous physical storage on this real DB,
            # then prove atomic migration retains the bytes and origin.
            b.c.execute('BEGIN IMMEDIATE')
            b.c.execute('CREATE TABLE archive(id INTEGER PRIMARY KEY CHECK(id=1),front INTEGER,S BLOB,J BLOB,digest TEXT,origin TEXT)')
            b.c.execute('INSERT INTO archive VALUES(1,?,?,?,?,?)',
                (raw['front'],raw['S'],raw['J'],raw['digest'],raw['origin']))
            b.material.release(cm.KIND,cm.KEY)
            b.c.commit()
            wallet = b.state()[0]['wallet']
            b.close()
            b = Body(bp)
            absent()
            restored = cm.raw(b,U)
            assert all(restored[k] == raw[k] for k in ('front','S','J','digest','origin'))
            assert b.state()[0]['wallet'] == wallet
            b.c.execute("UPDATE obligation SET version=0 WHERE id=?", (raw['origin'],))
            assert b.archive_row(raw['front']) is None
            b.c.execute("UPDATE obligation SET version=? WHERE id=?", (raw['front'],raw['origin']))
            assert b.archive_row(raw['front']) is not None
        else:
            assert cm.raw(b,U) is None
    finally:
        b.close()
        port.c.close()


def test_single_action_duty_tail_closed_form(runtime):
    """Exact old menu signature, tree, value, and protected stock, not a new policy."""
    from fractions import Fraction
    from itertools import product
    from scripts.witness.lifecore_kernel.generative_closure import (
        BELIEF_SCALE, pull_tree, solve_public_menu,
    )
    from scripts.witness.lifecore_kernel.metered_material import (
        certify_public_tree_metered,
    )
    from scripts.witness.v_gob.production import Step
    from scripts.witness.v_gob.requirements import Phase
    _, Body, _, U, _ = runtime
    P = U.P
    # An independent step-by-step recurrence, not the new closed form.
    def old_builder(args):
        work, max_work, rem, rounds, horizon, grant, cost, hold, _, sources = args
        terminal = min(P.CAP - P.SAFE, 2*horizon + U.READOUT + U.ARCHIVE + hold)
        current = P.SAFE + 2*(work+rem*max_work) + U.READOUT + U.ARCHIVE + max(1,rem)*P.EDIT
        def tail():
            x = terminal
            for _ in range(max(0, rounds)):
                need = Step('protect_duty',0,Phase(P.SAFE+x,x),0,lambda:None).pull(Stock(0,P.SAFE)).cash
                x = max(0, need + max(0,cost) - grant - P.SAFE)
            return {'protect_duty': [[
                'round' if rounds > 0 else 'fulfill', Fraction(1),
                Fraction(0 if rounds > 0 else 1), P.SAFE+x, x, None,
            ]]}
        def menu(b):
            return {'protect_duty': [
                [src, prob, Fraction(1), current, 0, tail]
                for src, prob in zip(sources, (Fraction(b,BELIEF_SCALE),Fraction(BELIEF_SCALE-b,BELIEF_SCALE)))
                if prob
            ]}
        return menu

    for rounds, grant, cost, b in product((0,1,2,16,32), (0,128,4096), (0,128,4096), (0,1,500,999,1000)):
        args = (34,17,2,rounds,612,grant,cost,38,False,('contract','history'))
        old = old_builder(args)
        new = Body._duty_menu_builder(None,*args)
        meter_old, meter_new = ComputeMeter(100), ComputeMeter(100)
        a = certify_public_tree_metered(old,('protect_duty',),b,P.SAFE,'same','same',meter=meter_old)
        z = certify_public_tree_metered(new,('protect_duty',),b,P.SAFE,'same','same',meter=meter_new)
        assert a == z
        assert meter_old.spent == meter_new.spent and meter_old.by_op == meter_new.by_op
        t0, v0 = solve_public_menu(old(b),('protect_duty',))
        t1, v1 = solve_public_menu(new(b),('protect_duty',))
        assert (t0,v0,pull_tree(t0,P.SAFE)) == (t1,v1,pull_tree(t1,P.SAFE))


@pytest.mark.parametrize('policy', ['checkpoint', 'retain'])
def test_direct_duty_pull_has_no_durable_plan(runtime, tmp_path, policy, monkeypatch):
    """Same factory and paid readout, exact reserve projection, no new plan organ."""
    import math
    from scripts.witness.lifecore_kernel.generative_closure import pull_tree, solve_public_menu
    from scripts.witness.lifecore_kernel import unified_body as ub
    root, Body, Port, U, _A = runtime
    P = U.P
    b, port = Body(tmp_path/'body'), Port(tmp_path/'port')
    try:
        b.init('unified_full', 'factored', wallet=P.CAP, policy=policy)
        for source, f in [('contract', 'research/v219_closure/FINAL_CONTRACT.zh.md'),
                          ('history', 'research/v2128_live_economy/README.zh.md')]:
            port.register(source, root/f)
        def settle():
            b.grant(P.CAP)
            for source in ('contract', 'history'):
                ticket = b.issue(source, 8)
                b.dispatch(port, ticket)
                assert b.commit(port, ticket)
        settle()
        assert b.submit('duty:seed', 'contract') == 'pending'
        req = b.c.execute("SELECT * FROM obligation WHERE id='duty:seed'").fetchone()
        work, _, _ = b.plan_use(req)
        assert b.resolve_duty_tail_stock_metered(None, req['front'], 500)[0].cash == P.SAFE + 2*work + U.READOUT + U.ARCHIVE
        assert b.fulfill('duty:seed')[0] == 'done'
        settle()
        front = b.state()[0]['version']
        work, start, _ = b.plan_use(dict(front=front))
        # 'cut' is a per-quote intervention, NOT an allowed UnifiedBody
        # initialization policy. Preserve the real interface and its boundary.
        cut_work, cut_start, cut_origin = b.plan_use(dict(front=front), cut=True)
        assert (cut_start, cut_origin) == (0, None)
        if policy == 'checkpoint':
            assert cut_work >= work
        else:
            assert cut_work == work == 0
        if policy == 'retain':
            expected = P.SAFE + U.READOUT
        else:
            assert (start > 0) == (policy == 'checkpoint')
            # This real sealed cut follows exactly two settlements since grant.
            # The current menu has rem_tickets=0, two observed sources.
            n = b.c.execute('SELECT MAX(n) FROM events').fetchone()[0]
            one = 2*n+1
            gap = front-start
            if start:
                horizon, future = start+U.LEASE+2, max(0,(U.LEASE-gap)//2)
            else:
                horizon = max(gap,U.LEASE//2)
                future = max(0,(horizon-gap)//2)
            g,c = b._observed_grant_and_ticket_cost(n)
            menu = b._duty_menu_builder(math.ceil(work/one)*one,one,0,future,horizon*one,
                g,2*c,2*P.reserve(n),False,('contract','history'))
            tree,_ = solve_public_menu(menu(500),('protect_duty',))
            expected = pull_tree(tree,P.SAFE)
        def forbidden(*a, **kw):
            raise AssertionError('deterministic reserve invoked a planner')
        before = b.c.total_changes
        wallet = b.state()[0]['wallet']
        burn_count = b.burn_journal.c.execute('SELECT COUNT(*) FROM compute_burn').fetchone()[0]
        with monkeypatch.context() as mp:
            mp.setattr(ub, 'certify_public_tree_metered', forbidden)
            mp.setattr(b, '_duty_menu_builder', forbidden)
            for allow in (False, True):
                for belief in (0,500,1000):
                    stock, info = b.resolve_duty_tail_stock_metered(None,front,belief,allow_charge=allow)
                    assert stock.cash == expected and not info['hit']
            # At the actual same entrance, a unit beyond the reserve is refused.
            assert b.enough(wallet-expected) if wallet >= expected else not b.enough(0)
            assert not b.enough(max(0,wallet-expected)+1)
        assert b.c.total_changes == before and b.state()[0]['wallet'] == wallet
        assert b.burn_journal.c.execute('SELECT COUNT(*) FROM compute_burn').fetchone()[0] == burn_count
        assert not b.continuations('duty_plan')
        # Legacy derived plans retire in the existing transaction. Other
        # organizations, paid readout and immutable history are not reinitialized.
        b.c.execute('BEGIN IMMEDIATE')
        legacy = Organization('continuation','duty:legacy',UNIFIED_BODY_MODEL,
            {'role':{'eq':'duty_plan'}},0,expected,dict(role='duty_plan'), 'old',front)
        b.material.publish(legacy)
        assert b.continuations('duty_plan')
        b._prune_uneconomical_continuations(front)
        assert not b.continuations('duty_plan')
        b.c.commit()
        assert b.state()[0]['wallet'] == wallet
        assert not b.c.execute("SELECT 1 FROM lease WHERE kind IN ('plan-cert','plan-replay')").fetchone()
    finally:
        b.close()
        port.c.close()


def test_direct_duty_pull_rejects_unsupported_cut_configuration(runtime, tmp_path):
    _, Body, _, _, _ = runtime
    b = Body(tmp_path/'body')
    try:
        with pytest.raises(ValueError, match='unsupported unified config'):
            b.init('unified_full', 'factored', policy='cut')
    finally:
        b.close()


def test_checkpoint_paid_generation_receipt_identity(tmp_path):
    """Receipt-level regression on the inherited lease schema; no new store."""
    import hashlib
    import json
    import sqlite3
    from types import SimpleNamespace
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    c=sqlite3.connect(tmp_path/'receipt.db')
    c.execute("CREATE TABLE lease(seq INTEGER PRIMARY KEY AUTOINCREMENT,version INTEGER,kind TEXT,fee INTEGER,detail TEXT)")
    c.execute("CREATE TABLE obligation(id TEXT, status TEXT, front INTEGER, version INTEGER)")
    U=SimpleNamespace(ARCHIVE=16,READOUT=4,SHAPE=(1,),JSHAPE=(1,),
                      sha=lambda b: hashlib.sha256(b).hexdigest())
    body=SimpleNamespace(c=c,matches=lambda front, s: front==7 and s==b'a'*8)
    x=dict(front=7,origin='regen:7',S=b'a'*8,J=b'b'*8)
    x['digest']=U.sha(x['S']+x['J'])
    def charge(kind,fee,detail):
        c.execute("INSERT INTO lease(version,kind,fee,detail) VALUES(7,?,?,?)",
                  (kind,fee,json.dumps(detail)))
    body.charge=charge
    generation=dict(id=x['origin'],front=7,work=3,start=2,origin='use:2')
    failed=cm._charge_receipt(body,'regen',6,dict(generation,burn_reconciled=True))
    paid=cm._charge_receipt(body,'regen',6,generation)
    pub=dict(id=x['origin'],front=7,product_digest=x['digest'],generation='regen',
             work=3,start=2,parent='use:2',generation_seq=paid)
    x['receipt_seq']=cm._charge_receipt(body,'archive',16,pub)
    c.commit()
    assert cm.authentic(body,x,U)
    # A historical failed attempt does not invalidate a later paid product.
    assert failed != paid
    assert not cm.authentic(body,dict(x,receipt_seq=failed),U)
    assert not cm.authentic(body,dict(x,receipt_seq=999),U)
    assert not cm.authentic(body,dict(x,J=b'c'*8),U)
    # Never accept reconciliation of a rolled back attempt as production.
    c.execute('UPDATE lease SET detail=? WHERE seq=?',
              (json.dumps(dict(pub,generation_seq=failed)),x['receipt_seq']))
    assert not cm.authentic(body,x,U)
    c.rollback()
    assert cm.authentic(body,x,U)
    # Legacy objects with a unique archive witness can still follow the
    # newly bound generation receipt (e.g. migration from old physical table).
    legacy=dict(x); legacy.pop('receipt_seq')
    assert cm.authentic(body,legacy,U)
    c.close()


def test_checkpoint_first_use_projection_matches_full_readout_fees():
    from fractions import Fraction as F
    from random import Random
    from scripts.witness.lifecore_kernel.checkpoint_material import first_use_projection
    rng=Random(1215)
    for _ in range(5000):
        lease=rng.randint(1,64); age=rng.choice([None,*range(lease+1)])
        cold=rng.randint(0,5000); work=cold if age is None else rng.randint(0,cold)
        archive=rng.randint(0,64); k=rng.randint(1,10)
        rows=[(rng.choice([None,*range(2*lease+2)]),rng.randint(0,8)) for _ in range(k)]
        if not sum(w for _,w in rows):
            rows[0]=(rows[0][0],1)
        suffix=[rng.randint(0,3000) for _ in rows]
        readout=rng.randint(0,100)
        meter=ComputeMeter(2*k)
        value=first_use_projection(rows,work,cold,age,lease,archive,meter)
        wait=F(0); produce=F(2*work+archive); total=sum(w for _,w in rows)
        for (d,w),z in zip(rows,suffix,strict=True):
            if not w or d is None:
                continue
            full=cold+z
            old_start=(cold-work) if age is not None and age+d<=lease else 0
            new_start=cold if d<=lease else 0
            wait+=F(w,total)*(2*(full-old_start)+readout)
            produce+=F(w,total)*(2*(full-new_start)+readout)
        assert value==wait-produce
        paid_meter=ComputeMeter(2*k)
        assert first_use_projection(rows,work,cold,age,lease,archive,paid_meter,recovery_paid=True)==wait-produce+2*work
        assert paid_meter.spent==meter.spent
        classes = {('miss' if d is None or d>lease else
                    'both' if age is not None and age+d<=lease else 'new')
                   for d,w in rows if w}
        assert meter.spent==k+len(classes)
        with pytest.raises(BudgetExhausted):
            first_use_projection(rows,work,cold,age,lease,archive,ComputeMeter(meter.spent-1))


def test_checkpoint_public_first_use_selects_skip_and_birth_on_same_body(runtime,tmp_path):
    from fractions import Fraction
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root, Body, Port, U, _A = runtime
    P=U.P
    b,port=Body(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        def contact():
            b.grant(P.CAP)
            ticket=b.issue('contract',8)
            b.dispatch(port,ticket)
            assert b.commit(port,ticket)
        contact()
        assert b.submit('first-use-parent','contract')=='pending'
        assert b.fulfill('first-use-parent')[0]=='done'
        parent=cm.raw(b,U)
        assert parent is not None
        contact()
        b.grant(P.CAP)
        front=int(b.state()[0]['version'])
        before=int(b.state()[0]['wallet'])
        status,info=b.regenerate_checkpoint(first_use=[(0,1)])
        assert status=='skip' and Fraction(info['first_use_net'])<0
        assert int(b.state()[0]['wallet'])==before-info['planning_fee']
        assert cm.raw(b,U)['receipt_seq']==parent['receipt_seq']
        assert int(b.state()[0]['version'])==front
        before=int(b.state()[0]['wallet'])
        status,info=b.regenerate_checkpoint(first_use=[(U.LEASE,1)])
        assert status=='done' and Fraction(info['first_use_net'])>0
        assert int(b.state()[0]['wallet'])==before-info['paid_now']
        child=cm.raw(b,U)
        assert child['front']==front and child['receipt_seq']!=parent['receipt_seq']
        assert b.archive_row(front)['receipt_seq']==child['receipt_seq']
        assert not b.c.execute("SELECT 1 FROM obligation WHERE id LIKE 'regen:%'").fetchone()
        before=int(b.state()[0]['wallet'])
        assert b.regenerate_checkpoint(first_use=[(U.LEASE,1)])[0]=='unchanged'
        assert int(b.state()[0]['wallet'])==before
        assert not b.burn_journal.unreconciled_rows()
    finally:
        b.close()
        port.c.close()


def test_observed_first_use_conditions_only_completed_external_gaps():
    from scripts.witness.lifecore_kernel.checkpoint_material import observed_first_use
    # Gaps 10, 5, 20; elapsed 5, residuals 5, 0, 15; last exceeds lease.
    meter=ComputeMeter(3)
    rows,meta=observed_first_use(45,(40,30,25,5),10,meter)
    assert rows==((0,1),(5,1),(None,1))
    assert meta==dict(support=3,completed_gaps=3,elapsed=5)
    assert meter.spent==3
    assert observed_first_use(50,(40,39,38),10,ComputeMeter(2))[0]==()
    assert observed_first_use(40,(40,40,35),10,ComputeMeter(2))[0]==((0,1),(5,1))
    assert observed_first_use(40,(),10,ComputeMeter(0))[1]['elapsed'] is None
    assert observed_first_use(40,(40,),10,ComputeMeter(0))[0]==()
    with pytest.raises(BudgetExhausted):
        observed_first_use(45,(40,30,25,5),10,ComputeMeter(2))
    with pytest.raises(ValueError):
        observed_first_use(40,(41,),10,ComputeMeter(0))
    with pytest.raises(ValueError):
        observed_first_use(40,(30,35),10,ComputeMeter(1))


def test_history_first_use_no_support_pays_quote_without_birth(runtime,tmp_path):
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root, Body, Port, U, _A = runtime
    P=U.P
    b,port=Body(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        def contact():
            b.grant(P.CAP)
            ticket=b.issue('contract',8)
            b.dispatch(port,ticket)
            assert b.commit(port,ticket)
        contact()
        assert b.submit('history-parent','contract')=='pending'
        assert b.fulfill('history-parent')[0]=='done'
        parent=cm.raw(b,U)
        contact()
        b.grant(P.CAP)
        wallet=int(b.state()[0]['wallet'])
        status,info=b.regenerate_checkpoint(first_use='history')
        assert status=='skip' and info['reason']=='no_completed_gap_support'
        assert info['first_use_net'] is None
        assert info['first_use_evidence']['support']==0
        import json
        receipt=b.c.execute("SELECT detail FROM lease WHERE kind='regen' ORDER BY seq DESC LIMIT 1").fetchone()
        assert json.loads(receipt[0])['first_use_evidence']==info['first_use_evidence']
        assert info['planning_fee']>0
        assert int(b.state()[0]['wallet'])==wallet-info['planning_fee']
        assert cm.raw(b,U)['receipt_seq']==parent['receipt_seq']
        assert not b.burn_journal.unreconciled_rows()
    finally:
        b.close()
        port.c.close()


def test_checkpoint_first_use_only_buys_relevant_cold_quote():
    from fractions import Fraction as F
    from scripts.witness.lifecore_kernel.checkpoint_material import first_use_projection
    calls=[]
    def cold():
        calls.append(1)
        return 1828
    # No positive coefficient of the unknown cold prefix.
    m=ComputeMeter(100)
    assert first_use_projection([(0,1),(2,1),(33,1),(None,1)],
                                638,cold,30,32,16,m)==-654
    assert not calls
    assert m.spent==6
    # With a cold binding even an in-lease use cannot repay publication.
    assert first_use_projection([(3,1)],638,cold,None,32,16,
                                ComputeMeter(2))==-16
    assert not calls
    # Only the old-expired/new-valid class can justify the cold quote.
    assert first_use_projection([(3,1),(32,1)],638,cold,30,32,16,
                                ComputeMeter(3))==2364
    assert calls==[1]
    with pytest.raises(BudgetExhausted):
        first_use_projection([(3,1),(32,1)],638,cold,30,32,16,ComputeMeter(2))
    assert calls==[1]


def test_checkpoint_cold_history_declines_without_demand_scan(runtime,tmp_path):
    import json
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root,Body,Port,U,_A=runtime
    P=U.P
    b,port=Body(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        t=b.issue('contract',8)
        b.dispatch(port,t)
        assert b.commit(port,t)
        b.grant(P.CAP)
        assert cm.raw(b,U) is None
        before=int(b.state()[0]['wallet'])
        status,info=b.regenerate_checkpoint(first_use='history')
        assert status=='skip' and info['reason']=='cold_seed_no_fee_gain'
        assert info['first_use_net'] is None
        assert info['planning_fee']==1
        assert int(b.state()[0]['wallet'])==before-1
        receipt=b.c.execute("SELECT detail FROM lease WHERE kind='regen' ORDER BY seq DESC LIMIT 1").fetchone()
        d=json.loads(receipt[0])
        assert d['by_op']=={'checkpoint_first_use_value':1}
        assert d['cold_quote_used'] is False
        assert cm.raw(b,U) is None
        assert not b.burn_journal.unreconciled_rows()
    finally:
        b.close()
        port.c.close()


def test_checkpoint_parent_product_is_actual_consumed_publication(runtime,tmp_path):
    import json
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root,Body,Port,U,_A=runtime
    P=U.P
    b,port=Body(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        def contact():
            b.grant(P.CAP)
            ticket=b.issue('contract',8)
            b.dispatch(port,ticket)
            assert b.commit(port,ticket)
        def publication(o):
            return json.loads(b.c.execute('SELECT detail FROM lease WHERE seq=?',
                                          (o['receipt_seq'],)).fetchone()[0])
        def verify(child,parent):
            d=publication(child)
            q=json.loads(b.c.execute('SELECT detail FROM lease WHERE seq=?',
                                     (d['generation_seq'],)).fetchone()[0])
            assert d['parent_product']==q['parent_product']==cm.parent_product(parent)
            assert cm.authentic(b,child,U)
            return d,q
        contact()
        assert b.submit('edge-parent','contract')=='pending'
        assert b.fulfill('edge-parent')[0]=='done'
        a=cm.raw(b,U)
        verify(a,None)
        contact()
        b.grant(P.CAP)
        assert b.regenerate_checkpoint()[0]=='done'
        child=cm.raw(b,U)
        d,q=verify(child,a)
        # Wrong actual parent receipt: even mutually consistent metadata
        # cannot name a different publication as this consumed product.
        bad=dict(d,parent_product=dict(d['parent_product'],receipt_seq=child['receipt_seq']))
        badq=dict(q,parent_product=bad['parent_product'])
        b.c.execute('BEGIN IMMEDIATE')
        b.c.execute('UPDATE lease SET detail=? WHERE seq=?',
                    (json.dumps(bad),child['receipt_seq']))
        b.c.execute('UPDATE lease SET detail=? WHERE seq=?',
                    (json.dumps(badq),d['generation_seq']))
        assert not cm.authentic(b,child,U)
        b.c.rollback()
        assert cm.authentic(b,child,U)
        b.close()
        b=Body(tmp_path/'body')
        verify(cm.raw(b,U),a)
        contact()
        assert b.submit('edge-descendant','contract')=='pending'
        assert b.fulfill('edge-descendant')[0]=='done'
        verify(cm.raw(b,U),child)
    finally:
        b.close()
        port.c.close()


def test_checkpoint_prefix_work_and_paid_failure_retry(runtime,tmp_path,monkeypatch):
    import json
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root,Body,Port,U,_A=runtime
    P=U.P
    b,port=Body(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        def contact():
            b.grant(P.CAP)
            t=b.issue('contract',8)
            b.dispatch(port,t)
            assert b.commit(port,t)
        contact()
        assert b.submit('prefix-parent','contract')=='pending'
        assert b.fulfill('prefix-parent')[0]=='done'
        a=cm.raw(b,U)
        assert a['prefix_work']==b.plan_use(dict(front=a['front']),cut=True)[0]
        contact()
        b.grant(P.CAP)
        front=int(b.state()[0]['version'])
        cold=b.plan_use(dict(front=front),cut=True)[0]
        original=cm.condense
        def fail(*args,**kwargs):
            raise RuntimeError('publication interrupted')
        with monkeypatch.context() as mp:
            mp.setattr(cm,'condense',fail)
            with pytest.raises(RuntimeError,match='publication interrupted'):
                b.regenerate_checkpoint()
        assert cm.raw(b,U)['receipt_seq']==a['receipt_seq']
        assert not b.burn_journal.unreconciled_rows()
        b.close()
        b=Body(tmp_path/'body')
        b.grant(P.CAP)
        original_plan=b.plan_use
        def no_cold(req,cut=False):
            assert not cut, 'already paid prefix must not be rescanned'
            return original_plan(req,cut=cut)
        with monkeypatch.context() as mp:
            mp.setattr(b,'plan_use',no_cold)
            status,info=b.regenerate_checkpoint(first_use=[(U.LEASE,1)])
        assert status=='done'
        child=cm.raw(b,U)
        assert child['prefix_work']==cold
        assert cm.authentic(b,child,U)
        d=json.loads(b.c.execute('SELECT detail FROM lease WHERE seq=?',
                                  (child['receipt_seq'],)).fetchone()[0])
        assert d['parent_product']['prefix_work']==a['prefix_work']
        assert d['prefix_work']==d['work']+a['prefix_work']
        assert b.c.execute("SELECT COUNT(*) FROM lease WHERE kind='regen' AND json_extract(detail,'$.id')=?",
                           (info['id'],)).fetchone()[0]>=2
        assert not b.burn_journal.unreconciled_rows()
    finally:
        b.close()
        port.c.close()


def test_paid_domain_shared_rows_preserve_exact_quotient(runtime):
    from scripts.witness.lifecore_kernel.unified_body import metered_domain_and_quotient
    _, _, _, U, A = runtime
    from itertools import product
    import json
    # Use native packet identity and native theta_for; version 4's edit
    # must not alter the proof atom at earlier issue versions.
    rows = [dict(ticket=f'body:{i+1}', request=dict(version=i, source='contract',prev=-1),
                 reply=dict(data='01'), frozen=dict(theta=json.dumps([0.2,-0.3])))
            for i in range(8)]
    for cut1, cut2 in ((0,4),(2,7),(0,0),(8,8)):
        for d1,d2 in product((0.1,3.0),repeat=2):
            chosen=[(cut1,np.array([d1,0.0])),(cut2,np.array([0.0,d2]))]
            budget=32+4*(16+2*len(rows))
            old=ComputeMeter(budget);new=ComputeMeter(budget)
            a=tuple(metered_domain_and_quotient(A,rows,chosen,old))
            b=tuple(metered_domain_and_quotient(A,rows,chosen,new,share_rows=True))
            assert a[2:]==b[2:]
            assert set(a[1])==set(b[1])
            for key,(word,theta) in a[1].items():
                assert b[1][key][0]==word
                np.testing.assert_array_equal(theta,b[1][key][1])
                assert a[0].wp({key})==b[0].wp({key})
            assert new.spent<=old.spent
            if cut1>0 or cut2>0:
                assert new.spent<old.spent
            with pytest.raises(BudgetExhausted):
                metered_domain_and_quotient(A,rows,chosen,ComputeMeter(new.spent-1),share_rows=True)


def test_overlapping_paid_checkpoint_preserves_old_inert_domain(runtime,tmp_path):
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    from scripts.witness.lifecore_kernel.paid_program import ROWS,row_data
    root,_,_,_,_=runtime
    B,Port,U,_A=unified_body_type(root,overlap_checkpoint_leases=True)
    b,port=B(tmp_path/'overlap'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=U.P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        for i in (1,2):
            b.grant(U.P.CAP)
            ticket=b.issue('contract',8)
            b.dispatch(port,ticket)
            assert b.commit(port,ticket)
            assert b.submit(f'overlap:{i}','contract')=='pending'
            assert b.fulfill(f'overlap:{i}')[0]=='done'
            if i==1:old=cm.raw(b,U)
        latest=cm.raw(b,U)
        assert latest['front']==2 and old['front']==1
        assert b.archive_row(2)['receipt_seq']==latest['receipt_seq']
        assert len(b.material.rows(cm.KIND))==2
        rows=[row_data(x) for x in b.c.execute(ROWS+'ticket.settled_version<=? ORDER BY ticket.rowid',(2,))]
        meter=ComputeMeter(3)
        seed=cm.older_inert_seed(b,2,1,0,rows,U,meter)
        assert seed['receipt_seq']==old['receipt_seq'] and cm.authentic(b,seed,U)
        assert meter.spent==3
        assert cm.older_inert_seed(b,2,0,0,rows,U,ComputeMeter(2)) is None
        assert cm.older_inert_seed(b,old['front']+U.LEASE+1,1,0,rows,U,ComputeMeter(3)) is None
        assert b.c.execute("SELECT COUNT(*) FROM lease WHERE kind='archive'").fetchone()[0]==2
        b.close()
        b=B(tmp_path/'overlap')
        assert cm.older_inert_seed(b,2,1,0,rows,U,ComputeMeter(3))['receipt_seq']==old['receipt_seq']
    finally:
        b.close()
        port.c.close()


def test_paid_first_use_shared_with_real_fulfillment(runtime,tmp_path):
    import json

    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root, Body, Port, U, _A = runtime
    P=U.P
    b,port=Body(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        port.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
        def contact():
            b.grant(P.CAP)
            ticket=b.issue('contract',8)
            b.dispatch(port,ticket)
            assert b.commit(port,ticket)
            b.grant(P.CAP)
        contact()
        assert b.submit('parent','contract')=='pending'
        status,reply=b.fulfill('parent',first_use='history')
        assert status=='done'
        parent=cm.raw(b,U)
        assert parent is not None
        assert parent['origin']=='parent'
        quote=b.c.execute(
            "SELECT detail FROM lease WHERE kind='regen' ORDER BY seq DESC LIMIT 1"
        ).fetchone()[0]
        assert json.loads(quote)['first_use_evidence']['completed_gaps']==0
        before=int(b.state()[0]['wallet'])
        assert b.fulfill('parent',first_use='history')==('done',reply)
        assert int(b.state()[0]['wallet'])==before
        assert cm.raw(b,U)['receipt_seq']==parent['receipt_seq']
        contact()
        assert b.submit('skip','contract')=='pending'
        before=int(b.state()[0]['wallet'])
        work,_,_=b.plan_use(dict(front=b.state()[0]['version']))
        status,reply=b.fulfill('skip',first_use=[(None,1)])
        assert status=='done'
        assert cm.raw(b,U)['receipt_seq']==parent['receipt_seq']
        fee,d=b.c.execute("SELECT fee,detail FROM lease WHERE kind='regen' ORDER BY seq DESC LIMIT 1").fetchone()
        assert json.loads(d)['recovery_paid'] is True
        assert int(b.state()[0]['wallet'])==before-2*work-U.READOUT-fee
        before=int(b.state()[0]['wallet'])
        assert b.fulfill('skip',first_use=[(None,1)])==('done',reply)
        assert int(b.state()[0]['wallet'])==before
        contact()
        assert b.submit('birth','contract')=='pending'
        before=int(b.state()[0]['wallet'])
        front=int(b.state()[0]['version'])
        work,_,_=b.plan_use(dict(front=front))
        assert b.fulfill('birth',first_use=[(0,1)])[0]=='done'
        fee,d=b.c.execute("SELECT fee,detail FROM lease WHERE kind='regen' ORDER BY seq DESC LIMIT 1").fetchone()
        assert int(b.state()[0]['wallet'])==before-2*work-U.READOUT-fee-U.ARCHIVE
        child=cm.raw(b,U)
        assert child['front']==front and child['receipt_seq']!=parent['receipt_seq']
        assert b.archive_row(front)['receipt_seq']==child['receipt_seq']
        assert not b.burn_journal.unreconciled_rows()
    finally:
        b.close()
        port.c.close()


def test_joint_checkpoint_continuation_settles_both_native_entries(runtime, tmp_path):
    import json

    from scripts.witness.lifecore_kernel import checkpoint_material as cm

    root, Body, Port, U, _ = runtime
    body, port = Body(tmp_path / 'body'), Port(tmp_path / 'port')
    body.init('unified_full', 'factored', wallet=U.P.CAP, policy='checkpoint')
    port.register('contract', root / 'research/v219_closure/FINAL_CONTRACT.zh.md')

    def contact():
        body.grant(U.P.CAP)
        ticket = body.issue('contract', 8)
        body.dispatch(port, ticket)
        assert body.commit(port, ticket)
        body.grant(U.P.CAP)

    def word(works, guards=(None, None, None)):
        return tuple(
            (target, cm.checkpoint_effect(route, work, U, guard=guard))
            for target, route, work, guard in zip(
                ('derivative', 'counterfactual', 'next-recovery'),
                ('use', 'post-build', 'regen'), works, guards, strict=True
            )
        )

    def offer(current, produced):
        front = body.state()[0]['version']
        seed = body.archive_row(front)
        return cm.CheckpointContinuation(
            front, seed['receipt_seq'] if seed else None, ((1, current, produced), (2, current, produced))
        )

    def paid_quote():
        fee, packed = body.c.execute(
            "SELECT fee,detail FROM lease WHERE kind='regen' "
            "AND json_extract(detail,'$.phase')='first_use_quote' ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        return fee, json.loads(packed)

    try:
        contact()
        assert body.submit('first', 'contract') == 'pending'
        # None of the three effects alone repays publication and proof.
        current, produced = word((12, 14, 18)), word((8, 7, 13))
        assert body.fulfill('first', first_use=offer(current, produced))[0] == 'done'
        seed = cm.raw(body, U)
        assert seed['origin'] == 'first'
        fee, quote = paid_quote()
        terms = quote['joint_continuation']
        assert terms['gross_joint_value'] == str(25 - U.ARCHIVE)
        assert terms['publish_need'] == U.SAFE + U.ARCHIVE + sum(s.phase.debit for _, s in produced)
        assert terms['keep_need'] == U.SAFE + sum(s.phase.debit for _, s in current)
        assert 0 < fee < int(terms['gross_joint_value'])
        assert quote['by_op']['checkpoint_joint_bind'] == 12
        assert 0 < terms['proved_effects'] < 12

        contact()
        cold_work = body.plan_use(dict(front=body.state()[0]['version']))[0]
        # A lower expected debit cannot license an unaffordable complete tail.
        unaffordable = word((8, 7, 13), (None, U.P.CAP + 1, None))
        expensive = word((40, 40, 40))
        status, info = body.regenerate_checkpoint(first_use=offer(expensive, unaffordable))
        assert status == 'skip' and info['reason'] == 'joint_tail_unfunded'
        assert not info['joint_continuation']['publish_funded']
        assert info['joint_continuation']['keep_funded']
        assert int(info['joint_continuation']['gross_joint_value']) > 0
        assert cm.raw(body, U)['receipt_seq'] == seed['receipt_seq']

        # Negative joint value remains negative, even with an affordable path.
        status, info = body.regenerate_checkpoint(first_use=offer(current, current))
        assert status == 'skip'
        assert info['joint_continuation']['gross_joint_value'] == str(-2 * cold_work - U.ARCHIVE)
        assert cm.raw(body, U)['receipt_seq'] == seed['receipt_seq']

        status, info = body.regenerate_checkpoint(first_use=offer(expensive, produced))
        assert status == 'done'
        child = cm.raw(body, U)
        assert child['origin'] == f"regen:{child['front']}"
        assert info['parent_product'] == cm.parent_product(seed)
        assert child['receipt_seq'] != seed['receipt_seq']

        contact()
        blocked = word((12, 14, 18), (None, U.P.CAP + 1, None))
        status, info = body.regenerate_checkpoint(first_use=offer(blocked, current))
        assert status == 'done' and info['reason'] == 'joint_tail_requires_publication'
        assert not info['joint_continuation']['keep_funded']
        assert info['joint_continuation']['publish_funded']
        assert not body.burn_journal.unreconciled_rows()
    finally:
        body.close()
        port.c.close()


def test_settled_checkpoint_word_requires_the_generation_to_publish(runtime, tmp_path):
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter

    root, Body, Port, U, _ = runtime
    body, port = Body(tmp_path / 'body'), Port(tmp_path / 'port')
    body.init('unified_full', 'factored', wallet=U.P.CAP, policy='checkpoint')
    port.register('contract', root / 'research/v219_closure/FINAL_CONTRACT.zh.md')

    def read():
        body.grant(U.P.CAP)
        ticket = body.issue('contract', 8)
        body.dispatch(port, ticket)
        assert body.commit(port, ticket)
        body.grant(U.P.CAP)

    try:
        read()
        assert body.submit('root', 'contract') == 'pending'
        assert body.fulfill('root')[0] == 'done'
        parent = cm.raw(body, U)['receipt_seq']
        read()
        assert body.submit('reader', 'contract') == 'pending'
        assert body.fulfill('reader', first_use=[(None, 1)])[0] == 'done'
        assert body.regenerate_checkpoint()[0] == 'done'
        child = cm.raw(body, U)['receipt_seq']

        partial = cm.settled_checkpoint_successors(body, parent, child, U, ComputeMeter(256), limit=1)
        assert not partial['complete']
        before_publication = cm.settled_checkpoint_successors(
            body, parent, child - 1, U, ComputeMeter(256), limit=64
        )
        assert before_publication['complete']
        assert [term['kind'] for term in before_publication['word']] == ['use']
        addressed=ComputeMeter(256)
        after_publication = cm.settled_checkpoint_successors(
            body, parent, child, U, addressed, limit=64
        )
        assert [term['kind'] for term in after_publication['word']] == ['use', 'regen']
        # Exact parent-addressed projection, not a paid full-interval
        # rescan. All relevant candidates, including the child archive,
        # were still checked before claiming completeness.
        assert after_publication['complete']
        assert addressed.by_op['checkpoint_consumer_receipts']<65
        assert after_publication['first_use'] == before_publication['first_use']
        assert after_publication['origin']['receipt_seq'] == parent

        body.close()
        body = Body(tmp_path / 'body')
        read()
        # The two settled consumers are repriced at a new cut. Even after
        # recovery, publication and proof, their combined savings suffice.
        seed = cm.raw(body, U)
        plan, meta = cm.settled_continuation(body, seed, 3, 17, U, ComputeMeter(256))
        assert (plan.front, plan.parent_receipt) == (3, child)
        assert meta['consumers'] == ['use', 'regen']
        expired, reason = cm.settled_continuation(body, seed, 2 + U.LEASE, 17 * U.LEASE, U, ComputeMeter(256))
        assert expired is None and reason['reason'] == 'outside_joint_lease'
        status, quote = body.regenerate_checkpoint(first_use='settled')
        assert status == 'done' and quote['settled_word'] == meta
        assert int(quote['first_use_net']) == 34 - U.ARCHIVE - quote['planning_fee']
        assert cm.raw(body, U)['origin'] == 'regen:3'
        read()
        assert body.submit('next', 'contract') == 'pending'
        assert body.fulfill('next', first_use='settled')[0] == 'done'
        assert cm.raw(body, U)['origin'] == 'next'
        reconcile_v6(body, U.P)
    finally:
        body.close()
        port.c.close()


@pytest.mark.parametrize('native',[False,True],ids=['original','with-receipt-choice'])
def test_multigeneration_checkpoint_economy_same_body_parent_lesion(runtime,tmp_path,native):
    """Full accounting for a repeated real workload; cut ONLY parent consumption.

    Fixed production and edit opportunities are a controlled intervention.
    The automatic arm separately tests the existing paid settled-word
    choice; neither its decision nor economic advantage is imposed.
    """
    import json
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root,Body,Port,U,_=runtime
    P=U.P
    results={}
    for arm in ('chain','cut_parent','automatic','retain_root'):
        class Exam(Body):
            renewal=True
            common_receipt_choice=native
            common_observation_formation=native
            block_parent=False
            def _bind_use(self,req,cut):
                return super()._bind_use(req,cut or self.block_parent)
            def admit_edit(self,t,eligible):
                # Identical edit opportunity in the paired material lesion.
                return True
        folder=tmp_path/arm
        folder.mkdir()
        b,port=Exam(folder/'body'),Port(folder/'port')
        try:
            b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
            path=folder/'bytes.bin'
            path.write_bytes(b'A repeated real obligation has a reusable generation path. '*100)
            port.register('contract',path)
            replies,products,edges,decisions=[],[],[],[]
            def contact():
                b.grant(P.CAP)
                t=b.issue('contract',8)
                b.dispatch(port,t)
                assert b.commit(port,t)
                b.grant(P.CAP)
            def obligation(uid,first_use=None):
                assert b.submit(uid,'contract')=='pending'
                status,reply=cm.fulfill(b,uid,0,None,False,U,first_use=first_use)
                assert status=='done'
                replies.append(reply)
                b.grant(P.CAP)
            contact()
            obligation('root')
            first=cm.raw(b,U)
            assert first is not None and cm.authentic(b,first,U)
            products.append(first['receipt_seq'])
            b.block_parent=arm=='cut_parent'
            for i in range(1,7):
                contact()
                old=cm.raw(b,U)
                # Real external readout, with optional publication declined.
                obligation('use:'+str(i),[(None,1)])
                assert cm.raw(b,U)['receipt_seq']==old['receipt_seq']
                # Explicit bootstrap of one actual producer/consumer
                # interval, then the existing native paid choice.
                if arm=='retain_root':
                    decisions.append(dict(status='no_regeneration',info={}))
                    continue
                forecast='settled' if arm=='automatic' and i>1 else None
                status,info=cm.regenerate(b,0,False,U,first_use=forecast)
                assert status in ('done','skip')
                decisions.append(dict(status=status,info=info))
                if status=='done':
                    child=cm.raw(b,U)
                    assert cm.authentic(b,child,U)
                    products.append(child['receipt_seq'])
                    pub=json.loads(b.c.execute('SELECT detail FROM lease WHERE seq=?',
                                               (child['receipt_seq'],)).fetchone()[0])
                    if arm=='cut_parent':
                        assert pub['parent_product'] is None
                    else:
                        assert pub['parent_product']==cm.parent_product(old)
                        word=cm.settled_checkpoint_successors(b,old['receipt_seq'],
                            child['receipt_seq'],U,ComputeMeter(4096),limit=512)
                        assert word['complete'] and any(x['kind']=='regen' for x in word['word'])
                        assert any(x['kind']=='use' for x in word['word'])
                        edges.append((old['receipt_seq'],child['receipt_seq']))
            final=reconcile_v6(b,P)
            factual=[tuple(r) for r in b.c.execute(
                'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY source,byte_offset')]
            results[arm]=dict(cost=final['cost'],costs=final['costs'],replies=replies,
                factual=factual,products=products,edges=edges,decisions=decisions,
                fulfilled=b.c.execute("SELECT COUNT(*) FROM obligation WHERE status='done'").fetchone()[0])
        finally:
            b.close()
            port.c.close()
    chain,cut,auto,retain=(results[k] for k in ('chain','cut_parent','automatic','retain_root'))
    assert len(chain['edges'])==6 and len(cut['edges'])==0
    assert len(chain['products'])==len(cut['products'])==7 and len(retain['products'])==1
    assert chain['fulfilled']==cut['fulfilled']==auto['fulfilled']==retain['fulfilled']==7
    for a in (cut,auto,retain):
        assert [x[:3] for x in a['factual']]==[x[:3] for x in chain['factual']]
        assert np.allclose([x[3] for x in a['factual']],[x[3] for x in chain['factual']],atol=1e-10,rtol=1e-10)
        for x,y in zip(a['replies'],chain['replies'],strict=True):
            assert (x['source'],x['prev'],x['version'])==(y['source'],y['prev'],y['version'])
            assert np.allclose(x['prob'],y['prob'],atol=1e-12,rtol=1e-12)
            assert np.allclose(x['dlogit'],y['dlogit'],atol=1e-12,rtol=1e-12)
    assert chain['cost']<cut['cost']
    assert auto['cost']<retain['cost']
    independent=[d['info']['native_menu']['independent_word'] for d in auto['decisions']
                 if d['info'].get('native_menu',{}).get('independent_word')]
    assert independent
    assert all(x['independent_readouts']==2 and x['forecast_regenerations']==0 for x in independent)
    print('multigeneration_checkpoint_economy',json.dumps({
        k:dict(cost=v['cost'],costs=v['costs'],fulfilled=v['fulfilled'],
               bytes=len(v['factual']),generations=len(v['products']),edges=len(v['edges']),
               decisions=[d['status'] for d in v['decisions']],
               independent_quotes=sum(bool(d['info'].get('native_menu',{}).get('independent_word')) for d in v['decisions']))
        for k,v in results.items()},sort_keys=True))


def test_multigeneration_checkpoint_without_independent_demand_stops(runtime,tmp_path):
    """A world that only changes bytes, without a further readout/verification.

    Controlled explicit first two publications provide the temptation of
    a real self-only cycle. The automatic choice must not infer demand from it.
    """
    from scripts.witness.lifecore_kernel import checkpoint_material as cm
    root,Body,Port,U,_=runtime
    P=U.P
    class Exam(Body):
        renewal=True
        def _select_verification_target(self,*args,**kwargs):
            return None,{}
    b,port=Exam(tmp_path/'body'),Port(tmp_path/'port')
    try:
        b.init('unified_full','factored',wallet=P.CAP,policy='checkpoint')
        path=tmp_path/'bytes.bin'
        path.write_bytes(b'abcdefgh'*500)
        port.register('contract',path)
        def contact():
            b.grant(P.CAP)
            t=b.issue('contract',8)
            b.dispatch(port,t)
            assert b.commit(port,t)
            b.grant(P.CAP)
        contact()
        assert b.submit('root','contract')=='pending'
        assert cm.fulfill(b,'root',0,None,False,U)[0]=='done'
        for _ in range(2):
            contact()
            assert cm.regenerate(b,0,False,U)[0]=='done'
        old=cm.raw(b,U)
        contact()
        before=reconcile_v6(b,P)
        status,quote=b.regenerate_checkpoint()
        assert status=='skip' and quote['reason']=='no_independent_consumer'
        assert cm.raw(b,U)['receipt_seq']==old['receipt_seq']
        after=reconcile_v6(b,P)
        assert after['cost']-before['cost']==quote['planning_fee']>0
        assert b.c.execute("SELECT COUNT(*) FROM obligation WHERE status='done'").fetchone()[0]==1
        print('self_only_regeneration_world',dict(decision=status,reason=quote['reason'],
              paid_comparison=quote['planning_fee'],cost=after['cost']))
    finally:
        b.close()
        port.c.close()
