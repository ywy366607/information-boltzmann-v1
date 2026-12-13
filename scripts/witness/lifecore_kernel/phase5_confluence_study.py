"""Phase 5 Comprehensive Confluence Study (`LC14 / LC15 / LC16 / LC17 / LC19 / LC20 / LC22`).

Evaluates without modifying any frozen Phase 1-4 scripts or reports:
- Section A (`LC19 / LC14 / LC15`): Pre-execution `ComputeMeter` inside `Material.produce`,
  `Q_old(b) = -1` vs `Q_new(b) = 3b - 2` value-shift merge rejection & endpoint
  revalidation, and true compute inheritance (matrix products & clash hot-start).
- Section B (`LC16`): Variable read granularity (`blocks in {1, 2, 3}`), changing short-read
  interface (`cap: 3 -> 1 -> 3`), public hazard belief transport & real world-shift recovery.
- Section C (`LC17 + LC20`): Symbolic polynomial certification (`sympy`), actual matrix
  product reduction (`compose 10->7`, `apply 5->4`), byte reduction, and mid-stream lesion/rebirth.
- Section D (`LC22`): Continuous non-resetting bilingual UTF-8 byte-stream vertical slice
  (`early_reader.bin` + Chinese `validation.bin`) with real obligations, interface shift,
  prequential NLL, physical runtime, and peak memory reporting.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import tracemalloc

import numpy as np

from .assembly_audit import TIP, unpack
from .metered_material import (
    N_BLOCK,
    REL_MODEL,
    BudgetExhausted,
    ComputeMeter,
    MeteredMaterial,
    certify_gate_relation_metered,
    certify_public_tree_metered,
    certify_symbolic_identity,
    discover_metered_with_clash_hotstart,
    merge_value_safe_region,
    metered_body_type,
    relational_apply,
    relational_compile_packet,
    revalidate_region_under_new_value,
)
from .unified_material import Stock


ROOT = Path(__file__).resolve().parents[3]
EN_CORPUS = ROOT / 'data/cgb_early_english_reader_20261204/early_reader.bin'
ZH_CORPUS = ROOT / 'data/cgb_chinese_gentle_prose_20261126/validation.bin'

V5_LEASE_KEYS = (
    'iface-plan', 'plan-cert', 'rel-cert', 'cond-compile',
    'post-scan', 'post-build', 'use', 'archive',
)


def reconcile_v5(b, P):
    balance = low = P.CAP
    costs, held = Counter(), {}
    grants = 0
    for row in b.c.execute('SELECT * FROM ledger ORDER BY seq'):
        k, t, d = row['kind'], row['ticket'], row['delta']
        balance += d
        low = min(low, balance)
        if k == 'reserve':
            assert t not in held
            held[t] = -d
            costs['interaction'] -= d
        elif k == 'refund':
            assert 0 <= d <= held.pop(t)
            costs['interaction'] -= d
        elif k == 'grant':
            grants += d
        else:
            costs[k] -= d
        assert balance >= P.SAFE and balance + sum(held.values()) <= P.CAP
    assert not held and P.CAP + grants - sum(costs.values()) == balance == b.state()[0]['wallet']
    for key in V5_LEASE_KEYS:
        assert costs[key] == b.c.execute(
            'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?', (key,)
        ).fetchone()[0], key
    return dict(cost=sum(costs.values()), costs=dict(costs), wallet=int(balance), minimum=int(low), grants=int(grants))


def run_section_a_contracts(runtime):
    """Verify `LC19` pre-execution metering, `LC14` value-shift safety, and `LC15/17` true savings."""
    Body, _Port, U, _A = runtime
    P = U.P

    # 1. Pre-execution ComputeMeter inside Material.produce (zero free compute & non-vanishing partial billing).
    import sqlite3
    conn = sqlite3.connect(':memory:', isolation_level=None)
    conn.row_factory = sqlite3.Row
    mat = MeteredMaterial(conn)
    charges = []
    emit_calls = [0]

    def _charge(kind, fee, detail):
        charges.append((kind, fee, detail))

    def _emit_zero_should_never_run(meter):
        emit_calls[0] += 1
        meter.spend(1, 'should_not_execute')
        return 'bad'

    ok0, res0, m0, fee0 = mat.produce_metered(
        'zero_escrow', 'plan-cert', 0, 0, 0,
        wallet_now=100, tail_stock=Stock(0, 100),
        max_escrow_cash=4, work_units_per_cash=8,
        charge_fn=_charge, emit_fn=_emit_zero_should_never_run,
    )
    assert (ok0, res0, fee0, emit_calls[0], len(charges)) == (False, None, 0, 0, 0)

    def _emit_abort_partial(meter):
        meter.spend(5, 'partial_work')
        meter.spend(10, 'exceeds_1cash_quota')  # raises BudgetExhausted at 8u limit!
        return 'unreachable'

    ok1, res1, m1, fee1 = mat.produce_metered(
        'abort_partial', 'plan-cert', 0, 0, 0,
        wallet_now=101, tail_stock=Stock(0, 100),
        max_escrow_cash=1, work_units_per_cash=8,
        charge_fn=_charge, emit_fn=_emit_abort_partial,
    )
    assert ok1 is False and res1 is None
    assert m1.spent == 5 and fee1 == 1 and len(charges) == 1 and charges[0][1] == 1
    conn.close()

    # 2. LC14 Value-Function Shift Counterexample: `Q_old(b) = -1` vs `Q_new(b) = 3b - 2`.
    def menu_q_old(b: int):
        pc, ph = Fraction(b, 1000), Fraction(1000 - b, 1000)
        app, skp = [], []
        for s, w in (('contract', pc), ('history', ph)):
            if w > 0:
                app.append([s, w, Fraction(-1), P.SAFE + P.EDIT, P.EDIT, None])
                skp.append([s, w, Fraction(0), P.SAFE, 0, None])
        return {'apply': app, 'skip': skp}

    def menu_q_new(b: int):
        pc, ph = Fraction(b, 1000), Fraction(1000 - b, 1000)
        app, skp = [], []
        for s, w, rew in (('contract', pc, Fraction(1)), ('history', ph, Fraction(-2))):
            if w > 0:
                app.append([s, w, rew, P.SAFE + P.EDIT, P.EDIT, None])
                skp.append([s, w, Fraction(0), P.SAFE, 0, None])
        return {'apply': app, 'skip': skp}

    m_cert_old = ComputeMeter(200)
    c_old_lo = certify_public_tree_metered(menu_q_old, ('apply', 'skip'), 250, P.SAFE, 'ev:1', 'guard:h', meter=m_cert_old, extra_anchor=False)
    c_old_hi = certify_public_tree_metered(menu_q_old, ('apply', 'skip'), 750, P.SAFE, 'ev:1', 'guard:h', meter=m_cert_old, extra_anchor=False)
    c_old_wide, did_old_merge = merge_value_safe_region(c_old_hi, c_old_lo)
    assert did_old_merge and (c_old_wide['lo'], c_old_wide['hi']) == (250, 750)

    c_new_at_250 = certify_public_tree_metered(menu_q_new, ('apply', 'skip'), 250, P.SAFE, 'ev:2', 'guard:h', meter=m_cert_old, extra_anchor=False)
    assert c_new_at_250['action'] == 'skip' and c_new_at_250['shape'] == c_old_wide['shape']
    # Must REJECT direct merge across changed `menu_sig` / `evidence_version`!
    _, did_bad_merge = merge_value_safe_region(c_new_at_250, c_old_wide)
    assert not did_bad_merge
    ok_reval, _, refuted_pts = revalidate_region_under_new_value(c_old_wide, menu_q_new, ('apply', 'skip'), P.SAFE, 'ev:2')
    assert not ok_reval and refuted_pts == [750]

    # 3. True compute inheritance (`LC17` product reduction + `LC15` clash hot-start).
    theta0 = np.array([0.1, -0.25])
    pkt = b'lifecore'
    m_rel = ComputeMeter(500)
    rules_str, rel_info = certify_gate_relation_metered('contract', 65, pkt, theta0, P, meter=m_rel)
    rules = {int(k): tuple(v) for k, v in rules_str.items()}
    assert rules == {0: (1, -1, 0)}
    assert certify_symbolic_identity(0, 0, (1, -1, 0)) is True
    assert certify_symbolic_identity(0, 1, (1, -1, 0)) is False
    assert certify_symbolic_identity(1, 0, (1, -1, 0)) is False

    op_cold, prod_cold, bytes_cold = relational_compile_packet('contract', 65, pkt, theta0, {}, P)
    op_cert, prod_cert, bytes_cert = relational_compile_packet('contract', 65, pkt, theta0, rules, P)
    S_zero = np.zeros(U.SHAPE)
    J_zero = np.zeros((P.H, 2, P.D, P.D))
    s_c, j_c, app_cold = relational_apply(S_zero, J_zero, op_cold)
    s_r, j_r, app_cert = relational_apply(S_zero, J_zero, op_cert)
    np.testing.assert_allclose(s_c, s_r, atol=1e-13, rtol=0)
    np.testing.assert_allclose(j_c, j_r, atol=1e-13, rtol=0)
    assert prod_cold == 80 and prod_cert == 56  # exact 10 -> 7 per byte across 8 bytes
    assert app_cold == 5 and app_cert == 4

    ref_cells = {(1, 0, 0)}
    adm_cells = {(0, 2, 0)}
    unk_cells = {(s, pc, d) for s in (0, 1) for pc in (0, 1, 2) for d in (0, 1)} - ref_cells - adm_cells
    m_cold_d = ComputeMeter(100)
    g_cold, clashes = discover_metered_with_clash_hotstart(ref_cells, adm_cells, unk_cells, m_cold_d)
    m_warm_d = ComputeMeter(100)
    g_warm, _ = discover_metered_with_clash_hotstart(ref_cells, adm_cells, unk_cells, m_warm_d, prior_clashes=clashes)
    assert g_cold == g_warm and m_warm_d.spent < m_cold_d.spent

    return dict(
        preexecution_zero_escrow=dict(emit_calls=emit_calls[0], spent=m0.spent, fee=fee0),
        preexecution_partial_abort=dict(aborted=True, spent=m1.spent, billed_fee=fee1),
        lc14_value_shift_counterexample=dict(
            old_interval=[c_old_wide['lo'], c_old_wide['hi']],
            new_at_250_action=c_new_at_250['action'],
            cross_version_merge_blocked=(not did_bad_merge),
            revalidated_under_new=ok_reval,
            refuted_endpoints=refuted_pts,
        ),
        lc17_product_inheritance=dict(
            certified_rules=rules_str,
            certify_checks=rel_info['checks'],
            certify_poly_proofs=rel_info['proofs'],
            certify_meter_units=m_rel.spent,
            packet_compose_products_cold=prod_cold,
            packet_compose_products_certified=prod_cert,
            apply_products_cold=app_cold,
            apply_products_certified=app_cert,
            encoded_bytes_cold=bytes_cold,
            encoded_bytes_certified=bytes_cert,
        ),
        lc15_clash_hotstart=dict(
            cold_discover_units=m_cold_d.spent,
            hotstart_discover_units=m_warm_d.spent,
            guards_identical=(g_cold == g_warm),
        ),
    )


def _run_world_shift_flow(runtime, path: Path, arm: str, grant: int, rounds: int = 24, lesion_round: int | None = None):
    """Run paired `LC16 + LC17` changing short-read world-shift flow (`cap: 3 -> 1 -> 3`)."""
    Body, AdaptivePort, U, _A = runtime
    P = U.P
    f_contract = path / 'contract_src.bin'
    f_history = path / 'history_src.bin'
    # Deterministic UTF-8 corpus slices (at least 1024 B each)
    en_bytes = EN_CORPUS.read_bytes()[:2048]
    zh_bytes = ZH_CORPUS.read_bytes()[:2048]
    f_contract.write_bytes(en_bytes)
    f_history.write_bytes(zh_bytes)

    bp, pp = path / 'body', path / 'port'
    b, port = Body(bp), AdaptivePort(pp)
    b.init(arm, 'factored', wallet=P.CAP)
    port.register('contract', f_contract)
    port.register('history', f_history)
    uses_fulfilled = 0
    phase_blocks = {1: [], 2: [], 3: []}
    phase_beliefs = {1: [], 2: [], 3: []}
    shift_b_adapt_round = None
    shift_c_recover_round = None
    lesion_done = None

    try:
        for rnd in range(1, rounds + 1):
            b.grant(grant)
            # World interface shift schedule:
            # Rounds 1..8 -> Phase 1 (`cap=3`), 9..16 -> Phase 2 (`cap=1`), 17..24 -> Phase 3 (`cap=3`).
            if rnd <= 8:
                phase_id, cap_now = 1, 3
            elif rnd <= 16:
                phase_id, cap_now = 2, 1
            else:
                phase_id, cap_now = 3, 3
            port.world_cap(cap_now)

            if lesion_round is not None and rnd == lesion_round:
                wallet_before = int(b.state()[0]['wallet'])
                S_before = b.state()[1].copy()
                rel_rows = b.continuations('relation_rule')
                if rel_rows:
                    b.c.execute('BEGIN IMMEDIATE')
                    for o in rel_rows:
                        b.material.release('continuation', o.key)
                    b.c.commit()
                assert int(b.state()[0]['wallet']) == wallet_before
                np.testing.assert_array_equal(b.state()[1], S_before)
                lesion_done = dict(round=rnd, released=len(rel_rows), had_rule=bool(rel_rows))

            src = 'contract' if rnd % 2 == 1 else 'history'
            tail_st, _ = b._resolve_duty_tail_stock_metered(None, int(b.state()[0]['version']), 500, allow_charge=False)
            blk, b_iface = b.choose_read_blocks(src, int(b.state()[0]['wallet']), tail_st.cash)
            req_n = blk * N_BLOCK
            tk = b.issue(src, req_n)
            b.dispatch(port, tk)
            assert b.commit(port, tk)

            phase_blocks[phase_id].append(blk)
            phase_beliefs[phase_id].append(b_iface)
            if phase_id == 2 and shift_b_adapt_round is None and blk == 1:
                shift_b_adapt_round = rnd - 8
            if phase_id == 3 and shift_c_recover_round is None and blk == 3:
                shift_c_recover_round = rnd - 16

            # Periodic original obligation every 6 rounds (`rounds 6, 12, 18, 24`)
            if rnd % 6 == 0:
                uid = f'use:{rnd}'
                if b.submit(uid, src) == 'pending':
                    for _w in range(8):
                        st, _rep = b.fulfill(uid)
                        if st == 'done':
                            uses_fulfilled += 1
                            break
                        b.grant(grant)

        fin = reconcile_v5(b, P)
        rel_rows = b.c.execute('SELECT * FROM rel_metrics ORDER BY seq').fetchall()
        iface_rows = b.c.execute('SELECT * FROM interface_state ORDER BY step').fetchall()
        total_bytes_received = sum(r['chosen_blocks'] * N_BLOCK for r in iface_rows)
        comp_prods = sum(r['compose_products'] for r in rel_rows)
        app_prods = sum(r['apply_products'] for r in rel_rows)
        enc_bytes = sum(r['encoded_bytes'] for r in rel_rows)
        mean_nll = float(b.c.execute('SELECT COALESCE(AVG(loss), 0.0) FROM events WHERE loss IS NOT NULL').fetchone()[0])
        meter_units = sum(
            json.loads(r['detail']).get('spent_units', 0)
            for r in b.c.execute("SELECT detail FROM lease WHERE kind IN ('iface-plan','plan-cert','rel-cert','cond-compile','post-scan','post-build')")
        )
        return dict(
            arm=arm,
            grant=grant,
            rounds=rounds,
            cost=fin['cost'],
            costs=fin['costs'],
            wallet=fin['wallet'],
            minimum_wallet=fin['minimum'],
            uses_fulfilled=uses_fulfilled,
            mean_nll=round(mean_nll, 6),
            total_bytes_received=total_bytes_received,
            cost_per_block=round(fin['cost'] / max(1, total_bytes_received // N_BLOCK), 3),
            metered_units=int(meter_units),
            compose_products=int(comp_prods),
            apply_products=int(app_prods),
            total_products=int(comp_prods + app_prods),
            encoded_bytes=int(enc_bytes),
            rule_active_steps=sum(int(r['rule_active']) for r in rel_rows),
            rule_inactive_steps=sum(1 - int(r['rule_active']) for r in rel_rows),
            phase_mean_blocks={f'p{k}': round(float(np.mean(v)), 3) for k, v in phase_blocks.items()},
            phase_mean_belief={f'p{k}': round(float(np.mean(v)), 1) for k, v in phase_beliefs.items()},
            shift_b_adapt_rounds=shift_b_adapt_round,
            shift_c_recover_rounds=shift_c_recover_round,
            interface_continuations=len(b.continuations('interface_plan')),
            lesion_event=lesion_done,
            rebuilt_rule_after_lesion=(bool(b.certified_rules()) if lesion_round else None),
        )
    finally:
        b.c.close()
        port.c.close()


def run_section_bc_lc16_lc17(runtime):
    """Run `LC16` world-shift arms & `LC17` symbolic relation + lesion verification."""
    lc16_rows = []
    for grant in (320, 190):
        for arm in ('fixed_8b', 'fixed_belief_950', 'adaptive_cut', 'adaptive_unified'):
            with TemporaryDirectory() as wd:
                res = _run_world_shift_flow(runtime, Path(wd), arm, grant, rounds=24)
                print(
                    f"[LC16] grant={grant:3d} {arm:18s} bytes={res['total_bytes_received']:3d} "
                    f"cost={res['cost']:4d} minW={res['minimum_wallet']:4d} uses={res['uses_fulfilled']}/4 "
                    f"blk={res['phase_mean_blocks']} b_adapt={res['shift_b_adapt_rounds']} "
                    f"c_rec={res['shift_c_recover_rounds']} prods={res['total_products']:4d}",
                    flush=True,
                )
                lc16_rows.append(res)

    with TemporaryDirectory() as wl:
        lesion_res = _run_world_shift_flow(runtime, Path(wl), 'adaptive_unified', 320, rounds=24, lesion_round=10)
        assert lesion_res['lesion_event']['had_rule'] and lesion_res['rule_inactive_steps'] >= 1
        assert lesion_res['rebuilt_rule_after_lesion'] is True
        print(
            f"[LC17 lesion] round=10 released={lesion_res['lesion_event']['released']} "
            f"inactive_steps={lesion_res['rule_inactive_steps']} rebuilt={lesion_res['rebuilt_rule_after_lesion']} "
            f"prods={lesion_res['total_products']}",
            flush=True,
        )
    return dict(lc16_world_shift_runs=lc16_rows, lc17_lesion_witness=lesion_res)


def run_section_d_lc22_utf8_slice(runtime):
    """Run 48-round non-resetting bilingual UTF-8 byte-stream vertical slice (`LC22`)
    with real physical wall-clock timing & `tracemalloc` peak memory measurements.
    """
    Body, AdaptivePort, U, _A = runtime
    P = U.P
    assert EN_CORPUS.exists() and ZH_CORPUS.exists()

    results = []
    for arm in ('fixed_8b', 'adaptive_unified'):
        with TemporaryDirectory() as wd:
            wp = Path(wd)
            bp, pp = wp / 'body', wp / 'port'
            b, port = Body(bp), AdaptivePort(pp)
            b.init(arm, 'factored', wallet=P.CAP)
            port.register('en_reader', EN_CORPUS)
            port.register('zh_prose', ZH_CORPUS)
            uses_done = 0
            per_src_nll = {'en_reader': [], 'zh_prose': []}

            tracemalloc.start()
            t0 = perf_counter()
            try:
                for rnd in range(1, 49):
                    b.grant(360)
                    cap_now = 1 if (17 <= rnd <= 32) else 3
                    port.world_cap(cap_now)
                    src = 'en_reader' if rnd % 2 == 1 else 'zh_prose'
                    tail_st, _ = b._resolve_duty_tail_stock_metered(None, int(b.state()[0]['version']), 500, allow_charge=False)
                    blk, _ = b.choose_read_blocks(src, int(b.state()[0]['wallet']), tail_st.cash)
                    tk = b.issue(src, blk * N_BLOCK)
                    b.dispatch(port, tk)
                    assert b.commit(port, tk)
                    ev_row = b.c.execute('SELECT loss FROM events WHERE ticket=?', (tk,)).fetchone()
                    if ev_row and ev_row['loss'] is not None:
                        per_src_nll[src].append(float(ev_row['loss']))

                    if rnd in (8, 16, 24, 32, 40, 48):
                        uid = f'life:{rnd}'
                        if b.submit(uid, src) == 'pending':
                            for _ in range(8):
                                st, _ = b.fulfill(uid)
                                if st == 'done':
                                    uses_done += 1
                                    break
                                b.grant(360)

                wall_seconds = perf_counter() - t0
                _, peak_bytes = tracemalloc.get_traced_memory()
                fin = reconcile_v5(b, P)
                assert b.c.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
                rel_rows = b.c.execute('SELECT * FROM rel_metrics').fetchall()
                iface_rows = b.c.execute('SELECT * FROM interface_state').fetchall()
                all_bytes = sum(r['chosen_blocks'] * N_BLOCK for r in iface_rows)
                mean_nll = float(b.c.execute('SELECT AVG(loss) FROM events WHERE loss IS NOT NULL').fetchone()[0])
                rec = dict(
                    arm=arm,
                    rounds=48,
                    resets=0,
                    wall_seconds=round(wall_seconds, 4),
                    peak_memory_kib=round(peak_bytes / 1024.0, 2),
                    total_bytes_received=all_bytes,
                    uses_fulfilled=f'{uses_done}/6',
                    cost=fin['cost'],
                    minimum_wallet=fin['minimum'],
                    overall_nll=round(mean_nll, 6),
                    en_reader_nll=round(float(np.mean(per_src_nll['en_reader'])), 6),
                    zh_prose_nll=round(float(np.mean(per_src_nll['zh_prose'])), 6),
                    total_matrix_products=sum(int(r['total_products']) for r in rel_rows),
                    encoded_bytes=sum(int(r['encoded_bytes']) for r in rel_rows),
                    mean_blocks_p1=round(float(np.mean([r['chosen_blocks'] for r in iface_rows[:16]])), 3),
                    mean_blocks_p2=round(float(np.mean([r['chosen_blocks'] for r in iface_rows[16:32]])), 3),
                    mean_blocks_p3=round(float(np.mean([r['chosen_blocks'] for r in iface_rows[32:]])), 3),
                    continuations=len(b.continuations()),
                )
                print(
                    f"[LC22] {arm:18s} bytes={rec['total_bytes_received']:3d} nll={rec['overall_nll']:.6f} "
                    f"(en={rec['en_reader_nll']:.6f}, zh={rec['zh_prose_nll']:.6f}) cost={rec['cost']:5d} "
                    f"prods={rec['total_matrix_products']:4d} time={rec['wall_seconds']}s mem={rec['peak_memory_kib']}KiB",
                    flush=True,
                )
                results.append(rec)
            finally:
                tracemalloc.stop()
                b.c.close()
                port.c.close()
    return results


def study():
    t0 = perf_counter()
    with TemporaryDirectory() as tmp:
        root, hashes = unpack(Path(tmp))
        runtime = metered_body_type(root)
        runtime[2].P.torch.set_num_threads(1)

        sec_a = run_section_a_contracts(runtime)
        sec_bc = run_section_bc_lc16_lc17(runtime)
        sec_d = run_section_d_lc22_utf8_slice(runtime)

        files = [
            Path(__file__),
            *(Path(__file__).with_name(f + '.py') for f in (
                'metered_material', 'generative_closure', 'strict_budget_partition',
                'unified_material', 'paid_program', 'continuation', 'kernel', 'assembly_audit',
            )),
        ]
        return dict(
            schema=1,
            seconds=round(perf_counter() - t0, 4),
            revision=TIP,
            archives=hashes,
            section_a_contracts=sec_a,
            section_bc_lc16_lc17=sec_bc,
            section_d_lc22_utf8_slice=sec_d,
            honest_open_bounds=[
                'LC22 runs a 48-round continuous non-resetting bilingual UTF-8 corpus slice with external fixed clock & obligation schedule; full open-ended Mother/Horizon natural dialogue remains open (`待闭合`).',
                'Adaptive byte reading costs more total tokens than staying at minimal 8B per round because wider packets compile 16B-24B and run postuse audits, trading higher absolute cost for higher useful throughput and lower per-byte cost.',
                'Dense/factored numerical equivalence already passed in Phase 4 (`<3e-11`); substantially distinct architecture validation (`LC23`) and recursive domain closure (`LC20`) remain open.',
            ],
            files={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        )


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    result = study()
    out_path = Path(sys.argv[1])
    with out_path.open('w', encoding='utf-8') as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
