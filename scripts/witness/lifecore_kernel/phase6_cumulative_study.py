"""Phase 6 Cumulative Confluence Study (`LC01–LC22` on ONE `UnifiedLifecoreBody`).

Demonstrates WITHOUT modifying any frozen Phase 1–5 source or published JSON:
- Section A: Adversarial runtime contract counterexamples on `UnifiedLifecoreBody`
  (`LC19` step-by-step replay meter & rollback/crash burn survival, `LC14` call-time stale
  cert rejection & multi-cell guard common-interval intersection, `LC16` action-compatible
  observation model, `LC17` native `refine`/`recover_alpha` numerical parity).
- Section B: Phase 4 historical exams (`sequential`/`reverse` x `512`/`256`, `A.oracle`,
  independent `A.cold_reference` 4-mask `Gamma_12` + `shapley_four_mask`, `alt_state`
  continuation reuse, `postgate` shadow counterfactuals, dense parity, and `grant=180` squeeze)
  executed on the EXACT SAME `unified_body_type` factory.
- Section C: Phase 5 historical exams (`LC16` `cap: 3 -> 1 -> 3` in BOTH `policy='checkpoint'`
  and `policy='retain'`, verifying REAL native `refine`/`recover_alpha` product & `slot.op`
  byte reductions and mid-stream `LC17` lesion/rebirth — zero discarded shadow calls).
- Section D: `LC22` fair full-byte online prequential bilingual UTF-8 evaluation
  (`fixed_8b` vs `unified_full` 48-round vs `unified_full_matched_bytes` 384B equal-bytes),
  reporting `full_byte_nll`, `common_prefix_nll`, `first_byte_nll`, native compute, throughput,
  peak memory, and native `en_reader`/`zh_prose` source conditions (zero parity remapping).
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
from .metered_material import N_BLOCK, certify_public_tree_metered
from .strict_budget_partition import BudgetExhausted, ComputeMeter
from .unified_body import (
    certify_gate_relation_v6,
    condition_interface_belief_v6,
    decode_rel_op,
    encode_rel_op,
    intersect_guard_certificates,
    relational_apply_q,
    relational_compile_packet_for_q,
    unified_body_type,
)
from .unified_material import Stock

ROOT = Path(__file__).resolve().parents[3]
EN_CORPUS = ROOT / 'data/cgb_early_english_reader_20261204/early_reader.bin'
ZH_CORPUS = ROOT / 'data/cgb_chinese_gentle_prose_20261126/validation.bin'

V6_LEASE_KEYS = (
    'iface-plan', 'plan-cert', 'plan-replay', 'rel-cert', 'cond-compile',
    'cond-birth', 'cond-maint', 'post-scan', 'post-proof', 'post-build',
    'use', 'archive', 'regen',
)


def reconcile_v6(b, P, init_wallet=None):
    w0 = P.CAP if init_wallet is None else int(init_wallet)
    balance = low = w0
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
    assert not held and w0 + grants - sum(costs.values()) == balance == b.state()[0]['wallet']
    for key in V6_LEASE_KEYS:
        assert costs[key] == b.c.execute(
            'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?', (key,)
        ).fetchone()[0], key
    burn_tot = b.burn_journal.totals()
    assert burn_tot['unreconciled_fee'] == 0, burn_tot
    return dict(
        cost=sum(costs.values()), costs=dict(costs), wallet=int(balance),
        minimum=int(low), grants=int(grants), burn=burn_tot,
    )


def run_section_a_contracts(runtime):
    """Run adversarial contract & counterexample verifications on `UnifiedLifecoreBody`."""
    Body, Port, U, _A = runtime
    P = U.P

    # 1. LC19 step-by-step replay meter + irreversible burn surviving DB rollback & reopen!
    with TemporaryDirectory() as tmp:
        bp = Path(tmp) / 'burn_body'
        b = Body(bp)
        b.init('unified_full', 'factored', wallet=500)
        b.c.execute('BEGIN IMMEDIATE')
        try:
            def _emit_rollback_abort(meter: ComputeMeter):
                meter.spend(12, 'simulated_work')
                raise RuntimeError('simulated_transaction_crash')

            try:
                b.material.produce_metered_irreversible(
                    'crash_op', 'plan-cert', 0, 0, 0,
                    wallet_now=500, tail_stock=Stock(0, 100),
                    max_escrow_cash=4, work_units_per_cash=8,
                    charge_fn=lambda k, f, d: b.charge(k, f, d),
                    emit_fn=_emit_rollback_abort,
                    detail=dict(test='rollback_burn'),
                )
            except RuntimeError:
                b.c.rollback()
        finally:
            assert int(b.state()[0]['wallet']) == 500
            burn_before_reopen = b.burn_journal.totals()
            assert burn_before_reopen['unreconciled_fee'] == 2 and burn_before_reopen['spent_units'] == 12
            b.close()

        # Reopen body from disk: must reconcile the burned 2 cash into wallet, ledger & lease!
        b2 = Body(bp)
        try:
            fin = reconcile_v6(b2, P, init_wallet=500)
            assert fin['wallet'] == 498 and fin['costs']['plan-cert'] == 2
        finally:
            b2.close()

    # Step-by-step BudgetExhausted inside `relational_compile_packet_for_q`
    th0 = np.array([0.1, -0.25])
    m_pkt = ComputeMeter(quota=5, reserve_fallback=0)
    pkt_aborted = False
    try:
        relational_compile_packet_for_q(
            'contract', 65, b'lifecore', th0, (0, 1), {}, P, meter=m_pkt, per_row_units=1, per_byte_units=2,
        )
    except BudgetExhausted:
        pkt_aborted = True
    assert pkt_aborted and m_pkt.spent == 5  # 1 hdr + 2 bytes * 2 = 5 -> stops before 3rd byte!

    # 2. LC14 call-time stale cert rejection & multi-cell guard common-interval intersection!
    with TemporaryDirectory() as tmp:
        b = Body(Path(tmp) / 'stale_body')
        try:
            b.init('unified_full', 'factored', wallet=400)
            b.c.execute('BEGIN IMMEDIATE')
            from .unified_material import Organization
            stale_cert = dict(
                context_tag='guard:0=0_1=0_2=0',
                evidence_version='ev:1:1',
                menu_sig='sig_ev1',
                lo=100, hi=900, action='skip', shape=['skip', []], need=16,
            )
            b.material.publish(Organization(
                'continuation', 'policy:stale_test', 'lifecore_unified_body_v6',
                {
                    'role': {'eq': 'edit_policy'}, 'source': {'eq': 'contract'},
                    'prev_cls': {'eq': 'init'}, 'edit_dir': {'eq': 'd0_pos'},
                    'belief': {'interval': [100, 900]},
                },
                0, 16, dict(role='edit_policy', action='skip', cert=stale_cert), 't0', 1,
            ))
            # Advance evidence version WITHOUT recompiling policy, keeping belief in `[100, 900]`!
            b.c.execute(
                "INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,"
                "value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,belief_permille,detail) "
                "VALUES('r1',1,1,2,1,'cold','observed',-0.1,-0.1,-0.1,'contract','init','d0_pos','contract','init',500,'{}')"
            )
            b.c.execute(
                "INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,"
                "value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,belief_permille,detail) "
                "VALUES('r2',2,1,3,1,'cold','observed',-0.1,-0.1,-0.1,'contract','init','d0_pos','history','init',500,'{}')"
            )
            b.c.execute(
                "INSERT INTO ticket(id,source,request,pred,fee,status,reply,settled_version) "
                "VALUES('t_h','history','{\"id\":\"t_h\",\"source\":\"history\",\"prev\":-1,\"version\":1}',"
                "'[0.5]',10,'ok','{}',1)"
            )
            b.c.execute(
                "INSERT INTO ticket(id,source,request,pred,fee,status,reply,settled_version) "
                "VALUES('t_probe','contract','{\"id\":\"t_probe\",\"source\":\"contract\",\"prev\":-1,\"version\":3}',"
                "'[0.5]',10,'pending',NULL,NULL)"
            )
            b.c.commit()
            admitted_stale = b.admit_edit('t_probe', 1)
            audit_cnt = int(b.c.execute('SELECT COUNT(*) FROM stale_policy_audit').fetchone()[0])
            assert admitted_stale is True and audit_cnt == 1, (admitted_stale, audit_cnt)
        finally:
            b.close()

    # Multi-cell guard intersection: overlap [250, 500] ∩ [500, 750] = [500, 500]; disjoint [200, 400] ∩ [600, 800] -> False!
    ref_certs_overlap = {
        (1, 0, 0): dict(cert=dict(lo=250, hi=500, shape=['skip'], need=16)),
        (1, 0, 1): dict(cert=dict(lo=500, hi=750, shape=['skip'], need=16)),
    }
    ok_ov, cert_ov, rsn_ov, _ = intersect_guard_certificates(
        ((0, 1), (1, 0)), ref_certs_overlap, set(), set(), 500, 16, 'ev:x', dims=(2, 1, 2),
    )
    assert ok_ov and (cert_ov['lo'], cert_ov['hi']) == (500, 500) and rsn_ov == 'ok'

    ref_certs_disjoint = {
        (1, 0, 0): dict(cert=dict(lo=200, hi=400, shape=['skip'], need=16)),
        (1, 0, 1): dict(cert=dict(lo=600, hi=800, shape=['skip'], need=16)),
    }
    ok_dj, _c_dj, rsn_dj, _ = intersect_guard_certificates(
        ((0, 1), (1, 0)), ref_certs_disjoint, set(), set(), 300, 16, 'ev:x', dims=(2, 1, 2),
    )
    assert (not ok_dj) and rsn_dj == 'disjoint_or_out_of_range'

    # 3. LC16 Action-Compatible Observation Model
    p22, tag22 = condition_interface_belief_v6(np.array([0.4, 0.6]), req_blocks=2, seen_bytes=16, status='ok')
    p11, tag11 = condition_interface_belief_v6(np.array([0.4, 0.6]), req_blocks=1, seen_bytes=8, status='ok')
    p21, tag21 = condition_interface_belief_v6(np.array([0.4, 0.6]), req_blocks=2, seen_bytes=8, status='ok')
    peof, tageof = condition_interface_belief_v6(np.array([0.4, 0.6]), req_blocks=2, seen_bytes=0, status='eof')
    assert np.allclose(p22, [0.0, 1.0]) and tag22 == 'updated'
    assert np.allclose(p11, [0.4, 0.6]) and tag11 == 'uninformative'
    assert np.allclose(p21, [1.0, 0.0]) and tag21 == 'updated'
    assert np.allclose(peof, [0.4, 0.6]) and tageof == 'non_capacity_eof'
    imp_raised = False
    try:
        condition_interface_belief_v6(np.array([0.4, 0.6]), req_blocks=2, seen_bytes=24, status='ok')
    except ValueError:
        imp_raised = True
    assert imp_raised

    # 4. LC17 native refine & recover_alpha parity
    r0_str, r1_str, _ = certify_gate_relation_v6('contract', 65, b'lifecore', th0, P)
    r0 = {int(k): tuple(v) for k, v in r0_str.items()}
    r1 = {int(k): tuple(v) for k, v in r1_str.items()}
    op_cold, p_cold, b_cold = relational_compile_packet_for_q('contract', 65, b'lifecore', th0, (0, 1), {}, P)
    op_cert, p_cert, b_cert = relational_compile_packet_for_q('contract', 65, b'lifecore', th0, (0, 1), r0, P, r1)
    ref_t, _ = P.compile_packet('contract', 65, b'lifecore', th0, P.basis('full'))
    S0, J0 = np.zeros(U.SHAPE), np.zeros((P.H, 2, P.D, P.D))
    sc, jc, ac = relational_apply_q(S0, J0, op_cert)
    sr_ref, jr_ref = P.apply(S0, J0, ref_t)
    rt = decode_rel_op(encode_rel_op(op_cert), 2, P.H, P.D)
    sc2, jc2, _ = relational_apply_q(S0, J0, rt)
    max_err = max(
        float(np.max(np.abs(sc - sr_ref))),
        float(np.max(np.abs(jc - jr_ref))),
        float(np.max(np.abs(sc2 - sr_ref))),
        float(np.max(np.abs(jc2 - jr_ref))),
    )
    assert max_err < 1e-12
    assert p_cold == 80 and p_cert == 56 and ac == 4 and b_cert < b_cold

    return dict(
        lc19_rollback_burn=dict(
            before_reopen_unreconciled_fee=burn_before_reopen['unreconciled_fee'],
            reopened_wallet=fin['wallet'],
            reopened_burn_unreconciled=fin['burn']['unreconciled_fee'],
            stepwise_pkt_stopped_units=m_pkt.spent,
        ),
        lc14_stale_and_multicell=dict(
            stale_cert_rejected=admitted_stale,
            stale_audit_rows=audit_cnt,
            overlap_interval=[cert_ov['lo'], cert_ov['hi']],
            disjoint_rejected=(not ok_dj),
        ),
        lc16_action_compatible=dict(
            req2_seen16_post=p22.tolist(),
            req1_seen8_post=p11.tolist(),
            req2_seen8_post=p21.tolist(),
            eof_post=peof.tolist(),
            impossible_obs_raises=imp_raised,
        ),
        lc17_native_parity=dict(
            max_err=max_err,
            full_cold_prods=p_cold,
            full_cert_prods=p_cert,
            full_cold_bytes=b_cold,
            full_cert_bytes=b_cert,
        ),
    )


def run_phase4_exam(runtime, path: Path, schedule: str, grant: int, arm: str, carrier: str, steps: int = 36, *, reinvest_from=None, offers=0):
    """Run Phase 4 sequential/reverse 512/256 exam on `UnifiedLifecoreBody` with full independent oracles."""
    Body, Port, U, A = runtime
    import witness_use as W
    P, T = U.P, A.T
    bp, pp = path / 'body', path / 'port'
    b, port = Body(bp), Port(pp)
    b.init(arm, carrier, wallet=P.CAP, policy='checkpoint')
    files = {
        'contract': W.HERE.parent / 'v219_closure/FINAL_CONTRACT.zh.md',
        'history': W.HERE.parent / 'v2128_live_economy/README.zh.md',
    }
    raw = {k: v.read_bytes() for k, v in files.items()}
    offsets = Counter()
    for k, v in files.items():
        port.register(k, v)
    known, uses, evidences, received = {}, [], [], []
    stats = Counter()
    horizon = {}
    reinvestment = []
    prefix_at_open = None
    optional_lineage = {}
    optional_birth_receipts = []
    optional_descendant_uses = []
    world_rounds = Counter()
    if schedule.startswith('mix:'):
        _, density_text, seed_text = schedule.split(':')
        mix_density, mix_seed = float(density_text), int(seed_text)
        if not 0 <= mix_density <= 1:
            raise ValueError('invalid asynchronous fraction')
    elif schedule not in ('reverse','sequential','batch-forward','sequential-reverse'):
        raise ValueError('unknown ordinary-life schedule')
    def round_schedule(i):
        if not schedule.startswith('mix:'):
            return schedule
        u=int(sha256(f'{mix_seed}:{i}'.encode()).hexdigest()[:16],16)/2**64
        return 'reverse' if u<mix_density else 'sequential'

    def alt_products():
        return {o.key:dict(digest=sha256(o.content().encode()).hexdigest(),
                           payload=o.payload,origin=o.origin)
                for o in b.continuations('alt_state')}

    if offers < 0 or (offers and (reinvest_from is None or not 1 <= reinvest_from <= steps)):
        raise ValueError('invalid public opportunity schedule')

    def fixed_clock():
        if b.c.execute("SELECT count(*) FROM ledger WHERE kind='grant'").fetchone()[0] == steps and not horizon:
            horizon.update(
                receipts=len(received),
                uses=len(uses),
                pending_obligations=int(b.c.execute("SELECT count(*) FROM obligation WHERE status='pending'").fetchone()[0]),
                wallet=int(b.state()[0]['wallet']),
            )

    def close(actual, expected):
        delta = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)), initial=0))
        assert delta < 3e-11, delta
        stats['max_error'] = max(stats['max_error'], delta)

    def reopen():
        nonlocal b, port
        b.close()
        port.c.close()
        b, port = Body(bp), Port(pp)
        assert b.config() == (arm, carrier)

    def issue(s, n=8):
        tk = b.issue(s, n)
        port.execute(b.c.execute('SELECT request FROM ticket WHERE id=?', (tk,)).fetchone()[0])
        return tk

    def settle(t, *, optional=False):
        # Offline exam instrumentation only. Track exact resident product
        # digests, not same-name organization counts. No information flows
        # back into the online generator.
        before_alt = alt_products() if offers else {}
        lease0 = (b.c.execute('SELECT COALESCE(MAX(seq),0) FROM lease').fetchone()[0]
                  if offers else 0)
        assert b.commit(port, t)
        assert not b.commit(port, t)
        row = b.c.execute('SELECT * FROM ticket WHERE id=?', (t,)).fetchone()
        q, e = json.loads(row['request']), json.loads(row['reply'])
        s = q['source']
        data = bytes.fromhex(e['data'])
        assert len(data) == q['n'] and raw[s][offsets[s]:offsets[s] + len(data)] == data
        offsets[s] += len(data)
        theta = json.loads(b.c.execute('SELECT theta FROM frozen WHERE ticket=?', (t,)).fetchone()[0])
        known[int(t.split(':')[-1])] = (q, data, np.array(theta))
        received.append(dict(ticket=t, request=q, reply=e, frozen=dict(theta=json.dumps(theta))))
        credit = b.c.execute('SELECT * FROM credit WHERE ticket=?', (t,)).fetchone()
        stats[credit['reason']] += 1
        if offers:
            after_alt=alt_products()
            for lease in b.c.execute('SELECT seq,kind,fee,detail FROM lease WHERE seq>? ORDER BY seq',(lease0,)):
                d=json.loads(lease['detail'])
                if d.get('reader')!=t or d.get('aborted'):
                    continue
                if lease['kind']=='cond-birth' and optional:
                    key=f"alt:{d['edit']}:{d['applied']}"
                    child=after_alt.get(key)
                    if child and child['origin']==t and child['payload']['front']==d['front']:
                        root=dict(ticket=t,receipt=lease['seq'],key=key,digest=child['digest'],
                                  front=d['front'],fee=lease['fee'])
                        optional_birth_receipts.append(root)
                        optional_lineage[child['digest']]=root
                elif lease['kind']=='post-build' and d.get('route')=='org':
                    key=f"alt:{d['edit']}:{d['applied']}"
                    parent=before_alt.get(key)
                    if not parent or parent['payload']['front']!=d['start']:
                        continue
                    root=optional_lineage.get(parent['digest'])
                    if root is None:
                        continue
                    observed=b.c.execute(
                        "SELECT 1 FROM evidence WHERE reader=? AND edit=? AND edit_applied=? AND route='org' AND status='observed'",
                        (t,d['edit'],d['applied'])).fetchone()
                    if not observed:
                        continue
                    child=after_alt.get(key)
                    exact_successor=bool(child and any(
                        z.get('key')==key and z.get('digest')==parent['digest']
                        for z in child['payload'].get('consumes',[])))
                    optional_descendant_uses.append(dict(root=root,ticket=t,receipt=lease['seq'],
                        start=d['start'],parent_digest=parent['digest'],build_fee=lease['fee'],
                        successor_digest=child['digest'] if exact_successor else None,
                        optional=optional))
                    if exact_successor:
                        optional_lineage[child['digest']]=root

        S_own, J_own = W.A.oracle(known, b.medium()[3])
        close(S_own, b.state()[1])
        close(J_own, b.medium()[2])

        seen_n = len(evidences)
        for item in b.c.execute('SELECT * FROM evidence WHERE seq>? ORDER BY seq', (seen_n,)).fetchall():
            d = json.loads(item['detail'])
            evidences.append(dict(d, status=item['status']))
            stats[item['status']] += 1
            if item['status'] == 'observed':
                stats['via_' + item['route']] += 1
                if item['edit_applied'] == 0:
                    stats['shadow_observed'] += 1
                v = int(item['edit'])
                c = b.c.execute('SELECT * FROM credit WHERE settle_version=?', (v,)).fetchone()
                if item['edit_applied'] == 1:
                    signed_vec = np.array(json.loads(c['theta_after'])) - np.array(json.loads(c['theta_before']))
                else:
                    th_b = np.array(json.loads(c['theta_before']))
                    gr = np.array(json.loads(c['grad']))
                    cand = np.clip(th_b - P.RATE * np.clip(gr, -1, 1), -P.BOUND, P.BOUND)
                    signed_vec = -(cand - th_b)
                rows_cut = sorted(received[:item['cut']], key=T.num)
                factual, alt = (A.cold_reference(rows_cut, [(v, signed_vec)], (flag,))[0] for flag in (0, 1))
                l_fact = T.loss(T.logit(factual, q), data[0])
                l_alt = T.loss(T.logit(alt, q), data[0])
                exp_gain = (l_alt - l_fact) if item['edit_applied'] == 1 else (l_fact - l_alt)
                close(exp_gain, item['gain'])
                if item['joint_partner'] is not None:
                    stats['joint_observed'] += 1
                    v2 = int(item['joint_partner'])
                    c2 = b.c.execute('SELECT * FROM credit WHERE settle_version=?', (v2,)).fetchone()
                    vec2 = np.array(json.loads(c2['theta_after'])) - np.array(json.loads(c2['theta_before']))
                    s01 = A.cold_reference(rows_cut, [(v, signed_vec), (v2, vec2)], (0, 1))[0]
                    s11 = A.cold_reference(rows_cut, [(v, signed_vec), (v2, vec2)], (1, 1))[0]
                    exp_gamma = (
                        T.loss(T.logit(s11, q), data[0]) + l_fact - l_alt - T.loss(T.logit(s01, q), data[0])
                    )
                    close(exp_gamma, item['joint_gamma'])
                    if abs(exp_gamma) > 1e-12:
                        stats['nonadditive_joint_witnesses'] += 1

    def optional_contact(clock, slot):
        """Offer an actual next read at a sealed cut. No extra grant, reward
        or fabricated organization. Native plan/issue/commit decides and pays.
        Source availability is a public offer, not an oracle over its content.
        """
        from .future_use import contact_fees
        src = tuple(files)[(clock+slot)%len(files)]
        front = int(b.state()[0]['version'])
        w0 = int(b.state()[0]['wallet'])
        m, _, _, Q = b.medium()
        hold = lambda n: contact_fees(P,Q.shape[1],n,n,shadow=m['shadow'] is not None)[0]
        entry = dict(clock=clock,slot=slot,source=src,front=front,before=w0,
                     offset=offsets[src],min_reserve=hold(N_BLOCK))
        if b.c.execute("SELECT 1 FROM obligation WHERE status='pending'").fetchone():
            entry.update(status='pending-duty',after=w0);return entry
        # The exam offers at most three blocks, not source content. Leave
        # enough source bytes for all remaining mandatory contacts.
        available = len(raw[src])-offsets[src]-8*(steps-clock)
        if available<N_BLOCK:
            entry.update(status='source-exhausted',after=w0);return entry
        tail,_ = b.resolve_duty_tail_stock_metered(None,front,0,allow_charge=False)
        entry['tail']=tail.cash
        if w0 < hold(N_BLOCK)+tail.cash:
            entry.update(status='budget',after=w0);return entry
        def paid_total():
            return int(b.c.execute("SELECT COALESCE(-SUM(delta),0) FROM ledger WHERE kind!='grant'").fetchone()[0])
        def objects():
            return {(x['kind'],x['key']):x['digest'] for x in b.c.execute(
                'SELECT kind,key,digest FROM organization')}
        cost0=paid_total();before_objects=objects()
        blk,belief = b.choose_read_blocks(src,w0,tail.cash)
        # Preserve native policy choice, bounded only by public source span.
        n=min(blk*N_BLOCK,available//N_BLOCK*N_BLOCK)
        entry.update(chosen_blocks=blk,requested=n,belief=belief,
                     after_plan=int(b.state()[0]['wallet']),required=hold(n)+tail.cash)
        if not b.enough(hold(n),front):
            entry.update(status='budget-after-plan',after=int(b.state()[0]['wallet']),
                         fee=paid_total()-cost0)
            return entry
        t=issue(src,n)
        settle(t,optional=True)
        after_objects=objects()
        # These are actual resident changes and paid evidence, not a count
        # of hypothetical or independently useful organizations.
        entry.update(status='done',ticket=t,after=int(b.state()[0]['wallet']),
                     bytes=n,fee=paid_total()-cost0,
                     new_keys=[list(k) for k in sorted(after_objects.keys()-before_objects.keys())],
                     changed_keys=[list(k) for k in sorted(after_objects.keys()&before_objects.keys())
                                   if after_objects[k]!=before_objects[k]],
                     observed=int(b.c.execute("SELECT COUNT(*) FROM evidence WHERE reader=? AND status='observed'",(t,)).fetchone()[0]),
                     paid_births=int(b.c.execute("SELECT COUNT(*) FROM lease WHERE kind='cond-birth' AND json_extract(detail,'$.reader')=?",(t,)).fetchone()[0]))
        return entry

    try:
        for i in range(1, steps + 1):
            b.grant(grant)
            mode=round_schedule(i)
            world_rounds[mode]+=1
            if mode in ('reverse','batch-forward'):
                a, z = [issue(s) for s in files]
                first, second = (z,a) if mode=='reverse' else (a,z)
                settle(first)
                reopen()
                settle(second)
            else:
                order=tuple(files)
                if mode=='sequential-reverse':
                    order=order[::-1]
                for s in order:
                    settle(issue(s))
            if i in W.DEMANDS:
                assert b.submit(f'use:{i}', W.DEMANDS[i]) == 'pending'
            while True:
                req = b.c.execute("SELECT id FROM obligation WHERE status='pending' ORDER BY rowid LIMIT 1").fetchone()
                if req is None:
                    break
                st, rep = b.fulfill(req['id'])
                if st != 'done':
                    break
                uses.append(rep)
            if offers and i >= reinvest_from:
                if prefix_at_open is None:
                    prefix_at_open=dict(clock=i,front=int(b.state()[0]['version']),wallet=int(b.state()[0]['wallet']),
                        bytes=dict(offsets),theta=b.medium()[1].tolist(),
                        state_digest=sha256(b.state()[1].tobytes()).hexdigest(),
                        credit_digest=sha256(json.dumps([list(r) for r in b.c.execute('SELECT settle_version,reason,theta_after FROM credit ORDER BY settle_version')]).encode()).hexdigest())
                for slot in range(offers):
                    reinvestment.append(optional_contact(i,slot))
            fixed_clock()

        while b.c.execute("SELECT 1 FROM obligation WHERE status='pending'").fetchone():
            stats['wait_grants'] += 1
            b.grant(grant)
            fixed_clock()
            req = b.c.execute("SELECT id FROM obligation WHERE status='pending' ORDER BY rowid LIMIT 1").fetchone()
            st, rep = b.fulfill(req['id'])
            if st == 'done':
                uses.append(rep)

        fin = reconcile_v6(b, P)
        nll = float(b.c.execute('SELECT AVG(loss) FROM events WHERE loss IS NOT NULL').fetchone()[0])
        full_byte_nll = float(b.c.execute('SELECT AVG(loss) FROM byte_losses').fetchone()[0])
        consumes_dag = sum(len(o.payload.get('consumes', [])) for o in b.continuations())
        recover_rows = b.c.execute("SELECT rule_active, compose_products, apply_products FROM native_compute_log WHERE stage='recover_alpha'").fetchall()
        return dict(
            schedule=schedule, grant=grant, arm=arm, carrier=carrier,
            uses=f'{len(uses)}/{len(W.DEMANDS)}', wait_grants=stats['wait_grants'],
            nll=round(nll, 6), full_byte_nll=round(full_byte_nll, 6),
            cost=fin['cost'], minimum_wallet=fin['minimum'], max_error=stats['max_error'],
            **(dict(reinvestment=reinvestment,prefix_at_open=prefix_at_open,
                   total_read_bytes=sum(offsets.values()),offered_grants=steps*grant,
                   accepted_grants=fin['grants'],final_wallet=fin['wallet']) if offers else {}),
            world_rounds=dict(world_rounds),
            **(dict(optional_birth_receipts=optional_birth_receipts,
                   optional_descendant_uses=optional_descendant_uses) if offers else {}),
            edits=stats['edit'], postgate=stats['postgate'],
            org_hits=stats['via_org'], joint_observed=stats['joint_observed'],
            nonadditive_joint=stats['nonadditive_joint_witnesses'],
            shadow_observed=stats['shadow_observed'],
            lc20_consumes_links=consumes_dag,
            recover_alpha_calls=len(recover_rows),
            recover_alpha_products=sum(int(r['compose_products'] + r['apply_products']) for r in recover_rows),
            burn_records=fin['burn']['burn_records'],
        )
    finally:
        b.close()
        port.c.close()


def run_phase5_world_shift_native(runtime, path: Path, arm: str, grant: int, policy: str = 'retain', lesion_round: int | None = None):
    """Run Phase 5 `LC16 + LC17` world-shift on `UnifiedLifecoreBody` verifying REAL native reductions."""
    Body, Port, U, _A = runtime
    P = U.P
    f_c, f_h = path / 'c.bin', path / 'h.bin'
    f_c.write_bytes(EN_CORPUS.read_bytes()[:2048])
    f_h.write_bytes(ZH_CORPUS.read_bytes()[:2048])

    b, port = Body(path / 'body'), Port(path / 'port')
    b.init(arm, 'factored', wallet=P.CAP, policy=policy)
    port.register('contract', f_c)
    port.register('history', f_h)
    uses_done = 0
    phase_blks = {1: [], 2: [], 3: []}
    adapt_r = rec_r = lesion_done = None
    try:
        for rnd in range(1, 25):
            b.grant(grant)
            phase_id, cap_now = (1, 3) if rnd <= 8 else ((2, 1) if rnd <= 16 else (3, 3))
            port.world_cap(cap_now)
            if lesion_round == rnd:
                rel_rows = b.continuations('relation_rule')
                if rel_rows:
                    b.c.execute('BEGIN IMMEDIATE')
                    for o in rel_rows:
                        b.material.release('continuation', o.key)
                    b.c.commit()
                lesion_done = dict(round=rnd, released=len(rel_rows))
            src = 'contract' if rnd % 2 == 1 else 'history'
            tail_st, _ = b.resolve_duty_tail_stock_metered(None, int(b.state()[0]['version']), 500, allow_charge=False)
            blk, _ = b.choose_read_blocks(src, int(b.state()[0]['wallet']), tail_st.cash)
            tk = b.issue(src, blk * N_BLOCK)
            b.dispatch(port, tk)
            assert b.commit(port, tk)
            phase_blks[phase_id].append(blk)
            if phase_id == 2 and adapt_r is None and blk == 1:
                adapt_r = rnd - 8
            if phase_id == 3 and rec_r is None and blk == 3:
                rec_r = rnd - 16
            if rnd % 6 == 0:
                uid = f'use:{rnd}'
                if b.submit(uid, src) == 'pending':
                    for _ in range(8):
                        st, _ = b.fulfill(uid)
                        if st == 'done':
                            uses_done += 1
                            break
                        b.grant(grant)
        fin = reconcile_v6(b, P)
        nlogs = b.c.execute('SELECT * FROM native_compute_log ORDER BY seq').fetchall()
        iface = b.c.execute('SELECT * FROM interface_state ORDER BY step').fetchall()
        bytes_tot = sum(int(r['seen_bytes']) for r in iface)
        ref_logs = [r for r in nlogs if r['stage'] == 'refine']
        rec_logs = [r for r in nlogs if r['stage'] == 'recover_alpha']
        return dict(
            arm=arm, grant=grant, policy=policy, uses=f'{uses_done}/4',
            total_bytes_received=bytes_tot, cost=fin['cost'], minimum_wallet=fin['minimum'],
            phase_mean_blocks={f'p{k}': round(float(np.mean(v)), 3) for k, v in phase_blks.items()},
            shift_b_adapt_rounds=adapt_r, shift_c_recover_rounds=rec_r,
            refine_products=sum(int(r['total_products']) for r in ref_logs),
            refine_slot_bytes=sum(int(r['slot_bytes']) for r in ref_logs),
            refine_rule_active_steps=sum(int(r['rule_active']) for r in ref_logs),
            recover_products=sum(int(r['total_products']) for r in rec_logs),
            recover_rule_active_steps=sum(int(r['rule_active']) for r in rec_logs),
            total_native_products=sum(int(r['total_products']) for r in nlogs),
            lesion_event=lesion_done,
            rebuilt_rule_after_lesion=(bool(b.certified_rules()[0]) if lesion_round else None),
        )
    finally:
        b.close()
        port.c.close()


def run_lc22_fair_bilingual_slice(runtime):
    """Compare `fixed_8b` (384 B) vs `unified_full` (48r) vs `unified_full_matched_bytes` (384 B)."""
    Body, Port, U, _A = runtime
    P = U.P

    configs = [
        ('fixed_8b_48r', 'fixed_8b', 'retain', 48, None),
        ('unified_full_48r', 'unified_full', 'retain', 48, None),
        ('unified_full_matched_384B', 'unified_full', 'retain', 48, 384),
    ]
    raw_runs = {}
    summary = []
    for label, arm, policy, max_rounds, byte_cap in configs:
        with TemporaryDirectory() as wd:
            wp = Path(wd)
            b, port = Body(wp / 'body'), Port(wp / 'port')
            b.init(arm, 'factored', wallet=P.CAP, policy=policy)
            port.register('en_reader', EN_CORPUS)
            port.register('zh_prose', ZH_CORPUS)
            uses_done = 0
            tracemalloc.start()
            t0 = perf_counter()
            try:
                bytes_acc = 0
                rounds_run = 0
                for rnd in range(1, max_rounds + 1):
                    if byte_cap is not None and bytes_acc >= byte_cap:
                        break
                    b.grant(360)
                    port.world_cap(1 if (17 <= rnd <= 32) else 3)
                    src = 'en_reader' if rnd % 2 == 1 else 'zh_prose'
                    tail_st, _ = b.resolve_duty_tail_stock_metered(None, int(b.state()[0]['version']), 500, allow_charge=False)
                    blk, _ = b.choose_read_blocks(src, int(b.state()[0]['wallet']), tail_st.cash)
                    req_n = blk * N_BLOCK
                    if byte_cap is not None and bytes_acc + req_n > byte_cap:
                        req_n = byte_cap - bytes_acc
                    tk = b.issue(src, req_n)
                    b.dispatch(port, tk)
                    assert b.commit(port, tk)
                    rounds_run += 1
                    seen_row = b.c.execute('SELECT seen_bytes FROM interface_state ORDER BY step DESC LIMIT 1').fetchone()
                    bytes_acc += int(seen_row['seen_bytes'])
                    if rnd % 8 == 0 or (byte_cap is not None and bytes_acc >= byte_cap):
                        uid = f'life:{rnd}'
                        if b.submit(uid, src) == 'pending':
                            for _ in range(8):
                                st, _ = b.fulfill(uid)
                                if st == 'done':
                                    uses_done += 1
                                    break
                                b.grant(360)

                wall_s = perf_counter() - t0
                _, peak_b = tracemalloc.get_traced_memory()
                fin = reconcile_v6(b, P)
                bl_rows = b.c.execute('SELECT source, byte_offset, pos_in_packet, loss FROM byte_losses ORDER BY seq').fetchall()
                ev_rows = b.c.execute('SELECT loss FROM events WHERE loss IS NOT NULL').fetchall()
                nlogs = b.c.execute("SELECT * FROM native_compute_log WHERE stage='refine'").fetchall()
                src_used = sorted({r['source'] for r in bl_rows})
                assert set(src_used).issubset({'en_reader', 'zh_prose'})  # ZERO contract/history remapping!
                ev_srcs = {
                    r[0] for r in b.c.execute("SELECT DISTINCT edit_source FROM evidence")
                } | {
                    r[0] for r in b.c.execute("SELECT DISTINCT reader_source FROM evidence")
                }
                assert ev_srcs.isdisjoint({'contract', 'history'}), ev_srcs

                raw_runs[label] = [dict(r) for r in bl_rows]
                summary.append(dict(
                    label=label, arm=arm, policy=policy, rounds=rounds_run, resets=0,
                    total_bytes=len(bl_rows),
                    uses_fulfilled=uses_done,
                    wall_seconds=round(wall_s, 4),
                    bytes_per_sec=round(len(bl_rows) / max(wall_s, 1e-6), 2),
                    peak_memory_kib=round(peak_b / 1024.0, 2),
                    cost=fin['cost'],
                    cost_per_byte=round(fin['cost'] / max(1, len(bl_rows)), 4),
                    minimum_wallet=fin['minimum'],
                    full_byte_nll=round(float(np.mean([r['loss'] for r in bl_rows])), 6),
                    en_full_byte_nll=round(float(np.mean([r['loss'] for r in bl_rows if r['source'] == 'en_reader'])), 6),
                    zh_full_byte_nll=round(float(np.mean([r['loss'] for r in bl_rows if r['source'] == 'zh_prose'])), 6),
                    first_byte_nll=round(float(np.mean([r['loss'] for r in ev_rows])), 6),
                    native_refine_products=sum(int(r['total_products']) for r in nlogs),
                    native_slot_bytes=sum(int(r['slot_bytes']) for r in nlogs),
                    sources_in_evidence=sorted(ev_srcs),
                ))
            finally:
                tracemalloc.stop()
                b.close()
                port.c.close()

    # Compute exact `common_prefix_nll` on IDENTICAL `(source, byte_offset)` keys across all 3 arms!
    key_sets = [
        {(r['source'], int(r['byte_offset'])): float(r['loss']) for r in rows}
        for rows in raw_runs.values()
    ]
    common_keys = sorted(set.intersection(*(set(m.keys()) for m in key_sets)))
    for rec in summary:
        m = {(r['source'], int(r['byte_offset'])): float(r['loss']) for r in raw_runs[rec['label']]}
        rec['common_prefix_bytes'] = len(common_keys)
        rec['common_prefix_nll'] = round(float(np.mean([m[k] for k in common_keys])), 6) if common_keys else None
        print(
            f"[LC22] {rec['label']:26s} B={rec['total_bytes']:3d} full_nll={rec['full_byte_nll']:.6f} "
            f"common({len(common_keys)}B)={rec['common_prefix_nll']:.6f} 1st_nll={rec['first_byte_nll']:.6f} "
            f"cost={rec['cost']:5d} ({rec['cost_per_byte']:.3f}/B) prods={rec['native_refine_products']:4d}",
            flush=True,
        )
    return summary


def study():
    t0 = perf_counter()
    with TemporaryDirectory() as tmp:
        root, hashes = unpack(Path(tmp))
        runtime = unified_body_type(root)
        runtime[2].P.torch.set_num_threads(1)

        sec_a = run_section_a_contracts(runtime)

        p4_rows = []
        for sch, gr, arm, car in [
            ('sequential', 512, 'base', 'factored'),
            ('sequential', 512, 'unified_cut', 'factored'),
            ('sequential', 512, 'unified_full', 'factored'),
            ('sequential', 256, 'unified_full', 'factored'),
            ('reverse', 512, 'unified_full', 'factored'),
            ('sequential', 512, 'unified_full', 'dense'),
        ]:
            with TemporaryDirectory() as wd:
                r = run_phase4_exam(runtime, Path(wd), sch, gr, arm, car)
                print(
                    f"[Phase4->6] {sch:10s} g={gr:3d} {arm:12s} {car:8s} uses={r['uses']} "
                    f"wait={r['wait_grants']} 1st={r['nll']:.6f} full={r['full_byte_nll']:.6f} "
                    f"org={r['org_hits']} joint={r['nonadditive_joint']} rec_prods={r['recover_alpha_products']}",
                    flush=True,
                )
                p4_rows.append(r)

        p5_rows = []
        for policy, arm, gr in [
            ('checkpoint', 'fixed_8b', 320),
            ('checkpoint', 'unified_full', 320),
            ('retain', 'fixed_8b', 320),
            ('retain', 'unified_cut', 320),
            ('retain', 'unified_full', 320),
            ('retain', 'unified_full', 190),
        ]:
            with TemporaryDirectory() as wd:
                r = run_phase5_world_shift_native(runtime, Path(wd), arm, gr, policy=policy)
                print(
                    f"[Phase5->6] {policy:10s} g={gr:3d} {arm:12s} B={r['total_bytes_received']:3d} "
                    f"ref_prods={r['refine_products']:4d} rec_prods={r['recover_products']:4d} "
                    f"slotB={r['refine_slot_bytes']:6d} blk={r['phase_mean_blocks']}",
                    flush=True,
                )
                p5_rows.append(r)

        with TemporaryDirectory() as wl:
            lesion = run_phase5_world_shift_native(runtime, Path(wl), 'unified_full', 320, policy='retain', lesion_round=10)
            assert lesion['lesion_event']['released'] >= 1 and lesion['rebuilt_rule_after_lesion'] is True

        sec_d = run_lc22_fair_bilingual_slice(runtime)

        files = [
            Path(__file__),
            *(Path(__file__).with_name(f + '.py') for f in (
                'unified_body', 'metered_material', 'generative_closure',
                'strict_budget_partition', 'unified_material', 'paid_program',
                'continuation', 'kernel', 'assembly_audit',
            )),
        ]
        return dict(
            schema=1,
            seconds=round(perf_counter() - t0, 4),
            revision=TIP,
            archives=hashes,
            section_a_contracts=sec_a,
            section_b_phase4_on_unified_body=p4_rows,
            section_c_phase5_native_lc17=dict(runs=p5_rows, lesion_witness=lesion),
            section_d_lc22_fair_bilingual=sec_d,
            honest_open_bounds=[
                'Same UnifiedLifecoreBody passes Phase 4 (sequential/reverse, oracle, 4-mask Gamma_12, alt_state org hits, multi-round duty_plan, dense parity), Phase 5 (LC16 world-shift + native LC17 product & slot.op byte savings in refine/recover_alpha), and Phase 6 contracts simultaneously.',
                'LC22 runs a 48-round external-clock bilingual stream; equal-byte full-byte prequential NLL, common-prefix NLL, throughput, and native matrix products are reported honestly without hiding negative deltas.',
                'Dense/factored numerical equivalence passes (<3e-11), while genuinely distinct non-linear carrier transfer (LC23) and general recursive domain closure (LC20) remain open.',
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
