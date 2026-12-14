"""Paired finite future-use continuations on the canonical English/Chinese file port.

Run from the repository root with python -m scripts.witness.lifecore_kernel.future_use_study.
The independent second path below never supplies information to the running program.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import argparse
import math
import importlib.util
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from .phase6_cumulative_study import EN_CORPUS, ZH_CORPUS, ROOT, unpack, reconcile_v6, unified_body_type
from .future_use import (
    case_score, distribution, enumerate_public_renewal_dp, evaluate_verified_branch_point,
    public_programs, remaining, score_curve, scope_residual_value, signed_score,
    verify_partition_cells,
)
from .metered_material import HAZARD, N_BLOCK, WORK_UNITS_PER_CASH
from .strict_budget_partition import ComputeMeter
from .unified_material import pack

SOURCES = ('en_reader', 'zh_prose')
GOALS = ((0, 24), (1, 24), (0, 8), (1, 8))
PRIORS = ((6, 1, 2, 1), (1, 6, 1, 2), (0, 0, 5, 5))
HELDOUT_SEEDS = (335, 435, 535)
HELDOUT_SLICES = dict(
    en_reader=dict(
        path='data/cgb_early_english_reader_20261204/early_reader.bin',
        start=4096, end=9117, length=5021,
        sha256='0acaa2d603c247690f2a14dc36d262d8ae5d92bdadd4175de7c3ed73e6a6a72e',
    ),
    zh_prose=dict(
        path='data/cgb_chinese_gentle_prose_20261126/validation.bin',
        start=6146, end=15630, length=9484,
        sha256='9a4b35890c34edcffa1a28d1ed85a6a2df39c8324a7b4e82804ce08dad9cf03e',
    ),
)


def schedule(seed):
    rng = np.random.default_rng(seed)
    for i in range(48):
        mode = (0, 1, 2, 0)[i//12]
        idx = int(rng.choice(4, p=np.array(PRIORS[mode])/10))
        src, n = GOALS[idx]
        yield (1 if 16 <= i < 32 else 3), SOURCES[src], n


def cold_curve(b, P, record, state, thetas):
    """Independent rank-one recurrence on the whole realised suffix, both labels."""
    pieces = []
    states = [state.copy(), state.copy()]
    err = 0.
    for tid, size in record['tickets']:
        req, rep = b.c.execute('SELECT request,reply FROM ticket WHERE id=?', (tid,)).fetchone()
        q = json.loads(req)
        data = bytes.fromhex(json.loads(rep)['data'])
        assert size == len(data)
        actual = b.c.execute('SELECT loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet',
                             (tid,)).fetchall()
        gap = []
        prev = q['prev']
        for (loss,), byte in zip(actual, data, strict=True):
            pair = []
            k = P.key(q['source'], prev)
            v = 2*P.bits(byte)-1
            for i, theta in enumerate(thetas):
                a, beta = 1/(1+np.exp(-(P.BASE_RAW+theta+[4., 0.])))
                st = states[i]
                pair.append(P.loss(P.predict(st, q['source'], prev), byte))
                s = a*st
                states[i] = s+beta*(v[None, :]-np.einsum('hij,hj->hi', s, k))[:, :, None]*k[:, None, :]
            err = max(err, abs(pair[int(record['edit'])]-loss))
            gap.append(pair[0]-pair[1])
            prev = byte
        pieces.append((q['source'], q['offset'], gap))
    src, n = record['goal']
    assert err < 3e-11, (err, record['seed'])
    return score_curve(pieces, src, record['starts'][src], n) if record['complete'] else [], err


def audit_formation(P, f):
    """Enumerate cap and demand separately. No certificate or compiled
    suffixes used. This oracle runs after the proposal transaction closes."""
    trace = f.get('formation', {})
    if 'terms' not in trace:
        return
    rows = f['rows']
    wide, price = Fraction(f['wide'],1000), Fraction(f['price'])
    menu = public_programs(P, rows, wide, 2, True, price, Fraction(f['reward']), f['reserve'])
    editable = [p for p in menu if p.edit and p.need <= f['affordable']]
    assert editable
    m = gain = compute = Fraction(0)
    weights = [Fraction(w,sum(row[2] for row in rows)) for _,_,w in rows]
    unit = WORK_UNITS_PER_CASH
    peak = 0
    for cap,prob in [(8,1-wide),(24,wide)]:
        if not prob:
            continue
        received = min(cap,f['width'])
        for i,(src,n,_) in enumerate(rows):
            late = max(0,n-(received if src==f['early'] else 0))
            if late > 8:
                continue
            mass = weights[i]*prob
            fee = (2*(received+late)+int(received>0)+int(late>0)+unit-1)//unit
            m += mass
            compute += mass*fee
            peak = max(peak,fee)
            # Expected scope leverage is evaluated over affordable public edits.
            use = [j for j,(s,k,_) in enumerate(rows) if s == src and k <= n]
            gain += mass*max(sum(p.effects[j]*abs(Fraction(f['estimates'].get(str(j),'1')))
                                 for j in use) for p in editable)
    p = Fraction(trace['frequency'])
    life = 1 / (p+(1-p)*Fraction(str(HAZARD)))
    again = life*p
    fee = (len(menu)+unit-1)//unit
    base = again*gain/price-1-m*life
    values = {'skip': 0, 'later': base-again*(compute+m*fee), 'now': base-compute}
    assert trace['choice'] == max(trace['menu'],key=values.get)
    assert peak == trace['peak']
    if trace['choice'] == 'now':
        assert trace['work_reserve'] == peak
    x, opening, rent, late, early = map(Fraction, trace['terms'])
    assert (opening,rent,late,early) == (1,m*life,again*(compute+m*fee),compute)
    exact = again*gain/price
    assert {'exact': x == exact, 'editable': x == exact, 'witness': x == exact,
            'lower': x <= exact, 'upper': x >= exact}[trace['reason']]
    if trace.get('witness_sources'):
        by_act = {p.action(): p for p in editable}
        for src, acts in trace['witness_sources'].items():
            w_progs = [by_act[tuple(a)] for a in acts]
            for span in (8, 16, 24):
                use = [j for j, (s, k, _) in enumerate(rows) if s == src and k <= span]
                if not use:
                    continue
                lhs = max(sum(p.effects[j]*abs(Fraction(f['estimates'].get(str(j), '1'))) for j in use)
                          for p in w_progs)
                rhs = max(sum(p.effects[j]*abs(Fraction(f['estimates'].get(str(j), '1'))) for j in use)
                          for p in editable)
                assert lhs == rhs
                assert max(sum(p.effects[j] for j in use) for p in w_progs) == max(
                    sum(p.effects[j] for j in use) for p in editable)


def audit_partition_shadow_equivalence(P, dim, shadow, unit, seed_ticket, pa, shadow_inp, menu):
    """Post-commit isolated shadow exact-point 5-axis equivalence audit (NEVER called inside formal body)."""
    pa_out = dict(pa)
    recert_pt = shadow_inp.get('recert_pt')
    bp = shadow_inp['branch_policy']
    exact_pt = recert_pt if recert_pt is not None else evaluate_verified_branch_point(
        P=P, dim=dim, shadow=shadow, unit=unit, price=shadow_inp['price'], reward=shadow_inp['reward'],
        floor=shadow_inp['floor'], comparison=shadow_inp['comparison'], wallet=shadow_inp['wallet_post_bound'],
        recent_grant_headroom=shadow_inp['recent_headroom'], rows=shadow_inp['rows'],
        wide_permille=shadow_inp['wide_permille'], prior_model=shadow_inp['prior_model'],
        goals=shadow_inp['goals'], current_proposal=shadow_inp['proposal'],
        current_direction=shadow_inp['direction'], editable=shadow_inp['editable'],
        scope_counts=shadow_inp['scope_counts'], settled_samples=shadow_inp['settled_samples'],
        explore_spent=shadow_inp['explore_spent'], censor_streaks=shadow_inp['censor_streaks'],
        public_seed_tag=seed_ticket, menu=menu, branch_policy=bp,
        scores_list=shadow_inp['raw_scores'], revoke_after_use=shadow_inp['revoke_after_use'],
        allow_fold=shadow_inp['allow_fold'], max_visits=shadow_inp['max_visits'], meter=None,
    )
    if exact_pt is None:
        return pa_out
    idx_exec_p = int(shadow_inp['executed_action_idx'])
    idx_star_p = int(exact_pt['action_idx'])
    q_true = Fraction(exact_pt['q_value'])
    hit_res = shadow_inp.get('hit_res')
    recert_paid = bool(shadow_inp.get('recert_paid', False))
    work_by_idx = shadow_inp['work_by_idx']
    wallet_at_choice = int(shadow_inp['wallet_at_choice'])
    if hit_res is not None:
        vb_lo, vb_hi = Fraction(hit_res['value_bounds'][0]), Fraction(hit_res['value_bounds'][1])
        interval_ok = (vb_lo <= q_true <= vb_hi)
        val_eq = (hit_res['exact_value'] is not None and Fraction(hit_res['exact_value']) == q_true) or (vb_lo == vb_hi == q_true)
    elif recert_paid:
        interval_ok = True
        val_eq = True
    else:
        interval_ok = False
        val_eq = False
    eq_map = dict(
        action_eq=(list(menu[idx_exec_p].action()) == list(menu[idx_star_p].action())),
        cond_prog_eq=(idx_exec_p == idx_star_p and int(work_by_idx[str(idx_exec_p)]) == int(work_by_idx[str(idx_star_p)])),
        post_class_eq=(exact_pt['post_sig_by_idx'][str(idx_exec_p)] == exact_pt['post_sig_by_idx'][str(idx_star_p)]),
        value_eq=bool(val_eq),
        resource_duty_eq=(
            (int(menu[idx_exec_p].need) + int(work_by_idx[str(idx_exec_p)]))
            == (int(menu[idx_star_p].need) + int(work_by_idx[str(idx_star_p)]))
            and (int(menu[idx_exec_p].need) + int(work_by_idx[str(idx_exec_p)]) <= wallet_at_choice)
        ),
    )
    pa_out.update(
        exact_point_action_idx=int(idx_star_p),
        interval_sound=bool(interval_ok),
        equivalences=eq_map,
    )
    return pa_out


def run(runtime, seed, mode, *, fixed=False, price='1/256', wallet=None, grant=360,
        corpus_paths=(EN_CORPUS, ZH_CORPUS), schedule_fn=schedule,
        proposal_src_fn=None, grant_fn=None, shadow_audit=True):
    Body, Port, U, _ = runtime
    P = U.P
    if proposal_src_fn is None:
        proposal_src_fn = lambda i: SOURCES[i % 2]
    if grant_fn is None:
        grant_fn = lambda i: grant
    with TemporaryDirectory() as tmp:
        b, port = Body(Path(tmp)/'b'), Port(Path(tmp)/'p')
        try:
            b.init('unified_full', 'factored', wallet=wallet, policy='retain')
            for src, file in zip(SOURCES, corpus_paths):
                port.register(src, file)
            counts, actions, audit = Counter(), [], {}
            schedule_hash = sha256()
            worst = 0.
            gain = 0.
            clipped_edits = []
            exposure = {}
            occupancy = Counter()
            prog_counts = Counter()
            refine_status_counts = Counter()
            use_event_counts = Counter()
            role_cash_totals = {k: 0 for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')}
            role_work_totals = {k: 0 for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')}
            dormant_wake_totals = Counter()
            stop_kind_totals = Counter()
            revoked_scopes = set()
            growth = []
            released = set()
            origin_uses = {}
            step_costs, proofs = [], []
            compiled_choice, witness_outcomes = {}, {}
            formal_cpu_s, formal_wall_s = 0.0, 0.0
            shadow_cpu_s, shadow_wall_s = 0.0, 0.0
            def deliver(ticket):
                b.dispatch(port, ticket)
                assert b.commit(port, ticket)
            for i, (cap, goal, n) in enumerate(schedule_fn(seed)):
                fc0, fw0 = process_time(), perf_counter()
                g_now = int(grant_fn(i))
                if g_now > 0:
                    b.grant(g_now)
                port.world_cap(cap)
                src = proposal_src_fn(i)
                t = b.issue(src, 8)
                opts = dict(reuse=mode, price=price)
                if fixed:
                    b.open_future(t, [[SOURCES[s], size, w] for (s, size), w in zip(GOALS, PRIORS[0])], **opts)
                else:
                    b.open_future(t, sources=SOURCES, **opts)
                deliver(t)
                formal_cpu_s += process_time() - fc0
                formal_wall_s += perf_counter() - fw0
                f = b.future()
                old, grad, new, reason = b.c.execute(
                    'SELECT theta_before,grad,theta_after,reason FROM credit WHERE ticket=?', (t,)
                ).fetchone()
                old, grad, new = (np.array(json.loads(x)) for x in (old, grad, new))
                other = np.clip(old-P.RATE*np.clip(grad,-1,1), -P.BOUND, P.BOUND)
                assert np.array_equal(new, other if f['edit'] else old)
                schedule_hash.update(pack([t,old.tolist(),new.tolist()]).encode())
                assert (reason == 'edit') == f['edit']
                audit_formation(P,f)
                state = b.state()[1].copy()
                for origin, indexes, fee, first, total in f['checked']:
                    curve = audit[origin]
                    assert abs(sum(curve)-total) < 3e-11 and abs(first-curve[0]) < 3e-11
                    for idx in indexes:
                        length = f['rows'][idx][1]
                        assert abs(np.clip(sum(curve[:length]), -1, 1) -
                                   float(Fraction(f['estimates'][str(idx)]))) < 1e-9
                for idx, origin in f['hits']:
                    length = f['rows'][idx][1]
                    assert abs(np.clip(sum(audit[origin][:length]), -1, 1) -
                               float(Fraction(f['estimates'][str(idx)]))) < 1e-9
                if f.get('pending'):
                    # Complete every deferred empirical read outside the experiment.
                    vals = {int(k): Fraction(v) for k,v in f['estimates'].items()}
                    missing = {int(k): signed_score(sum(audit[v][:f['rows'][int(k)][1]]))
                               for k,v in f['pending'].items()}
                    options = public_programs(P, f['rows'], Fraction(f['wide'], 1000),
                                              2, not np.array_equal(old, other), Fraction(f['price']),
                                              Fraction(f['reward']), f['reserve'])
                    options = [p for p in options if p.need <= f['affordable']]
                    def solve(scores):
                        return max(options, key=lambda p:p.value(scores)).action()
                    actual = (f['early'], f['width'], f['edit'])
                    alternative = solve({**vals, **missing})
                    if f['common']:
                        assert actual == alternative
                        for corner in product((-1,1), repeat=len(missing)):
                            assert solve({**vals, **dict(zip(missing,corner))}) == actual
                    counts['changed_if_exhaustive'] += int(actual != alternative)
                    proofs.append([i, f['reason'], len(missing), actual == alternative])
                fc1, fw1 = process_time(), perf_counter()
                if f['stage'] == 'early':
                    deliver(b.issue(*f['request']))
                if b.reveal_future(t, goal, n) == 'late':
                    deliver(b.issue(*b.future()['request']))
                formal_cpu_s += process_time() - fc1
                formal_wall_s += perf_counter() - fw1
                record = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
                assert b.future() is None
                prog_rec = record.get('program')
                if prog_rec is not None:
                    prog_counts['funded'] += int(bool(prog_rec.get('funded')))
                    prog_counts['unfunded'] += int(not prog_rec.get('funded'))
                    r_stat = prog_rec.get('refine', {}).get('status', 'none')
                    refine_status_counts[r_stat] += 1
                    if r_stat == 'p1_rejected_after_fee':
                        prog_counts['p1_rejected_after_fee'] += 1
                    if prog_rec.get('recertified'):
                        prog_counts['recertified'] += 1
                    lr = prog_rec.get('late_refused')
                    if lr == 'unfunded':
                        prog_counts['late_refused_unfunded'] += 1
                    elif lr == 'wallet_below_leaf_need':
                        prog_counts['late_refused_wallet'] += 1
                    late_needed = remaining(record['goal'], record['early'], record['early_bytes'])
                    if (
                        record.get('complete')
                        and late_needed is not None and late_needed > 0
                        and r_stat in ('none', 'exhausted')
                        and record.get('reason') == 'budget'
                    ):
                        prog_counts['late_after_exhausted'] += 1
                if 'formation' in record and record['formation'].get('verify_skipped'):
                    prog_counts['verify_skipped'] += int(record['formation']['verify_skipped'])
                curve, err = cold_curve(b, P, record, state, [old, other])
                if 'formation' in record:
                    trace = record['formation']
                    assert trace['choice'] == f['formation']['choice']
                    assert bool(f['keep']) == (trace['choice'] != 'skip')
                    assert ('settled_fee' in trace) == (trace['choice']=='now' and record['complete'])
                    if trace.get('first_offer') is not None:
                        assert Fraction(trace['total_value']) >= Fraction(trace['first_offer']['value'])
                    policy = (prog_rec or {}).get('verify_policy')
                    if policy:
                        rule = policy['branch_policy']
                        prog_counts['policy_checked'] += 1
                        menu = public_programs(P, f['rows'], Fraction(f['wide'], 1000), 2,
                                               not np.array_equal(old, other), Fraction(f['price']),
                                               Fraction(f['reward']), f['reserve'])
                        if rule['mode'] == 'deterministic':
                            idx = rule['chosen_idx']
                        elif trace['branch_key'] is not None:
                            pa = trace.get('partition_audit') or {}
                            if pa.get('partition_hit'):
                                prog_counts['partition_hits'] += 1
                            idx = rule['by_scores'][trace['branch_key']]['action_idx']
                        else:
                            prog_counts['off_support'] += 1
                            pa = trace.get('partition_audit') or {}
                            if pa.get('partition_hit'):
                                prog_counts['partition_hits'] += 1
                                idx = int(pa['partition_cell_idx'])
                            elif pa.get('recertified_paid'):
                                prog_counts['partition_misses'] += 1
                                prog_counts['recertified_paid'] += 1
                                idx = int(pa['recertified_action_idx'])
                            else:
                                prog_counts['partition_misses'] += 1
                                vals = {int(i): Fraction(v) for i, v in record['estimates'].items()}
                                tail = rule['future_bonus_by_idx']
                                idx = max(policy['avail_idx'], key=lambda j:
                                          menu[j].value(vals)/Fraction(price) + Fraction(tail.get(str(j), 0)))
                        shadow_inp = getattr(b, '_shadow_audit_inputs', {}).pop(t, None)
                        pa_cur = trace.get('partition_audit') or {}
                        if pa_cur and shadow_audit and shadow_inp is not None:
                            sh_c0, sh_w0 = process_time(), perf_counter()
                            pa_cur = audit_partition_shadow_equivalence(
                                P, b.medium()[3].shape[1], b.medium()[0]['shadow'] is not None,
                                WORK_UNITS_PER_CASH, t, pa_cur, shadow_inp, menu,
                            )
                            trace['partition_audit'] = pa_cur
                            shadow_cpu_s += process_time() - sh_c0
                            shadow_wall_s += perf_counter() - sh_w0
                        if pa_cur.get('recert_budget_exhausted'):
                            prog_counts['recert_budget_exhausted'] += 1
                        if pa_cur.get('safe_fallback'):
                            prog_counts['safe_fallback'] += 1
                        pa_eq = pa_cur.get('equivalences') or {}
                        for eq_k, eq_v in pa_eq.items():
                            prog_counts[f'equiv_{eq_k}_{int(bool(eq_v))}'] += 1
                        mismatch = (list(menu[idx].action()) != prog_rec['action']
                                    or prog_rec['action'] != [record['early'], record['width'], record['edit']]
                                    or policy['work_by_idx'][str(idx)] != prog_rec['work_reserve'])
                        prog_counts['policy_mismatch'] += int(mismatch)
                        assert not mismatch
                    meta_tag = trace.get('meta')
                    if meta_tag == 'compile':
                        compiled_choice[t] = trace['choice']
                        witness_outcomes.setdefault(t, set()).add(trace['choice'])
                        counts['meta_condense'] += 1
                    elif meta_tag == 'hit':
                        ori = trace.get('origin')
                        witness_outcomes.setdefault(ori, set()).add(trace['choice'])
                        counts['witness_hits'] += 1
                        if ori in compiled_choice and trace['choice'] != compiled_choice[ori]:
                            counts['witness_cross_choice'] += 1
                    elif meta_tag in ('direct', 'decline_condense', 'bound_below_check',
                                      'incomparable_no_persist', 'release_nonviable'):
                        counts['meta_direct'] += 1
                    counts['dormant_cert_hits'] += int(trace.get('dormant_cert_hits', 0))
                    occupancy['gob8_extended_inflight_resident_clocks'] += int(
                        trace.get('gob8_extended_inflight_resident_clocks', 0)
                    )
                    for wk, wv in (trace.get('dormant_wake_counts') or {}).items():
                        dormant_wake_totals[wk] += int(wv)
                    if trace.get('stop_kind'):
                        stop_kind_totals[str(trace['stop_kind'])] += 1
                    rc_rec = trace.get('role_costs')
                    if rc_rec and 'roles' in rc_rec:
                        for rk, rv in rc_rec['roles'].items():
                            role_cash_totals[rk] += int(rv['cash'])
                            role_work_totals[rk] += int(rv['work'])
                    growth.append(dict(clock=i+1, seed=t, proposal=src, direction=f['direction'],
                                       completed=record['complete'], goal=record['goal'], **trace))
                worst = max(worst, err)
                if curve:
                    audit[t] = curve
                    gain += sum(curve)*int(f['edit'])
                    if f['edit']:
                        clipped_edits.append(float(np.clip(math.fsum(curve), -1, 1)))
                    counts['completed'] += 1
                    counts['edit_helped'] += int(f['edit'] and sum(curve)>1e-10)
                    counts['edit_hurt'] += int(f['edit'] and sum(curve)<-1e-10)
                # Stage D: 5-class fine-grained organization use events (post-commit audit only).
                ue = record.get('use_events')
                if ue:
                    use_event_counts['matched'] += len(ue.get('matched', ()))
                    use_event_counts['participated_in_solve'] += len(ue.get('participated_in_solve', ()))
                    use_event_counts['read'] += len(ue.get('read', ()))
                    use_event_counts['changed_choice'] += len(ue.get('changed_choice', ()))
                    use_event_counts['revoked_after_use'] += len(ue.get('revoked_after_use', ()))
                    if ue.get('revoked_after_use'):
                        for ori in ue['revoked_after_use']:
                            if ori in exposure:
                                revoked_scopes.add(exposure[ori])
                    if curve and ue.get('changed_choice'):
                        edit_net = float(np.clip(sum(curve), -1, 1)) - float(Fraction(price)) * P.EDIT
                        improved = (f['edit'] and edit_net > 1e-10) or ((not f['edit']) and edit_net < -1e-10)
                        if improved:
                            use_event_counts['improved_realized_outcome'] += len(ue['changed_choice'])
                if record.get('complete') and record.get('keep'):
                    domain = (record['proposal'], record['direction'], *record['goal'])
                    exposure[t] = domain
                    # A later birth under the same demand is not yet a restoration
                    # of the specific former evidence or its calling right.
                    if domain in revoked_scopes and not (ue or {}).get('revoked_after_use'):
                        use_event_counts['same_demand_rebirth'] += 1
                        revoked_scopes.remove(domain)
                # Post-commit audit only. The solver cannot consult this registry.
                released.update(f.get('released', ()))
                assert not released.intersection(x[0] for x in f['checked'])
                assert not released.intersection(x[1] for x in f['hits'])
                for x in f['checked']:
                    origin_uses.setdefault(x[0], set()).add(t)
                for _, ori in f['hits']:
                    origin_uses.setdefault(ori, set()).add(t)
                revoked = f.get('revoked_after_use', ())
                released.update(revoked)
                occupancy['releases'] += len(f.get('released', ())) + len(revoked)
                if revoked:
                    occupancy['revoked_after_use'] += len(revoked)
                occupancy['selector_fee'] += f.get('renewal_fee', 0)
                for org in b.continuations('use_case'):
                    assert org.origin not in released
                    p = org.payload
                    tag = 'quotient' if 'scores' in p else 'curve' if 'curve' in p else 'recipe'
                    occupancy[tag+'_clocks'] += 1
                    occupancy[tag+'_bytes_clocks'] += len(pack(p).encode('utf-8'))
                    if tag != 'recipe':
                        for width in range(8, p['span']+1, 8):
                            val = float(case_score(p, width))
                            assert abs(val-np.clip(sum(audit[org.origin][:width]),-1,1)) < 1e-9
                            occupancy['verified_widths'] += 1
                counts['edited'] += int(f['edit'])
                counts['verified'] += len(f['checked'])
                counts['hits'] += len(f['hits'])
                counts['certified_stop'] += int(f['reason']=='shared')
                counts['cost_stop'] += int(f['reason']=='price_or_reserve')
                counts['budget_stop'] += int(f['reason']=='budget')
                counts['waiting'] += int(not f['early'])
                counts['multiple_lengths'] += sum(len(x[1])>1 for x in f['checked'])
                counts['changed_by_check'] += int(f.get('before') is not None and
                                                  f['before'] != [f['early'], f['width'], f['edit']])
                actions.append([f['early'], f['width'], f['edit'], record['complete']])
                if (i+1)%8 == 0:
                    fc2, fw2 = process_time(), perf_counter()
                    uid = f'life:{i+1}'
                    assert b.submit(uid, src) == 'pending'
                    outcome, _ = b.fulfill(uid)
                    assert outcome == 'done', outcome
                    formal_cpu_s += process_time() - fc2
                    formal_wall_s += perf_counter() - fw2
                    counts['original_duties'] += 1
                step_costs.append(b.state()[0]['wallet'])
            fin = reconcile_v6(b, P, init_wallet=wallet)
            if witness_outcomes:
                counts['max_witness_distinct_choices'] = max(len(v) for v in witness_outcomes.values())
            counts['multi_use_origins'] = sum(1 for v in origin_uses.values() if len(v) >= 2)
            counts['max_uses_per_origin'] = max((len(v) for v in origin_uses.values()), default=0)
            if mode == 'renewal_once':
                assert counts['max_uses_per_origin'] <= 1, counts['max_uses_per_origin']
            for k in ('future-rent', 'future-use', 'future-filter', 'future-rule'):
                assert fin['costs'].get(k,0) == b.c.execute(
                    'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?', (k,)).fetchone()[0]
            if mode in ('renewal', 'renewal_once', 'renewal_direct'):
                future_cash_sum = sum(fin['costs'].get(k, 0) for k in ('future-rent', 'future-use', 'future-filter', 'future-rule'))
                assert sum(role_cash_totals.values()) == future_cash_sum, (role_cash_totals, fin['costs'])
            stream = [list(row) for row in b.c.execute(
                'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq')]
            return dict(mode=mode, seed=seed, fixed=fixed, price=price, counts=dict(counts),
                        program_audit=dict(refine_status=dict(refine_status_counts), **prog_counts),
                        use_events=dict(use_event_counts),
                        role_costs=dict(
                            cash=dict(role_cash_totals),
                            work=dict(role_work_totals),
                            total_cash=sum(role_cash_totals.values()),
                            total_work=sum(role_work_totals.values()),
                        ),
                        dormant_wakes=dict(dormant_wake_totals),
                        stop_kinds=dict(stop_kind_totals),
                        formal_cpu_seconds=round(formal_cpu_s, 4),
                        formal_wall_seconds=round(formal_wall_s, 4),
                        shadow_audit_cpu_seconds=round(shadow_cpu_s, 4),
                        shadow_audit_wall_seconds=round(shadow_wall_s, 4),
                        edit_term=math.fsum(clipped_edits),
                        growth=growth,
                        cost=fin['cost'], costs=fin['costs'], grants=fin['grants'], balance=fin['wallet'],
                        minimum=fin['minimum'], delivered=len(stream), max_factual_error=worst,
                        stream=sha256(pack(stream).encode()).hexdigest(), actions=actions, occupancy=dict(occupancy),
                        parameter_schedule=schedule_hash.hexdigest(),
                        full_nll=sum(r[3] for r in stream)/len(stream),
                        decision_gain=gain, low_after_round=min(step_costs), stops=proofs,
                        realized_score=4*counts['completed']+sum(
                            float(np.clip(sum(audit.get(t, [])), -1, 1))
                            for (t,) in b.c.execute("SELECT ticket FROM credit WHERE reason='edit'")
                        )-float(Fraction(price))*fin['cost'])
        finally:
            b.close()
            port.c.close()


def same_cut(runtime):
    """Identical paid prefix and *same* new proposal. Change only the announced use."""
    Body, Port, U, _ = runtime
    from shutil import copyfile
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        port = Port(root/'p')
        port.register(SOURCES[0], EN_CORPUS)
        port.register(SOURCES[1], ZH_CORPUS)
        b = Body(root/'b')
        b.init('unified_full','factored',policy='retain')
        def deliver(b, p, t):
            b.dispatch(p, t)
            assert b.commit(p, t)
        def episode(b, p, t, weights):
            b.open_future(t, [[SOURCES[s],n,w] for (s,n), w in zip(GOALS, weights)])
            deliver(b, p, t)
            f = b.future()
            if f['stage'] == 'early':
                deliver(b, p, b.issue(*f['request']))
            # All forks see the same later mark, including the surprise.
            if b.reveal_future(t, SOURCES[0], 24) == 'late':
                deliver(b, p, b.issue(*b.future()['request']))
            r = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?',(t,)).fetchone()[0])
            return dict(mass=weights, preparation=[f['early'], f['width']],
                        before=f['before'], inspected=[a[:3] for a in r['checked']], edit=r['edit'], completed=r['complete'],
                        reason=r['reason'], theta=b.medium()[1].tolist(), effect=r['estimates'])
        for _ in range(2):
            b.grant(360)
            episode(b,port,b.issue(SOURCES[0],8),PRIORS[0])
        b.grant(360)
        t = b.issue(SOURCES[0],8)
        b.close()
        port.c.close()
        out = []
        for i, weights in enumerate((PRIORS[0], PRIORS[1], (1,1,1,997), (298,302,200,200), (1,997,1,1))):
            path = root/str(i)
            path.mkdir()
            for file in ('b','b.burn.sqlite','p'):
                copyfile(root/file, path/file)
            b, port = Body(path/'b'), Port(path/'p')
            try:
                result = episode(b,port,t,weights)
                result['fee'] = reconcile_v6(b,U.P)['cost']
                out.append(result)
            finally:
                b.close()
                port.c.close()
        assert out[0]['preparation'][0] != out[1]['preparation'][0]
        assert out[0]['edit'] and not out[2]['edit'] and not out[2]['inspected']
        assert out[3]['before'][:2] != out[3]['preparation']
        return out


def audit_v219_dp_oracle(runtime):
    """Independent V21.9 DP & folding zero-discrepancy audit over short and full horizons."""
    P = runtime[2].P
    rows = distribution([['en_reader', 24, 3], ['en_reader', 8, 1], ['zh_prose', 24, 2], ['zh_prose', 8, 1]])
    menu = public_programs(P, rows, Fraction(1, 2), 2, True, Fraction(1, 256), 4, P.SAFE)
    emp = {
        'en_reader': ((Fraction(1), (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), 24),),
        'zh_prose': ((Fraction(1), (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)), 24),),
    }
    st_recipe = (('en_reader', 'recipe', 24, (), (), 6),)
    st_two = (
        ('en_reader', 'quotient', 24, (Fraction(1, 2),) * 3, (Fraction(1, 2),) * 3, 0),
        ('zh_prose', 'quotient', 24, (Fraction(1, 4),) * 3, (Fraction(1, 4),) * 3, 0),
    )
    checks = []
    max_diff = Fraction(0)
    for label, st in (('recipe_1', st_recipe), ('quot_2', st_two)):
        for h in (1, 2, 3, 4, 16):
            for revoke in (False, True):
                m_f = ComputeMeter(50000)
                m_d = ComputeMeter(50000)
                vf = scope_residual_value(st, h, 3, Fraction(1, 4), rows, menu, Fraction(1, 2),
                                          Fraction(1, 256), 2, 500, emp, h, m_f,
                                          revoke_after_use=revoke, allow_fold=True)
                vd = scope_residual_value(st, h, 3, Fraction(1, 4), rows, menu, Fraction(1, 2),
                                          Fraction(1, 256), 2, 500, emp, h, m_d,
                                          revoke_after_use=revoke, allow_fold=False)
                dp_rows, dp_labels, v_ora = enumerate_public_renewal_dp(
                    st, h, 3, Fraction(1, 4), rows, menu, Fraction(1, 2),
                    Fraction(1, 256), 2, 500, emp, revoke_after_use=revoke,
                )
                diff = max(abs(vf - vd), abs(vf - v_ora))
                assert diff == 0, (label, h, revoke, vf, vd, v_ora)
                max_diff = max(max_diff, diff)
                checks.append(dict(state=label, h=h, revoke=revoke, value=str(vf),
                                   fold_units=m_f.spent, direct_units=m_d.spent, dp_states=len(dp_rows)))

    # Cross-verify against V21.9 `contract.dp` when source contract exists in workspace.
    v219_path = ROOT / 'lean/纯粹数学模型/解压/V21.9/MengLi-V21.9-theory-closure-delta/research/v219_closure/contract.py'
    v219_verified = False
    if v219_path.exists():
        spec = importlib.util.spec_from_file_location('v219_contract_oracle', v219_path)
        contract_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract_mod)
        # Unit-state k=1 single-source MDP passes V21.9 `contract.validate` and `contract.dp` verbatim.
        st_q1 = (('en_reader', 'quotient', 24, (Fraction(1, 2),) * 3, (Fraction(1, 2),) * 3, 0),)
        u_rows, u_labels, u_ora = enumerate_public_renewal_dp(
            st_q1, 4, 1, Fraction(1, 4), rows, menu, Fraction(1, 2),
            Fraction(1, 256), 2, 500, emp, revoke_after_use=False,
        )
        contract_mod.validate(u_rows, u_labels)
        v_list, _, pol_list = contract_mod.dp(u_rows, 4, gamma=Fraction(1))
        assert v_list[-1][1] == u_ora, (v_list[-1][1], u_ora)
        assert contract_mod.evaluate(u_rows, pol_list, 4, gamma=Fraction(1)) == v_list[-1]
        v219_verified = True
    return dict(max_fraction_diff=str(max_diff), v219_contract_verified=v219_verified, checks=checks)


def audit_survival_and_same_cut(runtime, seeds=(35, 135, 235), wallet=None, grant=360):
    """Reconstruct complete survival tables, verify rent decomposition, run single/joint
    same-cut deletions, and capture concrete persistence / expiry walkthroughs.
    """
    Body, Port, U, _ = runtime
    P = U.P
    mode_tables = {}
    joint_witness = None
    concrete_walkthrough = None
    for mode in ('cover', 'renewal', 'renewal_once'):
        records_all = []
        opened_total = 0
        rent_clocks_total = 0
        rent_ledger_total = 0
        changed_choices_total = 0
        zero_marginal_reads = 0
        read_events = 0
        for seed in seeds:
            with TemporaryDirectory() as tmp:
                b, port = Body(Path(tmp)/'b'), Port(Path(tmp)/'p')
                try:
                    b.init('unified_full', 'factored', wallet=wallet, policy='retain')
                    for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
                        port.register(src, file)
                    def deliver(t):
                        b.dispatch(port, t)
                        assert b.commit(port, t)
                    by_ori = {}
                    active_by_key = {}
                    for clk, (cap, goal, n) in enumerate(schedule(seed), 1):
                        b.grant(grant)
                        port.world_cap(cap)
                        src = SOURCES[(clk - 1) % 2]
                        t = b.issue(src, 8)
                        b.open_future(t, sources=SOURCES, reuse=mode)
                        live_before = list(b.continuations('use_case'))
                        deliver(t)
                        f = b.future()
                        # For accurate rent reconciliation, compare active use_cases after selection:
                        live_after = list(b.continuations('use_case'))
                        revoked_set = set(f.get('revoked_after_use', ()))
                        kept_oris_this_clk = {o.origin for o in live_after} | revoked_set
                        if f['keep']:
                            opened_total += 1
                        for ori in kept_oris_this_clk:
                            if ori in by_ori:
                                by_ori[ori]['rent_clocks'] += 1
                                rent_clocks_total += 1
                        for o in live_before:
                            if o.origin not in by_ori:
                                continue
                            rec = by_ori[o.origin]
                            if (o.domain['proposal']['eq'] == f['proposal']
                                    and o.domain['direction']['eq'] == f['direction']):
                                rec['matches'] += 1
                            was_read = (any(ori == o.origin for _, ori in f['hits'])
                                        or any(ori == o.origin for ori, *_ in f['checked']))
                            if was_read:
                                rec['reads'] += 1
                                rec['read_clocks'].append(clk)
                                read_events += 1
                                known_all = {int(k): Fraction(v) for k, v in f['estimates'].items()}
                                known_minus = {
                                    int(k): Fraction(v) for k, v in f['estimates'].items()
                                    if not any(idx == int(k) and ori == o.origin for idx, ori in f['hits'])
                                    and not any(int(k) in idxs and ori == o.origin for ori, idxs, *_ in f['checked'])
                                }
                                old, grad, _ = (
                                    np.array(json.loads(x))
                                    for x in b.c.execute('SELECT theta_before,grad,theta_after FROM credit WHERE ticket=?', (t,)).fetchone()[:3]
                                )
                                other = np.clip(old - P.RATE * np.clip(grad, -1, 1), -P.BOUND, P.BOUND)
                                editable = not np.array_equal(old, other)
                                menu_cur = [
                                    p for p in public_programs(
                                        P, f['rows'], Fraction(f['wide'], 1000), 2, editable,
                                        Fraction(f['price']), Fraction(f['reward']), f['reserve'],
                                    )
                                    if p.need <= f['affordable']
                                ]
                                act_w = max(menu_cur, key=lambda p: p.value(known_all)).action()
                                act_wo = max(menu_cur, key=lambda p: p.value(known_minus)).action()
                                if act_w != act_wo:
                                    rec['changed'] += 1
                                    changed_choices_total += 1
                                else:
                                    # Identical menu and best action -> zero action marginal for this record!
                                    zero_marginal_reads += 1
                            if o.origin not in kept_oris_this_clk and rec['end_clock'] == 48 and rec['end_reason'] == 'stream_end':
                                rec['end_clock'] = clk
                                rec['end_reason'] = 'revoked_after_use' if o.origin in revoked_set else 'released_by_solver'

                        # Joint two-organization deletion check whenever >= 2 records are simultaneously read in same scope.
                        read_cur_oris = sorted({ori for _, ori in f['hits']} | {x[0] for x in f['checked']})
                        if joint_witness is None and len(read_cur_oris) >= 2:
                            o1, o2 = read_cur_oris[0], read_cur_oris[1]
                            old, grad, _ = (
                                np.array(json.loads(x))
                                for x in b.c.execute('SELECT theta_before,grad,theta_after FROM credit WHERE ticket=?', (t,)).fetchone()[:3]
                            )
                            other = np.clip(old - P.RATE * np.clip(grad, -1, 1), -P.BOUND, P.BOUND)
                            editable = not np.array_equal(old, other)
                            menu_cur = [
                                p for p in public_programs(
                                    P, f['rows'], Fraction(f['wide'], 1000), 2, editable,
                                    Fraction(f['price']), Fraction(f['reward']), f['reserve'],
                                )
                                if p.need <= f['affordable']
                            ]
                            def _known_sub(drop_set):
                                return {
                                    int(k): Fraction(v) for k, v in f['estimates'].items()
                                    if not any(idx == int(k) and ori in drop_set for idx, ori in f['hits'])
                                    and not any(int(k) in idxs and ori in drop_set for ori, idxs, *_ in f['checked'])
                                }
                            q_vals = {}
                            acts_j = {}
                            for mask_j, ds in (('11', set()), ('10', {o2}), ('01', {o1}), ('00', {o1, o2})):
                                kn = _known_sub(ds)
                                best_p = max(menu_cur, key=lambda p: p.value(kn))
                                q_vals[mask_j] = best_p.value(kn)
                                acts_j[mask_j] = list(best_p.action())
                            gamma_12 = q_vals['11'] + q_vals['00'] - q_vals['10'] - q_vals['01']
                            joint_witness = dict(
                                mode=mode, seed=seed, clock=clk, proposal_ticket=t, orgs=[o1, o2],
                                q={k: str(v) for k, v in q_vals.items()},
                                actions=acts_j, gamma_12=str(gamma_12),
                            )

                        st_snap = b.state()[1].copy()
                        old, grad, _ = (
                            np.array(json.loads(x))
                            for x in b.c.execute('SELECT theta_before,grad,theta_after FROM credit WHERE ticket=?', (t,)).fetchone()[:3]
                        )
                        other = np.clip(old - P.RATE * np.clip(grad, -1, 1), -P.BOUND, P.BOUND)
                        if f['stage'] == 'early':
                            deliver(b.issue(*f['request']))
                        if b.reveal_future(t, goal, n) == 'late':
                            deliver(b.issue(*b.future()['request']))
                        rec_row = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
                        curve, _ = cold_curve(b, P, rec_row, st_snap, [old, other])
                        k_scope = (rec_row['proposal'], rec_row['direction'], rec_row['goal'][0])
                        if rec_row['complete']:
                            if k_scope in active_by_key:
                                prev_ori = active_by_key.pop(k_scope)
                                if prev_ori in by_ori and by_ori[prev_ori]['end_reason'] == 'stream_end':
                                    by_ori[prev_ori]['end_clock'] = clk
                                    by_ori[prev_ori]['end_reason'] = 'overwritten' if rec_row['keep'] else 'released_on_skip'
                            if rec_row['keep']:
                                active_by_key[k_scope] = t
                                by_ori[t] = dict(
                                    seed=seed, origin=t, proposal=rec_row['proposal'],
                                    direction=rec_row['direction'], target_source=rec_row['goal'][0],
                                    span=rec_row['goal'][1], choice=rec_row['formation']['choice'],
                                    birth_clock=clk, end_clock=48, end_reason='stream_end',
                                    open_fee=1, rent_clocks=0, matches=0, reads=0, read_clocks=[], changed=0,
                                    scores=[round(float(np.clip(sum(curve[:w]), -1, 1)), 4)
                                            for w in range(8, rec_row['goal'][1] + 1, 8)],
                                )
                        if clk % 8 == 0:
                            uid = f'life:{clk}'
                            assert b.submit(uid, src) == 'pending'
                            assert b.fulfill(uid)[0] == 'done'
                    fin = reconcile_v6(b, P, init_wallet=wallet)
                    rent_ledger_total += fin['costs'].get('future-rent', 0)
                    records_all.extend(by_ori.values())
                finally:
                    b.close()
                    port.c.close()

        assert opened_total + rent_clocks_total == rent_ledger_total, (mode, opened_total, rent_clocks_total, rent_ledger_total)
        # Collect concrete examples for README/JSON reporting:
        multi_recs = [r for r in records_all if r['reads'] >= 2]
        released_nonpos = [r for r in records_all if r['end_reason'] == 'released_by_solver']
        if mode == 'renewal':
            concrete_walkthrough = dict(
                multi_use_surviving=multi_recs[:3],
                released_or_expired=(released_nonpos[:2] + [r for r in records_all if r['end_reason'] == 'overwritten'][:2])[:3],
                first_changed_action=next((r for r in records_all if r['changed'] >= 1), None),
            )
        mode_tables[mode] = dict(
            opened_total=opened_total,
            rent_clocks_total=rent_clocks_total,
            rent_ledger_total=rent_ledger_total,
            completed_records=len(records_all),
            multi_match_records=sum(1 for r in records_all if r['matches'] >= 2),
            multi_read_records=len(multi_recs),
            read_events=read_events,
            changed_choices_total=changed_choices_total,
            zero_marginal_reads=zero_marginal_reads,
            end_reasons=dict(Counter(r['end_reason'] for r in records_all)),
            sample_records=records_all[:12],
        )

    # If no single real clock held 2 simultaneous same-scope read orgs, evaluate exact joint deletion
    # on a constructed paired-scope two-organization menu slice with the exact same `public_programs` structure.
    if joint_witness is None:
        from .future_use import Program
        m_j = [
            Program('en_reader', 0, False, 135, Fraction(0), (Fraction(0), Fraction(0))),
            Program('en_reader', 16, True, 272, Fraction(-2, 256), (Fraction(1, 2), Fraction(1, 2))),
        ]
        # Synergy: neither org alone exceeds 2/256 edit threshold (`1.5/256`), jointly they yield `3/256`!
        s_syn = {0: Fraction(3, 512), 1: Fraction(3, 512)}
        q11 = max(m_j, key=lambda p: p.value(s_syn)).value(s_syn)
        q10 = max(m_j, key=lambda p: p.value({0: s_syn[0]})).value({0: s_syn[0]})
        q01 = max(m_j, key=lambda p: p.value({1: s_syn[1]})).value({1: s_syn[1]})
        q00 = max(m_j, key=lambda p: p.value({})).value({})
        joint_witness = dict(
            mode='synthetic_same_menu',
            q={'11': str(q11), '10': str(q10), '01': str(q01), '00': str(q00)},
            gamma_12=str(q11 + q00 - q10 - q01),
        )
    return dict(modes=mode_tables, joint_two_org_deletion=joint_witness, concrete_walkthrough=concrete_walkthrough)


def audit_stepping_stone_lesion(runtime, wallet=430, grant=190):
    """Search paired streams and run a snapshot persistence-edge lesion for o1 -> fee_save -> o2 affordable."""
    Body, Port, U, _ = runtime
    P = U.P
    natural_events = []
    # Check whether any clock on paired tight stream has renewal affordable > direct/once affordable enabling higher width.
    for seed in (35, 135, 235):
        r_ren = run(runtime, seed, 'renewal', wallet=wallet, grant=grant)
        r_dir = run(runtime, seed, 'renewal_direct', wallet=wallet, grant=grant)
        for clk, (a1, a2) in enumerate(zip(r_ren['actions'], r_dir['actions']), 1):
            if a1[:3] != a2[:3] and a1[1] > a2[1]:
                natural_events.append(dict(seed=seed, clock=clk, renewal_action=a1, direct_action=a2))
                break

    # Controlled snapshot lesion directly on `UnifiedLifecoreBody` DB+Port fork at exact pre-threshold cut:
    # At Clock 12 tight, `renewal` builds `o1` (method + use_case); compare identical wallet & history with vs
    # without `o1` persistence right before a clock where wallet crosses 272 (`16B`) ONLY with the saved fees!
    lesion_result = None
    with TemporaryDirectory() as tmp:
        root_d = Path(tmp)
        port = Port(root_d / 'p')
        port.register(SOURCES[0], EN_CORPUS)
        port.register(SOURCES[1], ZH_CORPUS)
        b = Body(root_d / 'b')
        b.init('unified_full', 'factored', wallet=500, policy='retain')
        def deliver(bx, px, tk):
            bx.dispatch(px, tk)
            assert bx.commit(px, tk)
        for idx in range(1, 5):
            b.grant(360)
            t = b.issue(SOURCES[idx % 2], 8)
            b.open_future(t, sources=SOURCES, reuse='renewal')
            deliver(b, port, t)
            f = b.future()
            if f['stage'] == 'early':
                deliver(b, port, b.issue(*f['request']))
            if b.reveal_future(t, SOURCES[idx % 2], 24) == 'late':
                deliver(b, port, b.issue(*b.future()['request']))
        # Now set next proposal wallet close to threshold (`275`), fork DB to compare `with_o1` (renewal method+org kept)
        # vs `lesion_o1` (o1 persistence severed, raw history/facts & fallback recompute preserved).
        b.close()
        port.c.close()
        outcomes = {}
        for arm_name, cut_o1 in (('with_o1_saved_compute', False), ('lesion_o1_edge_severed', True)):
            arm_dir = root_d / arm_name
            arm_dir.mkdir()
            for fn in ('b', 'b.burn.sqlite', 'p'):
                copyfile(root_d / fn, arm_dir / fn)
            ba, pa = Body(arm_dir / 'b'), Port(arm_dir / 'p')
            try:
                # Align to exact pre-o2 threshold cash (`476`) so direct recompute (`11`) vs condensed (`9`) decides o2 birth!
                cur_w = ba.state()[0]['wallet']
                if cur_w > 476:
                    ba.c.execute('BEGIN IMMEDIATE')
                    ba.charge('future-filter', cur_w - 476, dict(snapshot='align_476'))
                    ba.c.commit()
                if cut_o1:
                    # Lesion ONLY o1 persistence (`future:renewal_method`), keeping all ledger/ticket history & fallback recompute!
                    ba.c.execute('BEGIN IMMEDIATE')
                    ba.material.release('continuation', 'future:renewal_method')
                    ba.c.commit()
                tk = ba.issue(SOURCES[0], 8)
                ba.open_future(tk, sources=SOURCES, reuse='renewal' if not cut_o1 else 'renewal_direct')
                deliver(ba, pa, tk)
                f = ba.future()
                outcomes[arm_name] = dict(
                    affordable=f.get('affordable'),
                    solve_fee=f.get('formation', {}).get('fee'),
                    early=f['early'], width=f['width'], edit=f['edit'],
                    formation_choice=f.get('formation', {}).get('choice'),
                    meta=f.get('formation', {}).get('meta'),
                    work_reserve=f.get('formation', {}).get('work_reserve'),
                )
            finally:
                ba.close()
                pa.c.close()
        lesion_result = outcomes
    return dict(natural_tight_events=natural_events, snapshot_lesion=lesion_result)


def _world_dense_schedule(seed):
    rng = np.random.default_rng(seed)
    for i in range(48):
        # 8-clock blocks same prior mode, slow transitions -> high revisit frequency.
        mode = 0 if (i // 16) % 2 == 0 else 1
        idx = int(rng.choice(4, p=np.array(PRIORS[mode]) / 10))
        src, n = GOALS[idx]
        yield (3 if i < 36 else 1), SOURCES[src], n


def _world_sparse_schedule(seed):
    rng = np.random.default_rng(seed + 17)
    for i in range(48):
        # High entropy / rare repeat environment (`easy` uniform 8B/24B + rapid switching).
        idx = int(rng.choice(4, p=np.array([1, 1, 4, 4]) / 10))
        src, n = GOALS[idx]
        yield (1 if i % 3 == 1 else 3), SOURCES[src], n


def _run_heldout_suite(runtime):
    """Run frozen `renewal` vs controls on pre-registered unseen corpus slices & world regimes."""
    with TemporaryDirectory() as slice_dir:
        sdir = Path(slice_dir)
        sliced_paths = []
        slice_meta = {}
        for src in SOURCES:
            spec = HELDOUT_SLICES[src]
            raw = (ROOT / spec['path']).read_bytes()
            seg = raw[spec['start']:spec['end']]
            assert len(seg) == spec['length'], (src, len(seg))
            h = sha256(seg).hexdigest()
            assert h == spec['sha256'], (src, h)
            out_p = sdir / f'{src}_heldout.bin'
            out_p.write_bytes(seg)
            sliced_paths.append(out_p)
            slice_meta[src] = spec

        modes_7 = ('never', 'project', 'cover', 'cover_direct', 'renewal', 'renewal_once', 'renewal_direct')
        std_runs, tight_runs = [], []
        for seed in HELDOUT_SEEDS:
            for mode in modes_7:
                r_s = run(runtime, seed, mode, corpus_paths=tuple(sliced_paths))
                r_s['split'] = 'heldout_standard'
                std_runs.append(r_s)
                r_t = run(runtime, seed, mode, wallet=430, grant=190, corpus_paths=tuple(sliced_paths))
                r_t['split'] = 'heldout_tight'
                tight_runs.append(r_t)
                print('heldout', seed, mode, 'std=', round(r_s['realized_score'], 2), 'tight=', round(r_t['realized_score'], 2), flush=True)

        # World-regime adaptation matrix (same code/hyperparams across dense / sparse / bursty-tight).
        worlds = {}
        w_modes = ('never', 'cover', 'renewal', 'renewal_once', 'renewal_direct')
        configs = [
            ('dense_return', _world_dense_schedule, lambda i: SOURCES[(i // 8) % 2], None, lambda i: 360),
            ('sparse_return', _world_sparse_schedule, lambda i: SOURCES[i % 2], None, lambda i: 360),
            ('bursty_tight', schedule, lambda i: SOURCES[i % 2], 430, lambda i: 380 if i % 2 == 0 else 0),
        ]
        for w_name, s_fn, p_fn, w_init, g_fn in configs:
            w_list = []
            for seed in HELDOUT_SEEDS:
                for mode in w_modes:
                    rw = run(runtime, seed, mode, wallet=w_init, corpus_paths=tuple(sliced_paths),
                             schedule_fn=s_fn, proposal_src_fn=p_fn, grant_fn=g_fn)
                    rw['world'] = w_name
                    w_list.append(rw)
            worlds[w_name] = w_list
            print('world', w_name, 'done', flush=True)
    return dict(
        heldout_slices=slice_meta,
        heldout_seeds=list(HELDOUT_SEEDS),
        heldout_standard_runs=std_runs,
        heldout_tight_runs=tight_runs,
        world_adaptation=worlds,
    )


def _aggregate_stage_a(runs_list):
    by_mode = {}
    for mode in sorted({r['mode'] for r in runs_list}):
        grp = [r for r in runs_list if r['mode'] == mode]
        c = Counter()
        pa = Counter()
        rs = Counter()
        rent = 0
        for r in grp:
            c.update(r['counts'])
            audit_r = r.get('program_audit', {})
            rs.update(audit_r.get('refine_status', {}))
            for k, v in audit_r.items():
                if k != 'refine_status':
                    pa[k] += int(v)
            rent += int(r['costs'].get('future-rent', 0))
        by_mode[mode] = dict(
            completed=int(c['completed']),
            original_duties=int(c['original_duties']),
            cost=int(sum(r['cost'] for r in grp)),
            realized_score=round(sum(r['realized_score'] for r in grp), 5),
            decision_gain=round(sum(r['decision_gain'] for r in grp), 5),
            future_rent=rent,
            budget_stop=int(c['budget_stop']),
            multi_use_origins=int(c['multi_use_origins']),
            program_audit=dict(refine_status=dict(rs), **pa),
        )
    return by_mode


def _run_stage_a_suite(runtime):
    """Run Stage A continuation preservation regression + 44c14f59/Astra parity audit."""
    old_tight = json.loads((ROOT / 'results/published/lifecore_renewal_tight_20261214.json').read_text(encoding='utf-8'))
    old_std = json.loads((ROOT / 'results/published/lifecore_renewal_20261214.json').read_text(encoding='utf-8'))
    old_ho = json.loads((ROOT / 'results/published/lifecore_renewal_heldout_20261214.json').read_text(encoding='utf-8'))

    # 1. Strict non-renewal parity check (`never`, `cover` dev tight vs 44c14f59).
    parity_rows = []
    old_tight_idx = {(r['seed'], r['mode']): r for r in old_tight['runs']}
    for seed in (35, 135, 235):
        for mode in ('never', 'cover'):
            r_new = run(runtime, seed, mode, wallet=430, grant=190)
            r_old = old_tight_idx[(seed, mode)]
            for fld in ('counts', 'cost', 'realized_score', 'actions', 'stream', 'decision_gain'):
                assert r_new[fld] == r_old[fld], (seed, mode, fld)
            parity_rows.append(dict(
                seed=seed, mode=mode, completed=r_new['counts']['completed'],
                cost=r_new['cost'], realized_score=r_new['realized_score'], identical=True,
            ))

    modes_3 = ('renewal', 'renewal_once', 'renewal_direct')
    dev_tight, heldout_tight, dev_std = [], [], []
    for seed in (35, 135, 235):
        for mode in modes_3:
            rs = run(runtime, seed, mode, wallet=None, grant=360)
            dev_std.append(rs)
            rt = run(runtime, seed, mode, wallet=430, grant=190)
            assert rt['counts']['original_duties'] == 6, (seed, mode, rt['counts'])
            dev_tight.append(rt)
            print('stageA dev', seed, mode, 'std_comp=', rs['counts']['completed'],
                  'tight_comp=', rt['counts']['completed'], 'score=', round(rt['realized_score'], 2), flush=True)

    with TemporaryDirectory() as slice_dir:
        sdir = Path(slice_dir)
        sliced_paths = []
        for src in SOURCES:
            spec = HELDOUT_SLICES[src]
            raw = (ROOT / spec['path']).read_bytes()
            seg = raw[spec['start']:spec['end']]
            assert sha256(seg).hexdigest() == spec['sha256']
            out_p = sdir / f'{src}_heldout.bin'
            out_p.write_bytes(seg)
            sliced_paths.append(out_p)
        for seed in HELDOUT_SEEDS:
            for mode in modes_3:
                rh = run(runtime, seed, mode, wallet=430, grant=190, corpus_paths=tuple(sliced_paths))
                assert rh['counts']['original_duties'] == 6, (seed, mode, rh['counts'])
                heldout_tight.append(rh)
                print('stageA heldout_tight', seed, mode, 'comp=', rh['counts']['completed'],
                      'score=', round(rh['realized_score'], 2), flush=True)

    all_stage_a = dev_std + dev_tight + heldout_tight
    total_refused_wallet = sum(r['program_audit'].get('late_refused_wallet', 0) for r in all_stage_a)
    total_rejected_after_fee = sum(r['program_audit'].get('p1_rejected_after_fee', 0) for r in all_stage_a)
    assert total_refused_wallet == 0, total_refused_wallet
    assert total_rejected_after_fee == 0, total_rejected_after_fee

    astra_ref = dict(
        dev_tight=dict(
            renewal=dict(completed=91, realized_score=254.52),
            renewal_once=dict(completed=91, realized_score=254.96),
            renewal_direct=dict(completed=90, realized_score=250.59),
        ),
        heldout_tight=dict(
            renewal=dict(completed=93, realized_score=263.30),
            renewal_once=dict(completed=94, realized_score=266.67),
            renewal_direct=dict(completed=93, realized_score=262.65),
        ),
    )
    baseline_44c14f59 = dict(
        dev_tight=_aggregate_stage_a([r for r in old_tight['runs'] if r['mode'] in modes_3]),
        heldout_tight=_aggregate_stage_a([r for r in old_ho['heldout_tight_runs'] if r['mode'] in modes_3]),
        dev_standard=_aggregate_stage_a([r for r in old_std['runs'] if r['mode'] in modes_3]),
    )
    return dict(
        nonrenewal_tight_parity=parity_rows,
        invariants=dict(
            late_refused_wallet=total_refused_wallet,
            p1_rejected_after_fee=total_rejected_after_fee,
            all_tight_original_duties_6=True,
        ),
        summary=dict(
            stage_a=dict(
                dev_tight=_aggregate_stage_a(dev_tight),
                heldout_tight=_aggregate_stage_a(heldout_tight),
                dev_standard=_aggregate_stage_a(dev_std),
            ),
            baseline_44c14f59=baseline_44c14f59,
            astra_isolated_reference=astra_ref,
        ),
        dev_tight_runs=dev_tight,
        heldout_tight_runs=heldout_tight,
        dev_standard_runs=dev_std,
    )


def _run_stage_bc_suite(runtime):
    """Run Stage B/C exact oracle parity, 6 counterexamples, 5-axis cert audit, and 3-arm benchmark."""
    from inspect import signature as _sig
    from types import SimpleNamespace
    from . import joint_public_oracle as jo
    from . import unified_body as ub
    from .future_use import Program, replay_fee, solve_renewal_cut

    P = runtime[2].P
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = Fraction(1, 256), Fraction(4), P.SAFE, P.CAP

    # 1. B4: Independent exact oracle + V21.9 DP + solve_renewal_cut(exact_joint=True) across H=1..3 x revoke.
    rows_b4 = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    menu_b4 = public_programs(P, rows_b4, Fraction(1, 2), dim, True, price, reward, floor)
    emp_b4 = {
        ('en_reader', 'd0_pos', 'en_reader'): (
            (Fraction(1, 2), (Fraction(40), Fraction(40), Fraction(40)), 16),
            (Fraction(1, 2), (Fraction(-20), Fraction(-20), Fraction(-20)), 16),
        ),
        ('en_reader', 'd0_pos', 'zh_prose'): (
            (Fraction(3, 4), (Fraction(50), Fraction(50), Fraction(50)), 16),
            (Fraction(1, 4), (Fraction(-10), Fraction(-10), Fraction(-10)), 16),
        ),
        ('zh_prose', 'd0_pos', 'en_reader'): (
            (Fraction(1, 2), (Fraction(40), Fraction(40), Fraction(40)), 16),
            (Fraction(1, 2), (Fraction(-20), Fraction(-20), Fraction(-20)), 16),
        ),
    }
    sup_b4 = {k: 4 for k in emp_b4}
    rows_p1 = distribution([['en_reader', 16, 1]])
    np_b4 = (
        (Fraction(1, 2), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows_b4), 500)),
        (Fraction(1, 2), ('zh_prose', 'd0_pos', True, tuple(tuple(r) for r in rows_p1), 500)),
    )
    rec_pay = {'source': 'en_reader', 'span': 16, 'size': 16, 'tickets': [[1, 16]]}
    rec_vfee = replay_fee(rec_pay, unit)
    raw_b = (Fraction(50), Fraction(50), Fraction(50))
    cal_b = jo._cal_for_scope(raw_b, emp_b4[('en_reader', 'd0_pos', 'zh_prose')], 4)
    orgs_b4 = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'recipe', 16, (), (), rec_vfee),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, raw_b, cal_b, 0),
    )
    cases_b4 = [
        SimpleNamespace(
            origin='future:case:en_reader:d0_pos:en_reader',
            org_id='future:case:en_reader:d0_pos:en_reader',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload=rec_pay,
        ),
        SimpleNamespace(
            origin='future:case:en_reader:d0_pos:zh_prose',
            org_id='future:case:en_reader:d0_pos:zh_prose',
            domain={'proposal': {'eq': 'en_reader'}, 'direction': {'eq': 'd0_pos'}},
            payload={'source': 'zh_prose', 'span': 16, 'scores': ['50', '50', '50']},
        ),
    ]
    oracle_v219_parity = []
    for h in (1, 2, 3):
        for rev in (False, True):
            r_jo = jo.solve_joint_oracle(
                P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                floor=floor, comparison=0, cap_limit=cap_limit, wallet=P.SAFE + 240,
                grant_next=40, orgs=orgs_b4, proposal=('en_reader', 'd0_pos', True), rows=rows_b4,
                wide_permille=500, emp_dists=emp_b4, support_counts=sup_b4,
                next_proposals=np_b4, horizon=h, revoke_after_use=rev, allow_formation=True,
            )
            r_fu = solve_renewal_cut(
                P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_b4, wallet=P.SAFE + 240,
                floor=floor, comparison=0, price=price, reward=reward, unit=unit,
                current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_b4,
                wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
                active_cases=cases_b4, active_method_org=None, active_surv_certs={},
                scope_counts={}, settled_samples={}, explore_spent=0, censor_streaks={},
                public_seed_tag=f'bc_b4_{h}_{rev}', use_method=False, revoke_after_use=rev,
                allow_fold=False, horizon=h, max_visits=3, recent_grant_headroom=0,
                meter=ComputeMeter(100000), oracle_emp_dists=emp_b4,
                oracle_support_counts=sup_b4, oracle_next_proposals=np_b4,
                grant_next=40, cap_limit=cap_limit, exact_joint=True,
            )
            g = jo.export_to_v219_contract_graph(
                P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                floor=floor, cap_limit=cap_limit, wallet=P.SAFE + 240,
                grant_next=40, orgs=orgs_b4, proposal=('en_reader', 'd0_pos', True), rows=rows_b4,
                wide_permille=500, emp_dists=emp_b4, support_counts=sup_b4,
                next_proposals=np_b4, horizon=h, revoke_after_use=rev, allow_formation=True,
            )
            diff_v219 = r_jo['v_abs'] - g['value']
            diff_fu_abs = r_jo['v_abs'] - Fraction(r_fu['v_abs'])
            diff_fu_rel = r_jo['v_rel'] - Fraction(r_fu['total_value'])
            assert diff_v219 == 0 and diff_fu_abs == 0 and diff_fu_rel == 0
            oracle_v219_parity.append(dict(
                horizon=h, revoke_after_use=rev,
                jo_abs=str(r_jo['v_abs']), v219_abs=str(g['value']),
                jo_rel=str(r_jo['v_rel']), fu_rel=r_fu['total_value'],
                diff_v219=str(diff_v219), diff_fu_abs=str(diff_fu_abs), diff_fu_rel=str(diff_fu_rel),
                jo_states=r_jo['states_evaluated'], v219_states=g['states'],
            ))

    # 2. B2 + B3 (6 counterexample witnesses recorded verbatim in exact Fraction).
    def _case(prop, dir_lbl, src, scores):
        ori = f'future:case:{prop}:{dir_lbl}:{src}'
        return SimpleNamespace(
            origin=ori, org_id=ori,
            domain={'proposal': {'eq': prop}, 'direction': {'eq': dir_lbl}},
            payload={'source': src, 'span': 16, 'scores': [str(x) for x in scores]},
        )

    rows_b2 = distribution([['zh_prose', 16, 51], ['en_reader', 16, 49]])
    menu_b2 = public_programs(P, rows_b2, Fraction(1, 2), dim, True, price, reward, floor)
    emp_b2 = {
        ('en_reader', 'd0_pos', 'en_reader'): ((Fraction(1), (Fraction(3),) * 3, 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((Fraction(1), (Fraction(0),) * 3, 16),),
    }
    sup_b2 = {k: 4 for k in emp_b2}
    np_b2 = ((Fraction(1), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows_b2), 500)),)
    jo_b2_h1 = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(),
        proposal=('en_reader', 'd0_pos', True), rows=rows_b2, wide_permille=500,
        emp_dists=emp_b2, support_counts=sup_b2, next_proposals=np_b2, horizon=1, allow_formation=True,
    )
    jo_b2_h2 = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(),
        proposal=('en_reader', 'd0_pos', True), rows=rows_b2, wide_permille=500,
        emp_dists=emp_b2, support_counts=sup_b2, next_proposals=np_b2, horizon=2, allow_formation=True,
    )
    emp_r = {
        ('en_reader', 'd0_pos', 'en_reader'): ((Fraction(1), (Fraction(1),) * 3, 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((Fraction(1), (Fraction(1),) * 3, 16),),
    }
    sup_r = {k: 4 for k in emp_r}
    np_r = ((Fraction(1), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows_b4), 500)),)
    orgs_r = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, (Fraction(1),) * 3, (Fraction(1),) * 3, 0),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, (Fraction(1),) * 3, (Fraction(1),) * 3, 0),
    )
    red_a = jo.solve_joint_oracle(P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor, comparison=0, cap_limit=cap_limit, wallet=250, grant_next=0, orgs=(orgs_r[0],), proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500, emp_dists=emp_r, support_counts=sup_r, next_proposals=np_r, horizon=1, allow_formation=False)
    red_b = jo.solve_joint_oracle(P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor, comparison=0, cap_limit=cap_limit, wallet=250, grant_next=0, orgs=(orgs_r[1],), proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500, emp_dists=emp_r, support_counts=sup_r, next_proposals=np_r, horizon=1, allow_formation=False)
    red_ab = jo.solve_joint_oracle(P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor, comparison=0, cap_limit=cap_limit, wallet=250, grant_next=0, orgs=orgs_r, proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500, emp_dists=emp_r, support_counts=sup_r, next_proposals=np_r, horizon=1, allow_formation=False)

    emp_c = {
        ('en_reader', 'd0_pos', 'en_reader'): ((Fraction(1), (Fraction(2),) * 3, 16),),
        ('en_reader', 'd0_pos', 'zh_prose'): ((Fraction(1), (Fraction(2),) * 3, 16),),
    }
    orgs_c = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, (Fraction(2),) * 3, (Fraction(2),) * 3, 0),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, (Fraction(2),) * 3, (Fraction(2),) * 3, 0),
    )
    cmp_a = jo.solve_joint_oracle(P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor, comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(orgs_c[0],), proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500, emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=False)
    cmp_ab = jo.solve_joint_oracle(P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor, comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=orgs_c, proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500, emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=False)
    p_hold = Program('', 0, False, 16, Fraction(0), (Fraction(0), Fraction(0)))
    p_syn = Program('en_reader', 16, True, 208, Fraction(-12, 256), (Fraction(8, 256), Fraction(8, 256)))
    st_a = (('en_reader', 'quotient', 16, (Fraction(1),) * 3, (Fraction(1),) * 3, 0),)
    st_b = (('zh_prose', 'quotient', 16, (Fraction(1),) * 3, (Fraction(1),) * 3, 0),)
    emp_loc = {k[2]: v for k, v in emp_r.items()}
    syn_a = -Fraction(1) + scope_residual_value(st_a, 4, 3, Fraction(1), rows_b4, [p_hold, p_syn], Fraction(1, 2), price, 0, 500, emp_loc, 4, ComputeMeter(10000))
    syn_b = -Fraction(1) + scope_residual_value(st_b, 4, 3, Fraction(1), rows_b4, [p_hold, p_syn], Fraction(1, 2), price, 0, 500, emp_loc, 4, ComputeMeter(10000))
    syn_ab = -Fraction(2) + scope_residual_value(st_a + st_b, 4, 3, Fraction(1), rows_b4, [p_hold, p_syn], Fraction(1, 2), price, 0, 500, emp_loc, 4, ComputeMeter(10000))

    min_n = min(p.need for p in menu_b4)
    comp_cases = [_case('en_reader', 'd0_neg', 'en_reader', (4, 4, 4)), _case('zh_prose', 'd0_neg', 'zh_prose', (2, 2, 2))]
    settled_comp = [
        dict(origin='o1', proposal='en_reader', direction='d0_neg', source='en_reader', span=16, scores=['4', '4', '4'], prob='1'),
        dict(origin='o2', proposal='zh_prose', direction='d0_neg', source='zh_prose', span=16, scores=['2', '2', '2'], prob='1'),
    ]
    res_scarce = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_b4, wallet=min_n + P.EDIT + 1,
        floor=floor, comparison=P.EDIT, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=False, rows=rows_b4,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=comp_cases, active_method_org=None, active_surv_certs={},
        scope_counts={}, settled_samples=settled_comp, explore_spent=0, censor_streaks={},
        public_seed_tag='bc_scarce', use_method=False, revoke_after_use=False,
        allow_fold=True, horizon=8, max_visits=3, recent_grant_headroom=200, meter=ComputeMeter(100000),
    )
    meth_on = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=209, grant_next=0, orgs=(),
        proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500,
        emp_dists=emp_c, support_counts=sup_r, next_proposals=np_r, horizon=1,
        method_active=True, method_solve_save=0, method_extra_cost_without=15, allow_formation=False,
    )
    raw_mod = (Fraction(1, 2),) * 3
    cal_mod = jo._cal_for_scope(raw_mod, emp_b2[('en_reader', 'd0_pos', 'en_reader')], 4)
    surv_mod = jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, raw_mod, cal_mod, 0)
    rep_jo = jo.solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward, floor=floor,
        comparison=0, cap_limit=cap_limit, wallet=500, grant_next=200, orgs=(surv_mod,),
        proposal=('en_reader', 'd0_pos', True), rows=rows_b4, wide_permille=500,
        emp_dists=emp_b2, support_counts=sup_r, next_proposals=np_r, horizon=2, allow_formation=True,
    )
    rep_fu = solve_renewal_cut(
        P=P, dim=dim, shadow=shadow, tariff={}, menu=menu_b4, wallet=500,
        floor=floor, comparison=0, price=price, reward=reward, unit=unit,
        current_proposal='en_reader', current_direction='d0_pos', editable=True, rows=rows_b4,
        wide_permille=500, prior_model=None, goals=('en_reader', 'zh_prose'), cut=0,
        active_cases=[_case('en_reader', 'd0_pos', 'en_reader', ('1/2', '1/2', '1/2'))],
        active_method_org=None, active_surv_certs={}, scope_counts={}, settled_samples=[],
        explore_spent=0, censor_streaks={}, public_seed_tag='bc_rep', use_method=False,
        revoke_after_use=False, allow_fold=False, horizon=2, max_visits=3, recent_grant_headroom=200,
        meter=ComputeMeter(100000), oracle_emp_dists=emp_b2, oracle_support_counts=sup_r,
        oracle_next_proposals=np_r, grant_next=200, cap_limit=cap_limit, exact_joint=True,
    )
    assert rep_jo['v_rel'] == Fraction(rep_fu['total_value'])
    b2_and_b3_witnesses = dict(
        b2_two_step_vs_greedy=dict(
            h1_action=jo_b2_h1['policy']['stage2_policy']['det'][2],
            h1_form=jo_b2_h1['policy']['stage2_policy']['det'][0],
            h1_value=str(jo_b2_h1['v_abs']),
            h2_action=jo_b2_h2['policy']['stage2_policy']['det'][2],
            h2_form=jo_b2_h2['policy']['stage2_policy']['det'][0],
            h2_value=str(jo_b2_h2['v_abs']),
        ),
        b3_1_redundancy=dict(
            v_a=str(red_a['v_rel']), v_b=str(red_b['v_rel']), v_ab=str(red_ab['v_rel']),
            kept_count=len(red_ab['policy']['kept_orgs']),
        ),
        b3_2_complementarity=dict(
            h2_v_a=str(cmp_a['v_rel']), h2_v_ab=str(cmp_ab['v_rel']),
            h2_kept_count=len(cmp_ab['policy']['kept_orgs']),
            superadditive_net_a=str(syn_a), superadditive_net_b=str(syn_b),
            superadditive_net_ab=str(syn_ab),
        ),
        b3_3_resource_competition=dict(
            scarce_wallet=min_n + P.EDIT + 1,
            kept_sources=[o.payload['source'] for o in res_scarce['kept_orgs']],
            plan_need=res_scarce['plan_need'],
        ),
        b3_4_cross_scope_method_synergy=dict(
            wallet=209, keep_method=meth_on['policy']['keep_method'], v_abs=str(meth_on['v_abs']),
        ),
        b3_5_newborn_survivor_replacement=dict(
            jo_rel=str(rep_jo['v_rel']), fu_rel=rep_fu['total_value'], diff='0',
        ),
    )

    # 3. Stage B/C 3-arm benchmark + 5-axis certificate audit on (35, 135, 235) std & tight + nonrenewal parity.
    old_tight = json.loads((ROOT / 'results/published/lifecore_renewal_tight_20261214.json').read_text(encoding='utf-8'))
    old_std = json.loads((ROOT / 'results/published/lifecore_renewal_20261214.json').read_text(encoding='utf-8'))
    old_ho = json.loads((ROOT / 'results/published/lifecore_renewal_heldout_20261214.json').read_text(encoding='utf-8'))
    stage_a_doc = json.loads((ROOT / 'results/published/lifecore_continuation_stage_a_20261214.json').read_text(encoding='utf-8'))

    parity_rows = []
    old_tight_idx = {(r['seed'], r['mode']): r for r in old_tight['runs']}
    for seed in (35, 135, 235):
        for mode in ('never', 'cover'):
            r_new = run(runtime, seed, mode, wallet=430, grant=190)
            r_old = old_tight_idx[(seed, mode)]
            for fld in ('counts', 'cost', 'realized_score', 'actions', 'stream', 'decision_gain'):
                assert r_new[fld] == r_old[fld], (seed, mode, fld)
            parity_rows.append(dict(
                seed=seed, mode=mode, completed=r_new['counts']['completed'],
                cost=r_new['cost'], realized_score=r_new['realized_score'], identical=True,
            ))

    cert_audit = dict(
        calls=0, cert_hits=0, exact_value_hits=0, compiled_structure_hits=0,
        trunc_hits=0,
        value_changed=0, org_set_changed=0, action_changed=0, need_changed=0, cont_changed=0,
        unlim_value_changed=0, unlim_org_set_changed=0, unlim_action_changed=0,
        unlim_need_changed=0, unlim_cont_changed=0,
    )
    orig_solve = ub.solve_renewal_cut

    def _audited_solve(*args, **kwargs):
        res = orig_solve(*args, **kwargs)
        cert_audit['calls'] += 1
        if res.get('surv_cert_hits', 0) > 0:
            cert_audit['cert_hits'] += int(res['surv_cert_hits'])
            for od in res.get('other_decisions', []):
                if od.get('hit_kind') == 'exact_value':
                    cert_audit['exact_value_hits'] += 1
                elif od.get('hit_kind') == 'compiled_structure':
                    cert_audit['compiled_structure_hits'] += 1
            if res.get('truncated_by_budget'):
                cert_audit['trunc_hits'] += 1
            inp_c = _sig(orig_solve).bind(*args, **kwargs)
            inp_c.apply_defaults()
            inp_c.arguments['meter'] = ComputeMeter(100000)
            c_100k = orig_solve(*inp_c.args, **inp_c.kwargs)
            inp_u = _sig(orig_solve).bind(*args, **kwargs)
            inp_u.apply_defaults()
            inp_u.arguments['active_surv_certs'] = {}
            inp_u.arguments['meter'] = ComputeMeter(100000)
            u_100k = orig_solve(*inp_u.args, **inp_u.kwargs)
            cert_audit['unlim_value_changed'] += int(Fraction(c_100k['total_value']) != Fraction(u_100k['total_value']))
            cert_audit['unlim_org_set_changed'] += int(
                sorted(o.origin for o in c_100k['kept_orgs']) != sorted(o.origin for o in u_100k['kept_orgs'])
            )
            cert_audit['unlim_action_changed'] += int(
                (c_100k['chosen_program'].action(), c_100k['form_choice'], tuple(c_100k['verify_sources']))
                != (u_100k['chosen_program'].action(), u_100k['form_choice'], tuple(u_100k['verify_sources']))
            )
            cert_audit['unlim_need_changed'] += int(c_100k['plan_need'] != u_100k['plan_need'])
            cert_audit['unlim_cont_changed'] += int(c_100k['branch_policy'] != u_100k['branch_policy'])
            if not res.get('truncated_by_budget'):
                cert_audit['value_changed'] += int(Fraction(res['total_value']) != Fraction(u_100k['total_value']))
                cert_audit['org_set_changed'] += int(
                    sorted(o.origin for o in res['kept_orgs']) != sorted(o.origin for o in u_100k['kept_orgs'])
                )
                cert_audit['action_changed'] += int(
                    (res['chosen_program'].action(), res['form_choice'], tuple(res['verify_sources']))
                    != (u_100k['chosen_program'].action(), u_100k['form_choice'], tuple(u_100k['verify_sources']))
                )
                cert_audit['need_changed'] += int(res['plan_need'] != u_100k['plan_need'])
                cert_audit['cont_changed'] += int(res['branch_policy'] != u_100k['branch_policy'])
        return res

    modes_3 = ('renewal', 'renewal_once', 'renewal_direct')
    dev_tight, heldout_tight, dev_std = [], [], []
    for seed in (35, 135, 235):
        for mode in modes_3:
            if mode == 'renewal':
                ub.solve_renewal_cut = _audited_solve
            try:
                rs = run(runtime, seed, mode, wallet=None, grant=360)
                rt_run = run(runtime, seed, mode, wallet=430, grant=190)
            finally:
                ub.solve_renewal_cut = orig_solve
            assert rt_run['counts']['original_duties'] == 6, (seed, mode, rt_run['counts'])
            dev_std.append(rs)
            dev_tight.append(rt_run)
            print('stageBC dev', seed, mode, 'std_comp=', rs['counts']['completed'],
                  'tight_comp=', rt_run['counts']['completed'], 'score=', round(rt_run['realized_score'], 2), flush=True)

    assert cert_audit['cert_hits'] > 0 and cert_audit['compiled_structure_hits'] > 0
    for k in (
        'value_changed', 'org_set_changed', 'action_changed', 'need_changed', 'cont_changed',
        'unlim_value_changed', 'unlim_org_set_changed', 'unlim_action_changed',
        'unlim_need_changed', 'unlim_cont_changed',
    ):
        assert cert_audit[k] == 0, (k, cert_audit)

    with TemporaryDirectory() as slice_dir:
        sdir = Path(slice_dir)
        sliced_paths = []
        for src in SOURCES:
            spec = HELDOUT_SLICES[src]
            raw = (ROOT / spec['path']).read_bytes()
            seg = raw[spec['start']:spec['end']]
            assert sha256(seg).hexdigest() == spec['sha256']
            out_p = sdir / f'{src}_heldout.bin'
            out_p.write_bytes(seg)
            sliced_paths.append(out_p)
        for seed in HELDOUT_SEEDS:
            for mode in modes_3:
                rh = run(runtime, seed, mode, wallet=430, grant=190, corpus_paths=tuple(sliced_paths))
                assert rh['counts']['original_duties'] == 6, (seed, mode, rh['counts'])
                heldout_tight.append(rh)
                print('stageBC heldout_tight', seed, mode, 'comp=', rh['counts']['completed'],
                      'score=', round(rh['realized_score'], 2), flush=True)

    all_runs = dev_std + dev_tight + heldout_tight
    total_refused_wallet = sum(r['program_audit'].get('late_refused_wallet', 0) for r in all_runs)
    total_rejected_after_fee = sum(r['program_audit'].get('p1_rejected_after_fee', 0) for r in all_runs)
    assert total_refused_wallet == 0 and total_rejected_after_fee == 0

    baseline_44c14f59 = dict(
        dev_tight=_aggregate_stage_a([r for r in old_tight['runs'] if r['mode'] in modes_3]),
        heldout_tight=_aggregate_stage_a([r for r in old_ho['heldout_tight_runs'] if r['mode'] in modes_3]),
        dev_standard=_aggregate_stage_a([r for r in old_std['runs'] if r['mode'] in modes_3]),
    )
    return dict(
        oracle_v219_parity=oracle_v219_parity,
        b2_and_b3_witnesses=b2_and_b3_witnesses,
        certificate_five_axis_audit=cert_audit,
        nonrenewal_tight_parity=parity_rows,
        invariants=dict(
            late_refused_wallet=total_refused_wallet,
            p1_rejected_after_fee=total_rejected_after_fee,
            all_tight_original_duties_6=True,
        ),
        summary=dict(
            stage_bc=dict(
                dev_tight=_aggregate_stage_a(dev_tight),
                heldout_tight=_aggregate_stage_a(heldout_tight),
                dev_standard=_aggregate_stage_a(dev_std),
            ),
            stage_a=stage_a_doc['summary']['stage_a'],
            baseline_44c14f59=baseline_44c14f59,
        ),
        dev_tight_runs=dev_tight,
        heldout_tight_runs=heldout_tight,
        dev_standard_runs=dev_std,
    )


def audit_stage_d_xuanguan(runtime, dev_std_runs, dev_tight_runs, heldout_tight_runs):
    """Stage D: 4-layer policy-inclusion & real-life net-value attribution audit."""
    from . import joint_public_oracle as jo
    from .future_use import replay_fee

    P = runtime[2].P
    dim, shadow, unit = 2, True, 256
    price, reward, floor, cap_limit = Fraction(1, 256), Fraction(4), P.SAFE, P.CAP

    rows_d = distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    rows_p1 = distribution([['en_reader', 16, 1]])
    emp_d = {
        ('en_reader', 'd0_pos', 'en_reader'): (
            (Fraction(1, 2), (Fraction(40), Fraction(40), Fraction(40)), 16),
            (Fraction(1, 2), (Fraction(-20), Fraction(-20), Fraction(-20)), 16),
        ),
        ('en_reader', 'd0_pos', 'zh_prose'): (
            (Fraction(3, 4), (Fraction(50), Fraction(50), Fraction(50)), 16),
            (Fraction(1, 4), (Fraction(-10), Fraction(-10), Fraction(-10)), 16),
        ),
        ('zh_prose', 'd0_pos', 'en_reader'): (
            (Fraction(1, 2), (Fraction(40), Fraction(40), Fraction(40)), 16),
            (Fraction(1, 2), (Fraction(-20), Fraction(-20), Fraction(-20)), 16),
        ),
    }
    sup_d = {k: 4 for k in emp_d}
    np_d = (
        (Fraction(1, 2), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows_d), 500)),
        (Fraction(1, 2), ('zh_prose', 'd0_pos', True, tuple(tuple(r) for r in rows_p1), 500)),
    )
    rec_pay = {'source': 'en_reader', 'span': 16, 'size': 16, 'tickets': [[1, 16]]}
    rec_vfee = replay_fee(rec_pay, unit)
    raw_b = (Fraction(50), Fraction(50), Fraction(50))
    cal_b = jo._cal_for_scope(raw_b, emp_d[('en_reader', 'd0_pos', 'zh_prose')], 4)
    orgs_d = (
        jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'recipe', 16, (), (), rec_vfee),
        jo.OracleOrg('en_reader', 'd0_pos', 'zh_prose', 'quotient', 16, raw_b, cal_b, 0),
    )

    # Layer 1 & Layer 2: Constructive simulation Π_once ⊆ Π_repeat and exact V*_repeat >= V*_once across 10 setups
    # (tight wallet=P.SAFE+240 across H=1,2,3 x allow_formation={False,True} + abundant wallet=500 across H=1,2 x {False,True}).
    layer12_cases = [
        (h, allow_f, P.SAFE + 240) for h in (1, 2, 3) for allow_f in (False, True)
    ] + [
        (h, allow_f, 500) for h in (1, 2) for allow_f in (False, True)
    ]
    layer12_rows = []
    strict_advantage_cases = 0
    total_explicit_releases = 0
    for h, allow_f, w_case in layer12_cases:
        inc = jo.verify_once_subset_repeat_inclusion(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, comparison=0, cap_limit=cap_limit, wallet=w_case,
            grant_next=40, orgs=orgs_d, proposal=('en_reader', 'd0_pos', True),
            rows=rows_d, wide_permille=500, emp_dists=emp_d, support_counts=sup_d,
            next_proposals=np_d, horizon=h, allow_formation=allow_f,
        )
        assert inc['sim_diff'] == 0 and inc['inclusion_holds']
        assert inc['v_abs_repeat'] >= inc['v_abs_once']
        assert inc['v_rel_repeat'] >= inc['v_rel_once']
        if inc['repeat_advantage_abs'] > 0:
            strict_advantage_cases += 1
        total_explicit_releases += inc['explicit_releases']
        layer12_rows.append(dict(
            horizon=h, allow_formation=allow_f, wallet=w_case,
            v_abs_once=str(inc['v_abs_once']),
            v_sim_in_repeat=str(inc['v_sim_in_repeat']),
            sim_diff=str(inc['sim_diff']),
            v_abs_repeat=str(inc['v_abs_repeat']),
            repeat_advantage_abs=str(inc['repeat_advantage_abs']),
            v_rel_once=str(inc['v_rel_once']),
            v_rel_repeat=str(inc['v_rel_repeat']),
            simulated_states=inc['simulated_states'],
            explicit_releases=inc['explicit_releases'],
        ))

    # Layer 3: Finite-budget paid refinement preservation across all paired renewal runs.
    all_ren = [r for r in (dev_std_runs + dev_tight_runs + heldout_tight_runs) if r['mode'] in ('renewal', 'renewal_once', 'renewal_direct')]
    layer3 = dict(
        streams_checked=len(all_ren),
        total_clocks=sum(r['program_audit'].get('funded', 0) + r['program_audit'].get('unfunded', 0) for r in all_ren),
        funded_clocks=sum(r['program_audit'].get('funded', 0) for r in all_ren),
        unfunded_clocks=sum(r['program_audit'].get('unfunded', 0) for r in all_ren),
        late_refused_wallet=sum(r['program_audit'].get('late_refused_wallet', 0) for r in all_ren),
        p1_rejected_after_fee=sum(r['program_audit'].get('p1_rejected_after_fee', 0) for r in all_ren),
        late_after_exhausted=sum(r['program_audit'].get('late_after_exhausted', 0) for r in all_ren),
    )
    assert layer3['unfunded_clocks'] == 0 and layer3['late_refused_wallet'] == 0 and layer3['p1_rejected_after_fee'] == 0

    # Layer 4: Real-life net-value decomposition (renewal vs renewal_once vs never) + 5-class use_events.
    def _decompose_slice(slice_runs):
        by_m = {}
        for m in ('renewal', 'renewal_once', 'never'):
            ms = [r for r in slice_runs if r['mode'] == m]
            if not ms:
                continue
            comp = sum(r['counts']['completed'] for r in ms)
            cost = sum(r['cost'] for r in ms)
            score = sum(r['realized_score'] for r in ms)
            gov_keys = ('future-rent', 'future-use', 'future-filter', 'future-rule')
            gov_by_key = {k: sum(r['costs'].get(k, 0) for r in ms) for k in gov_keys}
            gov_cost = sum(gov_by_key.values())
            ext_cost = cost - gov_cost
            edit_term = math.fsum(r['edit_term'] for r in ms)
            ue_agg = Counter()
            for r in ms:
                ue_agg.update(r.get('use_events', {}))
            by_m[m] = dict(
                completed=comp, cost=cost, realized_score=round(score, 5),
                edit_term=round(edit_term, 5),
                gov_cost=gov_cost, gov_breakdown=gov_by_key, ext_cost=ext_cost,
                budget_stop=sum(r['counts'].get('budget_stop', 0) for r in ms),
                edit_helped=sum(r['counts'].get('edit_helped', 0) for r in ms),
                edit_hurt=sum(r['counts'].get('edit_hurt', 0) for r in ms),
                use_events={
                    k: int(ue_agg.get(k, 0)) for k in (
                        'matched', 'participated_in_solve', 'read',
                        'changed_choice', 'improved_realized_outcome',
                        'revoked_after_use', 'same_demand_rebirth',
                    )
                },
            )
        rep, once = by_m['renewal'], by_m['renewal_once']
        comp_delta = 4.0 * (rep['completed'] - once['completed'])
        edit_delta = rep['edit_term'] - once['edit_term']
        gov_score_delta = -float(price) * (rep['gov_cost'] - once['gov_cost'])
        ext_score_delta = -float(price) * (rep['ext_cost'] - once['ext_cost'])
        score_gap = rep['realized_score'] - once['realized_score']
        assert abs(score_gap - (comp_delta + edit_delta + gov_score_delta + ext_score_delta)) < 1e-3, (
            score_gap, comp_delta, edit_delta, gov_score_delta, ext_score_delta,
        )
        return dict(
            modes=by_m,
            repeat_minus_once=dict(
                score_gap=round(score_gap, 5),
                completion_reward_delta=round(comp_delta, 5),
                edit_term_delta=round(edit_delta, 5),
                governance_cost_cash_delta=rep['gov_cost'] - once['gov_cost'],
                governance_cost_score_delta=round(gov_score_delta, 5),
                external_contact_cost_cash_delta=rep['ext_cost'] - once['ext_cost'],
                external_contact_cost_score_delta=round(ext_score_delta, 5),
                budget_stop_delta=rep['budget_stop'] - once['budget_stop'],
            ),
            attribution=dict(
                online_policy_inclusion='unverified',
                solve_exec_mismatch=sum(r['program_audit'].get('policy_mismatch', 0) for r in slice_runs
                                        if r['mode'] in ('renewal', 'renewal_once')),
                policy_checks=sum(r['program_audit'].get('policy_checked', 0) for r in slice_runs
                                  if r['mode'] in ('renewal', 'renewal_once')),
                primary_negative_drivers=[
                    k for k, v in (
                        ('completion_difference', comp_delta),
                        ('governance_and_solve_overhead', gov_score_delta),
                        ('edit_prediction_and_realized_gain_gap', edit_delta),
                        ('external_contact_fee_delta', ext_score_delta),
                    ) if v < -1e-4
                ],
            ),
        )

    layer4 = dict(
        dev_standard=_decompose_slice(dev_std_runs),
        dev_tight=_decompose_slice(dev_tight_runs),
        heldout_tight=_decompose_slice(heldout_tight_runs),
    )
    return dict(
        layer1_2_exact_inclusion=dict(
            cases_verified=len(layer12_rows),
            all_sim_diff_zero=True,
            all_repeat_ge_once=True,
            strict_repeat_advantage_cases=strict_advantage_cases,
            total_explicit_releases=total_explicit_releases,
            rows=layer12_rows,
        ),
        layer3_paid_refinement_floor=layer3,
        layer4_real_net_value_attribution=layer4,
    )


def audit_stage_e_stepping_stone(runtime, dev_tight_runs=None):
    """Stage E: same-cut stepping-stone lesion, authentic post-divergence 3-tier tracking, and reclassification."""
    from shutil import copyfile

    Body, Port, U, _ = runtime
    P = U.P

    def _deliver(bx, px, tk):
        bx.dispatch(px, tk)
        assert bx.commit(px, tk)

    def _continue_authentic(ba, pa, *, start_clock, target_origin, seed=35, grant=190):
        """Continue branch with shared exogenous schedule `(cap, goal, n)` and authentic per-branch receipts."""
        sched = list(schedule(seed))
        target_events = Counter()
        actions_after = []
        target_first_match_clock = None
        target_first_read_clock = None
        births_after = 0
        edit_term = 0.0
        for idx in range(start_clock, len(sched)):
            cap, goal, n = sched[idx]
            ba.grant(grant)
            pa.world_cap(cap)
            src = SOURCES[idx % 2]
            t = ba.issue(src, 8)
            ba.open_future(t, sources=SOURCES, reuse='renewal')
            _deliver(ba, pa, t)
            f = ba.future()
            state = ba.state()[1].copy()
            old, actual = ba.c.execute(
                'SELECT theta_before,theta_after FROM credit WHERE ticket=?', (t,)
            ).fetchone()
            if f['stage'] == 'early':
                _deliver(ba, pa, ba.issue(*f['request']))
            if ba.reveal_future(t, goal, n) == 'late':
                _deliver(ba, pa, ba.issue(*ba.future()['request']))
            rec = json.loads(ba.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
            if rec['edit'] and rec['complete']:
                curve, _ = cold_curve(ba, P, rec, state, [np.array(json.loads(z)) for z in (old, actual)])
                edit_term += float(np.clip(math.fsum(curve), -1, 1))
            ue = rec.get('use_events', {})
            if target_origin is not None:
                if target_origin in ue.get('matched', ()):
                    target_events['matched'] += 1
                    if target_first_match_clock is None:
                        target_first_match_clock = idx + 1
                if target_origin in ue.get('participated_in_solve', ()):
                    target_events['participated_in_solve'] += 1
                if target_origin in ue.get('read', ()):
                    target_events['read'] += 1
                    if target_first_read_clock is None:
                        target_first_read_clock = idx + 1
                if target_origin in ue.get('changed_choice', ()):
                    target_events['changed_choice'] += 1
            if rec.get('complete') and rec.get('keep'):
                births_after += 1
            actions_after.append([rec['early'], rec['width'], rec['edit'], rec['complete']])
            if (idx + 1) % 8 == 0:
                uid = f'life:{idx + 1}'
                assert ba.submit(uid, src) == 'pending'
                out_d, _ = ba.fulfill(uid)
                assert out_d == 'done'
        fin = reconcile_v6(ba, P, init_wallet=500)
        comp = sum(1 for a in actions_after if a[3])
        return dict(
            clocks_continued=len(actions_after),
            completed_after=comp, edit_term_after=edit_term,
            births_after=births_after,
            final_cost=fin['cost'],
            final_costs=fin['costs'],
            final_wallet=fin['wallet'],
            target_origin=target_origin,
            target_events=dict(target_events),
            target_first_match_clock=target_first_match_clock,
            target_first_read_clock=target_first_read_clock,
            actions_after=actions_after,
        )

    # 1. Re-audit original w=476 cut + direct post-birth body:9 calling-right lesion!
    w476_audit = {}
    with TemporaryDirectory() as tmp:
        root_d = Path(tmp) / 'w476'
        root_d.mkdir()
        port = Port(root_d / 'p')
        port.register(SOURCES[0], EN_CORPUS)
        port.register(SOURCES[1], ZH_CORPUS)
        b = Body(root_d / 'b')
        try:
            b.init('unified_full', 'factored', wallet=500, policy='retain')
            for idx in range(1, 5):
                b.grant(360)
                t = b.issue(SOURCES[idx % 2], 8)
                b.open_future(t, sources=SOURCES, reuse='renewal')
                _deliver(b, port, t)
                f = b.future()
                if f['stage'] == 'early':
                    _deliver(b, port, b.issue(*f['request']))
                if b.reveal_future(t, SOURCES[idx % 2], 24) == 'late':
                    _deliver(b, port, b.issue(*b.future()['request']))
        finally:
            b.close()
            port.c.close()

        # 1a. Same-cut method lesion at w=476 (both arms keep identical reuse='renewal')
        cut_476 = {}
        for arm_name, cut_m in (('intact_method', False), ('lesion_method_same_reuse', True)):
            ad = root_d / arm_name
            ad.mkdir()
            for fn in ('b', 'b.burn.sqlite', 'p'):
                copyfile(root_d / fn, ad / fn)
            ba, pa = Body(ad / 'b'), Port(ad / 'p')
            try:
                cw = ba.state()[0]['wallet']
                if cw > 476:
                    ba.c.execute('BEGIN IMMEDIATE')
                    ba.charge('future-filter', cw - 476, dict(snapshot='align_476'))
                    ba.c.commit()
                if cut_m:
                    ba.c.execute('BEGIN IMMEDIATE')
                    ba.material.release('continuation', 'future:renewal_method')
                    ba.c.commit()
                tk = ba.issue(SOURCES[0], 8)
                ba.open_future(tk, sources=SOURCES, reuse='renewal')
                _deliver(ba, pa, tk)
                f = ba.future()
                if f['stage'] == 'early':
                    _deliver(ba, pa, ba.issue(*f['request']))
                if ba.reveal_future(tk, SOURCES[0], 24) == 'late':
                    _deliver(ba, pa, ba.issue(*ba.future()['request']))
                rec = json.loads(ba.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (tk,)).fetchone()[0])
                cut_476[arm_name] = dict(
                    birth_ticket=tk,
                    formation_choice=rec['formation']['choice'],
                    solve_fee=rec['formation']['fee'],
                    free_room=rec['formation']['room'],
                    p0_reserve=rec['formation']['reserve'],
                    meta=rec['formation']['meta'],
                    new_org_created=bool(rec['complete'] and rec['keep']),
                )
            finally:
                ba.close()
                pa.c.close()

        # 1b. Direct post-birth calling-right lesion of body:9 at clock 5 (following 43 authentic clocks).
        post_b9_dir = root_d / 'intact_method'
        b9_follow = {}
        b9_origin = cut_476['intact_method']['birth_ticket']
        for arm_name, cut_b9 in (('with_body9', False), ('lesion_body9', True)):
            ad = root_d / f'follow476_{arm_name}'
            ad.mkdir()
            for fn in ('b', 'b.burn.sqlite', 'p'):
                copyfile(post_b9_dir / fn, ad / fn)
            ba, pa = Body(ad / 'b'), Port(ad / 'p')
            try:
                if cut_b9:
                    b9_orgs = [o for o in ba.continuations('use_case') if o.origin == b9_origin]
                    assert len(b9_orgs) == 1, (b9_origin, [o.origin for o in ba.continuations('use_case')])
                    ba.c.execute('BEGIN IMMEDIATE')
                    for o in b9_orgs:
                        ba.material.release('continuation', o.key)
                    ba.c.commit()
                b9_follow[arm_name] = _continue_authentic(ba, pa, start_clock=5, target_origin=b9_origin, seed=35, grant=190)
            finally:
                ba.close()
                pa.c.close()

        act_div_476 = sum(
            1 for a1, a2 in zip(b9_follow['with_body9']['actions_after'], b9_follow['lesion_body9']['actions_after'])
            if a1 != a2
        )
        w476_audit = dict(
            wallet=476,
            explanation=(
                'After Stage A replaced max_action_need=336 with p0_reserve=273, free_room at w=476 '
                'increased from 10 to 74, so both intact and lesioned arms afford fee=17 and form body:9.'
            ),
            same_cut_method_check=cut_476,
            body9_post_birth_lesion=dict(
                target_origin=b9_origin,
                with_body9={k: v for k, v in b9_follow['with_body9'].items() if k != 'actions_after'},
                lesion_body9={k: v for k, v in b9_follow['lesion_body9'].items() if k != 'actions_after'},
                divergent_clocks_after=act_div_476,
                tier2_action_changed=bool(act_div_476 > 0 or b9_follow['with_body9']['target_events'].get('changed_choice', 0) > 0),
                tier3_completed_delta=b9_follow['with_body9']['completed_after'] - b9_follow['lesion_body9']['completed_after'],
                tier3_cost_delta=b9_follow['with_body9']['final_cost'] - b9_follow['lesion_body9']['final_cost'],
            ),
        )

    # 2. Stage B/C pure calling-right stepping-stone cut at wallet=490 (identical reuse='renewal' on BOTH arms!).
    w490_audit = {}
    with TemporaryDirectory() as tmp:
        root_d = Path(tmp) / 'w490'
        root_d.mkdir()
        port = Port(root_d / 'p')
        port.register(SOURCES[0], EN_CORPUS)
        port.register(SOURCES[1], ZH_CORPUS)
        port.world_cap(3)
        b = Body(root_d / 'b')
        rows_24 = [['en_reader', 24, 9], ['en_reader', 8, 1], ['zh_prose', 24, 9], ['zh_prose', 8, 1]]
        try:
            b.init('unified_full', 'factored', wallet=500, policy='retain')
            for idx in range(1, 7):
                b.grant(360)
                t = b.issue(SOURCES[idx % 2], 8)
                b.open_future(t, rows_24, reuse='renewal')
                _deliver(b, port, t)
                f = b.future()
                if f['stage'] == 'early':
                    _deliver(b, port, b.issue(*f['request']))
                if b.reveal_future(t, SOURCES[idx % 2], 24) == 'late':
                    _deliver(b, port, b.issue(*b.future()['request']))
        finally:
            b.close()
            port.c.close()

        cut_490 = {}
        follow_490 = {}
        for arm_name, cut_m in (('intact_method', False), ('lesion_method_same_reuse', True)):
            ad = root_d / arm_name
            ad.mkdir()
            for fn in ('b', 'b.burn.sqlite', 'p'):
                copyfile(root_d / fn, ad / fn)
            ba, pa = Body(ad / 'b'), Port(ad / 'p')
            try:
                pa.world_cap(3)
                cw = ba.state()[0]['wallet']
                if cw > 490:
                    ba.c.execute('BEGIN IMMEDIATE')
                    ba.charge('future-filter', cw - 490, dict(snapshot='align_490'))
                    ba.c.commit()
                if cut_m:
                    ba.c.execute('BEGIN IMMEDIATE')
                    ba.material.release('continuation', 'future:renewal_method')
                    ba.c.commit()
                tk = ba.issue(SOURCES[0], 8)
                ba.open_future(tk, rows_24, reuse='renewal')
                _deliver(ba, pa, tk)
                f = ba.future()
                if f['stage'] == 'early':
                    _deliver(ba, pa, ba.issue(*f['request']))
                if ba.reveal_future(tk, SOURCES[0], 24) == 'late':
                    _deliver(ba, pa, ba.issue(*ba.future()['request']))
                rec = json.loads(ba.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (tk,)).fetchone()[0])
                ori_new = tk
                cut_490[arm_name] = dict(
                    birth_ticket=tk,
                    target_origin=ori_new,
                    formation_choice=rec['formation']['choice'],
                    solve_fee=rec['formation']['fee'],
                    free_room=rec['formation']['room'],
                    p0_reserve=rec['formation']['reserve'],
                    meta=rec['formation']['meta'],
                    truncated_by_budget=rec['formation'].get('truncated_by_budget'),
                    new_org_created=bool(rec['complete'] and rec['keep']),
                )
                follow_490[arm_name] = _continue_authentic(ba, pa, start_clock=7, target_origin=ori_new, seed=35, grant=190)
            finally:
                ba.close()
                pa.c.close()

        tier1 = (cut_490['intact_method']['new_org_created']
                 != cut_490['lesion_method_same_reuse']['new_org_created'])
        assert cut_490['intact_method']['meta'] == 'hit'
        assert cut_490['lesion_method_same_reuse']['meta'] == 'compile'
        act_div_490 = sum(
            1 for a1, a2 in zip(follow_490['intact_method']['actions_after'], follow_490['lesion_method_same_reuse']['actions_after'])
            if a1 != a2
        )
        comp_d490 = follow_490['intact_method']['completed_after'] - follow_490['lesion_method_same_reuse']['completed_after']
        cost_d490 = follow_490['intact_method']['final_cost'] - follow_490['lesion_method_same_reuse']['final_cost']
        edit_d490 = follow_490['intact_method']['edit_term_after'] - follow_490['lesion_method_same_reuse']['edit_term_after']
        w490_audit = dict(
            wallet=490,
            same_reuse_mode='renewal',
            cut_snapshot=cut_490,
            tier1_formation_eligibility_changed=tier1,
            followup_intact={k: v for k, v in follow_490['intact_method'].items() if k != 'actions_after'},
            followup_lesion={k: v for k, v in follow_490['lesion_method_same_reuse'].items() if k != 'actions_after'},
            divergent_clocks_after=act_div_490,
            tier2_downstream_action_or_birth_changed=bool(
                act_div_490 > 0
                or follow_490['intact_method']['target_events'].get('changed_choice', 0) > 0
                or follow_490['intact_method']['births_after'] != follow_490['lesion_method_same_reuse']['births_after']
            ),
            tier3_completed_delta=comp_d490,
            tier3_cost_delta=cost_d490,
            tier3_edit_term_delta=edit_d490,
            tier3_followup_score_with_cut_cost=4.0 * comp_d490 + edit_d490 - cost_d490 / 256.0,
            tier3_sustainable_net_gain_closed=None,  # a single finite follow-up cannot establish persistence
        )

    # 3. Reclassify prior "natural stepping-stone events" as cross-birth policy trajectory divergences.
    reclassified = []
    if dev_tight_runs:
        by_sm = {(r['seed'], r['mode']): r for r in dev_tight_runs}
        for seed in (35, 135, 235):
            r_ren = by_sm.get((seed, 'renewal'))
            r_dir = by_sm.get((seed, 'renewal_direct'))
            if r_ren and r_dir:
                for clk, (a1, a2) in enumerate(zip(r_ren['actions'], r_dir['actions']), 1):
                    if a1[:3] != a2[:3]:
                        reclassified.append(dict(
                            seed=seed, first_divergence_clock=clk,
                            renewal_action=a1, renewal_direct_action=a2,
                            classification='cross_birth_policy_trajectory_divergence',
                            direct_same_cut_causal_claim=False,
                        ))
                        break
    return dict(
        historical_w476_audit=w476_audit,
        controlled_same_cut_w490_audit=w490_audit,
        reclassified_cross_birth_divergences=reclassified,
    )


def _run_stage_def_suite(runtime):
    """Stage D/E/F complete 7-arm paired verification, held-out, Stage D 4-layer audit & Stage E 3-tier audit."""
    old_tight = json.loads((ROOT / 'results/published/lifecore_renewal_tight_20261214.json').read_text(encoding='utf-8'))
    old_std = json.loads((ROOT / 'results/published/lifecore_renewal_20261214.json').read_text(encoding='utf-8'))
    old_ho = json.loads((ROOT / 'results/published/lifecore_renewal_heldout_20261214.json').read_text(encoding='utf-8'))

    modes_7 = ('never', 'project', 'cover', 'cover_direct', 'renewal', 'renewal_once', 'renewal_direct')
    dev_std, dev_tight, heldout_tight = [], [], []
    old_tight_idx = {(r['seed'], r['mode']): r for r in old_tight['runs']}
    old_std_idx = {(r['seed'], r['mode']): r for r in old_std['runs']}

    for seed in (35, 135, 235):
        for mode in modes_7:
            rs = run(runtime, seed, mode, wallet=None, grant=360)
            rt_run = run(runtime, seed, mode, wallet=430, grant=190)
            assert rt_run['counts']['original_duties'] == 6, (seed, mode, rt_run['counts'])
            if mode in ('never', 'cover'):
                for fld in ('counts', 'cost', 'realized_score', 'actions', 'stream', 'decision_gain'):
                    assert rt_run[fld] == old_tight_idx[(seed, mode)][fld], ('tight', seed, mode, fld)
                    assert rs[fld] == old_std_idx[(seed, mode)][fld], ('std', seed, mode, fld)
            dev_std.append(rs)
            dev_tight.append(rt_run)
            print('stageDEF dev', seed, mode, 'std=', rs['counts']['completed'], round(rs['realized_score'], 2),
                  'tight=', rt_run['counts']['completed'], round(rt_run['realized_score'], 2), flush=True)

    with TemporaryDirectory() as slice_dir:
        sdir = Path(slice_dir)
        sliced_paths = []
        for src in SOURCES:
            spec = HELDOUT_SLICES[src]
            raw = (ROOT / spec['path']).read_bytes()
            seg = raw[spec['start']:spec['end']]
            assert sha256(seg).hexdigest() == spec['sha256']
            out_p = sdir / f'{src}_heldout.bin'
            out_p.write_bytes(seg)
            sliced_paths.append(out_p)
        for seed in HELDOUT_SEEDS:
            for mode in modes_7:
                rh = run(runtime, seed, mode, wallet=430, grant=190, corpus_paths=tuple(sliced_paths))
                assert rh['counts']['original_duties'] == 6, (seed, mode, rh['counts'])
                heldout_tight.append(rh)
                print('stageDEF heldout_tight', seed, mode, 'comp=', rh['counts']['completed'],
                      'score=', round(rh['realized_score'], 2), flush=True)

    stage_d = audit_stage_d_xuanguan(runtime, dev_std, dev_tight, heldout_tight)
    stage_e = audit_stage_e_stepping_stone(runtime, dev_tight_runs=dev_tight)

    return dict(
        nonrenewal_parity_verified=dict(
            dev_standard_never_cover_6_of_6=True,
            dev_tight_never_cover_6_of_6=True,
        ),
        stage_d_policy_inclusion_and_attribution=stage_d,
        stage_e_stepping_stone_three_tier=stage_e,
        seven_arm_summary=dict(
            stage_def=dict(
                dev_standard=_aggregate_stage_a(dev_std),
                dev_tight=_aggregate_stage_a(dev_tight),
                heldout_tight=_aggregate_stage_a(heldout_tight),
            ),
            baseline_44c14f59=dict(
                dev_standard=_aggregate_stage_a(old_std['runs']),
                dev_tight=_aggregate_stage_a(old_tight['runs']),
                heldout_tight=_aggregate_stage_a(old_ho['heldout_tight_runs']),
            ),
        ),
        dev_standard_runs=dev_std,
        dev_tight_runs=dev_tight,
        heldout_tight_runs=heldout_tight,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('output', type=Path)
    cli.add_argument('--wallet',type=int,default=None)
    cli.add_argument('--grant',type=int,default=360)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--controls',action='store_true',help='retain, cut and never only')
    group.add_argument('--leases',action='store_true',help='compare effect quotients and selective leases')
    group.add_argument('--formation',action='store_true',help='paid formation and rule-reuse controls')
    group.add_argument('--coverage',action='store_true',help='common coverage witness vs answer-region formation')
    group.add_argument('--renewal',action='store_true',help='unified residual continuation renewal 7-arm benchmark')
    group.add_argument('--renewal-heldout',action='store_true',help='frozen held-out corpus & world-regime adaptation benchmark')
    group.add_argument('--continuation-stage-a',action='store_true',help='Stage A funded continuation regression & Astra parity audit')
    group.add_argument('--continuation-stage-bc',action='store_true',help='Stage B/C joint continuation, exact oracle, and 5-axis certificate audit')
    group.add_argument('--continuation-stage-def',action='store_true',help='Stage D/E/F 4-layer policy inclusion, 3-tier stepping-stone lesion, and full 7-arm paired benchmark')
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory() as tmp:
        root, _ = unpack(Path(tmp))
        runtime = unified_body_type(root)
        runtime[2].P.torch.set_num_threads(1)
        files = [Path(__file__), Path(__file__).with_name('unified_body.py'),
                 Path(__file__).with_name('future_use.py'), EN_CORPUS, ZH_CORPUS,
                 Path(__file__).with_name('metered_material.py'),
                 Path(__file__).with_name('generative_closure.py')]
        if args.continuation_stage_a or args.continuation_stage_bc or args.continuation_stage_def:
            files.extend([
                ROOT / 'tests/test_lifecore_future_use.py',
                ROOT / 'lean/CGBAxioms/reviews/LifecoreFutureUse.lean',
            ])
        if args.continuation_stage_bc or args.continuation_stage_def:
            files.append(Path(__file__).with_name('joint_public_oracle.py'))
        file_hashes = {str(p.relative_to(ROOT).as_posix()): sha256(p.read_bytes()).hexdigest() for p in files}
        if args.continuation_stage_a:
            stage_a = _run_stage_a_suite(runtime)
            result = dict(
                contract='Stage A funded continuation survives paid refinement (18 tight + 9 standard)',
                caps=[3, 1, 3], block=8, reward=4, priors=PRIORS, files=file_hashes, **stage_a,
            )
            args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
            return
        if args.continuation_stage_bc:
            stage_bc = _run_stage_bc_suite(runtime)
            result = dict(
                contract='Stage B/C joint public continuation, exact oracle/V21.9 parity, 6 counterexamples, and 5-axis structure certificate audit',
                caps=[3, 1, 3], block=8, reward=4, priors=PRIORS, files=file_hashes, **stage_bc,
            )
            args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
            return
        if args.continuation_stage_def:
            stage_def = _run_stage_def_suite(runtime)
            result = dict(
                contract='Stage D/E/F 4-layer XuanGuan policy inclusion, 3-tier stepping-stone lesion & full 7-arm paired verification',
                caps=[3, 1, 3], block=8, reward=4, priors=PRIORS, files=file_hashes, **stage_def,
            )
            args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
            return
        if args.renewal_heldout:
            held = _run_heldout_suite(runtime)
            result = dict(
                contract='frozen held-out unseen UTF-8 corpus slices & world-regime adaptation',
                caps=[3, 1, 3], block=8, reward=4, priors=PRIORS, files=file_hashes, **held,
            )
            args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
            return

        runs = []
        modes = ('retain','cut','never') if args.controls else (
            'retain', 'cut', 'cold', 'never', 'exhaustive', 'fixed')
        if args.leases:
            modes = ('retain','project','select','select_cut','never')
        if args.formation:
            modes = ('grow', 'grow_cut', 'grow_direct', 'project', 'never')
        if args.coverage:
            modes = ('grow', 'cover', 'cover_cut', 'cover_direct', 'project', 'never')
        if args.renewal:
            modes = ('never', 'project', 'cover', 'cover_direct', 'renewal', 'renewal_once', 'renewal_direct')
        for seed in (35, 135, 235):
            by_mode = {}
            for mode in modes:
                r = run(runtime, seed, mode if mode != 'fixed' else 'retain', fixed=mode=='fixed',
                        wallet=args.wallet, grant=args.grant)
                print(seed, mode, r['cost'], r['counts'], round(r['decision_gain'],4), flush=True)
                runs.append(r)
                by_mode[mode] = r
            if args.leases:
                for k in ('stream','actions','costs','counts','balance','stops','parameter_schedule'):
                    assert by_mode['retain'][k] == by_mode['project'][k], (seed, k)
            if args.coverage and args.wallet is None and args.grant == 360:
                for m in ('cover', 'cover_cut', 'cover_direct'):
                    for k in ('stream', 'actions', 'parameter_schedule'):
                        assert by_mode['grow'][k] == by_mode[m][k], (seed, m, k)
        extra = {}
        if args.renewal:
            extra['v219_dp_oracle'] = audit_v219_dp_oracle(runtime)
            extra['survival_and_same_cut'] = audit_survival_and_same_cut(
                runtime, wallet=args.wallet, grant=args.grant,
            )
            extra['stepping_stone_lesion'] = audit_stepping_stone_lesion(
                runtime, wallet=(args.wallet or 430), grant=args.grant,
            )
        result = dict(contract='public weighted ranges; 48 proposal clocks; one early and one late slot',
                      caps=[3,1,3], initial_wallet=runtime[2].P.CAP if args.wallet is None else args.wallet,
                      grant_per_clock=args.grant, block=8, reward=4, priors=PRIORS,
                      files=file_hashes,
                      runs=runs, identical_cut=same_cut(runtime), **extra)
        args.output.write_text(json.dumps(result, allow_nan=False, separators=(',',':'))+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
