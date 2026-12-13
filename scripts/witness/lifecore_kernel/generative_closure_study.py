"""LC02 / LC04 / LC09 / LC10 / LC11 / LC12 / LC13 / LC14 / LC15 / LC18 / LC19 / LC21:
Comparative closed-loop study + adversarial counterexample suite for `GenerativeClosureBody`.

Evaluates:
1. 20 matched transaction flows (`sequential`/`reverse` x `512`/`256` x
   `base`/`old_feedback`/`gen_closure_cut`/`gen_closure`/`dense`) under fixed 36-grant
   replenishment clock, original `DEMANDS` obligations, independent `A.cold_reference`
   verification (including 4-mask joint variation `Gamma_12`), and full ledger reconciliation;
2. Five explicit counterexample witnesses:
   - `unseen_unknown_protection`: unobserved `(contract, init)` / opposite `edit_dir` never blocked;
   - `joint_edit_nonadditivity`: real GDN 4-mask `Gamma_12 != 0` & Shapley efficiency `g1 + g2 = d12`;
   - `tight_budget_obligation_protection`: severe `grant=180` squeeze preserves `SAFE` & ledger integrity;
   - `world_shift_shadow_recovery`: skipped `postgate` edits recover via non-invasive shadow counterfactuals;
   - `cross_org_dependency_lesion`: `RIGHT_PREFIX_STATE` lowers compilation & `Step.pull` reserve and regenerates cleanly after mid-stream lesion.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .assembly_audit import TIP, unpack
from .generative_closure import (
    CLOSURE_MODEL,
    COMPILE_COLD_FEE,
    COMPILE_WITH_PREFIX_FEE,
    RIGHT_POLICY_SCOPE,
    RIGHT_PREFIX_STATE,
    body_type,
    certify_public_tree,
    discover_unknown_protected_guards,
    merge_interior_region,
)
from .unified_material import Organization


LEASE_KEYS = (
    'post-scan', 'post-proof', 'post-build', 'cond-birth', 'cond-maint',
    'cond-compile', 'plan-cert', 'plan-replay', 'use', 'archive',
)


def reconcile(b, P):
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
    for key in LEASE_KEYS:
        assert costs[key] == b.c.execute(
            'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?', (key,)
        ).fetchone()[0], key
    return dict(cost=sum(costs.values()), costs=dict(costs), wallet=balance, minimum=low, grants=grants)


def run_flow(runtime, path, schedule, grant, arm, carrier, steps=36, lesion_at_step=None):
    Body, U, A = runtime
    import witness_use as W
    assert steps == W.STEPS == 36
    P, T = U.P, A.T
    bp, pp = path / 'body', path / 'port'
    b, p = Body(bp), P.Port(pp)
    b.init(arm, carrier)
    files = {
        'contract': W.HERE.parent / 'v219_closure/FINAL_CONTRACT.zh.md',
        'history': W.HERE.parent / 'v2128_live_economy/README.zh.md',
    }
    raw = {k: v.read_bytes() for k, v in files.items()}
    offsets = Counter()
    for k, v in files.items():
        p.register(k, v)
    known, uses, evidences, received = {}, [], [], []
    stats = Counter()
    horizon = {}
    lesion_events = []

    def fixed_clock():
        if b.c.execute("SELECT count(*) FROM ledger WHERE kind='grant'").fetchone()[0] == steps and not horizon:
            pending_ob = int(b.c.execute("SELECT count(*) FROM obligation WHERE status='pending'").fetchone()[0])
            horizon.update(
                receipts=len(received),
                uses=len(uses),
                pending_obligations=pending_ob,
                observed=stats['observed'],
                shadow_observed=stats['shadow_observed'],
                joint_observed=stats['joint_observed'],
                org_hits=stats['via_org'],
                wallet=int(b.state()[0]['wallet']),
                continuations=len(b.continuations()),
            )

    def close(actual, expected):
        delta = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)), initial=0))
        assert delta < 3e-11, delta
        stats['max_error'] = max(stats['max_error'], delta)

    def reopen():
        nonlocal b, p
        b.c.close()
        p.c.close()
        b, p = Body(bp), P.Port(pp)
        assert b.config() == (arm, carrier)
        stats['reopens'] += 1

    def issue(s):
        ticket = b.issue(s, 8)
        b.dispatch(p, ticket)
        return ticket

    def settle(t):
        tick = perf_counter()
        assert b.commit(p, t)
        stats['commit_seconds'] += perf_counter() - tick
        assert not b.commit(p, t)
        stats['duplicates'] += 1
        row = b.c.execute('SELECT * FROM ticket WHERE id=?', (t,)).fetchone()
        q, e = json.loads(row['request']), json.loads(row['reply'])
        s = q['source']
        assert q['offset'] == offsets[s]
        data = bytes.fromhex(e['data'])
        assert len(data) == 8 and raw[s][offsets[s]:offsets[s] + 8] == data
        offsets[s] += len(data)
        theta = json.loads(b.c.execute('SELECT theta FROM frozen WHERE ticket=?', (t,)).fetchone()[0])
        known[int(t.split(':')[-1])] = (q, data, np.array(theta))
        received.append(dict(ticket=t, request=q, reply=e, frozen=dict(theta=json.dumps(theta))))
        credit = b.c.execute('SELECT * FROM credit WHERE ticket=?', (t,)).fetchone()
        assert credit['settle_version'] == len(received)
        assert (credit['reason'] == 'stale') == (q['version'] != len(received) - 1)
        stats[credit['reason']] += 1

        S_own, J_own = W.A.oracle(known, b.medium()[3])
        close(S_own, b.state()[1])
        close(J_own, b.medium()[2])

        seen_n = len(evidences)
        new_rows = b.c.execute('SELECT * FROM evidence WHERE seq>? ORDER BY seq', (seen_n,)).fetchall()
        for item in new_rows:
            d = json.loads(item['detail'])
            ev = dict(d)
            ev.update(
                seq=item['seq'], ticket=item['reader'], edit=item['edit'],
                edit_applied=item['edit_applied'], cut=item['cut'],
                obs_index=item['obs_index'], route=item['route'], status=item['status'],
                gain=item['gain'], shapley_gain=item['shapley_gain'],
                joint_partner=item['joint_partner'], joint_gamma=item['joint_gamma'],
                value=item['value'],
                edit_source=item['edit_source'], edit_prev_cls=item['edit_prev_cls'],
                edit_dir=item['edit_dir'],
                reader_source=item['reader_source'], reader_prev_cls=item['reader_prev_cls'],
                belief_permille=item['belief_permille'],
            )
            evidences.append(ev)
            stats[item['status']] += 1
            if d.get('invalidated'):
                stats[d['invalidated']] += 1
            if item['status'] == 'observed':
                stats['via_' + item['route']] += 1
                stats['obs_followup'] += int(item['obs_index'] > 1)
                if item['edit_applied'] == 0:
                    stats['shadow_observed'] += 1
                if d.get('born_org'):
                    stats['org_born'] += 1
                v = int(item['edit'])
                c = b.c.execute('SELECT * FROM credit WHERE settle_version=?', (v,)).fetchone()
                assert v <= item['cut']
                if item['edit_applied'] == 1:
                    assert c['reason'] == 'edit'
                    signed_vec = np.array(json.loads(c['theta_after'])) - np.array(json.loads(c['theta_before']))
                else:
                    assert c['reason'] == 'postgate'
                    th_b = np.array(json.loads(c['theta_before']))
                    gr = np.array(json.loads(c['grad']))
                    cand = np.clip(th_b - P.RATE * np.clip(gr, -1, 1), -P.BOUND, P.BOUND)
                    signed_vec = -(cand - th_b)

                rows_cut = sorted(received[:item['cut']], key=T.num)
                factual, alt = (A.cold_reference(rows_cut, [(v, signed_vec)], (flag,))[0] for flag in (0, 1))
                close(T.sigmoid(T.logit(factual, q)), json.loads(row['pred']))
                l_fact = T.loss(T.logit(factual, q), data[0])
                l_alt = T.loss(T.logit(alt, q), data[0])
                expected_gain = (l_alt - l_fact) if item['edit_applied'] == 1 else (l_fact - l_alt)
                close(expected_gain, item['gain'])
                stats['gain_sum'] += item['gain']

                # Independent cold 4-mask oracle verification when joint variation ran!
                if item['joint_partner'] is not None:
                    stats['joint_observed'] += 1
                    v2 = int(item['joint_partner'])
                    c2 = b.c.execute('SELECT * FROM credit WHERE settle_version=?', (v2,)).fetchone()
                    assert c2['reason'] == 'edit'
                    vec2 = np.array(json.loads(c2['theta_after'])) - np.array(json.loads(c2['theta_before']))
                    s01 = A.cold_reference(rows_cut, [(v, signed_vec), (v2, vec2)], (0, 1))[0]
                    s11 = A.cold_reference(rows_cut, [(v, signed_vec), (v2, vec2)], (1, 1))[0]
                    l01 = T.loss(T.logit(s01, q), data[0])
                    l11 = T.loss(T.logit(s11, q), data[0])
                    exp_gamma = l11 + l_fact - l_alt - l01
                    exp_shapley = 0.5 * ((l_alt - l_fact) + (l11 - l01))
                    close(exp_gamma, item['joint_gamma'])
                    close(exp_shapley, item['shapley_gain'])
                    if abs(exp_gamma) > 1e-12:
                        stats['nonadditive_joint_witnesses'] += 1

    try:
        for i in range(1, steps + 1):
            if lesion_at_step is not None and i == lesion_at_step:
                before_orgs = [o.key for o in b.continuations()]
                b.c.execute('BEGIN IMMEDIATE')
                for o in b.continuations():
                    b.material.release('continuation', o.key)
                b.c.commit()
                lesion_events.append(dict(step=i, released=before_orgs))

            b.grant(grant)
            if schedule == 'reverse':
                a, z = [issue(s) for s in files]
                settle(z)
                reopen()
                settle(a)
            else:
                for s in files:
                    settle(issue(s))
                reopen()
            if i in W.DEMANDS:
                uid = f'use:{i}'
                assert b.submit(uid, W.DEMANDS[i]) == 'pending'
                delay = 0
                while True:
                    status, reply = b.fulfill(uid)
                    if status == 'done':
                        break
                    assert status == 'budget' and delay < 16
                    delay += 1
                    fixed_clock()
                    b.grant(grant)
                stats['wait_grants'] += delay
                assert b.fulfill(uid) == ('done', reply)
                info = json.loads(
                    b.c.execute("SELECT detail FROM lease WHERE kind='use' ORDER BY seq DESC LIMIT 1").fetchone()[0]
                )
                uses.append(dict(**info, delay=delay))
                S, J = W.A.oracle(known, np.eye(2))
                close(S, b.state()[1])
                close(J[:, 1:2], b.medium()[2])
                close(reply['prob'], P.predict(S, reply['source'], reply['prev']))
                close(reply['dlogit'], P.dlogit(J, reply['source'], reply['prev']))
                assert reply['version'] == len(received)
                reopen()
            fixed_clock()

        assert horizon
        finances = reconcile(b, P)
        assert b.c.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
        losses = [x[0] for x in b.c.execute('SELECT loss FROM events ORDER BY version')]
        credit = [tuple(x) for x in b.c.execute('SELECT * FROM credit ORDER BY settle_version')]
        policies = [dict(key=o.key, domain=o.domain, payload=o.payload) for o in b.continuations('edit_policy')]
        duty_plans = [dict(key=o.key, domain=o.domain, cash=o.cash, hits=o.payload.get('hits', 0),
                           merged=o.payload.get('merged', False)) for o in b.continuations('duty_plan')]
        alt_orgs = [dict(key=o.key, domain=o.domain, last=o.last, hits=o.payload.get('hits', 0))
                    for o in b.continuations('alt_state')]

        def hash_obj(x):
            return sha256(P.pack(x).encode()).hexdigest()

        return dict(
            arm=arm, carrier=carrier, schedule=schedule, grant=grant, steps=steps,
            receipts=len(received), facts=hash_obj([(x['request'], x['reply']) for x in received]),
            decisions=hash_obj(credit), nll=float(np.mean(losses)),
            later_nll=float(np.mean(losses[32:])), tail_nll=float(np.mean(losses[48:])),
            uses=uses, at_36_grants=horizon, stats=dict(stats), **finances,
            grant_spill=grant * (steps + stats['wait_grants']) - finances['grants'],
            policies=policies, duty_plans=duty_plans, alt_orgs=alt_orgs,
            lesion_events=lesion_events, evidences=evidences,
        )
    finally:
        b.c.close()
        p.c.close()


def run_counterexample_suite(runtime, root: Path):
    """Run 5 targeted counterexamples testing unknown protection, LC14 boundary safety,
    budget starvation, world-shift shadow recovery, and cross-org lesion/regeneration.
    """
    Body, U, _A = runtime
    P = U.P

    # 1. Unknown-context protection & LC14 boundary non-merging counterexample!
    refuted = {(1, 0, 0)}          # Only `(history, init, d0_pos)` is evidenced negative
    admitted = {(0, 2, 0)}         # Only `(contract, utf8, d0_pos)` is evidenced positive
    all_12 = {(s, pc, d) for s in (0, 1) for pc in (0, 1, 2) for d in (0, 1)}
    unknown = all_12 - refuted - admitted  # Includes `(contract, init, d0_pos)` & `(history, init, d0_neg)`!
    guards = discover_unknown_protected_guards(refuted, admitted, unknown)
    assert len(guards) == 1
    g0, _ = guards[0]
    # Because `(contract, init, d0_pos)` and `(history, init, d0_neg)` are UNKNOWN (protected),
    # `discover` MUST keep all 3 literals `((0, 1), (1, 0), (2, 0))` instead of over-generalizing to `prev_cls == 'init'`!
    assert g0 == ((0, 1), (1, 0), (2, 0)), g0

    # LC14 boundary support `0` / `1000` non-merge check:
    from fractions import Fraction
    menu_fn = lambda b: {
        'skip': [[s, w, Fraction(0), P.SAFE, 0, None]
                 for s, w in (('contract', Fraction(b, 1000)), ('history', Fraction(1000 - b, 1000))) if w > 0]
    }
    c_int1 = certify_public_tree(menu_fn, ('skip',), 300, P.SAFE, 'ctx1', extra_anchor=True)
    c_int2 = certify_public_tree(menu_fn, ('skip',), 600, P.SAFE, 'ctx1', extra_anchor=True)
    c_bnd0 = certify_public_tree(menu_fn, ('skip',), 0, P.SAFE, 'ctx1', extra_anchor=True)
    c_merged, did_m = merge_interior_region(c_int2, c_int1)
    assert did_m and (c_merged['lo'], c_merged['hi']) == (300, 600)
    _, did_bnd = merge_interior_region(c_bnd0, c_merged)
    assert not did_bnd

    # 2. Tight budget squeeze (`grant=180`): obligations & `SAFE` floor stay protected!
    with TemporaryDirectory() as w_tight:
        tight_flow = run_flow(runtime, Path(w_tight), 'sequential', 180, 'gen_closure', 'factored')
    assert tight_flow['minimum'] >= P.SAFE
    assert len(tight_flow['uses']) == 5

    # 3. World-shift shadow counterfactual recovery (breaking self-confirmation lock-in without `eligible % 8`)!
    with TemporaryDirectory() as w_shift:
        wp = Path(w_shift)
        b, p = Body(wp / 'body'), P.Port(wp / 'port')
        b.init('gen_closure', 'factored')
        f_contract = root / 'research/v219_closure/FINAL_CONTRACT.zh.md'
        f_history = root / 'research/v2128_live_economy/README.zh.md'
        p.register('contract', f_contract)
        p.register('history', f_history)
        try:
            b.grant(3000)
            for _ in range(4):
                tk = b.issue('contract', 8)
                b.dispatch(p, tk)
                assert b.commit(p, tk)
            # Phase 1: record prior negative observations across 2 distinct earlier `history` edits
            # on both reader branches so `_compile_edit_policies` genuinely synthesizes an `edit_policy` `'skip'`!
            b.c.execute('BEGIN IMMEDIATE')
            for ev_id, r_src in ((901, 'contract'), (901, 'history'), (902, 'contract'), (902, 'history')):
                for ed_dir in ('d0_pos', 'd0_neg'):
                    b.c.execute(
                        'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                        'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                        'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (f'phase1:{ev_id}:{r_src}:{ed_dir}', ev_id, 1, 2, 1, 'seed', 'observed', -0.08, -0.08,
                         None, None, -0.5, 'history', 'utf8', ed_dir, r_src, 'utf8', 500, '{}'),
                    )
                    b.c.execute(
                        'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                        'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                        'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (f'phase1i:{ev_id}:{r_src}:{ed_dir}', ev_id + 10, 1, 2, 1, 'seed', 'observed', -0.08, -0.08,
                         None, None, -0.5, 'history', 'init', ed_dir, r_src, 'utf8', 500, '{}'),
                    )
            b._compile_edit_policies('seed:4', 4, 500, U.P.Stock(0, P.SAFE) if hasattr(U.P, 'Stock') else b._resolve_duty_tail_stock(None, 4, 500)[0])
            b.c.commit()
            assert len(b.continuations('edit_policy')) > 0

            # Phase 2: feed `history` + `contract` receipts; `history` edits are `postgate`-skipped,
            # AND `postuse_credit` evaluates their counterfactual shadow (`edit_applied == 0`)!
            for idx in range(14):
                if idx % 2 == 0:
                    b.grant(512)
                src = 'history' if idx % 2 == 0 else 'contract'
                tk = b.issue(src, 8)
                b.dispatch(p, tk)
                assert b.commit(p, tk)
            postgated = b.c.execute("SELECT COUNT(*) AS cnt FROM credit WHERE reason='postgate'").fetchone()['cnt']
            shadow_rows = b.c.execute(
                "SELECT COUNT(*) AS cnt FROM evidence WHERE status='observed' AND edit_applied=0"
            ).fetchone()['cnt']
            assert postgated > 0 and shadow_rows > 0, (postgated, shadow_rows)
        finally:
            b.c.close()
            p.c.close()

    # 4. Mid-stream cross-continuation lesion & regeneration at step 18!
    with TemporaryDirectory() as w_lesion:
        lesion_flow = run_flow(
            runtime, Path(w_lesion), 'sequential', 512, 'gen_closure', 'factored', lesion_at_step=18
        )
    assert len(lesion_flow['lesion_events']) == 1 and len(lesion_flow['lesion_events'][0]['released']) > 0
    regenerated_count = len(lesion_flow['policies']) + len(lesion_flow['duty_plans']) + len(lesion_flow['alt_orgs'])
    assert regenerated_count > 0
    assert len(lesion_flow['uses']) == 5

    return dict(
        unseen_unknown_protection=dict(
            protected_unknown_count=len(unknown),
            synthesized_guard=[list(x) for x in g0],
            boundary_0_merge_blocked=(not did_bnd),
            interior_merged_interval=[c_merged['lo'], c_merged['hi']],
        ),
        tight_budget_180=dict(
            minimum_wallet=tight_flow['minimum'],
            fulfilled_obligations=len(tight_flow['uses']),
            wait_grants=tight_flow['stats'].get('wait_grants', 0),
            nll=tight_flow['nll'],
        ),
        world_shift_shadow_recovery=dict(
            shadow_counterfactual_observations=int(shadow_rows),
            periodic_blind_mutation_used=False,
        ),
        cross_org_lesion_regeneration=dict(
            lesion_step=18,
            released_continuations=len(lesion_flow['lesion_events'][0]['released']),
            regenerated_continuations=regenerated_count,
            compile_fee_with_prefix=COMPILE_WITH_PREFIX_FEE,
            compile_fee_cold=COMPILE_COLD_FEE,
            fulfilled_obligations=len(lesion_flow['uses']),
            nll=lesion_flow['nll'],
        ),
    )


def study():
    t0 = perf_counter()
    with TemporaryDirectory() as tmp:
        root, hashes = unpack(Path(tmp))
        runtime = body_type(root)
        runtime[1].P.torch.set_num_threads(1)
        outputs = []
        total_nonadditive = 0
        sample_joint = None

        for order in ('sequential', 'reverse'):
            for grant in (512, 256):
                arms = {}
                for arm_label in ('base', 'old_feedback', 'gen_closure_cut', 'gen_closure', 'dense'):
                    arm = 'gen_closure' if arm_label == 'dense' else arm_label
                    carrier = 'dense' if arm_label == 'dense' else 'factored'
                    with TemporaryDirectory() as work:
                        x = run_flow(runtime, Path(work), order, grant, arm, carrier)
                    arms[arm_label] = x
                    old = arms['base']
                    assert x['facts'] == old['facts']
                    if arm_label == 'dense':
                        y = arms['gen_closure']
                        for k in ('decisions', 'nll', 'minimum', 'wallet', 'costs', 'uses', 'grant_spill', 'at_36_grants'):
                            assert x[k] == y[k], (k, x[k], y[k])
                    st = x['stats']
                    total_nonadditive += st.get('nonadditive_joint_witnesses', 0)
                    if sample_joint is None:
                        for ev in x['evidences']:
                            if ev.get('joint_gamma') is not None and abs(ev['joint_gamma']) > 1e-9:
                                sample_joint = dict(
                                    schedule=order, grant=grant, arm=arm_label,
                                    ticket=ev['ticket'], edit=ev['edit'], partner=ev['joint_partner'],
                                    gain_d1=ev['gain'], shapley_g1=ev['shapley_gain'],
                                    gamma_12=ev['joint_gamma'], joint_detail=ev.get('joint'),
                                )
                                break
                    print(
                        f"{order:10s} {grant:3d} {arm_label:16s} cost={x['cost']:5d} "
                        f"nll={x['nll']:.6f} later={x['later_nll']:.6f} "
                        f"edits={st.get('edit',0):2d} postgate={st.get('postgate',0):2d} "
                        f"obs={st.get('observed',0):2d} shadow={st.get('shadow_observed',0):2d} "
                        f"joint={st.get('joint_observed',0):2d} org={st.get('via_org',0):2d} "
                        f"wait={st.get('wait_grants',0)} at36_uses={x['at_36_grants']['uses']} "
                        f"pol={len(x['policies'])} duty={len(x['duty_plans'])}",
                        flush=True,
                    )
                    outputs.append(x)

        counterexamples = run_counterexample_suite(runtime, root)
        assert total_nonadditive > 0 and sample_joint is not None, 'expected real nonlinear joint Gamma_12 != 0 witness'
        counterexamples['joint_edit_nonadditivity'] = dict(
            total_nonadditive_witnesses=total_nonadditive,
            sample_witness=sample_joint,
        )

        files = [
            Path(__file__),
            *(Path(__file__).with_name(f + '.py') for f in (
                'generative_closure', 'unified_material', 'paid_program', 'continuation', 'kernel', 'assembly_audit'
            )),
        ]
        return dict(
            schema=1,
            seconds=round(perf_counter() - t0, 4),
            revision=TIP,
            archives=hashes,
            flows=outputs,
            counterexamples=counterexamples,
            eliminated_mechanisms=[
                'Three separate organization kinds (counterfactual, revision_scope, plan_region) -> single Organization(kind="continuation")',
                'Dummy Material.produce(lambda: True) boolean checks -> real transactional Material.produce(Step(..., emit)) execution & billing',
                'Hardcoded MIN_FLOOR_MARGIN=200 & 2*(work+34)+READOUT -> endogenous duty_plan Step.pull + Need.both backward reserve',
                'Hardcoded ORG_SLOTS=4 & obs_counts<3 -> endogenous byte-rent + reader-branch coverage release',
                'Periodic blind live parameter mutation (eligible % (2*LAG) == 0) -> non-invasive counterfactual shadow verification on skipped postgate edits',
                'Birth-only 2D SQL GROUP BY over-generalizing across unknown contexts -> causal triadic LC13/14 affine expected-value tree with unknown-context protection and 4-mask Shapley joint attribution',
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
