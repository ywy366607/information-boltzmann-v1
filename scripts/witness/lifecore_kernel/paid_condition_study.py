"""LC21 paired study: online conditional program persistence & maintenance vs cut,
wallet obligation reserve, and independent later receipt evidence vs 1st-byte noise.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from .assembly_audit import unpack, TIP
from .paid_condition import body_type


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
    for key in ('post-scan', 'post-proof', 'post-build', 'cond-birth', 'cond-maint', 'use', 'archive'):
        assert costs[key] == b.c.execute(
            'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?', (key,)).fetchone()[0], key
    return dict(cost=sum(costs.values()), costs=dict(costs), wallet=balance, minimum=low, grants=grants)


def run_flow(runtime, path, schedule, grant, arm, carrier, steps=36):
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

    def fixed_clock():
        if b.c.execute("SELECT count(*) FROM ledger WHERE kind='grant'").fetchone()[0] == steps:
            horizon.update(
                receipts=len(received), uses=len(uses),
                observed=stats['observed'], cond_hits=stats['via_cond'],
                wallet=b.state()[0]['wallet'],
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

        # Verify every new evidence record generated during this commit.
        seen_n = len(evidences)
        new_rows = b.c.execute('SELECT * FROM evidence WHERE seq>? ORDER BY seq', (seen_n,)).fetchall()
        for item in new_rows:
            d = json.loads(item['detail'])
            ev = dict(d)
            ev.update(
                seq=item['seq'], ticket=item['reader'], edit=item['edit'], cut=item['cut'],
                obs_index=item['obs_index'], route=item['route'], status=item['status'],
                gain=item['gain'], value=item['value'],
            )
            evidences.append(ev)
            stats[item['status']] += 1
            if d.get('invalidated'):
                stats[d['invalidated']] += 1
            stats['expired_on_scan'] += d.get('expired_on_scan', 0)
            if item['status'] == 'observed':
                stats['via_' + item['route']] += 1
                stats['obs_first'] += int(item['obs_index'] == 1)
                stats['obs_followup'] += int(item['obs_index'] > 1)
                stats['new_eligibility'] += int(bool(d.get('extra')))
                if d.get('born_cond'):
                    stats['cond_born'] += 1
                if item['route'] == 'cond':
                    stats['saved_at_cond'] += d['alternative'] - d['quote']
                # Independent cold oracle verification for EVERY observation (`obs_index = 1, 2, 3`).
                v = item['edit']
                c = b.c.execute('SELECT * FROM credit WHERE settle_version=?', (v,)).fetchone()
                assert c['reason'] == 'edit' and v <= item['cut']
                delta = np.array(json.loads(c['theta_after'])) - np.array(json.loads(c['theta_before']))
                rows = sorted(received[:item['cut']], key=T.num)
                factual, alt = (A.cold_reference(rows, [(v, delta)], (flag,))[0] for flag in (0, 1))
                close(T.sigmoid(T.logit(factual, q)), json.loads(row['pred']))
                gain = T.loss(T.logit(alt, q), data[0]) - T.loss(T.logit(factual, q), data[0])
                close(gain, item['gain'])
                stats['gain_sum'] += item['gain']

    try:
        for i in range(1, steps + 1):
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
                info = json.loads(b.c.execute("SELECT detail FROM lease WHERE kind='use' ORDER BY seq DESC LIMIT 1").fetchone()[0])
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

        # Audit 1st observation vs independent later observations per edit.
        by_edit = {}
        for ev in evidences:
            if ev['status'] == 'observed':
                by_edit.setdefault(ev['edit'], []).append(ev)
        later_audit = dict(
            edits_with_followup=0,
            confirmed_sign=0,
            reversed_sign=0,
            total_followup_obs=0,
            examples=[],
        )
        for edit_v, rows_e in sorted(by_edit.items()):
            if len(rows_e) >= 2:
                later_audit['edits_with_followup'] += 1
                g1 = rows_e[0]['gain']
                g_later = sum(r['gain'] for r in rows_e[1:])
                later_audit['total_followup_obs'] += len(rows_e) - 1
                same = (g1 > 0 and g_later > 0) or (g1 < 0 and g_later < 0)
                if same:
                    later_audit['confirmed_sign'] += 1
                else:
                    later_audit['reversed_sign'] += 1
                later_audit['examples'].append(dict(
                    edit=edit_v,
                    obs_count=len(rows_e),
                    gain_first=g1,
                    gain_later_sum=g_later,
                    tickets=[r['ticket'] for r in rows_e],
                    routes=[r['route'] for r in rows_e],
                    sign_same=same,
                ))

        def digest(x):
            return sha256(P.pack(x).encode()).hexdigest()

        return dict(
            arm=arm, carrier=carrier, schedule=schedule, grant=grant, steps=steps,
            receipts=len(received), facts=digest([(x['request'], x['reply']) for x in received]),
            decisions=digest(credit), nll=float(np.mean(losses)), later_nll=float(np.mean(losses[32:])),
            uses=uses, at_36_grants=horizon, stats=dict(stats), **finances,
            grant_spill=grant * (steps + stats['wait_grants']) - finances['grants'],
            later_audit=later_audit, evidences=evidences,
        )
    finally:
        b.c.close()
        p.c.close()


def study():
    with TemporaryDirectory() as tmp:
        root, hashes = unpack(Path(tmp))
        runtime = body_type(root)
        runtime[1].P.torch.set_num_threads(1)
        outputs = []
        for order in ('sequential', 'reverse'):
            for grant in (512, 256):
                arms = {}
                for arm_label in ('base', 'cut_cond', 'cond_reuse', 'cond_duty', 'dense'):
                    arm = 'cond_duty' if arm_label == 'dense' else arm_label
                    carrier = 'dense' if arm_label == 'dense' else 'factored'
                    with TemporaryDirectory() as work:
                        x = run_flow(runtime, Path(work), order, grant, arm, carrier)
                    arms[arm_label] = x
                    old = arms['base']
                    assert x['facts'] == old['facts']
                    assert x['decisions'] == old['decisions'] and x['nll'] == old['nll']
                    if arm_label == 'dense':
                        y = arms['cond_duty']
                        for k in ('minimum', 'wallet', 'costs', 'uses', 'grant_spill', 'at_36_grants'):
                            assert x[k] == y[k]
                        for u, v in zip(x['evidences'], y['evidences'], strict=True):
                            for k in ('gain', 'value'):
                                assert abs((u.get(k) or 0.0) - (v.get(k) or 0.0)) < 3e-10
                            assert {k: w for k, w in u.items() if k not in ('gain', 'value')} == {
                                k: w for k, w in v.items() if k not in ('gain', 'value')}
                    st = x['stats']
                    la = x['later_audit']
                    print(
                        f"{order:10s} {grant:3d} {arm_label:10s} cost={x['cost']:5d} "
                        f"obs={st.get('observed', 0):2d} (fup={st.get('obs_followup', 0):2d}, "
                        f"cond={st.get('via_cond', 0):2d}, hole={st.get('invalidated_late_hole', 0)}) "
                        f"wait={st.get('wait_grants', 0):2d} at36={x['at_36_grants']} "
                        f"follow={la['edits_with_followup']} conf={la['confirmed_sign']} rev={la['reversed_sign']}",
                        flush=True,
                    )
                    outputs.append(x)

        files = [
            Path(__file__),
            *(Path(__file__).with_name(f + '.py') for f in ('paid_condition', 'paid_program', 'continuation', 'kernel', 'assembly_audit')),
        ]
        return dict(
            revision=TIP,
            archives=hashes,
            flows=outputs,
            files={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        )


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    result = study()
    out_path = Path(sys.argv[1])
    with out_path.open('w', encoding='utf-8') as out:
        json.dump(result, out, ensure_ascii=False)
