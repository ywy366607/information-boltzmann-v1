"""LC21. The V21.33 demands and V21.32 post-use readers spend one wallet."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from .assembly_audit import unpack, TIP
from .paid_program import body_type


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
        assert balance >= P.SAFE and balance+sum(held.values()) <= P.CAP
    assert not held and P.CAP+grants-sum(costs.values()) == balance == b.state()[0]['wallet']
    for key in ('post-scan','post-proof','post-build','use','archive'):
        assert costs[key] == b.c.execute(
            'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?',(key,)).fetchone()[0]
    return dict(cost=sum(costs.values()), costs=dict(costs), wallet=balance, minimum=low, grants=grants)


def run(runtime, path, schedule, grant, arm, carrier, steps=36):
    Body, U, A = runtime
    import witness_use as W
    assert steps == W.STEPS == 36
    P, T = U.P, A.T
    bp, pp = path/'body', path/'port'
    b, p = Body(bp), P.Port(pp)
    b.init(arm,carrier)
    files = {'contract':W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md',
             'history':W.HERE.parent/'v2128_live_economy/README.zh.md'}
    raw = {k:v.read_bytes() for k,v in files.items()}
    offsets = Counter()
    for k,v in files.items():
        p.register(k,v)
    known, uses, posts, received = {}, [], [], []
    stats = Counter()
    horizon = {}
    def fixed_clock():
        if b.c.execute("SELECT count(*) FROM ledger WHERE kind='grant'").fetchone()[0] == steps:
            horizon.update(receipts=len(received), uses=len(uses), paid=stats['observed'],
                           wallet=b.state()[0]['wallet'])
    def close(actual, expected):
        delta = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected)),initial=0))
        assert delta < 3e-11, delta
        stats['max_error'] = max(stats['max_error'],delta)

    def reopen():
        nonlocal b,p
        b.c.close()
        p.c.close()
        b,p = Body(bp),P.Port(pp)
        assert b.config() == (arm,carrier)
        stats['reopens'] += 1

    def issue(s):
        ticket = b.issue(s,8)
        b.dispatch(p,ticket)
        return ticket

    def settle(t):
        tick = perf_counter()
        assert b.commit(p,t)
        stats['commit_seconds'] += perf_counter()-tick
        assert not b.commit(p,t)
        stats['duplicates'] += 1
        row = b.c.execute('SELECT * FROM ticket WHERE id=?',(t,)).fetchone()
        q,e = json.loads(row['request']),json.loads(row['reply'])
        s = q['source']
        assert q['offset'] == offsets[s]
        data = bytes.fromhex(e['data'])
        assert len(data)==8 and raw[s][offsets[s]:offsets[s]+8] == data
        offsets[s] += len(data)
        theta = json.loads(b.c.execute('SELECT theta FROM frozen WHERE ticket=?',(t,)).fetchone()[0])
        known[int(t.split(':')[-1])] = (q,data,np.array(theta))
        received.append(dict(ticket=t,request=q,reply=e,frozen=dict(theta=json.dumps(theta))))
        credit = b.c.execute('SELECT * FROM credit WHERE ticket=?',(t,)).fetchone()
        assert credit['settle_version'] == len(received)
        assert (credit['reason']=='stale') == (q['version']!=len(received)-1)
        stats[credit['reason']] += 1
        item = b.c.execute('SELECT * FROM postuse WHERE reader=?',(t,)).fetchone()
        if item is not None:
            d = json.loads(item['detail'])
            posts.append(dict(ticket=t,version=q['version'],status=item['status'],edit=item['edit'],**d))
            stats[item['status']] += 1
            if item['status']=='observed':
                assert d['cash']-d['fee']>=d['minimum'] and d['cut']==q['version']
                stats['via_'+d['route']] += 1
                stats['excluded'] += d['blocked']
                stats['new_eligibility'] += d['extra']
                stats['saved_at_same_cut'] += d['alternative']-d['fee']
                stats['retained'] += d['kept']
                stats['proof_prefix'] += d['inert']
                stats['full'] += d['full']
                # Independent oracle evaluates both complete words only AFTER commit.
                v = item['edit']
                c = b.c.execute('SELECT * FROM credit WHERE settle_version=?',(v,)).fetchone()
                assert c['reason']=='edit' and v <= d['cut']
                delta = np.array(json.loads(c['theta_after']))-np.array(json.loads(c['theta_before']))
                rows = sorted(received[:d['cut']],key=T.num)
                assert any(T.issued(x)>=v and T.data(x) for x in rows)
                factual, alt = (A.cold_reference(rows,[(v,delta)],(flag,))[0] for flag in (0,1))
                close(T.sigmoid(T.logit(factual,q)),json.loads(row['pred']))
                gain = T.loss(T.logit(alt,q),data[0])-T.loss(T.logit(factual,q),data[0])
                close(gain,d['gain'])
                stats['gain'] += d['gain']
            if item['status']=='build-budget':
                assert d['cash']-d['quote']<d['minimum']
    try:
        for i in range(1,steps+1):
            b.grant(grant)
            if schedule=='reverse':
                a,z = [issue(s) for s in files]
                settle(z)
                reopen()
                settle(a)
            else:
                for s in files:
                    settle(issue(s))
                reopen()
            if i in W.DEMANDS:
                uid = f'use:{i}'
                assert b.submit(uid,W.DEMANDS[i])=='pending'
                delay = 0
                while True:
                    status,reply = b.fulfill(uid)
                    if status=='done':
                        break
                    assert status=='budget' and delay < 16
                    delay += 1
                    fixed_clock()
                    b.grant(grant)
                stats['wait_grants'] += delay
                assert b.fulfill(uid) == ('done',reply)
                info = json.loads(b.c.execute("SELECT detail FROM lease WHERE kind='use' ORDER BY seq DESC LIMIT 1").fetchone()[0])
                stats['alpha_hot'] += bool(info['start'])
                uses.append(dict(**info,delay=delay))
                # V21.33 double-Jet oracle, independent of the retained state.
                S,J = W.A.oracle(known,np.eye(2))
                close(S,b.state()[1])
                close(J[:,1:2],b.medium()[2])
                close(reply['prob'],P.predict(S,reply['source'],reply['prev']))
                close(reply['dlogit'],P.dlogit(J,reply['source'],reply['prev']))
                assert reply['version'] == len(received)
                reopen()
            fixed_clock()
        assert horizon
        finances = reconcile(b,P)
        for k,v in [('post-scan','scan'),('post-proof','proof'),('post-build','fee')]:
            assert sum(d.get(v,0) for d in posts)==finances['costs'].get(k,0)
        assert b.c.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        assert len({x['edit'] for x in posts if x['status']=='observed'}) == stats['observed']
        losses = [x[0] for x in b.c.execute('SELECT loss FROM events ORDER BY version')]
        credit = [tuple(x) for x in b.c.execute('SELECT * FROM credit ORDER BY settle_version')]
        def digest(x):
            return sha256(P.pack(x).encode()).hexdigest()
        return dict(arm=arm,carrier=carrier,schedule=schedule,grant=grant,steps=steps,
                    receipts=len(received), facts=digest([(x['request'],x['reply']) for x in received]),
                    decisions=digest(credit), nll=float(np.mean(losses)), later_nll=float(np.mean(losses[32:])),
                    uses=uses,at_36_grants=horizon,stats=dict(stats),**finances,
                    grant_spill=grant*(steps+stats['wait_grants'])-finances['grants'], posts=posts)
    finally:
        b.c.close()
        p.c.close()


def study():
    with TemporaryDirectory() as tmp:
        root, hashes = unpack(Path(tmp))
        runtime = body_type(root)
        runtime[1].P.torch.set_num_threads(1)
        outputs = []
        for order in ('sequential','reverse'):
            for grant in (512,256):
                arms = {}
                for arm in ('base','cold','cut','full','reuse','feedback','dense'):
                    with TemporaryDirectory() as work:
                        x = run(runtime, Path(work), order, grant,
                                'reuse' if arm=='dense' else arm,
                                'dense' if arm=='dense' else 'factored')
                    arms[arm] = x
                    old = arms['base']
                    assert x['facts'] == old['facts']
                    if arm!='feedback':
                        assert x['decisions']==old['decisions'] and x['nll']==old['nll']
                    if arm=='dense':
                        y = arms['reuse']
                        for k in ('minimum','wallet','costs','uses','grant_spill','at_36_grants'):
                            assert x[k]==y[k]
                        for u,v in zip(x['posts'],y['posts'],strict=True):
                            for k in ('gain','value'):
                                assert abs(u.get(k,0.)-v.get(k,0.))<3e-10
                            assert {k:w for k,w in u.items() if k not in ('gain','value')} == {
                                k:w for k,w in v.items() if k not in ('gain','value')}
                    st = x['stats']
                    print(order, grant, arm, x['cost'],st.get('observed',0),st.get('via_archive',0),
                          st.get('via_shadow',0),st.get('new_eligibility',0),st.get('wait_grants',0),
                          round(x['nll'],6), flush=True)
                    outputs.append(x)
        files = [Path(__file__),*(Path(__file__).with_name(f+'.py') for f in
                 ('paid_program','continuation','kernel','assembly_audit'))]
        return dict(revision=TIP,archives=hashes,flows=outputs,
                    files={f.name:sha256(f.read_bytes()).hexdigest() for f in files})


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    result = study()
    with Path(sys.argv[1]).open('x',encoding='utf8') as out:
        json.dump(result,out,ensure_ascii=False)

