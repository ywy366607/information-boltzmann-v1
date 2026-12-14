"""Paired finite future-use continuations on the canonical English/Chinese file port.

Run from the repository root with python -m scripts.witness.lifecore_kernel.future_use_study.
The independent second path below never supplies information to the running program.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .phase6_cumulative_study import EN_CORPUS, ZH_CORPUS, ROOT, unpack, reconcile_v6, unified_body_type
from .future_use import case_score, public_programs, score_curve, signed_score
from .metered_material import HAZARD, WORK_UNITS_PER_CASH
from .unified_material import pack

SOURCES = ('en_reader', 'zh_prose')
GOALS = ((0, 24), (1, 24), (0, 8), (1, 8))
PRIORS = ((6, 1, 2, 1), (1, 6, 1, 2), (0, 0, 5, 5))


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


def run(runtime, seed, mode, *, fixed=False, price='1/256', wallet=None, grant=360):
    Body, Port, U, _ = runtime
    P = U.P
    with TemporaryDirectory() as tmp:
        b, port = Body(Path(tmp)/'b'), Port(Path(tmp)/'p')
        try:
            b.init('unified_full', 'factored', wallet=wallet, policy='retain')
            for src, file in zip(SOURCES, (EN_CORPUS, ZH_CORPUS)):
                port.register(src, file)
            counts, actions, audit = Counter(), [], {}
            schedule_hash = sha256()
            worst = 0.
            gain = 0.
            occupancy = Counter()
            growth = []
            released = set()
            step_costs, proofs = [], []
            compiled_choice, witness_outcomes = {}, {}
            def deliver(ticket):
                b.dispatch(port, ticket)
                assert b.commit(port, ticket)
            for i, (cap, goal, n) in enumerate(schedule(seed)):
                b.grant(grant)
                port.world_cap(cap)
                src = SOURCES[i%2]
                t = b.issue(src, 8)
                opts = dict(reuse=mode, price=price)
                if fixed:
                    b.open_future(t, [[SOURCES[s], size, w] for (s, size), w in zip(GOALS, PRIORS[0])], **opts)
                else:
                    b.open_future(t, sources=SOURCES, **opts)
                deliver(t)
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
                if f['stage'] == 'early':
                    deliver(b.issue(*f['request']))
                if b.reveal_future(t, goal, n) == 'late':
                    deliver(b.issue(*b.future()['request']))
                record = json.loads(b.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (t,)).fetchone()[0])
                assert b.future() is None
                curve, err = cold_curve(b, P, record, state, [old, other])
                if 'formation' in record:
                    trace = record['formation']
                    assert trace['choice'] == f['formation']['choice']
                    assert bool(f['keep']) == (trace['choice'] != 'skip')
                    assert ('settled_fee' in trace) == (trace['choice']=='now' and record['complete'])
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
                    elif meta_tag in ('direct', 'decline_condense', 'bound_below_check', 'incomparable_no_persist'):
                        counts['meta_direct'] += 1
                    growth.append(dict(clock=i+1, seed=t, proposal=src, direction=f['direction'],
                                       completed=record['complete'], goal=record['goal'], **trace))
                worst = max(worst, err)
                if curve:
                    audit[t] = curve
                    gain += sum(curve)*int(f['edit'])
                    counts['completed'] += 1
                    counts['edit_helped'] += int(f['edit'] and sum(curve)>1e-10)
                    counts['edit_hurt'] += int(f['edit'] and sum(curve)<-1e-10)
                # Post-commit audit only. The solver cannot consult this registry.
                released.update(f.get('released', ()))
                assert not released.intersection(x[0] for x in f['checked'])
                assert not released.intersection(x[1] for x in f['hits'])
                occupancy['releases'] += len(f.get('released', ()))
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
                    uid = f'life:{i+1}'
                    assert b.submit(uid, src) == 'pending'
                    outcome, _ = b.fulfill(uid)
                    assert outcome == 'done', outcome
                    counts['original_duties'] += 1
                step_costs.append(b.state()[0]['wallet'])
            fin = reconcile_v6(b, P, init_wallet=wallet)
            if witness_outcomes:
                counts['max_witness_distinct_choices'] = max(len(v) for v in witness_outcomes.values())
            for k in ('future-rent', 'future-use', 'future-filter', 'future-rule'):
                assert fin['costs'].get(k,0) == b.c.execute(
                    'SELECT coalesce(sum(fee),0) FROM lease WHERE kind=?', (k,)).fetchone()[0]
            stream = [list(row) for row in b.c.execute(
                'SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY seq')]
            return dict(mode=mode, seed=seed, fixed=fixed, price=price, counts=dict(counts),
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
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory() as tmp:
        root, _ = unpack(Path(tmp))
        runtime = unified_body_type(root)
        runtime[2].P.torch.set_num_threads(1)
        runs = []
        modes = ('retain','cut','never') if args.controls else (
            'retain', 'cut', 'cold', 'never', 'exhaustive', 'fixed')
        if args.leases:
            modes = ('retain','project','select','select_cut','never')
        if args.formation:
            modes = ('grow', 'grow_cut', 'grow_direct', 'project', 'never')
        if args.coverage:
            modes = ('grow', 'cover', 'cover_cut', 'cover_direct', 'project', 'never')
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
        files = [Path(__file__), Path(__file__).with_name('unified_body.py'),
                 Path(__file__).with_name('future_use.py'), EN_CORPUS, ZH_CORPUS]
        files.extend([Path(__file__).with_name('metered_material.py'),
                      Path(__file__).with_name('generative_closure.py')])
        result = dict(contract='public weighted ranges; 48 proposal clocks; one early and one late slot',
                      caps=[3,1,3], initial_wallet=runtime[2].P.CAP if args.wallet is None else args.wallet,
                      grant_per_clock=args.grant, block=8, reward=4, priors=PRIORS,
                      files={str(p.relative_to(ROOT).as_posix()):sha256(p.read_bytes()).hexdigest() for p in files},
                      runs=runs, identical_cut=same_cut(runtime))
        args.output.write_text(json.dumps(result, allow_nan=False, separators=(',',':'))+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
