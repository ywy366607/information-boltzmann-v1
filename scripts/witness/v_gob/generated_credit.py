"""Demand-driven generation on frozen V21.35 writes. No future label in compilation."""
from dataclasses import replace
from time import perf_counter_ns
import numpy as np
import sympy as sp

from ..edit_use_cut import issued_batches
from ..use_time import bits, D, H
from ..use_time_report import advance_state, contract, loss, module, read_trace, source_files
from .production import Step, choose, derive, first_use, requirement
from .requirements import Phase, Stock

# Permission to run the old law is separate from its use as a lemma.
RUN, LEMMA, SOURCE, LOWER, RATIO = (1 << i for i in range(5))
a, b, x, I, K = sp.symbols('a b x I K')
A = a*(I-b*K)
shifted = A.subs(a, a*x/(1-a+a*x))


def certificate(coeff):
    c = sum(v*t for v, t in zip(coeff, (1, a, b), strict=True))
    if sp.expand(a*(1-a)*sp.diff(A, a)-c*A) != 0:
        raise ValueError('stale or invalid relation')
    return c


def prove(r):
    # Key, value and B are invariant under this logit edit. Never divide by a matrix.
    if r.free_symbols - {a, b, x} or sp.cancel(shifted-r*A) != 0:
        raise ValueError('failed finite identity')
    return sp.lambdify((a, b, x), r, 'math')


def lift(c):
    # Normalised [1/1] candidate, R(1)=1, R'(1)=c. The tangent alone is insufficient.
    return prove(x/(x+(1-x)*c))


def rebuild():
    # Independent cold solution by coefficient comparison in the original generator.
    term = sp.Poly(A, I, K).terms()[0][0]
    r = sp.Poly(shifted, I, K).coeff_monomial(term)/sp.Poly(A, I, K).coeff_monomial(term)
    return prove(sp.cancel(r))


def leaf(ratio):
    # Pull query and residual back one byte. The weight on an earlier contribution
    # contains precisely the edits strictly AFTER that contribution.
    def execute(steps, query, residual, weights, out):
        (key, value, av, bv, factors), = steps
        dot = (key*query).sum(1)
        write = (2/H)*bv*dot.sum()*value
        out += weights[:, None]*write
        weights *= ratio(av, bv, factors)
        return av*(query-bv*dot[:, None]*key), residual-write, weights, out
    return execute


def double(child):
    def execute(steps, *args):
        n = len(steps)//2
        return child(steps[:n], *child(steps[n:], *args))
    return execute


def plans(width, cold=1, shortcut=False):
    # Charge one per construction, plus cold coefficient extraction. The sensitivity
    # check admits equally cheap direct normalisation. No numerical price fitted.
    def rule(name, uses, makes, emit, fee=1):
        return Step(name, uses, Phase(fee, fee), makes, emit)
    rules = [rule('lift', LEMMA, RATIO, lift),
             rule('rebuild', SOURCE, RATIO, lambda _: rebuild(), 1+cold),
             rule('byte', LOWER | RATIO, RATIO*2, lambda _, r: leaf(r))]
    if shortcut:
        rules.append(rule('known', SOURCE, RATIO, lambda _: prove(x/(1-a+a*x))))
    bit, n = RATIO*2, 1
    while n < width:
        n *= 2
        rules.append(rule(f'word{n}', LOWER | bit, bit*2, lambda _, p: double(p)))
        bit *= 2
    if n != width:
        raise ValueError('archived power-of-two word required')
    return derive(Stock(bit), rules), bit


def lower(packets, delta):
    steps = []
    for i, packet in enumerate(packets):
        av, bv = packet.gates()
        factors = np.exp([delta if mask & (1 << i) else 0. for mask in range(1 << len(packets))])
        for byte, k in zip(packet.data, packet.keys()):
            steps.append((k, 2*bits(byte)-1, av, bv, factors))
    return steps


def predict(program, steps, read):
    size = len(steps[0][-1])
    _, carry, w, y = program(steps, read.k, read.logits, np.ones(size), np.zeros((size, D)))
    return y + w[:, None]*carry


def baseline(write, read, delta):
    result = []
    for mask in range(1 << len(write.packets)):
        s = write.state
        for i,p in enumerate(write.packets):
            s = advance_state(s, p if not mask & (1 << i) else
                              replace(p, theta=(p.theta[0]+delta, p.theta[1])))
        result.append(contract(s, read.k))
    return np.stack(result)


def events(groups):
    # Issue reads precede all writes in that batch. Each packet consumes its own
    # frozen gate, including packets returned in reverse order.
    state, gate = 'initial', 'birth'
    for g in groups:
        yield 'read:'+g.ticket, (state,)
        frozen = 'frozen:'+g.ticket
        yield frozen, (gate,)
        for i in range(len(g.packets)):
            prev, state = state, f'state:{g.version+i+1}'
            yield state, (prev, frozen)
        gate = 'edit:'+g.ticket
        yield gate, (frozen, 'read:'+g.ticket)


def issue_cut(groups):
    graph = list(events(groups))
    reads = {'read:'+g.ticket for g in groups}
    return {g.ticket:first_use(graph, 'edit:'+g.ticket, reads) for g in groups}


def timed(fn, *args):
    start = perf_counter_ns()
    value = fn(*args)
    return value, perf_counter_ns()-start


def stream(path):
    rows = read_trace(path)['rows']
    sources = source_files(path.name.startswith('new'))
    for row in rows:
        q = row['request']
        data = sources[q['source']].read_bytes()[q['offset']:q['offset']+q['n']]
        assert data == bytes.fromhex(row['reply']['data'])
    report = rows[0]['report']['compiler']
    assert report['origin'] == rows[0]['ticket']
    coeff = report['rule']['0']
    c = certificate(coeff)
    groups = list(issued_batches(path))
    cuts = issue_cut(groups)
    # Only the schedule, certificate and width are public at generation time.
    width = sum(len(p.data) for p in groups[0].packets)
    (options, goal), solve_ns = timed(plans, width)
    common = RUN | SOURCE | LOWER
    values = {RUN:c, SOURCE:A, LOWER:leaf}
    programs, fees, logs, times = {}, {}, {}, {}
    cheap = plans(width, shortcut=True)[0]
    for arm, extra, choices in [('live',LEMMA,options), ('cut',0,options),
                                ('cut_with_known_ratio',0,cheap)]:
        rights = common | extra
        p = choose(choices, Stock(rights, 100))
        fees[arm] = p.entry.cash
        entry = Stock(rights, fees[arm])
        (env, logs[arm]), times[arm] = timed(p.run, entry, {**values, **({LEMMA:c} if extra else {})})
        assert env[RUN] == c and goal in env
        programs[arm] = env[goal]
        if extra:
            live = env
    # Regress the same goal with each already produced intermediate as the only
    # retained lemma. Execution handles survive withdrawal of production rights.
    reuse = {}
    for bit in sorted(k for k in live if RATIO <= k < goal):
        warm = choose(options, Stock(common | bit, 100))
        made, _ = warm.run(Stock(common | bit, warm.entry.cash), {**values, bit:live[bit]})
        programs[str(bit)] = made[goal]
        reuse[str(bit)] = warm.entry.cash
    def cuts_for(choices):
        feasible = [p for p in choices if p.entry.tools & ~(common|LEMMA) == 0]
        return [s.tools for s in requirement(feasible).at_budget(fees['live']).blockers().minima]
    trace, run_ns, dense_ns = [], 0, 0
    for i,src in enumerate(groups):
        if src.menu is None or cuts[src.ticket] is None:
            continue
        write = groups[i+1]
        read = next(g for g in groups if 'read:'+g.ticket == cuts[src.ticket])
        assert read.version == write.version+len(write.packets)
        np.testing.assert_allclose(src.after, write.before, atol=1e-12, rtol=0)
        delta = src.before[0]-src.after[0]
        def run(prog):
            return predict(prog, lower(write.packets,delta), read)
        predicted, elapsed = timed(run, programs['live'])
        run_ns += elapsed
        dense, elapsed = timed(baseline, write, read, delta)
        dense_ns += elapsed
        for name, prog in programs.items():
            if name != 'live':
                np.testing.assert_allclose(predicted, run(prog), atol=3e-11, rtol=0)
        error = float(abs(predicted-dense).max())
        assert error < 3e-11
        # Only now reveal the target. A partial mask is a diagnostic, not a new observation.
        scores = loss(predicted, read.target)
        trace.append(dict(origin=src.ticket, write=write.ticket, first=read.ticket,
                          error=error, gain=float(scores[-1]-scores[0]),
                          deltas=(scores-scores[0]).tolist()))
    return dict(file=path.name, origin=report['origin'], width=width, first=len(trace),
                admission=fees, tight_cuts=cuts_for(options), known_cuts=cuts_for(cheap),
                reuse= reuse,
                generated=logs, max_error=max(t['error'] for t in trace),
                gain=sum(t['gain'] for t in trace), comparisons=trace,
                ns=dict(plan=solve_ns, generate=times, generated_queries=run_ns, direct_queries=dense_ns))


def run():
    return [stream(p) for p in sorted(module('V21.35').glob('*auto.json.gz'))]
