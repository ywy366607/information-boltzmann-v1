"""Checks of program world v5 mechanics (not of its hypothesis)."""
import random

import program_world as P


def setup_module():
    P.configure('base')


def test_join_never_skips_a_deep_lossy_lookup():
    body = P.Body(P.ARMS['cold'])
    seq = [3, 5, 3, 5, 0]                           # sq half sq half inc: wide preimages
    t = P.compose(seq)
    xs = list(P.Q) + [1, 2, 3, 8, 9]
    prog, nodes = P.find(body, xs, [t[x] for x in xs], 10 ** 6)
    assert prog is not None and all(body.run(prog)[x] == t[x] for x in xs)


def test_probes_are_fresh_for_every_submission():
    W = P.make_world(0)
    body = P.Body(P.ARMS['cold'])
    stream = W['streams'][0]
    prog, tab, nodes, contacts, xs = P.learn(body, W['targets'][0], stream, P.CAP)
    seen = set(xs) - set(P.Q)
    assert seen <= set(stream) and len(set(stream)) == len(stream)
    assert contacts >= len(xs) + P.N_PROBE


def test_settlement_is_charged_and_only_under_competition():
    P.configure('base', dict(LIB_BUDGET=1))
    body = P.Body(P.ARMS['value_keep'])
    e = body.add('family', P.compose([1, 2, 0]), [1, 2, 0], 0, fam=0)
    t = P.compose([1, 2, 0, 3])
    xs = list(P.Q) + [1, 2, 3]
    ys = [t[x] for x in xs]
    prog, _ = P.find(body, xs, ys, 10 ** 5)
    assert e['id'] in prog
    m = body.maint
    body.judge = 10 ** 6
    body.settle(1, xs, ys, prog)
    assert body.maint > m and e['acc'][0][P.DELTA] > 0
    P.configure('base', dict(LIB_BUDGET=5))
    body2 = P.Body(P.ARMS['value_keep'])
    e2 = body2.add('family', P.compose([1, 2, 0]), [1, 2, 0], 0, fam=0)
    m2 = body2.maint
    body2.settle(1, xs, ys, prog and [e2['id'] if i == e['id'] else i for i in prog])
    assert body2.maint == m2 and e2['acc'][0][2 + P.DELTA] == 0
    P.configure('base')


def test_release_by_value_drops_lowest_estimate():
    P.configure('base', dict(LIB_BUDGET=1))
    body = P.Body(P.ARMS['value_keep'])
    a = body.add('family', P.compose([1, 2]), [1, 2], 0, fam=0)
    b = body.add('family', P.compose([2, 4]), [2, 4], 1, fam=1)
    a['acc'][body.active()][P.DELTA] = 100.0
    a['acc'][body.active()][2 + P.DELTA] = 1.0
    out = P.release(body, 1, None)
    assert out == [b['id']]
    P.configure('base')


def test_condense_finds_a_recurring_segment_that_helps_old_work():
    P.configure('base')
    body = P.Body(P.ARMS['value'])
    body.judge = 10 ** 7
    motif = [3, 5]
    hist = []
    for k, rest in enumerate(([0, 1], [2, 4], [1, 4])):
        seq = motif + rest + motif
        t = P.compose(seq)
        body.add('family', t, seq, k, fam=k)
        xs = list(P.Q) + random.Random(k).sample([x for x in range(P.M) if x not in P.Q], 5)
        hist.append((k, xs, [t[x] for x in xs], 10 ** 4))
    w = P.condense(body, 3, hist, P.make_world(0))
    assert w is not None and len(w["seq"]) >= 2 and P.contains(w["seq"], motif) or (w is not None and P.contains(motif + [0, 1] + motif, w["seq"]))
