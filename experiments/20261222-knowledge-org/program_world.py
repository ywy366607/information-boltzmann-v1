"""CPU prototype: can reuse compound in a program world? (experiment, expires 2027-01-31)

Why this world. In regression-style learning the cost of a family is proportional to its unknown
dimensions, so reuse gives at most a constant factor and, with persistent novelty, degrades as stored
errors stack (ledger 12-25 后续十二, insight #109). Search has a different cost law: finding a rule
of depth L among b operations costs about b^L, and a library that turns a sub-routine into one token
shortens L, so savings can compound. This file tests whether that happens when the six conditions
(retention, channel, routing, grain, economy, re-anchoring) hold, and whether cutting each one hurts.

World. Functions on the dial Z_101 built from six primitives (inc, dbl, tri, sq, neg, half). Family k
is a sequence of slots; each slot is a hidden motif (two primitives) reused from a growing pool with
preferential attachment (reusable share grows with what has been seen), a fresh motif with
probability eta=0.3 (persistent novelty), or, at most once per family, a whole earlier family (p=0.15).
Slot counts grow 2,2,2,3,3,3,3,4,4,4,4,4, so cold cost grows with the hypothesis space. Each family
has 12 sealed probes the learner never sees; the world passes a submission at >= 11/12 (a tolerant
mark, like the linear world's threshold, so a near-miss product can enter the library).

Learner. Iterative-deepening enumeration over token sequences in order of description length (bits).
Tokens are the primitives plus library entries; a library entry is a stored product (a program over
primitives, addressable, run exactly). Cost = search nodes (one token application each, the compute
analogue of GPU seconds) and contacts (examples drawn from the world, exam rounds included).
Arms (each differs from 'full' in one factor):
  full        library of her own products, usage prior (routing), refactor (extract sub-routines shared
              by >= 2 products: grain), verify on 3 extra examples before submitting (re-anchor),
              priced library (add only fragments with gain >= 2, at most 2 per family; release entries
              unused for 4 families)
  cold        primitives only
  randlib     library entries are random programs of the same length as her products (cuts retention
              of her own products; machinery identical)
  no_route    uniform token costs
  no_refactor whole products only
  no_verify   submit the first consistent program
  unpriced    add every repeated fragment, never release

Open-round four items (written before the first run, 12-22 night).
  Hypothesis: in this world the full arm's per-family search cost does not rise with k while cold's
    rises, so the saving compounds; each cut makes the trend worse.
  Readouts: per seed, slope of log C_k (search nodes, censored at the cap) over k = 1..12; slope of
    log(cold/full) over k; per cut, paired slope difference against full. Secondary: catalysis network
    over the full arm's final library (edge = removing an entry makes relearning a family >= 25%
    costlier), backward edges (newer -> older) and maximal-RAF share; no_refactor for contrast.
  Pass: (a) mean slope(full) <= 0 and slope(full) < slope(cold) in 8/8 seeds; (b) slope of
    log(cold/full) > 0 in >= 7/8 seeds; (c) for each cut, slope(cut) > slope(full) in >= 7/8 seeds
    (one-sided sign test p = 0.035). Fail: (a) fails, or (c) fails for >= 3 cuts. A cut that fails (c)
    is reported as "not shown necessary in this world", not as unnecessary.
  Budget: CPU only, <= 1 hour wall, writes E:/mengli-runs/knowledge_org/program_world_v1.*.
  Status: mechanism prototype. It is not an exam verdict and says nothing yet about MengLi.

Verdict v1 (8 seeds): FAIL as pre-registered. Mean slope full 0.297 vs cold 0.258, full < cold in 3/8,
no cut shown necessary. Catalysis readout: out-degree 0.67 (no_refactor 0.22), backward edges 2.8/seed,
max-RAF non-empty 2/8 (0/8 without refactor): the world-body pair is below the out-degree-1 threshold.

Continued trial v2 (one allowed; new hypothesis from the user's phase-transition reading, 12-22 night).
  Hypothesis: compounding appears only where the catalytic out-degree exceeds 1. Control parameters of
    the world: probability that a slot reuses a whole earlier family WHOLE in {0.15, 0.4, 0.7} and
    novelty ETA in {0.3, 0.1}; arms full and cold; catalysis on full. Everything else as v1.
  Pass: in every cell with mean out-degree > 1, slope of log(cold/full) > 0 in >= 7/8 seeds and full <
    cold in >= 7/8; in every cell with out-degree < 1, neither holds in >= 7/8. Fail: no cell
    compounds, or a cell compounds while out-degree < 1 (then the threshold is not the predictor).
  Budget: CPU only, <= 1.5 hours wall, writes program_world_sweep.*.

Usage: python program_world.py OUT_JSON [SEEDS]  |  python program_world.py sweep OUT_JSON
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

M = 101
PNAMES = ['inc', 'dbl', 'tri', 'sq', 'neg', 'half']
PRIM = [tuple((x + 1) % M for x in range(M)), tuple((2 * x) % M for x in range(M)),
        tuple((3 * x) % M for x in range(M)), tuple((x * x) % M for x in range(M)),
        tuple((-x) % M for x in range(M)), tuple(x // 2 for x in range(M))]
IDENT = tuple(range(M))
F = 12
SIZES = [2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4]
ETA, WHOLE = 0.3, 0.15
N_PROBE, PASS = 12, 11
N0, V, MORE = 2, 3, 2
CAP = 3_000_000
RELEASE_AFTER = 4
ARMS = {
    'full':        dict(lib=1, route=1, refactor=1, verify=1, priced=1, random=0),
    'cold':        dict(lib=0, route=0, refactor=0, verify=1, priced=1, random=0),
    'randlib':     dict(lib=1, route=1, refactor=1, verify=1, priced=1, random=1),
    'no_route':    dict(lib=1, route=0, refactor=1, verify=1, priced=1, random=0),
    'no_refactor': dict(lib=1, route=1, refactor=0, verify=1, priced=1, random=0),
    'no_verify':   dict(lib=1, route=1, refactor=1, verify=0, priced=1, random=0),
    'unpriced':    dict(lib=1, route=1, refactor=1, verify=1, priced=0, random=0),
}


def compose(seq):
    t = IDENT
    for i in seq:
        p = PRIM[i]
        t = tuple(p[v] for v in t)
    return t


def make_world(seed):
    r = random.Random(seed)
    motifs, cnt, fams, seen = [], [], [], {IDENT}
    while len(fams) < F:
        seq, used_whole = [], False
        for _ in range(SIZES[len(fams)]):
            u = r.random()
            if fams and not used_whole and u < WHOLE:
                seq += fams[r.randrange(len(fams))]
                used_whole = True
            elif motifs and u < 1 - ETA:
                j = r.choices(range(len(motifs)), weights=cnt)[0]
                cnt[j] += 1
                seq += motifs[j]
            else:
                motifs.append([r.randrange(6), r.randrange(6)])
                cnt.append(1)
                seq += motifs[-1]
        t = compose(seq)
        if t in seen:
            continue
        seen.add(t)
        fams.append(seq)
    probes = [r.sample(range(M), N_PROBE) for _ in range(F)]
    return fams, [compose(s) for s in fams], probes


class Cap(Exception):
    pass


def search(tabs, costs, xs, ys, cap, maxlen=12, delta=1.0):
    """Iterative deepening on description length. Returns (token list or None, nodes)."""
    order = sorted(range(len(tabs)), key=lambda i: costs[i])
    T = [tabs[i] for i in order]
    C = [costs[i] for i in order]
    ys, start = tuple(ys), tuple(xs)
    nodes = 0
    budget = C[0]

    def dfs(state, bits, depth):
        nonlocal nodes
        for j in range(len(T)):
            c = bits + C[j]
            if c > budget:
                break
            t = T[j]
            ns = tuple(t[v] for v in state)
            nodes += 1
            if ns == ys:
                return [order[j]]
            if nodes >= cap:
                raise Cap
            if depth + 1 < maxlen:
                rest = dfs(ns, c, depth + 1)
                if rest is not None:
                    return [order[j]] + rest
        return None

    try:
        while budget < 400:
            got = dfs(start, 0.0, 0)
            if got is not None:
                return got, nodes
            budget += delta
    except Cap:
        pass
    return None, nodes


def run(entries, prog):
    t = IDENT
    for i in prog:
        e = entries[i]['table']
        t = tuple(e[v] for v in t)
    return t


def token_costs(entries, route):
    if not route:
        return [math.log2(len(entries))] * len(entries)
    w = [e['uses'] + 1.0 for e in entries]
    s = sum(w)
    return [-math.log2(x / s) for x in w]


def prim_entries():
    return [dict(kind='prim', table=PRIM[i], seq=[i], uses=0, born=-1, last=-1, src=set(), fam=None)
            for i in range(6)]


def learn(entries, arm, target, probes, rng, cap):
    pool = [x for x in range(M) if x not in set(probes)]
    rng.shuffle(pool)
    xs, nxt = pool[:N0], N0
    contacts, nodes, exams = N0, 0, 0
    costs = token_costs(entries, arm['route'])
    tabs = [e['table'] for e in entries]
    while nodes < cap:
        prog, n = search(tabs, costs, xs, [target[x] for x in xs], cap - nodes)
        nodes += n
        if prog is None:
            break
        tab = run(entries, prog)
        if arm['verify']:
            new = pool[nxt:nxt + V]
            nxt += V
            contacts += len(new)
            xs = xs + new
            if any(tab[x] != target[x] for x in new):
                continue
        exams += 1
        contacts += N_PROBE
        if sum(tab[x] == target[x] for x in probes) >= PASS:
            return prog, tab, nodes, contacts, exams
        new = pool[nxt:nxt + MORE]
        nxt += MORE
        contacts += len(new)
        xs = xs + new
    return None, None, cap, contacts, exams


def refactor(entries, k, priced):
    occ = {}
    for e in entries:
        if e['kind'] not in ('family', 'random'):
            continue
        s, seen = e['seq'], set()
        for L in range(2, 5):
            for i in range(len(s) - L + 1):
                sub = tuple(s[i:i + L])
                if sub not in seen:
                    seen.add(sub)
                    occ.setdefault(sub, set()).add(e['fam'])
    have = {e['table'] for e in entries}
    cands = sorted(((len(f) - 1) * (len(sub) - 1), sub, f) for sub, f in occ.items() if len(f) >= 2)[::-1]
    added = 0
    for g, sub, f in cands:
        if priced and (g < 2 or added >= 2):
            break
        t = compose(sub)
        if t in have or t == IDENT:
            continue
        entries.append(dict(kind='frag', table=t, seq=list(sub), uses=len(f), born=k, last=k, src=set(f),
                            fam=None))
        have.add(t)
        added += 1
    return added


def life(arm_name, seed, cap=CAP, keep_library=False):
    arm = ARMS[arm_name]
    seqs, targets, probes = make_world(seed)
    entries = prim_entries()
    rows, released, t0 = [], 0, time.time()
    for k in range(F):
        rng = random.Random(seed * 1000 + k)
        prog, tab, nodes, contacts, exams = learn(entries, arm, targets[k], probes[k], rng, cap)
        row = dict(k=k, nodes=nodes, contacts=contacts, exams=exams, learned=prog is not None,
                   wrong=bool(prog is not None and tab != targets[k]), prog_len=len(prog) if prog else None,
                   depth=len(seqs[k]))
        if prog is not None:
            for i in prog:
                entries[i]['uses'] += 1
                entries[i]['last'] = k
            if arm['lib']:
                seq = [p for i in prog for p in entries[i]['seq']]
                kind = 'family'
                if arm['random']:
                    rr = random.Random(seed * 7919 + k)
                    seq = [rr.randrange(6) for _ in seq]
                    tab, kind = compose(seq), 'random'
                if tab not in {e['table'] for e in entries}:
                    entries.append(dict(kind=kind, table=tab, seq=seq, uses=0, born=k, last=k, src={k}, fam=k))
        if arm['lib'] and arm['refactor']:
            row['frags'] = refactor(entries, k, arm['priced'])
        if arm['lib'] and arm['priced']:
            keep = [e for e in entries if e['kind'] == 'prim' or k - max(e['born'], e['last']) < RELEASE_AFTER]
            released += len(entries) - len(keep)
            entries = keep
        row['lib'] = len(entries) - 6
        rows.append(row)
    out = dict(arm=arm_name, seed=seed, rows=rows, released=released, secs=round(time.time() - t0, 1))
    if keep_library:
        out['entries'] = entries
        out['targets'] = targets
    return out


def slope(ys):
    n = len(ys)
    xs = list(range(1, n + 1))
    mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def catalysis(seed, arm_name='full', cap=300_000, margin=0.75):
    """Edges y -> x on the arm's final library: removing entry y makes relearning family x at least
    1/margin times costlier (fixed six examples, search nodes only). A family entry y is the catalyst
    {y}; a fragment is the AND of its two oldest source families other than x (the earliest it could
    have been formed without x)."""
    res = life(arm_name, seed, keep_library=True)
    entries, targets = res['entries'], res['targets']
    learned = [r['k'] for r in res['rows'] if r['learned']]
    cat, backward, edges = {}, 0, 0
    for x in learned:
        base = [e for e in entries if e['fam'] != x and
                not (e['kind'] == 'frag' and len(e['src'] - {x}) < 2)]
        xs = random.Random(seed * 31 + x).sample(range(M), 6)
        ys = [targets[x][v] for v in xs]

        def cost(lib):
            n = search([e['table'] for e in lib], token_costs(lib, True), xs, ys, cap)[1]
            return n

        c0 = cost(base)
        cats = []
        for y in base:
            if y['kind'] == 'prim':
                continue
            c1 = cost([e for e in base if e is not y])
            if c1 * margin >= c0 and c1 > c0:
                if y['kind'] == 'frag':
                    cs = frozenset(sorted(y['src'] - {x})[:2])
                else:
                    cs = frozenset([y['fam']])
                cats.append(cs)
                edges += 1
                backward += any(a > x for a in cs)
        cat[x] = cats
    sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
    import raf
    R = raf.max_raf(raf.learning_network(cat), {'experience'})
    return dict(seed=seed, arm=arm_name, learned=len(learned), edges=edges, backward=backward,
                outdeg=edges / max(1, len(learned)), raf=len(R) / max(1, len(learned)),
                raf_members=sorted(int(r.rid.split(':')[1]) for r in R))


def _job(a):
    global WHOLE, ETA
    if a[0] == 'cell':
        WHOLE, ETA = a[1], a[2]
        a = a[3:]
    return life(*a) if a[0] != 'cat' else catalysis(*a[1:])


def sweep(out, seeds=range(8)):
    cells = [(w, e) for e in (0.3, 0.1) for w in (0.15, 0.4, 0.7)]
    jobs = [('cell', w, e, a, s) for w, e in cells for s in seeds for a in ('full', 'cold')]
    jobs += [('cell', w, e, 'cat', s, 'full') for w, e in cells for s in seeds]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_job, jobs))
    it = iter(res)
    lives = {}
    for w, e in cells:
        for s in seeds:
            for a in ('full', 'cold'):
                lives[(w, e, a, s)] = next(it)
    cats = {}
    for w, e in cells:
        for s in seeds:
            cats[(w, e, s)] = next(it)
    lines = ['WHOLE ETA  out-deg back  RAF>0  RAF   full<cold  ratio-slope>0  mean ratio slope  cold slope  full slope  learned f/c']
    for w, e in cells:
        lf = lambda a, s: [math.log10(max(1, r['nodes'])) for r in lives[(w, e, a, s)]['rows']]
        sf = [slope(lf('full', s)) for s in seeds]
        sc = [slope(lf('cold', s)) for s in seeds]
        rs = [slope([c - f for c, f in zip(lf('cold', s), lf('full', s))]) for s in seeds]
        cs = [cats[(w, e, s)] for s in seeds]
        n = len(seeds)
        Lf = sum(r['learned'] for s in seeds for r in lives[(w, e, 'full', s)]['rows'])
        Lc = sum(r['learned'] for s in seeds for r in lives[(w, e, 'cold', s)]['rows'])
        lines.append(f"{w:5.2f} {e:4.2f} {sum(c['outdeg'] for c in cs)/n:7.2f} {sum(c['backward'] for c in cs)/n:5.1f} "
                     f"{sum(c['raf'] > 0 for c in cs)}/{n}  {sum(c['raf'] for c in cs)/n:4.2f}  "
                     f"{sum(f < c for f, c in zip(sf, sc))}/{n}        {sum(x > 0 for x in rs)}/{n}          "
                     f"{sum(rs)/n:+.3f}           {sum(sc)/n:.3f}       {sum(sf)/n:.3f}      {Lf}/{Lc}")
    txt = '\n'.join(lines)
    print(txt)
    json.dump(dict(lives=[dict(cell=k, **v) for k, v in lives.items()], cats=[dict(cell=k, **v) for k, v in cats.items()],
                   summary=txt), open(out, 'w'), indent=1, default=list)
    open(out.replace('.json', '.txt'), 'w', encoding='utf-8').write(txt + '\n')


def main(out, seeds):
    jobs = [(a, s) for s in seeds for a in ARMS]
    jobs += [('cat', s, 'full') for s in seeds] + [('cat', s, 'no_refactor') for s in seeds]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_job, jobs))
    lives = [r for r in res if 'rows' in r]
    cats = [r for r in res if 'rows' not in r]
    by = {(r['arm'], r['seed']): r for r in lives}
    lines = ['arm          mean log10 C_k by family (k=1..12)                                   slope   late  learned wrong contacts lib']
    sl = {}
    for a in ARMS:
        C = [[math.log10(max(1, row['nodes'])) for row in by[(a, s)]['rows']] for s in seeds]
        sl[a] = [slope(c) for c in C]
        late = [slope(c[4:]) for c in C]
        mean = [sum(c[k] for c in C) / len(C) for k in range(F)]
        L = sum(row['learned'] for s in seeds for row in by[(a, s)]['rows'])
        W = sum(row['wrong'] for s in seeds for row in by[(a, s)]['rows'])
        con = sum(row['contacts'] for s in seeds for row in by[(a, s)]['rows']) / len(seeds)
        lib = sum(by[(a, s)]['rows'][-1]['lib'] for s in seeds) / len(seeds)
        lines.append(f"{a:<12} " + ' '.join(f'{m:4.1f}' for m in mean) +
                     f"  {sum(sl[a]) / len(seeds):6.3f} {sum(late) / len(seeds):6.3f}  {L:3d}/{F * len(seeds)} {W:3d} {con:7.0f} {lib:4.1f}")
    ratio = []
    for s in seeds:
        r = [math.log10(max(1, a['nodes'])) - math.log10(max(1, b['nodes']))
             for a, b in zip(by[('cold', s)]['rows'], by[('full', s)]['rows'])]
        ratio.append(slope(r))
    lines.append('')
    lines.append(f"(a) mean slope full {sum(sl['full']) / len(seeds):.3f}; full < cold in "
                 f"{sum(f < c for f, c in zip(sl['full'], sl['cold']))}/{len(seeds)} seeds")
    lines.append(f"(b) slope of log(cold/full) > 0 in {sum(x > 0 for x in ratio)}/{len(seeds)} seeds "
                 f"(mean {sum(ratio) / len(ratio):.3f})")
    for a in ARMS:
        if a in ('full', 'cold'):
            continue
        lines.append(f"(c) {a:<12} slope(cut) > slope(full) in "
                     f"{sum(c > f for f, c in zip(sl['full'], sl[a]))}/{len(seeds)} seeds; "
                     f"mean diff {sum(c - f for f, c in zip(sl['full'], sl[a])) / len(seeds):+.3f}")
    lines.append('')
    for a in ('full', 'no_refactor'):
        cs = [c for c in cats if c['arm'] == a]
        lines.append(f"catalysis {a:<12} out-degree {sum(c['outdeg'] for c in cs) / len(cs):.2f}  "
                     f"backward edges {sum(c['backward'] for c in cs) / len(cs):.1f}/seed  "
                     f"max-RAF share {sum(c['raf'] for c in cs) / len(cs):.2f}  nonempty {sum(c['raf'] > 0 for c in cs)}/{len(cs)}")
    txt = '\n'.join(lines)
    print(txt)
    json.dump(dict(lives=lives, cats=cats, summary=txt), open(out, 'w'), indent=1, default=list)
    open(out.replace('.json', '.txt'), 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__' and sys.argv[1] == 'sweep':
    sweep(sys.argv[2])
elif __name__ == '__main__':
    main(sys.argv[1], list(range(int(sys.argv[2]) if len(sys.argv) > 2 else 8)))
