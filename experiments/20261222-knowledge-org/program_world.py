"""Program world v4: memory addressed by consequences (experiment, expires 2027-01-31).

History. v1, v2 (commit 2ffe2e20) and v3 (commit 840a30ae) failed their pre-registered tests. v3 showed
that with search ordered by global usage, even an oracle library costs about N^depth to search, so a
library widens reach but does not compound (insight #111). Engineering verdicts carried here:
dovetailed views eliminated, the refactor of v3 eliminated, regeneration-priced release kept.

World (unchanged from v3 except that probes avoid the four public query points). Functions on Z_101
from six primitives; family k is 2 (first four) or 3 slots, each a hidden two-primitive motif reused by
preferential attachment, a fresh motif with probability ETA, or a whole earlier family with
probability WHOLE=0.5 (preferential). 24 families, depth <= 40 primitives, 12 sealed probes, pass 11/12.

Body (one search law for every arm). She first looks at the target on four fixed points Q (her
chosen way of looking; 4 contacts) plus two random examples. Her memory is an index of every
composition of at most two of her tokens (primitives and stored products), addressed by its
consequences on Q (#93: things are the same when their consequences are). Building and repairing the
index is charged as maintenance, one node per composition evaluated. To learn a family she works
backward from the goal (means-ends): she picks a last token by description length under her usage
prior, takes the preimage of the goal under it, and looks the preimage up in her index; one node per
token step and per lookup; preimage products above 256 are not looked up. A hit is checked on the two
random examples, then on three fresh ones, then submitted. Products are stored and indexed. Her
library has a budget of 12 non-primitive entries (finite resources); when over budget she releases the
entries that the same law regenerates most cheaply (cost charged as maintenance).
Pre-run correction (smoke on seed 0, before the verdict run): the v3 rule "release an entry idle for 4
families if it regenerates in <= 3000 nodes" fired on 14 entries in one life, because the index makes
regenerating a product alone cheap; late families that reuse whole earlier families then failed.
Cheap to regenerate alone is not cheap to use as a part, so release now happens only under a budget.

Arms (one factor each against full):
  full       index over her library, usage prior, regeneration-priced release
  cold       the same law over primitives only
  no_index   her library and prior, but forward enumeration without the consequence index (v3 law)
  no_prior   uniform token costs
  window_rel under the same budget, release the least recently used entries instead
  randlib    stored products replaced by random programs of the same length (not her products)
  scaffold   during families 1-8 the world lends the true motifs of the current family (C_env)
  regen      after family 12 half of the non-primitive library is deleted

Reference C*_k (world side, EXAM 7.5): the price of paying only for what is new, given the slot
decomposition: 1 per slot that is an earlier family or an already seen motif, plus 36^(fresh motifs)
for searching the fresh motifs over primitive pairs: C* = n_old + 36^n_fresh. Maturity F_k = C*_k/C_k
on search nodes (C_k capped at 3e6).

Open-round four items (written before the first run, 12-23).
  Hypothesis: when memory is addressed by consequences, finding old structure costs about the rank of
    the needed token under her usage prior, not N^depth; in a hierarchical world with ETA=0.1 she
    becomes more practised over life while cold falls behind exponentially.
  Pass (ETA=0.1, 8 seeds; ETA=0.3 reported with the same tests):
    growth    mean log10 F over k=13..24 > over k=1..12 for full in >= 7/8 seeds, and full > cold on the
              late mean in >= 7/8;
    economy   total cost (search + maintenance) full < cold and full < no_index, each in >= 7/8 seeds;
    reach     learned(full) >= learned(cold) in 8/8;
    structure max RAF non-empty in >= 6/8 (catalysis on full's final library, same law, margin 0.75);
    autonomy  scaffold's mean log10 F over k=9..24 >= full's in >= 6/8;
    regen     regen's mean log10 F over k=17..24 >= full's - 0.1 in >= 6/8;
    curve     slope of log10 C_k for full <= 0 in >= 6/8 and < cold in >= 7/8 (performance index).
  The round passes if growth, economy, reach and structure pass; the others get their own verdicts.
  Budget: CPU only, <= 2 hours wall, writes E:/mengli-runs/knowledge_org/program_world_v4.*.

Usage: python program_world.py OUT_JSON [SEEDS]
"""
from __future__ import annotations

import itertools
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

M = 101
PRIM = [tuple((x + 1) % M for x in range(M)), tuple((2 * x) % M for x in range(M)),
        tuple((3 * x) % M for x in range(M)), tuple((x * x) % M for x in range(M)),
        tuple((-x) % M for x in range(M)), tuple(x // 2 for x in range(M))]
IDENT = tuple(range(M))
F = 24
SIZES = [2] * 4 + [3] * 20
MAXDEPTH = 40
WHOLE = 0.5
ETA = 0.1
Q = (5, 17, 42, 77)
N_PROBE, PASS = 12, 11
N_RAND, V, MORE = 2, 3, 2
CAP = 3_000_000
EXPAND = 256
LIB_BUDGET, REGEN = 12, 3000
SCAFFOLD_UNTIL, CUT_AT = 8, 12
ARMS = {
    'full':       dict(lib=1, index=1, prior=1, rel='regen'),
    'cold':       dict(lib=0, index=1, prior=0, rel='none'),
    'no_index':   dict(lib=1, index=0, prior=1, rel='regen'),
    'no_prior':   dict(lib=1, index=1, prior=0, rel='regen'),
    'window_rel': dict(lib=1, index=1, prior=1, rel='window'),
    'randlib':    dict(lib=1, index=1, prior=1, rel='regen', random=1),
    'scaffold':   dict(lib=1, index=1, prior=1, rel='regen', scaffold=1),
    'regen':      dict(lib=1, index=1, prior=1, rel='regen', cut=1),
}


def compose(seq):
    t = IDENT
    for i in seq:
        p = PRIM[i]
        t = tuple(p[v] for v in t)
    return t


def make_world(seed):
    r = random.Random(seed)
    motifs, mcnt, fams, slots, fcnt, seen = [], [], [], [], [], {IDENT}
    while len(fams) < F:
        seq, sl, newm = [], [], []
        for _ in range(SIZES[len(fams)]):
            u = r.random()
            if fams and u < WHOLE:
                j = r.choices(range(len(fams)), weights=fcnt)[0]
                seq += fams[j]
                sl.append(('w', j))
            elif motifs and u < 1 - ETA:
                j = r.choices(range(len(motifs)), weights=mcnt)[0]
                seq += motifs[j]
                sl.append(('m', j))
            else:
                m = [r.randrange(6), r.randrange(6)]
                newm.append(m)
                seq += m
                sl.append(('m', len(motifs) + len(newm) - 1))
        t = compose(seq)
        if t in seen or len(seq) > MAXDEPTH:
            continue
        for m in newm:
            motifs.append(m)
            mcnt.append(1)
        for kind, j in sl:
            if kind == 'm':
                mcnt[j] += 1
            else:
                fcnt[j] += 1
        seen.add(t)
        fams.append(seq)
        slots.append(sl)
        fcnt.append(1)
    rest = [x for x in range(M) if x not in Q]
    probes = [r.sample(rest, N_PROBE) for _ in range(F)]
    mtabs = [compose(m) for m in motifs]
    cstar = []
    seen_m = set()
    for k, sl in enumerate(slots):
        n_old = sum(1 for kind, j in sl if kind == 'w' or j in seen_m)
        n_new = sum(1 for kind, j in sl if kind == 'm' and j not in seen_m)
        cstar.append(n_old + (36 ** n_new if n_new else 0))
        seen_m |= {j for kind, j in sl if kind == 'm'}
    return fams, slots, [compose(s) for s in fams], probes, mtabs, cstar


INV_CACHE = {}


def inverse(table):
    inv = INV_CACHE.get(table)
    if inv is None:
        inv = [[] for _ in range(M)]
        for x, y in enumerate(table):
            inv[y].append(x)
        INV_CACHE[table] = inv
    return inv


class Body:
    """Library, usage counts and the consequence index of one life."""

    def __init__(self, arm):
        self.arm = arm
        self.ent = {}                      # id -> entry
        self.next_id = 0
        self.index = {}                    # key on Q -> list of id-programs (<= 3)
        self.maint = 0
        for i in range(6):
            self.add('prim', PRIM[i], [i], -1)

    def add(self, kind, table, seq, k, fam=None):
        e = dict(id=self.next_id, kind=kind, table=table, seq=list(seq), uses=0, born=k, last=k, fam=fam)
        self.ent[e['id']] = e
        self.next_id += 1
        if self.arm['index']:
            self._index_with(e)
        return e

    def _put(self, prog, table):
        key = tuple(table[q] for q in Q)
        lst = self.index.setdefault(key, [])
        if len(lst) < 3:
            lst.append(prog)
        self.maint += 1

    def _index_with(self, e):
        if not self.index:
            self._put((), IDENT)
        t = e['table']
        self._put((e['id'],), t)
        for o in list(self.ent.values()):
            u = o['table']
            self._put((e['id'], o['id']), tuple(u[v] for v in t))       # e then o
            if o['id'] != e['id']:
                self._put((o['id'], e['id']), tuple(t[v] for v in u))   # o then e

    def remove(self, ids):
        for i in ids:
            del self.ent[i]
        if self.arm['index']:
            self.index = {}
            es = list(self.ent.values())
            self._put((), IDENT)
            for e in es:
                self._put((e['id'],), e['table'])
            for a in es:
                for b in es:
                    self._put((a['id'], b['id']), tuple(b['table'][v] for v in a['table']))

    def costs(self, ids):
        if not self.arm['prior']:
            return [math.log2(len(ids))] * len(ids)
        w = [self.ent[i]['uses'] + 1.0 for i in ids]
        s = sum(w)
        return [-math.log2(x / s) for x in w]

    def run(self, prog):
        t = IDENT
        for i in prog:
            e = self.ent[i]['table']
            t = tuple(e[v] for v in t)
        return t


class Cap(Exception):
    pass


def find(body, xs, ys, cap, exclude=frozenset(), maxlen=12, delta=1.0):
    """Return (program as entry ids or None, nodes). Programs must agree with all (xs, ys)."""
    ids = [i for i in body.ent if i not in exclude]
    cs = body.costs(ids)
    order = sorted(range(len(ids)), key=lambda j: cs[j])
    I = [ids[j] for j in order]
    C = [cs[j] for j in order]
    T = [body.ent[i]['table'] for i in I]
    nodes = 0
    budget = C[0]
    target = tuple(ys)
    tested = set()

    def ok(prog):
        t = body.run(prog)
        return all(t[x] == y for x, y in zip(xs, ys))

    if not body.arm['index']:
        start = tuple(xs)

        def fwd(state, bits, depth):
            nonlocal nodes
            for j in range(len(T)):
                c = bits + C[j]
                if c > budget:
                    break
                t = T[j]
                ns = tuple(t[v] for v in state)
                nodes += 1
                if ns == target:
                    return [I[j]]
                if nodes >= cap:
                    raise Cap
                if depth + 1 < maxlen:
                    rest = fwd(ns, c, depth + 1)
                    if rest is not None:
                        return [I[j]] + rest
            return None
        try:
            while budget < 400:
                got = fwd(start, 0.0, 0)
                if got is not None:
                    return got, nodes
                budget += delta
        except Cap:
            pass
        return None, nodes

    goal = [[y] for y in ys[:len(Q)]]                # xs start with Q

    def lookup(sets, suffix):
        nonlocal nodes
        size = 1
        for s in sets:
            size *= len(s)
            if size > EXPAND:
                return None
        for key in itertools.product(*sets):
            nodes += 1
            for prog in body.index.get(key, ()):
                if any(i in exclude for i in prog):
                    continue
                full = list(prog) + suffix
                tp = tuple(full)
                if tp in tested:
                    continue
                tested.add(tp)
                if ok(full):
                    return full
            if nodes >= cap:
                raise Cap
        return None

    def back(sets, suffix, bits, depth):
        nonlocal nodes
        for j in range(len(T)):
            c = bits + C[j]
            if c > budget:
                break
            inv = inverse(T[j])
            nodes += 1
            new = []
            for s in sets:
                p = sorted({x for y in s for x in inv[y]})
                if not p:
                    break
                new.append(p)
            else:
                suf = [I[j]] + suffix
                got = lookup(new, suf)
                if got is not None:
                    return got
                if depth + 1 < maxlen:
                    got = back(new, suf, c, depth + 1)
                    if got is not None:
                        return got
            if nodes >= cap:
                raise Cap
        return None

    try:
        got = lookup(goal, [])
        if got is not None:
            return got, nodes
        while budget < 400:
            got = back(goal, [], 0.0, 0)
            if got is not None:
                return got, nodes
            budget += delta
    except Cap:
        pass
    return None, nodes


def learn(body, target, probes, rng, cap):
    pool = [x for x in range(M) if x not in set(probes) and x not in Q]
    rng.shuffle(pool)
    xs, nxt = list(Q) + pool[:N_RAND], N_RAND
    contacts, nodes = len(xs), 0
    while nodes < cap:
        prog, n = find(body, xs, [target[x] for x in xs], cap - nodes)
        nodes += n
        if prog is None:
            break
        tab = body.run(prog)
        new = pool[nxt:nxt + V]
        nxt += V
        contacts += len(new)
        xs = xs + new
        if any(tab[x] != target[x] for x in new):
            continue
        contacts += N_PROBE
        if sum(tab[x] == target[x] for x in probes) >= PASS:
            return prog, tab, nodes, contacts
        new = pool[nxt:nxt + MORE]
        nxt += MORE
        contacts += len(new)
        xs = xs + new
    return None, None, cap, contacts


def release(body, k, rng):
    arm = body.arm
    if arm['rel'] == 'none':
        return 0
    cands = [e for e in body.ent.values() if e['kind'] != 'prim']
    over = len(cands) - LIB_BUDGET
    if over <= 0:
        return 0
    if arm['rel'] == 'window':
        cands.sort(key=lambda e: (max(e['born'], e['last']), e['uses']))
    else:
        price = {}
        for e in cands:
            xs = list(Q) + rng.sample([x for x in range(M) if x not in Q], 4)
            prog, n = find(body, xs, [e['table'][x] for x in xs], REGEN, exclude=frozenset([e['id']]))
            body.maint += n
            price[e['id']] = n if (prog is not None and body.run(prog) == e['table']) else REGEN * 10
        cands.sort(key=lambda e: (price[e['id']], e['uses']))
    body.remove([e['id'] for e in cands[:over]])
    return over


_SPELL = {}


def spell(table):
    if not _SPELL:
        for a in range(6):
            _SPELL.setdefault(PRIM[a], [a])
        for a in range(6):
            for b in range(6):
                _SPELL.setdefault(compose([a, b]), [a, b])
    return list(_SPELL[table])


def life(arm_name, seed, eta=ETA, keep_body=False):
    global ETA
    ETA = eta
    arm = ARMS[arm_name]
    seqs, slots, targets, probes, mtabs, cstar = make_world(seed)
    body = Body(arm)
    rows, released, c_env, t0 = [], 0, 0, time.time()
    for k in range(F):
        rng = random.Random(seed * 1000 + k)
        m_before = body.maint
        lent = []
        if arm.get('scaffold') and k < SCAFFOLD_UNTIL:
            have = {e['table'] for e in body.ent.values()}
            for kind, j in slots[k]:
                if kind == 'm' and mtabs[j] not in have:
                    lent.append(body.add('scaffold', mtabs[j], spell(mtabs[j]), k)['id'])
                    have.add(mtabs[j])
            c_env += len(lent)
            body.maint = m_before                       # the world pays for what it lends
        prog, tab, nodes, contacts = learn(body, targets[k], probes[k], rng, CAP)
        row = dict(k=k, nodes=nodes, contacts=contacts, learned=prog is not None, cstar=cstar[k],
                   wrong=bool(prog is not None and tab != targets[k]))
        if prog is not None:
            for i in prog:
                body.ent[i]['uses'] += 1
                body.ent[i]['last'] = k
            if arm['lib']:
                seq = [p for i in prog for p in body.ent[i]['seq']]
                if arm.get('random'):
                    rr = random.Random(seed * 7919 + k)
                    seq = [rr.randrange(6) for _ in seq]
                    tab = compose(seq)
                if tab not in {e['table'] for e in body.ent.values()}:
                    body.add('family', tab, seq, k, fam=k)
        if lent:
            m = body.maint
            body.remove(lent)
            body.maint = m
        if arm['lib']:
            released += release(body, k, rng)
        if arm.get('cut') and k == CUT_AT - 1:
            nonprim = sorted(i for i, e in body.ent.items() if e['kind'] != 'prim')
            body.remove(random.Random(seed * 13).sample(nonprim, len(nonprim) // 2))
        row['maint'] = body.maint - m_before
        row['lib'] = len(body.ent) - 6
        rows.append(row)
    out = dict(arm=arm_name, seed=seed, eta=eta, rows=rows, released=released, c_env=c_env,
               secs=round(time.time() - t0, 1))
    if keep_body:
        out['body'] = body
        out['targets'] = targets
    return out


def slope(ys):
    n = len(ys)
    xs = list(range(1, n + 1))
    mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def catalysis(seed, eta, cap=300_000, margin=0.75):
    import numpy as np
    res = life('full', seed, eta=eta, keep_body=True)
    body, targets = res['body'], res['targets']
    learned = [r['k'] for r in res['rows'] if r['learned']]
    fam_of = {i: e['fam'] for i, e in body.ent.items() if e['kind'] == 'family'}
    cat, edges, backward = {}, 0, 0
    A = np.zeros((F, F))
    for x in learned:
        own = frozenset(i for i, f in fam_of.items() if f == x)
        xs = list(Q) + random.Random(seed * 31 + x).sample([v for v in range(M) if v not in Q], 4)
        ys = [targets[x][v] for v in xs]
        c0 = find(body, xs, ys, cap, exclude=own)[1]
        cats = []
        for i, f in fam_of.items():
            if f == x:
                continue
            c1 = find(body, xs, ys, cap, exclude=own | {i})[1]
            if c1 * margin >= c0 and c1 > c0:
                cats.append(frozenset([f]))
                edges += 1
                backward += f > x
                A[f, x] += 1.0
        cat[x] = cats
    sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0])
    import raf
    R = raf.max_raf(raf.learning_network(cat), {'experience'})
    rho = float(max(abs(np.linalg.eigvals(A)))) if A.any() else 0.0
    return dict(seed=seed, eta=eta, learned=len(learned), edges=edges, backward=backward,
                outdeg=edges / max(1, len(learned)), rho=rho, raf=len(R) / max(1, len(learned)))


def _job(a):
    return catalysis(*a[1:]) if a[0] == 'cat' else life(*a)


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def report(lives, cats, seeds, etas):
    by = {(r['arm'], r['seed'], r['eta']): r for r in lives}
    lines = []
    for e in etas:
        L = lambda a, s: [math.log10(max(1, r['nodes'])) for r in by[(a, s, e)]['rows']]
        logF = lambda a, s: [math.log10(r['cstar']) - math.log10(max(1, r['nodes'])) for r in by[(a, s, e)]['rows']]
        tot = lambda a, s: sum(r['nodes'] + r['maint'] for r in by[(a, s, e)]['rows'])
        lrn = lambda a, s: sum(r['learned'] for r in by[(a, s, e)]['rows'])
        n = len(seeds)
        lines.append(f'=== ETA {e} ===')
        lines.append('log10 C_k (search nodes), mean over seeds, k=1..24; then learned, log10 total, slope')
        lines.append(f"{'C*':<11}" + ' '.join(f"{mean(math.log10(by[('full', s, e)]['rows'][k]['cstar']) for s in seeds):3.1f}" for k in range(F)))
        for a in ARMS:
            C = [L(a, s) for s in seeds]
            lines.append(f"{a:<11}" + ' '.join(f'{mean(c[k] for c in C):3.1f}' for k in range(F)) +
                         f"  {sum(lrn(a, s) for s in seeds):3d}/{F * n}  {mean(math.log10(tot(a, s)) for s in seeds):5.2f}  {mean(slope(c) for c in C):+.3f}")
        lines.append('log10 F_k (maturity), mean over seeds:')
        for a in ARMS:
            lines.append(f"  {a:<11}" + ' '.join(f'{mean(logF(a, s)[k] for s in seeds):+4.1f}' for k in range(F)))
        early = lambda a, s: mean(logF(a, s)[:12])
        late = lambda a, s: mean(logF(a, s)[12:])
        g1 = sum(late('full', s) > early('full', s) for s in seeds)
        g2 = sum(late('full', s) > late('cold', s) for s in seeds)
        e1 = sum(tot('full', s) < tot('cold', s) for s in seeds)
        e2 = sum(tot('full', s) < tot('no_index', s) for s in seeds)
        r1 = sum(lrn('full', s) >= lrn('cold', s) for s in seeds)
        cc = [c for c in cats if c['eta'] == e]
        st = sum(c['raf'] > 0 for c in cc)
        au = sum(mean(logF('scaffold', s)[8:]) >= mean(logF('full', s)[8:]) for s in seeds)
        rg = sum(mean(logF('regen', s)[16:]) >= mean(logF('full', s)[16:]) - 0.1 for s in seeds)
        c1 = sum(slope(L('full', s)) <= 0 for s in seeds)
        c2 = sum(slope(L('full', s)) < slope(L('cold', s)) for s in seeds)
        ok = lambda c: 'PASS' if c else 'fail'
        lines += [
            f"growth    late>early {g1}/{n}; late full>cold {g2}/{n}   -> {ok(g1 >= 7 and g2 >= 7)}",
            f"economy   total full<cold {e1}/{n}; full<no_index {e2}/{n}   -> {ok(e1 >= 7 and e2 >= 7)}",
            f"reach     learned full>=cold {r1}/{n}   -> {ok(r1 == n)}",
            f"structure RAF non-empty {st}/{len(cc)}; share {mean(c['raf'] for c in cc):.2f}, out-degree {mean(c['outdeg'] for c in cc):.2f}, "
            f"spectral radius {mean(c['rho'] for c in cc):.2f}, backward edges {mean(c['backward'] for c in cc):.1f}/seed   -> {ok(st >= 6)}",
            f"autonomy  scaffold>=full after withdrawal {au}/{n} (C_env {mean(by[('scaffold', s, e)]['c_env'] for s in seeds):.1f})   -> {ok(au >= 6)}",
            f"regen     regen>=full-0.1 on k17-24 {rg}/{n}   -> {ok(rg >= 6)}",
            f"curve     slope(full)<=0 {c1}/{n}; slope full<cold {c2}/{n}   -> {ok(c1 >= 6 and c2 >= 7)}",
            '']
    return '\n'.join(lines)


def main(out, seeds, etas=(0.1, 0.3)):
    jobs = [(a, s, e) for e in etas for s in seeds for a in ARMS] + [('cat', s, e) for e in etas for s in seeds]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_job, jobs))
    lives = [r for r in res if 'rows' in r]
    cats = [r for r in res if 'rows' not in r]
    txt = report(lives, cats, seeds, etas)
    print(txt)
    json.dump(dict(lives=lives, cats=cats, summary=txt), open(out, 'w'), indent=1, default=list)
    open(out.replace('.json', '.txt'), 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__':
    main(sys.argv[1], list(range(int(sys.argv[2]) if len(sys.argv) > 2 else 8)))
