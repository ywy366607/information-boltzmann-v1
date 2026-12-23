"""Program world v5: one value source for keeping, condensing and trying (experiment, expires 2027-01-31).

History. v1-v4 failed their pre-registered tests (commits 2ffe2e20, 840a30ae, 2a0268a4). The three
reviews of 12-23 (ledger 后续十六) found that v4 failed mainly through an unvalidated constant: the search
skipped every lookup whose preimage product exceeded 256. With a join over the cheaper side the full arm
learned 187/192 and was cheaper than no_index in 8/8 dev seeds. What remained: granularity (about one
order of magnitude; recurring motifs never became words of her language), the release policy (0.3-0.7),
no capacity problem; and four valuations of one thing in the project (usage prior, regeneration-priced
release, the v3 refactor rule, MengLi-N note settlement), where the kernel spec (line 53) asks for one
common successor value. v5 tests that one value and deletes the other three here.

The one value is a comparison, not a number (kernel spec, 12-23): one intervention operator,
Delta_p J(S) = J(S without p) - J(S), settled on her real later life, answers three questions, each in its
own situation: keep (keep p or release it), condense (add this word or keep spelling it out), try (which
token first in this search). Local savings are not added up as if independent.

World panel (motifs reused by preferential attachment in all three; 24 families of 2 then 3 slots):
  base    the v4 world: Z_101, primitives inc dbl tri sq neg half; each slot is a whole earlier family with
          probability WHOLE=0.5 (preferential attachment), a fresh motif with ETA=0.1, else a seen motif
  rev     sq -> cube and half -> times 51, both bijective mod 101: no information is lost
  recent  as base, but whole earlier families come back by recency (weight 2^(-age/2), age = families
          since its last use), not by frequency
Exam: every submission uses 12 fresh points never shown to her (v4 let her resubmit to the same 12
probes, a selection leak); pass 11/12. Examples and probes come from one per-family stream shared by arms.

Body (one search law for every arm).
  Search: an index of every composition of at most two tokens, addressed by its outputs on the public
    points Q (#93), all programs kept per address; backward chaining through preimages from the goal; a
    lookup is a join over the cheaper side (enumerate the product of preimage sets when it is no larger
    than the index, else scan the index). No silent cap. One node per token step, key probed or program
    tested; adding to and pruning the index is maintenance, one node per program touched.
  Ledger: use flags are settled for every token after every family. Delta is settled only while her
    library is at its budget, when keeping one thing means losing another (kernel spec: expensive
    comparisons start under resource competition): for an entry in the program she found,
    Delta = C(search without it) - C(search with it) on the same examples, otherwise Delta = 0.
  Judging pays from one account (the kernel spec's wallet): after each family she adds JUDGE_X times the
    search she just paid; every judging search (settlement, condensation tests) is maintenance, is capped
    by what is left in the account (a Delta that hits the cap is censored there), and when the account is
    empty the judgment is undecided.
  Estimate: per entry, a discounted mean of the settled quantity with ALPHA pseudo-observations at the
    pooled mean of its kind, itself shrunk with ALPHA pseudo-observations to the pooled mean of all
    non-primitive entries (a kind with no settlements yet borrows from the rest).
    The discount is a revisable definition with versions GAMMAS = (1.0, 0.6); the active version is the
    one whose predictions of the settled log Delta erred less so far.
  Try: the description cost of a token is -log2 of its share of the estimated use rate.
  Keep: over a budget of LIB_BUDGET non-primitive entries, release the lowest estimated Delta (ties: the
    oldest first, so a new entry is held before it is judged).
  Condense: segments of 2..L_MAX primitives that recur in >= 2 of her stored spellings (her own products
    returned to learning) are candidates, ordered by description-length saving; the top K_C are tested at
    the same checkpoint on her last H_C learned tasks (relearn each without its own entry, with and
    without the candidate, on the examples she saw then: does the new word make old work easier); the
    best is added if its saving exceeds its indexing cost, at most one per family, and is then held and
    settled like every entry.
  Pre-run correction (smoke on dev seed 0, before calibration): settling Delta by an uncapped
    counterfactual search after every family cost about as much as learning itself (value_keep: 1.85e6
    settlement against 3.07e6 search); hence the two kernel-spec rules above (settle under competition,
    judging bounded by the act it judges). Second correction (same smoke): a new word's prior was the
    saving it showed per old task; old tasks do not recur, so that saving is evidence for forming the word,
    not a per-future-task value, and words crowded out families needed later. The prior is now the pooled
    mean of words, like every kind. Known limit, left to the value-accuracy diagnostic: an unused entry is
    settled at Delta 0, so the burden it puts on search (often 10^2-10^3 nodes) is not seen. Third
    correction (same smoke): with a word prior of 0 before any word was settled, new words were released at
    once and re-proposed and re-tested every family (maintenance 1.6e7); hence the shrinkage to the pooled
    mean of all entries, and the judging account replacing per-search caps.

Arms:
  value        the body above
  value_keep   no condensation
  lru, lfu     no condensation; release by least recent / least frequent use (simplest baselines)
  belady       no condensation; release the entry whose next use as a whole part is furthest away (knows
               the future; ruler for keeping)
  oracle_cond  as value, but only segments equal to a true motif may be proposed (ruler for condensing)
  cold         primitives only, uniform token costs
  ref          reference ladder: for each family a fresh body with the primitives, the words of the motifs
               it reuses from earlier families and the earlier families it uses; same law, uniform costs;
               its search cost is C*_k ("pay only for what is new", EXAM 7.5)
  cut          as value; after family 12 half of the non-primitive library is deleted

Open-round four items (written 12-23 before any run of this version).
  Hypothesis: when one value settled on real later life decides what to keep, what to condense and what
    to try, she condenses her recurring motifs into words, the words make new and old work cheaper, and
    her maturity F_k = C*_k / C_k stops falling: from strange to practised.
  Readouts per world, 8 seeds, subject = value. log F_k uses search nodes, C*_k from ref. Totals are
    search + maintenance on the families learned by every arm compared.
    growth     mean log10 F over k13-24 >= over k1-12 in >= 6/8; late mean log10 F above cold's in >= 7/8
    economy    total below cold's in >= 7/8 and below min(lru, lfu) in >= 6/8
    reach      more families learned exactly than cold in >= 7/8
    structure  maximal RAF non-empty in >= 6/8 (single-entry cuts on her final library, margin 0.75; a word's
               formation is catalysed by any two of its source entries)
    curve      slope of log10 C_k below cold's in >= 7/8 (performance index; slope <= 0 is reported, not
               gated: in the v4 world even the reference had a positive slope)
    autonomy   not measured: this world offers no persistent support to withdraw (carried to MengLi-N)
    regen      readout only (a reference cannot be cut): cost to refind cut families against their first
               cost, and how many cut entries come back
  World-property prediction (own verdict): on families 13-24, lfu below lru in base in >= 5/8, lru below
    lfu in recent in >= 5/8, value_keep within +0.1 log10 of min(lru, lfu) in each world in >= 6/8.
  Value accuracy (diagnostic): at each release of value_keep, the true value of each candidate over the
    next 3 families with the library frozen; rank correlation with her estimate; regret of the value,
    lru, lfu and belady choices at the same checkpoint.
  Verdict: 保留 (one value source as the organizing principle carried to MengLi-N) if growth, economy,
    reach and structure pass in all three worlds, else 淘汰, saying which held. Either way this line ends
    in the toy (no v6).
  Calibration before freezing (dev seeds 0-7): ref must pass growth, economy, reach and curve, oracle_cond
    must pass structure, cold must fail every gate; one-at-a-time sensitivity of LIB_BUDGET, K_C, H_C,
    ALPHA, JUDGE_X, GAMMAS, L_MAX and Q on the value arm. Confirmatory seeds come from the frozen commit hash.
  Budget: CPU only, <= 2 hours wall in all, writes E:/mengli-runs/knowledge_org/program_world_v5_*.
  Calibration result and gate changes (dev seeds 0-7, program_world_v5_dev.txt; made before the frozen
    commit and the confirmatory seeds). ref passed every gate and cold failed every gate, but two gates
    could not discriminate: (1) growth as written (late maturity >= early, against ref) failed for every
    realistic arm, the omniscient-retention ruler belady and the oracle condenser included (mean change of
    log10 F from early to late: belady -0.47/-0.21/-0.51, oracle_cond -1.61/-1.16/-0.85 in base/rev/recent):
    against "pay only for what is new" every body that carries a library loses ground. Growth (a) is now
    relative: her change of mean log10 F from k1-12 to k13-24 is at least lru's in >= 6/8 (belady passes
    8/8, 8/8, 7/8; cold fails 2/8, 3/8, 4/8); the absolute form is reported, not gated. (2) structure in
    recent: oracle_cond had a non-empty RAF in only 3/8, so structure is gated in base and rev and reported
    in recent.

Usage: python program_world.py run OUT_JSON SEEDSPEC     SEEDSPEC = dev | <frozen commit hash>
       python program_world.py sens OUT_JSON DEV_JSON
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

M = 101
IDENT = tuple(range(M))


def _t(f):
    return tuple(f(x) % M for x in range(M))


PRIMS = {
    'lossy': [_t(lambda x: x + 1), _t(lambda x: 2 * x), _t(lambda x: 3 * x), _t(lambda x: x * x),
              _t(lambda x: -x), _t(lambda x: x // 2)],
    'rev':   [_t(lambda x: x + 1), _t(lambda x: 2 * x), _t(lambda x: 3 * x), _t(lambda x: x ** 3),
              _t(lambda x: -x), _t(lambda x: 51 * x)],
}
WORLDS = {'base': ('lossy', 'pa'), 'rev': ('rev', 'pa'), 'recent': ('lossy', 'recent')}
F, SIZES, MAXDEPTH, WHOLE, ETA = 24, [2] * 4 + [3] * 20, 40, 0.5, 0.1
N_RAND, V, MORE, N_PROBE, PASS = 2, 3, 2, 12, 11
CAP, CF_CAP, CUT_AT = 3_000_000, 300_000, 12
DEFAULTS = dict(LIB_BUDGET=12, K_C=4, H_C=4, L_MAX=6, ALPHA=2.0, JUDGE_X=1.0, GAMMAS=(1.0, 0.6),
                Q=(5, 17, 42, 77))
ARMS = {
    'value':       dict(lib=1, prior=1, settle=1, rel='value', cond=1),
    'value_keep':  dict(lib=1, prior=1, settle=1, rel='value', cond=0),
    'lru':         dict(lib=1, prior=1, settle=0, rel='lru', cond=0),
    'lfu':         dict(lib=1, prior=1, settle=0, rel='lfu', cond=0),
    'belady':      dict(lib=1, prior=1, settle=0, rel='belady', cond=0),
    'oracle_cond': dict(lib=1, prior=1, settle=1, rel='value', cond=1, oracle=1),
    'cold':        dict(lib=0, prior=0, settle=0, rel='none', cond=0),
    'cut':         dict(lib=1, prior=1, settle=1, rel='value', cond=1, cut=1),
}
REF_ARM = dict(lib=1, prior=0, settle=0, rel='none', cond=0)
PRIM, REUSE = PRIMS['lossy'], 'pa'
globals().update(DEFAULTS)


def configure(world, const=None):
    g = globals()
    g.update(DEFAULTS)
    g.update(const or {})
    g['PRIM'], g['REUSE'] = PRIMS[WORLDS[world][0]], WORLDS[world][1]


def compose(seq):
    t = IDENT
    for i in seq:
        p = PRIM[i]
        t = tuple(p[v] for v in t)
    return t


def make_world(seed):
    r = random.Random(seed)
    motifs, mcnt, fams, slots, fcnt, flast, seen = [], [], [], [], [], [], {IDENT}
    while len(fams) < F:
        k = len(fams)
        seq, sl, newm = [], [], []
        for _ in range(SIZES[k]):
            u = r.random()
            if fams and u < WHOLE:
                w = fcnt if REUSE == 'pa' else [2.0 ** (-(k - t) / 2) for t in flast]
                j = r.choices(range(k), weights=w)[0]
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
        motifs += newm
        mcnt += [1] * len(newm)
        for kind, j in sl:
            if kind == 'm':
                mcnt[j] += 1
            else:
                fcnt[j] += 1
                flast[j] = k
        seen.add(t)
        fams.append(seq)
        slots.append(sl)
        fcnt.append(1)
        flast.append(k)
    streams = []
    for k in range(F):
        s = [x for x in range(M) if x not in Q]
        random.Random(seed * 1000 + k).shuffle(s)
        streams.append(s)
    return dict(seqs=fams, slots=slots, targets=[compose(s) for s in fams], streams=streams, motifs=motifs)


INV_CACHE = {}


def inverse(table):
    inv = INV_CACHE.get(table)
    if inv is None:
        inv = [[] for _ in range(M)]
        for x, y in enumerate(table):
            inv[y].append(x)
        INV_CACHE[table] = inv
    return inv


USED, DELTA = 0, 1                    # accumulators: [used, delta, weight of used, weight of delta]


class Body:
    """Library, consequence index and settlement ledger of one life."""

    def __init__(self, arm):
        self.arm, self.ent, self.next_id, self.index, self.maint, self.k = arm, {}, 0, {}, 0, 0
        self.err = [0.0] * len(GAMMAS)          # prediction error of each version of the discount
        self.pool = {}                          # kind -> per version accumulators
        self.version, self._cache, self.judge = 0, None, 0.0
        self.index[self.key(IDENT)] = [()]
        for i in range(6):
            self.add('prim', PRIM[i], [i], -1)

    @staticmethod
    def key(t):
        return tuple(t[q] for q in Q)

    def tables(self):
        return {e['table'] for e in self.ent.values()}

    def add(self, kind, table, seq, k, fam=None, src=()):
        i = self.next_id
        self.next_id += 1
        self.ent[i] = dict(id=i, kind=kind, table=table, seq=list(seq), born=k, fam=fam,
                           src=list(src), last=k, uses=0, acc=[[0.0] * 4 for _ in GAMMAS])
        self._put((i,), table)
        for o in list(self.ent.values()):
            u = o['table']
            self._put((i, o['id']), tuple(u[v] for v in table))
            if o['id'] != i:
                self._put((o['id'], i), tuple(table[v] for v in u))
        self.version += 1
        return self.ent[i]

    def _put(self, prog, table):
        self.index.setdefault(self.key(table), []).append(prog)
        self.maint += 1

    def remove(self, ids):
        ids = set(ids)
        for i in ids:
            del self.ent[i]
        for key in list(self.index):
            lst = self.index[key]
            self.maint += len(lst)
            keep = [p for p in lst if ids.isdisjoint(p)]
            if keep:
                self.index[key] = keep
            else:
                del self.index[key]
        self.version += 1

    def run(self, prog):
        t = IDENT
        for i in prog:
            e = self.ent[i]['table']
            t = tuple(e[v] for v in t)
        return t

    # one estimator, read by every decision
    def active(self):
        return min(range(len(GAMMAS)), key=lambda v: (self.err[v], v))

    def estimate(self, i, field, v):
        e = self.ent[i]
        return self._shrink(e['acc'][v], field, self.prior(e['kind'], field, v))

    def prior(self, kind, field, v):
        group = [p[v] for kk, p in self.pool.items() if (kk == 'prim') == (kind == 'prim')]
        x, w = sum(a[field] for a in group), sum(a[2 + field] for a in group)
        top = x / w if w > 0 else (0.5 if field == USED else 0.0)
        return self._shrink(self.pool[kind][v], field, top) if kind in self.pool else top

    @staticmethod
    def _shrink(a, field, prior):
        return (a[field] + ALPHA * prior) / (a[2 + field] + ALPHA)

    def judged(self, xs, ys, cap, exclude=frozenset()):
        """A judging search paid from the account; None when the account is empty (undecided)."""
        c = min(cap, int(self.judge))
        if c < 1:
            return None
        n = find(self, xs, ys, c, exclude)[1]
        self.judge -= n
        self.maint += n
        return n

    def costs(self):
        if self._cache and self._cache[0] == self.version:
            return self._cache[1]
        ids = list(self.ent)
        if not self.arm['prior']:
            c = {i: math.log2(len(ids)) for i in ids}
        else:
            v = self.active()
            w = {i: self.estimate(i, USED, v) + 1e-3 for i in ids}
            s = sum(w.values())
            c = {i: -math.log2(x / s) for i, x in w.items()}
        self._cache = (self.version, c)
        return c

    def settle(self, k, xs, ys, prog):
        """Settle every held entry on this real task; Delta only under competition for the budget."""
        used, base = set(prog or ()), None
        live = self.arm['settle'] and sum(e['kind'] != 'prim' for e in self.ent.values()) >= LIB_BUDGET
        for v, g in enumerate(GAMMAS):                  # time passes for every accumulator
            for a in [e['acc'][v] for e in self.ent.values()] + [p[v] for p in self.pool.values()]:
                a[:] = [g * x for x in a]
        for i, e in list(self.ent.items()):
            u, d = (1.0 if i in used else 0.0), None
            if e['kind'] != 'prim' and live:
                d = 0.0
                if u:
                    if base is None:
                        base = self.judged(xs, ys, CF_CAP)
                    c1 = None if base is None else self.judged(xs, ys, CF_CAP, frozenset([i]))
                    d = None if c1 is None else max(0.0, c1 - base)
                for v in range(len(GAMMAS)):
                    if d is not None:
                        self.err[v] += (math.log1p(self.estimate(i, DELTA, v)) - math.log1p(d)) ** 2
            if u:
                e['uses'] += 1
                e['last'] = k
            pool = self.pool.setdefault(e['kind'], [[0.0] * 4 for _ in GAMMAS])
            for a in e['acc'] + pool:
                a[USED] += u
                a[2 + USED] += 1.0
                if d is not None:
                    a[DELTA] += d
                    a[2 + DELTA] += 1.0
        self.version += 1


class Cap(Exception):
    pass


def find(body, xs, ys, cap, exclude=frozenset(), maxlen=12, delta=1.0):
    """Return (program as entry ids or None, nodes). Not found = censored at cap."""
    cost = body.costs()
    ids = sorted((i for i in body.ent if i not in exclude), key=lambda i: (cost[i], i))
    C = [cost[i] for i in ids]
    T = [body.ent[i]['table'] for i in ids]
    nq, nodes, budget, tested, index = len(Q), 0, C[0], set(), body.index

    def ok(prog):
        t = body.run(prog)
        return all(t[x] == y for x, y in zip(xs, ys))

    def test_key(key, suffix):
        nonlocal nodes
        for prog in index.get(key, ()):
            nodes += 1
            if exclude and not exclude.isdisjoint(prog):
                continue
            full = prog + suffix
            if full not in tested:
                tested.add(full)
                if ok(full):
                    return list(full)
        return None

    def lookup(sets, suffix):
        nonlocal nodes
        size = 1
        for s in sets:
            size *= len(s)
        if size <= len(index):
            keys, match = itertools.product(*sets), None
        else:                                            # scan the cheaper side
            keys, match = list(index), [set(s) for s in sets]
        for key in keys:
            nodes += 1
            if match is None or all(key[i] in match[i] for i in range(nq)):
                got = test_key(key, suffix)
                if got is not None:
                    return got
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
                suf = (ids[j],) + suffix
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

    goal = [[y] for y in ys[:nq]]                    # xs start with Q
    try:
        got = lookup(goal, ())
        if got is not None:
            return got, nodes
        while budget < 400:
            got = back(goal, (), 0.0, 0)
            if got is not None:
                return got, nodes
            budget += delta
    except Cap:
        pass
    return None, max(nodes, cap)


def learn(body, target, stream, cap):
    """Returns (program, table, nodes, contacts, examples seen). Each submission uses fresh probes."""
    xs, pos, nodes, subs = list(Q) + stream[:N_RAND], N_RAND, 0, 0
    while nodes < cap:
        prog, n = find(body, xs, [target[x] for x in xs], cap - nodes)
        nodes += n
        if prog is None or pos + V + N_PROBE > len(stream):
            break
        tab = body.run(prog)
        new = stream[pos:pos + V]
        pos += V
        xs = xs + new
        if any(tab[x] != target[x] for x in new):
            continue
        probes = stream[pos:pos + N_PROBE]
        pos += N_PROBE
        subs += 1
        if sum(tab[x] == target[x] for x in probes) >= PASS:
            return prog, tab, nodes, len(xs) + N_PROBE * subs, xs
        xs = xs + stream[pos:pos + MORE]
        pos += MORE
    return None, None, max(nodes, cap), len(xs) + N_PROBE * subs, xs


def next_use(e, k, W):
    for k2 in range(k + 1, F):
        if any(kind == 'w' and W['targets'][j] == e['table'] for kind, j in W['slots'][k2]):
            return k2
    return F + 1


def release(body, k, W):
    rel = body.arm['rel']
    cands = [e for e in body.ent.values() if e['kind'] != 'prim']
    over = len(cands) - LIB_BUDGET
    if rel == 'none' or over <= 0:
        return []
    if rel == 'value':
        v = body.active()
        cands.sort(key=lambda e: (body.estimate(e['id'], DELTA, v), e['born'], e['id']))
    elif rel == 'lru':
        cands.sort(key=lambda e: (e['last'], e['born'], e['id']))
    elif rel == 'lfu':
        cands.sort(key=lambda e: (e['uses'], e['last'], e['id']))
    else:
        cands.sort(key=lambda e: (-next_use(e, k, W), e['born'], e['id']))
    out = [e['id'] for e in cands[:over]]
    body.remove(out)
    return out


def node(e):
    return f"f{e['fam']}" if e['kind'] == 'family' else f"w{e['id']}"


def contains(seq, g):
    n = len(g)
    return any(seq[a:a + n] == g for a in range(len(seq) - n + 1))


def condense(body, k, tasks, W):
    """Propose recurring segments of her own spellings; add the best if it makes old work easier."""
    cnt = {}
    for e in body.ent.values():
        s = e['seq']
        if e['kind'] != 'prim':
            for g in {tuple(s[a:b]) for a in range(len(s)) for b in range(a + 2, min(len(s), a + L_MAX) + 1)}:
                cnt[g] = cnt.get(g, 0) + 1
    true = {tuple(m) for m in W['motifs']} if body.arm.get('oracle') else None
    cands = sorted(((g, n) for g, n in cnt.items() if n >= 2 and (true is None or g in true)),
                   key=lambda c: (-(c[1] - 1) * (len(c[0]) - 1), len(c[0]), c[0]))
    top, seen = [], body.tables() | {IDENT}
    for g, _ in cands:
        t = compose(g)
        if t not in seen:
            seen.add(t)
            top.append(list(g))
        if len(top) == K_C:
            break
    if not top or not tasks:
        return None

    def own(k2):
        return frozenset(i for i, e in body.ent.items() if e['fam'] == k2)
    base = []
    for k2, xs, ys, _ in tasks:
        c0 = body.judged(xs, ys, CF_CAP, own(k2))
        if c0 is None:
            return None
        base.append(c0)
    best = None
    for g in top:
        w = body.add('word', compose(g), g, k)
        gain = 0
        for (k2, xs, ys, _), c0 in zip(tasks, base):
            c1 = body.judged(xs, ys, c0, own(k2))
            gain += 0 if c1 is None else max(0, c0 - c1)
        body.remove([w['id']])
        if gain > 2 * len(body.ent) + 1 and (best is None or gain > best[1]):
            best = (g, gain)
    if best is None:
        return None
    g = best[0]
    src = [node(e) for e in body.ent.values() if e['kind'] != 'prim' and contains(e['seq'], g)]
    return body.add('word', compose(g), g, k, src=src)


def value_diag(body, k, W, H=3, cap=100_000):
    """Same checkpoint, library frozen: true value of each candidate over the next H families."""
    fut = list(range(k + 1, min(F, k + 1 + H)))
    cands = [e for e in body.ent.values() if e['kind'] != 'prim']
    if not fut or len(cands) <= LIB_BUDGET:
        return None
    ex = {k2: list(Q) + W['streams'][k2][:4] for k2 in fut}

    def cost(excl):
        return sum(find(body, ex[k2], [W['targets'][k2][x] for x in ex[k2]], cap, exclude=excl)[1] for k2 in fut)
    base = cost(frozenset())
    true = {e['id']: cost(frozenset([e['id']])) - base for e in cands}
    v = body.active()
    est = {e['id']: body.estimate(e['id'], DELTA, v) for e in cands}
    pick = dict(value=min(cands, key=lambda e: (est[e['id']], e['born'], e['id'])),
                lru=min(cands, key=lambda e: (e['last'], e['born'], e['id'])),
                lfu=min(cands, key=lambda e: (e['uses'], e['last'], e['id'])),
                belady=max(cands, key=lambda e: (next_use(e, k, W), -e['born'])))
    lo = min(true.values())
    return dict(k=k, rho=spearman([est[i] for i in true], list(true.values())),
                regret={p: true[e['id']] - lo for p, e in pick.items()})


def spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i])
        r, i = [0.0] * len(x), 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.0


def catalysis(body, hist, cap=300_000, margin=0.75):
    """Max RAF on her final library. Family x is catalysed by entry i if cutting i (x's own entry cut too)
    raises relearning x on her examples by the margin; a word's formation by any two of its sources."""
    import numpy as np
    sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0])
    import raf
    held = [e for e in body.ent.values() if e['kind'] != 'prim']
    cat, edges, backward, new_old = {}, 0, 0, 0
    for x, xs, ys, _ in hist:
        own = frozenset(i for i, e in body.ent.items() if e['fam'] == x)
        c0 = find(body, xs, ys, cap, exclude=own)[1]
        cs = []
        for e in held:
            if e['id'] in own:
                continue
            c1 = find(body, xs, ys, cap, exclude=own | {e['id']})[1]
            if c1 * margin >= c0 and c1 > c0:
                cs.append(frozenset([node(e)]))
                edges += 1
                newer = (e['fam'] if e['kind'] == 'family' else e['born']) > x
                backward += newer
                new_old += newer and e['kind'] == 'word'
        cat[f'f{x}'] = cs
    for e in held:
        if e['kind'] == 'word':
            cat[node(e)] = [frozenset(p) for p in itertools.combinations(sorted(set(e['src'])), 2)]
    R = raf.max_raf(raf.learning_network(cat), {'experience'})
    names = sorted(cat)
    pos = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)))
    for j, cs in cat.items():
        for c in cs:
            for p in c:
                if p in pos:
                    A[pos[p], pos[j]] += 1.0 / len(c)
    rho = float(max(abs(np.linalg.eigvals(A)))) if A.any() else 0.0
    return dict(nodes=len(names), raf=len(R) / max(1, len(names)), edges=edges, backward=backward,
                new_word_old_family=new_old, outdeg=raf.outdegree(cat), rho=rho)


def ref_life(W):
    seen_m, rows = set(), []
    for k in range(F):
        body = Body(REF_ARM)
        m0, have = body.maint, body.tables()
        for kind, j in W['slots'][k]:
            whole = kind == 'w'
            t = W['targets'][j] if whole else compose(W['motifs'][j])
            if (whole or j in seen_m) and t not in have:
                body.add('family' if whole else 'word', t, W['seqs'][j] if whole else W['motifs'][j], k,
                         fam=j if whole else None)
                have.add(t)
        seen_m |= {j for kind, j in W['slots'][k] if kind == 'm'}
        prog, tab, nodes, contacts, xs = learn(body, W['targets'][k], W['streams'][k], CAP)
        rows.append(dict(k=k, nodes=nodes, contacts=contacts, learned=prog is not None,
                         exact=tab == W['targets'][k], maint=body.maint - m0))
    return rows


def life(arm_name, seed, world, const=None, diag=False, struct=False):
    configure(world, const)
    W = make_world(seed)
    t0 = time.process_time()
    out = dict(arm=arm_name, seed=seed, world=world, const=const or {}, diag=[])
    if arm_name == 'ref':
        out.update(rows=ref_life(W), cpu=round(time.process_time() - t0, 1))
        return out
    arm = ARMS[arm_name]
    body = Body(arm)
    rows, hist, cut = [], [], []
    for k in range(F):
        body.k, m0 = k, body.maint
        prog, tab, nodes, contacts, xs = learn(body, W['targets'][k], W['streams'][k], CAP)
        ys = [W['targets'][k][x] for x in xs]
        body.judge += JUDGE_X * nodes
        row = dict(k=k, nodes=nodes, contacts=contacts, learned=prog is not None,
                   exact=bool(prog is not None and tab == W['targets'][k]))
        body.settle(k, xs, ys, prog)
        if prog is not None and arm['lib']:
            hist.append((k, xs, ys, nodes))
            if tab not in body.tables():
                body.add('family', tab, [p for i in prog for p in body.ent[i]['seq']], k, fam=k)
            if arm['cond']:
                w = condense(body, k, hist[-H_C:], W)
                row['word'] = None if w is None else len(w['seq'])
        if diag:
            d = value_diag(body, k, W)
            if d:
                out['diag'].append(d)
        if arm['lib']:
            release(body, k, W)
        if arm.get('cut') and k == CUT_AT - 1:
            nonprim = sorted(i for i, e in body.ent.items() if e['kind'] != 'prim')
            gone = random.Random(seed * 13).sample(nonprim, len(nonprim) // 2)
            cut = [(body.ent[i]['kind'], body.ent[i]['fam'], body.ent[i]['table']) for i in gone]
            body.remove(gone)
            first = {r['k']: r['nodes'] for r in rows + [row]}
            ratios = []
            for kind, fam, _ in cut:
                if kind == 'family':
                    _, xs2, ys2, _ = next(h for h in hist if h[0] == fam)
                    ratios.append(lg(find(body, xs2, ys2, CAP)[1]) - lg(first[fam]))
            out['regen'] = dict(cut=len(cut), fam_log_ratio=ratios)
        row.update(maint=body.maint - m0, lib=sum(e['kind'] != 'prim' for e in body.ent.values()),
                   words=sum(e['kind'] == 'word' for e in body.ent.values()),
                   index=sum(len(v) for v in body.index.values()), gamma=GAMMAS[body.active()])
        rows.append(row)
    out.update(rows=rows, cpu=round(time.process_time() - t0, 1))
    if cut:
        tabs = body.tables()
        out['regen']['back'] = sum(t in tabs for _, _, t in cut)
    if struct:
        out['struct'] = catalysis(body, hist)
    return out


# ---------- report ----------

def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float('nan')


def slope(ys):
    n = len(ys)
    mx, my = (n + 1) / 2, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(range(1, n + 1), ys)) / sum((x - mx) ** 2 for x in range(1, n + 1))


def lg(x):
    return math.log10(max(1, x))


def gates(by, subj, seeds, world, struct_subj=None):
    """The pre-registered gates for one subject arm in one world; by[(arm, seed, world)] -> life."""
    n = len(seeds)

    def R(a, s):
        return by[(a, s, world)]['rows']

    def logF(a, s):
        return [lg(rr['nodes']) - lg(r['nodes']) for rr, r in zip(R('ref', s), R(a, s))]

    def paired(a, others, s):
        ok = [k for k in range(F) if R(a, s)[k]['learned'] and all(R(o, s)[k]['learned'] for o in others)]
        tot = lambda b: sum(R(b, s)[k]['nodes'] + R(b, s)[k]['maint'] for k in ok)
        return tot(a), min(tot(o) for o in others)
    chg = lambda a, s: mean(logF(a, s)[12:]) - mean(logF(a, s)[:12])
    g0 = sum(chg(subj, s) >= 0 for s in seeds)
    g1 = sum(chg(subj, s) >= chg('lru', s) for s in seeds)
    g2 = sum(mean(logF(subj, s)[12:]) > mean(logF('cold', s)[12:]) for s in seeds)
    e1 = sum(paired(subj, ['cold'], s)[0] < paired(subj, ['cold'], s)[1] for s in seeds)
    e2 = sum(paired(subj, ['lru', 'lfu'], s)[0] < paired(subj, ['lru', 'lfu'], s)[1] for s in seeds)
    r1 = sum(sum(r['exact'] for r in R(subj, s)) > sum(r['exact'] for r in R('cold', s)) for s in seeds)
    sl = lambda a, s: slope([lg(r['nodes']) for r in R(a, s)])
    c1 = sum(sl(subj, s) < sl('cold', s) for s in seeds)
    c0 = sum(sl(subj, s) <= 0 for s in seeds)
    out = dict(growth=(g1 >= 6 and g2 >= 7, f'change>=lru {g1}/{n}, late>cold {g2}/{n} (absolute late>=early {g0}/{n}, not gated)'),
               economy=(e1 >= 7 and e2 >= 6, f'<cold {e1}/{n}, <min(lru,lfu) {e2}/{n}'),
               reach=(r1 >= 7, f'exact>cold {r1}/{n}'),
               curve=(c1 >= 7, f'slope<cold {c1}/{n} (slope<=0 {c0}/{n}, not gated)'))
    sa = struct_subj or subj
    st = [by.get((sa, s, world), {}).get('struct') for s in seeds]
    if all(st):
        ne = sum(x['raf'] > 0 for x in st)
        out['structure'] = (ne >= 6 or world == 'recent', f'{sa}: RAF non-empty {ne}/{n}, share {mean(x["raf"] for x in st):.2f}, '
                            f'out-degree {mean(x["outdeg"] for x in st):.2f}, rho {mean(x["rho"] for x in st):.2f}, '
                            f'backward {mean(x["backward"] for x in st):.1f}, new word->old family '
                            f'{mean(x["new_word_old_family"] for x in st):.1f}')
    return out


def report(lives, seeds, worlds, arms):
    by = {(r['arm'], r['seed'], r['world']): r for r in lives}
    L, verdict, n = [], {}, len(seeds)
    for w in worlds:
        def R(a, s):
            return by[(a, s, w)]['rows']

        def logF(a, s, ks):
            return mean(lg(by[('ref', s, w)]['rows'][k]['nodes']) - lg(R(a, s)[k]['nodes']) for k in ks)
        L.append(f'=== world {w} ===')
        L.append('mean log10 C_k (search nodes), k=1..24 | exact/passed | log10 total | slope | cpu s/life')
        for a in arms:
            if (a, seeds[0], w) in by:
                C = [[lg(r['nodes']) for r in R(a, s)] for s in seeds]
                L.append(f'{a:<11} ' + ' '.join(f'{mean(c[k] for c in C):3.1f}' for k in range(F)) +
                         f" | {sum(r['exact'] for s in seeds for r in R(a, s)):3d}/{sum(r['learned'] for s in seeds for r in R(a, s)):3d}"
                         f" | {mean(lg(sum(r['nodes'] + r['maint'] for r in R(a, s))) for s in seeds):5.2f}"
                         f" | {mean(slope(c) for c in C):+.3f} | {mean(by[(a, s, w)]['cpu'] for s in seeds):.1f}")
        if ('value', seeds[0], w) not in by:
            L.append('')
            continue
        L.append('mean log10 F_k (maturity against ref), k=1..24:')
        for a in ('value', 'value_keep', 'lru', 'lfu', 'oracle_cond', 'cold'):
            if (a, seeds[0], w) in by:
                L.append(f'  {a:<11} ' + ' '.join(f'{mean(logF(a, s, [k]) for s in seeds):+4.1f}' for k in range(F)))
        V_ = [R('value', s) for s in seeds]
        L.append(f"value: words formed {mean(sum(1 for r in v if r.get('word')) for v in V_):.1f}/life, held at end "
                 f"{mean(v[-1]['words'] for v in V_):.1f}; active discount at end {[v[-1]['gamma'] for v in V_]}; "
                 f"maintenance share {mean(sum(r['maint'] for r in v) / sum(r['nodes'] + r['maint'] for r in v) for v in V_):.2f}; "
                 f"index programs at end {mean(v[-1]['index'] for v in V_):.0f}")
        G = gates(by, 'value', seeds, w)
        for g, (ok, txt) in G.items():
            L.append(f'  {g:<10} {txt}   -> {"PASS" if ok else "fail"}')
        verdict[w] = 'structure' in G and all(G[g][0] for g in ('growth', 'economy', 'reach', 'structure'))
        if w == 'recent':
            L.append('  (structure is reported, not gated, in recent: the oracle condenser failed it in calibration)')

        def late(a, s):
            return sum(R(a, s)[k]['nodes'] + R(a, s)[k]['maint'] for k in range(12, F)
                       if all(R(b, s)[k]['learned'] for b in ('value_keep', 'lru', 'lfu')))
        p1 = sum(late('lfu', s) < late('lru', s) for s in seeds)
        p2 = sum(late('lru', s) < late('lfu', s) for s in seeds)
        p3 = sum(lg(late('value_keep', s)) <= lg(min(late('lru', s), late('lfu', s))) + 0.1 for s in seeds)
        L.append(f'  predict    families 13-24: lfu<lru {p1}/{n}, lru<lfu {p2}/{n}, value_keep within +0.1 of min(lru,lfu) {p3}/{n}')
        D = [d for s in seeds for d in by[('value_keep', s, w)]['diag']]
        if D:
            L.append(f'  accuracy   {len(D)} releases: rank correlation {mean(d["rho"] for d in D):+.2f}; mean regret '
                     '(nodes, next 3 families) ' + ', '.join(f'{p} {mean(d["regret"][p] for d in D):.0f}' for p in ('value', 'lru', 'lfu', 'belady')))
        rg = [by[('cut', s, w)].get('regen') for s in seeds if ('cut', s, w) in by]
        if rg and all(rg):
            rat = sorted(x for g in rg for x in g['fam_log_ratio'])
            gap = mean(logF('cut', s, range(16, F)) - logF('value', s, range(16, F)) for s in seeds)
            L.append(f'  regen      cut {mean(g["cut"] for g in rg):.1f}/life, back by the end {mean(g["back"] for g in rg):.1f}; '
                     f'refind cut families log10(C_regen/C_first) median {rat[len(rat) // 2] if rat else float("nan"):+.2f}; '
                     f'maturity k17-24 cut minus value {gap:+.2f}')
        L.append('')
    if verdict:
        L.append('ROUND: ' + ('保留' if all(verdict.values()) else '淘汰') + '  ' + str(verdict))
    return '\n'.join(L), verdict


def calib_report(lives, seeds, worlds):
    by = {(r['arm'], r['seed'], r['world']): r for r in lives}
    L = ['calibration (dev seeds): ref and belady (structure: oracle_cond) must pass growth, cold must fail']
    for w in worlds:
        for subj, ss in (('ref', 'oracle_cond'), ('belady', 'oracle_cond'), ('cold', 'cold')):
            G = gates(by, subj, seeds, w, struct_subj=ss)
            L.append(f'{w:<7} {subj:<5} ' + '; '.join(f'{g} {"PASS" if ok else "fail"} ({t})' for g, (ok, t) in G.items()))
    return '\n'.join(L)


def _job(a):
    return life(*a)


def run(jobs, workers=12):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_job, jobs, chunksize=1))


def seeds_from(h, n=8):
    return [int(hashlib.sha256(f'{h}:{i}'.encode()).hexdigest()[:8], 16) for i in range(n)]


WORLD_LIST = ('base', 'rev', 'recent')
ALL_ARMS = ('value', 'value_keep', 'lru', 'lfu', 'belady', 'oracle_cond', 'cold', 'ref', 'cut')
STRUCT_ARMS = ('value', 'value_keep', 'oracle_cond', 'cold')


def main_run(out, spec):
    seeds = list(range(8)) if spec == 'dev' else seeds_from(spec)
    jobs = [(a, s, w, None, a == 'value_keep', a in STRUCT_ARMS) for w in WORLD_LIST for s in seeds for a in ALL_ARMS]
    lives = run(jobs)
    txt, _ = report(lives, seeds, WORLD_LIST, ALL_ARMS)
    if spec == 'dev':
        txt = calib_report(lives, seeds, WORLD_LIST) + '\n\n' + txt
    txt = f'seeds {spec}: {seeds}\n' + txt
    print(txt)
    json.dump(dict(seeds=seeds, lives=lives, summary=txt), open(out, 'w'), default=list)
    open(out.replace('.json', '.txt'), 'w', encoding='utf-8').write(txt + '\n')


SENS = {
    'budget8': (dict(LIB_BUDGET=8), ('value', 'lru', 'lfu')),
    'budget24': (dict(LIB_BUDGET=24), ('value', 'lru', 'lfu')),
    'kc2': (dict(K_C=2), ('value',)), 'kc8': (dict(K_C=8), ('value',)),
    'hc2': (dict(H_C=2), ('value',)), 'hc8': (dict(H_C=8), ('value',)),
    'lmax4': (dict(L_MAX=4), ('value',)), 'lmax8': (dict(L_MAX=8), ('value',)),
    'alpha1': (dict(ALPHA=1.0), ('value',)), 'alpha4': (dict(ALPHA=4.0), ('value',)),
    'judge025': (dict(JUDGE_X=0.25), ('value',)), 'judge4': (dict(JUDGE_X=4.0), ('value',)), 'gamma1': (dict(GAMMAS=(1.0,)), ('value',)),
    'q3': (dict(Q=(5, 17, 42)), ('value', 'lru', 'lfu', 'cold', 'ref')),
    'q6': (dict(Q=(5, 17, 42, 77, 88, 93)), ('value', 'lru', 'lfu', 'cold', 'ref')),
}


def main_sens(out, dev_json):
    """One constant at a time on dev seeds; other arms come from the dev run unless listed."""
    seeds = list(range(8))
    base = json.load(open(dev_json))['lives']
    jobs = [(a, s, w, c, False, a == 'value') for c, arms in SENS.values() for w in WORLD_LIST for s in seeds for a in arms]
    lives = run(jobs)
    L = ['sensitivity (dev seeds 0-7): gates of the value arm when one constant changes']
    for name, (c, arms) in SENS.items():
        by = {(r['arm'], r['seed'], r['world']): r for r in base}
        by.update({(r['arm'], r['seed'], r['world']): r for r in lives if r['const'] == c})
        for w in WORLD_LIST:
            G = gates(by, 'value', seeds, w)
            L.append(f'{name:<9} {w:<7} ' + '; '.join(f'{g} {"P" if ok else "f"} ({t})' for g, (ok, t) in G.items()))
    txt = '\n'.join(L)
    print(txt)
    json.dump(dict(lives=lives, summary=txt), open(out, 'w'), default=list)
    open(out.replace('.json', '.txt'), 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__':
    {'run': main_run, 'sens': main_sens}[sys.argv[1]](*sys.argv[2:])
