"""Program world v3: maturity, reach and the five acceptance readouts (experiment, expires 2027-01-31).

History. v1 and the one continued sweep v2 (commit 2ffe2e20, ledger 后续十三) failed their slope test.
Diagnosis carried into this design:
  - knowledge as burden: a larger library widened every search step and its prior pushed short
    primitive-only programs back (one family: 1.58M nodes with library vs 9k cold);
  - release after 4 unused families threw away whole products that later families reuse;
  - the slope readout was dominated by censoring at the cap.
The user approved (12-23) the five readouts of EXAM_AND_CURRICULUM 7.5 alongside the slope.

World. Functions on Z_101 from six primitives. Family k is a sequence of slots: a hidden two-primitive
motif reused with preferential attachment, a fresh motif with probability ETA, or a whole earlier
family with probability WHOLE=0.5, chosen with preferential attachment (several per family allowed).
24 families, two slots for the first four, then three; target depth capped at 40 primitives.
Pre-run correction (smoke on seed 0, before any verdict run): with four slots per family and up to one
whole earlier family, even the oracle reference was censored on 7/24 families, because a flat library
of N entries makes a four-token family cost about N^4 however perfect the knowledge. Compounding needs
the world's units to grow with what has been learned, so that a new family stays two or three tokens
deep in the learned language (as mathematics builds on lemmas). The world was changed accordingly; the
hierarchy (WHOLE) is a control parameter of the phase diagram, not an assumption about all worlds.
Cells: ETA in {0.1, 0.3}. 12 sealed probes per family, pass mark 11/12.

Learner (one body, one search law). Iterative deepening on description length over token sets.
Changes from v1, each answering a diagnosis above:
  - dovetailed views: the cold view (primitives, uniform) and the library view (primitives + library,
    usage prior) are searched in alternation with doubling node budgets, so knowledge can cost at
    most a constant factor over not having it (Good Views: several ways of looking, paid by use);
  - release priced by regeneration: an entry unused for 4 families is released only if it can be
    regenerated from the rest of the library in <= 3000 nodes; the check is charged as maintenance.
Arms (one factor each against full):
  full         dovetail, regeneration-priced release, refactor, verify
  cold         cold view only
  oracle       reference, not a learner: library = the true motifs seen in earlier families and the
               earlier families themselves, uniform prior, dovetailed with the cold view. Its cost is
               C*_k: the price of paying only for what is truly new in family k.
  no_dovetail  library view only (v1 routing)
  window_rel   release after 4 unused families regardless of regeneration cost (v1 economy)
  no_refactor  whole products only
  scaffold     full, plus during families 1-8 the world lends the true motifs of the current family as
               temporary entries (world support, counted in C_env), withdrawn from family 9 on
  regen        full, but after family 12 half of the non-primitive library is deleted

Readouts (EXAM 7.5). Maturity F_k = C*_k / C_k on search nodes (capped), reported as log10 F;
reach = families learned within the cap; total cost = search + maintenance nodes; contacts separate;
structure = catalysis network over the final library of full (edge: removing an entry makes
relearning a family >= 1/0.75 costlier under the same dovetailed learner), max-RAF share, out-degree,
spectral radius (AND sets split evenly); autonomy = scaffold vs full after withdrawal; regeneration
= regen vs full after the cut; slope of log C_k kept as the performance index.

Open-round four items (written before the first run, 12-23).
  Hypothesis: with dovetailed views and regeneration-priced release, in the ETA=0.1 world the body
    becomes more practised over life (maturity rises toward the reference) while cold falls behind,
    at lower total cost and wider reach; the library forms a self-sustaining catalytic set.
  Pass (ETA=0.1 cell, 8 seeds; ETA=0.3 reported with the same tests):
    growth    mean log10 F over k=13..24 > over k=1..12 for full in >= 7/8 seeds, and full > cold on
              the late mean in >= 7/8;
    economy   total cost full < cold in >= 7/8 seeds, and full <= 3*cold + 2000 nodes on >= 95% of
              families (the dovetail guarantee);
    reach     learned(full) >= learned(cold) in 8/8 seeds;
    structure max RAF non-empty in >= 6/8 seeds;
    autonomy  scaffold's mean log10 F over k=9..24 >= full's in >= 6/8 seeds;
    regen     regen's mean log10 F over k=17..24 >= full's - 0.1 in >= 6/8 seeds;
    slope     slope(full) < slope(cold) in >= 7/8 (performance index, reported).
  The round passes if growth, economy, reach and structure pass; autonomy and regeneration get their
  own verdicts. A failed item is not re-read as passed by changing readouts afterwards.
  Budget: CPU only, <= 2 hours wall, writes E:/mengli-runs/knowledge_org/program_world_v3.*.

Usage: python program_world.py OUT_JSON [SEEDS]
"""
from __future__ import annotations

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
N_PROBE, PASS = 12, 11
N0, V, MORE = 2, 3, 2
CAP = 3_000_000
B0 = 2000
RELEASE_AFTER, REGEN = 4, 3000
SCAFFOLD_UNTIL, CUT_AT = 8, 12
ARMS = {
    'full':        dict(lib=1, dove=1, rel='regen', refactor=1),
    'cold':        dict(lib=0, dove=0, rel='none', refactor=0),
    'oracle':      dict(lib=0, dove=1, rel='none', refactor=0, oracle=1),
    'no_dovetail': dict(lib=1, dove=0, rel='regen', refactor=1),
    'window_rel':  dict(lib=1, dove=1, rel='window', refactor=1),
    'no_refactor': dict(lib=1, dove=1, rel='regen', refactor=0),
    'scaffold':    dict(lib=1, dove=1, rel='regen', refactor=1, scaffold=1),
    'regen':       dict(lib=1, dove=1, rel='regen', refactor=1, cut=1),
}


def compose(seq):
    t = IDENT
    for i in seq:
        p = PRIM[i]
        t = tuple(p[v] for v in t)
    return t


def make_world(seed):
    """Returns per family: primitive sequence, slot list [('m', motif id) | ('w', family id)], table,
    probes; and the motif table list."""
    r = random.Random(seed)
    motifs, mcnt, fams, slots, fcnt, seen = [], [], [], [], [], {IDENT}
    while len(fams) < F:
        seq, sl, used_whole = [], [], False
        mc = list(mcnt)
        newm = []
        for _ in range(SIZES[len(fams)]):
            u = r.random()
            if fams and u < WHOLE:
                j = r.choices(range(len(fams)), weights=fcnt)[0]
                seq += fams[j]
                sl.append(('w', j))
                used_whole = True
            elif motifs and u < 1 - ETA:
                j = r.choices(range(len(motifs)), weights=mc[:len(motifs)])[0]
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
        # commit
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
    probes = [r.sample(range(M), N_PROBE) for _ in range(F)]
    return fams, slots, [compose(s) for s in fams], probes, [compose(m) for m in motifs]


class Cap(Exception):
    pass


def search(tabs, costs, xs, ys, cap, maxlen=12, delta=1.0):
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


def prior_costs(entries, idx, prior):
    if not prior:
        return [math.log2(len(idx))] * len(idx)
    w = [entries[i]['uses'] + 1.0 for i in idx]
    s = sum(w)
    return [-math.log2(x / s) for x in w]


def views_for(entries, arm):
    prim = [i for i, e in enumerate(entries) if e['kind'] == 'prim']
    if not arm['lib'] and not arm.get('oracle'):
        return [(prim, False)]
    full = list(range(len(entries)))
    if arm.get('oracle'):
        return [(prim, False), (full, False)]
    if not arm['dove']:
        return [(full, True)]
    return [(prim, False), (full, True)]


def dovetail(entries, views, xs, ys, cap):
    """Alternate views with doubling budgets. Returns (program as entry indices or None, nodes)."""
    tabs = [e['table'] for e in entries]
    prepared = [(idx, [tabs[i] for i in idx], prior_costs(entries, idx, pr)) for idx, pr in views]
    if len(prepared) == 1:
        idx, T, C = prepared[0]
        got, n = search(T, C, xs, ys, cap)
        return ([idx[i] for i in got] if got else None), n
    spent, b = 0, B0
    while spent < cap:
        for idx, T, C in prepared:
            got, n = search(T, C, xs, ys, min(b, cap - spent))
            spent += n
            if got:
                return [idx[i] for i in got], spent
            if spent >= cap:
                break
        b *= 2
    return None, spent


def run(entries, prog):
    t = IDENT
    for i in prog:
        e = entries[i]['table']
        t = tuple(e[v] for v in t)
    return t


def entry(kind, table, seq, k, src=(), fam=None, uses=0):
    return dict(kind=kind, table=table, seq=list(seq), uses=uses, born=k, last=k, src=set(src), fam=fam)


def learn(entries, arm, target, probes, rng, cap):
    pool = [x for x in range(M) if x not in set(probes)]
    rng.shuffle(pool)
    xs, nxt = pool[:N0], N0
    contacts, nodes = N0, 0
    views = views_for(entries, arm)
    while nodes < cap:
        prog, n = dovetail(entries, views, xs, [target[x] for x in xs], cap - nodes)
        nodes += n
        if prog is None:
            break
        tab = run(entries, prog)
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


def refactor(entries, k):
    occ = {}
    for e in entries:
        if e['kind'] != 'family':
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
        if g < 2 or added >= 2:
            break
        t = compose(sub)
        if t in have or t == IDENT:
            continue
        entries.append(entry('frag', t, sub, k, src=f, uses=len(f)))
        have.add(t)
        added += 1


def release(entries, arm, k, rng):
    """Returns (kept entries, released count, maintenance nodes)."""
    if arm['rel'] == 'none':
        return entries, 0, 0
    keep, gone, maint = [], 0, 0
    for i, e in enumerate(entries):
        idle = e['kind'] in ('family', 'frag') and k - max(e['born'], e['last']) >= RELEASE_AFTER
        if not idle:
            keep.append(e)
            continue
        if arm['rel'] == 'window':
            gone += 1
            continue
        rest = [x for j, x in enumerate(entries) if j != i]
        xs = rng.sample(range(M), 6)
        prog, n = dovetail(rest, views_for(rest, arm), xs, [e['table'][x] for x in xs], REGEN)
        maint += n
        if prog is not None and run(rest, prog) == e['table']:
            gone += 1
        else:
            keep.append(e)
            e['last'] = k            # checked: worth keeping for another window
    return keep, gone, maint


def oracle_entries(k, slots, motif_tabs, targets):
    ent = [entry('prim', PRIM[i], [i], -1) for i in range(6)]
    seen_m = sorted({j for sl in slots[:k] for kind, j in sl if kind == 'm'})
    have = {e['table'] for e in ent}
    for j in seen_m:
        if motif_tabs[j] not in have:
            ent.append(entry('frag', motif_tabs[j], [], -1))
            have.add(motif_tabs[j])
    for j in range(k):
        if targets[j] not in have:
            ent.append(entry('family', targets[j], [], j, fam=j))
            have.add(targets[j])
    return ent


def life(arm_name, seed, eta=ETA, keep_library=False):
    global ETA
    ETA = eta
    arm = ARMS[arm_name]
    seqs, slots, targets, probes, motif_tabs = make_world(seed)
    entries = [entry('prim', PRIM[i], [i], -1) for i in range(6)]
    rows, released, c_env, t0 = [], 0, 0, time.time()
    for k in range(F):
        rng = random.Random(seed * 1000 + k)
        if arm.get('oracle'):
            ent = oracle_entries(k, slots, motif_tabs, targets)
            prog, tab, nodes, contacts = learn(ent, arm, targets[k], probes[k], rng, CAP)
            rows.append(dict(k=k, nodes=nodes, maint=0, contacts=contacts, learned=prog is not None, lib=len(ent) - 6))
            continue
        lent = 0
        if arm.get('scaffold') and k < SCAFFOLD_UNTIL:
            have = {e['table'] for e in entries}
            for kind, j in slots[k]:
                if kind == 'm' and motif_tabs[j] not in have:
                    entries.append(entry('scaffold', motif_tabs[j], _spell(motif_tabs[j]), k))
                    have.add(motif_tabs[j])
                    lent += 1
            c_env += lent
        prog, tab, nodes, contacts = learn(entries, arm, targets[k], probes[k], rng, CAP)
        row = dict(k=k, nodes=nodes, contacts=contacts, learned=prog is not None,
                   wrong=bool(prog is not None and tab != targets[k]), lent=lent)
        if prog is not None:
            for i in prog:
                entries[i]['uses'] += 1
                entries[i]['last'] = k
            if arm['lib']:
                seq = [p for i in prog for p in entries[i]['seq']]
                if tab not in {e['table'] for e in entries}:
                    entries.append(entry('family', tab, seq, k, src={k}, fam=k))
        entries = [e for e in entries if e['kind'] != 'scaffold']
        if arm['lib'] and arm['refactor']:
            refactor(entries, k)
        maint = 0
        if arm['lib']:
            entries, gone, maint = release(entries, arm, k, rng)
            released += gone
        if arm.get('cut') and k == CUT_AT - 1:
            nonprim = [i for i, e in enumerate(entries) if e['kind'] != 'prim']
            drop = set(random.Random(seed * 13).sample(nonprim, len(nonprim) // 2))
            entries = [e for i, e in enumerate(entries) if i not in drop]
        row['maint'] = maint
        row['lib'] = len(entries) - 6
        rows.append(row)
    out = dict(arm=arm_name, seed=seed, eta=eta, rows=rows, released=released, c_env=c_env,
               secs=round(time.time() - t0, 1))
    if keep_library:
        out['entries'] = entries
        out['targets'] = targets
    return out


_SPELL = {}


def _spell(table):
    """Shortest primitive spelling of a motif table (motifs are two primitives)."""
    if not _SPELL:
        for a in range(6):
            _SPELL.setdefault(PRIM[a], [a])
        for a in range(6):
            for b in range(6):
                _SPELL.setdefault(compose([a, b]), [a, b])
    return list(_SPELL[table])


def slope(ys):
    n = len(ys)
    xs = list(range(1, n + 1))
    mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def catalysis(seed, eta, cap=300_000, margin=0.75):
    import numpy as np
    res = life('full', seed, eta=eta, keep_library=True)
    entries, targets = res['entries'], res['targets']
    arm = ARMS['full']
    learned = [r['k'] for r in res['rows'] if r['learned']]
    cat, edges, backward = {}, 0, 0
    A = np.zeros((F, F))
    for x in learned:
        base = [e for e in entries if e['fam'] != x and not (e['kind'] == 'frag' and len(e['src'] - {x}) < 2)]
        xs = random.Random(seed * 31 + x).sample(range(M), 6)
        ys = [targets[x][v] for v in xs]
        c0 = dovetail(base, views_for(base, arm), xs, ys, cap)[1]
        cats = []
        for y in base:
            if y['kind'] == 'prim':
                continue
            rest = [e for e in base if e is not y]
            c1 = dovetail(rest, views_for(rest, arm), xs, ys, cap)[1]
            if c1 * margin >= c0 and c1 > c0:
                cs = frozenset(sorted(y['src'] - {x})[:2]) if y['kind'] == 'frag' else frozenset([y['fam']])
                if not cs:
                    continue
                cats.append(cs)
                edges += 1
                backward += any(a > x for a in cs)
                for a in cs:
                    A[a, x] += 1.0 / len(cs)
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
    L = lambda a, s, e: [math.log10(max(1, r['nodes'])) for r in by[(a, s, e)]['rows']]
    lines = []
    for e in etas:
        lines.append(f'=== ETA {e} ===')
        lines.append('arm          log10 C_k, mean over seeds, k=1..24' + ' ' * 70 + 'learned  total(log10)  slope')
        for a in ARMS:
            C = [L(a, s, e) for s in seeds]
            m = [mean(c[k] for c in C) for k in range(F)]
            tot = mean(math.log10(sum(r['nodes'] + r['maint'] for r in by[(a, s, e)]['rows'])) for s in seeds)
            lr = sum(r['learned'] for s in seeds for r in by[(a, s, e)]['rows'])
            lines.append(f"{a:<12} " + ' '.join(f'{x:3.1f}' for x in m) +
                         f"  {lr:3d}/{F * len(seeds)}  {tot:5.2f}  {mean(slope(c) for c in C):+.3f}")
        logF = {a: {s: [o - c for o, c in zip(L('oracle', s, e), L(a, s, e))] for s in seeds} for a in ARMS}
        lines.append('log10 F_k (maturity) mean over seeds, by arm:')
        for a in ARMS:
            if a == 'oracle':
                continue
            lines.append(f"  {a:<12} " + ' '.join(f'{mean(logF[a][s][k] for s in seeds):+4.1f}' for k in range(F)))
        early = {a: {s: mean(logF[a][s][:12]) for s in seeds} for a in ARMS}
        late = {a: {s: mean(logF[a][s][12:]) for s in seeds} for a in ARMS}
        n = len(seeds)
        g1 = sum(late['full'][s] > early['full'][s] for s in seeds)
        g2 = sum(late['full'][s] > late['cold'][s] for s in seeds)
        tot = lambda a, s: sum(r['nodes'] + r['maint'] for r in by[(a, s, e)]['rows'])
        e1 = sum(tot('full', s) < tot('cold', s) for s in seeds)
        pairs = [(rf['nodes'], rc['nodes']) for s in seeds
                 for rf, rc in zip(by[('full', s, e)]['rows'], by[('cold', s, e)]['rows'])]
        e2 = sum(f <= 3 * c + 2000 for f, c in pairs) / len(pairs)
        r1 = sum(sum(r['learned'] for r in by[('full', s, e)]['rows']) >= sum(r['learned'] for r in by[('cold', s, e)]['rows']) for s in seeds)
        cs = [c for c in cats if c['eta'] == e]
        st = sum(c['raf'] > 0 for c in cs)
        au = sum(mean(logF['scaffold'][s][8:]) >= mean(logF['full'][s][8:]) for s in seeds)
        rg = sum(mean(logF['regen'][s][16:]) >= mean(logF['full'][s][16:]) - 0.1 for s in seeds)
        sl = sum(slope(L('full', s, e)) < slope(L('cold', s, e)) for s in seeds)
        ok = lambda c: 'PASS' if c else 'fail'
        lines += [
            f"growth    late>early {g1}/{n}, late full>cold {g2}/{n}   -> {ok(g1 >= 7 and g2 >= 7)}",
            f"economy   total full<cold {e1}/{n}, dovetail bound held on {e2:.1%} of families   -> {ok(e1 >= 7 and e2 >= .95)}",
            f"reach     learned full>=cold {r1}/{n}   -> {ok(r1 == n)}",
            f"structure RAF non-empty {st}/{len(cs)}; mean share {mean(c['raf'] for c in cs):.2f}, out-degree {mean(c['outdeg'] for c in cs):.2f}, "
            f"spectral radius {mean(c['rho'] for c in cs):.2f}, backward edges {mean(c['backward'] for c in cs):.1f}/seed   -> {ok(st >= 6)}",
            f"autonomy  scaffold>=full after withdrawal {au}/{n} (C_env {mean(by[('scaffold', s, e)]['c_env'] for s in seeds):.1f} lent motifs)   -> {ok(au >= 6)}",
            f"regen     regen>=full-0.1 on k17-24 {rg}/{n}   -> {ok(rg >= 6)}",
            f"slope     full<cold {sl}/{n} (performance index)",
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
