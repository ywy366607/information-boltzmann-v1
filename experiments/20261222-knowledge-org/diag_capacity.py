"""Diagnostic (not a verdict) for program world v4: capacity vs retention policy vs counterfactual parts.

GPT round-5 suggestion (12-23): before designing v5, separate (a) the library budget being too small for
what the world needs held at once, (b) the release policy being poor, and (c) whether missing parts cause
the cost, by intervention rather than by after-the-fact grouping. Runs on the already-seen seeds 0-7;
the v5 confirmatory run will use unseen seeds 8-15.

Arms (eta 0.1, v4 body otherwise):
  v4        budget 12, release the cheapest to regenerate (as frozen in v4)
  lru12     budget 12, release least recently used
  belady12  budget 12, release the entry whose next use as a whole-family part lies furthest in the
            future (Belady's MIN; knows the future, diagnostic only)
  unlimited no budget
Need: for each family k, how many earlier families will still be used as whole parts later (the
number a perfect policy must hold to lose nothing).
Counterfactual: in the v4 life, before each family that uses whole earlier families, search cost on
the same examples with the library as it is, with every needed part restored, and with every needed
part removed.

Usage: python diag_capacity.py OUT_TXT   (expires with the experiment directory, 2027-01-31)
"""
import copy
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import program_world as P

CTX = {}
_orig_release = P.release


def release(body, k, rng):
    if body.arm['rel'] != 'belady':
        return _orig_release(body, k, rng)
    cands = [e for e in body.ent.values() if e['kind'] != 'prim']
    over = len(cands) - P.LIB_BUDGET
    if over <= 0:
        return 0
    slots, targets = CTX['slots'], CTX['targets']

    def next_use(e):
        for k2 in range(k + 1, P.F):
            for kind, j in slots[k2]:
                if kind == 'w' and targets[j] == e['table']:
                    return k2
        return 10 ** 6
    cands.sort(key=lambda e: -next_use(e))
    body.remove([e['id'] for e in cands[:over]])
    return over


P.release = release
P.ARMS['v4'] = dict(lib=1, index=1, prior=1, rel='regen')
P.ARMS['lru12'] = dict(lib=1, index=1, prior=1, rel='window')
P.ARMS['belady12'] = dict(lib=1, index=1, prior=1, rel='belady')
P.ARMS['unlimited'] = dict(lib=1, index=1, prior=1, rel='none')


def run_arm(arm, seed):
    w = P.make_world(seed)
    CTX['slots'], CTX['targets'] = w[1], w[2]
    r = P.life(arm, seed, eta=0.1)
    return arm, seed, [math.log10(max(1, x['nodes'])) for x in r['rows']], sum(x['learned'] for x in r['rows']), \
        max(x['lib'] for x in r['rows'])


def need(seed):
    P.ETA = 0.1
    seqs, slots, targets, probes, mtabs, cstar = P.make_world(seed)
    out = []
    for k in range(P.F):
        future = {j for k2 in range(k, P.F) for kind, j in slots[k2] if kind == 'w' and j < k}
        out.append(len(future))
    return out


def counterfactual(seed, cap=300_000):
    P.ETA = 0.1
    seqs, slots, targets, probes, mtabs, cstar = P.make_world(seed)
    body = P.Body(P.ARMS['v4'])
    rows = []
    for k in range(P.F):
        rng = random.Random(seed * 1000 + k)
        parts = sorted({j for kind, j in slots[k] if kind == 'w'})
        if parts:
            pool = [x for x in range(P.M) if x not in set(probes[k]) and x not in P.Q]
            r2 = random.Random(seed * 77 + k)
            xs = list(P.Q) + r2.sample(pool, 4)
            ys = [targets[k][x] for x in xs]
            held = {e['table']: e['id'] for e in body.ent.values()}
            missing = [j for j in parts if targets[j] not in held]
            as_is = P.find(body, xs, ys, cap)
            b2 = copy.deepcopy(body)
            for j in missing:
                b2.add('family', targets[j], seqs[j], k, fam=j)
            restored = P.find(b2, xs, ys, cap)
            present_ids = frozenset(held[targets[j]] for j in parts if targets[j] in held)
            removed = P.find(body, xs, ys, cap, exclude=present_ids)
            rows.append(dict(k=k, n_parts=len(parts), missing=len(missing),
                             as_is=(as_is[0] is not None, as_is[1]),
                             restored=(restored[0] is not None, restored[1]),
                             removed=(removed[0] is not None, removed[1])))
        prog, tab, nodes, contacts = P.learn(body, targets[k], probes[k], rng, P.CAP)
        if prog is not None:
            for i in prog:
                body.ent[i]['uses'] += 1
                body.ent[i]['last'] = k
            seq = [p for i in prog for p in body.ent[i]['seq']]
            if tab not in {e['table'] for e in body.ent.values()}:
                body.add('family', tab, seq, k, fam=k)
        P.release(body, k, rng)
    return seed, rows


def _job(a):
    if a[0] == 'need':
        return ('need', a[1], need(a[1]))
    if a[0] == 'cf':
        return ('cf',) + counterfactual(a[1])
    return ('arm',) + run_arm(a[0], a[1])


def main(out):
    seeds = range(8)
    jobs = [(a, s) for a in ('v4', 'lru12', 'belady12', 'unlimited') for s in seeds]
    jobs += [('need', s) for s in seeds] + [('cf', s) for s in seeds]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_job, jobs))
    L = []
    needs = [r[2] for r in res if r[0] == 'need']
    L.append('earlier families still to be used whole (a perfect policy must hold them), mean over seeds, k=1..24:')
    L.append('  ' + ' '.join(f'{sum(n[k] for n in needs) / len(needs):4.1f}' for k in range(P.F)))
    L.append(f'  max over seeds and k: {max(max(n) for n in needs)}; seeds whose need exceeds 12 at some k: '
             f'{sum(max(n) > 12 for n in needs)}/8')
    L.append('')
    L.append('arm         mean log10 C_k, k=1..24                                                                   learned  max lib')
    for a in ('v4', 'lru12', 'belady12', 'unlimited'):
        rs = [r for r in res if r[0] == 'arm' and r[1] == a]
        m = [sum(r[3][k] for r in rs) / len(rs) for k in range(P.F)]
        L.append(f'{a:<11} ' + ' '.join(f'{x:3.1f}' for x in m) + f'   {sum(r[4] for r in rs):3d}/192  {max(r[5] for r in rs)}')
    L.append('')
    cf = [row for r in res if r[0] == 'cf' for row in r[2]]
    L.append('counterfactual on the v4 life (same checkpoint, same examples, cap 3e5 nodes):')
    for label, sel in (('all parts held', [c for c in cf if c['missing'] == 0]),
                       ('some part missing', [c for c in cf if c['missing'] > 0])):
        if not sel:
            continue
        for cond in ('as_is', 'restored', 'removed'):
            ok = sum(c[cond][0] for c in sel)
            lc = sum(math.log10(max(1, c[cond][1])) for c in sel) / len(sel)
            L.append(f'  {label:<18} n={len(sel):3d}  {cond:<9} found {ok:3d}  mean log10 nodes {lc:4.2f}')
    txt = '\n'.join(L)
    print(txt)
    open(out, 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
