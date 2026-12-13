"""Re-factor the original V21.27 recurrence by optional use of its own operations.

No new environment, reward, observation or policy heuristic. Cut the right
to use a way of forming an object. The object can still be read and retained.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import importlib
from itertools import product
import sys

from .recurrence import _solve
from .requirements import Stock, need, one, free, compile_predicate

LABELS = ("build3", "build7", "compile3", "compile7", "3to7", "7to3")
N = len(LABELS)
ALL = (1 << (1 << N)) - 1
MASKS = tuple(sum(1 << b for b in range(1 << N) if b & (1 << i)) for i in range(N))
MODULES = {"V21.0": "relation", "V21.3": "relation_growth", "V21.4": "measure",
           "V21.5": "value", "V21.8": "synthesis", "V21.27": "common"}


@contextmanager
def archive(module):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from shutil import copyfile
    with TemporaryDirectory() as tmp:
        paths = []
        for version, name in MODULES.items():
            orig = module(version)
            dst = Path(tmp)/"research"/orig.name
            dst.mkdir(parents=True)
            copyfile(orig/(name+".py"), dst/(name+".py"))
            paths.append(dst)
        copyfile(orig/"recovery_common.py", dst/"recovery_common.py")
        with isolated(paths) as mod:
            yield mod


@contextmanager
def isolated(paths):
    before = sys.path[:]
    ids = set(MODULES.values()) | {"recovery_common"}
    held = {k: sys.modules.pop(k) for k in ids if k in sys.modules}
    try:
        sys.path[:0] = [str(p) for p in paths]
        yield importlib.import_module("recovery_common")
    finally:
        sys.path[:] = before
        for k in ids:
            sys.modules.pop(k, None)
        sys.modules.update(held)


def names(mask):
    return [k for i, k in enumerate(LABELS) if mask & (1 << i)]


def describe(pred):
    return [dict(ways=names(s.tools), units=s.cash) for s in pred.minima]


def condition(org, a, fee):
    if a[0] == "build":
        return 1 << LABELS.index(f"build{a[1]}")
    if a[0] == "compile":
        return 1 << LABELS.index(f"{org}to{a[1]}" if fee == 1 else f"compile{a[1]}")
    return 0


@lru_cache(None)
def cell(mask):
    out = ALL
    for i in range(N):
        if mask & (1 << i):
            out &= MASKS[i]
    return out


def instantiate(C, grant, dwell):
    plans = [C.Planner("rich", arm, grant) for arm in ("joint", "joint_uncoupled")]
    p = plans[0]
    pools = ((), (3,), (7,), (3, 7))
    orgs = (0, 3, 7)

    @lru_cache(None)
    def ends(span, goal, wallet, pool, org, left):
        # Ordered execution includes build, read, drop, rent and full wallet.
        # Paths meeting at identical public end states are alternatives.
        out = {(r, a[1], a[2]): ALL for a,r,_,_,ok in p.finishes(span,goal,wallet,pool,org) if ok}
        for a, ss, rr, pp, oo, fee in set(
                v for m in plans for v in m.options(span, goal, wallet, pool, org, left)):
            if pp not in pools or oo not in orgs:
                continue
            test = cell(condition(org, a, fee))
            for end, allowed in ends(ss, goal, rr, pp, oo, left-1).items():
                out[end] = out.get(end, 0) | (test & allowed)
        return out

    vertices = list(product(range(1, C.CAP+1), pools, orgs, range(dwell+1), (-1,3,7)))
    ix = {x:i for i,x in enumerate(vertices)}
    edges = []
    target = set()
    for i,(r,pool,org,c,g) in enumerate(vertices):
        if g == -1:
            if pool and org:
                target.add(i)
            edges.append([(ALL, (i+1, i+2))])
            continue
        wallet = p.opening(r) - C.PLAN
        row = []
        if wallet >= C.RES:
            for (rr,pp,oo), avail in sorted(ends(1,g,wallet,pool,org,C.LIMIT).items()):
                dest = (ix[rr,pp,oo,max(0,c-1),-1],)
                if not c:
                    dest += (ix[rr,(),0,dwell,-1],)
                row.append((avail, dest))
        edges.append(row)
    return vertices, target, edges


def pre(row, domain):
    win = 0
    for allowed, destinations in row:
        if not destinations:
            continue
        for y in destinations:
            allowed &= domain[y]
        win |= allowed
        if win == ALL:
            break
    return win


def kernel(edges, target):
    """Same nested fixed point as V21.5, evaluated on permission predicates."""
    z = [ALL]*len(edges)
    while True:
        y = [z[i] & pre(row,z) if i in target else 0 for i,row in enumerate(edges)]
        while True:
            u = [y[i] | (z[i] & pre(row,y)) if y[i] != z[i] else y[i]
                 for i,row in enumerate(edges)]
            if y == u:
                break
            y = u
        if y == z:
            return z
        z = y


def fixed_policy_check(edges, target, cols, mask):
    actions = {i:{j:set(dest) for j,(avail,dest) in enumerate(row)
                  if avail & (1 << mask)} for i,row in enumerate(edges)}
    wins, ranks = _solve(actions, set(actions), target)
    assert wins == {i for i,v in enumerate(cols) if v & (1 << mask)}
    for x in wins:
        assert any(dest and dest <= wins and (x in target or all(ranks[t]<ranks[x] for t in dest))
                   for dest in actions[x].values())
    return len(wins)


def frontier(vertices, cols):
    # At fixed pool, org, cooldown and revealed goal, resource is opening carry.
    by_public = {}
    forms = {v:compile_predicate(v,N) for v in set(cols)}
    for v, val in zip(vertices, cols):
        by_public.setdefault(v[1:], []).extend(Stock(x.tools,v[0]) for x in forms[val].minima)
    out = {k:need(items) for k,items in by_public.items()}
    for v,val in zip(vertices,cols):
        assert out[v[1:]].at_budget(v[0]) == forms[val]
    return forms, out


def bitmap(mask):
    return 1 << mask


def policy(edges, target, mask):
    actions = {i:{j:set(dest) for j,(avail,dest) in enumerate(row)
                  if avail & bitmap(mask)} for i,row in enumerate(edges)}
    return _solve(actions, set(actions), target)


def repeat_audit(mod, grants, grants_dwell, edges, target, vertices, cols, original):
    """Independent rerun of the original solver, and fixed point by column."""
    from collections import Counter
    result = {}
    for mode,mask in (("joint",63),("joint_uncoupled",15)):
        row = mod.trial(grants, mode, grants_dwell)
        assert row in original
        assert row["boundary_recurrent"] == sum(bool(c & bitmap(mask)) for c in cols[::3])
        result[mode] = row["boundary_recurrent"]
    forms, req = frontier(vertices, cols)
    for f in forms.values():
        assert f.blockers().blockers() == f
    aggregate = Counter(cols[::3])
    wins = [fixed_policy_check(edges, target, cols, mask) for mask in range(1 << N)]
    result.update(dict(states=len(cols),checked=len(wins)*len(cols),winning_by_rights=wins,
                       boundary=[dict(count=count,requires=describe(forms[value]),
                                      destructive_cuts=describe(forms[value].blockers()))
                                 for value,count in sorted(aggregate.items())],
                       pre_reveal=[dict(pool=p,org=o,clock=c,requires=describe(cost))
                                   for (p,o,c,g),cost in req.items() if g==-1]))
    return result, req


def transition(vertices, target, edges, high_edges, cols, mask, cap, low, high, save=None):
    """Minimum rich prefix before arbitrary switching, with a single strategy.
    The same low-price path is feasible with extra balance, and has a
    successor with at least as much cash. Check this for EVERY ranked move.
    """
    import hashlib
    import json
    wins, ranks = policy(edges,target,mask)
    wins = {int(i) for i in wins}
    assert wins == {i for i,x in enumerate(cols) if x & bitmap(mask)}
    gap = len(vertices)//cap
    assert all(i+gap >= len(vertices) or (i+gap in wins and ranks[i+gap] <= rank)
               for i,rank in ranks.items())
    proof = {}
    for i in sorted(wins):
        r,p,o,c,g = vertices[i]
        gain = 0 if g==-1 else min(cap,r+high)-min(cap,r+low)
        for rights,dest in edges[i]:
            if not (rights & bitmap(mask)):
                continue
            if not all(j in wins and (i in target or ranks[j] < ranks[i]) for j in dest):
                continue
            more = tuple(j + gap*min(gain,cap-vertices[j][0]) for j in dest)
            assert any(s==more and cond & bitmap(mask) for cond,s in high_edges[i])
            assert all(j in wins and (i in target or ranks[j] < ranks[i]) for j in more)
            proof[i] = [0, dest, more]
            break
        assert i in proof
    layers = []
    stable = {i for i in wins if i%3==0}
    while True:
        layers.append(len(stable))
        add = {}
        for i in range(0,len(vertices),3):
            if i in stable:
                continue
            choose = []
            for j in (i+1,i+2):
                possible = next((s for c,s in high_edges[j]
                                 if c & bitmap(mask) and all(h in stable for h in s)),None)
                if not possible:
                    break
                choose.append(possible)
            if len(choose)==2:
                add[i] = [len(layers),*choose]
        if not add:
            break
        proof.update(add)
        stable.update(add)
    # Induction computes the upper bound by all high paths ending in the low
    # kernel. Above, the low ranks show that the upper bound is attainable.
    policy_blob = json.dumps(proof,sort_keys=True).encode()
    if save is not None:
        save[str(mask)] = proof
    return dict(available=names(mask),ranked_states=len(wins),boundaries=layers,
                policy_digest=hashlib.sha256(policy_blob).hexdigest(),
                last_entrances=[vertices[i] for i in sorted(stable)
                                if proof[i][0]==len(layers)-1][:6])


def run_graph(module, save=None):
    import json
    source = json.loads((module("V21.27")/"recovery.json").read_bytes())
    summaries, graphs = {}, {}
    with archive(module) as mod:
        for g,d in ((6,3),(8,3),(5,3),(8,0)):
            vertices,target,edges = instantiate(mod.C,g,d)
            cols = kernel(edges,target)
            info,req = repeat_audit(mod,g,d,edges,target,vertices,cols,source)
            summaries[f"{g}_{d}"] = info
            if d==3 and g>=6:
                graphs[g] = (vertices,target,edges,cols,req)
        v,t,e,z,f = graphs[6]
        w,t8,e8,z8,h = graphs[8]
        assert (v,t)==(w,t8)
        # Require qualification for all public pools, orgs and cooldowns at
        # maximum incoming stock. A single grant may have multiple realisers.
        def all_at_cap(front):
            sufficient = free
            for key, demand in front.items():
                if key[-1]==-1:
                    sufficient = sufficient.both(demand.at_budget(mod.C.CAP))
            return sufficient
        core = all_at_cap(f)
        rich = all_at_cap(h)
        (base,) = core.minima
        # Produce the second condition FROM the first at each public entrance.
        extra, witnesses = free, []
        anchored = [ALL if x & bitmap(base.tools) else 0 for x in z]
        for i in range(0,len(v),3):
            want = compile_predicate(z[i], N)
            if want.minima and not anchored[i]:
                supplement = want.given(core)
                # With one use-window, enter the durable core for EVERY outcome.
                first = compile_predicate(pre(e[i+1],anchored)&pre(e[i+2],anchored),N)
                assert first.given(core) == supplement
                # Stronger check: even if the right persists, all successful
                # continuations need it at this very first task (immediate entry
                # into any winning continuation, including ones retaining it).
                any_win = [ALL if x else 0 for x in z]
                start = compile_predicate(pre(e[i+1],any_win)&pre(e[i+2],any_win),N)
                must_now = start.given(core) == supplement
                extra = extra.both(supplement)
                witnesses.append(dict(vertex=v[i],extra=describe(supplement),
                                      same_first_task_necessity=must_now,
                                      threshold=describe(f[v[i][1:]])))
        # The result of one derivation is a premise of the next one.
        bring = rich.given(core)
        to_low = core.given(rich)
        robust = core.both(extra)
        nested = robust.given(rich)
        assert robust.given(to_low).given(rich) == robust.given(rich.together(to_low))
        assert robust.given(to_low).given(rich) == extra
        transitions = [transition(v,t,e,e8,z,m.tools,mod.C.CAP,6,8,save)
                       for m in sorted({*core.minima,*robust.minima,*rich.minima})]
    return dict(label_order=LABELS,original=summaries,rich=describe(rich),low=describe(core),
                from_low_to_rich=describe(bring),from_rich_to_low=describe(to_low),
                additional_at_boundary=describe(extra),all_recoverable=describe(robust),
                from_rich_to_all_recoverable=describe(nested),one_task=witnesses,
                transitions=transitions)

