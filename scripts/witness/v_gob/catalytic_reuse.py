"""How many task-long uses of shared compilation are needed, ever?

Replay the archived V21.27 positive-support graphs. The only additional
contract is the option to choose the price menu for a whole task, with an
observable counter of remaining uses. No intervention changes the world.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import importlib
from itertools import product
from pathlib import Path

from .audit import archive_imports
from .recurrence import run_budget, _solve


def _forward_check(actions, target, safe, win, ranks):
    for x in win:
        if not any(dest and dest <= win and
                   (x in target or all(ranks[y] < ranks[x] for y in dest))
                   for dest in actions[x].values()):
            raise AssertionError(("missing persistent policy", x))


def _bridge(C, grant, vertices, plain, shared, old, live):
    """Can we enter the original recurrent region and release sharing forever?
    Count actual discounts inside a macro; retain the raw primitive witness.
    """
    p = C.Planner("rich", "joint", grant)
    q = C.Planner("rich", "joint_uncoupled", grant)

    @lru_cache(None)
    def paths(s, g, wallet, pool, org, slots):
        out = {(r, a[1], a[2]): (0, ((a, fee, r),))
               for a, r, _, fee, ok in p.finishes(s, g, wallet, pool, org) if ok}
        for a, ss, r, pp, oo, fee in p.options(s, g, wallet, pool, org, slots):
            if pp not in ((), (3,), (7,), (3, 7)) or oo not in (0, 3, 7):
                continue
            saving = int(a[0] == "compile" and fee < q.compile_fee(org, a[1]))
            for end, (count, suffix) in paths(ss, g, r, pp, oo, slots - 1).items():
                candidate = (saving + count, ((a, fee, r), *suffix))
                if end not in out or candidate < out[end]:
                    out[end] = candidate
        return out

    reach = set(old)
    policy = {}
    now = set(old)
    for i in live - old:
        if any(s and s <= old for s in [*plain[i].values(), *shared[i].values()]):
            now.add(i)
    for depth in range(1, len(live) + 1):
        add = {}
        for i in sorted(live - reach):
            x = vertices[i]
            for a, ys in sorted(plain[i].items()):
                if ys and ys <= reach:
                    add[i] = dict(step=depth, public=x, successors=sorted(ys),
                                  total_uses_here=0, action=a)
                    break
            if i in add or x[-1] == -1:
                continue
            r, pool, org, _, g = x
            for end, ys in sorted(shared[i].items()):
                if ys and ys <= old:
                    start = p.opening(r) - C.PLAN
                    count, path = paths(1, g, start, pool, org, C.LIMIT)[end]
                    if count != 1:
                        continue
                    # Check every hidden truth only after the one public path is fixed.
                    for truth in range(8):
                        mu = C.S.prior()
                        for action, fee, balance in path:
                            if action[0] == "read":
                                m = action[1]
                                mu = C.S.receipt(mu, m, C.S.parity(truth & m))
                        assert C.S.certificate(mu, lambda z: C.S.parity(z & g)) == C.S.parity(truth & g)
                    add[i] = dict(step=depth, public=x, successors=sorted(ys),
                                  total_uses_here=1, action=end, after_opening=start,
                                  primitives=path, verified_truths=8)
                    break
        if not add:
            break
        policy.update(add)
        reach.update(add)
    boundary = [x for x in sorted(live - old) if vertices[x][-1] == -1]
    first_task = [i for i in boundary if plain[i]["reveal"] <= now]
    return dict(extra_nodes=len(live - old), reached=len(reach - old),
                boundary_beyond_first_task=[i for i in boundary if i not in first_task],
                boundary_reached=sum(i in reach for i in boundary),
                maximum_steps=max((row["step"] for row in policy.values()), default=0),
                max_discounted_compiles_per_path=int(any(row["total_uses_here"] for row in policy.values())),
                policy=policy)

def _bounded(plain, shared, safe, target, recurrent, old, always, dwell, common, grant):
    """At each layer, spending one ticket must send EVERY successor to
    last layer's winning set. Model such a completed hand-off by success."""
    n = len(plain)
    menu = {i: ({(0, a): s for a, s in plain[i].items()}
                | {(1, a): s for a, s in shared[i].items()}) for i in range(n)}
    unrestricted, ranks, _ = recurrent(menu, safe, target)
    _forward_check(menu, target, safe, unrestricted, ranks)
    if not old <= unrestricted or not always <= unrestricted:
        raise AssertionError("optional menus lost a fixed policy")
    base, base_ranks = _solve(plain, safe, target)
    if base != old:
        raise AssertionError("lost the original base")
    _forward_check(plain, target, safe, base, base_ranks)

    # Also verify each hand-off using all counters unfolded as separate states.
    expanded = {i: {j: s for j, s in enumerate(plain[i].values())} for i in range(n)}
    goals = set(target)
    win = set(old)
    boundary = set(range(0, n, 3))  # order in recovery_common.trial
    ledger = [dict(uses=0, winning=len(old), boundary=len(old & boundary))]
    optimum = {i: 0 for i in win}
    for k in range(1, n + 2):
        layer = {i: dict(plain[i]) for i in range(n)}
        layer[n] = {"done": {n}}
        for i in range(n):
            if any(dest and dest <= win for dest in shared[i].values()):
                layer[i]["use"] = {n}
            shifted = [{k*n+j for j in s} for s in plain[i].values()]
            shifted.extend({(k-1)*n+j for j in s} for s in shared[i].values())
            expanded[k*n+i] = dict(enumerate(shifted))
        goals.update(k*n+i for i in target)
        current, _, _ = recurrent(layer, safe | {n}, target | {n})
        current.discard(n)
        lifted, _ = _solve(expanded, set(expanded), goals)
        if {i for i in range(n) if k*n+i in lifted} != current:
            raise AssertionError(("counter product disagrees", k))
        if not win <= current <= unrestricted:
            raise AssertionError("ticket nesting failed")
        for i in current - win:
            optimum[i] = k
        ledger.append(dict(uses=k, winning=len(current), boundary=len(current & boundary)))
        if current == win:
            break
        win = current
    else:
        raise AssertionError("finite chain should stabilize")

    vertices = list(product(range(1, 17), ((), (3,), (7,), (3, 7)), (0, 3, 7),
                            range(dwell + 1), (-1, 3, 7)))
    if len(vertices) != n or {i for i, (_, pool, org, _, g) in enumerate(vertices)
                              if g == -1 and pool and org} != target:
        raise AssertionError("archive order changed")
    bridge = _bridge(common, grant, vertices, plain, shared, old, unrestricted)
    policy = bridge["policy"]
    # Glue the bridge to the old ranked strategy without a free clock.
    # The active region itself tells whether the option can still be used.
    top = max(base_ranks.values(), default=0)
    ranks = {**base_ranks, **{i: top + row["step"] for i, row in policy.items()}}
    for i, row in policy.items():
        graph = shared if row["total_uses_here"] else plain
        succ = graph[i][row["action"]]
        assert succ and sorted(succ) == row["successors"]
        assert all(ranks[j] < ranks[i] for j in succ)
        if row["total_uses_here"]:
            assert succ <= old
    bridge["ranked_combined_states"] = len(ranks)
    bridge["base_max_rank"] = top
    return dict(
        bridge=bridge,
        boundary=len(boundary), always_coupled=len(always & boundary),
        optional=len(unrestricted & boundary), layers=ledger,
        same_unlimited_region_as_archive=unrestricted == always,
        lost_by_forcing_shared=len((old - always) & boundary),
        no_uniform_finite_bound=len((unrestricted - win) & boundary),
        extra_boundary=[dict(vertex=vertices[i], minimum_ticket_bound=optimum.get(i))
                        for i in sorted((unrestricted - old) & boundary)])


def run_tickets(root: Path):
    graphs = []
    solvers = []

    @contextmanager
    def capture(*paths):
        with archive_imports(*paths):
            # The reference is imported into a temporary isolated module set
            # by run_budget. Capture the very graphs that pass both solvers.
            reference = importlib.import_module("recovery_common")
            original = reference.recurrent
            solvers.append((original, reference.C))

            def record(actions, safe, target):
                win, rank, layers = original(actions, safe, target)
                graphs.append((actions, safe, target, win))
                return win, rank, layers

            reference.recurrent = record
            yield

    checks = run_budget(root, capture)
    pairs = {(row["grant"], row["dwell"], row["mode"]): graph
             for row, graph in zip(checks, graphs, strict=True)}
    results = []
    for g, d, mode in pairs:
        if mode != "joint":
            continue
        plain, safe, target, old = pairs[g, d, "joint_uncoupled"]
        shared, other_safe, other_target, always = pairs[g, d, mode]
        if safe != other_safe or target != other_target:
            raise AssertionError("different contracts")
        result = _bounded(plain, shared, safe, target, solvers[0][0], old, always, d, solvers[0][1], g)
        results.append(dict(grant=g, dwell=d, **result))
    return dict(scope="One ticket enables the shared menu for one entire task, not one compile. "
                      "Free observable counter. Worst-case public graph, not hardware or probability.",
                archived_graphs=len(checks), pairs=results)
