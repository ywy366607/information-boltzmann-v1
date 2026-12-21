"""Host only. Expires 2027-01-05. Run as a module. Keep registries out of S1."""
import argparse
import json
from pathlib import Path
from itertools import product
from time import process_time_ns

from scripts.exam.families import apply_relation, read_registry, file_sha256, RelationError, NO_REPLY
from .s1 import Inquiry, key

PUBLIC = Path("scripts/exam/public_families.json")
WIDTHS = (4, 5, 6)
PROBES = tuple(s[:n] for n in WIDTHS for s in ("dbfeca", "1dbfec", "d1bfec"))
# Pre-register the same positional projection class independently of the registry.
POOL = {f"R{i:02d}": pair for i, pair in enumerate(
    product(range(-3, 3), (-1, 1), (1, 2)), 1)}


def gather(x, pair):
    a, b, *swap = pair
    if swap:
        chars = list(x)
        chars[0], chars[swap[0]] = chars[swap[0]], chars[0]
        x = "".join(chars)
    return "".join(x[(a+i*b) % len(x)] for i in range(len(x)))


def effect(spec):
    def answer(x):
        try:
            return apply_relation(spec, x)
        except RelationError:
            return NO_REPLY
    return tuple(map(answer, PROBES))


def exclusions(targets, pool=POOL):
    """Every full-arm word is affine mod n. Even a different learned pair per
    width is allowed here, a conservative superset of all learned words.
    """
    rejected = set()
    for name, d in pool.items():
        direct = tuple(gather(x, d) for x in PROBES)
        if direct in targets:
            rejected.add(name)
        for other, e in pool.items():
            if tuple(gather(x, e) for x in direct) in targets:
                rejected.update((name, other))
        for order in (True, False):
            possible = set(targets)
            for n in WIDTHS:
                xs = [x for x in PROBES if len(x) == n]
                outputs = {tuple(gather(gather(x, d), (a, b)) if order else
                                 gather(gather(x, (a, b)), d) for x in xs)
                           for a in range(n) for b in range(n)}
                possible = {t for t in possible if tuple(y for x, y in zip(PROBES, t)
                                                        if len(x) == n) in outputs}
            if possible:
                rejected.add(name)
    return sorted(rejected)


def reversible_audit():
    """Public feasibility check, independent of the economic evaluation."""
    from math import gcd
    units = {n: [b for b in range(n) if gcd(n, b) == 1] for n in WIDTHS}
    targets = set(map(effect, read_registry(PUBLIC).values()))
    assert tuple(x[::-1] for x in PROBES) in targets
    # d(i)=a+bi. d(l(i))=-1-i for l(i)=(-1-a-i)/b.
    checks = 0
    for n in WIDTHS:
        for a, b in product(range(n), units[n]):
            inv = pow(b, -1, n)
            l = ((-1-a)*inv, -inv)
            assert all(gather(gather(x, (a,b)), l) == x[::-1] for x in PROBES if len(x) == n)
            checks += 1
    pool = POOL
    assert all(len(set(gather(x,r))) == len(x) for x in PROBES for r in pool.values())
    rejected = exclusions(targets, pool)
    return dict(units=units, affine_reverse_witnesses=checks, reversible_affine_survivors=0,
                positional_candidates=len(pool), positional_rejected=len(rejected),
                positional_survivors=len(pool)-len(rejected), host_only=False)


def width_audit(chosen, targets):
    """Diagnostic only. No reselection after observing width-specific aliases."""
    report = {}
    for n in WIDTHS:
        select = lambda ys: tuple(y for x,y in zip(PROBES,ys) if len(x) == n)
        goals = {select(t) for t in targets}
        singles = {i: tuple(gather(x,POOL[i]) for x in select(PROBES)) for i in chosen}
        pairs = [(i,j) for i,v in singles.items() for j in chosen
                 if tuple(gather(x,POOL[j]) for x in v) in goals]
        report[str(n)] = dict(distinct=len(set(singles.values())),
                              singles=[i for i,v in singles.items() if v in goals],
                              pairs=[list(p) for p in pairs])
    return report


def prepare():
    start = process_time_ns()
    targets = set(map(effect, read_registry(PUBLIC).values()))
    rejected = exclusions(targets)
    q = Inquiry()
    try:
        def profile(pair):
            examples = [[x, gather(x, pair)] for x in ("abcdefgh", "ijklmnopq")]
            q._import_prior(examples)
            name = q.donors[-1]
            before = q.s.work["steps"]
            if q._effects(name, PROBES) != tuple(gather(x, pair) for x in PROBES):
                raise ValueError("Life probe disagreement")
            return examples, q.s.work["steps"] - before, q._bytes(name)

        # Generic unit-cost reference slot, never a future episode or answer.
        _, steps, size = profile((0, 1))
        ranks = []
        for name, pair in POOL.items():
            if name not in rejected:
                examples, cost, length = profile(pair)
                ranks.append((abs(cost-steps), abs(length-size), name, examples))
        chosen = sorted(ranks)[:10]
        slots = [r[-1] for r in chosen]
        ids = [r[2] for r in chosen]
        widths = width_audit(ids, targets)
        blocks = {w: [[ids.index(i) for i in row] for row in
                      [[j] for j in data["singles"]] + data["pairs"]] for w,data in widths.items()}
        pack = dict(depth=2, slots=slots, blocks=blocks, sha256=key("", [2, slots, blocks]))
        report = dict(registry=file_sha256(PUBLIC), probes=PROBES, rejected=rejected,
                      excluded_count=len(rejected), candidates=len(POOL), package=pack["sha256"],
                      reference_steps=steps, reference_bytes=size, slot_gaps=[
                          dict(id=name, steps=t, closure_bytes=b) for t,b,name,_ in chosen],
                      widths=widths,
                      host_life_steps=q.s.work["steps"], host_cpu_ns=process_time_ns()-start)
        return pack, report
    finally:
        q.s.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=Path, required=True)
    args = parser.parse_args()
    try:
        registry = read_registry(args.check)
        if len(registry) != 10:
            raise ValueError
        ids = exclusions(set(map(effect, registry.values())))
    except Exception:
        raise SystemExit("INVALID") from None
    print(" ".join(ids) or "PASS")
