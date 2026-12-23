"""Maximal RAF set as a readout of a learning life (experiment, expires 2027-01-31).

RAF (Hordijk & Steel 2004): a set of reactions R' is reflexively autocatalytic and food-generated if
every reaction in R' has all its reactants in the closure of the food set under R', and at least one
of its catalysts in that closure. The maximal RAF is the union of all RAFs; it is found by the
Hordijk-Steel fixpoint below.

Mapping used here. A molecule is a product of generation (a learned family, a routine, an utterance,
anything that can re-enter later generation, insight #108). A reaction is one generation: forming
product j from its reactants (the experience the world supplies, which is food, and any products it is
built from). A catalyst of reaction j is a product (or a set of products that must all be present,
AND-catalysis) whose presence makes forming j cheaper by at least a set margin, measured by
intervention (cut experiments), never by inspection. The food set is what the world supplies,
including scaffolds; a world-supplied catalyst is food, so the readout can be reported with and without
world support to see what she sustains on her own.

Readouts: size of the maximal RAF (how many of her products sit in a self-sustaining catalytic set),
and the catalytic out-degree (mean number of reactions each product catalyses), whose threshold is
measured in threshold() below.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Reaction:
    rid: str
    reactants: frozenset
    products: frozenset
    catalysts: tuple = ()          # tuple of frozensets; any one set fully present catalyses


def closure(food: set, reactions) -> set:
    cl, grew = set(food), True
    while grew:
        grew = False
        for r in reactions:
            if r.reactants <= cl and not r.products <= cl:
                cl |= r.products
                grew = True
    return cl


def max_raf(reactions, food) -> list:
    """Hordijk-Steel: repeatedly drop reactions whose reactants are not all generated or that have no
    catalyst set inside the closure. Returns the maximal RAF (possibly empty)."""
    R = list(reactions)
    while True:
        cl = closure(set(food), R)
        keep = [r for r in R if r.reactants <= cl and any(c <= cl for c in r.catalysts)]
        if len(keep) == len(R):
            return R
        R = keep


def learning_network(catalysis: dict, food_items=('experience',), world_catalysts=None) -> list:
    """One reaction per product j: experience -> j, catalysed by the measured catalyst sets of j.
    catalysis: {j: [frozenset of products that together make forming j cheaper]}.
    world_catalysts: {j: [frozenset of food items]} for scaffolds the world supplies."""
    out = []
    for j, cats in catalysis.items():
        # a product cannot catalyse its own formation (body review 12-22: self-loops made spurious RAFs)
        cs = tuple(frozenset(c) for c in cats if j not in c) + \
            tuple(frozenset(c) for c in (world_catalysts or {}).get(j, []))
        out.append(Reaction(f'form:{j}', frozenset(food_items), frozenset([j]), cs))
    return out


def outdegree(catalysis: dict) -> float:
    """Mean number of reactions each product catalyses (AND-sets count for each member)."""
    prods = set(catalysis)
    hits = {p: 0 for p in prods}
    for j, cats in catalysis.items():
        for p in set().union(*cats) if cats else set():
            if p in hits:
                hits[p] += 1
    return sum(hits.values()) / max(1, len(prods))


def threshold(ns=(12, 50, 200, 1000), fs=(.25, .5, .75, 1.0, 1.25, 1.5, 2.0, 3.0), trials=200, seed=0):
    """P(maximal RAF non-empty) and mean RAF share against catalytic out-degree f, for networks where
    every product is formed from food alone (learning from experience) and catalysis is random."""
    rng = random.Random(seed)
    rows = []
    for n in ns:
        for f in fs:
            nonempty, share = 0, 0.0
            for _ in range(trials if n <= 200 else trials // 4):
                cat = {j: [] for j in range(n)}
                p = f / (n - 1)
                for j in range(n):
                    cat[j] = [frozenset([i]) for i in range(n) if i != j and rng.random() < p]
                raf = max_raf(learning_network(cat), {'experience'})
                nonempty += bool(raf)
                share += len(raf) / n
            t = trials if n <= 200 else trials // 4
            rows.append((n, f, nonempty / t, share / t))
    return rows


if __name__ == '__main__':
    for n, f, pe, sh in threshold():
        print(f'n={n:<5} f={f:<5} P(RAF)={pe:.2f} share={sh:.2f}', flush=True)
