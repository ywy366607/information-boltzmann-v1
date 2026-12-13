"""Finite public continuations on the existing paid file port.

A prior is over (source, next bytes at the public cursor), never the hidden
answer. One early contact, then a public reveal and one last 8-byte slot.
Credits are paired, clipped *after* summing over the entire declared use.
The box certificate protects the empirical decision, not its generalisation.
"""
from dataclasses import dataclass
from fractions import Fraction as F

from .generative_closure import eval_tree, pull_tree
from .metered_material import N_BLOCK


def distribution(rows):
    mass = {}
    for src, length, weight in rows:
        if (not isinstance(src, str) or not src or type(length) is not int
                or length not in (N_BLOCK, 2*N_BLOCK, 3*N_BLOCK)
                or type(weight) is not int or weight < 0):
            raise ValueError('expected (source, 8/16/24 bytes, nonnegative integer mass)')
        if weight:
            mass[src, length] = mass.get((src, length), 0) + weight
    if not mass:
        raise ValueError('empty future support')
    return [[s, n, w] for (s, n), w in sorted(mass.items())]


def remaining(goal, early, delivered):
    src, length = goal
    missing = max(0, length - (delivered if early == src else 0))
    return missing if missing <= N_BLOCK else None


@dataclass(frozen=True)
class Program:
    source: str
    width: int
    edit: bool
    need: int
    base: F
    effects: tuple

    def action(self):
        return (self.source, self.width, self.edit)

    def value(self, scores):
        return self.base + sum(c * scores.get(i, 0) for i, c in enumerate(self.effects))


def contact_fees(P, dimension, requested, seen, *, shadow=True):
    """Reservation and final debit of Paid.issue/commit on a serial prefix."""
    if not requested:
        return 0, 0
    fixed = P.BASE + P.TRACE*dimension + P.EVAL*int(shadow)
    hold = fixed + P.BYTE*requested + P.reserve(requested)*(1+dimension)
    debit = fixed + P.BYTE*seen + (2*seen+1)*P.WORK*(1+dimension)
    return hold, debit


def public_programs(P, rows, wide, dimension, editable, price, reward, floor):
    """Compute b(Lv) once per early request. Later actions depend only on public marks.

    Width 0 waits. The late slot completes a reachable goal if possible.
    A full slot is profitable even at the bottom of the signed loss box.
    Fees assume one serial ticket, a trace-bearing medium and no other writer.
    """
    total = sum(w for _, _, w in rows)
    def fees(requested, seen):
        return contact_fees(P, dimension, requested, seen)

    if reward <= 1 + fees(N_BLOCK, N_BLOCK)[1] * price:
        raise ValueError('completion must cover one late slot under every signed score')
    options = [('', 0)]
    for src in sorted({s for s, _, _ in rows}):
        span = max(n for s, n, _ in rows if s == src)
        options.extend((src, width) for width in range(N_BLOCK, span+1, N_BLOCK))
    programs = []
    for src, width in options:
        # Equal observations have one continuation, including the censored 1-block request.
        marks = {}
        for cap, p in ((1, 1-wide), (3, wide)):
            got = min(width, N_BLOCK*cap)
            if p:
                marks[got] = marks.get(got, F(0)) + p
        edges = []
        coverage = [F(0)] * len(rows)
        for got, prob in marks.items():
            guard, debit = fees(width, got)
            reveals = []
            for i, (s, n, w) in enumerate(rows):
                late = remaining((s, n), src, got)
                success = late is not None
                if success:
                    coverage[i] += prob * F(w, total)
                g, d = fees(late or 0, late or 0)
                reveals.append([i, F(w, total), reward*success - price*d, floor+g, d, None])
            edges.append([got, prob, -price*debit, floor+guard, debit, ['reveal', reveals]])
        tree = ['prepare', edges]
        base, need = eval_tree(tree), pull_tree(tree, floor)
        for edit in range(1 + int(editable)):
            programs.append(Program(src, width, bool(edit), need + P.EDIT*edit,
                                    base-price*P.EDIT*edit, tuple(p*edit for p in coverage)))
    return programs


def envelope(programs, known, unknown):
    """Exact worst regret of the midpoint winner under all pending *joint* scores.

    Each uncomputed empirical score is in [-1,1]. Maximise differences
    before taking absolute values: shared effects cancel exactly. Ties use
    the same menu order for every completion, including on box boundaries.
    """
    values = [p.value(known) for p in programs]
    i = max(range(len(values)), key=values.__getitem__)
    best = programs[i]
    regret, directions, common = F(0), {}, True
    for j, other in enumerate(programs):
        if i == j:
            continue
        radius = {k: abs(other.effects[k]-best.effects[k]) for k in unknown}
        upper = values[j] - values[i] + sum(radius.values())
        if upper > 0 or (upper == 0 and j < i):
            common = False
            regret = max(regret, upper)
            for k, scale in radius.items():
                if scale:
                    directions[k] = max(directions.get(k, 0), min(scale, upper))
    return best, common, regret, directions


def score_curve(parts, source, offset, n):
    """Differences keyed by public byte position, independent of packetisation."""
    selected = {}
    for s, first, values in parts:
        if s != source:
            continue
        for j, value in enumerate(values, first):
            if offset <= j < offset+n:
                if j in selected:
                    raise ValueError('duplicated exposure')
                selected[j] = value
    if len(selected) != n:
        raise ValueError('incomplete exposure')
    return [selected[j] for j in range(offset, offset+n)]


def signed_score(gain):
    return F(round(max(-1., min(1., float(gain))) * 10**9), 10**9)
