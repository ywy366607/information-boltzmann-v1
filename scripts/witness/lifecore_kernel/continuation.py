"""Carry all surviving programs up to the public choice.

A test returns a set of histories on which a continuation is admissible.
The caller supplies the algebra of the current support. No probabilities or
scores pass between different histories. Equality of handles is canonical
both for the reduced decision diagram and for the finite bit set.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction


def contract_expected(gain, posts, continuation):
    """One exact public Bellman edge, with a caller-supplied successor law."""
    return gain + sum((p * continuation(post) for p, post in posts if p != 0), Fraction(0))


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    program: object
    rejected: tuple   # (earlier program, nonempty set of objections)


def first_common(root, combine, candidates):
    """Choose once over the *whole* support. None can be a legal program."""
    if not root:
        raise ValueError('empty public support')
    rejected = []
    for program, valid in candidates:
        objection = combine(root, valid, '-')
        if not objection:
            return Verdict(True, program, tuple(rejected))
        rejected.append((program, objection))
    return Verdict(False, None, tuple(rejected))


def compare(root, combine, offers):
    """Transpose local price regions to common continuation domains.

    A revision that makes an earlier tied action lose on just ONE history
    can change the public choice. Discarding ties locally destroys that fact.
    """
    levels = defaultdict(list)
    for program, parts in offers.items():
        covered = 0
        for price, region in parts.items():
            if combine(covered, region, '&'):
                raise ValueError('conflicting prices for the same program')
            levels[price].append((program, region))
            covered = combine(covered, region, '|')
        if covered != root:
            raise ValueError('incomplete price domain')
    higher, valid = 0, dict.fromkeys(offers, 0)
    for price in sorted(levels, reverse=True):
        for program, region in levels[price]:
            won = combine(region, higher, '-')
            valid[program] = combine(valid[program], won, '|')
        for _, region in levels[price]:
            higher = combine(higher, region, '|')
    return first_common(root, combine, valid.items())


def specialize(q, slots, program, *, with_offers=False):
    """Apply anonymous conditional regions to this joint diagram, never marginals."""
    from ..v_gob.residual import bind

    join = q.d.combine
    offers, memo = {}, {}
    for action, branches in program.items():
        cells = {}
        for value, conditions in branches:
            support = q.root
            for term, values in conditions.items():
                key = term, values
                if key not in memo:
                    group = 0
                    for v, part in q.answers(bind(term, slots)).items():
                        if v in values:
                            group = join(group, part, '|')
                    memo[key] = group
                support = join(support, memo[key], '&')
                if not support:
                    break
            if support:
                cells[value] = join(cells.get(value, 0), support, '|')
        offers[action] = cells
    decision = compare(q.root, join, offers)
    return (decision, offers) if with_offers else decision

