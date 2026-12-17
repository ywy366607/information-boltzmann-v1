"""Exact residual programs for the existing certified Jet consumer.

An entry (i,j,k,u,v) -> c denotes c*a**i*b**j*n**k*Da**u*Db**v.
The derivatives act on the argument, NOT on the coefficient to their left.
n is a shared parameter multiplicity, never a count of independent evidence.
No source text, callbacks or new derivative templates are deserialized.
"""
from collections import defaultdict
from math import ceil

from .future_use import NativeAction, NativeCut, solve_renewal_cut
from ..v_gob.requirements import Stock
from .metered_material import certify_symbolic_identity
from .unified_material import Organization, digest, pack

ID = {(0, 0, 0, 0, 0): 1}
ABI = 'logit-product-v1'
ROLE = 'change_method'


def encode(op):
    return [[*key, value] for key, value in sorted(op.items()) if value]


def bind(op, n):
    out = defaultdict(int)
    for (i, j, k, u, v), value in op.items():
        out[i, j, 0, u, v] += value * n**k
    return {key: value for key, value in out.items() if value}


def lift(argument, direction, coefficient, n, meter):
    """Compose (D + n*c) with an arbitrary residual function, by Leibniz.

    n=None leaves a free input. Both the value and the action on an unknown
    downstream argument are generated. A closed polynomial is the special
    case without derivative instructions.
    """
    meter.spend(1 + len(argument), 'derive_terms')
    out = defaultdict(int)
    for key, value in argument.items():
        # Transport the derivative to the argument.
        tail = list(key)
        tail[3 + direction] += 1
        out[tuple(tail)] += value
        # Differentiate the coefficient in the logit coordinate.
        rise = list(key)
        rise[direction] += 1
        out[key] += key[direction] * value
        out[tuple(rise)] -= key[direction] * value
        for slot, c in enumerate(coefficient):
            if c:
                shifted = list(key)
                if slot:
                    shifted[slot - 1] += 1
                if n is None:
                    shifted[2] += 1
                out[tuple(shifted)] += c * value * (1 if n is None else n)
    return {key: value for key, value in out.items() if value}


def apply(op, argument, meter, substitution=None):
    """Op(argument), including when the argument is itself an open method."""
    result = defaultdict(int)
    jets = {(0, 0): argument}
    for (i, j, k, u, v), c in sorted(op.items()):
        for x in range(u + 1):
            for y in range(v + 1):
                if (x, y) not in jets:
                    prev = jets[x, y-1] if y else jets[x-1, y]
                    d = int(y > 0)
                    jets[x, y] = (lift(prev, d, (), 0, meter) if substitution is None
                                  else apply(substitution[d], prev, meter))
        meter.spend(len(jets[u, v]), 'substitute')
        for (p, q, r, l, m), w in jets[u, v].items():
            result[i+p, j+q, k+r, l, m] += c*w
    return {key: value for key, value in result.items() if value}


def reopen(program, rules, fixed, meter):
    """Transport an already compiled method, without replaying its syntax.

    Conjugating by a product of (n-fixed) factors maps D to D+(n-fixed)c
    and fixes coefficient multiplication. Realization uses only polynomial
    operations, including at zeros. Never invert a matrix or a gate.
    """
    substitution = {}
    for d in {d for key in program for d in range(2) if key[d+3]}:
        free = lift(ID, d, rules[d], None, meter)
        # Subtract fixed*c, retaining exactly one copy of D.
        for key, value in lift(ID, d, rules[d], fixed, meter).items():
            if not any(key[3:]):
                free[key] = free.get(key, 0) - value
        substitution[d] = free
    return apply(program, ID, meter, substitution)


def compile_word(word, rules, n, meter, argument=None):
    op = ID if argument is None else argument
    for d in word:
        op = lift(op, d, rules[d], n, meter)
    return op


def recover_generator(op, word, meter):
    """Reconstruct the *operator that built this operator* from its symbol.

    For commuting certified log derivatives the coefficient one order
    below the leading term in direction d is count(d) times the multiplier
    for that direction. No derivative order template or replay is needed.
    """
    counts = (word.count(0), word.count(1))
    meter.spend(len(op), 'recover_builder')
    if op.get((0, 0, 0, *counts)) != 1:
        raise ValueError('missing principal symbol')
    result = {}
    for d, count in enumerate(counts):
        if not count:
            continue
        target = list(counts)
        target[d] -= 1
        unit = (1, 0) if d == 0 else (0, 1)
        builder = {(0, 0, 0, *unit): 1}
        for (i, j, k, u, v), c in op.items():
            if (u, v) == tuple(target):
                if c % count:
                    raise ValueError('nonintegral symbol')
                builder[i, j, k, 0, 0] = c // count
        result[str(d)] = encode(builder)
    return result


def projected_rule(op, word, size, rule):
    """Lower a generated operator back into the ordinary Jet.

    In (D + n*c)^r the coefficient of D^(r-1) is r*n*c. All
    differentiations of a coefficient have lower order. Verify the whole
    polynomial before exporting its per-factor action, without division at
    gate singularities. Mixed words can still be used as higher methods.
    """
    if len(set(word)) != 1:
        return None
    d = word[0]
    target = [0, 0]
    target[d] = len(word) - 1
    row = {(i, j): v for (i, j, k, u, w), v in op.items() if [u,w] == target}
    scale = size * len(word)
    basis = ((0, 0), (1, 0), (0, 1))
    expected = {p: c*scale for p,c in zip(basis, rule, strict=True) if c}
    if row != expected:
        raise ValueError('unproved lowering')
    return [row.get(p, 0)//scale for p in basis]


def packet_binding(body, size, rules):
    """Read an optional, already paid lowering. Strictly local to one packet."""
    methods = body.material.rows('continuation', key='change:0')
    if not methods or 0 not in rules:
        return None
    obj, = methods
    roots = body.continuations('relation_rule')
    if (obj.model != ABI or len(roots) != 1 or
            not obj.matches(ABI, dict(role=ROLE, seed=digest(roots[0].content()))) or
            obj.payload['n'] not in (None, size) or
            obj.payload['lowered'] != list(rules[0])):
        return None
    return obj


def choose_binding(meter, detail, old, size, mode):
    """Quote a second use on the TWO observed spans, not an oracle horizon.

    Cost proxy in metered work units. Duplicate formation costs the work
    already observed on the previous successful prefix. Opening a binder
    is quoted at one work unit per previous normal-form term.
    This empirical bid is separate from the charge for actual execution.
    """
    prior = old.payload
    if mode == 'fixed':
        return size
    replay_units = prior['formation']
    meter.spend(1, 'compare')
    # A guarded program can be used on the current span. It would need a
    # fresh prefix at the previous span. The open program covers both.
    from fractions import Fraction
    quotes = {'ground': Fraction(replay_units, 2), 'abstract': len(prior['op'])}
    menu = tuple(NativeAction(name, utility=-cost) for name, cost in quotes.items())
    outcome = solve_renewal_cut(NativeCut(menu, Stock(), Stock()), meter=meter)
    detail.update(binding=outcome['action'], bids={k: str(v) for k,v in quotes.items()})
    return None if outcome['action'] == 'abstract' else size


def derive(body, root, ticket, version, block, word, size, meter, detail, mode, capacity):
    """A grounded use can leave an open compiler. A later failed guard
    generalizes the *compiler's binding* by replay with a formal input.
    No generalization on agreement of numerical outputs alone.
    """
    meter.spend(2, 'bind')
    rules = body.certified_rules()[block]
    for d in set(word):
        meter.spend(2, 'certify')
        if d not in rules or not certify_symbolic_identity(block, d, rules[d]):
            detail['reject'] = 'unproved direction'
            return None
    seed = digest(root.content())
    key = f'change:{block}'
    domain = {'role': {'eq': ROLE}, 'seed': {'eq': seed}}
    old = body.material.rows('continuation', key=key)
    parent = old[0] if old else None
    n = size
    inherited = {}
    start = 0
    if parent:
        meter.spend(1 + ceil(len(parent.content())/256), 'read_method')
        if parent.model != ABI or parent.domain != domain:
            detail['expired'] = True
        elif parent.last >= version:
            detail['reject'] = 'nonfresh'
            return None
        else:
            p = parent.payload
            prefix = p['word']
            if word[:len(prefix)] == prefix:
                # The previous prefix is a function, not a table of its values.
                # Withholding preserves all input receipts and read charges.
                if p['n'] is None or p['n'] == size:
                    n = p['n']
                    if mode != 'cut':
                        inherited = {tuple(row[:-1]): row[-1] for row in p['op']}
                        start = len(prefix)
                        detail['consume'] = digest(parent.content())
                else:
                    detail['refuted_binding'] = p['n']
                    n = choose_binding(meter, detail, parent, size, mode)
                    if n is None:
                        detail['revision_of'] = digest(parent.content())
                        if mode != 'cut':
                            inherited = reopen({tuple(r[:-1]): r[-1] for r in p['op']},
                                               rules, p['n'], meter)
                            meter.spend(len(inherited), 'old_domain')
                            if encode(bind(inherited, p['n'])) != p['op']:
                                raise ValueError('lost old domain')
                            start = len(prefix)
                            detail['transported'] = start
    before = meter.spent
    # The method cut preserves the product, withholding only its builder.
    # Its validity is tied to the same root, binder and consumed prefix.
    builders = (parent.payload['builders'] if start and 'consume' in detail else {})
    result = inherited or ID
    for d in word[start:]:
        # Lower each acquired rule to a function on arbitrary methods; the
        # same substitution executes a learned function or builds a new one.
        if str(d) in builders and mode != 'cut_builder':
            meter.spend(1, 'invoke_builder')
            outer = {tuple(r[:-1]): r[-1] for r in builders[str(d)]}
            detail['builder_from'] = detail['consume']
        else:
            outer = lift(ID, d, rules[d], n, meter)
        result = apply(outer, result, meter)
    formation = meter.spent - before + (parent.payload['formation'] if start else 0)
    meter.spend(len(result), 'instantiate')
    actual = bind(result, size)
    # Apply to constant 1. Keep all higher terms in the method for the next
    # caller, including calls with nonconstant functional arguments.
    value = {k: c for k, c in actual.items() if k[3:] == (0, 0)}
    detail.update(span=size, free=n is None, prefix=start, built=len(word)-start,
                  output=digest(pack(encode(actual))))
    if mode != 'cold' and (start != len(word) or 'transported' in detail):
        meter.spend(len(actual), 'lower')
        lowered = projected_rule(actual, word, size, rules[word[0]])
        builders = recover_generator(result, word, meter)
        payload = dict(builders=builders, role=ROLE, word=word, n=n, op=encode(result), formation=formation,
                       lowered=lowered,
                       parent=detail.get('consume') or detail.get('revision_of'))
        obj = Organization('continuation', key, ABI, domain, 0, 0, payload, ticket, version)
        meter.spend(1 + ceil(len(obj.content())/256), 'emit_method')
        if body.material.replace_group('continuation', (), (obj,), capacity):
            detail['publish'] = digest(obj.content())
    return dict(op=actual, value=value)
