"""Discover what a witnessed continuation depends on, by intervening on its reads.

The intervention port is a total map term -> public slot or unknown. It has
no issue operation. This is a statement about program dependence, including
inputs that no one particular world need realize. Only runs through the usual
issue/observe path make claims about the public world.
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from types import SimpleNamespace

from .action_domains import Direct
from .purpose import Purpose
from .residual import Branch, Reads, bind, follow


ANSWERS = (None, 0, 1, 2)


class Need(Exception):
    pass


def intervene(evaluate, stats, phase):
    """Branch at the next actual read. Repeated reads use the same intervention.

    Fold identical continuations at the return, including branches on which a
    previously requested read is now unnecessary. Only a single call's local
    suffix table is materialized. No Cartesian product over all actions.
    """
    facts, intern = {}, {}

    def ask(term):
        if term not in facts:
            raise Need(term)
        return facts[term]

    def visit():
        try:
            answer = evaluate(ask)
        except Need as request:
            term = request.args[0]
        else:
            stats[phase + '_evaluations'] += 1
            return intern.setdefault((None, answer), Branch(result=answer))
        edges = {}
        for value in ANSWERS:
            facts[term] = value
            edges[value] = visit()
        del facts[term]
        ids = tuple(map(id, edges.values()))
        if len(set(ids)) == 1:
            return edges[None]
        key = term, ids
        return intern.setdefault(key, Branch(ask=term, edges=edges))

    return visit()


def regions(tree, path=()):
    """Disjoint rectangles. Outcomes leading to one child stay together."""
    if tree.ask is None:
        yield tree.result, dict(path)
        return
    groups = {}
    for v, child in tree.edges.items():
        groups.setdefault(id(child), (child, set()))[1].add(v)
    for child, values in groups.values():
        yield from regions(child, path + ((tree.ask, frozenset(values)),))


def traces(tree, path=()):
    if tree.ask is None:
        yield tree.result, dict(path)
        return
    for answer, child in tree.edges.items():
        yield from traces(child, path + ((tree.ask, answer),))


def intersect(left, right):
    result = left.copy()
    for k, values in right.items():
        shared = result.get(k, values) & values
        if not shared:
            return None
        result[k] = shared
    return result


def defeats(scores, action, meet=intersect, stable=True):
    # Python's stable max is part of the old public policy. A tie with an
    # earlier competitor is a loss. Compare on one consistent intervention.
    earlier = True
    for other, rows in scores.items():
        if action == other:
            earlier = False
            continue
        for v, left in scores[action]:
            for w, right in rows:
                if w > v or (stable and earlier and w == v):
                    cell = meet(left, right)
                    if cell is not None:
                        yield cell


def least(clashes, *, meter=None):
    """Minimum transversal of observed counterexamples, with reproducible ties."""
    @lru_cache(None)
    def solve(rest):
        if meter is not None:
            meter.spend(1 + (len(rest[0]) if rest else 0), 'condition_cover')
        if not rest:
            return ()
        return min((tuple(sorted((i, *solve(tuple(r for r in rest if i not in r)))))
                    for i in rest[0]), key=lambda x: (len(x), x))
    return solve(tuple(sorted(clashes, key=lambda s: (len(s), s))))


def discover(trace, bad, verify):
    """Propose the cheapest surviving equality guard and try to falsify it.

    The separator sees forbidden regions. The learner sees one concrete reply
    per failed proposal. Its one-read ablation keeps only singleton witnesses.
    """
    keys = tuple(trace)
    trials = {}
    for cell in bad:
        diff = tuple(i for i, k in enumerate(keys)
                     if k in cell and trace[k] not in cell[k])
        if not diff:
            raise ValueError("original recording fails under a compatible completion")
        trials.setdefault(diff, cell)
    order = sorted(trials, key=lambda x: (len(x), x))
    rejected = []
    while True:
        guard = least(rejected)
        change = next((d for d in order if set(guard).isdisjoint(d)), None)
        if change is None:
            break
        # Run the old effect again, outside the classifier, on a concrete
        # joint edit. Preserve every unchanged read, including unknowns.
        edited = trace.copy()
        for q, values in trials[change].items():
            if q not in trace or trace[q] not in values:
                edited[q] = next(v for v in ANSWERS if v in values)
        if not verify(edited):
            raise AssertionError("failed to replay the counterexample")
        rejected.append(tuple(i for i, k in enumerate(keys) if edited[k] != trace[k]))
    single = tuple(d[0] for d in rejected if len(d) == 1)
    assert set(single).issubset(guard)
    # Leaving out any retained literal must expose a replayed counterexample.
    assert all(any(set(d).intersection(guard) == {i} for d in rejected) for i in guard)
    return tuple((keys[i], trace[keys[i]]) for i in guard), rejected


class Intervention:
    """Same fresh-result convention as Read. Unknown is not a wildcard."""
    def __init__(self, ask):
        self.ask, self.assume = ask, None

    def __getitem__(self, pair):
        if self.assume:
            if self.assume[0] == pair:
                return self.assume[1]
            if None in pair:
                return None
        return self.ask(pair)

    def __contains__(self, pair):
        return self[pair] is not None


class Effects:
    """Use the original price and retention functions as intervention sites."""
    def __init__(self, uses):
        self.p, self.uses = uses.p, uses
        self.neutral = SimpleNamespace(
            p=self.p, uses=SimpleNamespace(answer=lambda *_: (0, ()), future=uses.future))
        self.stats = Counter()
        self.tables = {}

    def original(self, key, ask):
        mask, left = key
        items = {i: i for i in range(3) if mask >> i & 1}
        offers = {}
        # The price was paid at the cut: carry only the remaining balance.
        Purpose.value(self.neutral, items, left, 0, None, None, Reads(ask), offers)
        return tuple((k, *v[1:]) for k, v in offers.items())

    def tail(self, key):
        if key not in self.tables:
            self.tables[key] = intervene(lambda ask: self.original(key, ask),
                                          self.stats, 'tail')
        return self.tables[key]

    def value(self, items, cash, make, g, cue, table):
        mask = sum(1 << s for s in items)
        fee, ops = self.uses.answer(mask, cash, g, cue, make)
        key = mask, cash-fee+self.p.C.BONUS*bool(ops)
        leaf = follow(self.tail(key), lambda pair: table[bind(pair, items)])
        best = max((int(bool(ops)), ok, later, neg-fee-make*self.p.gate)
                   for _, ok, later, neg in leaf.result)
        return best, ops, ()

    def contest(self, key, g, cue):
        slots, cash, _, possible = key
        self.live = {s: s for s in slots}
        acts = [None] + (list(permutations(slots, 2)) if possible else [])
        tables = {}
        for a in acts:
            def price(ask):
                return Direct.price(self, a, Intervention(ask), g, cue, cash)
            tables[a] = list(regions(intervene(price, self.stats, 'price')))
        return tables


def summarize(stats, tag, trace, guard, failed):
    stats[tag + '_sources'] += 1
    stats[tag + '_reads'] += len(trace)
    stats[tag + '_needed'] += len(guard)
    stats[tag + '_shortened'] += len(trace) > len(guard)
    stats[tag + '_constant'] += bool(trace) and not guard
    stats[tag + '_rejects'] += len(failed)
    stats[tag + '_joint'] += any(len(d) > 1 for d in failed)
    stats[tag + '_max_arity'] = max([stats[tag + '_max_arity'], *map(len, failed)])


def train(actor, library):
    """Only original formation-set method records and public contracts."""
    contract, (starts, tails, _) = library
    if contract != actor.contract():
        raise ValueError('incompatible methods')
    # The formation actor is private. Its price must bypass all residuals.
    actor.plain = True
    effects = Effects(actor.uses)
    stats = effects.stats
    rules, examples, controls = [{}, {}], {}, {}
    for phase, roots, output in zip(('tail', 'entry'), (tails, starts), rules):
        controls[phase] = []
        for key, root in roots.items():
            records = list(traces(root))
            if phase == 'tail':
                cells = list(regions(effects.tail(key)))
            else:
                slots, cash, _, _ = key
                actor.live = {i: i for i in slots}
                g, cue = first(root).use[:2]
                # All later programs with this key have the same public prices.
                assert actor.entrance(g, cue, cash) == key
                tables = effects.contest(key, g, cue)
            by_result, unique, unsound = {}, {}, {}
            for target, trace in records:
                if target not in by_result:
                    if phase == 'tail':
                        by_result[target] = [r for y, r in cells if y != target]
                    else:
                        assert target[1:] == (True, 0)
                        by_result[target] = list(defeats(tables, target[0]))
                example = []

                def refute(edited):
                    def ask(k):
                        return edited.get(k)
                    if phase == 'tail':
                        result = effects.original(key, ask)
                    else:
                        def price(a):
                            return Direct.price(actor, a, Intervention(ask), g, cue, cash)
                        result = max(tables, key=price), True, 0
                    if result != target:
                        example.append((tuple(edited.items()), result))
                    return result != target

                guard, failed = discover(trace, by_result[target], refute)
                summarize(stats, phase, trace, guard, failed)
                # Withhold counterexamples from two controls. Recheck against
                # the same separator, never use an uncertified rule to issue.
                positions = tuple(trace)
                passive = {tuple(i for i, k in enumerate(positions)
                                 if k in other and trace[k] != other[k])
                           for y, other in records if y != target}
                for control, coords in (('passive', least(passive)),
                                        ('single', tuple(d[0] for d in failed if len(d) == 1))):
                    weak = tuple((positions[i], trace[positions[i]]) for i in coords)
                    if any(all(q not in b or v in b[q] for q, v in weak)
                           for b in by_result[target]):
                        stats[phase + '_' + control + '_unsafe'] += 1
                        unsound.setdefault(control, {}).setdefault(weak, set()).add(target)
                if any(len(d) > 1 for d in failed) and phase not in examples:
                    i = next(i for i, d in enumerate(failed) if len(d) > 1)
                    examples[phase] = dict(key=key, origin=tuple(trace.items()), target=target,
                                           counterexample=example[i], differences=failed[i],
                                           guard=guard, failures=failed)
                grown = broaden(guard, by_result[target])
                # Store the original answer first for the equality-only control.
                box = tuple((q, (trace[q], *(v for v in vs if v != trace[q])))
                            for q, vs in grown)
                stats[phase + '_broader'] += box != tuple((q, (v,)) for q, v in guard)
                unique.setdefault(box, target)
                assert unique[box] == target
            if unsound:
                controls[phase].append((key, [(control, [(c, sorted(ys, key=repr))
                                                         for c, ys in rows.items()])
                                             for control, rows in unsound.items()]))
            output[key] = sorted(unique.items(), key=lambda pair: len(pair[0]))
            stats[phase + '_retained'] += len(unique)
            stats[phase + '_retained_reads'] += sum(map(len, unique))
    return (contract, tuple(rules[1].items()), tuple(rules[0].items())), stats, examples, controls


def first(node):
    while node.ask is not None:
        node = next(iter(node.edges.values()))
    return node


def broaden(guard, bad):
    """Grow a maximal box on the chosen support; other maximal boxes may exist."""
    box = {k: frozenset((a,)) for k, a in guard}
    for k in box:
        for v in ANSWERS:
            if v in box[k]:
                continue
            trial = {**box, k: box[k] | {v}}
            if all(intersect(trial, block) is None for block in bad):
                box = trial
    return tuple((k, tuple(v for v in ANSWERS if v in vals)) for k, vals in box.items())


def branches(rules, entry):
    """Return ordinary residual programs. No solver or counterexample log.

    Unknown (None) is an ordinary public answer. A split can only pass along
    a guard that doesn't need that term. A suffix split uses the old q.parts.
    """
    @lru_cache(None)
    def compile_at(rows):
        if not rows:
            return None
        for guard, target in rows:
            if not guard:
                if not all(y == target for _, y in rows):
                    raise ValueError('conflicting continuations')
                return Branch(result=target, use=(None, None, ()))
        counts = Counter(k for guard, _ in rows for k, _ in guard)
        key = max(counts, key=counts.get)
        edges = {}
        for v in ANSWERS + (('split',) if entry else ()):
            compatible = []
            for conditions, target in rows:
                g = dict(conditions)
                if key in g and v not in g.pop(key):
                    continue
                compatible.append((tuple(g.items()), target))
            child = compile_at(tuple(compatible))
            if child is not None:
                edges[v] = child
        return Branch(ask=key, edges=edges)
    return compile_at(tuple(rules))


def thaw(data, commands, exact=False):
    """The equality-only control reruns the same program with smaller boxes."""
    def compile_table(rows, entry):
        compiled = {}
        for key, rules in rows:
            usable = [(tuple((q, values[:1] if exact else values) for q, values in guard), y)
                      for guard, y in rules]
            compiled[key] = branches(usable, entry)
        return compiled
    contract, starts, tails = data
    return contract, (compile_table(starts, True), compile_table(tails, False), commands)

