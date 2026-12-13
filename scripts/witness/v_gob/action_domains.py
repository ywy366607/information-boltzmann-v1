"""Evaluate public acts on local supports. Never pick or rebuild a hidden model.

Terms are event handles or ordered applications of terms. A branch is a set
of histories in Claude's diagram. Its scope is local to ONE action or read.
"""
from collections import Counter, defaultdict
from itertools import permutations

from .common_objects import Selector, seeds
from .local_relations import LocalRelations
from .purpose import Purpose


class Divide(Exception):
    """The requested public observation is not constant on the current support."""


class Queries:
    def __init__(self, relations):
        self.relations = relations
        self.d = relations.diagram
        self.root = relations.root
        self.terms = {}
        self.slots = {}

    def term(self, expr):
        if expr not in self.terms:
            self.terms[expr] = (self.relations.values(expr) if isinstance(expr, int)
                                else self.relations.outputs(*(self.term(x) for x in expr)))
        return self.terms[expr]

    def answers(self, expr):
        if expr not in self.slots:
            join = self.d.combine
            row = {}
            unknown = self.root
            for z, support in self.term(expr).items():
                row[z % 3] = join(row.get(z % 3, 0), support, '|')
                unknown = join(unknown, support, '-')
            if unknown:
                row[None] = unknown
            self.slots[expr] = row
        return self.slots[expr]

    def counts(self, action):
        if action is None:
            return {None: self.d.count[self.root]}
        return {s: self.d.count[m] for s, m in self.answers(action).items()}

    def parts(self, price):
        todo = [self.root]
        while todo:
            support = todo.pop()
            try:
                score = price(Read(self, support))
            except Divide as branch:
                todo.extend(branch.args)
            else:
                yield score, support

    def decide(self, scores, probe):
        # Higher is exactly the union of all strictly better score supports.
        # Insert a tied level together, so equal alternatives never veto each other.
        levels = defaultdict(list)
        for action, row in scores.items():
            for score, scope in row.items():
                levels[score].append((action, scope))
        join = self.d.combine
        higher, veto = 0, {}
        for score in sorted(levels, reverse=True):
            for action, scope in levels[score]:
                if action not in veto and join(scope, higher, '&'):
                    veto[action] = True
            for _, scope in levels[score]:
                higher = join(higher, scope, '|')
        shared = len(veto) < len(scores)

        def rank(action):
            worst = min(scores[action])
            split = 0
            if probe and not shared and action is not None:
                counts = self.counts(action)
                counts.pop(None, None)
                split = sum(counts.values()) - max(counts.values(), default=0)
            return worst[:2], split, worst[2:]

        act = max((a for a in scores if not shared or a not in veto), key=rank)
        return act, shared, rank(act)[1]


class Read:
    """Lookup interface for the unchanged Purpose.value, with no table of rules."""
    def __init__(self, queries, scope):
        self.q, self.scope = queries, scope
        self.assume = None

    def __getitem__(self, pair):
        if self.assume:
            # On a hypothetical *unknown* reply, only its parents gain a rule.
            # None in the inventory denotes this fresh, otherwise opaque result.
            if self.assume[0] == pair:
                return self.assume[1]
            if None in pair:
                return None
        rows = self.q.answers(pair)
        if len(rows) == 1:
            return next(iter(rows))
        parts = {s: m for s, r in rows.items()
                 if (m := self.q.d.combine(r, self.scope, '&'))}
        if len(parts) > 1:
            raise Divide(*parts.values())
        return next(iter(parts))

    def __contains__(self, pair):
        return self[pair] is not None


def merge_score(diagram, row, v, scope):
    row[v] = diagram.combine(row.get(v, 0), scope, '|')


class Direct(Purpose):
    def __init__(self, uses, initial, losses, issue):
        super().__init__(uses, initial, losses, issue, 'lookup')
        self.live = {s: -i-1 for i, s in enumerate(initial)}
        self.relations = LocalRelations(initial)
        self.work = []

    def price(self, action, query, g, cue, cash):
        if action is None:
            return tuple(3*x for x in self.value(self.live, cash, 0, g, cue, query)[0])
        known = query[action]
        scores = []
        for slot in range(3) if known is None else (known,):
            after = dict(self.live)
            after[slot] = action if known is not None else None
            if known is None:
                query.assume = action, slot
            scores.append(self.value(after, cash-self.p.gate, 1, g, cue, query)[0])
        return tuple(sum(v)*(3//len(scores)) for v in zip(*scores))

    def plan(self, q, g, cue, cash):
        actions = [None]
        if cash >= self.p.C.RES+self.p.gate:
            actions.extend(permutations(self.live.values(), 2))
        scores, leaves = {}, []
        for action in actions:
            row, n = {}, 0
            for v, scope in q.parts(lambda r: self.price(action, r, g, cue, cash)):
                merge_score(q.d, row, v, scope)
                n += 1
            scores[action] = row
            leaves.append(n)
        self.work.append((len(actions), sum(leaves), max(leaves), sum(map(len, scores.values()))))
        return q.decide(scores, True)

    def retain(self, q, g, cue, cash, made):
        def price(r):
            choices = {}
            _, ops, _ = self.value(self.live, cash, made, g, cue, r, choices)
            return choices, ops
        scores = {}
        for (choices, ops), scope in q.parts(price):
            for keep, score in choices.items():
                merge_score(q.d, scores.setdefault(keep, {}), score, scope)
        # answer() depends on the public inventory and budget only.
        keep, shared, _ = q.decide(scores, False)
        return keep, shared, ops

    def select(self, t, g, cue, cash, held):
        self.live.pop(self.losses.get(t), None)
        q = Queries(self.relations)
        parents, shared, split = self.plan(q, g, cue, cash)
        counts = q.counts(parents)
        receipt, self.build_fee = None, 0
        if parents is not None:
            self.build_fee = self.p.gate
            receipt = self.issue(t, parents)
            self.relations.observe(t, receipt, parents)
            self.live[receipt] = t
            q = Queries(self.relations)
        keep, shared_keep, ops = self.retain(q, g, cue, cash-self.build_fee, int(bool(parents)))
        self.active = {s: Selector(seeds()[s].table, h) for s, h in self.live.items()}
        self.live = {s: self.live[s] for s in keep}
        self.log.append(dict(t=t, before=sum(counts.values()), after=self.relations.width,
                             shared=shared, shared_keep=shared_keep, split=split,
                             parents=parents, receipt=receipt, keep=keep, writes=[],
                             counts=Counter(counts)))
        return ops, ()
