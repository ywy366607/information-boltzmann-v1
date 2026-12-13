"""Residual public programs for the existing Direct policy on anonymous receipts.

A procedure has ordered questions about its *arguments*, with one continuation
per witnessed answer. No old handle, simulated product or world code is a live
argument. A missing branch re-enters the original solver at the current cut.
"""
from collections import Counter
from dataclasses import dataclass, field

from .action_domains import Direct, Queries


class Unformed(Exception):
    """A legitimate miss with the option to search switched off."""


@dataclass
class Branch:
    ask: tuple | None = None
    edges: dict = field(default_factory=dict)
    result: tuple | None = None
    at: int = -1
    use: tuple = ()


def follow(node, read):
    while node is not None and node.ask is not None:
        node = node.edges.get(read(node.ask))
    return node


def grow(node, trace, result, t, use):
    # A trace is recorded only after the entire local solve succeeds.
    for ask, answer in trace.items():
        if node.ask is None:
            assert node.result is None
            node.ask = ask
        assert node.ask == ask, (node.ask, ask)
        node = node.edges.setdefault(answer, Branch())
    assert node.ask is node.result is None
    node.result, node.at, node.use = result, t, use


def bind(term, slots):
    if isinstance(term, tuple):
        return tuple(bind(x, slots) for x in term)
    return slots[term]


class Capture(Queries):
    """An entry can be residualized if every read is constant on the whole cell.

    Inside a split the original support algebra remains in charge. The leaves
    of each split separately still use compiled downstream procedures.
    """
    def __init__(self, q, live):
        self.__dict__.update(vars(q))
        self.names = {h: s for s, h in live.items()}
        self.trace = {}

    def answers(self, expr):
        answers = super().answers(expr)
        if len(answers) > 1:
            self.trace = None
        elif self.trace is not None:
            self.trace[bind(expr, self.names)] = next(iter(answers))
        return answers


class Reads:
    """Adapt the old keep solver to local slot variables, logging negative reads too."""
    def __init__(self, read):
        self.read = read
        self.trace = {}

    def __getitem__(self, pair):
        if pair not in self.trace:
            self.trace[pair] = self.read(pair)
        return self.trace[pair]

    def __contains__(self, pair):
        return self[pair] is not None


class Residual(Direct):
    def __init__(self, *args, mode='woven'):
        super().__init__(*args)
        if mode not in ('woven', 'separate', 'erase', 'tick', 'exact', 'teacher', 'frozen'):
            raise ValueError(mode)
        self.mode = mode
        self.starts, self.tails, self.code = {}, {}, {}
        self.stats = Counter()
        self.records = []
        self.t = -1
        self.last_reopen = -1
        self.sealed = mode == 'frozen'
        self.plain = False

    def freeze(self):
        # Pure data only. Environment, experience, active objects and solver
        # are deliberately NOT part of a saved method.
        return self.starts, self.tails, self.code

    def contract(self):
        c = self.p.C
        return (self.p.gate, self.p.link, self.p.grant, self.p.capacity, self.p.grow,
                c.RES, c.LIMIT, c.PLAN, c.BONUS, c.RENT, c.CAP, tuple(self.uses.tasks))

    def share(self, contract, data):
        if self.contract() != contract or self.mode not in ('teacher', 'frozen'):
            raise ValueError('methods require the same execution contract')
        self.starts, self.tails, self.code = data

    def allowed(self):
        if self.sealed:
            raise Unformed('the selected branch needs a new derivation')

    def commands(self, mask, cash, g, cue, make):
        if self.mode == 'exact':
            return self.exact(mask, cash, g, cue, make)
        # d <= y <= x. Losing an unused right cannot make a previously
        # unaffordable earlier route eligible. All earlier routes cost at
        # most this one, so after success the cash ceiling drops out.
        limit = self.p.C.LIMIT - make
        key = g, cue
        for rights, funds, steps, need, minimum, fee, ops in self.code.get(key, ()):
            if mask & ~rights or limit > steps:
                continue
            if ops and (mask & need != need or limit < len(ops)):
                continue
            if not ops and cash > funds:
                continue
            self.stats['interval_extra'] += mask != rights or limit != steps
            if cash < minimum:
                return 0, ()
            return fee, ops
        self.allowed()
        fee, ops = self.uses.answer(mask, cash, g, cue, make)
        required = {a[0] for op in ops if (a := self.p.asset(op)) is not None}
        need = sum(1 << s for s in required)
        self.code.setdefault(key, []).append((mask, cash, limit, need,
                                             self.p.C.RES+fee, fee, ops))
        self.stats['commands_formed'] += 1
        return fee, ops

    def exact(self, mask, cash, g, cue, make):
        # Uses sorts by fee and uses Step.pull inclusive of the reserve.
        # The first working path stays first for *any* larger balance. A
        # failed search only excludes smaller or equal budgets.
        key = mask, g, cue, make
        if key in self.code:
            cutoff, fee, ops = self.code[key]
            if ops:
                return (fee, ops) if cash >= fee+self.p.C.RES else (0, ())
            if cash <= cutoff:
                return 0, ()
        self.allowed()
        self.stats['commands_formed'] += 1
        fee, ops = self.uses.answer(mask, cash, g, cue, make)
        self.code[key] = cash, fee, ops
        return fee, ops

    def entrance(self, g, cue, cash):
        # The task affects the choice through success and price for each
        # possible post-action inventory. Keep real instructions separate.
        mask = sum(1 << s for s in self.live)
        def outcome(m, k):
            fee, ops = self.commands(m, cash-k*self.p.gate, g, cue, k)
            return bool(ops), fee
        possibilities = ()
        if len(self.live) >= 2 and cash >= self.p.C.RES+self.p.gate:
            possibilities = tuple(outcome(m, 1) for m in sorted({mask | 1<<s for s in range(3)}))
        return tuple(self.live), cash, outcome(mask, 0), possibilities

    def plan(self, q, g, cue, cash):
        try:
            return self.enter(q, g, cue, cash)
        except Unformed:
            if self.mode != 'frozen':
                raise
            self.stats['fallback_entry'] += 1
            self.plain = True
            try:
                return super().plan(q, g, cue, cash)
            finally:
                self.plain = False

    def enter(self, q, g, cue, cash):
        self.phase = 'preview'
        key = self.entrance(g, cue, cash)
        root = self.starts.get(key)

        def observe(term):
            answers = q.answers(bind(term, self.live))
            return next(iter(answers)) if len(answers) == 1 else 'split'

        found = follow(root, observe)
        if found is not None:
            template, shared, split = found.result
            act = bind(template, self.live) if template is not None else None
            self.stats['entry_hit'] += 1
            self.stats['entry_survived'] += 0 <= found.at < self.last_reopen < self.t
            self.stats['foreign_entry'] += found.at < 0
            self.stats['entry_changed_task'] += found.use[:2] != (g, cue)
            self.stats['entry_changed_instances'] += found.use[2] != tuple(self.live.values())
            self.stats['entry_issue'] += act is not None
            self.record.update(entry=found.at, changed_task=found.use[:2] != (g, cue))
            return act, shared, split
        self.allowed()
        self.stats['entry_solve'] += 1
        self.stats['entry_other_branch'] += root is not None
        old = self.stats['prior_tail']
        capture = Capture(q, self.live)
        decision = super().plan(capture, g, cue, cash)
        if capture.trace is not None:
            act, shared, split = decision
            template = bind(act, capture.names) if act is not None else None
            grow(self.starts.setdefault(key, Branch()), capture.trace, (template, shared, split),
                 self.stamp, (g, cue, () if self.mode == 'teacher' else tuple(self.live.values())))
            self.stats['entry_formed'] += 1
            self.stats['entry_from_old_tail'] += self.stats['prior_tail'] > old
            self.record['composed'] = self.stats['prior_tail'] > old
        return decision

    def retain(self, q, g, cue, cash, made):
        self.phase = 'settle'
        try:
            return super().retain(q, g, cue, cash, made)
        except Unformed:
            if self.mode != 'frozen':
                raise
            # Resume *here*. Ending up in a new branch never repeats the issue.
            self.stats['fallback_tail'] += 1
            self.record['post_misses'] += 1
            self.plain = True
            try:
                return super().retain(q, g, cue, cash, made)
            finally:
                self.plain = False

    def value(self, items, cash, make, g, cue, table, offers=None):
        if self.plain:
            return super().value(items, cash, make, g, cue, table, offers)
        mask = sum(1 << s for s in items)
        fee, ops = self.commands(mask, cash, g, cue, make)
        left = cash - fee + self.p.C.BONUS * bool(ops)
        # The valid keep choices and each next balance depend on this
        # remainder, not the identity of the task or how we got here.
        key = (mask, left)
        if self.mode == 'separate':
            key += (g, cue, self.phase, make)
        context = self.phase, g, cue, make
        def read(pair):
            i, j = pair
            return table[items[i], items[j]]
        root = self.tails.get(key)
        found = follow(root, read)
        cost = fee + make*self.p.gate
        if found is None:
            self.allowed()
            # Solve at this boundary only. Restoring slots as local variable
            # names preserves the original table even for hypothetical terms.
            audit = Reads(read)
            choices = {}
            self.stats['tail_started'] += 1
            result = super().value({i: i for i in items}, cash, make, g, cue, audit, choices)
            assert result[1] == ops
            value = tuple((k, v[1], v[2], v[3]+cost) for k, v in choices.items())
            grow(self.tails.setdefault(key, Branch()), audit.trace, value, self.stamp, context)
            self.stats['tail_formed'] += 1
            self.stats['tail_new_branch'] += root is not None
            if self.phase == 'settle':
                self.record['post_misses'] += 1
            if offers is not None:
                offers.update(choices)
            return result

        self.stats['tail_hit'] += 1
        if found.at < self.t:
            self.stats['prior_tail'] += 1
            self.stats['prior_changed_task'] += found.use[1:3] != (g, cue)
        if self.phase == 'settle':
            self.record['post_hits'] += 1
            self.record['old_hits'] += found.at < self.t
            self.record['pre_reopen'] += 0 <= found.at < self.last_reopen < self.t
            self.record['foreign_post'] += found.at < 0
            self.record['from_preview'] += found.use[0] == 'preview'
        best = None
        for keep, valid, later, neg_rent in found.result:
            score = int(bool(ops)), valid, later, neg_rent-cost
            if offers is not None:
                offers[keep] = score
            if best is None or score > best[0]:
                best = score, ops, keep
        return best

    def select(self, t, g, cue, cash, held):
        self.t = t
        self.stamp = -1 if self.mode == 'teacher' else t
        if (self.mode == 'erase' and t == 24) or self.mode == 'tick':
            self.starts, self.tails, self.code = {}, {}, {}
        self.record = dict(t=t, entry=None, post_hits=0, old_hits=0, post_misses=0,
                           from_preview=0, composed=False, pre_reopen=0, foreign_post=0)
        before = self.stats['commands_formed']
        opened = self.relations.reopens
        result = super().select(t, g, cue, cash, held)
        r = self.record
        assert r['post_hits']+r['post_misses'] > 0
        r['reopen'] = self.relations.reopens > opened
        if r['reopen']:
            self.last_reopen = t
        r['closed'] = (r['entry'] is not None and not r['post_misses']
                       and self.stats['commands_formed'] == before)
        self.records.append(r)
        self.stats['closed'] += r['closed']
        self.stats['closed_issue'] += r['closed'] and bool(self.log[-1]['parents'])
        self.stats['closed_answer'] += r['closed'] and bool(result[0])
        self.stats['preview_into_actual'] += r['from_preview'] > 0
        self.stats['previous_into_actual'] += r['old_hits'] > 0
        self.stats['paid_into_actual'] += r['from_preview'] > 0 and bool(self.log[-1]['parents'])
        self.stats['paid_post_without_solve'] += bool(self.log[-1]['parents']) and not r['post_misses']
        self.stats['paid_closed_answer'] += r['closed'] and bool(self.log[-1]['parents']) and bool(result[0])
        self.stats['closed_change_reopen'] += r['closed'] and r['reopen']
        self.stats['reopen_without_entry'] += r['reopen'] and r['entry'] is not None
        self.stats['post_without_solve'] += not r['post_misses']
        self.stats['unaided_post_issue'] += (bool(self.log[-1]['parents']) and
            not r['post_misses'] and r['old_hits'] == r['post_hits'] and bool(result[0]))
        self.stats['survived_into_actual'] += bool(r['pre_reopen'])
        self.stats['reopen_post_rebuilt'] += r['reopen'] and bool(r['post_misses'])
        self.stats['changed_task_issue'] += (r['closed'] and bool(self.log[-1]['parents'])
                                              and r.get('changed_task', False))
        self.stats['other_entry_post'] += (r['entry'] is not None and r['entry'] < 0 and
            not r['post_misses'] and r['foreign_post'] == r['post_hits'])
        if r['closed'] and r['entry'] >= 0:
            self.stats['built_then_called'] += self.records[r['entry']]['composed']
        self.stats['prior_to_new_task'] += (r['closed'] and r.get('changed_task', False)
                                            and bool(result[0]))
        return result
