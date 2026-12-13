"""Executable witnesses for GeneratedContinuation. Rights are versioned by caller."""
from dataclasses import dataclass
from functools import reduce
from typing import Callable

from .requirements import Need, Phase, Stock, free, need, one


@dataclass(frozen=True)
class Step:
    name: str
    uses: int
    phase: Phase
    makes: int
    emit: Callable

    def pull(self, tail: Stock) -> Stock:
        return Stock(self.uses | (tail.tools & ~self.makes),
                     max(self.phase.guard, self.phase.debit + tail.cash))


def replies(branches: list[tuple[Step, Need]]) -> Need:
    """One preselected action, public reply chooses the continuation."""
    if not branches or len({(p.uses, p.phase) for p, _ in branches}) != 1:
        raise ValueError('one live action required')
    return reduce(Need.both, (need(p.pull(d) for d in tail.minima) for p, tail in branches))


@dataclass(frozen=True)
class Plan:
    entry: Stock
    steps: tuple[Step, ...] = ()

    def run(self, stock, values):
        if not stock.covers(self.entry):
            raise ValueError('unfunded plan')
        trace = []
        for p in self.steps:
            stock = Stock(stock.tools | p.makes, stock.cash - p.phase.debit)
            values[p.makes] = p.emit(*(values[k] for k in sorted(values) if k & p.uses))
            trace.append((p.name, stock.cash))
        return values, trace


def derive(goal: Stock, rules: list[Step]):
    """Only pull through a missing output. Keep witnesses, including cold starts.

    Regress the *whole* tail at once: a shared product need only be made once.
    A shortest monotone plan never needs to make the same right twice.
    """
    todo = [Plan(goal)]
    seen = {}
    while todo:
        plan = todo.pop()
        d = plan.entry
        if d in seen and len(seen[d].steps) <= len(plan.steps):
            continue
        seen[d] = plan
        for p in rules:
            if p.makes & d.tools and not any(q.makes == p.makes for q in plan.steps):
                todo.append(Plan(p.pull(d), (p,) + plan.steps))
    return [seen[d] for d in need(seen).minima]


def choose(plans, stock):
    return min((p for p in plans if stock.covers(p.entry)),
               key=lambda p: (p.entry.cash, len(p.steps)), default=None)


@dataclass(frozen=True)
class Organization:
    plans: tuple[Plan, ...]
    valid: Callable
    reserve: Need = free

    def admit(self, public, stock):
        if not self.valid(public):
            return 'outside', None
        plan = choose(self.plans,stock) if self.reserve.holds(stock) else None
        return ('ready',plan) if plan is not None else ('unfunded',None)


def requirement(plans, granted=0):
    return need(p.entry for p in plans).given(one(granted))


def first_use(events, origin, reads):
    """Topologically ordered data flow, distinct immutable names for old versions."""
    reached = {origin}
    for name, inputs in events:
        if reached.intersection(inputs):
            reached.add(name)
            if name in reads:
                return name
    return None
