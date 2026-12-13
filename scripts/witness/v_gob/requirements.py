"""Finite minimal requirements, with two distinct forms of composition.

Each pair is (optional reusable means as a bit mask, free spendable units).
A member describes a sufficient provision, not an instruction to spend it.
The empty family is impossible, including (0,0) makes it unconditional.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from functools import lru_cache
from typing import Iterable


@dataclass(frozen=True, order=True)
class Stock:
    tools: int = 0
    cash: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.tools, self.cash)):
            raise ValueError("nonnegative integer stock required")

    def covers(self, demand: Stock) -> bool:
        return self.tools & demand.tools == demand.tools and self.cash >= demand.cash

    def gap(self, held: Stock) -> Stock:
        return Stock(self.tools & ~held.tools, max(0, self.cash - held.cash))

    def pool(self, other: Stock) -> Stock:
        return Stock(self.tools | other.tools, self.cash + other.cash)

    def both_tests(self, other: Stock) -> Stock:
        # Both qualifications must hold. Only one alternative will execute.
        return Stock(self.tools | other.tools, max(self.cash, other.cash))


@dataclass(frozen=True)
class Need:
    """An upward closed predicate. Construct via need(), one(), never, free."""
    minima: tuple[Stock, ...]

    def holds(self, stock: Stock) -> bool:
        return any(stock.covers(t) for t in self.minima)

    def either(self, other: Need) -> Need:
        return need((*self.minima, *other.minima))

    def both(self, other: Need) -> Need:
        return need(a.both_tests(b) for a, b in product(self.minima, other.minima))

    def together(self, other: Need) -> Need:
        """Resources can be apportioned to both demands, no sequential refunds."""
        return need(a.pool(b) for a, b in product(self.minima, other.minima))

    def given(self, premise: Need) -> Need:
        """Least conditions on top of ANY public stock meeting premise.

        (premise * supplement) implies self iff supplement implies the result.
        This result itself supports all the same operations.
        """
        out = free
        for held in premise.minima:
            out = out.both(need(goal.gap(held) for goal in self.minima))
        return out

    def implies(self, other: Need) -> bool:
        return all(other.holds(x) for x in self.minima)

    def blockers(self) -> Need:
        """Minimal destructive cuts of reusable means only (no money)."""
        if any(x.cash for x in self.minima):
            raise ValueError("fix the budget before computing cuts")
        cuts = free
        for x in self.minima:
            cuts = cuts.both(need(Stock(1 << i) for i in range(x.tools.bit_length())
                                  if x.tools & (1 << i)))
        return cuts

    def at_budget(self, cash: int) -> Need:
        return self.given(one(0, cash)).only_tools()

    def only_tools(self) -> Need:
        return need(x for x in self.minima if not x.cash)


def need(items: Iterable[Stock]) -> Need:
    return _reduce(tuple(sorted(set(items))))


@lru_cache(maxsize=4096)
def _reduce(items: tuple[Stock, ...]) -> Need:
    minima = []
    for x in items:  # a weaker demand has a smaller mask or same mask and lower price
        if not any(x.covers(y) for y in minima):
            minima.append(x)
    return Need(tuple(minima))


def one(mask: int = 0, cash: int = 0) -> Need:
    return need([Stock(mask, cash)])


free = one()
never = need([])


def from_options(values: Iterable[bool]) -> Need:
    """Close a menu of exact interventions under the freedom to abstain."""
    return need(Stock(mask) for mask, works in enumerate(values) if works)


def compile_predicate(rows: int, n: int) -> Need:
    """Compile monotone permission truth sets, rejecting forced-action tables."""
    out = from_options(bool(rows & (1 << i)) for i in range(1 << n))
    if sum(1 << i for i in range(1 << n) if out.holds(Stock(i))) != rows:
        raise ValueError("a permission cannot disable an old option")
    return out


@dataclass(frozen=True)
class Phase:
    """Pre-action cash test plus maximal debit, without later refunds."""
    guard: int
    debit: int

    def before(self, tail: Need) -> Need:
        return one(0, self.guard).both(one(0, self.debit).together(tail))

    def then(self, later: Phase) -> Phase:
        return Phase(max(self.guard, self.debit+later.guard), self.debit+later.debit)


def sequence(phases: Iterable[Phase]) -> Phase:
    result = Phase(0, 0)
    for p in phases:
        result = result.then(p)
    return result

