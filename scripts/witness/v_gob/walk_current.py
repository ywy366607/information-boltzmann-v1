"""Exact transition statistics on an open walk, in spanning-tree coordinates.

Each distinct (source, public mark, destination) has a structural address.
Only chords need a variable multiplicity. Tree counts follow from the two
endpoints and flow balance, even while the walk is open.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Hashable


Vertex = Hashable
Edge = tuple[Vertex, Hashable, Vertex]


@dataclass
class WalkCurrent:
    origin: Vertex
    cursor: Vertex = field(init=False)
    tree: set[Edge] = field(default_factory=set, init=False)
    support: set[Edge] = field(default_factory=set, init=False)
    surplus: Counter[Edge] = field(default_factory=Counter, init=False)
    vertices: set[Vertex] = field(init=False)

    def __post_init__(self):
        self.cursor = self.origin
        self.vertices = {self.origin}

    def advance(self, mark: Hashable, destination: Vertex) -> None:
        """An edge seen once has an implicit count of one, including chords."""
        edge = (self.cursor, mark, destination)
        if edge not in self.support:
            self.support.add(edge)
            if destination not in self.vertices:
                self.vertices.add(destination)
                self.tree.add(edge)
        elif edge not in self.tree:
            self.surplus[edge] += 1
        self.cursor = destination

    def _rooted(self):
        adjacent = defaultdict(list)
        for edge in self.tree:
            x, _, y = edge
            adjacent[x].append((y, edge, 1))
            adjacent[y].append((x, edge, -1))
        order = [self.origin]
        parents = {}
        for u in order:
            for v, edge, sign in adjacent[u]:
                if v != self.origin and v not in parents:
                    order.append(v)
                    parents[v] = (u, edge, sign)
        if len(order) != len(self.vertices) or len(self.tree) != len(parents):
            raise ValueError("invalid spanning tree")
        return order, parents

    def counts(self) -> Counter[Edge]:
        """Solve the incidence equation by eliminating leaves. No history replay."""
        order, parents = self._rooted()
        mass = Counter(self.support)
        mass.update(self.surplus)
        residual = Counter({self.cursor: 1})
        residual[self.origin] -= 1
        for (x, _, y), count in mass.items():
            residual[x] += count
            residual[y] -= count
        for v in reversed(order[1:]):
            parent, edge, sign = parents[v]
            mass[edge] += sign * residual[v]
            if mass[edge] < 1:
                raise ValueError("corrupt support or endpoint")
            residual[parent] += residual[v]
        if residual[self.origin]:
            raise ValueError("unbalanced current")
        return mass

    def read(self, effect: Callable[[Edge], float]) -> float:
        """Dual read of a linear effect without materialising any tree count."""
        order, parents = self._rooted()
        potential = {self.origin: 0}
        for v in order[1:]:
            parent, edge, sign = parents[v]
            potential[v] = potential[parent] + sign * effect(edge)
        value = potential[self.cursor]
        for edge in self.support - self.tree:
            x, _, y = edge
            value += (1 + self.surplus[edge]) * (effect(edge) + potential[x] - potential[y])
        return value

    def rebase(self, priority: Callable[[Edge], object]) -> None:
        """Change only the representation. A deterministic priority needs no saved mask."""
        roots = {v: v for v in self.vertices}

        def find(v):
            while roots[v] != v:
                roots[v] = roots[roots[v]]
                v = roots[v]
            return v

        tree = set()
        for edge in sorted(self.support, key=priority):
            x, _, y = edge
            left, right = find(x), find(y)
            if left != right:
                roots[left] = right
                tree.add(edge)
        counts = self.counts()
        self.surplus = Counter({e: n - 1 for e, n in counts.items() if n > 1 and e not in tree})
        self.tree = tree
