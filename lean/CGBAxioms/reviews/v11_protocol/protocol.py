"""Budgeted observation-table identification of deterministic Mealy protocols.

The learner is passed only safe symbols and a callable opening a fresh
sandbox session. All target models and labels belong to the benchmark.
"""
from dataclasses import dataclass
from collections import deque
from itertools import product
from collections.abc import Callable

Word = tuple[str, ...]

class BudgetExhausted(Exception):
    pass

@dataclass
class Model:
    alphabet: tuple[str, ...]
    edge: dict[tuple[int, str], tuple[int, str]]
    size: int
    start: int = 0

    def trace(self, word: Word) -> Word:
        q, out = self.start, []
        for a in word:
            q, v = self.edge[q, a]
            out.append(v)
        return tuple(out)

    def session(self) -> Callable[[str], str]:
        q = self.start
        def step(a):
            nonlocal q
            q, v = self.edge[q, a]
            return v
        return step

class Meter:
    def __init__(self, alphabet, open_session, cap):
        self.alphabet = tuple(alphabet)
        self.open_session = open_session
        self.cap = cap
        self.cost = self.sessions = self.cache_hits = 0
        self.cache = {(): ()}

    def trace(self, word: Word) -> Word:
        if any(a not in self.alphabet for a in word):
            raise ValueError("outside declared safe alphabet")
        if word in self.cache:
            self.cache_hits += 1
            return self.cache[word]
        amount = len(word) + 1   # include reset/session creation and replay
        if self.cost + amount > self.cap:
            raise BudgetExhausted
        self.cost += amount
        self.sessions += 1
        step = self.open_session()
        out = ()
        for i, a in enumerate(word):
            out += (step(a),)
            prefix = word[:i + 1]
            if prefix in self.cache and self.cache[prefix] != out:
                raise ValueError("reset/determinism contract violated")
            self.cache[prefix] = out
        return out

def words(A, depth):
    for n in range(depth + 1):
        yield from product(A, repeat=n)

def word_order(w):
    return len(w), w

@dataclass
class Result:
    model: Model | None
    status: str
    cost: int
    sessions: int
    suffixes: int
    counterexamples: list[Word]
    distinguishing_tests: int

def discover(m: Meter, state_cap: int, check_depth: int) -> Result:
    """Fit transitions via membership probes only, including bounded challenges.

    Status is deliberately 'bounded', not a claim that a real tool exactly
    matches the hypothesis beyond the advertised probe scope.
    """
    A = m.alphabet
    if not A or state_cap < 1 or check_depth < 0:
        raise ValueError("bad scope")
    S, E, ce = [()], [(a,) for a in A], []
    challenges = 0

    def row(s):
        return tuple(m.trace(s + e)[len(s):] for e in E)

    def finish(model, status):
        return Result(model, status, m.cost, m.sessions, len(E), ce, challenges)

    try:
        while True:
            # Close and refine the table. No target-machine template is supplied.
            while True:
                rows = {s: row(s) for s in S}
                kinds = set(rows.values())
                if len(kinds) > state_cap:
                    return finish(None, "defer:state-cap")
                gap = next((s+(a,) for s in S for a in A if row(s+(a,)) not in kinds), None)
                if gap is not None:
                    S.append(gap)
                    continue
                split = None
                for i, s in enumerate(S):
                    for t in S[:i]:
                        if rows[s] != rows[t]:
                            continue
                        for a in A:
                            x, y = row(s+(a,)), row(t+(a,))
                            for e, u, v in zip(E, x, y):
                                if u != v:
                                    split = (a,) + e
                                    break
                            if split is not None:
                                break
                        if split is not None:
                            break
                    if split is not None:
                        break
                if split is None:
                    break
                assert split not in E
                E.append(split)

            reps = {}
            for s in S:
                reps.setdefault(row(s), s)
            ids = {signature: i for i, signature in enumerate(reps)}
            edges = {}
            for sig, access in reps.items():
                for a in A:
                    w = access + (a,)
                    edges[ids[sig], a] = ids[row(w)], m.trace(w)[-1]
            learner = Model(A, edges, len(reps))
            # Challenge short, state-cover, and distinguishing contexts.
            candidates = set(words(A, check_depth))
            access = tuple(reps.values())
            # Include every abstract transition followed by the distinguishing suffixes.
            candidates.update(s + (a,) + e for s in access for a in A for e in E)
            bad = None
            for w in sorted(candidates, key=word_order):
                challenges += 1
                real = m.trace(w)
                pred = learner.trace(w)
                if pred != real:
                    k = next(i for i, (p, q) in enumerate(zip(pred, real)) if p != q)
                    bad = w[:k + 1]
                    break
            if bad is None:
                return finish(learner, "bounded")
            ce.append(bad)
            for n in range(len(bad) + 1):
                if bad[:n] not in S:
                    S.append(bad[:n])
    except BudgetExhausted:
        return finish(None, "defer:budget")
    except ValueError:
        return finish(None, "defer:inconsistent-observation")

def exact_counterexample(left: Model, right: Model) -> Word | None:
    """Independent audit, not an oracle exposed to the learner."""
    assert left.alphabet == right.alphabet
    queue = deque([(left.start, right.start, ())])
    seen = {(left.start, right.start)}
    while queue:
        p, q, w = queue.popleft()
        for a in left.alphabet:
            (pp, x), (qq, y) = left.edge[p, a], right.edge[q, a]
            if x != y:
                return w + (a,)
            if (pp, qq) not in seen:
                seen.add((pp, qq))
                queue.append((pp, qq, w + (a,)))
    return None

def required_role(model: Model | None, operation: str, allowed: tuple[str, ...]):
    # Predicting an operation outside the sandbox alphabet is never licensed.
    if model is None or operation not in allowed:
        return "defer"
    return "bounded-model"
