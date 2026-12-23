"""Dial families for the knowledge-organization question (experiment, expires 2027-01-31; not imported
by anything in the main tree).

Question (user 12-22): given a learning body held fixed, is there a way to organize knowledge so that
what it has acquired keeps lowering the cost of acquiring the next thing?

A family is a dial (an ordered cycle of n labels) and a rule T on positions; a query (x, s) asks where
x lands after s applications of T. Dials come in two kinds: *named* dials the pretrained body may already
know (weekdays, months, number words, hours, compass points, letters) and *nonce* dials of made-up words.
Rules come from one small grammar (add c, sub c, mul c, mul c then add d), so families share components
by construction and an organization can introduce them in dependency order.

Everything the learner sees is a public string. The rule itself is never shown; with ``derive=True`` an
answer is written as the path ``x -> T(x) -> ... -> y`` (an internal computation made visible).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

NAMED = {
    'weekday': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
    'month': ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
              'October', 'November', 'December'],
    'number': ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven',
               'twelve'],
    'hour': [f"{i} o'clock" for i in range(1, 13)],
    'compass': ['north', 'northeast', 'east', 'southeast', 'south', 'southwest', 'west', 'northwest'],
    'letter': list('ABCDEFGHIJ'),
}
CONS, VOW = 'bdfgklmnprstvz', 'aeiou'


def _rng(*key) -> random.Random:
    return random.Random(int(hashlib.sha256(repr(key).encode()).hexdigest()[:16], 16))


def nonce_words(seed: int, n: int, tag: str = '') -> list[str]:
    r, out = _rng('nonce', seed, n, tag), []
    while len(out) < n:
        w = ''.join(r.choice(CONS) + r.choice(VOW) for _ in range(3))
        if w not in out:
            out.append(w)
    return out


@dataclass(frozen=True)
class Rule:
    kind: str            # add | sub | mul | muladd
    c: int
    d: int = 0

    def __call__(self, i: int, n: int) -> int:
        if self.kind == 'add':
            return (i + self.c) % n
        if self.kind == 'sub':
            return (i - self.c) % n
        if self.kind == 'mul':
            return (i * self.c) % n
        if self.kind == 'muladd':
            return (i * self.c + self.d) % n
        raise ValueError(self.kind)

    def components(self) -> tuple:
        if self.kind == 'muladd':
            return (('mul', self.c), ('add', self.d))
        return ((self.kind, self.c),)


@dataclass(frozen=True)
class Family:
    fid: str
    tag: str
    dial: tuple
    rule: Rule
    max_steps: int = 4
    dial_kind: str = 'nonce'           # named dial name, or 'nonce'

    @property
    def n(self) -> int:
        return len(self.dial)

    def answer_index(self, x: int, s: int) -> int:
        for _ in range(s):
            x = self.rule(x, self.n)
        return x

    def path(self, x: int, s: int) -> list[int]:
        p = [x]
        for _ in range(s):
            p.append(self.rule(p[-1], self.n))
        return p

    def queries(self) -> list[tuple[int, int]]:
        return [(x, s) for s in range(1, self.max_steps + 1) for x in range(self.n)]

    def split(self, heldout: float = 0.25) -> tuple[list, list]:
        """Held-out queries never appear in the material. Every one-step query is taught, so a held-out
        answer is always reachable by composing taught single steps (the world has no information gap)."""
        r = _rng('split', self.fid)
        multi = [q for q in self.queries() if q[1] > 1]
        r.shuffle(multi)
        k = max(4, round(heldout * len(self.queries())))
        held = sorted(multi[:k])
        train = [q for q in self.queries() if q not in set(held)]
        return train, held

    def dial_line(self) -> str:
        return f"Dial {self.tag}: {', '.join(self.dial)}."

    def question(self, x: int, s: int) -> str:
        return f"Q: {self.tag} {self.dial[x]} {s}?\nA:"

    def answer(self, x: int, s: int, derive: bool = False) -> str:
        if derive:
            return ' ' + ' -> '.join(self.dial[i] for i in self.path(x, s))
        return ' ' + self.dial[self.answer_index(x, s)]

    def example(self, x: int, s: int, derive: bool = False) -> str:
        """One material unit: the dial (so the order is always public), a question and its answer."""
        return f"{self.dial_line()}\n{self.question(x, s)}{self.answer(x, s, derive)}\n"

    def prompt(self, x: int, s: int) -> str:
        return f"{self.dial_line()}\n{self.question(x, s)}"

    def grade(self, x: int, s: int, said: str) -> bool:
        """The last label on the first line counts (so a written path is graded by where it ends)."""
        line = said.strip().split('\n')[0]
        last = line.split('->')[-1].strip().rstrip('.')
        return last == self.dial[self.answer_index(x, s)]


def make_family(seed: int, fid: str, dial_kind: str, n: int, rule: Rule, max_steps: int = 4) -> Family:
    dial = tuple(NAMED[dial_kind]) if dial_kind in NAMED else tuple(nonce_words(seed, n, fid))  # a named dial is always whole
    tag = nonce_words(seed, 1, 'tag:' + fid)[0]
    return Family(fid, tag, dial, rule, max_steps, dial_kind)
