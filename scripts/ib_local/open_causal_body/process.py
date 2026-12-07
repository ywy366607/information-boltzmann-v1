"""An open process whose returned continuation can create new continuations.

The finite language in this body has one learnable editor: factor a repeated
literal out of the target and bind it into the condition. The full receipt is
always experienced. A repeated literal is initially a hypothesis. A real mismatch in its
enclosing scope installs a conditional editor and its full-receipt fallback.

A closure and its lowered index implement the same open process. The lowered
runtime runs both active and previously suspended terms without interpreting
an archived closure.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Iterable

from .generator import CALL, END, REPLY, SELF, frame


def literal(payload: bytes) -> bytes:
    """Choose the leading complete atom while retaining the exact delimiters."""
    match = re.match(rb"[^ \t\r\n\f\v]+[ \t\r\n\f\v]+", payload)
    return b"" if match is None or match.end() == len(payload) else match[0]


@dataclass(frozen=True)
class Editor:
    """Bind a witnessed literal and learn the remaining, still open, target."""

    prefix: bytes
    support: tuple[str, str]
    counterexample: str | None = None
    parent: bytes = b""

    def encode(self) -> list:
        return [self.prefix.hex(), self.support, self.counterexample, self.parent.hex()]

    @classmethod
    def decode(cls, row: list) -> Editor:
        return cls(bytes.fromhex(row[0]), tuple(row[1]), row[2], bytes.fromhex(row[3]) if len(row) > 3 else b"")


@dataclass(frozen=True)
class Scope:
    examples: tuple[tuple[bytes, str], ...] = ()
    editors: tuple[Editor, ...] = ()

    def encode(self) -> dict:
        return {
            "examples": [[prefix.hex(), ref] for prefix, ref in self.examples],
            "editors": [editor.encode() for editor in self.editors],
        }

    @classmethod
    def decode(cls, obj: dict) -> Scope:
        return cls(
            tuple((bytes.fromhex(p), ref) for p, ref in obj["examples"]),
            tuple(Editor.decode(row) for row in obj["editors"]),
        )


@dataclass(frozen=True)
class Request:
    """An action inhabits the same type as the continuation waiting for it."""

    recipient: str
    expression: bytes
    basis: int
    scope: Scope
    action: str | None = None

    @property
    def payload(self) -> bytes:
        return self.expression

    @property
    def utterance(self) -> list[int]:
        return frame(SELF, self.recipient, self.expression)

    @property
    def condition(self) -> list[int]:
        return frame(CALL, self.recipient, self.expression) + [REPLY, *self.recipient.encode("utf-8"), 0]

    def encode(self) -> list:
        return [self.recipient, self.expression.hex(), self.basis, self.action]

    @classmethod
    def decode(cls, obj: list, scope: Scope) -> Request:
        recipient, expression, basis, action = obj
        return cls(recipient, bytes.fromhex(expression), basis, scope, action)


@dataclass(frozen=True)
class Receipt:
    action: str
    recipient: str
    identity: str
    payload: bytes


@dataclass(frozen=True)
class Revision:
    heard: list[int]
    condition: list[int]
    target: list[int]
    following: Process
    editor: Editor | None
    introduced: Editor | None
    narrowed: tuple[Editor, ...]


class Process:
    """Common semantics of an editable, open term and its execution interface."""

    kind: str

    def scopes(self) -> Iterable[tuple[str, Scope]]:
        raise NotImplementedError

    def scope(self, actor: str) -> Scope:
        raise NotImplementedError

    def bind_editors(self, scope: Scope) -> Callable[[bytes], Editor | None]:
        raise NotImplementedError

    def replace_scope(self, actor: str, scope: Scope) -> Process:
        raise NotImplementedError

    def encode(self) -> dict:
        raise NotImplementedError

    @classmethod
    def decode(cls, obj: dict) -> Process:
        if obj["kind"] == "closure":
            return Closure(tuple((actor, Scope.decode(scope)) for actor, scope in obj["scopes"]))
        if obj["kind"] == "indexed":
            return Indexed(obj["scopes"])
        raise ValueError("unsupported causal process representation")

    @staticmethod
    def read_snapshot(obj: dict, actor: str) -> Scope:
        """Read the suspended semantic term as data, without running its evaluator."""
        if obj["kind"] == "closure":
            return Scope.decode(dict(obj["scopes"]).get(actor, Scope().encode()))
        if obj["kind"] == "indexed":
            return Indexed(obj["scopes"]).scope(actor)
        raise ValueError("unsupported suspended causal process")

    def semantic_bytes(self) -> bytes:
        return json.dumps(
            {actor: scope.encode() for actor, scope in sorted(self.scopes())}, sort_keys=True,
        ).encode("utf-8")

    def open(self, recipient: str, expression: bytes, basis: int, *, action: str | None = None) -> Request:
        return Request(recipient, expression, basis, self.scope(recipient), action)

    def resume(
        self, call: Request, received: Receipt, past: Callable[[str], bytes],
    ) -> Revision:
        if (call.action, call.recipient) != (received.action, received.recipient):
            raise ValueError("this evidence cannot inhabit the suspended request")
        lookup = self.bind_editors(call.scope)
        selected = None
        bound, remainder = b"", received.payload
        while atom := literal(remainder):
            candidate = lookup(bound + atom)
            if candidate is None or candidate.counterexample is None:
                break
            selected = candidate
            bound += atom
            remainder = remainder[len(atom):]

        current = self.scope(call.recipient)
        examples = dict(current.examples)
        editors = {entry.prefix: entry for entry in current.editors}
        introduced, narrowed = None, []
        # Only an issued premise can be narrowed by its own later receipt.
        # Scopes are independent, including distinct pending child editors.
        for premise in call.scope.editors:
            if (premise.counterexample is None and editors.get(premise.prefix) == premise
                    and received.payload.startswith(premise.parent)
                    and not received.payload.startswith(premise.prefix)):
                proved = replace(premise, counterexample=received.identity)
                editors[premise.prefix] = proved
                narrowed.append(proved)

        extension = literal(remainder)
        if extension and (key := bound + extension) not in editors:
            first = examples.setdefault(key, received.identity)
            if first != received.identity:
                introduced = Editor(key, (first, received.identity), parent=bound)
                editors[key] = introduced
                # Factor the two actual supports through the editor just
                # produced. Their residuals seed its next open continuation.
                for reference, payload in (
                    (first, past(first)), (received.identity, received.payload),
                ):
                    if not payload.startswith(key):
                        raise ValueError("editor support no longer realizes its literal")
                    if tail := literal(payload[len(key):]):
                        examples.setdefault(key + tail, reference)

        new_scope = Scope(tuple(sorted(examples.items())), tuple(editors[p] for p in sorted(editors)))
        return Revision(
            heard=frame(REPLY, call.recipient, received.payload),
            condition=[*call.condition, *bound],
            target=[*remainder, END],
            following=self if new_scope == current else self.replace_scope(call.recipient, new_scope),
            editor=selected, introduced=introduced, narrowed=tuple(narrowed),
        )

    def lower(self) -> Indexed:
        return Indexed.from_scopes(self.scopes())


@dataclass(frozen=True)
class Closure(Process):
    rows: tuple[tuple[str, Scope], ...] = ()
    kind = "closure"

    def scopes(self) -> Iterable[tuple[str, Scope]]:
        return self.rows

    def scope(self, actor: str) -> Scope:
        return next((scope for name, scope in self.rows if name == actor), Scope())

    def bind_editors(self, scope: Scope) -> Callable[[bytes], Editor | None]:
        return lambda prefix: next((item for item in scope.editors if item.prefix == prefix), None)

    def replace_scope(self, actor: str, scope: Scope) -> Closure:
        return Closure(tuple(sorted({**dict(self.rows), actor: scope}.items())))

    def encode(self) -> dict:
        return {"kind": self.kind, "scopes": [[actor, scope.encode()] for actor, scope in self.rows]}


@dataclass(frozen=True)
class Indexed(Process):
    """Lowered actor and literal dispatch, with no closure evaluation fallback."""

    table: dict[str, dict]
    kind = "indexed"

    @staticmethod
    def _record(scope: Scope) -> dict:
        encoded = scope.encode()
        encoded["editors"] = {editor.prefix.hex(): editor.encode() for editor in scope.editors}
        return encoded

    @classmethod
    def from_scopes(cls, scopes: Iterable[tuple[str, Scope]]) -> Indexed:
        return cls({actor: cls._record(scope) for actor, scope in scopes})

    def scopes(self) -> Iterable[tuple[str, Scope]]:
        return ((actor, self.scope(actor)) for actor in self.table)

    def scope(self, actor: str) -> Scope:
        row = self.table.get(actor)
        if row is None:
            return Scope()
        return Scope.decode({**row, "editors": [obj for _, obj in sorted(row["editors"].items())]})

    def bind_editors(self, scope: Scope) -> Callable[[bytes], Editor | None]:
        # A suspended term arrives in a representation-independent normal
        # form. Bind it to this backend before looking up a branch.
        table = {editor.prefix: editor for editor in scope.editors}
        return table.get

    def replace_scope(self, actor: str, scope: Scope) -> Indexed:
        return Indexed({**self.table, actor: self._record(scope)})

    def encode(self) -> dict:
        return {"kind": self.kind, "scopes": self.table}
