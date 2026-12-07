"""One reduction relation for the recurrent term and its open causal boundary."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from .generator import CALL, END, READ, RECALL, REPLY, SELF, Generator, frame


class InvalidTransition(ValueError):
    """The proposed rewrite has no valid successor in this body."""


@dataclass(frozen=True)
class Proposal:
    basis: int
    recipient: str
    payload: bytes


@dataclass(frozen=True)
class Contact:
    """A transport-attested enactment, not a speculative proposal."""

    key: str
    manifest: tuple[Proposal, ...]
    witness: str


@dataclass(frozen=True)
class Observation:
    key: str
    source: str
    payload: bytes


@dataclass(frozen=True)
class ReplyPart:
    key: str
    contact: str
    source: str
    payload: bytes
    index: int = 0
    total: int = 1


@dataclass(frozen=True)
class Withdraw:
    contact: str
    recipient: str
    reason: str


@dataclass(frozen=True)
class ReplaceGenerator:
    """The identified region can be transported, then its isolated cells erased."""

    basis: int
    order: tuple[int, ...] | None = None
    remove_isolated: bool = False


@dataclass(frozen=True)
class Compose:
    """Build a read-only byte-producing term from earlier process results."""

    parts: tuple[int, ...]


@dataclass(frozen=True)
class Compile:
    reference: int
    byte_budget: int


@dataclass(frozen=True)
class Recall:
    reference: int
    byte_budget: int


Change = Contact | Observation | ReplyPart | Withdraw | ReplaceGenerator | Compose | Compile | Recall


@dataclass(frozen=True)
class Reduction:
    edge: int
    body: int
    completed: int | None = None
    duplicate: bool = False


_SCHEMA = """
CREATE TABLE IF NOT EXISTS occurrence (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    identity TEXT UNIQUE,
    info TEXT NOT NULL,
    payload BLOB NOT NULL,
    contact INTEGER REFERENCES occurrence(id),
    port TEXT,
    part INTEGER,
    CHECK (contact IS NULL OR contact < id)
);
CREATE TABLE IF NOT EXISTS wire (
    child INTEGER REFERENCES occurrence(id),
    parent INTEGER REFERENCES occurrence(id),
    role TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY(child, role, position),
    CHECK(parent < child)
);
CREATE TABLE IF NOT EXISTS active_body (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    term INTEGER NOT NULL REFERENCES occurrence(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS fragment_coordinate
    ON occurrence(contact, port, part) WHERE kind='part';
CREATE UNIQUE INDEX IF NOT EXISTS terminal
    ON occurrence(contact, port) WHERE kind IN ('resume', 'withdraw');
CREATE INDEX IF NOT EXISTS action_fiber ON occurrence(contact, port, kind);
-- Once stated, an occurrence and its causal incidence are immutable.
CREATE TRIGGER IF NOT EXISTS no_occurrence_rewrite BEFORE UPDATE ON occurrence
BEGIN SELECT RAISE(ABORT,'occurrence is immutable'); END;
CREATE TRIGGER IF NOT EXISTS no_occurrence_erasure BEFORE DELETE ON occurrence
BEGIN SELECT RAISE(ABORT,'occurrence is immutable'); END;
CREATE TRIGGER IF NOT EXISTS no_wire_rewrite BEFORE UPDATE ON wire
BEGIN SELECT RAISE(ABORT,'incidence is immutable'); END;
CREATE TRIGGER IF NOT EXISTS no_wire_erasure BEFORE DELETE ON wire
BEGIN SELECT RAISE(ABORT,'incidence is immutable'); END;
"""


def _utf8(data: bytes) -> None:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidTransition("expected a complete UTF-8 boundary expression") from exc


def _key(kind: str, identity: str) -> str:
    if not identity:
        raise InvalidTransition("an external occurrence requires its fixed identity")
    return f"{kind}:{identity}"


def _condition(port: str, payload: bytes) -> list[int]:
    return frame(CALL, port, payload) + [REPLY, *port.encode("utf-8"), 0]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Body:
    """Persist a mutable process as a single head over immutable occurrences.

    The input adapter vouches for the identity and source of observed frames
    and dispatches. The reducer alone owns the successor of the body term.
    An action's continuation is determined by its immutable incident edges.
    """

    def __init__(
        self,
        destination: Path,
        *,
        ports: tuple[str, ...] | None = None,
        width: int = 32,
        reserve: int = 0,
        seed: int = 0,
        chunk: int = 128,
        rate: float = 0.08,
    ):
        if chunk < 1 or rate <= 0:
            raise ValueError("invalid learning configuration")
        self._db = sqlite3.connect(destination, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            self._db.execute("BEGIN IMMEDIATE")
            if self._db.execute("SELECT 1 FROM active_body").fetchone() is None:
                if not ports or len(set(ports)) != len(ports) or any(not p or "\x00" in p for p in ports):
                    raise ValueError("a new body needs distinct membrane addresses")
                initial = Generator.born(width, reserve, seed)
                kernel = self._kernel(initial)
                genesis = self._append(
                    "genesis", info={"ports": ports, "chunk": chunk, "rate": rate},
                    payload=initial.activity.numpy().tobytes(), parents=(("generator", kernel),),
                )
                self._db.execute("INSERT INTO active_body VALUES(1,?)", (genesis,))
            genesis_row = self._db.execute("SELECT info FROM occurrence WHERE kind='genesis'").fetchone()
            genesis_info = json.loads(genesis_row["info"])
            self._ports = tuple(genesis_info["ports"])
            self._chunk = int(genesis_info["chunk"])
            self._rate = float(genesis_info["rate"])
            if ports is not None and tuple(ports) != self._ports:
                raise ValueError("membrane addresses must match the persisted body")
            self._db.commit()
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> Body:
        return self

    def __exit__(self, *_: object) -> None:
        self._db.close()

    @property
    def root(self) -> int:
        return int(self._db.execute("SELECT term FROM active_body").fetchone()[0])

    def generator(self, occurrence: int | None = None) -> Generator:
        ref = self.root if occurrence is None else occurrence
        row = self._entry(ref)
        if row["kind"] not in ("genesis", "body"):
            raise InvalidTransition("expected a generator term")
        kernel = next(p for role, p in self.parents(ref) if role == "generator")
        return Generator.unpack(self._entry(kernel)["payload"], row["payload"])

    def _entry(self, ref: int) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM occurrence WHERE id=?", (ref,)).fetchone()
        if row is None:
            raise InvalidTransition(f"unknown causal occurrence {ref}")
        return row

    def _identified(self, identity: str) -> sqlite3.Row | None:
        return self._db.execute("SELECT * FROM occurrence WHERE identity=?", (identity,)).fetchone()

    def _append(
        self,
        kind: str,
        *,
        identity: str | None = None,
        info: dict | None = None,
        payload: bytes = b"",
        parents: Iterable[tuple[str, int]] = (),
        contact: int | None = None,
        port: str | None = None,
        part: int | None = None,
    ) -> int:
        ref = int(self._db.execute(
            "INSERT INTO occurrence(kind,identity,info,payload,contact,port,part) VALUES(?,?,?,?,?,?,?)",
            (kind, identity, json.dumps(info or {}, sort_keys=True), payload, contact, port, part),
        ).lastrowid)
        self._db.executemany(
            "INSERT INTO wire(child,parent,role,position) VALUES(?,?,?,?)",
            ((ref, parent, role, i) for i, (role, parent) in enumerate(parents)),
        )
        return ref

    def _kernel(self, generator: Generator, cause: int | None = None) -> int:
        data = generator.pack()
        key = _key("generator", _digest(data))
        same = self._identified(key)
        if same is not None:
            return same["id"]
        return self._append("kernel", identity=key, payload=data,
                            parents=() if cause is None else (("cause", cause),))

    def _install(self, root: int, cause: int, step: Generator) -> int:
        kernel = self._kernel(step, cause)
        ref = self._append(
            "body", payload=step.activity.numpy().tobytes(),
            parents=(("previous", root), ("cause", cause), ("generator", kernel)),
        )
        self._db.execute("UPDATE active_body SET term=? WHERE singleton=1", (ref,))
        return ref

    def apply(self, *changes: Change) -> tuple[Reduction, ...]:
        """Apply one batch in arrival order or leave the entire body unchanged."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            result = tuple(self._reduce(change, self.root) for change in changes)
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise
        return result

    def _reduce(self, change: Change, root: int) -> Reduction:
        match change:
            case Contact():
                return self._enact(change, root)
            case Observation():
                return self._observe(change, root)
            case ReplyPart():
                return self._resume(change, root)
            case Withdraw():
                return self._withdraw(change, root)
            case ReplaceGenerator():
                return self._replace(change, root)
            case Compose():
                return self._compose(change, root)
            case Compile():
                return self._compile(change, root)
            case Recall():
                return self._recall(change, root)
        raise TypeError(f"unknown change {type(change)!r}")

    def preview(self, proposal: Proposal) -> torch.Tensor:
        """Read a hypothetical continuation. There is no membrane effect."""
        if proposal.recipient not in self._ports:
            raise InvalidTransition("unknown membrane address")
        _utf8(proposal.payload)
        return self.generator(proposal.basis).read(_condition(proposal.recipient, proposal.payload)).logits()

    @torch.no_grad()
    def propose(self, *, max_bytes: int = 80) -> Proposal | None:
        """Generate one address–expression pair, or end without acting.

        Only the membrane's addresses constrain the prefix. Every choice,
        including silence and each payload byte, uses the same byte law.
        """
        if not 1 <= max_bytes <= 4096:
            raise ValueError("invalid draft budget")
        root = self.root
        conditioned = self.generator(root).read([SELF])
        remaining = {tuple(p.encode("utf-8") + b"\0"): p for p in self._ports}
        depth = 0
        while True:
            options = {key[depth] for key in remaining}
            if depth == 0:
                options.add(END)
            possible = sorted(options)
            token = possible[int(conditioned.logits()[possible].argmax())]
            if token == END:
                return None
            remaining = {key: port for key, port in remaining.items() if key[depth] == token}
            conditioned = conditioned.read([token])
            depth += 1
            if token == 0:
                break
        recipient = next(iter(remaining.values()))
        out = bytearray()
        for _ in range(max_bytes):
            logits = conditioned.logits()
            logits[READ:END] = -torch.inf
            token = int(logits.argmax())
            if token == END:
                break
            out.append(token)
            conditioned = conditioned.read([token])
        # Select a valid UTF-8 prefix. The manifest freezes precisely that
        # prefix, including its address, before anything can be dispatched.
        while out:
            try:
                out.decode("utf-8")
                return Proposal(root, recipient, bytes(out))
            except UnicodeDecodeError as err:
                del out[err.start:]
        return None


    def _enact(self, change: Contact, root: int) -> Reduction:
        key = _key("action", change.key)
        manifest = change.manifest
        routes = {p.recipient: p for p in manifest}
        if not routes or len(routes) != len(manifest):
            raise InvalidTransition("one enactment requires each bound destination exactly once")
        if routes.keys() - set(self._ports):
            raise InvalidTransition("unknown enactment address")
        if not change.witness:
            raise InvalidTransition("a transport attestation is required for enactment")
        info = {
            "manifest": [[p.recipient, p.payload.hex(), p.basis] for p in manifest],
            "transport": change.witness,
        }
        old = self._identified(key)
        if old is not None:
            if json.loads(old["info"]) != info:
                raise InvalidTransition("one action identity cannot name a different proposal")
            return Reduction(old["id"], root, duplicate=True)
        if any(p.basis != root for p in manifest):
            raise InvalidTransition("enactment must use the body version that formed it")
        for p in manifest:
            _utf8(p.payload)
        action = self._append("dispatch", identity=key, info=info, parents=(("issued_in", root),))
        tokens = [token for p in manifest for token in frame(SELF, p.recipient, p.payload)]
        generator = self.generator(root)
        # Historical or live delivery is a self-heard effect. An enactment
        # does not automatically certify its wording as a positive target.
        return Reduction(action, self._install(root, action, generator.read(tokens)))

    def _observe(self, change: Observation, root: int) -> Reduction:
        _utf8(change.payload)
        key = _key("observation", change.key)
        old = self._identified(key)
        if old is not None:
            if old["kind"] != "observe" or old["port"] != change.source or old["payload"] != change.payload:
                raise InvalidTransition("one observed identity cannot name different evidence")
            return Reduction(old["id"], root, duplicate=True)
        event = self._append("observe", identity=key, payload=change.payload, port=change.source)
        generator = self.generator(root).assimilate(
            frame(READ, change.source, change.payload), chunk=self._chunk, rate=self._rate
        )
        return Reduction(event, self._install(root, event, generator))

    def _contact(self, key: str, port: str) -> tuple[sqlite3.Row, bytes, int]:
        action = self._identified(_key("action", key))
        if action is None:
            raise InvalidTransition("no such enacted call")
        for recipient, payload, basis in json.loads(action["info"])["manifest"]:
            if recipient == port:
                return action, bytes.fromhex(payload), basis
        raise InvalidTransition("source was not a destination of this actual action")

    def terminal(self, contact: str, recipient: str) -> int | None:
        action, _, _ = self._contact(contact, recipient)
        row = self._db.execute(
            "SELECT id FROM occurrence WHERE contact=? AND port=? AND kind IN ('resume','withdraw')",
            (action["id"], recipient),
        ).fetchone()
        return None if row is None else row["id"]

    def _withdraw(self, change: Withdraw, root: int) -> Reduction:
        action, _, _ = self._contact(change.contact, change.recipient)
        if not change.reason or self.terminal(change.contact, change.recipient) is not None:
            raise InvalidTransition("withdrawal needs a reason and an open continuation")
        ref = self._append(
            "withdraw", info={"reason": change.reason}, parents=(("call", action["id"]),),
            contact=action["id"], port=change.recipient,
        )
        return Reduction(ref, root, completed=ref)

    def _resume(self, change: ReplyPart, root: int) -> Reduction:
        action, payload, basis = self._contact(change.contact, change.source)
        if not 0 <= change.index < change.total:
            raise InvalidTransition("fragment is outside its declared receipt")
        key = _key("observation", change.key)
        old = self._identified(key)
        if old is not None:
            same = (
                old["kind"] == "part" and old["contact"] == action["id"] and old["port"] == change.source
                and old["part"] == change.index and old["payload"] == change.payload
                and json.loads(old["info"])["total"] == change.total
            )
            if not same:
                raise InvalidTransition("one observed identity cannot be reparented")
            return Reduction(old["id"], root, duplicate=True)
        terminal = self.terminal(change.contact, change.source)
        if terminal is not None and self._entry(terminal)["kind"] == "resume":
            raise InvalidTransition("this enacted continuation already resumed")
        parts = self._db.execute(
            "SELECT id, part, info, payload FROM occurrence WHERE contact=? AND port=? AND kind='part' ORDER BY part",
            (action["id"], change.source),
        ).fetchall()
        if any(row["part"] == change.index or json.loads(row["info"])["total"] != change.total for row in parts):
            raise InvalidTransition("fragment disagrees with the open receipt coordinate")
        fragment = self._append(
            "part", identity=key, info={"total": change.total}, payload=change.payload,
            parents=(("call", action["id"]),), contact=action["id"], port=change.source, part=change.index,
        )
        if len(parts) + 1 < change.total:
            return Reduction(fragment, root)

        coordinates = [(r["part"], r["id"], r["payload"]) for r in parts]
        coordinates.append((change.index, fragment, change.payload))
        coordinates.sort()
        reply = b"".join(data for _, _, data in coordinates)
        _utf8(reply)
        parents = (("call", action["id"]), *(("part", ref) for _, ref, _ in coordinates))
        heard = frame(REPLY, change.source, reply)
        if terminal is not None:
            # The membrane still observed a real late arrival. It can be
            # heard or recalled, while the original continuation stays closed.
            late = self._append(
                "late", payload=reply, parents=(*parents, ("after", terminal)),
                contact=action["id"], port=change.source,
            )
            generator = self.generator(root).read(heard)
            return Reduction(fragment, self._install(root, late, generator), completed=late)
        resume = self._append(
            "resume", payload=reply, parents=parents,
            contact=action["id"], port=change.source,
        )
        generator = self.generator(root).assimilate(
            heard, condition=_condition(change.source, payload), outcome=[*reply, END],
            condition_basis=self.generator(basis), chunk=self._chunk, rate=self._rate,
        )
        return Reduction(fragment, self._install(root, resume, generator), completed=resume)

    def _replace(self, change: ReplaceGenerator, root: int) -> Reduction:
        if change.basis != root or (change.order is None and not change.remove_isolated):
            raise InvalidTransition("replacement must address the current region")
        generator = self.generator(root)
        if change.order is not None:
            generator = generator.reorder(change.order)
        if change.remove_isolated:
            generator = generator.prune_isolated()
        edit = self._append(
            "rewrite", info={"order": change.order, "remove_isolated": change.remove_isolated},
            parents=(("region", root),),
        )
        return Reduction(edit, self._install(root, edit, generator))

    def _compose(self, change: Compose, root: int) -> Reduction:
        if not change.parts:
            raise InvalidTransition("a learned composition requires at least one source")
        for ref in change.parts:
            if self._entry(ref)["kind"] not in ("observe", "resume", "late", "composition", "compiled"):
                raise InvalidTransition("composition requires a realized byte-producing process")
        ref = self._append("composition", parents=(("operand", r) for r in change.parts))
        return Reduction(ref, root)

    def _compile(self, change: Compile, root: int) -> Reduction:
        if self._entry(change.reference)["kind"] != "composition":
            raise InvalidTransition("only a composed process needs this lowering")
        identity = f"implementation:{change.reference}"
        old = self._identified(identity)
        if old is not None:
            return Reduction(old["id"], root, duplicate=True)
        payload = self.materialize(change.reference, byte_budget=change.byte_budget)
        edge = self._append("compiled", identity=identity, payload=payload,
                            parents=(("realizes", change.reference),))
        return Reduction(edge, root)

    def _recall(self, change: Recall, root: int) -> Reduction:
        payload = self.materialize(change.reference, byte_budget=change.byte_budget)
        edge = self._append("recall", parents=(("source", change.reference),))
        generator = self.generator(root).read(frame(RECALL, "", payload))
        return Reduction(edge, self._install(root, edge, generator))

    def materialize(self, reference: int, *, byte_budget: int | None = None) -> bytes:
        """Evaluate composed historical byte processes via their actual dependencies."""
        pending = [reference]
        output = bytearray()
        while pending:
            ref = pending.pop()
            row = self._entry(ref)
            if row["kind"] == "composition":
                pending.extend(p for _, p in reversed(self.parents(ref)))
            elif row["kind"] in ("observe", "resume", "late", "compiled"):
                if byte_budget is not None and len(output) + len(row["payload"]) > byte_budget:
                    raise InvalidTransition("materialization exceeds the action's byte budget")
                output.extend(row["payload"])
            else:
                raise InvalidTransition("expected a byte-producing process")
        return bytes(output)

    def parents(self, reference: int) -> tuple[tuple[str, int], ...]:
        return tuple((r["role"], r["parent"]) for r in self._db.execute(
            "SELECT role,parent FROM wire WHERE child=? ORDER BY position", (reference,),
        ))

    def integrity(self) -> dict:
        counts = {k: n for k, n in self._db.execute("SELECT kind,COUNT(*) FROM occurrence GROUP BY kind")}
        root = self.root
        proof = hashlib.sha256(self._entry(root)["payload"])
        kernel = next(p for role, p in self.parents(root) if role == "generator")
        proof.update(self._entry(kernel)["payload"])
        return {
            "quick_check": self._db.execute("PRAGMA quick_check").fetchone()[0],
            "foreign_key_violations": len(self._db.execute("PRAGMA foreign_key_check").fetchall()),
            "nodes": counts,
            "body": root,
            "body_sha256": proof.hexdigest(),
        }
