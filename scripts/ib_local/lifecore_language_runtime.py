"""Persistent execution of reflective Lifecore programs at the evidence boundary."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import cache, partial
import json
import operator
from pathlib import Path
import re
import sqlite3
from typing import Any
from uuid import uuid4

from scripts.ib_local import lifecore_language as lang
from scripts.ib_local.lifecore_exec import (
    Budget, ClosureVal, ContinuationVal, EditSpec, EvalResult, LifecoreObject,
    LifecoreStore, OutcomeStatus, PrimitiveRegistry, PrimitiveSuspension, Term, Value,
    VersionRef, eval_term, resume, subst_term, value_from_dict, value_to_dict,
)


_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS definitions (
    name TEXT NOT NULL, version INTEGER NOT NULL, closure TEXT NOT NULL,
    origin TEXT NOT NULL, PRIMARY KEY (name, version)
);
CREATE TABLE IF NOT EXISTS requests (
    ticket TEXT PRIMARY KEY, continuation TEXT NOT NULL, origin TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS receipts (
    event TEXT PRIMARY KEY, ticket TEXT NOT NULL UNIQUE REFERENCES requests(ticket),
    port TEXT NOT NULL, payload TEXT NOT NULL, result TEXT NOT NULL
);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _wire(value: Any) -> str:
    return _json(value_to_dict(value))


def _restore(data: str) -> Any:
    return value_from_dict(json.loads(data))


def _identity(value: Any) -> str:
    if not isinstance(value, str) or not _IDENTITY.fullmatch(value):
        raise lang.LanguageError(f"invalid identity: {value!r}")
    return value


def _record(*items: Any) -> dict[str, Any]:
    if len(items) % 2 or any(not isinstance(key, str) for key in items[::2]):
        raise lang.LanguageError("record expects alternating text keys and values")
    if len(set(items[::2])) != len(items) // 2:
        raise lang.LanguageError("record keys must be distinct")
    return dict(zip(items[::2], items[1::2]))


def _concat_lists(*parts: list[Any]) -> list[Any]:
    if not all(isinstance(part, list) for part in parts):
        raise lang.LanguageError("splice expects a list")
    return [item for part in parts for item in part]


def _get(value: Any, key: Any) -> Any:
    if not isinstance(value, (dict, tuple, list, str)):
        raise lang.LanguageError("get expects a record, sequence, or text")
    return value[key]


def _request(port: str, payload: Any) -> PrimitiveSuspension:
    port = _identity(port)
    # A fresh variable for each dynamic occurrence avoids a previous receipt
    # satisfying a second call at the same syntactic site in a fold.
    waiting = f"_receipt.{uuid4().hex}"
    return PrimitiveSuspension(ContinuationVal(
        waiting_var=waiting, waiting_port=f"external:{port}",
        reason=OutcomeStatus.AWAITING_EXTERNAL,
        provenance={"port": port, "payload": payload, "require_verified_receipt": True},
    ))


@cache
def _gdn_primitives() -> PrimitiveRegistry:
    from scripts.ib_local.gdn_process import primitive_registry
    return primitive_registry()


def _gdn_op(name: str, *args: Any) -> Any:
    return _gdn_primitives().call(name, args, {})


class LanguageSession:
    """A database is one continuing world for source, generated code, and evidence."""

    def __init__(self, path: str | Path, *, steps: int = 2048):
        if steps < 1:
            raise ValueError("execution budget must be positive")
        self.steps = steps
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(_SCHEMA)

    def __enter__(self) -> LanguageSession:
        return self

    def __exit__(self, *args: Any) -> None:
        self.db.close()

    @contextmanager
    def _transaction(self, commit: bool):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE" if commit else "BEGIN")
            yield

    def _definition(self, name: str, version: int | None) -> LifecoreObject | None:
        name = _identity(name)
        if version is None:
            row = self.db.execute(
                "SELECT version, closure FROM definitions WHERE name=? ORDER BY version DESC LIMIT 1",
                (name,),
            ).fetchone()
        else:
            row = self.db.execute(
                "SELECT version, closure FROM definitions WHERE name=? AND version=?", (name, version),
            ).fetchone()
        if row is None:
            return None
        return LifecoreObject(name, row["version"], lang.require_closure(_restore(row["closure"])))

    def _runner(self, origin: dict[str, Any]) -> tuple[PrimitiveRegistry, LifecoreStore]:
        def read_definition(name: str, version: int | None) -> LifecoreObject | None:
            obj = self._definition(name, version)
            if obj is not None:
                ref = [obj.obj_id, obj.version]
                if ref not in origin["definitions"]:
                    origin["definitions"].append(ref)
            return obj

        def reference(name: str, version: int | None = None) -> VersionRef:
            obj = read_definition(name, version)
            if obj is None:
                raise lang.LanguageError(f"missing definition: {name!r} version {version!r}")
            return VersionRef(obj.obj_id, obj.version, "pinned")

        def read(value: VersionRef) -> ClosureVal:
            if not isinstance(value, VersionRef) or value.pin_mode != "pinned":
                raise lang.LanguageError("read expects a pinned definition reference")
            obj = read_definition(value.obj_id, value.version)
            if obj is None:
                raise lang.LanguageError(f"missing definition version: {value.obj_id!r}")
            return obj.closure

        def definition_origin(ref: VersionRef) -> dict[str, Any]:
            read(ref)
            row = self.db.execute(
                "SELECT origin FROM definitions WHERE name=? AND version=?", (ref.obj_id, ref.version),
            ).fetchone()
            result = json.loads(row["origin"])
            result["term"] = lang.require_code(value_from_dict(result["term"]))
            return result

        def evidence(event: str) -> dict[str, Any]:
            row = self.db.execute(
                "SELECT ticket, port, payload FROM receipts WHERE event=?", (_identity(event),),
            ).fetchone()
            if row is None:
                raise lang.LanguageError(f"no settled receipt for {event!r}")
            receipt = {"event": event, "ticket": row["ticket"], "port": row["port"]}
            if receipt not in origin["receipts"]:
                origin["receipts"].append(receipt)
            return {**receipt, "payload": json.loads(row["payload"])}

        def define(name: str, closure: ClosureVal) -> EditSpec:
            return EditSpec(_identity(name), 0, "define", {"closure": lang.require_closure(closure)})

        def replace_definition(ref: VersionRef, closure: ClosureVal) -> EditSpec:
            if not isinstance(ref, VersionRef) or ref.pin_mode != "pinned":
                raise lang.LanguageError("replace expects a pinned source version")
            return EditSpec(ref.obj_id, ref.version, "replace_definition", {
                "closure": lang.require_closure(closure),
            })

        def stage(edit: EditSpec) -> tuple[ClosureVal | None, ClosureVal]:
            if not isinstance(edit, EditSpec) or edit.edit_kind not in ("define", "replace_definition"):
                raise lang.LanguageError("stage expects an edit of a language definition")
            old = read(reference(edit.target_id, edit.source_version)) if edit.source_version else None
            new = lang.require_closure(edit.payload["closure"])
            lang.close(new.param, new.body, new.captured_env)
            return old, new

        # D_exec has additional host primitives for older bodies. The language
        # publishes its own primitive contracts without exposing those registries.
        class LanguagePrimitives(PrimitiveRegistry):
            def register_defaults(self) -> None:
                for name, op in operators.items():
                    self.register(name, op)

        operators = {
            "add": operator.add, "sub": operator.sub, "mul": operator.mul,
            "eq": operator.eq, "lt": operator.lt, "not": operator.not_,
            "list": lambda *items: list(items), "concat-lists": _concat_lists,
            "record": _record, "get": _get, "length": len, "symbol": lang.symbol,
            "compile": lang.compile_form, "literal": Value,
            "kind": lambda code: lang.require_code(code).kind,
            "fields": lang.code_fields, "keys": lambda record: list(record.keys()),
            "node-at": lang.node_at, "replace-node": lang.replace_node,
            "substitute": subst_term,
            "param": lambda closure: lang.require_closure(closure).param,
            "body": lambda closure: lang.require_closure(closure).body,
            "captures": lambda closure: dict(lang.require_closure(closure).captured_env),
            "close": lang.close, "with-body": lang.with_body,
            "thunk": lambda code: lang.close("_unit", code),
            "head": reference, "version": reference, "read": read,
            "origin": definition_origin, "evidence": evidence,
            "define": define, "replace": replace_definition, "stage": stage, "request": _request,
            **{name: partial(_gdn_op, name) for name in ("gdn_read", "gdn_outer", "gdn_admit")},
        }
        return LanguagePrimitives(), LifecoreStore(load_version=read_definition)

    def _publish(self, proposal: EditSpec, origin: dict[str, Any]) -> dict[str, Any]:
        if proposal.edit_kind not in ("define", "replace_definition"):
            raise lang.LanguageError(f"unsupported language edit: {proposal.edit_kind}")
        if (proposal.source_version == 0) != (proposal.edit_kind == "define"):
            raise lang.LanguageError("definition and replacement have distinct source versions")
        current = self._definition(proposal.target_id, None)
        latest = current.version if current is not None else 0
        if proposal.source_version != latest:
            raise lang.LanguageError(
                f"stale edit for {proposal.target_id!r}: expected version {latest}, "
                f"got {proposal.source_version}"
            )
        closure = lang.require_closure(proposal.payload["closure"])
        lang.close(closure.param, closure.body, closure.captured_env)
        version = latest + 1
        bound = replace(closure, obj_id=proposal.target_id, version=version)
        self.db.execute("INSERT INTO definitions VALUES (?,?,?,?)", (
            proposal.target_id, version, _wire(bound), _json(origin),
        ))
        return {"status": "published", "name": proposal.target_id, "version": version, "previous": latest}

    def _complete(self, result: EvalResult, origin: dict[str, Any], commit: bool) -> dict[str, Any]:
        if result.status == OutcomeStatus.OK:
            if isinstance(result.outcome, EditSpec) and commit:
                return self._publish(result.outcome, origin)
            return {"status": "ok", "value": value_to_dict(result.outcome)}
        if result.status == OutcomeStatus.AWAITING_EXTERNAL and isinstance(result.continuation, ContinuationVal):
            pending = result.continuation
            if not pending.provenance.get("require_verified_receipt"):
                raise lang.LanguageError("external wait lacks a receipt contract")
            output = {
                "status": result.status.value,
                "port": pending.provenance["port"],
                "payload": value_to_dict(pending.provenance["payload"]),
            }
            if commit:
                ticket = uuid4().hex
                pending = replace(pending, provenance={**pending.provenance, "ticket": ticket})
                self.db.execute("INSERT INTO requests VALUES (?,?,?)", (ticket, _wire(pending), _json(origin)))
                output["ticket"] = ticket
            return output
        return {"status": result.status.value, "value": value_to_dict(result.outcome)}

    def execute(self, term: Term, *, commit: bool = True) -> dict[str, Any]:
        term = lang.require_code(term)
        with self._transaction(commit):
            origin: dict[str, Any] = {"term": value_to_dict(term), "definitions": [], "receipts": []}
            primitives, store = self._runner(origin)
            result = eval_term(term, primitives=primitives, store=store, budget=Budget(self.steps, self.steps))
            return self._complete(result, origin, commit)

    def receive(self, ticket: str, event: str, port: str, payload: Any) -> dict[str, Any]:
        """Admit a receipt from the host boundary and settle atomically, once."""
        _identity(ticket)
        _identity(event)
        _identity(port)
        # Host data is JSON, not a D_exec continuation or an executable term.
        wire = _json(payload)
        payload = json.loads(wire)
        with self._transaction(True):
            row = self.db.execute(
                "SELECT * FROM receipts WHERE event=? OR ticket=?", (event, ticket),
            ).fetchone()
            if row is not None:
                if (row["event"], row["ticket"], row["port"], row["payload"]) != (event, ticket, port, wire):
                    raise lang.LanguageError("receipt identity or ticket already used with different evidence")
                return json.loads(row["result"])
            pending = self.db.execute("SELECT * FROM requests WHERE ticket=?", (ticket,)).fetchone()
            if pending is None:
                raise lang.LanguageError(f"unknown request ticket: {ticket}")
            continuation = _restore(pending["continuation"])
            if continuation.provenance["port"] != port:
                raise lang.LanguageError("receipt port does not match request")
            origin = json.loads(pending["origin"])
            origin["receipts"].append({"event": event, "ticket": ticket, "port": port})
            primitives, store = self._runner(origin)
            result = resume(
                continuation, supplied_value=payload, primitives=primitives, store=store,
                budget=Budget(self.steps, self.steps), supply_mode="factual",
                receipt_verifier=lambda provenance, address: (provenance["ticket"], provenance["port"]) == address,
                receipt_context=(ticket, port),
            )
            output = self._complete(result, origin, True)
            if result.status in (OutcomeStatus.OK, OutcomeStatus.AWAITING_EXTERNAL):
                self.db.execute("INSERT INTO receipts VALUES (?,?,?,?,?)", (event, ticket, port, wire, _json(output)))
            return output

    def history(self, name: str) -> list[dict[str, Any]]:
        return [
            {"version": row["version"], "origin": json.loads(row["origin"])}
            for row in self.db.execute(
                "SELECT version, origin FROM definitions WHERE name=? ORDER BY version", (_identity(name),),
            )
        ]
