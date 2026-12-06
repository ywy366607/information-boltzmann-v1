"""R4 Open-World Interfaces, Protocol Learning, Resumable Plans, and Unified Candidate Comparison (V10-V13).

Implements V10-V13 without any central coordinator, separate system per V-version,
or new nn.Parameter / checkpoint tensor:
- V10: OpenPortSpec & OpenInterfaceSchema discoverable from EventWorldStore / WorldEvent /
  WorldBooks / CausalArchive, with strictly read-only archive SELECT and book read/navigate ports.
- V11: ProtocolTransitionCarrier predicting WeightedDist transitions where untried (state, port, op)
  strictly keeps unexplored_mass == 1.0 (never zero success probability for unknown ops) and
  surviving_weights + defect_mass + unexplored_mass == 1.0, packageable as D_exec ClosureVal.
- V12: Resumable plans expressed directly as composable D_exec Bind / ContinuationVal processes
  (PlanCommitment), rerouting or deferring on real HTTP 409/502 or offline boundaries without
  fabricating outcomes or dropping goals.
- V13: Unified candidate comparison scoring internal and open-world realizations via one equation
  under independent Membrane authorization checks, integrated with three_tier_gate and live runtime.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from scripts.ib_local.lifecore_exec import (
    Bind,
    ClosureVal,
    ContinuationVal,
    OutcomeStatus,
    Pair,
    PortValTy,
    Primitive,
    Term,
    Value,
    Var,
    VersionRef,
    WeightedAtom,
    WeightedDist,
)


def _register_derived() -> None:
    try:
        from scripts.ib_local import run_navigation_residual_wood as legacy

        legacy._DERIVED.update({
            "_r4_interface",
            "_r4_protocol",
        })
    except Exception:
        pass


_register_derived()

_READONLY_OPS = frozenset({
    "read",
    "navigate",
    "select",
    "query",
    "query_episodes",
    "query_versions",
    "inspect",
    "predict",
    "recall",
    "direct_slow",
    "memory_recall",
})

_SQL_STRING_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/")
_SQL_FORBIDDEN_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|REPLACE|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|ANALYZE)\b",
    re.IGNORECASE,
)


def _to_json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (bytes, bytearray)):
        return {"__bytes__": bytes(val).hex()}
    if hasattr(val, "to_dict"):
        return val.to_dict()
    if isinstance(val, tuple):
        return [_to_json_safe(x) for x in val]
    if isinstance(val, list):
        return [_to_json_safe(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v) for k, v in val.items()}
    return str(val)


@dataclass(frozen=True)
class OpenPortSpec:
    """Typed descriptor for a discoverable world, archive, book, or body realization port."""

    port_id: str
    label: str = ""
    kind: str = "world_participant"
    presence: str = "present"
    capabilities: tuple[str, ...] = ()
    read_only: bool = True
    boundary_side: str = "external"  # "external" | "archive" | "body"
    membrane_authorized: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "__port__": True,
            "port_id": str(self.port_id),
            "label": str(self.label),
            "kind": str(self.kind),
            "presence": str(self.presence),
            "capabilities": list(self.capabilities),
            "read_only": bool(self.read_only),
            "boundary_side": str(self.boundary_side),
            "membrane_authorized": bool(self.membrane_authorized),
            "metadata": _to_json_safe(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "OpenPortSpec":
        return cls(
            port_id=str(raw["port_id"]),
            label=str(raw.get("label", "")),
            kind=str(raw.get("kind", "world_participant")),
            presence=str(raw.get("presence", "present")),
            capabilities=tuple(str(c) for c in raw.get("capabilities", ())),
            read_only=bool(raw.get("read_only", True)),
            boundary_side=str(raw.get("boundary_side", "external")),
            membrane_authorized=bool(raw.get("membrane_authorized", True)),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True)
class OpenInterfaceSchema:
    """Immutable-per-step typed registry of open-world and internal ports."""

    ports: dict[str, OpenPortSpec] = field(default_factory=dict)
    version: int = 1
    source_events: tuple[str, ...] = ()

    def port(self, port_id: str) -> OpenPortSpec | None:
        return self.ports.get(port_id)

    def with_port(self, spec: OpenPortSpec, *, event_id: str | None = None) -> "OpenInterfaceSchema":
        existing = self.ports.get(spec.port_id)
        if existing == spec and (event_id is None or event_id in self.source_events):
            return self
        new_ports = dict(self.ports)
        if existing is not None:
            merged_caps = tuple(dict.fromkeys((*existing.capabilities, *spec.capabilities)))
            merged_meta = dict(existing.metadata)
            merged_meta.update(spec.metadata)
            spec = replace(
                spec,
                capabilities=merged_caps,
                read_only=(existing.read_only and spec.read_only) if spec.boundary_side == "archive" else spec.read_only,
                metadata=merged_meta,
            )
        new_ports[spec.port_id] = spec
        ev_hist = self.source_events if (event_id is None or event_id in self.source_events) else (*self.source_events, str(event_id))
        bumped = self.version + (1 if existing != spec else 0)
        return OpenInterfaceSchema(ports=new_ports, version=bumped, source_events=ev_hist)

    def available_ports(self, op: str | None = None) -> tuple[OpenPortSpec, ...]:
        out: list[OpenPortSpec] = []
        for spec in self.ports.values():
            if spec.presence != "present" or not spec.membrane_authorized:
                continue
            if op is not None and spec.capabilities and op not in spec.capabilities:
                continue
            out.append(spec)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "__iface__": True,
            "ports": {k: v.to_dict() for k, v in self.ports.items()},
            "version": int(self.version),
            "source_events": list(self.source_events),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "OpenInterfaceSchema":
        raw_ports = raw.get("ports") or {}
        return cls(
            ports={str(k): OpenPortSpec.from_dict(v) for k, v in raw_ports.items()},
            version=int(raw.get("version", 1)),
            source_events=tuple(str(x) for x in raw.get("source_events", ())),
        )


def build_interface_from_world(
    store: Any = None,
    *,
    books: Any = None,
    archive: Any = None,
    include_builtin: bool = True,
) -> OpenInterfaceSchema:
    """Construct an OpenInterfaceSchema from live world participants, books, and archive."""
    ports: dict[str, OpenPortSpec] = {}
    if include_builtin:
        ports["body:slow_weights"] = OpenPortSpec(
            port_id="body:slow_weights",
            label="Slow Weights",
            kind="body_realization",
            presence="present",
            capabilities=("predict", "direct_slow"),
            read_only=True,
            boundary_side="body",
            membrane_authorized=True,
        )
        ports["body:memory_recall"] = OpenPortSpec(
            port_id="body:memory_recall",
            label="Causal Recall",
            kind="body_realization",
            presence="present",
            capabilities=("recall", "memory_recall"),
            read_only=True,
            boundary_side="body",
            membrane_authorized=True,
        )
    if store is not None:
        for obj_id, obj in (getattr(store, "objects", None) or {}).items():
            caps = tuple(str(c) for c in (getattr(obj, "capabilities", ()) or ()))
            if not caps:
                caps = ("contact", "receive")
            pid = f"world:{obj_id}"
            ports[pid] = OpenPortSpec(
                port_id=pid,
                label=str(getattr(obj, "label", obj_id)),
                kind="world_participant",
                presence=str(getattr(obj, "presence", "present")),
                capabilities=caps,
                read_only=False,
                boundary_side="external",
                membrane_authorized=True,
                metadata={
                    "object_id": str(obj_id),
                    "description": str(getattr(obj, "description", "")),
                },
            )
    if books is not None:
        ports["world:books"] = OpenPortSpec(
            port_id="world:books",
            label="WorldBooks",
            kind="books",
            presence="present",
            capabilities=("read", "navigate"),
            read_only=True,
            boundary_side="external",
            membrane_authorized=True,
            metadata={"source": str(getattr(books, "source", "text"))},
        )
    if archive is not None:
        ports["archive:sqlite"] = OpenPortSpec(
            port_id="archive:sqlite",
            label="CausalArchive",
            kind="archive",
            presence="present",
            capabilities=("select", "query_episodes", "query_versions"),
            read_only=True,
            boundary_side="archive",
            membrane_authorized=True,
        )
    return OpenInterfaceSchema(ports=ports, version=1, source_events=())


def extend_interface_schema(
    schema: OpenInterfaceSchema,
    new_ports: Iterable[OpenPortSpec],
    *,
    event_id: str | None = None,
) -> OpenInterfaceSchema:
    cur = schema
    for spec in new_ports:
        cur = cur.with_port(spec, event_id=event_id)
    return cur


def discover_ports_from_events(schema: OpenInterfaceSchema, events: Iterable[Any]) -> OpenInterfaceSchema:
    """Dynamically grow and update an OpenInterfaceSchema from observed WorldEvents."""
    cur = schema
    for ev in events:
        ev_id = str(getattr(ev, "event_id", "") or "")
        meta = dict(getattr(ev, "metadata", None) or {})
        producer = getattr(ev, "producer_id", None)
        http_status = meta.get("http_status")
        offline = bool(meta.get("offline")) or (http_status in (409, 502, 503))

        if producer:
            pid = f"world:{producer}"
            existing = cur.port(pid)
            offered = meta.get("offered_ops") or meta.get("capabilities") or ()
            inferred_op = str(meta.get("op") or ("reply" if getattr(ev, "reply_to_action_ids", ()) else "publish"))
            caps = tuple(dict.fromkeys((*(tuple(str(c) for c in offered)), inferred_op)))
            presence = "away" if offline else str(meta.get("presence", existing.presence if existing else "present"))
            cur = cur.with_port(
                OpenPortSpec(
                    port_id=pid,
                    label=str(meta.get("producer_label", existing.label if existing else producer)),
                    kind=str(meta.get("port_kind", existing.kind if existing else "world_participant")),
                    presence=presence,
                    capabilities=caps,
                    read_only=bool(meta.get("read_only", existing.read_only if existing else False)),
                    boundary_side="external",
                    membrane_authorized=bool(existing.membrane_authorized if existing else meta.get("membrane_authorized", True)),
                    metadata={"last_event_id": ev_id, "http_status": http_status} if http_status is not None else {"last_event_id": ev_id},
                ),
                event_id=ev_id or None,
            )

        for raw_dp in meta.get("discovered_ports") or ():
            if isinstance(raw_dp, OpenPortSpec):
                cur = cur.with_port(raw_dp, event_id=ev_id or None)
            elif isinstance(raw_dp, dict) and raw_dp.get("port_id"):
                cur = cur.with_port(OpenPortSpec.from_dict(raw_dp), event_id=ev_id or None)
            elif isinstance(raw_dp, str):
                dp_id = raw_dp if ":" in raw_dp else f"world:{raw_dp}"
                cur = cur.with_port(
                    OpenPortSpec(
                        port_id=dp_id,
                        label=raw_dp,
                        kind="world_participant",
                        presence="present",
                        capabilities=("contact",),
                        read_only=False,
                        boundary_side="external",
                        membrane_authorized=True,
                        metadata={"discovered_by_event": ev_id},
                    ),
                    event_id=ev_id or None,
                )
    return cur


def can_dispatch_port(
    schema: OpenInterfaceSchema,
    port_id: str,
    op: str,
    *,
    authorized_ports: set[str] | frozenset[str] | None = None,
    allow_away_cached: bool = False,
) -> tuple[bool, str]:
    """V13 strict Membrane authorization check, strictly independent from utility/optimizer scores."""
    spec = schema.port(port_id)
    if spec is None:
        return False, "unknown_port"
    if not spec.membrane_authorized:
        return False, "membrane_unauthorized"
    if authorized_ports is not None and port_id not in authorized_ports:
        return False, "membrane_scope_denied"
    op_norm = str(op or "").strip()
    if spec.read_only and op_norm.lower() not in _READONLY_OPS:
        return False, "read_only_violation"
    if spec.presence != "present" and not (allow_away_cached and spec.boundary_side != "external"):
        return False, f"port_{spec.presence}"
    return True, "ok"


def _strip_sql_literals_and_comments(sql: str) -> str:
    no_comments = _SQL_COMMENT_RE.sub(" ", sql)
    return _SQL_STRING_RE.sub(" '' ", no_comments)


def query_archive_readonly(
    archive: Any,
    sql: str,
    params: tuple[Any, ...] = (),
    *,
    limit: int = 64,
) -> dict[str, Any]:
    """Execute a strictly verified read-only SELECT query against CausalArchive.db."""
    if archive is None or getattr(archive, "db", None) is None:
        return {"ok": False, "reason": "archive_unavailable", "columns": [], "rows": [], "count": 0}
    cleaned = _strip_sql_literals_and_comments(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise PermissionError("archive port requires a non-empty SELECT query")
    if ";" in cleaned:
        raise PermissionError("archive port forbids multi-statement SQL")
    if not re.match(r"^SELECT\b", cleaned, re.IGNORECASE):
        raise PermissionError("archive port is strictly read-only SELECT")
    if _SQL_FORBIDDEN_RE.search(cleaned):
        raise PermissionError("archive port forbids write/DDL statements")

    db = archive.db
    prev_q = db.execute("PRAGMA query_only").fetchone()
    was_query_only = bool(prev_q and int(prev_q[0]))
    db.execute("PRAGMA query_only=ON")
    try:
        cur = db.execute(sql, params)
        cols = [d[0] for d in (cur.description or ())]
        rows = [tuple(r) for r in cur.fetchmany(max(1, int(limit)))]
        return {"ok": True, "columns": cols, "rows": rows, "count": len(rows)}
    finally:
        if not was_query_only:
            db.execute("PRAGMA query_only=OFF")


def query_book_port(
    books: Any,
    op: str,
    *,
    query_bytes: bytes = b"",
    query_clean: str | bytes | None = None,
    response_bytes: int | bytes = 128,
    holdout_bytes: int | bytes = 32,
    source: str | None = None,
) -> dict[str, Any]:
    """Read-only access wrapper around WorldBooks.read and WorldBooks.navigate."""
    if books is None:
        return {"ok": False, "reason": "books_unavailable", "op": op, "bytes": b"", "bytes_len": 0}
    resp_n = len(response_bytes) if isinstance(response_bytes, (bytes, bytearray)) else int(response_bytes)
    hold_n = len(holdout_bytes) if isinstance(holdout_bytes, (bytes, bytearray)) else int(holdout_bytes)
    op_norm = str(op).strip().lower()
    if op_norm == "read":
        ambient, heldout, info = books.read(resp_n, hold_n, source=source)
    elif op_norm == "navigate":
        if query_clean is None:
            qc = bytes(query_bytes).decode("utf-8", errors="replace")
        elif isinstance(query_clean, (bytes, bytearray)):
            qc = bytes(query_clean).decode("utf-8", errors="replace")
        else:
            qc = str(query_clean)
        ambient, heldout, info = books.navigate(query_bytes, qc, resp_n, hold_n)
    else:
        raise PermissionError(f"books port is read-only (read/navigate); rejected op={op!r}")
    out_b = bytes(ambient)
    return {
        "ok": True,
        "op": op_norm,
        "bytes": out_b,
        "heldout_len": len(bytes(heldout)),
        "bytes_len": len(out_b),
        "info": dict(info) if isinstance(info, dict) else {},
        "source": str(getattr(books, "source", source or "text")),
    }


@dataclass
class ProtocolTransitionCarrier:
    """V11 empirical Dirichlet transition model mapping (state, port_id, op) -> WeightedDist.

    Untried (state, port_id, op) pairs strictly preserve unexplored_mass == 1.0 so unknown
    operations never collapse to failure / probability zero.
    """

    prior_alpha: float = 1.0
    buckets: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def _bucket_key(state: str, port_id: str, op: str) -> str:
        return f"{state}|{port_id}|{op}"

    def _get_or_create_bucket(self, state: str, port_id: str, op: str) -> dict[str, Any]:
        key = self._bucket_key(state, port_id, op)
        b = self.buckets.get(key)
        if b is None:
            b = {
                "state": str(state),
                "port_id": str(port_id),
                "op": str(op),
                "ok_outcomes": {},
                "defect_count": 0.0,
                "total_count": 0.0,
                "sum_bytes": 0.0,
                "sum_cost_ms": 0.0,
                "sum_info_gain": 0.0,
                "last_stamp": 0,
            }
            self.buckets[key] = b
        return b

    def observe(
        self,
        state: str,
        port_id: str,
        op: str,
        next_state: str,
        *,
        ok: bool = True,
        outcome_kind: str = "ok",
        bytes_len: int = 0,
        cost_ms: float = 0.0,
        stamp: int = 0,
        info_gain: float = 0.0,
        weight: float = 1.0,
    ) -> "ProtocolTransitionCarrier":
        w = max(0.0, float(weight))
        if w <= 0.0:
            return self
        b = self._get_or_create_bucket(state, port_id, op)
        b["total_count"] += w
        b["sum_bytes"] += w * max(0.0, float(bytes_len))
        b["sum_cost_ms"] += w * max(0.0, float(cost_ms))
        b["sum_info_gain"] += w * float(info_gain)
        b["last_stamp"] = max(int(b["last_stamp"]), int(stamp))
        if ok:
            okey = f"{next_state}::{outcome_kind}"
            entry = b["ok_outcomes"].get(okey)
            if entry is None:
                entry = {
                    "next_state": str(next_state),
                    "outcome_kind": str(outcome_kind),
                    "count": 0.0,
                    "sum_bytes": 0.0,
                    "sum_cost_ms": 0.0,
                    "sum_info_gain": 0.0,
                }
                b["ok_outcomes"][okey] = entry
            entry["count"] += w
            entry["sum_bytes"] += w * max(0.0, float(bytes_len))
            entry["sum_cost_ms"] += w * max(0.0, float(cost_ms))
            entry["sum_info_gain"] += w * float(info_gain)
        else:
            b["defect_count"] += w
        return self

    def observe_book_io(
        self,
        *,
        state: str = "idle",
        op: str,
        query_bytes: bytes = b"",
        response_bytes: bytes = b"",
        source: str = "text",
        cost_ms: float = 0.0,
        stamp: int = 0,
    ) -> "ProtocolTransitionCarrier":
        resp_len = len(bytes(response_bytes))
        ok = resp_len > 0
        ig = min(1.0, resp_len / 256.0) if ok else 0.0
        next_state = f"book:{source}" if ok else str(state)
        return self.observe(
            state=state,
            port_id="world:books",
            op=str(op),
            next_state=next_state,
            ok=ok,
            outcome_kind=f"bytes:{source}" if ok else "empty",
            bytes_len=resp_len + len(bytes(query_bytes)),
            cost_ms=cost_ms,
            stamp=stamp,
            info_gain=ig,
        )

    def observe_world_event(
        self,
        event: Any,
        *,
        state: str = "listening",
        cost_ms: float = 0.0,
    ) -> "ProtocolTransitionCarrier":
        producer = str(getattr(event, "producer_id", "world") or "world")
        port_id = producer if ":" in producer else f"world:{producer}"
        meta = dict(getattr(event, "metadata", None) or {})
        op = str(meta.get("op") or ("reply" if getattr(event, "reply_to_action_ids", ()) else "publish"))
        payload = bytes(getattr(event, "payload_bytes", b"") or b"")
        http_status = meta.get("http_status")
        err = meta.get("error")
        offline = bool(meta.get("offline")) or (http_status in (409, 502, 503)) or bool(err)
        ok = (not offline) and len(payload) > 0
        stamp = int(getattr(event, "event_seq", 0) or 0)
        next_state = f"engaged:{producer}" if ok else f"blocked:{http_status or 'offline'}"
        outcome_kind = f"reply:{len(payload)}B" if ok else f"blocked:{http_status or err or 'empty'}"
        return self.observe(
            state=state,
            port_id=port_id,
            op=op,
            next_state=next_state,
            ok=ok,
            outcome_kind=outcome_kind,
            bytes_len=len(payload),
            cost_ms=cost_ms,
            stamp=stamp,
            info_gain=min(1.0, len(payload) / 256.0) if ok else 0.0,
        )

    def predict(self, state: str, port_id: str, op: str) -> WeightedDist:
        key = self._bucket_key(state, port_id, op)
        b = self.buckets.get(key)
        if b is None or float(b.get("total_count", 0.0)) <= 0.0:
            return WeightedDist(atoms=(), defect_mass=0.0, open_mass=0.0, unexplored_mass=1.0)
        total = float(b["total_count"])
        alpha = max(1e-9, float(self.prior_alpha))
        denom = total + alpha
        atoms: list[WeightedAtom] = []
        w_sum = 0.0
        for entry in b["ok_outcomes"].values():
            cnt = float(entry["count"])
            if cnt <= 0.0:
                continue
            w = cnt / denom
            w_sum += w
            atoms.append(
                WeightedAtom(
                    value={
                        "next_state": entry["next_state"],
                        "outcome_kind": entry["outcome_kind"],
                        "port_id": str(port_id),
                        "op": str(op),
                        "mean_bytes": entry["sum_bytes"] / cnt,
                        "mean_cost_ms": entry["sum_cost_ms"] / cnt,
                        "mean_info_gain": entry["sum_info_gain"] / cnt,
                    },
                    weight=w,
                )
            )
        defect_mass = max(0.0, float(b["defect_count"]) / denom)
        unexplored_mass = max(0.0, 1.0 - w_sum - defect_mass)
        return WeightedDist(
            atoms=tuple(atoms),
            defect_mass=defect_mass,
            open_mass=0.0,
            unexplored_mass=unexplored_mass,
        )

    def summary_metadata(self) -> dict[str, Any]:
        total_obs = sum(float(b.get("total_count", 0.0)) for b in self.buckets.values())
        defect_obs = sum(float(b.get("defect_count", 0.0)) for b in self.buckets.values())
        ports = sorted({str(b["port_id"]) for b in self.buckets.values()})
        ops = sorted({str(b["op"]) for b in self.buckets.values()})
        return {
            "bucket_count": len(self.buckets),
            "total_observations": total_obs,
            "defect_observations": defect_obs,
            "ok_rate": 0.0 if total_obs <= 0.0 else (total_obs - defect_obs) / total_obs,
            "ports": ports,
            "ops": ops,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "__proto__": True,
            "prior_alpha": float(self.prior_alpha),
            "buckets": _to_json_safe(self.buckets),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProtocolTransitionCarrier":
        return cls(
            prior_alpha=float(raw.get("prior_alpha", 1.0)),
            buckets=dict(raw.get("buckets") or {}),
        )


def wrap_protocol_closure(
    carrier: ProtocolTransitionCarrier,
    port_id: str,
    op: str,
    *,
    obj_id: str = "lifecore:proto",
    version: int = 1,
    version_refs: tuple[VersionRef, ...] = (),
) -> ClosureVal:
    """Package a learned ProtocolTransitionCarrier into a serializable D_exec ClosureVal."""
    return ClosureVal(
        param="state",
        body=Primitive(
            op_name="protocol_predict",
            args=(Var("__proto_carrier"), Pair(Var("state"), Value((str(port_id), str(op))))),
        ),
        captured_env={"__proto_carrier": carrier},
        version_refs=tuple(version_refs),
        obj_id=str(obj_id),
        version=int(version),
    )


def plan_finish(outcome: Any) -> Value:
    """Terminal step of a composable D_exec process plan."""
    return Value(outcome)


def plan_step(
    var_name: str,
    port_id: str,
    op: str,
    next_term: Term,
    *,
    bind_mode: str = "monadic",
    external: bool = False,
) -> Bind:
    """Compose an open-world step expecting binding `var_name` from `port_id` before `next_term`."""
    eff_port = f"external:{port_id}" if (external and not str(port_id).startswith("external:")) else str(port_id)
    return Bind(
        first_term=Var(str(var_name), port=eff_port),
        var_name=str(var_name),
        next_term=next_term,
        bind_mode=str(bind_mode),
        port=eff_port,
    )


def plan_defer(
    reason: str,
    waiting_var: str,
    port_id: str,
    resume_term: Term,
    *,
    goal: str = "",
    fallback_port: str | None = None,
    captured_env: dict[str, Any] | None = None,
) -> ContinuationVal:
    """Create a serializable ContinuationVal explicitly deferring a plan without losing its goal."""
    return ContinuationVal(
        waiting_var=str(waiting_var),
        waiting_port=str(port_id),
        reason=OutcomeStatus.AWAITING_EXTERNAL,
        suspended_term=resume_term,
        captured_env=dict(captured_env or {}),
        expected_ty=PortValTy(port=str(port_id)),
        provenance={
            "defer_reason": str(reason),
            "goal": str(goal),
            "fallback_port": fallback_port,
        },
    )


@dataclass(frozen=True)
class PlanCommitment:
    """A self-contained resumable plan continuation owned by its process (not a central manager)."""

    goal: str
    continuation: ContinuationVal
    preferred_port: str
    op: str = "contact"
    fallback_ports: tuple[str, ...] = ("world:books", "archive:sqlite")
    status: str = "active"  # "active" | "rerouted" | "deferred" | "completed"
    last_error: str | None = None
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "__plan_commit__": True,
            "goal": str(self.goal),
            "continuation": self.continuation.to_dict(),
            "preferred_port": str(self.preferred_port),
            "op": str(self.op),
            "fallback_ports": list(self.fallback_ports),
            "status": str(self.status),
            "last_error": self.last_error,
            "attempts": int(self.attempts),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PlanCommitment":
        from scripts.ib_local.lifecore_exec import value_from_dict

        cont = value_from_dict(raw["continuation"])
        if not isinstance(cont, ContinuationVal):
            raise TypeError("PlanCommitment.continuation must deserialize to ContinuationVal")
        return cls(
            goal=str(raw["goal"]),
            continuation=cont,
            preferred_port=str(raw["preferred_port"]),
            op=str(raw.get("op", "contact")),
            fallback_ports=tuple(str(p) for p in raw.get("fallback_ports", ("world:books", "archive:sqlite"))),
            status=str(raw.get("status", "active")),
            last_error=raw.get("last_error"),
            attempts=int(raw.get("attempts", 0)),
        )


def _default_op_for_port(spec: OpenPortSpec, requested_op: str) -> str:
    if not spec.capabilities or requested_op in spec.capabilities:
        return requested_op
    if spec.kind == "books" and "read" in spec.capabilities:
        return "read"
    if spec.kind == "archive" and "select" in spec.capabilities:
        return "select"
    return spec.capabilities[0]


def reroute_or_defer_commitment(
    commitment: PlanCommitment,
    schema: OpenInterfaceSchema,
    *,
    http_status: int | None = None,
    error: str | None = None,
    authorized_ports: set[str] | frozenset[str] | None = None,
) -> PlanCommitment:
    """Respond to an external boundary failure (e.g. HTTP 409/502 or offline) without fabricating replies."""
    err_tag = str(error or (f"http_{http_status}" if http_status is not None else "port_unavailable"))
    cont = commitment.continuation
    for fp in commitment.fallback_ports:
        spec = schema.port(fp)
        if spec is None or spec.presence != "present":
            continue
        op_use = _default_op_for_port(spec, commitment.op)
        ok_auth, _ = can_dispatch_port(schema, fp, op_use, authorized_ports=authorized_ports)
        if not ok_auth:
            continue
        new_prov = dict(cont.provenance)
        new_prov.update({
            "goal": commitment.goal,
            "rerouted_from": commitment.preferred_port,
            "reroute_reason": err_tag,
            "rerouted_to": fp,
        })
        new_cont = replace(cont, waiting_port=fp, reason=OutcomeStatus.AWAITING_EXTERNAL, provenance=new_prov)
        return PlanCommitment(
            goal=commitment.goal,
            continuation=new_cont,
            preferred_port=fp,
            op=op_use,
            fallback_ports=commitment.fallback_ports,
            status="rerouted",
            last_error=err_tag,
            attempts=commitment.attempts + 1,
        )

    defer_cont = plan_defer(
        err_tag,
        cont.waiting_var,
        commitment.preferred_port,
        cont.suspended_term if cont.suspended_term is not None else Value({"goal": commitment.goal}),
        goal=commitment.goal,
        fallback_port=None,
        captured_env=cont.captured_env,
    )
    return PlanCommitment(
        goal=commitment.goal,
        continuation=defer_cont,
        preferred_port=commitment.preferred_port,
        op=commitment.op,
        fallback_ports=commitment.fallback_ports,
        status="deferred",
        last_error=err_tag,
        attempts=commitment.attempts + 1,
    )


def compare_open_candidates(
    candidates: Iterable[dict[str, Any]],
    schema: OpenInterfaceSchema,
    *,
    protocol: ProtocolTransitionCarrier | None = None,
    state: str = "listening",
    authorized_ports: set[str] | frozenset[str] | None = None,
    exploration_weight: float = 0.0,
    defect_penalty_weight: float = 1.0,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """V13 single-equation scorer comparing internal realizations and open-world ports uniformly."""
    ranked_pairs: list[tuple[dict[str, Any], float]] = []
    for cand in candidates:
        c = dict(cand)
        port_id = str(c.get("port_id", "body:slow_weights"))
        op = str(c.get("op", c.get("action", "predict")))
        cand_state = str(c.get("state", state))
        allow_cached = bool(c.get("allow_away_cached", False))

        ok_auth, auth_reason = can_dispatch_port(
            schema,
            port_id,
            op,
            authorized_ports=authorized_ports,
            allow_away_cached=allow_cached,
        )
        local_feasible = bool(c.get("feasible", True))
        feasible = bool(ok_auth and local_feasible)

        dist = c.get("dist")
        if not isinstance(dist, WeightedDist) and protocol is not None:
            dist = protocol.predict(cand_state, port_id, op)

        unexplored_mass = float(c.get("unexplored_mass", dist.unexplored_mass if isinstance(dist, WeightedDist) else 0.0))
        defect_mass = float(c.get("defect_mass", dist.defect_mass if isinstance(dist, WeightedDist) else 0.0))

        ev_gain = float(c.get("value_gain", 0.0))
        if ev_gain == 0.0 and isinstance(dist, WeightedDist) and dist.atoms:
            ev_gain = sum(
                float(a.weight) * float(a.value.get("mean_info_gain", 0.0) if isinstance(a.value, dict) else 0.0)
                for a in dist.atoms
            )
        cost = float(c.get("cost", 0.0))
        extra_penalty = float(c.get("veto_penalty", 0.0))
        risk_penalty = defect_penalty_weight * defect_mass + extra_penalty
        explore_bonus = float(exploration_weight) * unexplored_mass

        if feasible:
            score = ev_gain + explore_bonus - cost - risk_penalty
        else:
            score = -math.inf

        scored = dict(
            c,
            port_id=port_id,
            op=op,
            feasible=feasible,
            auth_ok=ok_auth,
            auth_reason=auth_reason,
            unexplored_mass=round(unexplored_mass, 6),
            defect_mass=round(defect_mass, 6),
            value_gain=round(ev_gain, 6),
            cost=round(cost, 6),
            risk_penalty=round(risk_penalty, 6),
            net_score=(round(score, 8) if math.isfinite(score) else -math.inf),
        )
        ranked_pairs.append((scored, score))

    ranked_pairs.sort(
        key=lambda pair: (
            1 if pair[0]["feasible"] else 0,
            float(pair[1]) if math.isfinite(float(pair[1])) else -1e30,
            -int(pair[0].get("tie_order", 0)),
        ),
        reverse=True,
    )
    ranked = [p[0] for p in ranked_pairs]
    best = next((r for r in ranked if r["feasible"]), None)
    return best, ranked


def observe_consumed_batch(engine: Any, adapter: Any, consumed_events: Iterable[Any]) -> OpenInterfaceSchema | None:
    """Update engine._r4_interface and engine._r4_protocol from genuinely consumed receive events."""
    events_list = list(consumed_events)
    if engine is None:
        return None
    store = getattr(adapter, "store", None)
    books = getattr(getattr(adapter, "port", None), "books", None) or getattr(engine, "_books", None)
    archive = getattr(getattr(engine, "model", None), "_causal_archive", None)

    iface = getattr(engine, "_r4_interface", None)
    if not isinstance(iface, OpenInterfaceSchema):
        iface = build_interface_from_world(store, books=books, archive=archive)
    if events_list:
        iface = discover_ports_from_events(iface, events_list)
    engine._r4_interface = iface

    proto = getattr(engine, "_r4_protocol", None)
    if not isinstance(proto, ProtocolTransitionCarrier):
        proto = ProtocolTransitionCarrier()
        engine._r4_protocol = proto
    for ev in events_list:
        proto.observe_world_event(ev)
    return iface
