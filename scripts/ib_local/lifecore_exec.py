"""Native higher-order finite executable causal core (S01 D_exec).

Implements serializable first-class closures, explicit partiality / budget /
falsification statuses, shared-variable bind semantics, distinguished mixture vs.
consensus Weighted combinators, four-axis object lifecycles, PINNED vs. TRACKING
VersionRefs, and first-class EditSpec change values (preparing S02 L:(X,E)->T(dX)).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
import time
from typing import Any, Callable

import torch


class OutcomeStatus(str, Enum):
    OK = "ok"
    OPEN_PREMISE = "open_premise"
    PARTIAL_FAILURE = "partial_failure"
    FALSIFIED_PREMISE = "falsified_premise"
    BUDGET_EXHAUSTED = "budget_exhausted"
    AWAITING_EXTERNAL = "awaiting_external"


@dataclass(frozen=True)
class ResourceSpend:
    eval_steps: int = 0
    tensor_ops: int = 0
    bytes_read: int = 0
    wall_ms: float = 0.0

    def __add__(self, other: ResourceSpend) -> ResourceSpend:
        return ResourceSpend(
            eval_steps=self.eval_steps + other.eval_steps,
            tensor_ops=self.tensor_ops + other.tensor_ops,
            bytes_read=self.bytes_read + other.bytes_read,
            wall_ms=self.wall_ms + other.wall_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_steps": self.eval_steps,
            "tensor_ops": self.tensor_ops,
            "bytes_read": self.bytes_read,
            "wall_ms": self.wall_ms,
        }


@dataclass
class Budget:
    max_steps: int = 256
    max_tensor_ops: int = 65536
    remaining_steps: int | None = None
    remaining_tensor_ops: int | None = None

    def __post_init__(self):
        if self.remaining_steps is None:
            self.remaining_steps = int(self.max_steps)
        if self.remaining_tensor_ops is None:
            self.remaining_tensor_ops = int(self.max_tensor_ops)

    def try_step(self) -> bool:
        if self.remaining_steps <= 0:
            return False
        self.remaining_steps -= 1
        return True

    def try_tensor(self, ops: int = 1) -> bool:
        if self.remaining_tensor_ops < ops:
            return False
        self.remaining_tensor_ops -= ops
        return True


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecType:
    kind = "exec_type"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True)
class ScalarTy(ExecType):
    kind = "scalar"


@dataclass(frozen=True)
class TensorTy(ExecType):
    shape: tuple[int | None, ...] = ()
    coord_version: int = 1
    kind = "tensor"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "shape": list(self.shape), "coord_version": self.coord_version}


@dataclass(frozen=True)
class PortValTy(ExecType):
    port: str = ""
    kind = "port_val"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "port": self.port}


@dataclass(frozen=True)
class ProdTy(ExecType):
    left: ExecType = field(default_factory=ScalarTy)
    right: ExecType = field(default_factory=ScalarTy)
    kind = "prod"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "left": self.left.to_dict(), "right": self.right.to_dict()}


@dataclass(frozen=True)
class ArrowTy(ExecType):
    dom: ExecType = field(default_factory=ScalarTy)
    cod: ExecType = field(default_factory=ScalarTy)
    effects: tuple[str, ...] = ()
    kind = "arrow"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dom": self.dom.to_dict(),
            "cod": self.cod.to_dict(),
            "effects": list(self.effects),
        }


@dataclass(frozen=True)
class DistTy(ExecType):
    inner: ExecType = field(default_factory=ScalarTy)
    partial: bool = True
    kind = "dist"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "inner": self.inner.to_dict(), "partial": self.partial}


@dataclass(frozen=True)
class EditTy(ExecType):
    source_kind: str = "any"
    target_kind: str = "any"
    kind = "edit"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "source_kind": self.source_kind, "target_kind": self.target_kind}


def type_from_dict(raw: dict[str, Any] | None) -> ExecType | None:
    if raw is None:
        return None
    k = raw["kind"]
    if k == "scalar":
        return ScalarTy()
    if k == "tensor":
        return TensorTy(shape=tuple(raw.get("shape", ())), coord_version=int(raw.get("coord_version", 1)))
    if k == "port_val":
        return PortValTy(port=str(raw.get("port", "")))
    if k == "prod":
        return ProdTy(left=type_from_dict(raw["left"]) or ScalarTy(), right=type_from_dict(raw["right"]) or ScalarTy())
    if k == "arrow":
        return ArrowTy(
            dom=type_from_dict(raw["dom"]) or ScalarTy(),
            cod=type_from_dict(raw["cod"]) or ScalarTy(),
            effects=tuple(raw.get("effects", ())),
        )
    if k == "dist":
        return DistTy(inner=type_from_dict(raw["inner"]) or ScalarTy(), partial=bool(raw.get("partial", True)))
    if k == "edit":
        return EditTy(source_kind=str(raw.get("source_kind", "any")), target_kind=str(raw.get("target_kind", "any")))
    raise ValueError(f"unknown ExecType kind: {k}")


# ---------------------------------------------------------------------------
# Version references, four-axis lifecycle, first-class edits, closures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VersionRef:
    obj_id: str
    version: int
    pin_mode: str = "tracking"  # "tracking" | "pinned"

    def to_dict(self) -> dict[str, Any]:
        return {"__vref__": True, "obj_id": self.obj_id, "version": int(self.version), "pin_mode": self.pin_mode}


@dataclass(frozen=True)
class LifecycleState:
    support_state: str = "supported"  # supported | scoped | falsified | unverified_legacy_revoked
    call_worth: str = "callable"  # callable | deferred_uneconomical
    residency: str = "hot"  # hot | warm | dormant
    legacy_status: str | None = None
    reversal_count: int = 0
    parent_refs: tuple[VersionRef, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "support_state": self.support_state,
            "call_worth": self.call_worth,
            "residency": self.residency,
            "legacy_status": self.legacy_status,
            "reversal_count": int(self.reversal_count),
            "parent_refs": [r.to_dict() for r in self.parent_refs],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LifecycleState:
        return cls(
            support_state=str(raw.get("support_state", "supported")),
            call_worth=str(raw.get("call_worth", "callable")),
            residency=str(raw.get("residency", "hot")),
            legacy_status=raw.get("legacy_status"),
            reversal_count=int(raw.get("reversal_count", 0)),
            parent_refs=tuple(
                VersionRef(r["obj_id"], int(r["version"]), str(r.get("pin_mode", "tracking")))
                for r in raw.get("parent_refs", ())
            ),
        )


@dataclass(frozen=True)
class EditSpec:
    target_id: str
    source_version: int
    edit_kind: str  # replace_body | refine_guard | update_env | rebind_parent | migrate_interface | update_lifecycle
    payload: dict[str, Any] = field(default_factory=dict)
    transport: dict[str, Any] | None = None
    preconditions: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "__edit__": True,
            "target_id": self.target_id,
            "source_version": int(self.source_version),
            "edit_kind": self.edit_kind,
            "payload": value_to_dict(self.payload),
            "transport": None if self.transport is None else value_to_dict(self.transport),
            "preconditions": None if self.preconditions is None else value_to_dict(self.preconditions),
        }


@dataclass(frozen=True)
class ClosureVal:
    """First-class serializable closure (AST + captured env + VersionRefs; zero Python IDs)."""

    param: str
    body: Term
    captured_env: dict[str, Any] = field(default_factory=dict)
    version_refs: tuple[VersionRef, ...] = ()
    obj_id: str | None = None
    version: int = 1
    param_ty: ExecType | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "__closure__": True,
            "param": self.param,
            "body": self.body.to_dict(),
            "captured_env": {k: value_to_dict(v) for k, v in self.captured_env.items()},
            "version_refs": [r.to_dict() for r in self.version_refs],
            "obj_id": self.obj_id,
            "version": int(self.version),
            "param_ty": None if self.param_ty is None else self.param_ty.to_dict(),
        }


# ---------------------------------------------------------------------------
# Serializable AST Terms
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Term:
    kind = "Term"

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class Value(Term):
    data: Any
    ty: ExecType | None = None
    kind = "Value"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "data": value_to_dict(self.data),
            "ty": None if self.ty is None else self.ty.to_dict(),
        }


@dataclass(frozen=True)
class Var(Term):
    name: str
    port: str | None = None
    kind = "Var"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "port": self.port}


@dataclass(frozen=True)
class Pair(Term):
    left: Term
    right: Term
    kind = "Pair"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "left": self.left.to_dict(), "right": self.right.to_dict()}


@dataclass(frozen=True)
class Project(Term):
    pair_term: Term
    index: int
    kind = "Project"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "pair_term": self.pair_term.to_dict(), "index": int(self.index)}


@dataclass(frozen=True)
class Lambda(Term):
    param: str
    body: Term
    param_ty: ExecType | None = None
    version_refs: tuple[VersionRef, ...] = ()
    capture_keys: tuple[str, ...] | None = None
    kind = "Lambda"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "param": self.param,
            "body": self.body.to_dict(),
            "param_ty": None if self.param_ty is None else self.param_ty.to_dict(),
            "version_refs": [r.to_dict() for r in self.version_refs],
            "capture_keys": None if self.capture_keys is None else list(self.capture_keys),
        }


@dataclass(frozen=True)
class Apply(Term):
    fn_term: Term
    arg_term: Term
    kind = "Apply"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "fn_term": self.fn_term.to_dict(), "arg_term": self.arg_term.to_dict()}


@dataclass(frozen=True)
class Guard(Term):
    pred_term: Term
    then_term: Term
    else_term: Term | None = None
    kind = "Guard"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pred_term": self.pred_term.to_dict(),
            "then_term": self.then_term.to_dict(),
            "else_term": None if self.else_term is None else self.else_term.to_dict(),
        }


@dataclass(frozen=True)
class Weighted(Term):
    arms: tuple[Term, ...]
    weights_term: Term
    mode: str = "mixture"  # "mixture" | "consensus"
    reconciler_op: str = "consensus_reconcile"
    continuation_term: Term | None = None
    kind = "Weighted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "arms": [a.to_dict() for a in self.arms],
            "weights_term": self.weights_term.to_dict(),
            "mode": self.mode,
            "reconciler_op": self.reconciler_op,
            "continuation_term": None if self.continuation_term is None else self.continuation_term.to_dict(),
        }


@dataclass(frozen=True)
class Bind(Term):
    first_term: Term
    var_name: str
    next_term: Term
    bind_mode: str = "monadic"  # "monadic" | "preserve_prior"
    port: str | None = None
    kind = "Bind"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "first_term": self.first_term.to_dict(),
            "var_name": self.var_name,
            "next_term": self.next_term.to_dict(),
            "bind_mode": self.bind_mode,
            "port": self.port,
        }


@dataclass(frozen=True)
class BoundedLoop(Term):
    step_lambda: Term
    init_term: Term
    items_term: Term
    max_steps: int = 128
    kind = "BoundedLoop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "step_lambda": self.step_lambda.to_dict(),
            "init_term": self.init_term.to_dict(),
            "items_term": self.items_term.to_dict(),
            "max_steps": int(self.max_steps),
        }


@dataclass(frozen=True)
class Primitive(Term):
    op_name: str
    args: tuple[Term, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    contract_version: int = 1
    kind = "Primitive"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "op_name": self.op_name,
            "args": [a.to_dict() for a in self.args],
            "params": value_to_dict(self.params),
            "contract_version": int(self.contract_version),
        }


def value_to_dict(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Term):
        return {"__term__": True, "term": val.to_dict()}
    if isinstance(val, (ClosureVal, VersionRef, EditSpec)):
        return val.to_dict()
    if isinstance(val, LifecycleState):
        return {"__lifecycle__": True, **val.to_dict()}
    if isinstance(val, ExecType):
        return {"__exectype__": True, **val.to_dict()}
    if torch.is_tensor(val):
        return {
            "__tensor__": True,
            "dtype": str(val.dtype).replace("torch.", ""),
            "shape": list(val.shape),
            "data": val.detach().cpu().tolist(),
        }
    if isinstance(val, tuple):
        return {"__tuple__": [value_to_dict(x) for x in val]}
    if isinstance(val, list):
        return [value_to_dict(x) for x in val]
    if isinstance(val, dict):
        return {str(k): value_to_dict(v) for k, v in val.items()}
    raise TypeError(f"non-serializable D_exec value of type {type(val).__name__}")


def value_from_dict(raw: Any) -> Any:
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [value_from_dict(x) for x in raw]
    if isinstance(raw, dict):
        if raw.get("__term__"):
            return term_from_dict(raw["term"])
        if raw.get("__vref__"):
            return VersionRef(str(raw["obj_id"]), int(raw["version"]), str(raw.get("pin_mode", "tracking")))
        if raw.get("__lifecycle__"):
            return LifecycleState.from_dict(raw)
        if raw.get("__exectype__"):
            return type_from_dict(raw)
        if raw.get("__edit__"):
            return EditSpec(
                target_id=str(raw["target_id"]),
                source_version=int(raw["source_version"]),
                edit_kind=str(raw["edit_kind"]),
                payload=value_from_dict(raw.get("payload", {})),
                transport=value_from_dict(raw.get("transport")),
                preconditions=value_from_dict(raw.get("preconditions")),
            )
        if raw.get("__closure__"):
            return ClosureVal(
                param=str(raw["param"]),
                body=term_from_dict(raw["body"]),
                captured_env={k: value_from_dict(v) for k, v in raw.get("captured_env", {}).items()},
                version_refs=tuple(value_from_dict(r) for r in raw.get("version_refs", ())),
                obj_id=raw.get("obj_id"),
                version=int(raw.get("version", 1)),
                param_ty=type_from_dict(raw.get("param_ty")),
            )
        if raw.get("__tensor__"):
            dtype = getattr(torch, str(raw.get("dtype", "float32")))
            return torch.tensor(raw["data"], dtype=dtype)
        if "__tuple__" in raw and len(raw) == 1:
            return tuple(value_from_dict(x) for x in raw["__tuple__"])
        return {k: value_from_dict(v) for k, v in raw.items()}
    return raw


def term_from_dict(raw: dict[str, Any]) -> Term:
    kind = raw["kind"]
    if kind == "Value":
        return Value(data=value_from_dict(raw["data"]), ty=type_from_dict(raw.get("ty")))
    if kind == "Var":
        return Var(name=str(raw["name"]), port=raw.get("port"))
    if kind == "Pair":
        return Pair(left=term_from_dict(raw["left"]), right=term_from_dict(raw["right"]))
    if kind == "Project":
        return Project(pair_term=term_from_dict(raw["pair_term"]), index=int(raw["index"]))
    if kind == "Lambda":
        ck = raw.get("capture_keys")
        return Lambda(
            param=str(raw["param"]),
            body=term_from_dict(raw["body"]),
            param_ty=type_from_dict(raw.get("param_ty")),
            version_refs=tuple(value_from_dict(r) for r in raw.get("version_refs", ())),
            capture_keys=None if ck is None else tuple(str(x) for x in ck),
        )
    if kind == "Apply":
        return Apply(fn_term=term_from_dict(raw["fn_term"]), arg_term=term_from_dict(raw["arg_term"]))
    if kind == "Guard":
        et = raw.get("else_term")
        return Guard(
            pred_term=term_from_dict(raw["pred_term"]),
            then_term=term_from_dict(raw["then_term"]),
            else_term=None if et is None else term_from_dict(et),
        )
    if kind == "Weighted":
        ct = raw.get("continuation_term")
        return Weighted(
            arms=tuple(term_from_dict(a) for a in raw["arms"]),
            weights_term=term_from_dict(raw["weights_term"]),
            mode=str(raw.get("mode", "mixture")),
            reconciler_op=str(raw.get("reconciler_op", "consensus_reconcile")),
            continuation_term=None if ct is None else term_from_dict(ct),
        )
    if kind == "Bind":
        return Bind(
            first_term=term_from_dict(raw["first_term"]),
            var_name=str(raw["var_name"]),
            next_term=term_from_dict(raw["next_term"]),
            bind_mode=str(raw.get("bind_mode", "monadic")),
            port=raw.get("port"),
        )
    if kind == "BoundedLoop":
        return BoundedLoop(
            step_lambda=term_from_dict(raw["step_lambda"]),
            init_term=term_from_dict(raw["init_term"]),
            items_term=term_from_dict(raw["items_term"]),
            max_steps=int(raw.get("max_steps", 128)),
        )
    if kind == "Primitive":
        return Primitive(
            op_name=str(raw["op_name"]),
            args=tuple(term_from_dict(a) for a in raw.get("args", ())),
            params=value_from_dict(raw.get("params", {})),
            contract_version=int(raw.get("contract_version", 1)),
        )
    raise ValueError(f"unknown Term kind: {kind}")


# ---------------------------------------------------------------------------
# Versioned Object Store & Edit Application (S01 -> S02 foundation)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LifecoreObject:
    obj_id: str
    version: int
    closure: ClosureVal
    lifecycle: LifecycleState = field(default_factory=LifecycleState)
    metadata: dict[str, Any] = field(default_factory=dict)


class LifecoreStore:
    """In-memory versioned store for Closures + 4-axis Lifecycles + PINNED snapshots."""

    def __init__(self):
        self.records: dict[str, LifecoreObject] = {}
        self.history: dict[tuple[str, int], LifecoreObject] = {}

    def register(
        self,
        obj_id: str,
        closure: ClosureVal,
        *,
        lifecycle: LifecycleState | None = None,
        version: int = 1,
        metadata: dict[str, Any] | None = None,
    ) -> LifecoreObject:
        lc = lifecycle or LifecycleState()
        bound_closure = replace(closure, obj_id=obj_id, version=int(version))
        obj = LifecoreObject(
            obj_id=obj_id,
            version=int(version),
            closure=bound_closure,
            lifecycle=lc,
            metadata=dict(metadata or {}),
        )
        self.records[obj_id] = obj
        self.history[(obj_id, int(version))] = obj
        return obj

    def resolve(
        self, ref: VersionRef, *, strict_legacy_revocation: bool = True
    ) -> tuple[LifecoreObject | None, OutcomeStatus]:
        if ref.pin_mode == "pinned":
            snap = self.history.get((ref.obj_id, int(ref.version)))
            if snap is None:
                cur = self.records.get(ref.obj_id)
                if cur is not None and cur.version == int(ref.version):
                    snap = cur
            if snap is None:
                return None, OutcomeStatus.OPEN_PREMISE
            return snap, OutcomeStatus.OK

        # TRACKING mode follows the live epistemic head.
        cur = self.records.get(ref.obj_id)
        if cur is None:
            return None, OutcomeStatus.OPEN_PREMISE
        lc = cur.lifecycle
        if lc.support_state == "falsified":
            return cur, OutcomeStatus.FALSIFIED_PREMISE
        if strict_legacy_revocation and lc.legacy_status == "revoked":
            return cur, OutcomeStatus.FALSIFIED_PREMISE
        # Economic deferral (call_worth) or cold storage (residency) NEVER silently falsifies truth!
        return cur, OutcomeStatus.OK


def apply_edit(store: LifecoreStore, edit: EditSpec) -> LifecoreObject:
    """Apply a versioned structural/env/lifecycle EditSpec without overwriting PINNED history."""
    cur = store.records.get(edit.target_id)
    if cur is None:
        raise KeyError(f"unknown target_id in EditSpec: {edit.target_id}")
    if int(edit.source_version) != int(cur.version):
        raise ValueError(
            f"version mismatch on {edit.target_id}: expected {cur.version}, got {edit.source_version}"
        )
    if edit.preconditions:
        req_support = edit.preconditions.get("support_state")
        if req_support is not None and cur.lifecycle.support_state != req_support:
            raise ValueError(f"precondition failed: support_state={cur.lifecycle.support_state}")

    cl = cur.closure
    lc = cur.lifecycle
    p = edit.payload
    if edit.edit_kind == "replace_body":
        raw_body = p["body"]
        new_body = raw_body if isinstance(raw_body, Term) else term_from_dict(raw_body)
        cl = replace(cl, param=str(p.get("param", cl.param)), body=new_body)
    elif edit.edit_kind == "refine_guard":
        raw_pred = p["predicate"]
        pred = raw_pred if isinstance(raw_pred, Term) else term_from_dict(raw_pred)
        else_raw = p.get("else_term")
        else_t = (
            None
            if else_raw is None
            else (else_raw if isinstance(else_raw, Term) else term_from_dict(else_raw))
        )
        cl = replace(cl, body=Guard(pred_term=pred, then_term=cl.body, else_term=else_t))
        lc = replace(lc, support_state=str(p.get("support_state", "scoped")))
    elif edit.edit_kind == "update_env":
        new_env = dict(cl.captured_env)
        for k, v in dict(p.get("updates", {})).items():
            new_env[k] = v
        cl = replace(cl, captured_env=new_env)
    elif edit.edit_kind == "rebind_parent":
        refs = tuple(
            r if isinstance(r, VersionRef) else value_from_dict(r)
            for r in p.get("version_refs", cl.version_refs)
        )
        cl = replace(cl, version_refs=refs)
        lc = replace(lc, parent_refs=refs)
    elif edit.edit_kind == "migrate_interface":
        wrapper_param = str(p.get("wrapper_param", cl.param))
        in_map_raw = p.get("input_adapter")
        out_map_raw = p.get("output_adapter")
        in_term = (
            Var(wrapper_param)
            if in_map_raw is None
            else (in_map_raw if isinstance(in_map_raw, Term) else term_from_dict(in_map_raw))
        )
        call_inner = Apply(Value(replace(cl, version=cur.version)), in_term)
        if out_map_raw is None:
            new_body = call_inner
        else:
            out_term = out_map_raw if isinstance(out_map_raw, Term) else term_from_dict(out_map_raw)
            new_body = Bind(call_inner, str(p.get("out_var", "_inner_out")), out_term, bind_mode="monadic")
        cl = replace(cl, param=wrapper_param, body=new_body)
    elif edit.edit_kind == "update_lifecycle":
        lc = replace(
            lc,
            support_state=str(p.get("support_state", lc.support_state)),
            call_worth=str(p.get("call_worth", lc.call_worth)),
            residency=str(p.get("residency", lc.residency)),
            legacy_status=p.get("legacy_status", lc.legacy_status),
            reversal_count=int(p.get("reversal_count", lc.reversal_count)),
        )
    else:
        raise ValueError(f"unknown edit_kind: {edit.edit_kind}")

    new_version = int(cur.version) + 1
    return store.register(edit.target_id, cl, lifecycle=lc, version=new_version, metadata=cur.metadata)


# ---------------------------------------------------------------------------
# Evaluator + PrimitiveRegistry
# ---------------------------------------------------------------------------
class PrimitiveRegistry:
    def __init__(self):
        self._ops: dict[str, Callable[..., Any]] = {}
        self.register_defaults()

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        self._ops[str(name)] = fn

    def clone(self) -> PrimitiveRegistry:
        reg = PrimitiveRegistry.__new__(PrimitiveRegistry)
        reg._ops = dict(self._ops)
        return reg

    def call(self, name: str, args: tuple[Any, ...], params: dict[str, Any]) -> Any:
        fn = self._ops.get(name)
        if fn is None:
            raise KeyError(f"unregistered D_exec primitive: {name}")
        return fn(*args, **params) if params else fn(*args)

    def register_defaults(self) -> None:
        self.register("get", lambda obj, key, default=None: obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default))
        self.register("eq", lambda a, b: bool(a == b))
        self.register("lt", lambda a, b: bool(a < b))
        self.register("gt", lambda a, b: bool(a > b))
        self.register("ge", lambda a, b: bool(a >= b))
        self.register("and", lambda a, b: bool(a) and bool(b))
        self.register("or", lambda a, b: bool(a) or bool(b))
        self.register("not", lambda a: not bool(a))
        self.register("add", lambda a, b: a + b)
        self.register("sub", lambda a, b: a - b)
        self.register("mul", lambda a, b: a * b)
        self.register("neg", lambda a: -a)
        self.register("norm", lambda t: float(t.norm().item()) if torch.is_tensor(t) else abs(float(t)))
        self.register("tensor_gt", lambda t, idx, thr: bool(float(t.reshape(-1)[int(idx)].item()) > float(thr)))
        self.register("emit_dict", lambda **kw: dict(kw))
        self.register(
            "make_edit",
            lambda target_id, source_version, edit_kind, payload: EditSpec(
                target_id=str(target_id),
                source_version=int(source_version),
                edit_kind=str(edit_kind),
                payload=dict(payload),
            ),
        )
        self.register(
            "consensus_reconcile",
            lambda arms, weights, use_coordinate=False: _default_consensus_reconcile(arms, weights, bool(use_coordinate)),
        )


def _default_consensus_reconcile(arms: tuple[Any, ...], weights: Any, use_coordinate: bool) -> dict[str, Any]:
    if use_coordinate:
        from scripts.ib_local.joint_successor import coordinate
        return coordinate(arms, weights)
    from scripts.ib_local.joint_relation_update import overlap_consensus
    return overlap_consensus(arms, weights)


@dataclass
class EvalResult:
    outcome: Any
    status: OutcomeStatus
    continuation: Any = None
    trace: tuple[tuple[str, Any], ...] = ()
    spent: ResourceSpend = field(default_factory=ResourceSpend)
    failure_mass: float = 0.0


def _as_bool_scalar(val: Any) -> bool:
    if torch.is_tensor(val):
        if val.numel() == 1:
            return bool(val.item())
        return bool(val.any().item())
    return bool(val)


def _mix_arm_outcomes(outcomes: list[Any], rel_weights: list[float]) -> Any:
    """Mix weighted distribution/tensor/scalar outcomes, keeping between-arm disagreement variance."""
    if len(outcomes) == 1:
        return outcomes[0]
    first = outcomes[0]
    if isinstance(first, dict) and "mean" in first:
        mean = sum(w * o["mean"] for w, o in zip(rel_weights, outcomes))
        mixed = dict(first, mean=mean)
        if "scale2" in first:
            var = sum(w * (o["scale2"] + (o["mean"] - mean).square()) for w, o in zip(rel_weights, outcomes))
            mixed["scale2"] = var
        if "value" in first and first["value"] is not None:
            mixed["value"] = sum(w * o["value"] for w, o in zip(rel_weights, outcomes))
        if "packet" in first and isinstance(first["packet"], dict):
            packets = [o["packet"] for o in outcomes]
            pkt = dict(packets[0])
            if "slots" in pkt:
                pkt["slots"] = torch.cat([p["slots"] for p in packets], -1)
            if "weights" in pkt:
                pkt["weights"] = torch.cat([w * p["weights"] for w, p in zip(rel_weights, packets)], -1)
            if "support" in pkt:
                sup = packets[0]["support"]
                for p in packets[1:]:
                    sup = sup | p["support"]
                pkt["support"] = sup
            mixed["packet"] = pkt
        return mixed
    if torch.is_tensor(first) or isinstance(first, (int, float)):
        return sum(w * o for w, o in zip(rel_weights, outcomes))
    return {"arms": outcomes, "weights": rel_weights}


def eval_term(
    term: Term,
    env: dict[str, Any] | None = None,
    *,
    primitives: PrimitiveRegistry | None = None,
    store: LifecoreStore | None = None,
    budget: Budget | None = None,
    strict_legacy_revocation: bool = True,
) -> EvalResult:
    """Evaluate a D_exec term under explicit resource budget, provenance, and partiality."""
    t0 = time.perf_counter()
    work_env = dict(env or {})
    reg = primitives if primitives is not None else PrimitiveRegistry()
    bgt = budget if budget is not None else Budget()
    trace: list[tuple[str, Any]] = []

    if not bgt.try_step():
        return EvalResult(
            outcome=None,
            status=OutcomeStatus.BUDGET_EXHAUSTED,
            spent=ResourceSpend(eval_steps=0, wall_ms=(time.perf_counter() - t0) * 1000.0),
        )

    def _finish(res: EvalResult) -> EvalResult:
        dt = (time.perf_counter() - t0) * 1000.0
        return replace(res, spent=res.spent + ResourceSpend(eval_steps=1, wall_ms=dt))

    if isinstance(term, Value):
        return _finish(EvalResult(outcome=term.data, status=OutcomeStatus.OK))

    if isinstance(term, Var):
        if term.name not in work_env:
            return _finish(EvalResult(outcome={"open_var": term.name, "port": term.port}, status=OutcomeStatus.OPEN_PREMISE))
        return _finish(EvalResult(outcome=work_env[term.name], status=OutcomeStatus.OK))

    if isinstance(term, Pair):
        lres = eval_term(term.left, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        if lres.status != OutcomeStatus.OK:
            return _finish(lres)
        rres = eval_term(term.right, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(lres.trace)
        trace.extend(rres.trace)
        spent = lres.spent + rres.spent
        if rres.status != OutcomeStatus.OK:
            return _finish(replace(rres, trace=tuple(trace), spent=spent))
        return _finish(EvalResult(outcome=(lres.outcome, rres.outcome), status=OutcomeStatus.OK, trace=tuple(trace), spent=spent))

    if isinstance(term, Project):
        pres = eval_term(term.pair_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        if pres.status != OutcomeStatus.OK:
            return _finish(pres)
        return _finish(EvalResult(outcome=pres.outcome[term.index], status=OutcomeStatus.OK, trace=pres.trace, spent=pres.spent))

    if isinstance(term, Lambda):
        keys = work_env.keys() if term.capture_keys is None else (k for k in term.capture_keys if k in work_env)
        captured = {}
        for k in keys:
            if k == term.param:
                continue
            v = work_env[k]
            try:
                value_to_dict(v)
                captured[k] = v
            except TypeError:
                pass
        closure = ClosureVal(
            param=term.param,
            body=term.body,
            captured_env=captured,
            version_refs=term.version_refs,
            param_ty=term.param_ty,
        )
        return _finish(EvalResult(outcome=closure, status=OutcomeStatus.OK))

    if isinstance(term, Apply):
        fres = eval_term(term.fn_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        if fres.status != OutcomeStatus.OK:
            return _finish(fres)
        fn_val = fres.outcome
        spent = fres.spent
        trace.extend(fres.trace)
        if isinstance(fn_val, VersionRef):
            if store is None:
                return _finish(EvalResult(outcome={"unresolved_ref": fn_val}, status=OutcomeStatus.OPEN_PREMISE, trace=tuple(trace), spent=spent))
            obj, rstatus = store.resolve(fn_val, strict_legacy_revocation=strict_legacy_revocation)
            if rstatus != OutcomeStatus.OK or obj is None:
                return _finish(EvalResult(outcome={"blocked_ref": fn_val.to_dict()}, status=rstatus, trace=tuple(trace), spent=spent))
            fn_val = obj.closure
        if not isinstance(fn_val, ClosureVal):
            raise TypeError(f"Apply expected ClosureVal or VersionRef, got {type(fn_val).__name__}")
        # Verify parent/dependency VersionRefs before executing body
        for ref in fn_val.version_refs:
            if store is None:
                return _finish(EvalResult(outcome={"unresolved_ref": ref}, status=OutcomeStatus.OPEN_PREMISE, trace=tuple(trace), spent=spent))
            _, rstatus = store.resolve(ref, strict_legacy_revocation=strict_legacy_revocation)
            if rstatus != OutcomeStatus.OK:
                return _finish(EvalResult(outcome={"blocked_parent": ref.to_dict(), "obj_id": fn_val.obj_id}, status=rstatus, trace=tuple(trace), spent=spent))

        ares = eval_term(term.arg_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        spent = spent + ares.spent
        trace.extend(ares.trace)
        if ares.status != OutcomeStatus.OK:
            return _finish(replace(ares, trace=tuple(trace), spent=spent))

        call_env = dict(work_env)
        call_env.update(fn_val.captured_env)
        call_env[fn_val.param] = ares.outcome
        bres = eval_term(fn_val.body, call_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(bres.trace)
        return _finish(replace(bres, trace=tuple(trace), spent=spent + bres.spent))

    if isinstance(term, Guard):
        pres = eval_term(term.pred_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(pres.trace)
        if pres.status != OutcomeStatus.OK:
            return _finish(replace(pres, trace=tuple(trace)))
        if _as_bool_scalar(pres.outcome):
            tres = eval_term(term.then_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
            trace.extend(tres.trace)
            return _finish(replace(tres, trace=tuple(trace), spent=pres.spent + tres.spent))
        if term.else_term is not None:
            eres = eval_term(term.else_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
            trace.extend(eres.trace)
            return _finish(replace(eres, trace=tuple(trace), spent=pres.spent + eres.spent))
        return _finish(EvalResult(outcome=None, status=OutcomeStatus.PARTIAL_FAILURE, trace=tuple(trace), spent=pres.spent, failure_mass=1.0))

    if isinstance(term, Bind):
        fres = eval_term(term.first_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(fres.trace)
        if fres.status != OutcomeStatus.OK:
            return _finish(replace(fres, trace=tuple(trace)))
        trace.append((term.var_name, fres.outcome))
        next_env = dict(work_env)
        if term.bind_mode == "preserve_prior":
            # Shared-variable precedence: existing bound factual value wins over downstream inference
            next_env.setdefault(term.var_name, fres.outcome)
        else:
            next_env[term.var_name] = fres.outcome
        nres = eval_term(term.next_term, next_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(nres.trace)
        return _finish(replace(nres, trace=tuple(trace), spent=fres.spent + nres.spent))

    if isinstance(term, Weighted):
        wres = eval_term(term.weights_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(wres.trace)
        if wres.status != OutcomeStatus.OK:
            return _finish(replace(wres, trace=tuple(trace)))
        w_raw = wres.outcome
        w_list = [float(x) for x in (w_raw.detach().cpu().tolist() if torch.is_tensor(w_raw) else w_raw)]
        if len(w_list) != len(term.arms):
            raise ValueError("Weighted weights length must match arms count")
        spent = wres.spent

        if term.mode == "consensus":
            arm_outcomes = []
            for idx, arm in enumerate(term.arms):
                ares = eval_term(arm, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
                spent = spent + ares.spent
                trace.extend(ares.trace)
                if ares.status != OutcomeStatus.OK:
                    return _finish(replace(ares, trace=tuple(trace), spent=spent))
                arm_outcomes.append(ares.outcome)
            reconciled = reg.call(term.reconciler_op, (tuple(arm_outcomes), w_raw), {})
            trace.append(("consensus_reconciled", reconciled))
            if term.continuation_term is not None:
                c_env = dict(work_env, consensus=reconciled)
                cres = eval_term(term.continuation_term, c_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
                trace.extend(cres.trace)
                return _finish(replace(cres, trace=tuple(trace), spent=spent + cres.spent))
            return _finish(EvalResult(outcome=reconciled, status=OutcomeStatus.OK, trace=tuple(trace), spent=spent))

        # mixture mode: evaluate each arm independently; preserve failed probability mass without silent renormalization
        surviving_outcomes: list[Any] = []
        surviving_weights: list[float] = []
        failure_mass = 0.0
        for arm, wi in zip(term.arms, w_list):
            ares = eval_term(arm, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
            spent = spent + ares.spent
            trace.extend(ares.trace)
            if ares.status == OutcomeStatus.OK:
                if term.continuation_term is not None:
                    c_env = dict(work_env, arm_outcome=ares.outcome)
                    cres = eval_term(term.continuation_term, c_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
                    spent = spent + cres.spent
                    trace.extend(cres.trace)
                    if cres.status == OutcomeStatus.OK:
                        surviving_outcomes.append(cres.outcome)
                        surviving_weights.append(wi)
                    else:
                        failure_mass += wi
                else:
                    surviving_outcomes.append(ares.outcome)
                    surviving_weights.append(wi)
            elif ares.status == OutcomeStatus.BUDGET_EXHAUSTED:
                return _finish(replace(ares, trace=tuple(trace), spent=spent, failure_mass=failure_mass + wi))
            else:
                failure_mass += wi * (ares.failure_mass if ares.failure_mass > 0 else 1.0)
        total_ok = sum(surviving_weights)
        if total_ok <= 0.0:
            return _finish(
                EvalResult(
                    outcome=None,
                    status=OutcomeStatus.PARTIAL_FAILURE,
                    trace=tuple(trace),
                    spent=spent,
                    failure_mass=max(1.0, failure_mass),
                )
            )
        norm_ok = [w / total_ok for w in surviving_weights]
        mixed = _mix_arm_outcomes(surviving_outcomes, norm_ok)
        if isinstance(mixed, dict):
            mixed = dict(mixed, surviving_mass=total_ok, failure_mass=failure_mass)
        out_status = OutcomeStatus.PARTIAL_FAILURE if failure_mass > 0.0 and isinstance(mixed, (int, float)) else OutcomeStatus.OK
        # Note: if mixed is a distribution/outcome dict, surviving_mass & failure_mass carry explicit unnormalized mass
        if failure_mass > 0.0:
            out_status = OutcomeStatus.PARTIAL_FAILURE
        return _finish(EvalResult(outcome=mixed, status=out_status, trace=tuple(trace), spent=spent, failure_mass=failure_mass))

    if isinstance(term, BoundedLoop):
        ires = eval_term(term.init_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(ires.trace)
        if ires.status != OutcomeStatus.OK:
            return _finish(replace(ires, trace=tuple(trace)))
        it_res = eval_term(term.items_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(it_res.trace)
        if it_res.status != OutcomeStatus.OK:
            return _finish(replace(it_res, trace=tuple(trace), spent=ires.spent + it_res.spent))
        fres = eval_term(term.step_lambda, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
        trace.extend(fres.trace)
        spent = ires.spent + it_res.spent + fres.spent
        if fres.status != OutcomeStatus.OK:
            return _finish(replace(fres, trace=tuple(trace), spent=spent))
        step_cl = fres.outcome
        acc = ires.outcome
        items = list(it_res.outcome)
        for idx, item in enumerate(items):
            if idx >= term.max_steps:
                return _finish(EvalResult(outcome=acc, status=OutcomeStatus.BUDGET_EXHAUSTED, trace=tuple(trace), spent=spent))
            sres = eval_term(
                Apply(Value(step_cl), Pair(Value(acc), Value(item))),
                work_env,
                primitives=reg,
                store=store,
                budget=bgt,
                strict_legacy_revocation=strict_legacy_revocation,
            )
            spent = spent + sres.spent
            trace.extend(sres.trace)
            if sres.status != OutcomeStatus.OK:
                return _finish(EvalResult(outcome=acc, status=sres.status, trace=tuple(trace), spent=spent))
            acc = sres.outcome
        return _finish(EvalResult(outcome=acc, status=OutcomeStatus.OK, trace=tuple(trace), spent=spent))

    if isinstance(term, Primitive):
        arg_vals = []
        spent = ResourceSpend()
        for a in term.args:
            ares = eval_term(a, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
            spent = spent + ares.spent
            trace.extend(ares.trace)
            if ares.status != OutcomeStatus.OK:
                return _finish(replace(ares, trace=tuple(trace), spent=spent))
            arg_vals.append(ares.outcome)
        if not bgt.try_tensor(1):
            return _finish(EvalResult(outcome=None, status=OutcomeStatus.BUDGET_EXHAUSTED, trace=tuple(trace), spent=spent))
        out = reg.call(term.op_name, tuple(arg_vals), term.params)
        return _finish(EvalResult(outcome=out, status=OutcomeStatus.OK, trace=tuple(trace), spent=spent + ResourceSpend(tensor_ops=1)))

    raise TypeError(f"unsupported Term: {type(term).__name__}")
