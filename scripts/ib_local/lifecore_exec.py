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
from torch.nn import functional as F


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
    withheld_refs: frozenset[str] = frozenset()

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
    edit_kind: str  # replace_body | replace_subterm | refine_guard | update_env | rebind_parent | migrate_interface | update_lifecycle
    payload: dict[str, Any] = field(default_factory=dict)
    transport: dict[str, Any] | RetractionTransport | None = None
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
class RetractionTransport:
    """Typed transport / incremental output patch between versions (V10)."""

    in_adapter: Term | None = None
    out_patch: Term | None = None
    wrapper_param: str | None = None
    source_version: int | None = None
    target_version: int | None = None
    certified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "__transport__": True,
            "in_adapter": None if self.in_adapter is None else self.in_adapter.to_dict(),
            "out_patch": None if self.out_patch is None else self.out_patch.to_dict(),
            "wrapper_param": self.wrapper_param,
            "source_version": self.source_version,
            "target_version": self.target_version,
            "certified": bool(self.certified),
        }


@dataclass(frozen=True)
class ContinuationFrame:
    """One suspended evaluation context frame (innermost-first in ContinuationVal)."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"__cframe__": True, "kind": self.kind, "data": _env_to_dict(self.data)}


@dataclass(frozen=True)
class ContinuationVal:
    """First-class serializable continuation of an open or suspended D_exec process."""

    waiting_var: str
    waiting_port: str | None = None
    reason: OutcomeStatus = OutcomeStatus.OPEN_PREMISE
    suspended_term: Term | None = None
    frames: tuple[ContinuationFrame, ...] = ()
    captured_env: dict[str, Any] = field(default_factory=dict)
    expected_ty: ExecType | None = None
    version_refs: tuple[VersionRef, ...] = ()
    completed_trace: tuple[tuple[str, Any], ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)
    spent_so_far: ResourceSpend = field(default_factory=ResourceSpend)

    def to_dict(self) -> dict[str, Any]:
        return {
            "__cont__": True,
            "waiting_var": self.waiting_var,
            "waiting_port": self.waiting_port,
            "reason": self.reason.value,
            "suspended_term": None if self.suspended_term is None else self.suspended_term.to_dict(),
            "frames": [f.to_dict() for f in self.frames],
            "captured_env": _env_to_dict(self.captured_env),
            "expected_ty": None if self.expected_ty is None else self.expected_ty.to_dict(),
            "version_refs": [r.to_dict() for r in self.version_refs],
            "completed_trace": [value_to_dict(item) for item in self.completed_trace],
            "provenance": _env_to_dict(self.provenance),
            "spent_so_far": self.spent_so_far.to_dict(),
        }


@dataclass(frozen=True)
class WeightedAtom:
    value: Any
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {"__watom__": True, "value": value_to_dict(self.value), "weight": float(self.weight)}


@dataclass(frozen=True)
class WeightedDist:
    """First-class finite unnormalized sub-distribution preserving failure, open, unexplored, and pending branches."""

    atoms: tuple[WeightedAtom, ...] = ()
    defect_mass: float = 0.0
    open_mass: float = 0.0
    unexplored_mass: float = 0.0
    pending_branches: tuple[WeightedAtom, ...] = ()

    def surviving_mass(self) -> float:
        return float(sum(float(a.weight) for a in self.atoms))

    def total_non_ok_mass(self) -> float:
        return float(self.defect_mass + self.open_mass + self.unexplored_mass)

    def conditional_mean(self) -> Any:
        """Normalized expectation E[X | ok] across surviving atoms only."""
        surv = self.surviving_mass()
        if surv <= 0.0 or not self.atoms:
            return None
        norms = [float(a.weight) / surv for a in self.atoms]
        return _mix_arm_outcomes([a.value for a in self.atoms], norms)

    def expectation(self) -> Any:
        """Alias for conditional_mean() (surviving-mass normalized expectation)."""
        return self.conditional_mean()

    def weighted_integral(self, zero: Any = 0.0) -> Any:
        """Unnormalized integral int x d mu(x), treating failed/open/unexplored mass as zero shift."""
        if not self.atoms:
            return zero
        weights = [float(a.weight) for a in self.atoms]
        vals = [a.value for a in self.atoms]
        first = vals[0]
        if isinstance(first, dict) and "mean" in first:
            mean = sum(w * o["mean"] for w, o in zip(weights, vals))
            out = dict(first, mean=mean)
            if "value" in first and first["value"] is not None:
                out["value"] = sum(w * o["value"] for w, o in zip(weights, vals))
            return out
        if torch.is_tensor(first) or isinstance(first, (int, float)):
            return sum(w * v for w, v in zip(weights, vals))
        return {"atoms": vals, "weights": weights}

    def variance(self, *, conditional: bool = False) -> float:
        """Variation among produced values; legacy total includes missing mass."""
        surv = self.surviving_mass()
        if surv <= 0.0 or not self.atoms:
            return 0.0 if conditional else float(self.total_non_ok_mass())
        mean = self.conditional_mean()
        var = 0.0
        for a in self.atoms:
            w = float(a.weight) / surv
            v = a.value
            if torch.is_tensor(v) and torch.is_tensor(mean):
                var += w * float((v - mean).square().sum().item())
            elif isinstance(v, (int, float)) and isinstance(mean, (int, float)):
                var += w * float((v - mean) ** 2)
        return float(var) if conditional else float(var + self.open_mass + self.unexplored_mass)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "__wdist__": True,
            "atoms": [a.to_dict() for a in self.atoms],
            "defect_mass": float(self.defect_mass),
            "open_mass": float(self.open_mass),
            "unexplored_mass": float(self.unexplored_mass),
        }
        if self.pending_branches:
            out["pending_branches"] = [b.to_dict() for b in self.pending_branches]
        return out


def _env_to_dict(env: dict[str, Any]) -> dict[str, Any]:
    """Serialize an environment mapping, recording any non-serializable transient handles."""
    out: dict[str, Any] = {}
    transient: list[str] = []
    for k, v in env.items():
        key = str(k)
        if key == "__transient_keys__":
            continue
        try:
            out[key] = value_to_dict(v)
        except TypeError:
            transient.append(key)
    if transient:
        out["__transient_keys__"] = transient
    return out


def _freeze_captured_value(val: Any) -> Any:
    """Snapshot mutable structures (tensors, dicts, lists) so captured environments are immutable."""
    if torch.is_tensor(val):
        return val.detach().clone()
    if isinstance(val, bytearray):
        return bytes(val)
    if isinstance(val, ContinuationFrame):
        return ContinuationFrame(kind=val.kind, data=_freeze_captured_value(val.data))
    if isinstance(val, ContinuationVal):
        return replace(
            val,
            frames=tuple(_freeze_captured_value(f) for f in val.frames),
            captured_env=_freeze_captured_value(val.captured_env),
            provenance=_freeze_captured_value(val.provenance),
        )
    if isinstance(val, WeightedAtom):
        return WeightedAtom(value=_freeze_captured_value(val.value), weight=float(val.weight))
    if isinstance(val, WeightedDist):
        return WeightedDist(
            atoms=tuple(_freeze_captured_value(a) for a in val.atoms),
            defect_mass=float(val.defect_mass),
            open_mass=float(val.open_mass),
            unexplored_mass=float(val.unexplored_mass),
            pending_branches=tuple(_freeze_captured_value(b) for b in val.pending_branches),
        )
    if isinstance(val, dict):
        return {k: _freeze_captured_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_freeze_captured_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_freeze_captured_value(v) for v in val)
    return val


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


_VALUE_TAGS = frozenset({
    "__bytes__", "__term__", "__vref__", "__lifecycle__", "__exectype__", "__edit__",
    "__transport__", "__watom__", "__wdist__", "__cframe__", "__cont__", "__closure__",
    "__ccontract__", "__carrier__", "__port__", "__iface__", "__proto__", "__plan_commit__",
    "__afold__", "__cost_vec__", "__tensor__", "__tuple__", "__record__",
})


def value_to_dict(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (bytes, bytearray)):
        return {"__bytes__": bytes(val).hex()}
    if isinstance(val, Term):
        return {"__term__": True, "term": val.to_dict()}
    if isinstance(val, (ClosureVal, ContinuationFrame, ContinuationVal, VersionRef, EditSpec, RetractionTransport, WeightedAtom, WeightedDist)):
        return val.to_dict()
    if type(val).__name__ in ("CarrierContract", "CausalCarrierState", "OpenPortSpec", "OpenInterfaceSchema", "ProtocolTransitionCarrier", "PlanCommitment", "AffineModFold", "FullCostVector") and hasattr(val, "to_dict"):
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
        data = {str(k): value_to_dict(v) for k, v in val.items()}
        if _VALUE_TAGS.intersection(data):
            return {"__record__": data}
        return data
    raise TypeError(f"non-serializable D_exec value of type {type(val).__name__}")


def value_from_dict(raw: Any) -> Any:
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [value_from_dict(x) for x in raw]
    if isinstance(raw, dict):
        if set(raw) == {"__record__"}:
            return {k: value_from_dict(v) for k, v in raw["__record__"].items()}
        if "__bytes__" in raw and len(raw) == 1:
            return bytes.fromhex(str(raw["__bytes__"]))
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
        if raw.get("__transport__"):
            ia = raw.get("in_adapter")
            op = raw.get("out_patch")
            return RetractionTransport(
                in_adapter=None if ia is None else term_from_dict(ia),
                out_patch=None if op is None else term_from_dict(op),
                wrapper_param=raw.get("wrapper_param"),
                source_version=raw.get("source_version"),
                target_version=raw.get("target_version"),
                certified=bool(raw.get("certified", False)),
            )
        if raw.get("__watom__"):
            return WeightedAtom(value=value_from_dict(raw["value"]), weight=float(raw["weight"]))
        if raw.get("__wdist__"):
            return WeightedDist(
                atoms=tuple(value_from_dict(a) for a in raw.get("atoms", ())),
                defect_mass=float(raw.get("defect_mass", 0.0)),
                open_mass=float(raw.get("open_mass", 0.0)),
                unexplored_mass=float(raw.get("unexplored_mass", 0.0)),
                pending_branches=tuple(value_from_dict(b) for b in raw.get("pending_branches", ())),
            )
        if raw.get("__cframe__"):
            return ContinuationFrame(kind=str(raw["kind"]), data=value_from_dict(raw.get("data", {})))
        if raw.get("__cont__"):
            st = raw.get("suspended_term")
            sp = raw.get("spent_so_far") or {}
            return ContinuationVal(
                waiting_var=str(raw["waiting_var"]),
                waiting_port=raw.get("waiting_port"),
                reason=OutcomeStatus(str(raw.get("reason", OutcomeStatus.OPEN_PREMISE.value))),
                suspended_term=None if st is None else term_from_dict(st),
                frames=tuple(value_from_dict(f) for f in raw.get("frames", ())),
                captured_env=value_from_dict(raw.get("captured_env", {})),
                expected_ty=type_from_dict(raw.get("expected_ty")),
                version_refs=tuple(value_from_dict(r) for r in raw.get("version_refs", ())),
                completed_trace=tuple(tuple(value_from_dict(item)) if isinstance(item, (list, tuple)) else value_from_dict(item) for item in raw.get("completed_trace", ())),
                provenance=value_from_dict(raw.get("provenance", {})),
                spent_so_far=ResourceSpend(
                    eval_steps=int(sp.get("eval_steps", 0)),
                    tensor_ops=int(sp.get("tensor_ops", 0)),
                    bytes_read=int(sp.get("bytes_read", 0)),
                    wall_ms=float(sp.get("wall_ms", 0.0)),
                ),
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
        if raw.get("__ccontract__"):
            from scripts.ib_local.lifecore_carriers import CarrierContract
            return CarrierContract.from_dict(raw)
        if raw.get("__carrier__"):
            from scripts.ib_local.lifecore_carriers import CausalCarrierState
            return CausalCarrierState.from_dict(raw)
        if raw.get("__port__"):
            from scripts.ib_local.lifecore_open_world import OpenPortSpec
            return OpenPortSpec.from_dict(raw)
        if raw.get("__iface__"):
            from scripts.ib_local.lifecore_open_world import OpenInterfaceSchema
            return OpenInterfaceSchema.from_dict(raw)
        if raw.get("__proto__"):
            from scripts.ib_local.lifecore_open_world import ProtocolTransitionCarrier
            return ProtocolTransitionCarrier.from_dict(raw)
        if raw.get("__plan_commit__"):
            from scripts.ib_local.lifecore_open_world import PlanCommitment
            return PlanCommitment.from_dict(raw)
        if raw.get("__afold__"):
            from scripts.ib_local.lifecore_metabolism import AffineModFold
            return AffineModFold.from_dict(raw)
        if raw.get("__cost_vec__"):
            from scripts.ib_local.lifecore_metabolism import FullCostVector
            return FullCostVector.from_dict(raw)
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
# Free variables & capture-avoiding substitution (V10 transport / safety)
# ---------------------------------------------------------------------------
def free_vars(term: Term) -> set[str]:
    if isinstance(term, Value):
        return set()
    if isinstance(term, Var):
        return {term.name}
    if isinstance(term, Pair):
        return free_vars(term.left) | free_vars(term.right)
    if isinstance(term, Project):
        return free_vars(term.pair_term)
    if isinstance(term, Lambda):
        return free_vars(term.body) - {term.param}
    if isinstance(term, Apply):
        return free_vars(term.fn_term) | free_vars(term.arg_term)
    if isinstance(term, Guard):
        out = free_vars(term.pred_term) | free_vars(term.then_term)
        if term.else_term is not None:
            out |= free_vars(term.else_term)
        return out
    if isinstance(term, Weighted):
        out = free_vars(term.weights_term)
        for a in term.arms:
            out |= free_vars(a)
        if term.continuation_term is not None:
            bound = "consensus" if term.mode == "consensus" else "arm_outcome"
            out |= free_vars(term.continuation_term) - {bound}
        return out
    if isinstance(term, Bind):
        return free_vars(term.first_term) | (free_vars(term.next_term) - {term.var_name})
    if isinstance(term, BoundedLoop):
        return free_vars(term.step_lambda) | free_vars(term.init_term) | free_vars(term.items_term)
    if isinstance(term, Primitive):
        out: set[str] = set()
        for a in term.args:
            out |= free_vars(a)
        return out
    raise TypeError(f"unsupported Term in free_vars: {type(term).__name__}")


def _fresh_var(base: str, avoid: set[str]) -> str:
    idx = 0
    cand = f"{base}_{idx}"
    while cand in avoid:
        idx += 1
        cand = f"{base}_{idx}"
    return cand


def subst_term(term: Term, var_name: str, replacement: Term) -> Term:
    """Capture-avoiding substitution term[var_name := replacement]."""
    if isinstance(term, Value):
        return term
    if isinstance(term, Var):
        return replacement if term.name == var_name else term
    if isinstance(term, Pair):
        return Pair(subst_term(term.left, var_name, replacement), subst_term(term.right, var_name, replacement))
    if isinstance(term, Project):
        return replace(term, pair_term=subst_term(term.pair_term, var_name, replacement))
    if isinstance(term, Lambda):
        if term.param == var_name:
            return term
        rep_fv = free_vars(replacement)
        if term.param in rep_fv:
            avoid = free_vars(term.body) | rep_fv | {var_name, term.param}
            fresh = _fresh_var(term.param, avoid)
            renamed_body = subst_term(term.body, term.param, Var(fresh))
            ck = (
                None
                if term.capture_keys is None
                else tuple(fresh if k == term.param else k for k in term.capture_keys)
            )
            return Lambda(
                param=fresh,
                body=subst_term(renamed_body, var_name, replacement),
                param_ty=term.param_ty,
                version_refs=term.version_refs,
                capture_keys=ck,
            )
        return replace(term, body=subst_term(term.body, var_name, replacement))
    if isinstance(term, Apply):
        return Apply(subst_term(term.fn_term, var_name, replacement), subst_term(term.arg_term, var_name, replacement))
    if isinstance(term, Guard):
        return Guard(
            pred_term=subst_term(term.pred_term, var_name, replacement),
            then_term=subst_term(term.then_term, var_name, replacement),
            else_term=None if term.else_term is None else subst_term(term.else_term, var_name, replacement),
        )
    if isinstance(term, Weighted):
        bound = "consensus" if term.mode == "consensus" else "arm_outcome"
        cont = term.continuation_term
        if cont is not None and bound != var_name:
            if bound not in free_vars(replacement):
                cont = subst_term(cont, var_name, replacement)
        return replace(
            term,
            arms=tuple(subst_term(a, var_name, replacement) for a in term.arms),
            weights_term=subst_term(term.weights_term, var_name, replacement),
            continuation_term=cont,
        )
    if isinstance(term, Bind):
        first2 = subst_term(term.first_term, var_name, replacement)
        if term.var_name == var_name:
            return replace(term, first_term=first2)
        rep_fv = free_vars(replacement)
        if term.var_name in rep_fv:
            avoid = free_vars(term.next_term) | rep_fv | {var_name, term.var_name}
            fresh = _fresh_var(term.var_name, avoid)
            renamed_next = subst_term(term.next_term, term.var_name, Var(fresh))
            return replace(term, first_term=first2, next_term=subst_term(renamed_next, var_name, replacement))
        return replace(term, first_term=first2, next_term=subst_term(term.next_term, var_name, replacement))
    if isinstance(term, BoundedLoop):
        return replace(
            term,
            step_lambda=subst_term(term.step_lambda, var_name, replacement),
            init_term=subst_term(term.init_term, var_name, replacement),
            items_term=subst_term(term.items_term, var_name, replacement),
        )
    if isinstance(term, Primitive):
        return replace(term, args=tuple(subst_term(a, var_name, replacement) for a in term.args))
    raise TypeError(f"unsupported Term in subst_term: {type(term).__name__}")


# ---------------------------------------------------------------------------
# Versioned Object Store & Edit Application (S01 -> S02 synthesis)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LifecoreObject:
    obj_id: str
    version: int
    closure: ClosureVal
    lifecycle: LifecycleState = field(default_factory=LifecycleState)
    metadata: dict[str, Any] = field(default_factory=dict)
    compiled_cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)


def _semantic_snapshot_key(closure: ClosureVal, lifecycle: LifecycleState) -> tuple[Any, ...]:
    return (
        closure.to_dict(),
        lifecycle.support_state,
        tuple(r.to_dict() for r in lifecycle.parent_refs),
    )


class LifecoreStore:
    """Versioned store for Closures + 4-axis Lifecycles + PINNED snapshots + mutable usage stats."""

    def __init__(self, *, load_version=None, next_uid: int = 1):
        self._load_version = load_version
        self.records: dict[str, LifecoreObject] = {}
        self.history: dict[tuple[str, int], LifecoreObject] = {}
        self.usage_stats: dict[str, dict[str, Any]] = {}
        self.uid_by_obj: dict[str, int] = {}
        self.obj_by_uid: dict[int, str] = {}
        self._next_uid = next_uid
        self._dependents: dict[str, set[str]] = {}
        self.last_invalidated_ids: set[str] = set()

    def ensure_uid(self, obj_id: str, preferred_uid: int | None = None) -> int:
        key = str(obj_id)
        existing = self.uid_by_obj.get(key)
        if existing is not None:
            return existing
        if preferred_uid is not None:
            cand = int(preferred_uid)
            if cand >= 1 and (cand not in self.obj_by_uid or self.obj_by_uid[cand] == key):
                self.uid_by_obj[key] = cand
                self.obj_by_uid[cand] = key
                if cand >= self._next_uid:
                    self._next_uid = cand + 1
                return cand
        uid = int(self._next_uid)
        while uid in self.obj_by_uid:
            uid += 1
        self._next_uid = uid + 1
        self.uid_by_obj[key] = uid
        self.obj_by_uid[uid] = key
        return uid

    def record_usage(self, obj_id: str, **updates: Any) -> dict[str, Any]:
        entry = self.usage_stats.setdefault(str(obj_id), {})
        entry.update(updates)
        return entry

    def _index_dependencies(self, obj: LifecoreObject) -> None:
        parent_ids = {r.obj_id for r in obj.closure.version_refs} | {r.obj_id for r in obj.lifecycle.parent_refs}
        for pid in list(self._dependents.keys()):
            if obj.obj_id in self._dependents[pid] and pid not in parent_ids:
                self._dependents[pid].discard(obj.obj_id)
        for pid in parent_ids:
            self._dependents.setdefault(pid, set()).add(obj.obj_id)

    def transitive_dependents(self, obj_id: str) -> set[str]:
        visited: set[str] = set()
        queue = list(self._dependents.get(obj_id, ()))
        while queue:
            cur = queue.pop(0)
            if cur in visited or cur == obj_id:
                continue
            visited.add(cur)
            queue.extend(self._dependents.get(cur, ()))
        return visited

    def invalidate_compiled(self, obj_id: str) -> set[str]:
        affected = {obj_id} | self.transitive_dependents(obj_id)
        for aid in affected:
            obj = self.records.get(aid)
            if obj is not None:
                obj.compiled_cache.clear()
        self.last_invalidated_ids = affected
        return affected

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
        meta = dict(metadata or {})
        raw_uid = meta.get("lifecore_uid")
        pref_uid = int(raw_uid) if isinstance(raw_uid, (int, float)) and int(raw_uid) >= 1 else None
        uid = self.ensure_uid(obj_id, preferred_uid=pref_uid)
        meta["lifecore_uid"] = uid
        bound_closure = replace(closure, obj_id=obj_id, version=int(version))
        obj = LifecoreObject(
            obj_id=obj_id,
            version=int(version),
            closure=bound_closure,
            lifecycle=lc,
            metadata=meta,
        )
        prev_ver_obj = self.history.get((obj_id, int(version)))
        if prev_ver_obj is not None:
            if _semantic_snapshot_key(prev_ver_obj.closure, prev_ver_obj.lifecycle) != _semantic_snapshot_key(bound_closure, lc):
                raise ValueError(
                    f"immutable semantic version collision on ({obj_id}, v{int(version)}): "
                    "increment version instead of overwriting history"
                )
            # Idempotent re-hydration or usage/residency update: preserve immutable history entry
            head_meta = dict(metadata or prev_ver_obj.metadata)
            head_meta["lifecore_uid"] = uid
            head_obj = replace(prev_ver_obj, lifecycle=lc, metadata=head_meta)
            self.records[obj_id] = head_obj
            self._index_dependencies(head_obj)
            return head_obj
        previous_head = self.records.get(obj_id)
        self.records[obj_id] = obj
        self.history[(obj_id, int(version))] = obj
        if self._load_version is not None and previous_head is not None:
            # Exact historical versions live on disk. Only current heads need RAM.
            self.history.pop((obj_id, previous_head.version), None)
        self._index_dependencies(obj)
        self.invalidate_compiled(obj_id)
        return obj

    def resolve(
        self, ref: VersionRef, *, strict_legacy_revocation: bool = True,
        withheld_refs: frozenset[str] = frozenset(),
    ) -> tuple[LifecoreObject | None, OutcomeStatus]:
        if ref.obj_id in withheld_refs:
            return None, OutcomeStatus.OPEN_PREMISE
        if ref.pin_mode == "pinned":
            snap = self.history.get((ref.obj_id, int(ref.version)))
            if snap is None:
                cur = self.records.get(ref.obj_id)
                if cur is not None and cur.version == int(ref.version):
                    snap = cur
            if snap is None and self._load_version is not None:
                snap = self._load_version(ref.obj_id, int(ref.version))
            if snap is None:
                return None, OutcomeStatus.OPEN_PREMISE
            return snap, OutcomeStatus.OK

        # TRACKING mode follows the live epistemic head.
        cur = self.records.get(ref.obj_id)
        if cur is None and self._load_version is not None:
            cur = self._load_version(ref.obj_id, None)
        if cur is None:
            return None, OutcomeStatus.OPEN_PREMISE
        lc = cur.lifecycle
        if lc.support_state == "falsified":
            return cur, OutcomeStatus.FALSIFIED_PREMISE
        if strict_legacy_revocation and lc.legacy_status == "revoked":
            return cur, OutcomeStatus.FALSIFIED_PREMISE
        # Economic deferral (call_worth) or cold storage (residency) NEVER silently falsifies truth!
        return cur, OutcomeStatus.OK


def check_exec_type(val: Any, ty: ExecType | None) -> bool:
    """Minimal operational type contract checker for D_exec arguments & EditSpecs."""
    if ty is None:
        return True
    if isinstance(ty, ScalarTy):
        if isinstance(val, (int, float, bool)):
            return True
        if torch.is_tensor(val) and val.numel() == 1:
            return True
        return False
    if isinstance(ty, TensorTy):
        if not torch.is_tensor(val):
            return False
        if ty.shape:
            if len(ty.shape) != val.ndim:
                return False
            for exp_d, got_d in zip(ty.shape, val.shape):
                if exp_d is not None and int(exp_d) != int(got_d):
                    return False
        return True
    if isinstance(ty, ProdTy):
        return isinstance(val, tuple) and len(val) == 2 and check_exec_type(val[0], ty.left) and check_exec_type(val[1], ty.right)
    if isinstance(ty, ArrowTy):
        return isinstance(val, (ClosureVal, VersionRef))
    if isinstance(ty, DistTy):
        return isinstance(val, WeightedDist)
    if isinstance(ty, EditTy):
        return isinstance(val, EditSpec)
    if isinstance(ty, PortValTy):
        return isinstance(val, dict) or torch.is_tensor(val) or hasattr(val, "port")
    return True


def stage_edit(store: LifecoreStore, edit: EditSpec) -> LifecoreObject:
    """Validate and construct next-version LifecoreObject WITHOUT mutating store."""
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
    elif edit.edit_kind == "replace_subterm":
        target_var = str(p["var_name"])
        rep_raw = p["replacement"]
        rep_term = rep_raw if isinstance(rep_raw, Term) else term_from_dict(rep_raw)
        cl = replace(cl, body=subst_term(cl.body, target_var, rep_term))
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
        lc = replace(
            lc,
            support_state=str(p.get("support_state", "scoped")),
            reversal_count=int(p.get("reversal_count", lc.reversal_count)),
        )
    elif edit.edit_kind == "update_env":
        new_env = dict(cl.captured_env)
        for k, v in dict(p.get("updates", {})).items():
            new_env[k] = _freeze_captured_value(v)
        cl = replace(cl, captured_env=new_env)
    elif edit.edit_kind == "rebind_parent":
        refs = tuple(
            r if isinstance(r, VersionRef) else value_from_dict(r)
            for r in p.get("version_refs", cl.version_refs)
        )
        cl = replace(cl, version_refs=refs)
        lc = replace(lc, parent_refs=refs)
    elif edit.edit_kind == "migrate_interface":
        tr = edit.transport
        tr_obj = tr if isinstance(tr, RetractionTransport) else None
        wrapper_param = str(
            p.get("wrapper_param")
            or (tr_obj.wrapper_param if tr_obj is not None and tr_obj.wrapper_param else None)
            or cl.param
        )
        in_map_raw = p.get("input_adapter", tr_obj.in_adapter if tr_obj is not None else (tr.get("input_adapter") if isinstance(tr, dict) else None))
        out_map_raw = p.get("output_adapter", tr.get("output_adapter") if isinstance(tr, dict) else None)
        in_term = (
            Var(wrapper_param)
            if in_map_raw is None
            else (in_map_raw if isinstance(in_map_raw, Term) else term_from_dict(in_map_raw))
        )
        if p.get("inline_transport", False):
            # Capture-avoiding V10 substitution into inner body directly
            base_body = subst_term(cl.body, cl.param, in_term)
        else:
            base_body = Apply(Value(replace(cl, version=cur.version)), in_term)
        if out_map_raw is None:
            new_body = base_body
        else:
            out_term = out_map_raw if isinstance(out_map_raw, Term) else term_from_dict(out_map_raw)
            out_var = str(p.get("out_var", "_inner_out"))
            new_body = Bind(base_body, out_var, out_term, bind_mode="monadic")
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
    elif edit.edit_kind == "update_relation_slot":
        new_env = dict(cl.captured_env)
        for key in (
            "condition",
            "generation",
            "family",
            "parent",
            "last_use",
            "program_cursor",
            "reorganizations",
            "support_episode_ids",
            "refs",
            "axes",
            "bounds",
            "signs",
            "program_scores",
            "program_score_valid",
        ):
            if key in p and p[key] is not None:
                val = p[key]
                new_env[key] = _freeze_captured_value(val)
        cl = replace(cl, captured_env=new_env)
        spawned_child = None
    elif edit.edit_kind == "split_relation_slot":
        new_env = dict(cl.captured_env)
        axes = list(new_env.get("axes", ()))
        bounds = list(new_env.get("bounds", ()))
        signs = list(new_env.get("signs", ()))
        prior_axes, prior_bounds, prior_signs = list(axes), list(bounds), list(signs)
        if "parent_condition" in p and p["parent_condition"] is not None:
            new_env["condition"] = _freeze_captured_value(p["parent_condition"])
        if "parent_support_episode_ids" in p and p["parent_support_episode_ids"] is not None:
            new_env["support_episode_ids"] = _freeze_captured_value(p["parent_support_episode_ids"])
        if "parent_refs" in p and p["parent_refs"] is not None:
            new_env["refs"] = _freeze_captured_value(p["parent_refs"])
        if "last_use" in p and p["last_use"] is not None:
            new_env["last_use"] = int(p["last_use"])
        if "parent_axes" in p and p["parent_axes"] is not None:
            axes = [int(a) if isinstance(a, (int, float)) else _freeze_captured_value(a) for a in p["parent_axes"]]
            bounds = [float(b) for b in p["parent_bounds"]]
            signs = [float(s) for s in p["parent_signs"]]
            new_env["axes"] = tuple(axes)
            new_env["bounds"] = tuple(bounds)
            new_env["signs"] = tuple(signs)
        elif "axis" in p:
            raw_ax = p["axis"]
            ax = int(raw_ax) if isinstance(raw_ax, (int, float)) else _freeze_captured_value(raw_ax)
            bd = float(p["bound"])
            sg = float(p["sign"])
            axes.append(ax)
            bounds.append(bd)
            signs.append(sg)
            new_env["axes"] = tuple(axes)
            new_env["bounds"] = tuple(bounds)
            new_env["signs"] = tuple(signs)
        if "parent_family" in p and p["parent_family"] is not None:
            new_env["family"] = int(p["parent_family"])
        if "parent_reorganizations" in p and p["parent_reorganizations"] is not None:
            new_env["reorganizations"] = _freeze_captured_value(p["parent_reorganizations"])
        cl = replace(cl, captured_env=new_env)
        spawned_child = None
        if "child_identity" in p:
            cid = int(p["child_identity"])
            fam = int(new_env.get("family", new_env.get("identity", cid)))
            if "child_axes" in p and p["child_axes"] is not None:
                c_axes = [int(a) if isinstance(a, (int, float)) else _freeze_captured_value(a) for a in p["child_axes"]]
                c_bounds = [float(b) for b in p["child_bounds"]]
                c_signs = [float(s) for s in p["child_signs"]]
            else:
                raw_ax = p["axis"]
                ax = int(raw_ax) if isinstance(raw_ax, (int, float)) else _freeze_captured_value(raw_ax)
                bd = float(p["bound"])
                sg = float(p["sign"])
                c_axes = [*prior_axes, ax]
                c_bounds = [*prior_bounds, bd]
                c_signs = [*prior_signs, -sg]
            p_refs = (VersionRef(edit.target_id, int(cur.version), "pinned"),)
            child_cl = build_scoped_relation_closure(
                cid,
                c_axes,
                c_bounds,
                c_signs,
                family=fam,
                generation=int(p.get("child_generation", 1)),
                parent=int(new_env.get("identity", 0)),
                condition=p.get("child_condition"),
                support_episode_ids=p.get("child_support_episode_ids"),
                refs=p.get("child_refs"),
                last_use=p.get("last_use"),
                parent_refs=p_refs,
                version=1,
            )
            spawned_child = LifecoreObject(
                obj_id=f"rel_prog:{cid}",
                version=1,
                closure=child_cl,
                lifecycle=LifecycleState(
                    support_state="supported",
                    call_worth="callable",
                    residency="hot",
                    parent_refs=p_refs,
                ),
                metadata={"parent_id": edit.target_id, "family": fam},
            )
    elif edit.edit_kind == "share_relation_slot":
        new_env = dict(cl.captured_env)
        new_env["family"] = int(p.get("family", new_env.get("family", 0)))
        for key in ("support_episode_ids", "refs", "reorganizations", "last_use"):
            if key in p and p[key] is not None:
                new_env[key] = _freeze_captured_value(p[key])
        if "other_identity" in p:
            new_env["shared_with"] = int(p["other_identity"])
            other_ref = VersionRef(f"rel_prog:{int(p['other_identity'])}", 1, "tracking")
            existing_refs = list(cl.version_refs)
            if other_ref not in existing_refs:
                existing_refs.append(other_ref)
            cl = replace(cl, version_refs=tuple(existing_refs))
            lc = replace(lc, parent_refs=tuple(existing_refs))
        cl = replace(cl, captured_env=new_env)
        spawned_child = None
    elif edit.edit_kind == "bind_unknown_premise":
        new_env = dict(cl.captured_env)
        sup_cnt = int(p.get("support", len(p.get("episode_ids", ()))))
        new_env["support_count"] = sup_cnt
        if "episode_ids" in p and p["episode_ids"] is not None:
            new_env["episode_ids"] = [int(x) for x in p["episode_ids"]]
        if "participant_id" in p and p["participant_id"] is not None:
            new_env["participant_id"] = str(p["participant_id"])
        if p.get("action_anchor") is not None:
            new_env["action_anchor"] = _freeze_captured_value(p["action_anchor"])
        cl = replace(cl, captured_env=new_env)
        spawned_child = None
    else:
        raise ValueError(f"unknown edit_kind: {edit.edit_kind}")

    if edit.edit_kind not in ("update_relation_slot", "split_relation_slot", "share_relation_slot", "bind_unknown_premise"):
        spawned_child = None

    new_version = int(cur.version) + 1
    bound_cl = replace(cl, obj_id=edit.target_id, version=new_version)
    out_meta = dict(cur.metadata)
    if spawned_child is not None:
        out_meta["__spawned_child__"] = spawned_child
    return LifecoreObject(
        obj_id=edit.target_id,
        version=new_version,
        closure=bound_cl,
        lifecycle=lc,
        metadata=out_meta,
    )


def apply_edit(store: LifecoreStore, edit: EditSpec) -> LifecoreObject:
    """Apply a versioned structural/env/lifecycle EditSpec without overwriting PINNED history."""
    staged = stage_edit(store, edit)
    meta = dict(staged.metadata)
    spawned = meta.pop("__spawned_child__", None)
    if spawned is not None:
        store.register(
            spawned.obj_id,
            spawned.closure,
            lifecycle=spawned.lifecycle,
            version=spawned.version,
            metadata=spawned.metadata,
        )
    return store.register(
        staged.obj_id,
        staged.closure,
        lifecycle=staged.lifecycle,
        version=staged.version,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Evaluator + PrimitiveRegistry
# ---------------------------------------------------------------------------
class PrimitiveRegistry:
    def __init__(self, *, reuse=None):
        self._ops: dict[str, Callable[..., Any]] = {}
        self._reuse = reuse
        self.register_defaults()

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        self._ops[str(name)] = fn

    def clone(self) -> PrimitiveRegistry:
        reg = PrimitiveRegistry.__new__(PrimitiveRegistry)
        reg._ops = dict(self._ops)
        reg._reuse = self._reuse
        return reg

    def call(self, name: str, args: tuple[Any, ...], params: dict[str, Any]) -> Any:
        fn = self._ops.get(name)
        if fn is None:
            raise KeyError(f"unregistered D_exec primitive: {name}")
        if self._reuse is not None and not params and fn in (
            _primitive_cone_halfspace_mask,
            _primitive_lowrank_bottleneck,
            _primitive_linear_lift,
        ):
            # All dependencies of these primitives are explicit argument values.
            # Guard selection and VersionRef resolution still run in the interpreter.
            return self._reuse(fn, args)
        return fn(*args, **params) if params else fn(*args)

    def register_defaults(self) -> None:
        self.register("get", lambda obj, key, default=None: obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default))
        self.register("has_key", lambda obj, key: bool(isinstance(obj, dict) and key in obj))
        self.register("ctx_field", lambda ctx, key: ctx[key])
        self.register("pack_tuple", lambda *args: tuple(args))
        self.register("zeros_like_field", lambda ctx, key: torch.zeros_like(ctx[key]))
        self.register("cone_halfspace_mask", _primitive_cone_halfspace_mask)
        self.register("lowrank_bottleneck", _primitive_lowrank_bottleneck)
        self.register("linear_lift", _primitive_linear_lift)
        self.register("even_zeta", lambda h: F.normalize(h * (torch.sigmoid(h) - 0.5), dim=-1, eps=1e-6))
        self.register("tanh_vec", lambda x: torch.tanh(x))
        self.register("gate_mul", lambda a, b: F.normalize(a * b, dim=-1, eps=1e-6))
        self.register("outcome_vec", _primitive_outcome_vec)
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
            lambda target_id, source_version, edit_kind, payload, transport=None, preconditions=None: EditSpec(
                target_id=str(target_id),
                source_version=int(source_version),
                edit_kind=str(edit_kind),
                payload=dict(payload),
                transport=transport,
                preconditions=preconditions,
            ),
        )
        self.register("dist_expectation", lambda d: d.expectation() if isinstance(d, WeightedDist) else d)
        self.register("dist_conditional_mean", lambda d: d.conditional_mean() if isinstance(d, WeightedDist) else d)
        self.register("dist_weighted_integral", lambda d, zero=0.0: d.weighted_integral(zero=zero) if isinstance(d, WeightedDist) else d)
        self.register(
            "dist_atoms",
            lambda d: [(a.value, float(a.weight)) for a in d.atoms] if isinstance(d, WeightedDist) else [],
        )
        self.register("dist_defect", lambda d: float(d.defect_mass) if isinstance(d, WeightedDist) else 0.0)
        self.register("dist_open_mass", lambda d: float(d.open_mass) if isinstance(d, WeightedDist) else 0.0)
        self.register("dist_unexplored_mass", lambda d: float(d.unexplored_mass) if isinstance(d, WeightedDist) else 0.0)
        self.register("dist_variance", lambda d: float(d.variance()) if isinstance(d, WeightedDist) else 0.0)
        self.register("latent_halfspace_allow", _primitive_latent_halfspace_allow)
        self.register("scope_halfspaces_allow", _primitive_scope_halfspaces_allow)
        self.register("premise_anchor_match", _primitive_premise_anchor_match)
        self.register(
            "open_premise_dist",
            lambda support_count: WeightedDist(
                atoms=(), defect_mass=0.0, open_mass=1.0 / (1.0 + max(0, int(support_count)))
            ),
        )
        self.register(
            "consensus_reconcile",
            lambda arms, weights, use_coordinate=False: _default_consensus_reconcile(arms, weights, bool(use_coordinate)),
        )
        self.register(
            "carrier_readout",
            lambda carrier, req: carrier.readout(
                req["query"],
                req["ridge"],
                noise_prior=req.get("noise_prior"),
                dtype=req.get("dtype"),
                device=req.get("device"),
            ),
        )
        self.register(
            "carrier_advance",
            lambda carrier, delta: carrier.advance(**delta),
        )
        self.register(
            "protocol_predict",
            lambda carrier, req: (
                carrier.predict(req[0], req[1][0], req[1][1])
                if isinstance(req, tuple)
                else carrier.predict(req["state"], req["port_id"], req["op"])
            ),
        )
        self.register(
            "time_fold_affine",
            lambda afold, req: (
                afold.fold(int(req["steps"]))[0].eval(int(req["x"]))
                if isinstance(req, dict)
                else afold.fold(int(req[0]))[0].eval(int(req[1]))
            ),
        )


def _extract_flat_tensor(x: Any) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.reshape(-1).to(dtype=torch.float32)
    if isinstance(x, dict):
        for key in ("x", "vec", "z", "q_a", "q_s"):
            if key in x:
                return _extract_flat_tensor(x[key])
        if "mean" in x:
            return _extract_flat_tensor(x["mean"])
    if isinstance(x, (tuple, list)):
        if len(x) == 0:
            return torch.zeros(0, dtype=torch.float32)
        return torch.cat([_extract_flat_tensor(v) for v in x], dim=0)
    return torch.tensor([float(x)], dtype=torch.float32)


def _extract_batch_tensor(x: Any, target_dim: int) -> torch.Tensor:
    """Extract a (B, D) view for batched D_exec predicates without flattening B into D."""
    if torch.is_tensor(x):
        if x.ndim == 1:
            return x.reshape(1, -1).to(dtype=torch.float32)
        return x.reshape(-1, x.shape[-1]).to(dtype=torch.float32)
    if isinstance(x, dict):
        cands: list[torch.Tensor] = []
        if "x" in x:
            cands.append(_extract_batch_tensor(x["x"], target_dim))
        if "source_enc" in x and "action_enc" in x:
            s_t = _extract_batch_tensor(x["source_enc"], target_dim)
            a_t = _extract_batch_tensor(x["action_enc"], target_dim)
            cands.append(torch.cat((s_t, a_t), dim=-1))
        if "psi" in x:
            cands.append(_extract_batch_tensor(x["psi"], target_dim))
        if "source_enc" in x:
            cands.append(_extract_batch_tensor(x["source_enc"], target_dim))
        for c in cands:
            if c.shape[-1] == target_dim:
                return c
        for c in cands:
            if c.shape[-1] >= target_dim:
                return c
        if cands:
            return cands[0]
    flat = _extract_flat_tensor(x)
    return flat.reshape(1, -1)


def _as_batch_bool(val: Any, ctx: Any) -> Any:
    if isinstance(val, (bool, torch.Tensor)):
        return val
    return bool(val)


def _primitive_cone_halfspace_mask(
    x: Any,
    mu: Any,
    max_r2: float = 4.0,
    min_cos: float = -1.0,
    cuts: Any = (),
) -> torch.Tensor:
    """General ball + cosine-cone + halfspace-cut applicability mask over (B, D) coordinates."""
    xt = x if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float32)
    if xt.ndim == 1:
        xt = xt.unsqueeze(0)
    mu_t = (mu if torch.is_tensor(mu) else torch.as_tensor(mu, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype).reshape(1, -1)
    dim = int(mu_t.shape[-1])
    x_sub = xt[:, :dim]
    diff = x_sub - mu_t
    in_scope = diff.square().sum(dim=-1) <= max(1.0, float(max_r2) * 4.0)
    cos_min = float(min_cos)
    if cos_min > -0.99 and float(mu_t.norm().item()) > 1e-6:
        cos_sim = F.cosine_similarity(x_sub, mu_t.expand_as(x_sub), dim=-1)
        in_scope = in_scope & (cos_sim >= cos_min)
    for cut in (cuts or ()):
        c_raw = cut["center"] if isinstance(cut, dict) else cut[0]
        n_raw = cut["normal"] if isinstance(cut, dict) else cut[1]
        c_t = (c_raw if torch.is_tensor(c_raw) else torch.as_tensor(c_raw, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype).reshape(1, -1)
        n_t = (n_raw if torch.is_tensor(n_raw) else torch.as_tensor(n_raw, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype).reshape(-1)
        k = int(n_t.numel())
        signed = ((x_sub[:, :k] - c_t[:, :k]) * n_t[None, :]).sum(dim=-1)
        in_scope = in_scope & (signed > 0.0)
    return in_scope


def _primitive_lowrank_bottleneck(
    x: Any, mu: Any, u_in: Any, theta: Any, b_out: Any
) -> torch.Tensor:
    """General linear low-rank bottleneck map: ((x[:,:d] - mu) @ u_in) @ theta + b_out."""
    xt = x if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float32)
    if xt.ndim == 1:
        xt = xt.unsqueeze(0)
    mu_t = (mu if torch.is_tensor(mu) else torch.as_tensor(mu, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype).reshape(1, -1)
    u_t = (u_in if torch.is_tensor(u_in) else torch.as_tensor(u_in, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype)
    th_t = (theta if torch.is_tensor(theta) else torch.as_tensor(theta, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype)
    b_t = (b_out if torch.is_tensor(b_out) else torch.as_tensor(b_out, dtype=xt.dtype)).to(device=xt.device, dtype=xt.dtype).reshape(1, -1)
    dim = int(mu_t.shape[-1])
    z = (xt[:, :dim] - mu_t) @ u_t
    return z @ th_t + b_t


def _primitive_linear_lift(coords: Any, v_out: Any) -> torch.Tensor:
    """General linear decoder lift: coords @ v_out.T."""
    ct = coords if torch.is_tensor(coords) else torch.as_tensor(coords, dtype=torch.float32)
    vt = (v_out if torch.is_tensor(v_out) else torch.as_tensor(v_out, dtype=ct.dtype)).to(device=ct.device, dtype=ct.dtype)
    return ct @ vt.T


def _primitive_outcome_vec(out: Any) -> Any:
    """Extract the shift vector from a tensor, nested Pair, or WeightedDist outcome."""
    if torch.is_tensor(out):
        return out
    if isinstance(out, WeightedDist):
        return out.weighted_integral()
    if isinstance(out, tuple) and len(out) > 0:
        return _primitive_outcome_vec(out[0])
    if isinstance(out, dict) and "shift" in out:
        return out["shift"]
    return out


def _primitive_latent_halfspace_allow(
    x: Any, center: Any, normal: Any, threshold: float = 0.0
) -> bool | torch.Tensor:
    """Native latent half-space guard predicate (supports both scalar/1-row bool and (B,) tensor)."""
    vc_raw = center if torch.is_tensor(center) else torch.as_tensor(center, dtype=torch.float32)
    vc = vc_raw.reshape(-1).to(dtype=torch.float32)
    vn_raw = normal if torch.is_tensor(normal) else torch.as_tensor(normal, dtype=torch.float32)
    vn = vn_raw.reshape(-1).to(dtype=torch.float32)
    vx = _extract_batch_tensor(x, int(vc.numel()))
    if vx.shape[-1] != vc.numel() and isinstance(x, (tuple, list)):
        for item in x:
            cand = _extract_batch_tensor(item, int(vc.numel()))
            if cand.shape[-1] == vc.numel():
                vx = cand
                break
    vc = vc.to(device=vx.device, dtype=vx.dtype)
    vn = vn.to(device=vx.device, dtype=vx.dtype)
    scores = ((vx[:, : vc.numel()] - vc[None, :]) * vn[None, :]).sum(dim=-1)
    mask = scores >= float(threshold)
    if mask.numel() == 1:
        return bool(mask[0].item())
    return mask


def _primitive_scope_halfspaces_allow(
    ctx: Any, axes: Any, bounds: Any, signs: Any
) -> bool:
    """Evaluate conjunction of halfspaces ((proj(ax, x) - bound) * sign >= -tol)."""
    ax_list = list(axes or ())
    if not ax_list:
        return True
    vx = _extract_flat_tensor(ctx)
    n = int(vx.numel())
    for ax, bd, sg in zip(ax_list, list(bounds), list(signs)):
        if isinstance(ax, (int, float)):
            idx = int(ax)
            proj = float(vx[idx].item()) if 0 <= idx < n else 0.0
        else:
            w = _extract_flat_tensor(ax).to(device=vx.device, dtype=vx.dtype)
            k = min(n, int(w.numel()))
            proj = float((w[:k] * vx[:k]).sum().item())
        if (proj - float(bd)) * float(sg) < -1e-5:
            return False
    return True


def _primitive_premise_anchor_match(
    ctx: Any, anchor: Any, min_cos: float = 0.5
) -> bool:
    """Match an open unknown premise closure against the current query's action coordinate."""
    if anchor is None:
        return True
    va = _extract_flat_tensor(anchor)
    na = float(va.norm().item())
    if na <= 1e-6:
        return True
    if isinstance(ctx, dict) and ("a" in ctx or "action_enc" in ctx):
        vx = _extract_flat_tensor(ctx.get("a") if "a" in ctx else ctx.get("action_enc"))
    else:
        flat = _extract_flat_tensor(ctx)
        vx = flat[-va.numel():] if flat.numel() >= va.numel() else flat
    if vx.numel() != va.numel():
        return True
    nx = float(vx.norm().item())
    if nx <= 1e-6:
        return False
    cos = float(((vx * va.to(device=vx.device, dtype=vx.dtype)).sum().item()) / (nx * na))
    return bool(cos >= float(min_cos))


def build_scoped_relation_closure(
    identity: int,
    axes: list[Any] | tuple[Any, ...],
    bounds: list[float] | tuple[float, ...],
    signs: list[float] | tuple[float, ...],
    *,
    family: int | None = None,
    generation: int = 1,
    parent: int = 0,
    condition: Any = None,
    program_scores: Any = None,
    program_score_valid: Any = None,
    program_cursor: int = 0,
    reorganizations: Any = None,
    support_episode_ids: Any = None,
    refs: Any = None,
    last_use: int | None = None,
    parent_refs: tuple[VersionRef, ...] = (),
    version: int = 1,
) -> ClosureVal:
    """Executable D_exec canonical relation closure carrying full scope & generative spec."""
    frozen_axes = tuple(
        int(a) if isinstance(a, (int, float)) else _freeze_captured_value(a)
        for a in axes
    )
    env: dict[str, Any] = {
        "identity": int(identity),
        "generation": int(generation),
        "family": int(family if family is not None else identity),
        "parent": int(parent),
        "axes": frozen_axes,
        "bounds": tuple(float(b) for b in bounds),
        "signs": tuple(float(s) for s in signs),
        "program_cursor": int(program_cursor),
    }
    if condition is not None:
        env["condition"] = _freeze_captured_value(condition)
    if program_scores is not None:
        env["program_scores"] = _freeze_captured_value(program_scores)
    if program_score_valid is not None:
        env["program_score_valid"] = _freeze_captured_value(program_score_valid)
    if reorganizations is not None:
        env["reorganizations"] = _freeze_captured_value(reorganizations)
    if support_episode_ids is not None:
        env["support_episode_ids"] = _freeze_captured_value(support_episode_ids)
    if refs is not None:
        env["refs"] = _freeze_captured_value(refs)
    if last_use is not None:
        env["last_use"] = int(last_use)
    return ClosureVal(
        param="ctx",
        body=Guard(
            pred_term=Primitive(
                "scope_halfspaces_allow",
                (Var("ctx"), Var("axes"), Var("bounds"), Var("signs")),
            ),
            then_term=Value(True),
            else_term=Value(False),
        ),
        captured_env=env,
        version_refs=parent_refs,
        obj_id=f"rel_prog:{int(identity)}",
        version=int(version),
        param_ty=PortValTy(port="ctx"),
    )


def build_unknown_premise_closure(
    unknown_id: str,
    *,
    support_count: int = 0,
    participant_id: str = "mother",
    action_anchor: list[float] | tuple[float, ...] | None = None,
    version: int = 1,
) -> ClosureVal:
    """Executable D_exec open-premise closure returning WeightedDist(open_mass = 1/(1+support))."""
    u_key = str(unknown_id) if str(unknown_id).startswith("unknown:") else f"unknown:{unknown_id}"
    return ClosureVal(
        param="ctx",
        body=Guard(
            pred_term=Primitive(
                "premise_anchor_match",
                (Var("ctx"), Var("action_anchor"), Value(0.5)),
            ),
            then_term=Primitive("open_premise_dist", (Var("support_count"),)),
            else_term=Value(None),
        ),
        captured_env={
            "unknown_id": str(unknown_id),
            "support_count": max(0, int(support_count)),
            "participant_id": str(participant_id),
            "action_anchor": action_anchor,
        },
        obj_id=u_key,
        version=int(version),
        param_ty=PortValTy(port="ctx"),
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


@dataclass(frozen=True)
class PrimitiveSuspension:
    """A native primitive yields an open continuation, not a Python call frame."""

    continuation: ContinuationVal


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


_RESUMABLE_STATUSES = (
    OutcomeStatus.OPEN_PREMISE,
    OutcomeStatus.AWAITING_EXTERNAL,
    OutcomeStatus.BUDGET_EXHAUSTED,
)


def _merge_version_refs(*ref_groups: tuple[VersionRef, ...] | list[VersionRef]) -> tuple[VersionRef, ...]:
    seen: set[tuple[str, int, str]] = set()
    merged: list[VersionRef] = []
    for grp in ref_groups:
        for r in grp:
            key = (str(r.obj_id), int(r.version), str(r.pin_mode))
            if key not in seen:
                seen.add(key)
                merged.append(r)
    return tuple(merged)


def _push_frame(
    res: EvalResult,
    frame: ContinuationFrame,
    *,
    trace_prefix: tuple[tuple[str, Any], ...] = (),
    spent_prefix: ResourceSpend = ResourceSpend(),
    extra_refs: tuple[VersionRef, ...] = (),
) -> EvalResult:
    """Attach an enclosing ContinuationFrame to a resumable EvalResult (no-op for hard failures)."""
    cont = res.continuation
    if res.status in _RESUMABLE_STATUSES and isinstance(cont, ContinuationVal):
        cont = replace(
            cont,
            frames=cont.frames + (frame,),
            version_refs=_merge_version_refs(cont.version_refs, extra_refs),
            completed_trace=trace_prefix + cont.completed_trace,
            spent_so_far=spent_prefix + cont.spent_so_far,
        )
    elif res.status in _RESUMABLE_STATUSES and isinstance(cont, WeightedDist):
        new_pending = tuple(
            WeightedAtom(
                value=replace(
                    pb.value,
                    frames=pb.value.frames + (frame,),
                    version_refs=_merge_version_refs(pb.value.version_refs, extra_refs),
                )
                if isinstance(pb.value, ContinuationVal)
                else pb.value,
                weight=pb.weight,
            )
            for pb in cont.pending_branches
        )
        cont = replace(cont, pending_branches=new_pending)
    return replace(
        res,
        continuation=cont,
        trace=trace_prefix + res.trace,
        spent=spent_prefix + res.spent,
    )


def _push_frames(res: EvalResult, frames: tuple[ContinuationFrame, ...], *, extra_refs: tuple[VersionRef, ...] = ()) -> EvalResult:
    """Append multiple outer ContinuationFrames (innermost-first) onto a resumable EvalResult."""
    out = res
    if extra_refs and out.status in _RESUMABLE_STATUSES and isinstance(out.continuation, ContinuationVal):
        out = replace(
            out,
            continuation=replace(out.continuation, version_refs=_merge_version_refs(out.continuation.version_refs, extra_refs)),
        )
    for fr in frames:
        out = _push_frame(out, fr)
    return out


def _as_dist_status(atoms: list[WeightedAtom], pending: list[WeightedAtom], defect_mass: float, open_mass: float, unexplored_mass: float) -> OutcomeStatus:
    if atoms:
        return OutcomeStatus.OK
    if pending:
        reasons = [pb.value.reason for pb in pending if isinstance(pb.value, ContinuationVal)]
        if reasons and all(r == OutcomeStatus.AWAITING_EXTERNAL for r in reasons):
            return OutcomeStatus.AWAITING_EXTERNAL
        if reasons and any(r == OutcomeStatus.BUDGET_EXHAUSTED for r in reasons) and open_mass == 0.0:
            return OutcomeStatus.BUDGET_EXHAUSTED
        if open_mass > 0.0 and defect_mass == 0.0:
            return OutcomeStatus.OPEN_PREMISE
    if open_mass > 0.0 and defect_mass == 0.0:
        return OutcomeStatus.OPEN_PREMISE
    if unexplored_mass > 0.0 and defect_mass == 0.0 and open_mass == 0.0:
        return OutcomeStatus.BUDGET_EXHAUSTED
    return OutcomeStatus.PARTIAL_FAILURE


def _eval_weighted_dist(
    term: Weighted,
    w_list: list[float],
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    """Evaluate Weighted(mode='dist') preserving defect, open, unexplored mass, and pending branches."""
    atoms: list[WeightedAtom] = []
    pending: list[WeightedAtom] = []
    defect_mass = 0.0
    open_mass = 0.0
    unexplored_mass = 0.0
    spent = ResourceSpend()
    trace: list[tuple[str, Any]] = []

    def _emit_value(val: Any, wi: float) -> None:
        nonlocal defect_mass, open_mass, unexplored_mass
        if isinstance(val, WeightedDist):
            for inner in val.atoms:
                atoms.append(WeightedAtom(value=inner.value, weight=float(wi) * float(inner.weight)))
            for inner_pb in val.pending_branches:
                pending.append(WeightedAtom(value=inner_pb.value, weight=float(wi) * float(inner_pb.weight)))
            defect_mass += float(wi) * float(val.defect_mass)
            open_mass += float(wi) * float(val.open_mass)
            unexplored_mass += float(wi) * float(val.unexplored_mass)
        else:
            atoms.append(WeightedAtom(value=val, weight=float(wi)))

    def _record_branch_outcome(res: EvalResult, wi: float, *, extra_frame: ContinuationFrame | None = None) -> None:
        nonlocal defect_mass, open_mass, unexplored_mass
        if res.status in (OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL):
            open_mass += wi
            cont = res.continuation
            if isinstance(cont, ContinuationVal):
                if extra_frame is not None:
                    cont = replace(cont, frames=cont.frames + (extra_frame,))
                pending.append(WeightedAtom(value=cont, weight=wi))
            elif isinstance(cont, WeightedDist):
                for pb in cont.pending_branches:
                    pb_val = pb.value
                    if extra_frame is not None and isinstance(pb_val, ContinuationVal):
                        pb_val = replace(pb_val, frames=pb_val.frames + (extra_frame,))
                    pending.append(WeightedAtom(value=pb_val, weight=wi * float(pb.weight)))
        elif res.status == OutcomeStatus.BUDGET_EXHAUSTED:
            unexplored_mass += wi
            if isinstance(res.continuation, ContinuationVal):
                cont = res.continuation
                if extra_frame is not None:
                    cont = replace(cont, frames=cont.frames + (extra_frame,))
                pending.append(WeightedAtom(value=cont, weight=wi))
        else:
            defect_mass += wi * (res.failure_mass if res.failure_mass > 0 else 1.0)

    def _run_cont_on_val(val: Any, weight: float) -> EvalResult:
        c_env = dict(work_env, arm_outcome=val)
        return eval_term(
            term.continuation_term,  # type: ignore[arg-type]
            c_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            _is_root=False,
        )

    for arm_idx, (arm, wi) in enumerate(zip(term.arms, w_list)):
        wi = float(wi)
        if wi <= 0.0:
            continue
        ares = eval_term(
            arm,
            work_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            _is_root=False,
        )
        spent = spent + ares.spent
        trace.extend(ares.trace)
        if ares.status == OutcomeStatus.BUDGET_EXHAUSTED:
            if isinstance(ares.continuation, ContinuationVal):
                cont = ares.continuation
                if term.continuation_term is not None:
                    cont = replace(
                        cont,
                        frames=cont.frames + (ContinuationFrame("weighted_dist_arm_cont", {"continuation_term": term.continuation_term, "env": dict(work_env)}),),
                    )
                pending.append(WeightedAtom(value=cont, weight=wi))
            for rem_arm, rem_w in zip(term.arms[arm_idx + 1 :], w_list[arm_idx + 1 :]):
                rw = float(rem_w)
                if rw <= 0.0:
                    continue
                rem_body = (
                    Bind(rem_arm, "arm_outcome", term.continuation_term)
                    if term.continuation_term is not None
                    else rem_arm
                )
                pending.append(
                    WeightedAtom(
                        value=ContinuationVal(
                            waiting_var="__budget__",
                            reason=OutcomeStatus.BUDGET_EXHAUSTED,
                            suspended_term=rem_body,
                            captured_env=dict(work_env),
                        ),
                        weight=rw,
                    )
                )
            rem_unexplored = unexplored_mass + sum(max(0.0, float(w)) for w in w_list[arm_idx:])
            dist_ex = WeightedDist(
                atoms=tuple(atoms),
                defect_mass=float(defect_mass),
                open_mass=float(open_mass),
                unexplored_mass=float(rem_unexplored),
                pending_branches=tuple(pending),
            )
            return EvalResult(
                outcome=dist_ex,
                status=OutcomeStatus.BUDGET_EXHAUSTED,
                continuation=dist_ex,
                trace=tuple(trace),
                spent=spent,
                failure_mass=float(defect_mass + open_mass + rem_unexplored),
            )
        if ares.status == OutcomeStatus.OK or (
            isinstance(ares.outcome, WeightedDist)
            and (len(ares.outcome.atoms) > 0 or len(ares.outcome.pending_branches) > 0)
            and ares.status in (OutcomeStatus.OK, OutcomeStatus.PARTIAL_FAILURE, OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL)
        ):
            if term.continuation_term is not None:
                arm_frame = ContinuationFrame("weighted_dist_arm_cont", {"continuation_term": term.continuation_term, "env": dict(work_env)})
                if isinstance(ares.outcome, WeightedDist):
                    defect_mass += wi * float(ares.outcome.defect_mass)
                    open_mass += wi * float(ares.outcome.open_mass)
                    unexplored_mass += wi * float(ares.outcome.unexplored_mass)
                    for pb in ares.outcome.pending_branches:
                        pb_val = pb.value
                        if isinstance(pb_val, ContinuationVal):
                            pb_val = replace(pb_val, frames=pb_val.frames + (arm_frame,))
                        pending.append(WeightedAtom(value=pb_val, weight=wi * float(pb.weight)))
                    inner_list = list(ares.outcome.atoms)
                    for sub_idx, inner in enumerate(inner_list):
                        w_sub = wi * float(inner.weight)
                        if w_sub <= 0.0:
                            continue
                        cres = _run_cont_on_val(inner.value, w_sub)
                        spent = spent + cres.spent
                        trace.extend(cres.trace)
                        if cres.status == OutcomeStatus.OK or (
                            cres.status == OutcomeStatus.PARTIAL_FAILURE
                            and isinstance(cres.outcome, WeightedDist)
                            and len(cres.outcome.atoms) > 0
                        ):
                            _emit_value(cres.outcome, w_sub)
                        elif cres.status == OutcomeStatus.BUDGET_EXHAUSTED:
                            _record_branch_outcome(cres, w_sub)
                            for rem_inner in inner_list[sub_idx + 1 :]:
                                rwi = wi * max(0.0, float(rem_inner.weight))
                                if rwi > 0.0:
                                    pending.append(
                                        WeightedAtom(
                                            value=ContinuationVal(
                                                waiting_var="__budget__",
                                                reason=OutcomeStatus.BUDGET_EXHAUSTED,
                                                suspended_term=term.continuation_term,
                                                captured_env=dict(work_env, arm_outcome=rem_inner.value),
                                            ),
                                            weight=rwi,
                                        )
                                    )
                            rem_sub = sum(wi * max(0.0, float(x.weight)) for x in inner_list[sub_idx:])
                            rem_outer = sum(max(0.0, float(w)) for w in w_list[arm_idx + 1 :])
                            rem_unexplored = unexplored_mass + rem_sub + rem_outer - w_sub
                            dist_ex = WeightedDist(
                                atoms=tuple(atoms),
                                defect_mass=float(defect_mass),
                                open_mass=float(open_mass),
                                unexplored_mass=float(rem_unexplored),
                                pending_branches=tuple(pending),
                            )
                            return EvalResult(
                                outcome=dist_ex,
                                status=OutcomeStatus.BUDGET_EXHAUSTED,
                                continuation=dist_ex,
                                trace=tuple(trace),
                                spent=spent,
                                failure_mass=float(defect_mass + open_mass + rem_unexplored),
                            )
                        else:
                            _record_branch_outcome(cres, w_sub)
                else:
                    cres = _run_cont_on_val(ares.outcome, wi)
                    spent = spent + cres.spent
                    trace.extend(cres.trace)
                    if cres.status == OutcomeStatus.OK or (
                        cres.status == OutcomeStatus.PARTIAL_FAILURE
                        and isinstance(cres.outcome, WeightedDist)
                        and len(cres.outcome.atoms) > 0
                    ):
                        _emit_value(cres.outcome, wi)
                    elif cres.status == OutcomeStatus.BUDGET_EXHAUSTED:
                        _record_branch_outcome(cres, wi)
                        rem_unexplored = unexplored_mass + sum(max(0.0, float(w)) for w in w_list[arm_idx + 1 :])
                        dist_ex = WeightedDist(
                            atoms=tuple(atoms),
                            defect_mass=float(defect_mass),
                            open_mass=float(open_mass),
                            unexplored_mass=float(rem_unexplored),
                            pending_branches=tuple(pending),
                        )
                        return EvalResult(
                            outcome=dist_ex,
                            status=OutcomeStatus.BUDGET_EXHAUSTED,
                            continuation=dist_ex,
                            trace=tuple(trace),
                            spent=spent,
                            failure_mass=float(defect_mass + open_mass + rem_unexplored),
                        )
                    else:
                        _record_branch_outcome(cres, wi)
            else:
                _emit_value(ares.outcome, wi)
        else:
            extra_f = (
                ContinuationFrame("weighted_dist_arm_cont", {"continuation_term": term.continuation_term, "env": dict(work_env)})
                if term.continuation_term is not None
                else None
            )
            _record_branch_outcome(ares, wi, extra_frame=extra_f)

    dist = WeightedDist(
        atoms=tuple(atoms),
        defect_mass=float(defect_mass),
        open_mass=float(open_mass),
        unexplored_mass=float(unexplored_mass),
        pending_branches=tuple(pending),
    )
    status = _as_dist_status(atoms, pending, defect_mass, open_mass, unexplored_mass)
    cont_out = dist if pending else None
    if not atoms:
        return EvalResult(
            outcome=dist,
            status=status,
            continuation=cont_out,
            trace=tuple(trace),
            spent=spent,
            failure_mass=max(1.0, float(defect_mass + open_mass + unexplored_mass)),
        )
    return EvalResult(
        outcome=dist,
        status=status,
        continuation=cont_out,
        trace=tuple(trace),
        spent=spent,
        failure_mass=float(defect_mass),
    )


def _eval_bind_dist(
    dist_in: WeightedDist,
    var_name: str,
    next_term: Term,
    bind_mode: str,
    port: str | None,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
    spent_prefix: ResourceSpend = ResourceSpend(),
) -> EvalResult:
    """Pointwise Kleisli extension of Bind over WeightedDist, preserving pending branches."""
    new_atoms: list[WeightedAtom] = []
    new_pending: list[WeightedAtom] = []
    defect_mass = float(dist_in.defect_mass)
    open_mass = float(dist_in.open_mass)
    unexplored_mass = float(dist_in.unexplored_mass)
    spent = spent_prefix
    trace: list[tuple[str, Any]] = []

    bind_frame = ContinuationFrame(
        "bind_first",
        {
            "var_name": var_name,
            "next_term": next_term,
            "bind_mode": bind_mode,
            "port": port,
            "env": dict(work_env),
        },
    )
    for pb in dist_in.pending_branches:
        pb_val = pb.value
        if isinstance(pb_val, ContinuationVal):
            pb_val = replace(pb_val, frames=pb_val.frames + (bind_frame,))
        new_pending.append(WeightedAtom(value=pb_val, weight=float(pb.weight)))

    atom_list = list(dist_in.atoms)
    for a_idx, atom in enumerate(atom_list):
        wi = float(atom.weight)
        if wi <= 0.0:
            continue
        trace.append((var_name, atom.value))
        next_env = dict(work_env)
        if bind_mode == "preserve_prior":
            next_env.setdefault(var_name, atom.value)
        else:
            next_env[var_name] = atom.value
        nres = eval_term(
            next_term,
            next_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            _is_root=False,
        )
        spent = spent + nres.spent
        trace.extend(nres.trace)
        if nres.status == OutcomeStatus.BUDGET_EXHAUSTED:
            if isinstance(nres.continuation, ContinuationVal):
                new_pending.append(WeightedAtom(value=nres.continuation, weight=wi))
            for rem_a in atom_list[a_idx + 1 :]:
                rw = float(rem_a.weight)
                if rw > 0.0:
                    rem_env = dict(work_env)
                    if bind_mode == "preserve_prior":
                        rem_env.setdefault(var_name, rem_a.value)
                    else:
                        rem_env[var_name] = rem_a.value
                    new_pending.append(
                        WeightedAtom(
                            value=ContinuationVal(
                                waiting_var="__budget__",
                                reason=OutcomeStatus.BUDGET_EXHAUSTED,
                                suspended_term=next_term,
                                captured_env=rem_env,
                            ),
                            weight=rw,
                        )
                    )
            rem_unexplored = unexplored_mass + sum(max(0.0, float(x.weight)) for x in atom_list[a_idx:])
            dist_ex = WeightedDist(
                atoms=tuple(new_atoms),
                defect_mass=float(defect_mass),
                open_mass=float(open_mass),
                unexplored_mass=float(rem_unexplored),
                pending_branches=tuple(new_pending),
            )
            return EvalResult(
                outcome=dist_ex,
                status=OutcomeStatus.BUDGET_EXHAUSTED,
                continuation=dist_ex if new_pending else None,
                trace=tuple(trace),
                spent=spent,
                failure_mass=float(defect_mass + open_mass + rem_unexplored),
            )
        if nres.status == OutcomeStatus.OK or (
            nres.status in (OutcomeStatus.PARTIAL_FAILURE, OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL)
            and isinstance(nres.outcome, WeightedDist)
        ):
            if isinstance(nres.outcome, WeightedDist):
                for inner in nres.outcome.atoms:
                    new_atoms.append(WeightedAtom(value=inner.value, weight=wi * float(inner.weight)))
                for inner_pb in nres.outcome.pending_branches:
                    new_pending.append(WeightedAtom(value=inner_pb.value, weight=wi * float(inner_pb.weight)))
                defect_mass += wi * float(nres.outcome.defect_mass)
                open_mass += wi * float(nres.outcome.open_mass)
                unexplored_mass += wi * float(nres.outcome.unexplored_mass)
            else:
                new_atoms.append(WeightedAtom(value=nres.outcome, weight=wi))
        elif nres.status in (OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL):
            open_mass += wi
            if isinstance(nres.continuation, ContinuationVal):
                new_pending.append(WeightedAtom(value=nres.continuation, weight=wi))
        else:
            defect_mass += wi * (nres.failure_mass if nres.failure_mass > 0 else 1.0)

    out_dist = WeightedDist(
        atoms=tuple(new_atoms),
        defect_mass=float(defect_mass),
        open_mass=float(open_mass),
        unexplored_mass=float(unexplored_mass),
        pending_branches=tuple(new_pending),
    )
    status = _as_dist_status(new_atoms, new_pending, defect_mass, open_mass, unexplored_mass)
    cont_out = out_dist if new_pending else None
    if not new_atoms:
        return EvalResult(
            outcome=out_dist,
            status=status,
            continuation=cont_out,
            trace=tuple(trace),
            spent=spent,
            failure_mass=max(1.0, float(defect_mass + open_mass + unexplored_mass)),
        )
    return EvalResult(
        outcome=out_dist,
        status=status,
        continuation=cont_out,
        trace=tuple(trace),
        spent=spent,
        failure_mass=float(defect_mass),
    )


def _zero_like_outcome(val: Any) -> Any:
    if torch.is_tensor(val):
        return torch.zeros_like(val)
    if isinstance(val, tuple):
        return tuple(_zero_like_outcome(v) for v in val)
    if isinstance(val, list):
        return [_zero_like_outcome(v) for v in val]
    return None


def _combine_guard_outcomes(mask: torch.Tensor, then_out: Any, else_out: Any) -> Any:
    """Elementwise batched conditional muxing over tensors or tuples of tensors."""
    if torch.is_tensor(then_out) and torch.is_tensor(else_out):
        b_len = int(mask.numel())
        t_out = then_out
        e_out = else_out.to(device=t_out.device, dtype=t_out.dtype)
        if t_out.ndim == 1 and not (t_out.dtype == torch.bool and t_out.numel() == b_len):
            t_out = t_out.unsqueeze(0).expand(b_len, -1)
        if e_out.ndim == 1 and not (e_out.dtype == torch.bool and e_out.numel() == b_len):
            e_out = e_out.unsqueeze(0).expand(b_len, -1)
        m = mask.to(device=t_out.device, dtype=torch.bool)
        if m.ndim == 1 and t_out.ndim >= 2:
            m = m.reshape(-1, *([1] * (t_out.ndim - 1)))
        return torch.where(m, t_out, e_out)
    if isinstance(then_out, tuple) and isinstance(else_out, tuple) and len(then_out) == len(else_out):
        return tuple(_combine_guard_outcomes(mask, a, b) for a, b in zip(then_out, else_out))
    if isinstance(then_out, list) and isinstance(else_out, list) and len(then_out) == len(else_out):
        return [_combine_guard_outcomes(mask, a, b) for a, b in zip(then_out, else_out)]
    if torch.is_tensor(then_out) and else_out is None:
        return _combine_guard_outcomes(mask, then_out, torch.zeros_like(then_out))
    raise TypeError(f"cannot mux Guard outcomes of types {type(then_out).__name__} and {type(else_out).__name__}")


def _step_apply_arg(
    fn_val: ClosureVal,
    arg_val: Any,
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    if fn_val.param_ty is not None and not check_exec_type(arg_val, fn_val.param_ty):
        return EvalResult(
            outcome={"type_mismatch": fn_val.param_ty.to_dict(), "got_type": type(arg_val).__name__},
            status=OutcomeStatus.PARTIAL_FAILURE,
            failure_mass=1.0,
        )
    # Strict lexical scope: body only sees captured closure env + formal parameter
    call_env = dict(fn_val.captured_env)
    call_env[fn_val.param] = arg_val
    bres = eval_term(
        fn_val.body,
        call_env,
        primitives=primitives,
        store=store,
        budget=budget,
        strict_legacy_revocation=strict_legacy_revocation,
        _is_root=False,
    )
    if fn_val.version_refs and bres.status in _RESUMABLE_STATUSES and isinstance(bres.continuation, ContinuationVal):
        bres = replace(
            bres,
            continuation=replace(
                bres.continuation,
                version_refs=_merge_version_refs(bres.continuation.version_refs, fn_val.version_refs),
            ),
        )
    return bres


def _step_apply_fn(
    fn_val_raw: Any,
    arg_term: Term,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    fn_val = fn_val_raw
    if isinstance(fn_val, VersionRef):
        if store is None:
            return EvalResult(
                outcome={"unresolved_ref": fn_val},
                status=OutcomeStatus.OPEN_PREMISE,
                continuation=ContinuationVal(
                    waiting_var=f"vref:{fn_val.obj_id}",
                    waiting_port="version_ref",
                    reason=OutcomeStatus.OPEN_PREMISE,
                    suspended_term=Apply(Value(fn_val), arg_term),
                    captured_env=dict(work_env),
                    version_refs=(fn_val,),
                ),
            )
        obj, rstatus = store.resolve(
            fn_val, strict_legacy_revocation=strict_legacy_revocation, withheld_refs=budget.withheld_refs,
        )
        if rstatus != OutcomeStatus.OK or obj is None:
            cont = (
                ContinuationVal(
                    waiting_var=f"vref:{fn_val.obj_id}",
                    waiting_port="version_ref",
                    reason=rstatus,
                    suspended_term=Apply(Value(fn_val), arg_term),
                    captured_env=dict(work_env),
                    version_refs=(fn_val,),
                )
                if rstatus in _RESUMABLE_STATUSES
                else None
            )
            return EvalResult(outcome={"blocked_ref": fn_val.to_dict()}, status=rstatus, continuation=cont)
        fn_val = obj.closure
    if not isinstance(fn_val, ClosureVal):
        raise TypeError(f"Apply expected ClosureVal or VersionRef, got {type(fn_val).__name__}")
    for ref in fn_val.version_refs:
        if store is None:
            return EvalResult(
                outcome={"unresolved_ref": ref},
                status=OutcomeStatus.OPEN_PREMISE,
                continuation=ContinuationVal(
                    waiting_var=f"vref:{ref.obj_id}",
                    waiting_port="version_ref",
                    reason=OutcomeStatus.OPEN_PREMISE,
                    suspended_term=Apply(Value(fn_val), arg_term),
                    captured_env=dict(work_env),
                    version_refs=(ref,),
                ),
            )
        _, rstatus = store.resolve(
            ref, strict_legacy_revocation=strict_legacy_revocation, withheld_refs=budget.withheld_refs,
        )
        if rstatus != OutcomeStatus.OK:
            cont = (
                ContinuationVal(
                    waiting_var=f"vref:{ref.obj_id}",
                    waiting_port="version_ref",
                    reason=rstatus,
                    suspended_term=Apply(Value(fn_val), arg_term),
                    captured_env=dict(work_env),
                    version_refs=(ref,),
                )
                if rstatus in _RESUMABLE_STATUSES
                else None
            )
            return EvalResult(outcome={"blocked_parent": ref.to_dict(), "obj_id": fn_val.obj_id}, status=rstatus, continuation=cont)
    ares = eval_term(
        arg_term,
        work_env,
        primitives=primitives,
        store=store,
        budget=budget,
        strict_legacy_revocation=strict_legacy_revocation,
        _is_root=False,
    )
    if ares.status != OutcomeStatus.OK:
        if ares.status in _RESUMABLE_STATUSES:
            return _push_frame(ares, ContinuationFrame("apply_arg", {"fn_val": fn_val}))
        return ares
    step_res = _step_apply_arg(
        fn_val,
        ares.outcome,
        primitives=primitives,
        store=store,
        budget=budget,
        strict_legacy_revocation=strict_legacy_revocation,
    )
    return replace(step_res, trace=ares.trace + step_res.trace, spent=ares.spent + step_res.spent)


def _step_guard_pred(
    pred_out: Any,
    then_term: Term,
    else_term: Term | None,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    if torch.is_tensor(pred_out) and pred_out.numel() > 1:
        mask_b = pred_out.reshape(-1).to(dtype=torch.bool)
        if bool(mask_b.all().item()):
            return eval_term(then_term, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if bool((~mask_b).all().item()):
            if else_term is not None:
                return eval_term(else_term, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
            return EvalResult(outcome=None, status=OutcomeStatus.PARTIAL_FAILURE, failure_mass=1.0)
        tres = eval_term(then_term, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if tres.status != OutcomeStatus.OK:
            if tres.status in _RESUMABLE_STATUSES:
                return _push_frame(tres, ContinuationFrame("guard_then_mux", {"mask": mask_b, "else_term": else_term, "env": dict(work_env)}))
            return tres
        if else_term is None:
            muxed = _combine_guard_outcomes(mask_b, tres.outcome, _zero_like_outcome(tres.outcome))
            return EvalResult(outcome=muxed, status=OutcomeStatus.OK, trace=tres.trace, spent=tres.spent)
        eres = eval_term(else_term, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if eres.status != OutcomeStatus.OK:
            if eres.status in _RESUMABLE_STATUSES:
                return _push_frame(
                    eres,
                    ContinuationFrame("guard_else_mux", {"mask": mask_b, "then_out": tres.outcome}),
                    trace_prefix=tres.trace,
                    spent_prefix=tres.spent,
                )
            return replace(eres, trace=tres.trace + eres.trace, spent=tres.spent + eres.spent)
        muxed = _combine_guard_outcomes(mask_b, tres.outcome, eres.outcome)
        return EvalResult(outcome=muxed, status=OutcomeStatus.OK, trace=tres.trace + eres.trace, spent=tres.spent + eres.spent)
    if _as_bool_scalar(pred_out):
        return eval_term(then_term, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
    if else_term is not None:
        return eval_term(else_term, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
    return EvalResult(outcome=None, status=OutcomeStatus.PARTIAL_FAILURE, failure_mass=1.0)


def _step_bind_first(
    first_res: EvalResult,
    var_name: str,
    next_term: Term,
    bind_mode: str,
    port: str | None,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    if isinstance(first_res.outcome, WeightedDist) and (
        first_res.status == OutcomeStatus.OK
        or len(first_res.outcome.atoms) > 0
        or len(first_res.outcome.pending_branches) > 0
    ):
        bres = _eval_bind_dist(
            first_res.outcome,
            var_name,
            next_term,
            bind_mode,
            port,
            work_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            spent_prefix=first_res.spent,
        )
        return replace(bres, trace=first_res.trace + bres.trace)
    if first_res.status != OutcomeStatus.OK:
        if first_res.status in _RESUMABLE_STATUSES:
            return _push_frame(
                first_res,
                ContinuationFrame(
                    "bind_first",
                    {"var_name": var_name, "next_term": next_term, "bind_mode": bind_mode, "port": port, "env": dict(work_env)},
                ),
            )
        return first_res
    bind_trace = ((var_name, first_res.outcome),)
    next_env = dict(work_env)
    if bind_mode == "preserve_prior":
        # Shared-variable precedence: existing bound factual value wins over downstream inference
        next_env.setdefault(var_name, first_res.outcome)
    else:
        next_env[var_name] = first_res.outcome
    nres = eval_term(
        next_term,
        next_env,
        primitives=primitives,
        store=store,
        budget=budget,
        strict_legacy_revocation=strict_legacy_revocation,
        _is_root=False,
    )
    return replace(nres, trace=first_res.trace + bind_trace + nres.trace, spent=first_res.spent + nres.spent)


def _step_weighted_consensus_tail(
    term: Weighted,
    w_raw: Any,
    arm_outcomes: list[Any],
    start_idx: int,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    trace: list[tuple[str, Any]] = []
    spent = ResourceSpend()
    collected = list(arm_outcomes)
    for idx in range(start_idx, len(term.arms)):
        prev_spent = spent
        prev_trace_len = len(trace)
        ares = eval_term(
            term.arms[idx],
            work_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            _is_root=False,
        )
        spent = spent + ares.spent
        trace.extend(ares.trace)
        if ares.status != OutcomeStatus.OK:
            if ares.status in _RESUMABLE_STATUSES:
                return _push_frame(
                    ares,
                    ContinuationFrame(
                        "weighted_consensus_arm",
                        {"term": term, "w_raw": w_raw, "done_outcomes": list(collected), "arm_idx": idx, "env": dict(work_env)},
                    ),
                    trace_prefix=tuple(trace[:prev_trace_len]),
                    spent_prefix=prev_spent,
                )
            return replace(ares, trace=tuple(trace), spent=spent)
        collected.append(ares.outcome)
    reconciled = primitives.call(term.reconciler_op, (tuple(collected), w_raw), {})
    trace.append(("consensus_reconciled", reconciled))
    if term.continuation_term is not None:
        c_env = dict(work_env, consensus=reconciled)
        cres = eval_term(
            term.continuation_term,
            c_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            _is_root=False,
        )
        trace.extend(cres.trace)
        return replace(cres, trace=tuple(trace), spent=spent + cres.spent)
    return EvalResult(outcome=reconciled, status=OutcomeStatus.OK, trace=tuple(trace), spent=spent)


def _step_weighted_weights(
    term: Weighted,
    w_raw: Any,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    w_list = [float(x) for x in (w_raw.detach().cpu().tolist() if torch.is_tensor(w_raw) else w_raw)]
    if len(w_list) != len(term.arms):
        raise ValueError("Weighted weights length must match arms count")
    if term.mode == "consensus":
        return _step_weighted_consensus_tail(
            term, w_raw, [], 0, work_env,
            primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation,
        )
    if term.mode == "dist":
        return _eval_weighted_dist(
            term, w_list, work_env,
            primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation,
        )
    # mixture mode: evaluate each arm independently; preserve failed probability mass without silent renormalization
    surviving_outcomes: list[Any] = []
    surviving_weights: list[float] = []
    failure_mass = 0.0
    spent = ResourceSpend()
    trace: list[tuple[str, Any]] = []
    for arm, wi in zip(term.arms, w_list):
        ares = eval_term(arm, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        spent = spent + ares.spent
        trace.extend(ares.trace)
        if ares.status == OutcomeStatus.OK:
            if term.continuation_term is not None:
                c_env = dict(work_env, arm_outcome=ares.outcome)
                cres = eval_term(term.continuation_term, c_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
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
            return replace(ares, trace=tuple(trace), spent=spent, failure_mass=failure_mass + wi)
        else:
            failure_mass += wi * (ares.failure_mass if ares.failure_mass > 0 else 1.0)
    total_ok = sum(surviving_weights)
    if total_ok <= 0.0:
        return EvalResult(
            outcome=None,
            status=OutcomeStatus.PARTIAL_FAILURE,
            trace=tuple(trace),
            spent=spent,
            failure_mass=max(1.0, failure_mass),
        )
    norm_ok = [w / total_ok for w in surviving_weights]
    mixed = _mix_arm_outcomes(surviving_outcomes, norm_ok)
    if isinstance(mixed, dict):
        mixed = dict(mixed, surviving_mass=total_ok, failure_mass=failure_mass)
    out_status = OutcomeStatus.PARTIAL_FAILURE if failure_mass > 0.0 else OutcomeStatus.OK
    return EvalResult(outcome=mixed, status=out_status, trace=tuple(trace), spent=spent, failure_mass=failure_mass)


def _step_bounded_loop_run(
    term: BoundedLoop,
    step_cl: Any,
    init_acc: Any,
    items: list[Any],
    start_idx: int,
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    acc = init_acc
    spent = ResourceSpend()
    trace: list[tuple[str, Any]] = []
    for idx in range(start_idx, len(items)):
        item = items[idx]
        if (idx - start_idx) >= term.max_steps:
            cont = ContinuationVal(
                waiting_var="__budget__",
                reason=OutcomeStatus.BUDGET_EXHAUSTED,
                suspended_term=None,
                frames=(
                    ContinuationFrame(
                        "loop_step_resume",
                        {"term": term, "step_cl": step_cl, "acc": acc, "items": items, "idx": idx, "env": dict(work_env)},
                    ),
                ),
                captured_env=dict(work_env),
            )
            return EvalResult(outcome=acc, status=OutcomeStatus.BUDGET_EXHAUSTED, continuation=cont, trace=tuple(trace), spent=spent)
        prev_spent = spent
        prev_trace_len = len(trace)
        sres = eval_term(
            Apply(Value(step_cl), Pair(Value(acc), Value(item))),
            work_env,
            primitives=primitives,
            store=store,
            budget=budget,
            strict_legacy_revocation=strict_legacy_revocation,
            _is_root=False,
        )
        spent = spent + sres.spent
        trace.extend(sres.trace)
        if sres.status != OutcomeStatus.OK:
            if sres.status in _RESUMABLE_STATUSES:
                return _push_frame(
                    sres,
                    ContinuationFrame(
                        "loop_step",
                        {"term": term, "step_cl": step_cl, "items": items, "idx": idx, "env": dict(work_env)},
                    ),
                    trace_prefix=tuple(trace[:prev_trace_len]),
                    spent_prefix=prev_spent,
                )
            return EvalResult(outcome=acc, status=sres.status, trace=tuple(trace), spent=spent)
        acc = sres.outcome
    return EvalResult(outcome=acc, status=OutcomeStatus.OK, trace=tuple(trace), spent=spent)


def _step_primitive_call(
    op_name: str,
    params: dict[str, Any],
    contract_version: int,
    done_args: list[Any],
    rem_args: tuple[Term, ...],
    work_env: dict[str, Any],
    *,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    arg_vals = list(done_args)
    spent = ResourceSpend()
    trace: list[tuple[str, Any]] = []
    for a_idx, a in enumerate(rem_args):
        prev_spent = spent
        prev_trace_len = len(trace)
        ares = eval_term(a, work_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        spent = spent + ares.spent
        trace.extend(ares.trace)
        if ares.status != OutcomeStatus.OK:
            if ares.status in _RESUMABLE_STATUSES:
                return _push_frame(
                    ares,
                    ContinuationFrame(
                        "primitive_arg",
                        {
                            "op_name": op_name,
                            "params": dict(params),
                            "contract_version": int(contract_version),
                            "done_args": list(arg_vals),
                            "rem_args": tuple(rem_args[a_idx + 1 :]),
                            "env": dict(work_env),
                        },
                    ),
                    trace_prefix=tuple(trace[:prev_trace_len]),
                    spent_prefix=prev_spent,
                )
            return replace(ares, trace=tuple(trace), spent=spent)
        arg_vals.append(ares.outcome)
    if not budget.try_tensor(1):
        try:
            ready_term: Term = Primitive(op_name, tuple(Value(v) for v in arg_vals), params, contract_version)
        except Exception:
            ready_term = Primitive(op_name, rem_args, params, contract_version)
        return EvalResult(
            outcome=None,
            status=OutcomeStatus.BUDGET_EXHAUSTED,
            continuation=ContinuationVal(
                waiting_var="__budget__",
                reason=OutcomeStatus.BUDGET_EXHAUSTED,
                suspended_term=ready_term,
                captured_env=dict(work_env),
            ),
            trace=tuple(trace),
            spent=spent,
        )
    out = primitives.call(op_name, tuple(arg_vals), params)
    if isinstance(out, PrimitiveSuspension):
        continuation = replace(
            out.continuation,
            completed_trace=tuple(trace) + out.continuation.completed_trace,
            spent_so_far=spent + ResourceSpend(tensor_ops=1) + out.continuation.spent_so_far,
        )
        return EvalResult(
            outcome=None, status=continuation.reason, continuation=continuation,
            trace=continuation.completed_trace, spent=continuation.spent_so_far,
        )
    return EvalResult(outcome=out, status=OutcomeStatus.OK, trace=tuple(trace), spent=spent + ResourceSpend(tensor_ops=1))


def eval_term(
    term: Term,
    env: dict[str, Any] | None = None,
    *,
    primitives: PrimitiveRegistry | None = None,
    store: LifecoreStore | None = None,
    budget: Budget | None = None,
    strict_legacy_revocation: bool = True,
    _is_root: bool = True,
) -> EvalResult:
    """Evaluate a D_exec term under explicit resource budget, provenance, lexical scoping, and partiality."""
    t0 = time.perf_counter()
    work_env = dict(env or {})
    reg = primitives if primitives is not None else PrimitiveRegistry()
    bgt = budget if budget is not None else Budget()

    if not bgt.try_step():
        return EvalResult(
            outcome=None,
            status=OutcomeStatus.BUDGET_EXHAUSTED,
            continuation=ContinuationVal(
                waiting_var="__budget__",
                reason=OutcomeStatus.BUDGET_EXHAUSTED,
                suspended_term=term,
                captured_env=dict(work_env),
            ),
            spent=ResourceSpend(eval_steps=0, wall_ms=(time.perf_counter() - t0) * 1000.0 if _is_root else 0.0),
        )

    def _finish(res: EvalResult) -> EvalResult:
        dt = (time.perf_counter() - t0) * 1000.0 if _is_root else 0.0
        return replace(res, spent=res.spent + ResourceSpend(eval_steps=1, wall_ms=dt))

    if isinstance(term, Value):
        return _finish(EvalResult(outcome=term.data, status=OutcomeStatus.OK))

    if isinstance(term, Var):
        if term.name not in work_env:
            ext_vars = work_env.get("_external_wait_vars") or ()
            is_ext = str(term.port or "").startswith("external:") or term.name in ext_vars
            status = OutcomeStatus.AWAITING_EXTERNAL if is_ext else OutcomeStatus.OPEN_PREMISE
            prov = dict(work_env.get("_open_provenance") or {})
            return _finish(
                EvalResult(
                    outcome={"open_var": term.name, "port": term.port},
                    status=status,
                    continuation=ContinuationVal(
                        waiting_var=term.name,
                        waiting_port=term.port,
                        reason=status,
                        suspended_term=term,
                        captured_env=dict(work_env),
                        provenance=prov,
                    ),
                )
            )
        return _finish(EvalResult(outcome=work_env[term.name], status=OutcomeStatus.OK))

    if isinstance(term, Pair):
        lres = eval_term(term.left, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if lres.status != OutcomeStatus.OK:
            if lres.status in _RESUMABLE_STATUSES:
                return _finish(_push_frame(lres, ContinuationFrame("pair_left", {"right": term.right, "env": dict(work_env)})))
            return _finish(lres)
        rres = eval_term(term.right, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if rres.status != OutcomeStatus.OK:
            if rres.status in _RESUMABLE_STATUSES:
                return _finish(
                    _push_frame(
                        rres,
                        ContinuationFrame("pair_right", {"left_val": lres.outcome}),
                        trace_prefix=lres.trace,
                        spent_prefix=lres.spent,
                    )
                )
            return _finish(replace(rres, trace=lres.trace + rres.trace, spent=lres.spent + rres.spent))
        return _finish(
            EvalResult(
                outcome=(lres.outcome, rres.outcome),
                status=OutcomeStatus.OK,
                trace=lres.trace + rres.trace,
                spent=lres.spent + rres.spent,
            )
        )

    if isinstance(term, Project):
        pres = eval_term(term.pair_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if pres.status != OutcomeStatus.OK:
            if pres.status in _RESUMABLE_STATUSES:
                return _finish(_push_frame(pres, ContinuationFrame("project", {"index": int(term.index)})))
            return _finish(pres)
        return _finish(EvalResult(outcome=pres.outcome[term.index], status=OutcomeStatus.OK, trace=pres.trace, spent=pres.spent))

    if isinstance(term, Lambda):
        needed = free_vars(term.body) - {term.param} if term.capture_keys is None else term.capture_keys
        captured = {}
        for k in needed:
            if k == term.param or k not in work_env:
                continue
            v = work_env[k]
            try:
                value_to_dict(v)
                captured[k] = _freeze_captured_value(v)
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
        fres = eval_term(term.fn_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if fres.status != OutcomeStatus.OK:
            if fres.status in _RESUMABLE_STATUSES:
                return _finish(_push_frame(fres, ContinuationFrame("apply_fn", {"arg_term": term.arg_term, "env": dict(work_env)})))
            return _finish(fres)
        step_res = _step_apply_fn(
            fres.outcome,
            term.arg_term,
            work_env,
            primitives=reg,
            store=store,
            budget=bgt,
            strict_legacy_revocation=strict_legacy_revocation,
        )
        return _finish(replace(step_res, trace=fres.trace + step_res.trace, spent=fres.spent + step_res.spent))

    if isinstance(term, Guard):
        pres = eval_term(term.pred_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if pres.status != OutcomeStatus.OK:
            if pres.status in _RESUMABLE_STATUSES:
                return _finish(
                    _push_frame(
                        pres,
                        ContinuationFrame("guard_pred", {"then_term": term.then_term, "else_term": term.else_term, "env": dict(work_env)}),
                    )
                )
            return _finish(pres)
        step_res = _step_guard_pred(
            pres.outcome,
            term.then_term,
            term.else_term,
            work_env,
            primitives=reg,
            store=store,
            budget=bgt,
            strict_legacy_revocation=strict_legacy_revocation,
        )
        return _finish(replace(step_res, trace=pres.trace + step_res.trace, spent=pres.spent + step_res.spent))

    if isinstance(term, Bind):
        fres = eval_term(term.first_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        return _finish(
            _step_bind_first(
                fres,
                term.var_name,
                term.next_term,
                term.bind_mode,
                term.port,
                work_env,
                primitives=reg,
                store=store,
                budget=bgt,
                strict_legacy_revocation=strict_legacy_revocation,
            )
        )

    if isinstance(term, Weighted):
        wres = eval_term(term.weights_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if wres.status != OutcomeStatus.OK:
            if wres.status in _RESUMABLE_STATUSES:
                return _finish(_push_frame(wres, ContinuationFrame("weighted_weights", {"term": term, "env": dict(work_env)})))
            return _finish(wres)
        step_res = _step_weighted_weights(
            term,
            wres.outcome,
            work_env,
            primitives=reg,
            store=store,
            budget=bgt,
            strict_legacy_revocation=strict_legacy_revocation,
        )
        return _finish(replace(step_res, trace=wres.trace + step_res.trace, spent=wres.spent + step_res.spent))

    if isinstance(term, BoundedLoop):
        ires = eval_term(term.init_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if ires.status != OutcomeStatus.OK:
            if ires.status in _RESUMABLE_STATUSES:
                return _finish(_push_frame(ires, ContinuationFrame("loop_init", {"term": term, "env": dict(work_env)})))
            return _finish(ires)
        it_res = eval_term(term.items_term, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if it_res.status != OutcomeStatus.OK:
            if it_res.status in _RESUMABLE_STATUSES:
                return _finish(
                    _push_frame(
                        it_res,
                        ContinuationFrame("loop_items", {"term": term, "acc": ires.outcome, "env": dict(work_env)}),
                        trace_prefix=ires.trace,
                        spent_prefix=ires.spent,
                    )
                )
            return _finish(replace(it_res, trace=ires.trace + it_res.trace, spent=ires.spent + it_res.spent))
        fres = eval_term(term.step_lambda, work_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if fres.status != OutcomeStatus.OK:
            if fres.status in _RESUMABLE_STATUSES:
                return _finish(
                    _push_frame(
                        fres,
                        ContinuationFrame("loop_fn", {"term": term, "acc": ires.outcome, "items": list(it_res.outcome), "env": dict(work_env)}),
                        trace_prefix=ires.trace + it_res.trace,
                        spent_prefix=ires.spent + it_res.spent,
                    )
                )
            return _finish(replace(fres, trace=ires.trace + it_res.trace + fres.trace, spent=ires.spent + it_res.spent + fres.spent))
        lres = _step_bounded_loop_run(
            term,
            fres.outcome,
            ires.outcome,
            list(it_res.outcome),
            0,
            work_env,
            primitives=reg,
            store=store,
            budget=bgt,
            strict_legacy_revocation=strict_legacy_revocation,
        )
        return _finish(replace(lres, trace=ires.trace + it_res.trace + fres.trace + lres.trace, spent=ires.spent + it_res.spent + fres.spent + lres.spent))

    if isinstance(term, Primitive):
        return _finish(
            _step_primitive_call(
                term.op_name,
                term.params,
                term.contract_version,
                [],
                term.args,
                work_env,
                primitives=reg,
                store=store,
                budget=bgt,
                strict_legacy_revocation=strict_legacy_revocation,
            )
        )

    raise TypeError(f"unsupported Term: {type(term).__name__}")


evaluate = eval_term


def _unwind_frame(
    frame: ContinuationFrame,
    cur_res: EvalResult,
    extra_env: dict[str, Any] | None,
    *,
    supplied_env: dict[str, Any] | None = None,
    primitives: PrimitiveRegistry,
    store: LifecoreStore | None,
    budget: Budget,
    strict_legacy_revocation: bool,
) -> EvalResult:
    d = frame.data
    def _env_with(base_env: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if supplied_env:
            out.update(supplied_env)
        out.update(base_env)
        if extra_env:
            out.update(extra_env)
        return out

    kind = frame.kind
    if kind == "pair_left":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        rres = eval_term(d["right"], _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if rres.status != OutcomeStatus.OK:
            if rres.status in _RESUMABLE_STATUSES:
                return _push_frame(rres, ContinuationFrame("pair_right", {"left_val": cur_res.outcome}), trace_prefix=cur_res.trace, spent_prefix=cur_res.spent)
            return replace(rres, trace=cur_res.trace + rres.trace, spent=cur_res.spent + rres.spent)
        return EvalResult(outcome=(cur_res.outcome, rres.outcome), status=OutcomeStatus.OK, trace=cur_res.trace + rres.trace, spent=cur_res.spent + rres.spent)

    if kind == "pair_right":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        return EvalResult(outcome=(d["left_val"], cur_res.outcome), status=OutcomeStatus.OK, trace=cur_res.trace, spent=cur_res.spent)

    if kind == "project":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        return EvalResult(outcome=cur_res.outcome[int(d["index"])], status=OutcomeStatus.OK, trace=cur_res.trace, spent=cur_res.spent)

    if kind == "apply_fn":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        step_res = _step_apply_fn(cur_res.outcome, d["arg_term"], _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(step_res, trace=cur_res.trace + step_res.trace, spent=cur_res.spent + step_res.spent)

    if kind == "apply_arg":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        step_res = _step_apply_arg(d["fn_val"], cur_res.outcome, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(step_res, trace=cur_res.trace + step_res.trace, spent=cur_res.spent + step_res.spent)

    if kind == "guard_pred":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        step_res = _step_guard_pred(cur_res.outcome, d["then_term"], d.get("else_term"), _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(step_res, trace=cur_res.trace + step_res.trace, spent=cur_res.spent + step_res.spent)

    if kind == "guard_then_mux":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        mask_b = d["mask"]
        else_term = d.get("else_term")
        if else_term is None:
            muxed = _combine_guard_outcomes(mask_b, cur_res.outcome, _zero_like_outcome(cur_res.outcome))
            return EvalResult(outcome=muxed, status=OutcomeStatus.OK, trace=cur_res.trace, spent=cur_res.spent)
        eres = eval_term(else_term, _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if eres.status != OutcomeStatus.OK:
            if eres.status in _RESUMABLE_STATUSES:
                return _push_frame(eres, ContinuationFrame("guard_else_mux", {"mask": mask_b, "then_out": cur_res.outcome}), trace_prefix=cur_res.trace, spent_prefix=cur_res.spent)
            return replace(eres, trace=cur_res.trace + eres.trace, spent=cur_res.spent + eres.spent)
        muxed = _combine_guard_outcomes(mask_b, cur_res.outcome, eres.outcome)
        return EvalResult(outcome=muxed, status=OutcomeStatus.OK, trace=cur_res.trace + eres.trace, spent=cur_res.spent + eres.spent)

    if kind == "guard_else_mux":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        muxed = _combine_guard_outcomes(d["mask"], d["then_out"], cur_res.outcome)
        return EvalResult(outcome=muxed, status=OutcomeStatus.OK, trace=cur_res.trace, spent=cur_res.spent)

    if kind == "bind_first":
        return _step_bind_first(
            cur_res, d["var_name"], d["next_term"], d.get("bind_mode", "monadic"), d.get("port"),
            _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation,
        )

    if kind == "weighted_weights":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        step_res = _step_weighted_weights(d["term"], cur_res.outcome, _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(step_res, trace=cur_res.trace + step_res.trace, spent=cur_res.spent + step_res.spent)

    if kind == "weighted_consensus_arm":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        done = list(d["done_outcomes"]) + [cur_res.outcome]
        step_res = _step_weighted_consensus_tail(
            d["term"], d["w_raw"], done, int(d["arm_idx"]) + 1, _env_with(d["env"]),
            primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation,
        )
        return replace(step_res, trace=cur_res.trace + step_res.trace, spent=cur_res.spent + step_res.spent)

    if kind == "weighted_dist_arm_cont":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        c_env = _env_with(d["env"])
        c_env["arm_outcome"] = cur_res.outcome
        cres = eval_term(d["continuation_term"], c_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        return replace(cres, trace=cur_res.trace + cres.trace, spent=cur_res.spent + cres.spent)

    if kind == "loop_init":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        term = d["term"]
        l_env = _env_with(d["env"])
        it_res = eval_term(term.items_term, l_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if it_res.status != OutcomeStatus.OK:
            if it_res.status in _RESUMABLE_STATUSES:
                return _push_frame(it_res, ContinuationFrame("loop_items", {"term": term, "acc": cur_res.outcome, "env": l_env}), trace_prefix=cur_res.trace, spent_prefix=cur_res.spent)
            return replace(it_res, trace=cur_res.trace + it_res.trace, spent=cur_res.spent + it_res.spent)
        fres = eval_term(term.step_lambda, l_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if fres.status != OutcomeStatus.OK:
            if fres.status in _RESUMABLE_STATUSES:
                return _push_frame(fres, ContinuationFrame("loop_fn", {"term": term, "acc": cur_res.outcome, "items": list(it_res.outcome), "env": l_env}), trace_prefix=cur_res.trace + it_res.trace, spent_prefix=cur_res.spent + it_res.spent)
            return replace(fres, trace=cur_res.trace + it_res.trace + fres.trace, spent=cur_res.spent + it_res.spent + fres.spent)
        lres = _step_bounded_loop_run(term, fres.outcome, cur_res.outcome, list(it_res.outcome), 0, l_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(lres, trace=cur_res.trace + it_res.trace + fres.trace + lres.trace, spent=cur_res.spent + it_res.spent + fres.spent + lres.spent)

    if kind == "loop_items":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        term = d["term"]
        l_env = _env_with(d["env"])
        items = list(cur_res.outcome)
        fres = eval_term(term.step_lambda, l_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation, _is_root=False)
        if fres.status != OutcomeStatus.OK:
            if fres.status in _RESUMABLE_STATUSES:
                return _push_frame(fres, ContinuationFrame("loop_fn", {"term": term, "acc": d["acc"], "items": items, "env": l_env}), trace_prefix=cur_res.trace, spent_prefix=cur_res.spent)
            return replace(fres, trace=cur_res.trace + fres.trace, spent=cur_res.spent + fres.spent)
        lres = _step_bounded_loop_run(term, fres.outcome, d["acc"], items, 0, l_env, primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(lres, trace=cur_res.trace + fres.trace + lres.trace, spent=cur_res.spent + fres.spent + lres.spent)

    if kind == "loop_fn":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        lres = _step_bounded_loop_run(d["term"], cur_res.outcome, d["acc"], list(d["items"]), 0, _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(lres, trace=cur_res.trace + lres.trace, spent=cur_res.spent + lres.spent)

    if kind == "loop_step":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        lres = _step_bounded_loop_run(d["term"], d["step_cl"], cur_res.outcome, list(d["items"]), int(d["idx"]) + 1, _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)
        return replace(lres, trace=cur_res.trace + lres.trace, spent=cur_res.spent + lres.spent)

    if kind == "loop_step_resume":
        return _step_bounded_loop_run(d["term"], d["step_cl"], d["acc"], list(d["items"]), int(d["idx"]), _env_with(d["env"]), primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation)

    if kind == "primitive_arg":
        if cur_res.status != OutcomeStatus.OK:
            return _push_frame(cur_res, frame) if cur_res.status in _RESUMABLE_STATUSES else cur_res
        done = list(d["done_args"]) + [cur_res.outcome]
        pres = _step_primitive_call(
            d["op_name"], d["params"], int(d.get("contract_version", 1)), done, tuple(d["rem_args"]), _env_with(d["env"]),
            primitives=primitives, store=store, budget=budget, strict_legacy_revocation=strict_legacy_revocation,
        )
        return replace(pres, trace=cur_res.trace + pres.trace, spent=cur_res.spent + pres.spent)

    raise ValueError(f"unknown ContinuationFrame kind: {kind}")


def _with_supplied_env(res: EvalResult, supplied_env: dict[str, Any]) -> EvalResult:
    if not supplied_env or res.status not in _RESUMABLE_STATUSES:
        return res
    cont = res.continuation
    if isinstance(cont, ContinuationVal):
        prov = dict(cont.provenance)
        prev = dict(prov.get("_supplied_env") or {})
        merged = dict(supplied_env)
        merged.update(prev)
        prov["_supplied_env"] = merged
        return replace(res, continuation=replace(cont, provenance=prov))
    if isinstance(cont, WeightedDist):
        def _upd_pb(pb: WeightedAtom) -> WeightedAtom:
            if isinstance(pb.value, ContinuationVal):
                p = dict(pb.value.provenance)
                prev = dict(p.get("_supplied_env") or {})
                merged = dict(supplied_env)
                merged.update(prev)
                p["_supplied_env"] = merged
                return WeightedAtom(value=replace(pb.value, provenance=p), weight=pb.weight)
            return pb
        return replace(res, continuation=replace(cont, pending_branches=tuple(_upd_pb(pb) for pb in cont.pending_branches)))
    return res


def resume(
    continuation: ContinuationVal | WeightedDist,
    supplied_value: Any = None,
    budget: Budget | None = None,
    *,
    var_name: str | None = None,
    primitives: PrimitiveRegistry | None = None,
    store: LifecoreStore | None = None,
    strict_legacy_revocation: bool = True,
    extra_env: dict[str, Any] | None = None,
    supply_mode: str = "hypothetical",
    receipt_verifier: Callable[[dict[str, Any], Any], bool] | None = None,
    receipt_context: Any = None,
) -> EvalResult:
    """Resume an open or budget-suspended D_exec continuation (single or WeightedDist branch set)."""
    t0 = time.perf_counter()
    reg = primitives if primitives is not None else PrimitiveRegistry()
    bgt = budget if budget is not None else Budget()

    if isinstance(continuation, WeightedDist):
        atoms = list(continuation.atoms)
        new_pending: list[WeightedAtom] = []
        defect_mass = float(continuation.defect_mass)
        open_mass = 0.0
        unexplored_mass = 0.0
        spent = ResourceSpend()
        trace: list[tuple[str, Any]] = []
        for pb in continuation.pending_branches:
            wi = float(pb.weight)
            branch_cont = pb.value
            if not isinstance(branch_cont, ContinuationVal):
                atoms.append(WeightedAtom(value=branch_cont, weight=wi))
                continue
            if var_name is not None and branch_cont.waiting_var != var_name and branch_cont.reason != OutcomeStatus.BUDGET_EXHAUSTED:
                new_pending.append(pb)
                if branch_cont.reason == OutcomeStatus.BUDGET_EXHAUSTED:
                    unexplored_mass += wi
                else:
                    open_mass += wi
                continue
            rres = resume(
                branch_cont,
                supplied_value,
                budget=bgt,
                var_name=var_name,
                primitives=reg,
                store=store,
                strict_legacy_revocation=strict_legacy_revocation,
                extra_env=extra_env,
                supply_mode=supply_mode,
                receipt_verifier=receipt_verifier,
                receipt_context=receipt_context,
            )
            spent = spent + rres.spent
            trace.extend(rres.trace)
            if rres.status == OutcomeStatus.OK or (
                isinstance(rres.outcome, WeightedDist)
                and rres.status in (OutcomeStatus.PARTIAL_FAILURE, OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL)
            ):
                if isinstance(rres.outcome, WeightedDist):
                    for inner in rres.outcome.atoms:
                        atoms.append(WeightedAtom(value=inner.value, weight=wi * float(inner.weight)))
                    for inner_pb in rres.outcome.pending_branches:
                        new_pending.append(WeightedAtom(value=inner_pb.value, weight=wi * float(inner_pb.weight)))
                    defect_mass += wi * float(rres.outcome.defect_mass)
                    open_mass += wi * float(rres.outcome.open_mass)
                    unexplored_mass += wi * float(rres.outcome.unexplored_mass)
                else:
                    atoms.append(WeightedAtom(value=rres.outcome, weight=wi))
            elif rres.status in (OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL) and isinstance(rres.continuation, ContinuationVal):
                open_mass += wi
                new_pending.append(WeightedAtom(value=rres.continuation, weight=wi))
            elif rres.status == OutcomeStatus.BUDGET_EXHAUSTED and isinstance(rres.continuation, ContinuationVal):
                unexplored_mass += wi
                new_pending.append(WeightedAtom(value=rres.continuation, weight=wi))
            else:
                defect_mass += wi * (rres.failure_mass if rres.failure_mass > 0 else 1.0)
        dist = WeightedDist(
            atoms=tuple(atoms),
            defect_mass=float(defect_mass),
            open_mass=float(open_mass),
            unexplored_mass=float(unexplored_mass),
            pending_branches=tuple(new_pending),
        )
        status = _as_dist_status(atoms, new_pending, defect_mass, open_mass, unexplored_mass)
        dt = (time.perf_counter() - t0) * 1000.0
        return EvalResult(
            outcome=dist,
            status=status,
            continuation=dist if new_pending else None,
            trace=tuple(trace),
            spent=spent + ResourceSpend(wall_ms=dt),
            failure_mass=float(defect_mass) if atoms else max(1.0, float(defect_mass + open_mass + unexplored_mass)),
        )

    if not isinstance(continuation, ContinuationVal):
        raise TypeError(f"resume expected ContinuationVal or WeightedDist, got {type(continuation).__name__}")

    if continuation.reason == OutcomeStatus.AWAITING_EXTERNAL and continuation.provenance.get("require_verified_receipt"):
        if supply_mode == "factual":
            ctx = receipt_context if receipt_context is not None else supplied_value
            if receipt_verifier is None or not bool(receipt_verifier(continuation.provenance, ctx)):
                return EvalResult(
                    outcome={"rejected_receipt": dict(continuation.provenance)},
                    status=OutcomeStatus.PARTIAL_FAILURE,
                    failure_mass=1.0,
                )
        elif supply_mode != "hypothetical":
            raise ValueError(f"unsupported supply_mode: {supply_mode}")

    if store is not None:
        for ref in continuation.version_refs:
            _, rstatus = store.resolve(ref, strict_legacy_revocation=strict_legacy_revocation, withheld_refs=bgt.withheld_refs)
            if rstatus != OutcomeStatus.OK:
                return EvalResult(
                    outcome={"blocked_ref": ref.to_dict()},
                    status=rstatus,
                    continuation=continuation if rstatus in _RESUMABLE_STATUSES else None,
                    trace=continuation.completed_trace,
                    spent=continuation.spent_so_far,
                    failure_mass=0.0 if rstatus in _RESUMABLE_STATUSES else 1.0,
                )

    merged_extra = dict(extra_env or {})
    supplied_env: dict[str, Any] = dict(continuation.provenance.get("_supplied_env") or {})
    supplied_env.update(merged_extra)
    if var_name is not None:
        supplied_env[var_name] = supplied_value
    elif continuation.waiting_var and continuation.waiting_var != "__budget__" and continuation.reason != OutcomeStatus.BUDGET_EXHAUSTED:
        supplied_env[continuation.waiting_var] = supplied_value

    if supply_mode == "hypothetical":
        branch_trace: tuple[tuple[str, Any], ...] = (("__branch_mode__", "hypothetical"),)
    else:
        branch_trace = ()

    if continuation.reason == OutcomeStatus.BUDGET_EXHAUSTED:
        if continuation.frames and continuation.frames[0].kind == "loop_step_resume":
            cur_res = _unwind_frame(
                continuation.frames[0],
                EvalResult(outcome=None, status=OutcomeStatus.OK),
                merged_extra,
                supplied_env=supplied_env,
                primitives=reg,
                store=store,
                budget=bgt,
                strict_legacy_revocation=strict_legacy_revocation,
            )
            rem_frames = continuation.frames[1:]
        elif continuation.suspended_term is not None:
            r_env = dict(supplied_env)
            r_env.update(continuation.captured_env)
            r_env.update(merged_extra)
            if var_name is not None:
                r_env[var_name] = supplied_value
            cur_res = eval_term(
                continuation.suspended_term,
                r_env,
                primitives=reg,
                store=store,
                budget=bgt,
                strict_legacy_revocation=strict_legacy_revocation,
                _is_root=False,
            )
            rem_frames = continuation.frames
        else:
            cur_res = EvalResult(outcome=supplied_value, status=OutcomeStatus.OK)
            rem_frames = continuation.frames
    else:
        if var_name is not None and var_name != continuation.waiting_var:
            aug_env = dict(continuation.captured_env)
            aug_env.update(merged_extra)
            aug_env[var_name] = supplied_value
            new_prov = dict(continuation.provenance)
            new_prov["_supplied_env"] = supplied_env
            updated = replace(continuation, captured_env=aug_env, provenance=new_prov)
            return EvalResult(
                outcome={"open_var": continuation.waiting_var, "port": continuation.waiting_port},
                status=continuation.reason,
                continuation=updated,
                trace=continuation.completed_trace,
                spent=continuation.spent_so_far,
            )
        if continuation.expected_ty is not None and not check_exec_type(supplied_value, continuation.expected_ty):
            return EvalResult(
                outcome={"type_mismatch": continuation.expected_ty.to_dict(), "got_type": type(supplied_value).__name__},
                status=OutcomeStatus.PARTIAL_FAILURE,
                trace=continuation.completed_trace,
                spent=continuation.spent_so_far,
                failure_mass=1.0,
            )
        if continuation.waiting_port == "version_ref" and continuation.suspended_term is not None:
            r_env = dict(supplied_env)
            r_env.update(continuation.captured_env)
            r_env.update(merged_extra)
            cur_res = eval_term(
                continuation.suspended_term,
                r_env,
                primitives=reg,
                store=store,
                budget=bgt,
                strict_legacy_revocation=strict_legacy_revocation,
                _is_root=False,
            )
        else:
            cur_res = EvalResult(
                outcome=supplied_value,
                status=OutcomeStatus.OK,
                trace=((continuation.waiting_var, supplied_value),) if continuation.waiting_var != "__budget__" else (),
            )
        rem_frames = continuation.frames

    total_trace: tuple[tuple[str, Any], ...] = continuation.completed_trace + branch_trace + cur_res.trace
    total_spent: ResourceSpend = continuation.spent_so_far + cur_res.spent
    cur_res = replace(cur_res, trace=total_trace, spent=total_spent)

    for idx, frame in enumerate(rem_frames):
        if cur_res.status != OutcomeStatus.OK:
            return _with_supplied_env(_push_frames(cur_res, rem_frames[idx:], extra_refs=continuation.version_refs), supplied_env)
        next_res = _unwind_frame(
            frame,
            cur_res,
            merged_extra,
            supplied_env=supplied_env,
            primitives=reg,
            store=store,
            budget=bgt,
            strict_legacy_revocation=strict_legacy_revocation,
        )
        cur_res = next_res
        if cur_res.status != OutcomeStatus.OK:
            return _with_supplied_env(_push_frames(cur_res, rem_frames[idx + 1 :], extra_refs=continuation.version_refs), supplied_env)

    dt = (time.perf_counter() - t0) * 1000.0
    out_res = replace(cur_res, spent=cur_res.spent + ResourceSpend(wall_ms=dt))
    return _with_supplied_env(out_res, supplied_env)


def _collect_refs_in_value(val: Any, tracking_ids: set[str], pinned_ids: set[str], store: LifecoreStore | None, visited_objs: set[str]) -> None:
    if isinstance(val, VersionRef):
        if val.pin_mode == "pinned":
            pinned_ids.add(val.obj_id)
        else:
            tracking_ids.add(val.obj_id)
            if store is not None and val.obj_id not in visited_objs and val.obj_id in store.records:
                visited_objs.add(val.obj_id)
                _collect_refs_in_closure(store.records[val.obj_id].closure, tracking_ids, pinned_ids, store, visited_objs)
    elif isinstance(val, ClosureVal):
        _collect_refs_in_closure(val, tracking_ids, pinned_ids, store, visited_objs)
    elif isinstance(val, (tuple, list)):
        for item in val:
            _collect_refs_in_value(item, tracking_ids, pinned_ids, store, visited_objs)
    elif isinstance(val, dict):
        for item in val.values():
            _collect_refs_in_value(item, tracking_ids, pinned_ids, store, visited_objs)


def _collect_refs_in_closure(cl: ClosureVal, tracking_ids: set[str], pinned_ids: set[str], store: LifecoreStore | None, visited_objs: set[str]) -> None:
    if cl.obj_id:
        tracking_ids.add(cl.obj_id)
    for ref in cl.version_refs:
        _collect_refs_in_value(ref, tracking_ids, pinned_ids, store, visited_objs)
    t2, p2 = collect_version_refs(cl.body, store=store, _visited=visited_objs)
    tracking_ids |= t2
    pinned_ids |= p2
    for v in cl.captured_env.values():
        _collect_refs_in_value(v, tracking_ids, pinned_ids, store, visited_objs)


def collect_version_refs(term: Term, *, store: LifecoreStore | None = None, _visited: set[str] | None = None) -> tuple[set[str], set[str]]:
    """Return `(tracking_obj_ids, pinned_obj_ids)` referenced directly or transitively by `term`."""
    tracking_ids: set[str] = set()
    pinned_ids: set[str] = set()
    visited = set() if _visited is None else _visited

    def _walk(t: Term) -> None:
        if isinstance(t, Value):
            _collect_refs_in_value(t.data, tracking_ids, pinned_ids, store, visited)
        elif isinstance(t, Var):
            return
        elif isinstance(t, Pair):
            _walk(t.left)
            _walk(t.right)
        elif isinstance(t, Project):
            _walk(t.pair_term)
        elif isinstance(t, Lambda):
            for ref in t.version_refs:
                _collect_refs_in_value(ref, tracking_ids, pinned_ids, store, visited)
            _walk(t.body)
        elif isinstance(t, Apply):
            _walk(t.fn_term)
            _walk(t.arg_term)
        elif isinstance(t, Guard):
            _walk(t.pred_term)
            _walk(t.then_term)
            if t.else_term is not None:
                _walk(t.else_term)
        elif isinstance(t, Weighted):
            _walk(t.weights_term)
            for arm in t.arms:
                _walk(arm)
            if t.continuation_term is not None:
                _walk(t.continuation_term)
        elif isinstance(t, Bind):
            _walk(t.first_term)
            _walk(t.next_term)
        elif isinstance(t, BoundedLoop):
            _walk(t.step_lambda)
            _walk(t.init_term)
            _walk(t.items_term)
        elif isinstance(t, Primitive):
            for a in t.args:
                _walk(a)

    _walk(term)
    return tracking_ids, pinned_ids


def _term_is_affected(
    term: Term,
    env: dict[str, Any],
    changed_vars: set[str],
    edit_target: str | None,
    *,
    store: LifecoreStore | None,
) -> bool:
    fvs = free_vars(term)
    if fvs & changed_vars:
        return True
    if edit_target is None:
        return False
    tracking, _pinned = collect_version_refs(term, store=store)
    if edit_target in tracking:
        return True
    for v in fvs:
        if v in env:
            t_v: set[str] = set()
            p_v: set[str] = set()
            _collect_refs_in_value(env[v], t_v, p_v, store, set())
            if edit_target in t_v:
                return True
    return False


def propagate(
    term: Term,
    environment: dict[str, Any] | None = None,
    edit: EditSpec | None = None,
    env_change: dict[str, Any] | None = None,
    *,
    prior_result: EvalResult | None = None,
    primitives: PrimitiveRegistry | None = None,
    store: LifecoreStore | None = None,
    budget: Budget | None = None,
    strict_legacy_revocation: bool = True,
) -> EvalResult:
    """Propagate an edit and/or environment delta through `term`, inheriting unchanged parts (V9)."""
    work_env = dict(environment or {})
    delta_env = dict(env_change or {})
    changed_vars = set(delta_env.keys())
    next_env = dict(work_env)
    next_env.update(delta_env)
    edit_target = None if edit is None else str(edit.target_id)
    reg = primitives if primitives is not None else PrimitiveRegistry()
    bgt = budget if budget is not None else Budget()

    if prior_result is not None and prior_result.status == OutcomeStatus.OK:
        if not _term_is_affected(term, work_env, changed_vars, edit_target, store=store):
            return replace(
                prior_result,
                trace=prior_result.trace + (("__propagate__", "reused_unchanged"),),
                spent=ResourceSpend(),
            )
        if isinstance(term, Pair) and isinstance(prior_result.outcome, tuple) and len(prior_result.outcome) == 2:
            l_aff = _term_is_affected(term.left, work_env, changed_vars, edit_target, store=store)
            r_aff = _term_is_affected(term.right, work_env, changed_vars, edit_target, store=store)
            if l_aff and not r_aff:
                lres = propagate(
                    term.left, work_env, edit, env_change,
                    prior_result=EvalResult(outcome=prior_result.outcome[0], status=OutcomeStatus.OK),
                    primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation,
                )
                if lres.status == OutcomeStatus.OK:
                    return EvalResult(
                        outcome=(lres.outcome, prior_result.outcome[1]),
                        status=OutcomeStatus.OK,
                        trace=lres.trace + (("__propagate__", "reused_right"),),
                        spent=lres.spent,
                    )
            elif r_aff and not l_aff:
                rres = propagate(
                    term.right, work_env, edit, env_change,
                    prior_result=EvalResult(outcome=prior_result.outcome[1], status=OutcomeStatus.OK),
                    primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation,
                )
                if rres.status == OutcomeStatus.OK:
                    return EvalResult(
                        outcome=(prior_result.outcome[0], rres.outcome),
                        status=OutcomeStatus.OK,
                        trace=(("__propagate__", "reused_left"),) + rres.trace,
                        spent=rres.spent,
                    )
        if isinstance(term, Bind) and not _term_is_affected(term.first_term, work_env, changed_vars, edit_target, store=store):
            bound_hits = [val for k, val in prior_result.trace if k == term.var_name]
            if bound_hits:
                reused_val = bound_hits[0]
                if not isinstance(reused_val, WeightedDist):
                    bind_env = dict(next_env)
                    if term.bind_mode == "preserve_prior":
                        bind_env.setdefault(term.var_name, reused_val)
                    else:
                        bind_env[term.var_name] = reused_val
                    nres = eval_term(
                        term.next_term, bind_env,
                        primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation,
                    )
                    return replace(nres, trace=(("__propagate__", f"reused_bind:{term.var_name}"),) + nres.trace)
        if edit is not None and edit.transport is not None and isinstance(term, Apply):
            tr = edit.transport
            certified = bool((isinstance(tr, RetractionTransport) and tr.certified) or (isinstance(tr, dict) and tr.get("certified")))
            fn_t = term.fn_term
            matches_target = (
                (isinstance(fn_t, Value) and isinstance(fn_t.data, ClosureVal) and fn_t.data.obj_id == edit_target)
                or (isinstance(fn_t, Value) and isinstance(fn_t.data, VersionRef) and fn_t.data.obj_id == edit_target and fn_t.data.pin_mode != "pinned")
            )
            if certified and matches_target and not _term_is_affected(term.arg_term, work_env, changed_vars, None, store=store):
                ares = eval_term(term.arg_term, next_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation)
                if ares.status == OutcomeStatus.OK:
                    patched = eval_incremental_patch(
                        prior_result, edit, x_new=ares.outcome, primitives=reg, store=store, budget=bgt,
                    )
                    return replace(patched, trace=patched.trace + (("__propagate__", "certified_transport"),))

    return eval_term(
        term, next_env, primitives=reg, store=store, budget=bgt, strict_legacy_revocation=strict_legacy_revocation,
    )


def patch_value(
    old_val: Any,
    transport: RetractionTransport | dict[str, Any] | None,
    *,
    x_old: Any = None,
    x_new: Any = None,
    primitives: PrimitiveRegistry | None = None,
    store: LifecoreStore | None = None,
    budget: Budget | None = None,
) -> EvalResult:
    """Apply a transported output patch directly to an existing evaluation result (eval(r', x') = patch(eval(r, x), dy))."""
    if transport is None:
        return EvalResult(outcome=old_val, status=OutcomeStatus.OK)
    if isinstance(transport, dict) and "out_patch" not in transport and "output_adapter" not in transport:
        if "delta" in transport:
            return EvalResult(outcome=old_val + transport["delta"], status=OutcomeStatus.OK)
        return EvalResult(outcome=old_val, status=OutcomeStatus.OK)

    patch_term = (
        transport.out_patch
        if isinstance(transport, RetractionTransport)
        else transport.get("out_patch", transport.get("output_adapter"))
    )
    if patch_term is None:
        return EvalResult(outcome=old_val, status=OutcomeStatus.OK)
    if isinstance(patch_term, dict):
        patch_term = term_from_dict(patch_term)
    patch_env = {
        "_old_out": old_val,
        "_inner_out": old_val,
        "old_y": old_val,
        "y_old": old_val,
        "x_old": x_old,
        "x_new": x_new,
    }
    res = eval_term(patch_term, patch_env, primitives=primitives, store=store, budget=budget)
    if res.status == OutcomeStatus.OK and isinstance(res.outcome, ClosureVal):
        return eval_term(Apply(Value(res.outcome), Value(old_val)), patch_env, primitives=primitives, store=store, budget=budget)
    return res


def eval_incremental_patch(
    old_result: EvalResult | Any,
    edit: EditSpec,
    *,
    x_old: Any = None,
    x_new: Any = None,
    target_closure: ClosureVal | None = None,
    primitives: PrimitiveRegistry | None = None,
    store: LifecoreStore | None = None,
    budget: Budget | None = None,
) -> EvalResult:
    """Compute transported patch(eval(r, x), dy); uncertified transports verify against or fall back to exact eval."""
    old_val = old_result.outcome if isinstance(old_result, EvalResult) else old_result
    tr = edit.transport
    is_certified = bool(
        (isinstance(tr, RetractionTransport) and tr.certified)
        or (isinstance(tr, dict) and tr.get("certified", False))
    )
    patched = patch_value(
        old_val,
        tr,
        x_old=x_old,
        x_new=x_new,
        primitives=primitives,
        store=store,
        budget=budget,
    )
    if is_certified:
        return patched

    cl = target_closure
    if cl is None and store is not None and edit.target_id in store.records:
        cl = store.records[edit.target_id].closure
    if cl is None or x_new is None:
        return patched

    exact = eval_term(
        Apply(Value(cl), Value(x_new)),
        primitives=primitives,
        store=store,
        budget=budget,
    )
    if exact.status != OutcomeStatus.OK:
        return exact
    if patched.status != OutcomeStatus.OK:
        return replace(exact, trace=exact.trace + (("uncertified_transport_fallback", True),))

    # Compare patched vs exact recomputation cleanly across tensors / scalars / structured values
    same = False
    if torch.is_tensor(patched.outcome) and torch.is_tensor(exact.outcome):
        same = patched.outcome.shape == exact.outcome.shape and bool(torch.allclose(patched.outcome, exact.outcome, atol=1e-5))
    else:
        same = patched.outcome == exact.outcome
    if not same:
        return replace(exact, trace=exact.trace + (("uncertified_transport_fallback", True),))
    return patched
