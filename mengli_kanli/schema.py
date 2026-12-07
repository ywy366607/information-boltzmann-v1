"""Canonical schema and algebraic identities for the Kan-Li causal ocean."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any

import torch


@dataclass(frozen=True, order=True)
class CausalId:
    """Persistent lineage identifier across versions and representations."""

    raw: str

    def __str__(self) -> str:
        return self.raw


@dataclass(frozen=True, order=True)
class VersionId:
    """Immutable content/generation-versioned identifier."""

    cid: CausalId
    ver: int

    def next_version(self) -> "VersionId":
        return VersionId(cid=self.cid, ver=self.ver + 1)

    def __str__(self) -> str:
        return f"{self.cid.raw}@v{self.ver}"


class DepMode(str, Enum):
    """Dependency binding semantics between causal matter units."""

    PINNED = "pinned"
    TRACKING = "tracking"


@dataclass(frozen=True)
class DepLink:
    """Explicit dependency edge without implicit physical buffer slots."""

    mode: DepMode
    target_vid: VersionId | None = None
    target_cid: CausalId | None = None
    role: str = "upstream"

    def __post_init__(self) -> None:
        if self.mode == DepMode.PINNED and self.target_vid is None:
            raise ValueError("PINNED dependency requires target_vid")
        if self.mode == DepMode.TRACKING and self.target_cid is None:
            if self.target_vid is not None:
                object.__setattr__(self, "target_cid", self.target_vid.cid)
            else:
                raise ValueError("TRACKING dependency requires target_cid or target_vid")

    @property
    def canonical_cid(self) -> CausalId:
        if self.target_cid is not None:
            return self.target_cid
        assert self.target_vid is not None
        return self.target_vid.cid


class PortKind(str, Enum):
    """Open typed port signatures supported inside CausalOcean."""

    LATENT_VEC = "latent_vec"
    UTF8_SPAN = "utf8_span"
    SCALAR_METRIC = "scalar_metric"
    HIGHER_ORDER_MORPHISM = "higher_order_morphism"
    BODY_TRANSITION_OP = "body_transition_op"


@dataclass(frozen=True)
class PortSpec:
    """Typed port descriptor with unbounded arity and optional shape/signature."""

    name: str
    kind: PortKind
    dim_or_sig: int | str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind.value, "dim_or_sig": self.dim_or_sig}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortSpec":
        return cls(
            name=str(data["name"]),
            kind=PortKind(str(data["kind"])),
            dim_or_sig=data["dim_or_sig"],
        )


@dataclass(frozen=True)
class ExogenousContextSig:
    """Causal exogenous context identity Omega_Xi (`Core` / `BlockA` wiring)."""

    sources: tuple[str, ...] = ()
    interlocutors: tuple[str, ...] = ()
    shared_noise_keys: tuple[str, ...] = ()
    intervention_mode: str = "observational"

    def union(self, other: "ExogenousContextSig") -> "ExogenousContextSig":
        return ExogenousContextSig(
            sources=tuple(sorted(set(self.sources) | set(other.sources))),
            interlocutors=tuple(sorted(set(self.interlocutors) | set(other.interlocutors))),
            shared_noise_keys=tuple(sorted(set(self.shared_noise_keys) | set(other.shared_noise_keys))),
            intervention_mode=(
                other.intervention_mode
                if self.intervention_mode == "observational"
                else self.intervention_mode
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sources": list(self.sources),
            "interlocutors": list(self.interlocutors),
            "shared_noise_keys": list(self.shared_noise_keys),
            "intervention_mode": self.intervention_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExogenousContextSig":
        return cls(
            sources=tuple(data.get("sources", ())),
            interlocutors=tuple(data.get("interlocutors", ())),
            shared_noise_keys=tuple(data.get("shared_noise_keys", ())),
            intervention_mode=str(data.get("intervention_mode", "observational")),
        )


class ValidationLevel(str, Enum):
    OBSERVATIONAL = "observational"
    INTERVENTIONAL = "interventional"
    COUNTERFACTUAL = "counterfactual"


@dataclass
class EpistemicState:
    """Axis 1: truth, evidence level, counterexamples, and semantic validity."""

    level: ValidationLevel = ValidationLevel.OBSERVATIONAL
    support_count: int = 0
    counterexample_ids: list[str] = field(default_factory=list)
    valid_truth: bool = True
    provenance_evidence_ids: list[str] = field(default_factory=list)
    residual_ema: float = 0.0

    def clone(self) -> "EpistemicState":
        return EpistemicState(
            level=self.level,
            support_count=self.support_count,
            counterexample_ids=list(self.counterexample_ids),
            valid_truth=self.valid_truth,
            provenance_evidence_ids=list(self.provenance_evidence_ids),
            residual_ema=float(self.residual_ema),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "support_count": int(self.support_count),
            "counterexample_ids": list(self.counterexample_ids),
            "valid_truth": bool(self.valid_truth),
            "provenance_evidence_ids": list(self.provenance_evidence_ids),
            "residual_ema": float(self.residual_ema),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpistemicState":
        return cls(
            level=ValidationLevel(str(data.get("level", "observational"))),
            support_count=int(data.get("support_count", 0)),
            counterexample_ids=list(data.get("counterexample_ids", ())),
            valid_truth=bool(data.get("valid_truth", True)),
            provenance_evidence_ids=list(data.get("provenance_evidence_ids", ())),
            residual_ema=float(data.get("residual_ema", 0.0)),
        )


@dataclass
class EconomicState:
    """Axis 2: full lifecycle cost accounting and empirical net gain."""

    discovery_cost: float = 0.0
    exec_cost: float = 0.0
    maint_cost: float = 0.0
    reopen_cost: float = 0.0
    cum_gain: float = 0.0
    uses: int = 0

    @property
    def net_surplus(self) -> float:
        return self.cum_gain - (
            self.discovery_cost + self.exec_cost + self.maint_cost + self.reopen_cost
        )

    def clone(self) -> "EconomicState":
        return EconomicState(
            discovery_cost=self.discovery_cost,
            exec_cost=self.exec_cost,
            maint_cost=self.maint_cost,
            reopen_cost=self.reopen_cost,
            cum_gain=self.cum_gain,
            uses=self.uses,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "discovery_cost": float(self.discovery_cost),
            "exec_cost": float(self.exec_cost),
            "maint_cost": float(self.maint_cost),
            "reopen_cost": float(self.reopen_cost),
            "cum_gain": float(self.cum_gain),
            "uses": int(self.uses),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EconomicState":
        return cls(
            discovery_cost=float(data.get("discovery_cost", 0.0)),
            exec_cost=float(data.get("exec_cost", 0.0)),
            maint_cost=float(data.get("maint_cost", 0.0)),
            reopen_cost=float(data.get("reopen_cost", 0.0)),
            cum_gain=float(data.get("cum_gain", 0.0)),
            uses=int(data.get("uses", 0)),
        )


class ResidencyTier(str, Enum):
    """Axis 3: physical storage residency tier; never alters semantic evaluation."""

    HOT = "hot_manifold"
    WARM = "warm_graph"
    COLD = "cold_abyss"


class EvidenceOrigin(str, Enum):
    """Strict isolation between real external receipts, imagined rollouts, and historical replay."""

    REAL_MEMBRANE = "real_membrane"
    IMAGINED = "imagined"
    HISTORICAL_REPLAY = "historical_replay"


@dataclass(frozen=True)
class EvidenceRecord:
    """Stable-identity evidence atom used for CausalOcean revision and Fire settlement."""

    evidence_id: str
    origin: EvidenceOrigin
    source_vec: torch.Tensor
    action_vec: torch.Tensor
    outcome_vec: torch.Tensor
    interlocutor: str = "ambient"
    action_id: str | None = None
    event_id: str | None = None
    span_index: int = 0
    weight: float = 1.0
    timestamp: int = 0
    is_interventional: bool = False
    target_vid: VersionId | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OpenObligation:
    """Multi-source open unknown node preserving all merging provenance branches."""

    cid: CausalId
    vid: VersionId
    signature_key: str
    provenance_vids: set[VersionId] = field(default_factory=set)
    domain_center: torch.Tensor | None = None
    conflict_pair: tuple[VersionId, VersionId] | None = None
    expected_info_gain: float = 0.0
    status: str = "open"
    preferred_recipients: frozenset[str] = field(default_factory=frozenset)
    context_sig: ExogenousContextSig = field(default_factory=ExogenousContextSig)
    query_text: str = ""

    @staticmethod
    def signature_for(domain_center: torch.Tensor, recipients: frozenset[str], query_tag: str) -> str:
        rounded = [round(float(v), 3) for v in domain_center.detach().cpu().flatten().tolist()[:16]]
        payload = json.dumps(
            {"center": rounded, "recipients": sorted(recipients), "tag": query_tag},
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class OceanEvalTrace:
    """Single shared evaluation trace driving Predict, Inquire, Act, and Revise jointly."""

    prediction_mean: torch.Tensor
    prediction_cov: torch.Tensor
    responsibilities: dict[VersionId, torch.Tensor]
    open_sink_mass: torch.Tensor
    sheaf_discord: torch.Tensor
    active_vids: list[VersionId]
    dep_trace: dict[VersionId, tuple[VersionId, ...]]
    per_node_outputs: dict[VersionId, torch.Tensor]
