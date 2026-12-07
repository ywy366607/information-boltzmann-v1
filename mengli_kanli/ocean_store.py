"""Deep, append-only CausalOcean storage, three-axis separation, and local split/merge engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import torch

from mengli_kanli.carriers import (
    BodySelfPolicyOp,
    CarrierBridgeEngine,
    ContinuousChartCarrier,
    ExplicitMorphismCarrier,
    HigherOrderCombinatorOp,
    LinearAffineOp,
    ScopeChartSpec,
    SmoothGatedPiecewiseOp,
)
from mengli_kanli.holon_matter import (
    BYTE_FIELD_DIM,
    EPDualCausalOp,
    INITIAL_ANCHOR_NAMES,
    MembraneBytePerceptionOp,
    PortActionHolonOp,
    RelationalGuardSpec,
    TemporalStateOp,
    causal_hierarchy_gate_weight,
)
from mengli_kanli.process_kernel import (
    CausalProcess,
    ContHandle,
    Feedback,
    MetaRevisionProcess,
    PortType,
    WoodGeneratorProcess,
)
from mengli_kanli.schema import (
    CausalId,
    DepLink,
    DepMode,
    EconomicState,
    EpistemicState,
    EvidenceOrigin,
    EvidenceRecord,
    ExogenousContextSig,
    OceanEvalTrace,
    OpenObligation,
    PortKind,
    PortSpec,
    ResidencyTier,
    ValidationLevel,
    VersionId,
)


@dataclass
class WaterNode:
    """Immutable versioned unit in CausalOcean carrying dual carriers and 3-axis metadata."""

    vid: VersionId
    parents: tuple[DepLink, ...] = ()
    input_ports: tuple[PortSpec, ...] = ()
    output_ports: tuple[PortSpec, ...] = ()
    context_sig: ExogenousContextSig = field(default_factory=ExogenousContextSig)
    epistemic: EpistemicState = field(default_factory=EpistemicState)
    economic: EconomicState = field(default_factory=EconomicState)
    residency: ResidencyTier = ResidencyTier.HOT
    chart: ContinuousChartCarrier | None = None
    morphism: ExplicitMorphismCarrier | None = None
    preferred_carrier: str = "chart"
    domain_tag: str = "world"
    predecessor_vid: VersionId | None = None
    superseded_by: VersionId | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cid(self) -> CausalId:
        return self.vid.cid

    def eval_carrier(
        self, x: torch.Tensor, *, carrier_override: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use = carrier_override or self.preferred_carrier
        if use == "morphism" and self.morphism is not None:
            return self.morphism.predict(x)
        if use == "chart" and self.chart is not None:
            return self.chart.predict(x)
        if self.chart is not None:
            return self.chart.predict(x)
        if self.morphism is not None:
            return self.morphism.predict(x)
        raise ValueError(f"WaterNode {self.vid} has neither chart nor morphism carrier")

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "vid": {"cid": self.vid.cid.raw, "ver": int(self.vid.ver)},
            "parents": [
                {
                    "mode": p.mode.value,
                    "target_vid": None
                    if p.target_vid is None
                    else {"cid": p.target_vid.cid.raw, "ver": int(p.target_vid.ver)},
                    "target_cid": None if p.target_cid is None else p.target_cid.raw,
                    "role": p.role,
                }
                for p in self.parents
            ],
            "input_ports": [p.to_dict() for p in self.input_ports],
            "output_ports": [p.to_dict() for p in self.output_ports],
            "context_sig": self.context_sig.to_dict(),
            "epistemic": self.epistemic.to_dict(),
            "economic": self.economic.to_dict(),
            "residency": self.residency.value,
            "preferred_carrier": self.preferred_carrier,
            "domain_tag": self.domain_tag,
            "predecessor_vid": None
            if self.predecessor_vid is None
            else {"cid": self.predecessor_vid.cid.raw, "ver": int(self.predecessor_vid.ver)},
            "superseded_by": None
            if self.superseded_by is None
            else {"cid": self.superseded_by.cid.raw, "ver": int(self.superseded_by.ver)},
            "metadata": self.metadata,
        }

    def to_blob_dict(self) -> dict[str, Any]:
        return {
            "chart": None if self.chart is None else self.chart.to_dict(),
            "morphism": None if self.morphism is None else self.morphism.to_dict(),
        }

    @classmethod
    def from_dicts(cls, meta: dict[str, Any], blob: dict[str, Any]) -> "WaterNode":
        vid = VersionId(CausalId(meta["vid"]["cid"]), int(meta["vid"]["ver"]))
        parents = []
        for p in meta.get("parents", ()):
            tv = p.get("target_vid")
            tc = p.get("target_cid")
            parents.append(
                DepLink(
                    mode=DepMode(p["mode"]),
                    target_vid=None if tv is None else VersionId(CausalId(tv["cid"]), int(tv["ver"])),
                    target_cid=None if tc is None else CausalId(tc),
                    role=str(p.get("role", "upstream")),
                )
            )
        pred_v = meta.get("predecessor_vid")
        sup_v = meta.get("superseded_by")
        return cls(
            vid=vid,
            parents=tuple(parents),
            input_ports=tuple(PortSpec.from_dict(p) for p in meta.get("input_ports", ())),
            output_ports=tuple(PortSpec.from_dict(p) for p in meta.get("output_ports", ())),
            context_sig=ExogenousContextSig.from_dict(meta.get("context_sig", {})),
            epistemic=EpistemicState.from_dict(meta.get("epistemic", {})),
            economic=EconomicState.from_dict(meta.get("economic", {})),
            residency=ResidencyTier(str(meta.get("residency", ResidencyTier.HOT.value))),
            chart=None if blob.get("chart") is None else ContinuousChartCarrier.from_dict(blob["chart"]),
            morphism=None
            if blob.get("morphism") is None
            else ExplicitMorphismCarrier.from_dict(blob["morphism"]),
            preferred_carrier=str(meta.get("preferred_carrier", "chart")),
            domain_tag=str(meta.get("domain_tag", "world")),
            predecessor_vid=None
            if pred_v is None
            else VersionId(CausalId(pred_v["cid"]), int(pred_v["ver"])),
            superseded_by=None
            if sup_v is None
            else VersionId(CausalId(sup_v["cid"]), int(sup_v["ver"])),
            metadata=dict(meta.get("metadata", {})),
        )


class CausalOcean(CausalProcess):
    """Unbounded, append-only Version-DAG causal ocean governed by first-class `CausalProcess`es."""

    @property
    def in_port(self) -> PortType:
        return PortType.matter(self.in_dim)

    @property
    def out_port(self) -> PortType:
        return PortType.matter(self.out_dim)

    def run(self, x: Any) -> tuple[torch.Tensor, float, ContHandle]:
        trace = self.evaluate(x)
        sink = float(trace.open_sink_mass.mean().item())
        return (
            trace.prediction_mean,
            sink,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=trace.prediction_mean,
                sink_mass=sink,
                aux=trace,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["CausalOcean", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        x_t = cont.input_snapshot
        y_t = fb_out.target_value
        ev = EvidenceRecord(
            evidence_id=fb_out.evidence_id,
            origin=fb_out.origin,
            source_vec=x_t if isinstance(x_t, torch.Tensor) else torch.zeros(self.in_dim),
            action_vec=torch.zeros(1),
            outcome_vec=y_t if isinstance(y_t, torch.Tensor) else torch.zeros(self.out_dim),
            interlocutor=fb_out.interlocutor,
            weight=fb_out.weight,
            timestamp=fb_out.timestamp,
            is_interventional=fb_out.is_interventional,
            metadata=dict(fb_out.metadata),
        )
        self.revise_with_evidence(ev)
        return self, None

    def clone(self) -> "CausalOcean":
        return self

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        in_dim: int | None = None,
        out_dim: int | None = None,
        default_birth_radius: float = 1.6,
        use_ep_dual_births: bool = False,
        base_anchor_dim: int = len(INITIAL_ANCHOR_NAMES),
        raw_dark_dim: int = BYTE_FIELD_DIM,
        total_dark_dim: int = 32,
    ):
        perc = MembraneBytePerceptionOp(raw_dim=int(raw_dark_dim))
        self.in_dim = int(perc.joint_dim if in_dim is None else in_dim)
        self.out_dim = int(perc.out_dim if out_dim is None else out_dim)
        self.default_birth_radius = float(default_birth_radius)
        self.use_ep_dual_births = bool(use_ep_dual_births)
        self.base_anchor_dim = int(base_anchor_dim)
        self.raw_dark_dim = int(raw_dark_dim)
        self.total_dark_dim = int(total_dark_dim)
        self.shielded_observational_conflicts = 0
        self._db_uri = str(db_path)
        self._conn = sqlite3.connect(self._db_uri)
        if self._db_uri != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._ensure_tables()

        self._hot_nodes: dict[VersionId, WaterNode] = {}
        self._meta_index: dict[VersionId, dict[str, Any]] = {}
        self._latest_by_cid: dict[CausalId, VersionId] = {}
        self._obligations: dict[CausalId, OpenObligation] = {}
        self._obligation_by_sig: dict[str, CausalId] = {}
        self._cid_counter = 0
        self._obl_counter = 0
        self._ev_counter = 0

        # Register the body's own organs (policy, UTF-8 byte perception, temporal state) as first-class Ocean citizens!
        self.policy_cid = CausalId("body_self:kanli_policy")
        self.insert_node(
            WaterNode(
                vid=VersionId(self.policy_cid, 1),
                input_ports=(PortSpec("metrics", PortKind.SCALAR_METRIC, 3),),
                output_ports=(PortSpec("decision", PortKind.BODY_TRANSITION_OP, 2),),
                epistemic=EpistemicState(level=ValidationLevel.INTERVENTIONAL, valid_truth=True),
                morphism=BodySelfPolicyOp(),
                preferred_carrier="morphism",
                domain_tag="body_self",
            )
        )
        self.perception_cid = CausalId("body_self:perception_utf8")
        self.insert_node(
            WaterNode(
                vid=VersionId(self.perception_cid, 1),
                input_ports=(PortSpec("membrane_bytes", PortKind.UTF8_SPAN, "utf8"),),
                output_ports=(PortSpec("joint_state_vec", PortKind.LATENT_VEC, perc.joint_dim),),
                epistemic=EpistemicState(level=ValidationLevel.INTERVENTIONAL, valid_truth=True),
                morphism=perc,
                preferred_carrier="morphism",
                domain_tag="perception",
            )
        )
        self.temporal_cid = CausalId("body_self:temporal_state")
        self.insert_node(
            WaterNode(
                vid=VersionId(self.temporal_cid, 1),
                input_ports=(PortSpec("z_cur", PortKind.LATENT_VEC, self.in_dim),),
                output_ports=(PortSpec("x_fused", PortKind.LATENT_VEC, self.in_dim),),
                epistemic=EpistemicState(level=ValidationLevel.INTERVENTIONAL, valid_truth=True),
                morphism=TemporalStateOp.create(state_dim=self.in_dim),
                preferred_carrier="morphism",
                domain_tag="temporal_state",
            )
        )
        self.meta_revision_cid = CausalId("body_self:meta_revision_proc")
        self.insert_node(
            WaterNode(
                vid=VersionId(self.meta_revision_cid, 1),
                input_ports=(PortSpec("rev_ctx", PortKind.BODY_TRANSITION_OP, "meta"),),
                output_ports=(PortSpec("rev_decision", PortKind.BODY_TRANSITION_OP, "meta"),),
                epistemic=EpistemicState(level=ValidationLevel.COUNTERFACTUAL, valid_truth=True),
                morphism=MetaRevisionProcess(),
                preferred_carrier="morphism",
                domain_tag="body_self_meta",
            )
        )
        self.wood_generator_cid = CausalId("body_self:wood_generator_proc")
        self.insert_node(
            WaterNode(
                vid=VersionId(self.wood_generator_cid, 1),
                input_ports=(PortSpec("proc_pair", PortKind.HIGHER_ORDER_MORPHISM, "pair"),),
                output_ports=(PortSpec("synth_proc", PortKind.HIGHER_ORDER_MORPHISM, "proc"),),
                epistemic=EpistemicState(level=ValidationLevel.COUNTERFACTUAL, valid_truth=True),
                morphism=WoodGeneratorProcess(),
                preferred_carrier="morphism",
                domain_tag="body_self_wood",
            )
        )

    def close(self) -> None:
        self._conn.close()

    def _ensure_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ocean_nodes (
                vid_key TEXT PRIMARY KEY,
                cid TEXT NOT NULL,
                ver INTEGER NOT NULL,
                residency TEXT NOT NULL,
                valid_truth INTEGER NOT NULL,
                domain_tag TEXT NOT NULL,
                superseded_by TEXT,
                meta_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ocean_blobs (
                vid_key TEXT PRIMARY KEY,
                blob_json TEXT NOT NULL,
                FOREIGN KEY (vid_key) REFERENCES ocean_nodes(vid_key)
            );
            CREATE TABLE IF NOT EXISTS obligation_hyperedges (
                cid TEXT PRIMARY KEY,
                signature_key TEXT UNIQUE NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fire_contracts (
                action_id TEXT PRIMARY KEY,
                lane TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def alloc_cid(self, prefix: str = "matter") -> CausalId:
        self._cid_counter += 1
        return CausalId(f"{prefix}:{self._cid_counter}")

    def current_policy(self) -> BodySelfPolicyOp:
        vid = self._latest_by_cid[self.policy_cid]
        node = self.get_node(vid)
        assert node is not None and isinstance(node.morphism, BodySelfPolicyOp)
        return node.morphism

    def current_perception(self) -> MembraneBytePerceptionOp:
        vid = self._latest_by_cid[self.perception_cid]
        node = self.get_node(vid)
        assert node is not None and isinstance(node.morphism, MembraneBytePerceptionOp)
        return node.morphism

    def revise_perception(self, x_ev: torch.Tensor, y_ev: torch.Tensor, weight: float = 1.0) -> VersionId:
        cur_vid = self._latest_by_cid[self.perception_cid]
        cur_node = self.get_node(cur_vid)
        assert cur_node is not None and isinstance(cur_node.morphism, MembraneBytePerceptionOp)
        new_perc = cur_node.morphism.revise(x_ev, y_ev, evidence_weight=weight)
        new_vid = cur_vid.next_version()
        cur_node.superseded_by = new_vid
        self._persist_node_meta(cur_node)
        self.insert_node(
            WaterNode(
                vid=new_vid,
                parents=(DepLink(DepMode.PINNED, target_vid=cur_vid, role="predecessor"),),
                input_ports=cur_node.input_ports,
                output_ports=cur_node.output_ports,
                epistemic=EpistemicState(
                    level=ValidationLevel.INTERVENTIONAL,
                    support_count=cur_node.epistemic.support_count + 1,
                    valid_truth=True,
                ),
                economic=cur_node.economic.clone(),
                residency=cur_node.residency,
                morphism=new_perc,
                preferred_carrier="morphism",
                domain_tag="perception",
                predecessor_vid=cur_vid,
            )
        )
        return new_vid

    def current_temporal_state(self) -> TemporalStateOp:
        vid = self._latest_by_cid[self.temporal_cid]
        node = self.get_node(vid)
        assert node is not None and isinstance(node.morphism, TemporalStateOp)
        return node.morphism

    def advance_temporal_state(
        self,
        z_cur: torch.Tensor,
        *,
        entity_key: str | None = None,
        is_definition: bool = False,
        persist_new_version: bool = False,
    ) -> torch.Tensor:
        """Advances the body's cross-tick temporal state `h_{t-1} -> h_t` inside CausalOcean."""
        cur_vid = self._latest_by_cid[self.temporal_cid]
        cur_node = self.get_node(cur_vid)
        assert cur_node is not None and isinstance(cur_node.morphism, TemporalStateOp)
        fused, nxt_state = cur_node.morphism.step_and_fuse(
            z_cur, entity_key=entity_key, is_definition=is_definition
        )
        if persist_new_version:
            new_vid = cur_vid.next_version()
            cur_node.superseded_by = new_vid
            self._persist_node_meta(cur_node)
            self.insert_node(
                WaterNode(
                    vid=new_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=cur_vid, role="predecessor"),),
                    input_ports=cur_node.input_ports,
                    output_ports=cur_node.output_ports,
                    epistemic=cur_node.epistemic.clone(),
                    economic=cur_node.economic.clone(),
                    residency=cur_node.residency,
                    morphism=nxt_state,
                    preferred_carrier="morphism",
                    domain_tag="temporal_state",
                    predecessor_vid=cur_vid,
                )
            )
        else:
            cur_node.morphism = nxt_state
            self._persist_node_full(cur_node)
            if cur_node.residency != ResidencyTier.COLD:
                self._hot_nodes[cur_vid] = cur_node
        return fused

    def register_or_get_port_holon(self, port_name: str, *, action_cost: float = 0.5) -> tuple[VersionId, PortActionHolonOp]:
        """Retrieves or initializes a symmetric zero-prior PortActionHolonOp in CausalOcean."""
        cid = CausalId(f"port_action:{port_name}")
        cur_vid = self._latest_by_cid.get(cid)
        if cur_vid is not None:
            node = self.get_node(cur_vid)
            assert node is not None and isinstance(node.morphism, PortActionHolonOp)
            return cur_vid, node.morphism
        op = PortActionHolonOp.create(
            port_name,
            action_cost=action_cost,
            base_anchor_dim=self.base_anchor_dim,
            raw_dim=max(1, self.in_dim - self.base_anchor_dim),
            out_dim=self.out_dim,
        )
        vid = VersionId(cid, 1)
        self.insert_node(
            WaterNode(
                vid=vid,
                input_ports=(PortSpec("context", PortKind.LATENT_VEC, self.in_dim),),
                output_ports=(PortSpec("port_outcome", PortKind.LATENT_VEC, self.out_dim),),
                epistemic=EpistemicState(level=ValidationLevel.INTERVENTIONAL, valid_truth=True),
                morphism=op,
                preferred_carrier="morphism",
                domain_tag="port_action",
            )
        )
        return vid, op

    def update_port_holon(self, port_name: str, new_op: PortActionHolonOp) -> VersionId:
        cid = CausalId(f"port_action:{port_name}")
        cur_vid = self._latest_by_cid[cid]
        cur_node = self.get_node(cur_vid)
        assert cur_node is not None
        new_vid = cur_vid.next_version()
        cur_node.superseded_by = new_vid
        self._persist_node_meta(cur_node)
        self.insert_node(
            WaterNode(
                vid=new_vid,
                parents=(DepLink(DepMode.PINNED, target_vid=cur_vid, role="predecessor"),),
                input_ports=cur_node.input_ports,
                output_ports=cur_node.output_ports,
                epistemic=EpistemicState(
                    level=ValidationLevel.INTERVENTIONAL,
                    support_count=cur_node.epistemic.support_count + 1,
                    valid_truth=True,
                ),
                economic=cur_node.economic.clone(),
                residency=cur_node.residency,
                morphism=new_op,
                preferred_carrier="morphism",
                domain_tag="port_action",
                predecessor_vid=cur_vid,
            )
        )
        return new_vid

    def current_meta_revision(self) -> MetaRevisionProcess:
        vid = self._latest_by_cid[self.meta_revision_cid]
        node = self.get_node(vid)
        assert node is not None and isinstance(node.morphism, MetaRevisionProcess)
        return node.morphism

    def revise_meta_revision(self, fb_out: Feedback) -> VersionId:
        cur_vid = self._latest_by_cid[self.meta_revision_cid]
        cur_node = self.get_node(cur_vid)
        assert cur_node is not None and isinstance(cur_node.morphism, MetaRevisionProcess)
        _, _, cont = cur_node.morphism.run({"active_err_rms": 0.0, "base_sigma": 0.1})
        nxt_proc, _ = cur_node.morphism.rev(cont, fb_out)
        new_vid = cur_vid.next_version()
        cur_node.superseded_by = new_vid
        self._persist_node_meta(cur_node)
        self.insert_node(
            WaterNode(
                vid=new_vid,
                parents=(DepLink(DepMode.PINNED, target_vid=cur_vid, role="meta_predecessor"),),
                input_ports=cur_node.input_ports,
                output_ports=cur_node.output_ports,
                epistemic=EpistemicState(
                    level=ValidationLevel.COUNTERFACTUAL,
                    support_count=cur_node.epistemic.support_count + 1,
                    valid_truth=True,
                ),
                economic=cur_node.economic.clone(),
                residency=cur_node.residency,
                morphism=nxt_proc,
                preferred_carrier="morphism",
                domain_tag="body_self_meta",
                predecessor_vid=cur_vid,
            )
        )
        return new_vid

    def current_wood_generator(self) -> WoodGeneratorProcess:
        vid = self._latest_by_cid[self.wood_generator_cid]
        node = self.get_node(vid)
        assert node is not None and isinstance(node.morphism, WoodGeneratorProcess)
        return node.morphism

    def revise_wood_generator(self, fb_out: Feedback) -> VersionId:
        cur_vid = self._latest_by_cid[self.wood_generator_cid]
        cur_node = self.get_node(cur_vid)
        assert cur_node is not None and isinstance(cur_node.morphism, WoodGeneratorProcess)
        dummy_cont = ContHandle(
            in_port=cur_node.morphism.in_port,
            out_port=cur_node.morphism.out_port,
            input_snapshot=None,
            output_snapshot=None,
        )
        nxt_proc, _ = cur_node.morphism.rev(dummy_cont, fb_out)
        new_vid = cur_vid.next_version()
        cur_node.superseded_by = new_vid
        self._persist_node_meta(cur_node)
        self.insert_node(
            WaterNode(
                vid=new_vid,
                parents=(DepLink(DepMode.PINNED, target_vid=cur_vid, role="wood_predecessor"),),
                input_ports=cur_node.input_ports,
                output_ports=cur_node.output_ports,
                epistemic=EpistemicState(
                    level=ValidationLevel.COUNTERFACTUAL,
                    support_count=cur_node.epistemic.support_count + 1,
                    valid_truth=True,
                ),
                economic=cur_node.economic.clone(),
                residency=cur_node.residency,
                morphism=nxt_proc,
                preferred_carrier="morphism",
                domain_tag="body_self_wood",
                predecessor_vid=cur_vid,
            )
        )
        return new_vid

    def revise_policy(self, x_ev: torch.Tensor, y_ev: torch.Tensor, weight: float = 1.0) -> VersionId:
        cur_vid = self._latest_by_cid[self.policy_cid]
        cur_node = self.get_node(cur_vid)
        assert cur_node is not None and cur_node.morphism is not None
        new_pol = cur_node.morphism.revise(x_ev, y_ev, evidence_weight=weight)
        new_vid = cur_vid.next_version()
        cur_node.superseded_by = new_vid
        self._persist_node_meta(cur_node)
        new_node = WaterNode(
            vid=new_vid,
            parents=(DepLink(DepMode.PINNED, target_vid=cur_vid, role="policy_predecessor"),),
            input_ports=cur_node.input_ports,
            output_ports=cur_node.output_ports,
            epistemic=EpistemicState(
                level=ValidationLevel.INTERVENTIONAL,
                support_count=cur_node.epistemic.support_count + 1,
                valid_truth=True,
            ),
            economic=cur_node.economic.clone(),
            residency=cur_node.residency,
            morphism=new_pol,
            preferred_carrier="morphism",
            domain_tag="body_self",
            predecessor_vid=cur_vid,
        )
        self.insert_node(new_node)
        return new_vid

    def _persist_node_meta(self, node: WaterNode) -> None:
        meta = node.to_metadata_dict()
        self._meta_index[node.vid] = meta
        self._conn.execute(
            """
            INSERT OR REPLACE INTO ocean_nodes
            (vid_key, cid, ver, residency, valid_truth, domain_tag, superseded_by, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(node.vid),
                node.cid.raw,
                int(node.vid.ver),
                node.residency.value,
                1 if node.epistemic.valid_truth else 0,
                node.domain_tag,
                None if node.superseded_by is None else str(node.superseded_by),
                json.dumps(meta, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def _persist_node_full(self, node: WaterNode) -> None:
        self._persist_node_meta(node)
        blob = node.to_blob_dict()
        self._conn.execute(
            "INSERT OR REPLACE INTO ocean_blobs (vid_key, blob_json) VALUES (?, ?)",
            (str(node.vid), json.dumps(blob)),
        )
        self._conn.commit()

    def record_audit_event(self, kind: str, payload: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (kind, payload_json) VALUES (?, ?)",
            (kind, json.dumps(payload, ensure_ascii=False)),
        )
        self._conn.commit()

    def has_vid(self, vid: VersionId) -> bool:
        return vid in self._meta_index

    def insert_node(self, node: WaterNode, *, allow_external_parents: bool = False) -> VersionId:
        """Append-only insertion maintaining LineageClosed invariant."""
        if not allow_external_parents:
            for dep in node.parents:
                if dep.mode == DepMode.PINNED:
                    assert dep.target_vid is not None
                    if not self.has_vid(dep.target_vid) and dep.target_vid != node.vid:
                        raise ValueError(f"Lineage violation: missing pinned parent {dep.target_vid}")
                elif dep.mode == DepMode.TRACKING:
                    cid = dep.canonical_cid
                    if cid not in self._latest_by_cid and cid != node.cid:
                        raise ValueError(f"Lineage violation: missing tracking parent {cid}")

        self._persist_node_full(node)
        if node.residency != ResidencyTier.COLD:
            self._hot_nodes[node.vid] = node
        prev = self._latest_by_cid.get(node.cid)
        if prev is None or node.vid.ver >= prev.ver:
            self._latest_by_cid[node.cid] = node.vid
        return node.vid

    def get_node(self, vid: VersionId) -> WaterNode | None:
        """Retrieves node transparently, hydrating from COLD SQLite abyss if needed."""
        if vid in self._hot_nodes:
            return self._hot_nodes[vid]
        row = self._conn.execute(
            """
            SELECT n.meta_json, b.blob_json
            FROM ocean_nodes n JOIN ocean_blobs b ON n.vid_key = b.vid_key
            WHERE n.vid_key = ?
            """,
            (str(vid),),
        ).fetchone()
        if row is None:
            return None
        node = WaterNode.from_dicts(json.loads(row[0]), json.loads(row[1]))
        return node

    def latest_vid(self, cid: CausalId) -> VersionId | None:
        return self._latest_by_cid.get(cid)

    def all_vids(self) -> list[VersionId]:
        return sorted(self._meta_index.keys())

    def lineage_closed(self) -> bool:
        """Verifies every referenced parent exists in the ocean (zero dangling parents)."""
        for vid, meta in self._meta_index.items():
            for p in meta.get("parents", ()):
                mode = DepMode(p["mode"])
                if mode == DepMode.PINNED:
                    tv = VersionId(CausalId(p["target_vid"]["cid"]), int(p["target_vid"]["ver"]))
                    if not self.has_vid(tv):
                        return False
                else:
                    tc = CausalId(p["target_cid"])
                    if tc not in self._latest_by_cid:
                        return False
        return True

    def set_residency(self, vid: VersionId, tier: ResidencyTier) -> None:
        """Axis-3 transition: demote to COLD (purge RAM tensor copy) or promote to HOT."""
        node = self.get_node(vid)
        if node is None:
            raise KeyError(f"Unknown VersionId: {vid}")
        node.residency = tier
        self._persist_node_meta(node)
        if tier == ResidencyTier.COLD:
            self._hot_nodes.pop(vid, None)
        else:
            self._hot_nodes[vid] = node

    def update_economic(self, vid: VersionId, **deltas: float | int) -> EconomicState:
        """Axis-2 update: adjusts costs/gains without modifying epistemic status or payloads."""
        node = self.get_node(vid)
        if node is None:
            raise KeyError(f"Unknown VersionId: {vid}")
        for k, v in deltas.items():
            if hasattr(node.economic, k):
                setattr(node.economic, k, getattr(node.economic, k) + v)
        self._persist_node_meta(node)
        if node.residency != ResidencyTier.COLD and vid in self._hot_nodes:
            self._hot_nodes[vid] = node
        return node.economic.clone()

    def falsify_node(self, vid: VersionId, counterexample_id: str, reason: str = "falsified") -> None:
        """Marks an existing version epistemically invalid (appends counterfactual record, never deletes)."""
        node = self.get_node(vid)
        if node is None:
            raise KeyError(f"Unknown VersionId: {vid}")
        node.epistemic.valid_truth = False
        if counterexample_id not in node.epistemic.counterexample_ids:
            node.epistemic.counterexample_ids.append(counterexample_id)
        node.metadata["falsify_reason"] = reason
        self._persist_node_meta(node)
        if vid in self._hot_nodes:
            self._hot_nodes[vid] = node

    def _resolve_dep(self, dep: DepLink) -> VersionId | None:
        if dep.mode == DepMode.PINNED:
            return dep.target_vid
        return self._latest_by_cid.get(dep.canonical_cid)

    def is_node_active(self, vid: VersionId, *, domain_tag: str | None = "world", stack: set[VersionId] | None = None) -> bool:
        meta = self._meta_index.get(vid)
        if meta is None:
            return False
        if meta.get("superseded_by") is not None:
            return False
        if domain_tag is not None and meta.get("domain_tag") != domain_tag:
            return False
        epi = meta["epistemic"]
        if not bool(epi.get("valid_truth", True)):
            return False
        seen = set() if stack is None else set(stack)
        if vid in seen:
            return False
        seen.add(vid)
        for p in meta.get("parents", ()):
            tv = p.get("target_vid")
            tc = p.get("target_cid")
            dep = DepLink(
                mode=DepMode(p["mode"]),
                target_vid=None if tv is None else VersionId(CausalId(tv["cid"]), int(tv["ver"])),
                target_cid=None if tc is None else CausalId(tc),
                role=str(p.get("role", "upstream")),
            )
            rvid = self._resolve_dep(dep)
            if rvid is None:
                return False
            # Predecessor links are lineage anchors; parent causal dependencies must be active & valid
            if dep.role not in ("predecessor", "merge_parent", "split_parent", "policy_predecessor"):
                if not self.is_node_active(rvid, domain_tag=None, stack=seen):
                    return False
        return True

    def active_head_vids(self, *, domain_tag: str | None = "world") -> list[VersionId]:
        """Deterministic canonical ordering independent of storage/insertion permutations."""
        vids = [vid for vid in sorted(self._meta_index.keys()) if self.is_node_active(vid, domain_tag=domain_tag)]
        return vids

    def evaluate(
        self,
        x: torch.Tensor,
        *,
        domain_tag: str | None = "world",
        carrier_override: str | None = None,
    ) -> OceanEvalTrace:
        """Evaluates all active nodes in deterministic DAG order, emitting unified trace."""
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        bsz = xb.shape[0]
        active = self.active_head_vids(domain_tag=domain_tag)

        per_node_outputs: dict[VersionId, torch.Tensor] = {}
        responsibilities: dict[VersionId, torch.Tensor] = {}
        variances: dict[VersionId, torch.Tensor] = {}
        dep_trace: dict[VersionId, tuple[VersionId, ...]] = {}

        # Sort topologically by version depth / parents count, deterministic tiebreak by VersionId
        remaining = list(active)
        active_set = set(active)
        evaluated: set[VersionId] = set()
        ordered: list[VersionId] = []
        while remaining:
            progressed = False
            next_rem = []
            for vid in remaining:
                node = self.get_node(vid)
                assert node is not None
                resolved_deps = []
                deps_ready = True
                for d in node.parents:
                    rv = self._resolve_dep(d)
                    if rv is not None:
                        resolved_deps.append(rv)
                        if (
                            d.role not in ("predecessor", "merge_parent", "split_parent", "policy_predecessor")
                            and rv in active_set
                            and rv not in evaluated
                        ):
                            deps_ready = False
                if deps_ready:
                    dep_trace[vid] = tuple(resolved_deps)
                    evaluated.add(vid)
                    ordered.append(vid)
                    progressed = True
                else:
                    next_rem.append(vid)
            if not progressed:
                # Break any cyclic metadata deterministically
                vid = remaining[0]
                ordered.append(vid)
                evaluated.add(vid)
                dep_trace[vid] = dep_trace.get(vid, ())
                next_rem = remaining[1:]
            remaining = next_rem

        preds_list = []
        resp_list = []
        var_list = []

        for vid in ordered:
            node = self.get_node(vid)
            assert node is not None
            # Build input for this node: raw x or concat(x, causal upstream parent outputs)
            causal_parent_outs = []
            for d in node.parents:
                if d.role not in ("predecessor", "merge_parent", "split_parent", "policy_predecessor"):
                    rv = self._resolve_dep(d)
                    if rv is not None and rv in per_node_outputs:
                        causal_parent_outs.append(per_node_outputs[rv])
            node_in = xb
            expected_in_dim = (
                node.chart.in_dim
                if node.chart is not None
                else (getattr(node.morphism, "in_dim", xb.shape[-1]) if node.morphism is not None else xb.shape[-1])
            )
            if causal_parent_outs:
                concat_in = torch.cat([xb] + causal_parent_outs, dim=-1)
                if concat_in.shape[-1] == expected_in_dim:
                    node_in = concat_in

            pred, resp, var = node.eval_carrier(node_in, carrier_override=carrier_override)
            per_node_outputs[vid] = pred
            responsibilities[vid] = resp.squeeze(0) if single else resp
            variances[vid] = var

            # Only aggregate world predictive leaves that emit out_dim vectors
            if pred.shape[-1] == self.out_dim:
                preds_list.append(pred)
                resp_list.append(resp.clamp(0.0, 1.0))
                var_list.append(var)

        if not preds_list:
            zero_pred = torch.zeros(bsz, self.out_dim, dtype=xb.dtype, device=xb.device)
            ones_sink = torch.ones(bsz, dtype=xb.dtype, device=xb.device)
            ones_cov = torch.ones(bsz, dtype=xb.dtype, device=xb.device)
            zeros_disc = torch.zeros(bsz, dtype=xb.dtype, device=xb.device)
            if single:
                return OceanEvalTrace(
                    prediction_mean=zero_pred.squeeze(0),
                    prediction_cov=ones_cov.squeeze(0),
                    responsibilities=responsibilities,
                    open_sink_mass=ones_sink.squeeze(0),
                    sheaf_discord=zeros_disc.squeeze(0),
                    active_vids=ordered,
                    dep_trace=dep_trace,
                    per_node_outputs={k: v.squeeze(0) for k, v in per_node_outputs.items()},
                )
            return OceanEvalTrace(
                prediction_mean=zero_pred,
                prediction_cov=ones_cov,
                responsibilities=responsibilities,
                open_sink_mass=ones_sink,
                sheaf_discord=zeros_disc,
                active_vids=ordered,
                dep_trace=dep_trace,
                per_node_outputs=per_node_outputs,
            )

        P_stack = torch.stack(preds_list, dim=0)  # [N, B, out_dim]
        W_stack = torch.stack(resp_list, dim=0)   # [N, B]
        V_stack = torch.stack(var_list, dim=0)    # [N, B]

        open_sink = torch.prod(1.0 - W_stack, dim=0)
        w_sum = W_stack.sum(dim=0)
        # Cubic local-scope dominance + mild leverage damping: kills exclusion-hole & out-of-scope bleed without first-sample res_var inversion.
        eff_w = (W_stack ** 3) / (1.0 + 0.25 * V_stack.clamp(min=0.0))
        eff_sum = eff_w.sum(dim=0)
        norm_w = eff_w / eff_sum.clamp(min=1e-12).unsqueeze(0)
        pred_mean = (norm_w.unsqueeze(-1) * P_stack).sum(dim=0)
        uncovered = w_sum <= 1e-12
        if bool(uncovered.any()):
            pred_mean = torch.where(uncovered.unsqueeze(-1), torch.zeros_like(pred_mean), pred_mean)

        disagreement = ((P_stack - pred_mean.unsqueeze(0)) ** 2).mean(dim=-1)
        sheaf_discord = (norm_w * disagreement).sum(dim=0)
        pred_cov = (norm_w * V_stack).sum(dim=0) + sheaf_discord + open_sink

        if single:
            return OceanEvalTrace(
                prediction_mean=pred_mean.squeeze(0),
                prediction_cov=pred_cov.squeeze(0),
                responsibilities=responsibilities,
                open_sink_mass=open_sink.squeeze(0),
                sheaf_discord=sheaf_discord.squeeze(0),
                active_vids=ordered,
                dep_trace=dep_trace,
                per_node_outputs={k: v.squeeze(0) for k, v in per_node_outputs.items()},
            )
        return OceanEvalTrace(
            prediction_mean=pred_mean,
            prediction_cov=pred_cov,
            responsibilities=responsibilities,
            open_sink_mass=open_sink,
            sheaf_discord=sheaf_discord,
            active_vids=ordered,
            dep_trace=dep_trace,
            per_node_outputs=per_node_outputs,
        )

    def open_or_merge_obligation(
        self,
        *,
        domain_center: torch.Tensor,
        provenance_vids: set[VersionId],
        preferred_recipients: frozenset[str],
        query_tag: str,
        query_text: str = "",
        expected_info_gain: float = 0.5,
        conflict_pair: tuple[VersionId, VersionId] | None = None,
        context_sig: ExogenousContextSig | None = None,
    ) -> OpenObligation:
        """Content-addressed open obligation creation/merge strictly preserving all provenance branches."""
        sig = OpenObligation.signature_for(domain_center, preferred_recipients, query_tag)
        existing_cid = self._obligation_by_sig.get(sig)
        if existing_cid is not None:
            obl = self._obligations[existing_cid]
            obl.provenance_vids |= set(provenance_vids)
            obl.vid = obl.vid.next_version()
            obl.expected_info_gain = max(obl.expected_info_gain, float(expected_info_gain))
            if conflict_pair is not None:
                obl.conflict_pair = conflict_pair
            if obl.status == "resolved":
                obl.status = "reopened"
            self._persist_obligation(obl)
            return obl

        self._obl_counter += 1
        cid = CausalId(f"obl:{self._obl_counter}")
        obl = OpenObligation(
            cid=cid,
            vid=VersionId(cid, 1),
            signature_key=sig,
            provenance_vids=set(provenance_vids),
            domain_center=domain_center.detach().clone(),
            conflict_pair=conflict_pair,
            expected_info_gain=float(expected_info_gain),
            status="open",
            preferred_recipients=preferred_recipients,
            context_sig=context_sig or ExogenousContextSig(interlocutors=tuple(sorted(preferred_recipients))),
            query_text=query_text,
        )
        self._obligations[cid] = obl
        self._obligation_by_sig[sig] = cid
        self._persist_obligation(obl)
        return obl

    def _persist_obligation(self, obl: OpenObligation) -> None:
        payload = {
            "cid": obl.cid.raw,
            "vid": {"cid": obl.vid.cid.raw, "ver": obl.vid.ver},
            "signature_key": obl.signature_key,
            "provenance_vids": [{"cid": v.cid.raw, "ver": v.ver} for v in sorted(obl.provenance_vids)],
            "expected_info_gain": obl.expected_info_gain,
            "status": obl.status,
            "preferred_recipients": sorted(obl.preferred_recipients),
            "query_text": obl.query_text,
        }
        self._conn.execute(
            "INSERT OR REPLACE INTO obligation_hyperedges (cid, signature_key, payload_json) VALUES (?, ?, ?)",
            (obl.cid.raw, obl.signature_key, json.dumps(payload, ensure_ascii=False)),
        )
        self._conn.commit()

    def get_obligation(self, cid: CausalId) -> OpenObligation | None:
        return self._obligations.get(cid)

    def open_obligations(self) -> list[OpenObligation]:
        return [o for o in self._obligations.values() if o.status in ("open", "reopened")]

    def resolve_obligation(self, cid: CausalId, resolution_vid: VersionId) -> None:
        obl = self._obligations.get(cid)
        if obl is None:
            return
        obl.provenance_vids.add(resolution_vid)
        obl.status = "resolved"
        obl.vid = obl.vid.next_version()
        self._persist_obligation(obl)

    def spawn_local_chart(
        self,
        center: torch.Tensor,
        *,
        radius: float = 1.6,
        sharpness: float | None = None,
        out_dim: int | None = None,
        lam: float = 1e-2,
        parents: tuple[DepLink, ...] = (),
        domain_tag: str = "world",
        context_sig: ExogenousContextSig | None = None,
        cid: CausalId | None = None,
    ) -> VersionId:
        policy = self.current_policy()
        in_d = int(center.numel())
        out_d = self.out_dim if out_dim is None else int(out_dim)
        scope = ScopeChartSpec(
            center=center.detach().clone().flatten(),
            radius=float(radius),
            sharpness=float(policy.default_chart_sharpness if sharpness is None else sharpness),
            tau=0.05,
        )
        chart = ContinuousChartCarrier.create(scope, in_d, out_d, lam=lam)
        morph = CarrierBridgeEngine.transport_chart_to_morphism(chart)
        node_cid = cid or self.alloc_cid("chart")
        vid = VersionId(node_cid, 1)
        node = WaterNode(
            vid=vid,
            parents=parents,
            input_ports=(PortSpec("source", PortKind.LATENT_VEC, in_d),),
            output_ports=(PortSpec("outcome", PortKind.LATENT_VEC, out_d),),
            context_sig=context_sig or ExogenousContextSig(),
            epistemic=EpistemicState(valid_truth=True),
            residency=ResidencyTier.HOT,
            chart=chart,
            morphism=morph,
            preferred_carrier="chart",
            domain_tag=domain_tag,
        )
        return self.insert_node(node)

    def spawn_ep_dual_holon(
        self,
        center: torch.Tensor,
        *,
        radius: float = 1.8,
        sharpness: float | None = None,
        out_dim: int | None = None,
        lam: float = 1e-3,
        parents: tuple[DepLink, ...] = (),
        domain_tag: str = "world",
        context_sig: ExogenousContextSig | None = None,
        guard: RelationalGuardSpec | None = None,
        anchor_names: tuple[str, ...] | None = None,
        cid: CausalId | None = None,
    ) -> VersionId:
        """Spawns a unified EP-Bridged Dual Causal Holon (`Relational <-> Nonlinear Dark-Water`)."""
        policy = self.current_policy()
        in_d = int(center.numel())
        out_d = self.out_dim if out_dim is None else int(out_dim)
        base_anc = min(self.base_anchor_dim, in_d)
        raw_d = max(0, in_d - base_anc)
        anc_names = (
            anchor_names
            if anchor_names is not None
            else (
                INITIAL_ANCHOR_NAMES[:base_anc]
                if base_anc <= len(INITIAL_ANCHOR_NAMES)
                else tuple(f"anchor:{i}" for i in range(base_anc))
            )
        )
        scope = ScopeChartSpec(
            center=center.detach().clone().flatten(),
            radius=float(radius),
            sharpness=float(policy.default_chart_sharpness if sharpness is None else sharpness),
            tau=0.05,
        )
        ep_op = EPDualCausalOp.create(
            scope,
            base_anchor_dim=base_anc,
            raw_dim=raw_d,
            total_dark_dim=self.total_dark_dim if raw_d > 0 else 0,
            out_dim=out_d,
            anchor_names=anc_names,
            guard=guard,
            lam=float(lam),
        )
        node_cid = cid or self.alloc_cid("holon")
        vid = VersionId(node_cid, 1)
        node = WaterNode(
            vid=vid,
            parents=parents,
            input_ports=(PortSpec("state_context", PortKind.LATENT_VEC, in_d),),
            output_ports=(PortSpec("outcome", PortKind.LATENT_VEC, out_d),),
            context_sig=context_sig or ExogenousContextSig(),
            epistemic=EpistemicState(valid_truth=True),
            residency=ResidencyTier.HOT,
            chart=None,
            morphism=ep_op,
            preferred_carrier="morphism",
            domain_tag=domain_tag,
        )
        return self.insert_node(node)

    def _spawn_world_unit(
        self,
        center: torch.Tensor,
        *,
        radius: float,
        out_dim: int,
        context_sig: ExogenousContextSig,
    ) -> VersionId:
        if self.use_ep_dual_births:
            return self.spawn_ep_dual_holon(
                center,
                radius=radius,
                out_dim=out_dim,
                context_sig=context_sig,
            )
        return self.spawn_local_chart(
            center,
            radius=radius,
            out_dim=out_dim,
            context_sig=context_sig,
        )

    @staticmethod
    def _node_dims_and_scope(node: WaterNode) -> tuple[int, int, ScopeChartSpec, float, float, float] | None:
        if isinstance(node.morphism, EPDualCausalOp):
            op = node.morphism
            return op.in_dim, op.out_dim, op.scope, op.weight_sum, op.sq_residual_sum, op.lam
        if node.chart is not None:
            ch = node.chart
            return ch.in_dim, ch.out_dim, ch.scope, ch.weight_sum, ch.sq_residual_sum, ch.lam
        return None

    @staticmethod
    def _revise_node_carriers(
        node: WaterNode,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        *,
        weight: float,
        force_full_weight: bool = False,
    ) -> tuple[ContinuousChartCarrier | None, ExplicitMorphismCarrier | None]:
        if isinstance(node.morphism, EPDualCausalOp):
            return None, node.morphism.revise(
                x_ev, y_ev, evidence_weight=weight, force_full_weight=force_full_weight
            )
        new_chart = (
            None
            if node.chart is None
            else node.chart.revise(x_ev, y_ev, evidence_weight=weight, force_full_weight=force_full_weight)
        )
        new_morph = (
            None
            if node.morphism is None
            else node.morphism.revise(x_ev, y_ev, evidence_weight=weight, force_full_weight=force_full_weight)
        )
        return new_chart, new_morph

    def crystallize_ocean_dark_water(
        self,
        *,
        concept_prefix: str = "crystal",
        min_norm: float = 0.08,
    ) -> list[dict[str, Any]]:
        """Scans active EP-Dual world holons and crystallizes high-energy dark-water features into explicit symbols."""
        events: list[dict[str, Any]] = []
        for vid in self.active_head_vids(domain_tag="world"):
            node = self.get_node(vid)
            if node is None or not isinstance(node.morphism, EPDualCausalOp):
                continue
            slot, energy = node.morphism.max_dark_channel_energy()
            if slot < 0 or energy < min_norm:
                continue
            cname = f"{concept_prefix}:{node.cid.raw}_s{slot}"
            upgraded_op, actual_name = node.morphism.crystallize_top_dark_concept(
                cname, min_norm=min_norm
            )
            if actual_name is None:
                continue
            new_vid = vid.next_version()
            node.superseded_by = new_vid
            self._persist_node_meta(node)
            self.insert_node(
                WaterNode(
                    vid=new_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=vid, role="predecessor"),)
                    + tuple(node.parents),
                    input_ports=node.input_ports,
                    output_ports=node.output_ports,
                    context_sig=node.context_sig,
                    epistemic=node.epistemic.clone(),
                    economic=node.economic.clone(),
                    residency=node.residency,
                    chart=None,
                    morphism=upgraded_op,
                    preferred_carrier="morphism",
                    domain_tag=node.domain_tag,
                    predecessor_vid=vid,
                    metadata={**node.metadata, "crystallized_concept": actual_name},
                )
            )
            ev_info = {
                "old_vid": str(vid),
                "new_vid": str(new_vid),
                "concept_name": actual_name,
                "dark_energy": energy,
                "new_num_anchors": upgraded_op.num_anchors,
            }
            self.record_audit_event("dark_water_crystallized", ev_info)
            events.append(ev_info)
        return events

    def revise_with_evidence(
        self,
        evidence: EvidenceRecord,
        *,
        allow_split: bool = True,
        allow_birth: bool = True,
        birth_radius: float | None = None,
        lam: float = 1e-3,
    ) -> dict[str, Any]:
        """Revises matching causal holons, enforces BlockA causal-hierarchy arbitration, or bifurcates locally."""
        if evidence.origin == EvidenceOrigin.IMAGINED:
            raise PermissionError("IMAGINED evidence is forbidden from revising CausalOcean truth")

        eff_birth_radius = self.default_birth_radius if birth_radius is None else float(birth_radius)
        self._ev_counter += 1
        x_ev = evidence.source_vec.detach().clone().flatten()
        y_ev = evidence.outcome_vec.detach().clone().flatten()
        policy = self.current_policy()
        ev_level = (
            ValidationLevel.INTERVENTIONAL
            if evidence.is_interventional
            else ValidationLevel.OBSERVATIONAL
        )

        candidates: list[tuple[WaterNode, float]] = []
        if evidence.target_vid is not None:
            node = self.get_node(evidence.target_vid)
            if node is not None and self.is_node_active(node.vid, domain_tag=None):
                candidates.append((node, 1.0))
        else:
            raw_candidates: list[tuple[WaterNode, float]] = []
            for vid in self.active_head_vids(domain_tag="world"):
                node = self.get_node(vid)
                assert node is not None
                info = self._node_dims_and_scope(node)
                if info is None:
                    continue
                n_in, n_out, _, _, _, _ = info
                if n_in != x_ev.numel() or n_out != y_ev.numel():
                    continue
                _, w, _ = node.eval_carrier(x_ev)
                w_val = float(w.item())
                if w_val > 1e-3:
                    raw_candidates.append((node, w_val))
            max_raw_w = max((w for _, w in raw_candidates), default=0.0)
            candidates = [(node, w) for node, w in raw_candidates if w >= 0.25 and w >= 0.45 * max_raw_w]

        updated_vids: list[VersionId] = []
        spawned_vids: list[VersionId] = []
        split_events: list[dict[str, Any]] = []
        shielded_vids: list[str] = []

        if not candidates and allow_birth:
            vid = self._spawn_world_unit(
                x_ev,
                radius=eff_birth_radius,
                out_dim=int(y_ev.numel()),
                context_sig=ExogenousContextSig(
                    interlocutors=(evidence.interlocutor,),
                    intervention_mode=ev_level.value,
                ),
            )
            node = self.get_node(vid)
            assert node is not None
            new_chart, new_morph = self._revise_node_carriers(
                node, x_ev, y_ev, weight=evidence.weight
            )
            new_vid = vid.next_version()
            node.superseded_by = new_vid
            self._persist_node_meta(node)
            epi = EpistemicState(
                level=ev_level,
                support_count=1,
                valid_truth=True,
                provenance_evidence_ids=[evidence.evidence_id],
            )
            child = WaterNode(
                vid=new_vid,
                parents=(DepLink(DepMode.PINNED, target_vid=vid, role="predecessor"),),
                input_ports=node.input_ports,
                output_ports=node.output_ports,
                context_sig=node.context_sig,
                epistemic=epi,
                residency=ResidencyTier.HOT,
                chart=new_chart,
                morphism=new_morph,
                preferred_carrier=node.preferred_carrier,
                domain_tag=node.domain_tag,
                predecessor_vid=vid,
            )
            self.insert_node(child)
            spawned_vids.append(new_vid)
            return {
                "action": "birth_and_revise",
                "updated_vids": [],
                "spawned_vids": [str(v) for v in spawned_vids],
                "split_events": [],
                "shielded_vids": [],
            }

        for node, w_val in candidates:
            info = self._node_dims_and_scope(node)
            if info is None:
                if node.morphism is not None:
                    new_morph = node.morphism.revise(x_ev, y_ev, evidence_weight=evidence.weight)
                    new_vid = node.vid.next_version()
                    node.superseded_by = new_vid
                    self._persist_node_meta(node)
                    epi = node.epistemic.clone()
                    epi.support_count += 1
                    self.insert_node(
                        WaterNode(
                            vid=new_vid,
                            parents=(DepLink(DepMode.PINNED, target_vid=node.vid, role="predecessor"),)
                            + tuple(node.parents),
                            input_ports=node.input_ports,
                            output_ports=node.output_ports,
                            context_sig=node.context_sig,
                            epistemic=epi,
                            economic=node.economic.clone(),
                            residency=node.residency,
                            morphism=new_morph,
                            preferred_carrier="morphism",
                            domain_tag=node.domain_tag,
                            predecessor_vid=node.vid,
                        )
                    )
                    updated_vids.append(new_vid)
                continue

            n_in, n_out, n_scope, n_wsum, n_ressum, n_lam = info
            pred, _, _ = node.eval_carrier(x_ev)
            sq_err = (pred - y_ev) ** 2
            err_rms = float(torch.sqrt(sq_err.mean()).item())
            active_k = min(12, int(y_ev.numel()))
            active_err_rms = float(torch.sqrt(sq_err.topk(active_k).values.mean()).item())
            base_sigma = math.sqrt(max(1e-4, n_ressum / max(1.0, n_wsum)))

            # Consult Ocean's first-class Metal MetaRevisionProcess (`ℳ`) for structural arbitration!
            eff_weight = causal_hierarchy_gate_weight(node.epistemic.level, ev_level, evidence.weight)
            dist_to_parent = float(torch.norm(x_ev - n_scope.center.to(x_ev.device)).item())
            meta_proc = self.current_meta_revision()
            meta_dec, _, _ = meta_proc.run(
                {
                    "active_err_rms": active_err_rms,
                    "base_sigma": base_sigma,
                    "n_wsum": n_wsum,
                    "w_val": w_val,
                    "eff_weight": eff_weight,
                    "dist_to_parent": dist_to_parent,
                    "ev_is_interventional": bool(evidence.is_interventional),
                    "node_is_observational": bool(node.epistemic.level == ValidationLevel.OBSERVATIONAL),
                }
            )
            mode = meta_dec["mode"] if (allow_split or eff_weight <= 0.0) else "revise"

            if mode == "shield":
                if w_val >= meta_proc.shield_resp_threshold:
                    if meta_dec.get("significant", False):
                        self.shielded_observational_conflicts += 1
                        self.record_audit_event(
                            "observational_conflict_shielded",
                            {
                                "holon_vid": str(node.vid),
                                "evidence_id": evidence.evidence_id,
                                "err_rms": err_rms,
                                "active_err_rms": active_err_rms,
                                "holon_level": node.epistemic.level.value,
                                "ev_level": ev_level.value,
                            },
                        )
                    shielded_vids.append(str(node.vid))
                continue

            if mode in ("interventional_refutation", "split"):
                # Case A: Same-locus interventional refutation of a false passive observational belief!
                if mode == "interventional_refutation":
                    refuted_vid = node.vid
                    new_vid = refuted_vid.next_version()
                    node.superseded_by = new_vid
                    node.epistemic.counterexample_ids.append(evidence.evidence_id)
                    self._persist_node_meta(node)

                    clean_scope = ScopeChartSpec(
                        center=x_ev.detach().clone(),
                        radius=float(n_scope.radius),
                        sharpness=float(n_scope.sharpness),
                        tau=float(n_scope.tau),
                    )
                    if isinstance(node.morphism, EPDualCausalOp):
                        op_old = node.morphism
                        rep_chart = None
                        rep_morph: ExplicitMorphismCarrier = EPDualCausalOp.create(
                            clean_scope,
                            base_anchor_dim=op_old.base_anchor_dim,
                            raw_dim=op_old.raw_dim,
                            total_dark_dim=op_old.total_dark_dim,
                            out_dim=op_old.out_dim,
                            anchor_names=op_old.anchor_names[: op_old.base_anchor_dim],
                            guard=RelationalGuardSpec(causal_mode=ValidationLevel.INTERVENTIONAL.value),
                            lam=n_lam,
                            basis_seed=op_old.basis_seed,
                        ).revise(x_ev, y_ev, evidence_weight=evidence.weight, force_full_weight=True)
                        pref_r = "morphism"
                    else:
                        rep_chart = ContinuousChartCarrier.create(
                            clean_scope, n_in, n_out, lam=n_lam
                        ).revise(x_ev, y_ev, evidence_weight=evidence.weight, force_full_weight=True)
                        rep_morph = CarrierBridgeEngine.transport_chart_to_morphism(rep_chart)
                        pref_r = "chart"

                    rep_node = WaterNode(
                        vid=new_vid,
                        parents=(DepLink(DepMode.PINNED, target_vid=refuted_vid, role="predecessor"),)
                        + tuple(node.parents),
                        input_ports=node.input_ports,
                        output_ports=node.output_ports,
                        context_sig=node.context_sig.union(
                            ExogenousContextSig(
                                interlocutors=(evidence.interlocutor,),
                                intervention_mode=ValidationLevel.INTERVENTIONAL.value,
                            )
                        ),
                        epistemic=EpistemicState(
                            level=ValidationLevel.INTERVENTIONAL,
                            support_count=1,
                            counterexample_ids=[evidence.evidence_id],
                            valid_truth=True,
                            provenance_evidence_ids=[evidence.evidence_id],
                        ),
                        economic=node.economic.clone(),
                        residency=ResidencyTier.HOT,
                        chart=rep_chart,
                        morphism=rep_morph,
                        preferred_carrier=pref_r,
                        domain_tag=node.domain_tag,
                        predecessor_vid=refuted_vid,
                        metadata={**node.metadata, "refuted_observational_by": evidence.evidence_id},
                    )
                    self.insert_node(rep_node)
                    updated_vids.append(new_vid)
                    split_events.append(
                        {
                            "parent_old": str(refuted_vid),
                            "parent_contracted": str(new_vid),
                            "child_exception": str(new_vid),
                            "mode": "interventional_refutation",
                            "err_rms": err_rms,
                            "base_sigma": base_sigma,
                        }
                    )
                    continue

                if dist_to_parent > 0.15:
                    exc_radius = min(0.95, max(0.24, 0.42 * dist_to_parent))
                else:
                    exc_radius = min(0.6, max(0.25, 0.35 * n_scope.radius))
                exc_sharp = 12.0
                contracted_scope = n_scope.with_exclusion(x_ev, exc_radius=exc_radius, exc_sharp=exc_sharp)

                if isinstance(node.morphism, EPDualCausalOp):
                    op_old = node.morphism
                    excl_tag = str(evidence.metadata.get("exception_concept", f"exc:{evidence.evidence_id}"))
                    contracted_chart = None
                    contracted_morph: ExplicitMorphismCarrier = EPDualCausalOp(
                        scope=contracted_scope,
                        base_anchor_dim=op_old.base_anchor_dim,
                        raw_dim=op_old.raw_dim,
                        total_dark_dim=op_old.total_dark_dim,
                        out_dim=op_old.out_dim,
                        anchor_names=op_old.anchor_names,
                        promoted_dark_indices=op_old.promoted_dark_indices,
                        guard=op_old.guard.with_counterfactual_exclusion(excl_tag),
                        G_anchor=op_old.G_anchor.detach().clone(),
                        B_anchor=op_old.B_anchor.detach().clone(),
                        G_dark_diag=op_old.G_dark_diag.detach().clone(),
                        B_dark=op_old.B_dark.detach().clone(),
                        C_da=op_old.C_da.detach().clone(),
                        lam=op_old.lam,
                        basis_seed=op_old.basis_seed,
                        weight_sum=op_old.weight_sum,
                        sq_residual_sum=op_old.sq_residual_sum,
                        rev_cutoff=op_old.rev_cutoff,
                    )
                else:
                    assert node.chart is not None
                    contracted_chart = ContinuousChartCarrier(
                        scope=contracted_scope,
                        in_dim=n_in,
                        out_dim=n_out,
                        G=node.chart.G.detach().clone(),
                        W=node.chart.W.detach().clone(),
                        lam=n_lam,
                        weight_sum=n_wsum,
                        sq_residual_sum=n_ressum,
                        rev_cutoff=node.chart.rev_cutoff,
                    )
                    contracted_morph = CarrierBridgeEngine.transport_chart_to_morphism(contracted_chart)

                new_parent_vid = node.vid.next_version()
                node.superseded_by = new_parent_vid
                self._persist_node_meta(node)

                epi_parent = node.epistemic.clone()
                epi_parent.counterexample_ids.append(evidence.evidence_id)
                epi_parent.provenance_evidence_ids.append(evidence.evidence_id)
                parent_v2 = WaterNode(
                    vid=new_parent_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=node.vid, role="predecessor"),)
                    + tuple(node.parents),
                    input_ports=node.input_ports,
                    output_ports=node.output_ports,
                    context_sig=node.context_sig,
                    epistemic=epi_parent,
                    economic=node.economic.clone(),
                    residency=node.residency,
                    chart=contracted_chart,
                    morphism=contracted_morph,
                    preferred_carrier=node.preferred_carrier,
                    domain_tag=node.domain_tag,
                    predecessor_vid=node.vid,
                    metadata={**node.metadata, "split_reason": "counterexample_hole"},
                )
                self.insert_node(parent_v2)
                updated_vids.append(new_parent_vid)

                exc_cid = self.alloc_cid("split_exc")
                exc_scope = ScopeChartSpec(
                    center=x_ev.detach().clone(),
                    radius=exc_radius,
                    sharpness=exc_sharp,
                    tau=0.05,
                )
                if isinstance(node.morphism, EPDualCausalOp):
                    op_old = node.morphism
                    exc_chart = None
                    exc_morph = EPDualCausalOp.create(
                        exc_scope,
                        base_anchor_dim=op_old.base_anchor_dim,
                        raw_dim=op_old.raw_dim,
                        total_dark_dim=op_old.total_dark_dim,
                        out_dim=op_old.out_dim,
                        anchor_names=op_old.anchor_names[: op_old.base_anchor_dim],
                        guard=RelationalGuardSpec(causal_mode=ev_level.value),
                        lam=n_lam,
                        basis_seed=op_old.basis_seed,
                    ).revise(x_ev, y_ev, evidence_weight=evidence.weight, force_full_weight=True)
                    pref_c = "morphism"
                else:
                    exc_chart = ContinuousChartCarrier.create(
                        exc_scope, n_in, n_out, lam=n_lam
                    ).revise(x_ev, y_ev, evidence_weight=evidence.weight, force_full_weight=True)
                    exc_morph = CarrierBridgeEngine.transport_chart_to_morphism(exc_chart)
                    pref_c = "chart"

                exc_vid = VersionId(exc_cid, 1)
                exc_node = WaterNode(
                    vid=exc_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=new_parent_vid, role="split_parent"),),
                    input_ports=node.input_ports,
                    output_ports=node.output_ports,
                    context_sig=node.context_sig.union(
                        ExogenousContextSig(
                            interlocutors=(evidence.interlocutor,),
                            intervention_mode=ev_level.value,
                        )
                    ),
                    epistemic=EpistemicState(
                        level=ev_level,
                        support_count=1,
                        valid_truth=True,
                        provenance_evidence_ids=[evidence.evidence_id],
                    ),
                    residency=ResidencyTier.HOT,
                    chart=exc_chart,
                    morphism=exc_morph,
                    preferred_carrier=pref_c,
                    domain_tag=node.domain_tag,
                    metadata={"exception_of": str(new_parent_vid), "trigger_evidence": evidence.evidence_id},
                )
                self.insert_node(exc_node)
                spawned_vids.append(exc_vid)
                split_events.append(
                    {
                        "parent_old": str(node.vid),
                        "parent_contracted": str(new_parent_vid),
                        "child_exception": str(exc_vid),
                        "err_rms": err_rms,
                        "base_sigma": base_sigma,
                    }
                )
            else:
                # Non-conflicting confirmation or higher/equal causal-rank evidence
                use_w = evidence.weight if eff_weight > 0.0 else 0.15 * evidence.weight
                new_chart, new_morph = self._revise_node_carriers(node, x_ev, y_ev, weight=use_w)
                new_vid = node.vid.next_version()
                node.superseded_by = new_vid
                self._persist_node_meta(node)

                epi = node.epistemic.clone()
                epi.support_count += 1
                if evidence.is_interventional and epi.level == ValidationLevel.OBSERVATIONAL:
                    epi.level = ValidationLevel.INTERVENTIONAL
                epi.provenance_evidence_ids.append(evidence.evidence_id)
                epi.residual_ema = 0.8 * epi.residual_ema + 0.2 * err_rms

                econ = node.economic.clone()
                econ.uses += 1

                next_node = WaterNode(
                    vid=new_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=node.vid, role="predecessor"),)
                    + tuple(node.parents),
                    input_ports=node.input_ports,
                    output_ports=node.output_ports,
                    context_sig=node.context_sig,
                    epistemic=epi,
                    economic=econ,
                    residency=node.residency,
                    chart=new_chart,
                    morphism=new_morph,
                    preferred_carrier=node.preferred_carrier,
                    domain_tag=node.domain_tag,
                    predecessor_vid=node.vid,
                    metadata=dict(node.metadata),
                )
                self.insert_node(next_node)
                updated_vids.append(new_vid)

        max_cand_w = max((w for _, w in candidates), default=0.0)
        if allow_birth and max_cand_w < 0.45 and not split_events and not shielded_vids:
            b_vid = self._spawn_world_unit(
                x_ev,
                radius=eff_birth_radius,
                out_dim=int(y_ev.numel()),
                context_sig=ExogenousContextSig(
                    interlocutors=(evidence.interlocutor,),
                    intervention_mode=ev_level.value,
                ),
            )
            b_node = self.get_node(b_vid)
            assert b_node is not None
            new_chart, new_morph = self._revise_node_carriers(
                b_node, x_ev, y_ev, weight=evidence.weight
            )
            new_vid = b_vid.next_version()
            b_node.superseded_by = new_vid
            self._persist_node_meta(b_node)
            epi_b = EpistemicState(
                level=ev_level,
                support_count=1,
                valid_truth=True,
                provenance_evidence_ids=[evidence.evidence_id],
            )
            self.insert_node(
                WaterNode(
                    vid=new_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=b_vid, role="predecessor"),),
                    input_ports=b_node.input_ports,
                    output_ports=b_node.output_ports,
                    context_sig=b_node.context_sig,
                    epistemic=epi_b,
                    residency=ResidencyTier.HOT,
                    chart=new_chart,
                    morphism=new_morph,
                    preferred_carrier=b_node.preferred_carrier,
                    domain_tag=b_node.domain_tag,
                    predecessor_vid=b_vid,
                )
            )
            spawned_vids.append(new_vid)

        return {
            "action": (
                "split"
                if split_events
                else ("shielded" if (shielded_vids and not updated_vids and not spawned_vids) else ("birth_and_revise" if spawned_vids else "revise"))
            ),
            "updated_vids": [str(v) for v in updated_vids],
            "spawned_vids": [str(v) for v in spawned_vids],
            "split_events": split_events,
            "shielded_vids": shielded_vids,
        }

    def merge_agreeing_charts(
        self, vid_a: VersionId, vid_b: VersionId, probes: torch.Tensor, *, agreement_tol: float = 0.15
    ) -> VersionId | None:
        """Agreement-driven metabolic merge collapsing redundant agreeing charts while keeping lineage closed."""
        node_a = self.get_node(vid_a)
        node_b = self.get_node(vid_b)
        if node_a is None or node_b is None or node_a.chart is None or node_b.chart is None:
            return None
        pa, _, _ = node_a.eval_carrier(probes)
        pb, _, _ = node_b.eval_carrier(probes)
        max_diff = float((pa - pb).abs().max().item())
        if max_diff > agreement_tol:
            return None

        ca, cb = node_a.chart, node_b.chart
        if ca.in_dim != cb.in_dim or ca.out_dim != cb.out_dim:
            return None
        eye = torch.eye(ca.in_dim + 1, dtype=ca.G.dtype) * ca.lam
        G_m = ca.G + cb.G - eye
        B_a = ca.G @ ca.W
        B_b = cb.G @ cb.W
        W_m = torch.linalg.solve(G_m, B_a + B_b)
        mid_center = 0.5 * (ca.scope.center + cb.scope.center)
        dist_centers = float(torch.norm(ca.scope.center - cb.scope.center).item())
        merged_radius = max(ca.scope.radius, cb.scope.radius) + 0.5 * dist_centers
        merged_chart = ContinuousChartCarrier(
            scope=ScopeChartSpec(center=mid_center, radius=merged_radius, sharpness=ca.scope.sharpness, tau=ca.scope.tau),
            in_dim=ca.in_dim,
            out_dim=ca.out_dim,
            G=G_m,
            W=W_m,
            lam=ca.lam,
            weight_sum=ca.weight_sum + cb.weight_sum,
            sq_residual_sum=ca.sq_residual_sum + cb.sq_residual_sum,
            rev_cutoff=ca.rev_cutoff,
        )
        merged_morph = CarrierBridgeEngine.transport_chart_to_morphism(merged_chart)

        merged_cid = self.alloc_cid("merged_chart")
        merged_vid = VersionId(merged_cid, 1)
        node_a.superseded_by = merged_vid
        node_b.superseded_by = merged_vid
        self._persist_node_meta(node_a)
        self._persist_node_meta(node_b)

        merged_epi = EpistemicState(
            level=node_a.epistemic.level
            if node_a.epistemic.level == node_b.epistemic.level
            else ValidationLevel.OBSERVATIONAL,
            support_count=node_a.epistemic.support_count + node_b.epistemic.support_count,
            counterexample_ids=sorted(set(node_a.epistemic.counterexample_ids) | set(node_b.epistemic.counterexample_ids)),
            valid_truth=True,
            provenance_evidence_ids=list(
                dict.fromkeys(node_a.epistemic.provenance_evidence_ids + node_b.epistemic.provenance_evidence_ids)
            ),
        )
        merged_node = WaterNode(
            vid=merged_vid,
            parents=(
                DepLink(DepMode.PINNED, target_vid=vid_a, role="merge_parent"),
                DepLink(DepMode.PINNED, target_vid=vid_b, role="merge_parent"),
            ),
            input_ports=node_a.input_ports,
            output_ports=node_a.output_ports,
            context_sig=node_a.context_sig.union(node_b.context_sig),
            epistemic=merged_epi,
            residency=ResidencyTier.HOT,
            chart=merged_chart,
            morphism=merged_morph,
            preferred_carrier=node_a.preferred_carrier,
            domain_tag=node_a.domain_tag,
            metadata={"merged_from": [str(vid_a), str(vid_b)], "probe_max_diff": max_diff},
        )
        self.insert_node(merged_node)
        return merged_vid
