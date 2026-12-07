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


class CausalOcean:
    """Unbounded, append-only Version-DAG causal ocean with SQLite WAL persistence."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        in_dim: int = 128,
        out_dim: int = 128,
        default_birth_radius: float = 1.6,
    ):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.default_birth_radius = float(default_birth_radius)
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

        # Register the body's own inquiry/split policy as a first-class citizen in the ocean.
        self.policy_cid = CausalId("body_self:kanli_policy")
        policy_vid = VersionId(self.policy_cid, 1)
        self.insert_node(
            WaterNode(
                vid=policy_vid,
                input_ports=(PortSpec("metrics", PortKind.SCALAR_METRIC, 3),),
                output_ports=(PortSpec("decision", PortKind.BODY_TRANSITION_OP, 2),),
                epistemic=EpistemicState(level=ValidationLevel.INTERVENTIONAL, valid_truth=True),
                morphism=BodySelfPolicyOp(),
                preferred_carrier="morphism",
                domain_tag="body_self",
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
        norm_w = W_stack / w_sum.clamp(min=1e-12).unsqueeze(0)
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

    def revise_with_evidence(
        self,
        evidence: EvidenceRecord,
        *,
        allow_split: bool = True,
        allow_birth: bool = True,
        birth_radius: float | None = None,
    ) -> dict[str, Any]:
        """Revises matching causal units or triggers local contradiction-driven bifurcation."""
        if evidence.origin == EvidenceOrigin.IMAGINED:
            raise PermissionError("IMAGINED evidence is forbidden from revising CausalOcean truth")

        eff_birth_radius = self.default_birth_radius if birth_radius is None else float(birth_radius)
        self._ev_counter += 1
        x_ev = evidence.source_vec.detach().clone().flatten()
        y_ev = evidence.outcome_vec.detach().clone().flatten()
        policy = self.current_policy()

        candidates: list[tuple[WaterNode, float]] = []
        if evidence.target_vid is not None:
            node = self.get_node(evidence.target_vid)
            if node is not None and self.is_node_active(node.vid, domain_tag=None):
                candidates.append((node, 1.0))
        else:
            for vid in self.active_head_vids(domain_tag="world"):
                node = self.get_node(vid)
                assert node is not None
                if node.chart is None or node.chart.in_dim != x_ev.numel() or node.chart.out_dim != y_ev.numel():
                    continue
                _, w, _ = node.eval_carrier(x_ev)
                w_val = float(w.item())
                if w_val > 1e-3:
                    candidates.append((node, w_val))

        updated_vids: list[VersionId] = []
        spawned_vids: list[VersionId] = []
        split_events: list[dict[str, Any]] = []

        if not candidates and allow_birth:
            vid = self.spawn_local_chart(
                x_ev,
                radius=eff_birth_radius,
                out_dim=int(y_ev.numel()),
                context_sig=ExogenousContextSig(interlocutors=(evidence.interlocutor,)),
            )
            node = self.get_node(vid)
            assert node is not None and node.chart is not None and node.morphism is not None
            new_chart = node.chart.revise(x_ev, y_ev, evidence_weight=evidence.weight)
            new_morph = node.morphism.revise(x_ev, y_ev, evidence_weight=evidence.weight)
            new_vid = vid.next_version()
            node.superseded_by = new_vid
            self._persist_node_meta(node)
            epi = EpistemicState(
                level=ValidationLevel.INTERVENTIONAL
                if evidence.is_interventional
                else ValidationLevel.OBSERVATIONAL,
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
            }

        for node, w_val in candidates:
            if node.chart is None or node.morphism is None:
                continue
            pred, _, _ = node.eval_carrier(x_ev)
            err_rms = float(torch.sqrt(((pred - y_ev) ** 2).mean()).item())
            base_sigma = math.sqrt(max(1e-4, node.chart.sq_residual_sum / max(1.0, node.chart.weight_sum)))
            contradiction = (
                allow_split
                and node.chart.weight_sum >= policy.split_min_support
                and w_val >= 0.25
                and err_rms > max(0.35, policy.split_z_threshold * base_sigma)
            )
            if contradiction:
                # Carve smooth local exclusion hole sized by separation from parent center
                dist_to_parent = float(torch.norm(x_ev - node.chart.scope.center.to(x_ev.device)).item())
                if dist_to_parent > 0.15:
                    exc_radius = min(0.9, max(0.24, 0.42 * dist_to_parent))
                else:
                    exc_radius = min(0.6, max(0.25, 0.35 * node.chart.scope.radius))
                exc_sharp = 12.0
                contracted_scope = node.chart.scope.with_exclusion(x_ev, exc_radius=exc_radius, exc_sharp=exc_sharp)
                contracted_chart = ContinuousChartCarrier(
                    scope=contracted_scope,
                    in_dim=node.chart.in_dim,
                    out_dim=node.chart.out_dim,
                    G=node.chart.G.detach().clone(),
                    W=node.chart.W.detach().clone(),
                    lam=node.chart.lam,
                    weight_sum=node.chart.weight_sum,
                    sq_residual_sum=node.chart.sq_residual_sum,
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

                # Birth competing local exception chart centered at the contradicting evidence
                exc_cid = self.alloc_cid("split_exc")
                exc_scope = ScopeChartSpec(
                    center=x_ev.detach().clone(),
                    radius=exc_radius,
                    sharpness=exc_sharp,
                    tau=0.05,
                )
                exc_chart = ContinuousChartCarrier.create(
                    exc_scope, node.chart.in_dim, node.chart.out_dim, lam=node.chart.lam
                ).revise(x_ev, y_ev, evidence_weight=evidence.weight, force_full_weight=True)
                exc_morph = CarrierBridgeEngine.transport_chart_to_morphism(exc_chart)
                exc_vid = VersionId(exc_cid, 1)
                exc_node = WaterNode(
                    vid=exc_vid,
                    parents=(DepLink(DepMode.PINNED, target_vid=new_parent_vid, role="split_parent"),),
                    input_ports=node.input_ports,
                    output_ports=node.output_ports,
                    context_sig=node.context_sig.union(
                        ExogenousContextSig(interlocutors=(evidence.interlocutor,))
                    ),
                    epistemic=EpistemicState(
                        level=ValidationLevel.INTERVENTIONAL
                        if evidence.is_interventional
                        else ValidationLevel.OBSERVATIONAL,
                        support_count=1,
                        valid_truth=True,
                        provenance_evidence_ids=[evidence.evidence_id],
                    ),
                    residency=ResidencyTier.HOT,
                    chart=exc_chart,
                    morphism=exc_morph,
                    preferred_carrier="chart",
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
                new_chart = node.chart.revise(x_ev, y_ev, evidence_weight=evidence.weight)
                new_morph = node.morphism.revise(x_ev, y_ev, evidence_weight=evidence.weight)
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

        # If no existing chart strongly owned x_ev (fringe w < 0.45) and no split occurred, birth a dedicated chart
        max_cand_w = max((w for _, w in candidates), default=0.0)
        if allow_birth and max_cand_w < 0.45 and not split_events:
            b_vid = self.spawn_local_chart(
                x_ev,
                radius=eff_birth_radius,
                out_dim=int(y_ev.numel()),
                context_sig=ExogenousContextSig(interlocutors=(evidence.interlocutor,)),
            )
            b_node = self.get_node(b_vid)
            assert b_node is not None and b_node.chart is not None and b_node.morphism is not None
            new_chart = b_node.chart.revise(x_ev, y_ev, evidence_weight=evidence.weight)
            new_morph = b_node.morphism.revise(x_ev, y_ev, evidence_weight=evidence.weight)
            new_vid = b_vid.next_version()
            b_node.superseded_by = new_vid
            self._persist_node_meta(b_node)
            epi_b = EpistemicState(
                level=ValidationLevel.INTERVENTIONAL
                if evidence.is_interventional
                else ValidationLevel.OBSERVATIONAL,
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
            "action": "split" if split_events else ("birth_and_revise" if spawned_vids else "revise"),
            "updated_vids": [str(v) for v in updated_vids],
            "spawned_vids": [str(v) for v in spawned_vids],
            "split_events": split_events,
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
