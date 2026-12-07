"""CausalFire: recipient-dependent proposal, async multi-span membrane, and deadlock-free settlement."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Callable

import torch

from mengli_kanli.ocean_store import CausalOcean
from mengli_kanli.process_kernel import (
    CausalProcess,
    ContHandle,
    Feedback,
    PortType,
    SeqProcess,
    compose,
)
from mengli_kanli.schema import (
    CausalId,
    EvidenceOrigin,
    EvidenceRecord,
    ExogenousContextSig,
    OceanEvalTrace,
    OpenObligation,
    ValidationLevel,
    VersionId,
)


def compute_binding_digest(
    obligation_cid: CausalId,
    obligation_vid: VersionId,
    recipients: frozenset[str],
    utterance_bytes: bytes,
) -> str:
    payload = json.dumps(
        {
            "obl_cid": obligation_cid.raw,
            "obl_vid": str(obligation_vid),
            "recipients": sorted(recipients),
            "utterance_hex": utterance_bytes.hex(),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DependentFireProposal:
    """Inseparable recipient-conditioned action proposal section over CausalOcean."""

    proposal_id: str
    source_obligation_cid: CausalId
    source_obligation_vid: VersionId
    target_recipients: frozenset[str]
    utterance_bytes: bytes
    binding_digest: str
    interventional_forecast_by_recipient: dict[str, dict[str, Any]]
    abstain_baseline_forecast: dict[str, Any]
    expected_voi: float
    action_cost: float
    is_imagined: bool = False
    context_sig: ExogenousContextSig = field(default_factory=ExogenousContextSig)

    def verify_integrity(self) -> bool:
        expected = compute_binding_digest(
            self.source_obligation_cid,
            self.source_obligation_vid,
            self.target_recipients,
            self.utterance_bytes,
        )
        return bool(self.target_recipients) and bool(self.utterance_bytes) and expected == self.binding_digest


@dataclass(frozen=True)
class EpistemicCommitmentRecord:
    """Addressed commitment `B` for Heaven-7 control-coalgebra Feedback Section Closure (`p ∘ k = id_B`)."""

    origin_vid: VersionId
    recipients: frozenset[str]
    utterance_digest: str
    temporal_state_anchor: int


@dataclass
class PortPointProcess(CausalProcess):
    """Pointing stage (`脑 -> 指向需求`): maps context in `D` to typed `Need(port_id)`."""

    port_id: str
    in_dim: int
    expected_gain: float = 0.5
    kind: str = "port_point_process"

    @property
    def in_port(self) -> PortType:
        return PortType.matter(self.in_dim)

    @property
    def out_port(self) -> PortType:
        return PortType.need(self.port_id)

    def clone(self) -> "PortPointProcess":
        return PortPointProcess(self.port_id, self.in_dim, float(self.expected_gain))

    def run(self, x: Any) -> tuple[dict[str, Any], float, ContHandle]:
        payload = {"port_id": self.port_id, "ctx": x, "expected_gain": self.expected_gain}
        return (
            payload,
            0.0,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=payload,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["PortPointProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        nxt = self.clone()
        nxt.expected_gain = 0.8 * nxt.expected_gain + 0.2 * float(fb_out.net_negentropy_gain)
        return nxt, fb_out


@dataclass
class PortPhraseProcess(CausalProcess):
    """Phrasing stage (`指向需求 -> 措辞`): binds `Need(port_id)` to typed `Utt(port_id)`."""

    port_id: str
    utterance_bytes: bytes = b"query"
    kind: str = "port_phrase_process"

    @property
    def in_port(self) -> PortType:
        return PortType.need(self.port_id)

    @property
    def out_port(self) -> PortType:
        return PortType.utt(self.port_id)

    def clone(self) -> "PortPhraseProcess":
        return PortPhraseProcess(self.port_id, self.utterance_bytes)

    def run(self, x: Any) -> tuple[dict[str, Any], float, ContHandle]:
        ctx = x["ctx"] if isinstance(x, dict) and "ctx" in x else x
        payload = {"port_id": self.port_id, "ctx": ctx, "utterance_bytes": self.utterance_bytes}
        return (
            payload,
            0.0,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=payload,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["PortPhraseProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        return self.clone(), fb_out


@dataclass
class PortSendProcess(CausalProcess):
    """Membrane dispatch stage (`措辞 -> 回执`): binds `Utt(port_id)` to typed `Receipt(port_id)`."""

    port_id: str
    action_cost: float = 0.5
    last_dispatched_bytes: bytes = b""
    settled_count: int = 0
    kind: str = "port_send_process"

    @property
    def in_port(self) -> PortType:
        return PortType.utt(self.port_id)

    @property
    def out_port(self) -> PortType:
        return PortType.receipt(self.port_id)

    def clone(self) -> "PortSendProcess":
        return PortSendProcess(self.port_id, float(self.action_cost), self.last_dispatched_bytes, int(self.settled_count))

    def run(self, x: Any) -> tuple[dict[str, Any], float, ContHandle]:
        utt = x.get("utterance_bytes", b"") if isinstance(x, dict) else b""
        ctx = x.get("ctx") if isinstance(x, dict) else x
        self.last_dispatched_bytes = utt
        payload = {"port_id": self.port_id, "utterance_bytes": utt, "action_cost": self.action_cost, "ctx": ctx}
        return (
            payload,
            0.0,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=payload,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["PortSendProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        nxt = self.clone()
        if fb_out.origin == EvidenceOrigin.REAL_MEMBRANE and not fb_out.metadata.get("timeout", False):
            nxt.settled_count += 1
        return nxt, fb_out


def build_typed_inquiry_process(
    in_dim: int,
    port_id: str,
    utterance_bytes: bytes,
    *,
    action_cost: float = 0.5,
    expected_gain: float = 0.5,
) -> SeqProcess:
    """Builds the unified typed process `Point(D->Need(r)) ; Phrase(Need(r)->Utt(r)) ; Send(Utt(r)->Receipt(r))`."""
    pt = PortPointProcess(port_id=port_id, in_dim=in_dim, expected_gain=expected_gain)
    ph = PortPhraseProcess(port_id=port_id, utterance_bytes=utterance_bytes)
    sd = PortSendProcess(port_id=port_id, action_cost=action_cost)
    return compose(compose(pt, ph), sd)


@dataclass
class FireContractNode:
    """Async in-flight contract persisted in isolated CausalOcean lanes (no fixed eviction cap)."""

    action_id: str
    lane: str  # "calm_lane" | "contact_lane"
    dispatched_recipients: frozenset[str]
    created_tick: int
    expire_after_ticks: int = 40
    proposal: DependentFireProposal | None = None
    commitment: EpistemicCommitmentRecord | None = None
    inquiry_process: SeqProcess | None = None
    inquiry_cont: ContHandle | None = None
    settled_recipients: set[str] = field(default_factory=set)
    pending_recipients: set[str] = field(default_factory=set)
    frozen_pre_prediction: torch.Tensor | None = None
    source_vec: torch.Tensor | None = None
    action_vec: torch.Tensor | None = None
    status: str = "IN_FLIGHT"
    timeout_recorded: bool = False
    span_receipts: list[dict[str, Any]] = field(default_factory=list)

    def project_commitment(self) -> EpistemicCommitmentRecord | None:
        """Backward settlement retraction `p : VerifiedContractReceipt -> B`."""
        if self.commitment is None:
            return None
        return EpistemicCommitmentRecord(
            origin_vid=self.commitment.origin_vid,
            recipients=self.dispatched_recipients,
            utterance_digest=self.commitment.utterance_digest,
            temporal_state_anchor=self.commitment.temporal_state_anchor,
        )


@dataclass(frozen=True)
class MembraneSpan:
    """Single incoming UTF-8 span inside a possibly multi-span heterogeneous MembraneBatch.

    On a pure UTF-8 Membrane (`latent_source=None, latent_consequence=None`), the body's own
    versioned `MembraneBytePerceptionOp` + `TemporalStateOp` decode `payload_bytes` directly!
    """

    event_id: str
    span_index: int
    speaker_port: str
    in_reply_to_action_id: str | None
    payload_bytes: bytes
    latent_source: torch.Tensor | None = None
    latent_consequence: torch.Tensor | None = None
    timestamp: int = 0
    action_vec: torch.Tensor | None = None


@dataclass(frozen=True)
class MembraneBatch:
    """Asynchronous batch carrying 1..N mixed spans from book/mother/calculator/ambient."""

    batch_id: str
    spans: list[MembraneSpan]
    timestamp: int


class CausalFire:
    """Async multi-port Fire engine coupled directly into CausalOcean."""

    def __init__(
        self,
        ocean: CausalOcean,
        *,
        expire_after_ticks: int = 40,
        budget_limit: float = 10.0,
    ):
        self.ocean = ocean
        self.expire_after_ticks = int(expire_after_ticks)
        self.budget_limit = float(budget_limit)
        self._action_seq = 0
        self._proposal_seq = 0
        self._contracts: dict[str, FireContractNode] = {}
        self._calm_queue: dict[str, FireContractNode] = {}
        self._consumed_keys: set[tuple[str, str, str]] = set()  # (event_id, action_id, port)
        self.blocked_mismatch_count = 0
        self.verified_section_closures = 0

    def _persist_contract(self, contract: FireContractNode) -> None:
        payload = {
            "action_id": contract.action_id,
            "lane": contract.lane,
            "dispatched_recipients": sorted(contract.dispatched_recipients),
            "created_tick": contract.created_tick,
            "status": contract.status,
            "settled_recipients": sorted(contract.settled_recipients),
            "pending_recipients": sorted(contract.pending_recipients),
            "span_receipts": contract.span_receipts,
            "proposal_id": None if contract.proposal is None else contract.proposal.proposal_id,
            "binding_digest": None if contract.proposal is None else contract.proposal.binding_digest,
        }
        self.ocean._conn.execute(
            "INSERT OR REPLACE INTO fire_contracts (action_id, lane, status, payload_json) VALUES (?, ?, ?, ?)",
            (contract.action_id, contract.lane, contract.status, json.dumps(payload, ensure_ascii=False)),
        )
        self.ocean._conn.commit()

    def in_flight_contact_count(self) -> int:
        return sum(1 for c in self._contracts.values() if c.status in ("IN_FLIGHT", "PARTIAL_SETTLED"))

    def dormant_contact_count(self) -> int:
        return sum(1 for c in self._contracts.values() if c.status == "EXPIRED_DORMANT")

    def pending_calm_count(self) -> int:
        return len(self._calm_queue)

    def propose_from_ocean(
        self,
        x_query: torch.Tensor,
        candidate_recipient_sets: list[frozenset[str]],
        *,
        utterance_builder: Callable[[OpenObligation, frozenset[str]], bytes],
        cost_fn: Callable[[frozenset[str]], float],
        interventional_gain_fn: Callable[[OpenObligation, OceanEvalTrace, frozenset[str]], float],
        query_tag: str = "query",
        preferred_recipients: frozenset[str] | None = None,
        is_imagined: bool = False,
    ) -> tuple[DependentFireProposal | None, OceanEvalTrace]:
        """Forms a dependent Fire proposal directly from CausalOcean open_sink / sheaf_discord."""
        trace = self.ocean.evaluate(x_query)
        policy = self.ocean.current_policy()
        sink_val = float(trace.open_sink_mass.mean().item())
        discord_val = float(trace.sheaf_discord.mean().item())

        # Determine if an existing obligation or fresh epistemic gap motivates inquiry
        if preferred_recipients is None:
            preferred_recipients = candidate_recipient_sets[0] if candidate_recipient_sets else frozenset({"mother"})

        prov = set(trace.active_vids) if trace.active_vids else {self.ocean._latest_by_cid[self.ocean.policy_cid]}
        obl = self.ocean.open_or_merge_obligation(
            domain_center=x_query.detach().clone().flatten(),
            provenance_vids=prov,
            preferred_recipients=preferred_recipients,
            query_tag=query_tag,
            expected_info_gain=max(sink_val, math_sqrt_safe(discord_val)),
        )

        best_prop: DependentFireProposal | None = None
        best_voi = 0.0
        abstain_cov = float(trace.prediction_cov.mean().item())
        abstain_baseline = {"abstain_cov": abstain_cov, "sink": sink_val, "discord": discord_val}

        for rset in candidate_recipient_sets:
            if not rset:
                continue
            raw_gain = float(interventional_gain_fn(obl, trace, rset))
            act_cost = float(cost_fn(rset))
            pol_in = torch.tensor([sink_val, raw_gain, act_cost], dtype=torch.float32)
            pol_out, _, _ = policy.predict(pol_in)
            net_voi = float(pol_out[0].item())
            if net_voi <= 0.0:
                continue
            if net_voi > best_voi:
                utt = utterance_builder(obl, rset)
                self._proposal_seq += 1
                pid = f"prop:{self._proposal_seq}"
                digest = compute_binding_digest(obl.cid, obl.vid, rset, utt)
                per_rec_forecast = {
                    p: {"expected_gain": raw_gain / len(rset), "recipient": p} for p in sorted(rset)
                }
                best_voi = net_voi
                best_prop = DependentFireProposal(
                    proposal_id=pid,
                    source_obligation_cid=obl.cid,
                    source_obligation_vid=obl.vid,
                    target_recipients=rset,
                    utterance_bytes=utt,
                    binding_digest=digest,
                    interventional_forecast_by_recipient=per_rec_forecast,
                    abstain_baseline_forecast=abstain_baseline,
                    expected_voi=net_voi,
                    action_cost=act_cost,
                    is_imagined=is_imagined,
                    context_sig=ExogenousContextSig(
                        interlocutors=tuple(sorted(rset)),
                        intervention_mode="interventional",
                    ),
                )
        return best_prop, trace

    def authorize_and_dispatch(
        self,
        proposal: DependentFireProposal,
        actual_recipients: frozenset[str],
        current_tick: int,
        *,
        source_vec: torch.Tensor,
        action_vec: torch.Tensor | None = None,
    ) -> FireContractNode | None:
        """Membrane dispatch gate: enforces 100% equality between conditioned & dispatched recipients."""
        if proposal.is_imagined:
            self.ocean.record_audit_event(
                "dispatch_rejected_imagined",
                {"proposal_id": proposal.proposal_id, "tick": current_tick},
            )
            return None

        if not proposal.verify_integrity():
            self.ocean.record_audit_event(
                "dispatch_rejected_integrity",
                {"proposal_id": proposal.proposal_id, "tick": current_tick},
            )
            return None

        if frozenset(actual_recipients) != proposal.target_recipients:
            self.blocked_mismatch_count += 1
            self.ocean.record_audit_event(
                "dispatch_recipient_mismatch_blocked",
                {
                    "proposal_id": proposal.proposal_id,
                    "conditioned_recipients": sorted(proposal.target_recipients),
                    "attempted_recipients": sorted(actual_recipients),
                    "tick": current_tick,
                },
            )
            return None

        if proposal.action_cost > self.budget_limit:
            self.ocean.record_audit_event(
                "dispatch_rejected_budget",
                {"proposal_id": proposal.proposal_id, "cost": proposal.action_cost, "tick": current_tick},
            )
            return None

        # Verify source obligation version matches live ocean obligation
        obl = self.ocean.get_obligation(proposal.source_obligation_cid)
        if obl is None or obl.vid != proposal.source_obligation_vid:
            self.ocean.record_audit_event(
                "dispatch_rejected_stale_obligation",
                {"proposal_id": proposal.proposal_id, "tick": current_tick},
            )
            return None

        pre_trace = self.ocean.evaluate(source_vec)
        self._action_seq += 1
        aid = f"action:{self._action_seq}"
        t_anchor = int(self.ocean.current_temporal_state().step_count)
        utt_dig = hashlib.sha256(proposal.utterance_bytes).hexdigest()[:24]
        commitment = EpistemicCommitmentRecord(
            origin_vid=proposal.source_obligation_vid,
            recipients=frozenset(actual_recipients),
            utterance_digest=utt_dig,
            temporal_state_anchor=t_anchor,
        )
        inq_proc: SeqProcess | None = None
        inq_cont: ContHandle | None = None
        if len(actual_recipients) == 1:
            sole_p = next(iter(actual_recipients))
            inq_proc = build_typed_inquiry_process(
                int(source_vec.numel()),
                sole_p,
                proposal.utterance_bytes,
                action_cost=proposal.action_cost,
                expected_gain=proposal.expected_voi,
            )
            _, _, inq_cont = inq_proc.run(source_vec.detach().clone())

        contract = FireContractNode(
            action_id=aid,
            lane="contact_lane",
            dispatched_recipients=frozenset(actual_recipients),
            created_tick=int(current_tick),
            expire_after_ticks=self.expire_after_ticks,
            proposal=proposal,
            commitment=commitment,
            inquiry_process=inq_proc,
            inquiry_cont=inq_cont,
            settled_recipients=set(),
            pending_recipients=set(actual_recipients),
            frozen_pre_prediction=pre_trace.prediction_mean.detach().clone(),
            source_vec=source_vec.detach().clone(),
            action_vec=None if action_vec is None else action_vec.detach().clone(),
            status="IN_FLIGHT",
        )
        # Update self-learned PortActionHolon sent counters in CausalOcean if registered
        for p_name in actual_recipients:
            p_cid = CausalId(f"port_action:{p_name}")
            if p_cid in self.ocean._latest_by_cid:
                _, p_op = self.ocean.register_or_get_port_holon(p_name, action_cost=proposal.action_cost)
                p_upd = p_op.clone()
                p_upd.queries_sent += 1
                self.ocean.update_port_holon(p_name, p_upd)
        self._contracts[aid] = contract
        self._persist_contract(contract)
        return contract

    def propose_autonomous_from_bytes(
        self,
        query_bytes: bytes,
        port_costs: dict[str, float],
        *,
        current_tick: int = 0,
        explore_ucb: float = 0.40,
        query_tag: str = "auto_byte_query",
    ) -> tuple[DependentFireProposal | None, torch.Tensor, OceanEvalTrace]:
        """100% self-learned Fire proposal directly from raw UTF-8 bytes & Ocean PortActionHolons.

        ZERO hand-coded port affinities! Uses:
        1) `MembraneBytePerceptionOp` (in Ocean) to encode raw UTF-8 bytes,
        2) `TemporalStateOp` (in Ocean) to fuse cross-tick recurrent entity/context state `h_t`,
        3) `CausalOcean.evaluate` open_sink_mass, sheaf_discord, and epistemic status,
        4) `PortActionHolonOp` (in Ocean) learned reply reliability & context competence!
        """
        perc = self.ocean.current_perception()
        z_raw, y_inline, meta = perc.parse_membrane_frame(query_bytes)
        x_fused = self.ocean.advance_temporal_state(
            z_raw,
            entity_key=meta.get("entity_key"),
            is_definition=(y_inline is not None),
        )
        trace = self.ocean.evaluate(x_fused)
        sink_v = float(trace.open_sink_mass.mean().item())
        cov_v = float(trace.prediction_cov.mean().item())
        discord_v = float(trace.sheaf_discord.mean().item())

        # Compute intrinsic epistemic need from Ocean's own holon state (unverified observational or fringe)
        intrinsic_need = max(sink_v, min(1.0, math_sqrt_safe(discord_v)), min(1.0, 0.18 * cov_v))
        if trace.active_vids and trace.responsibilities:
            top_vid = max(
                (v for v in trace.active_vids if v in trace.responsibilities),
                key=lambda v: float(trace.responsibilities[v].mean().item()),
            )
            top_node = self.ocean.get_node(top_vid)
            top_w = float(trace.responsibilities[top_vid].mean().item())
            if top_node is not None:
                if top_node.epistemic.level == ValidationLevel.OBSERVATIONAL:
                    intrinsic_need = max(intrinsic_need, 0.75)
                if top_node.epistemic.support_count < 6:
                    intrinsic_need = max(intrinsic_need, 0.42)
                if top_w < 0.72:
                    intrinsic_need = max(intrinsic_need, 0.50)

        if intrinsic_need < 0.16:
            return None, x_fused, trace

        # Ensure every candidate port has a first-class PortActionHolonOp inside CausalOcean
        for p_name, p_cost in sorted(port_costs.items()):
            self.ocean.register_or_get_port_holon(p_name, action_cost=p_cost)

        cand_sets = [frozenset({p}) for p in sorted(port_costs.keys())]
        clean_q = meta.get("clean_text", query_bytes.decode("utf-8", errors="replace"))

        def learned_gain_fn(_obl: OpenObligation, _tr: OceanEvalTrace, rset: frozenset[str]) -> float:
            port = next(iter(rset))
            _, port_op = self.ocean.register_or_get_port_holon(port, action_cost=port_costs[port])
            port_potential = port_op.expected_info_gain(x_fused, explore_ucb=explore_ucb)
            return float(intrinsic_need * port_potential)

        prop, _ = self.propose_from_ocean(
            x_fused,
            cand_sets,
            utterance_builder=lambda obl, rec: f"[问:{next(iter(rec))}] {clean_q} (obl={obl.vid}@t{current_tick})".encode(
                "utf-8"
            ),
            cost_fn=lambda rset: float(port_costs[next(iter(rset))]),
            interventional_gain_fn=learned_gain_fn,
            query_tag=f"{query_tag}_{current_tick // 8}",
        )
        return prop, x_fused, trace

    def register_calm_attention(
        self,
        decision_id: str,
        source_vec: torch.Tensor,
        current_tick: int,
    ) -> FireContractNode:
        """Registers calm-flow reading credit in isolated unbounded calm_lane (immune to contact zombies)."""
        pre_trace = self.ocean.evaluate(source_vec)
        contract = FireContractNode(
            action_id=decision_id,
            lane="calm_lane",
            dispatched_recipients=frozenset({"ambient"}),
            created_tick=int(current_tick),
            expire_after_ticks=10_000_000,
            proposal=None,
            settled_recipients=set(),
            pending_recipients={"ambient"},
            frozen_pre_prediction=pre_trace.prediction_mean.detach().clone(),
            source_vec=source_vec.detach().clone(),
            status="IN_FLIGHT",
        )
        self._calm_queue[decision_id] = contract
        self._persist_contract(contract)
        return contract

    def retire_expired_contracts(self, current_tick: int) -> list[str]:
        """Moves stale IN_FLIGHT external requests to EXPIRED_DORMANT and updates PortActionHolon timeouts."""
        retired = []
        for aid, c in self._contracts.items():
            if c.status == "IN_FLIGHT" and (current_tick - c.created_tick) > c.expire_after_ticks:
                c.status = "EXPIRED_DORMANT"
                if not c.timeout_recorded:
                    c.timeout_recorded = True
                    for p_name in sorted(c.pending_recipients):
                        p_cid = CausalId(f"port_action:{p_name}")
                        if p_cid in self.ocean._latest_by_cid:
                            _, p_op = self.ocean.register_or_get_port_holon(p_name)
                            self.ocean.update_port_holon(p_name, p_op.record_timeout(c.source_vec))
                self._persist_contract(c)
                retired.append(aid)
        return retired

    def _decode_span_vectors(
        self,
        span: MembraneSpan,
        contract: FireContractNode | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Resolves `(source_vec, consequence_vec, meta)` either from explicit vectors or raw UTF-8 bytes!"""
        if span.latent_source is not None and span.latent_consequence is not None:
            return span.latent_source, span.latent_consequence, {}
        perc = self.ocean.current_perception()
        src_parsed, out_parsed, meta = perc.parse_membrane_frame(span.payload_bytes)
        if contract is not None and contract.source_vec is not None:
            # Feedback Section Closure (`p ∘ k = id_B`): bind reply directly to the frozen query context!
            src_vec = contract.source_vec.detach().clone()
            if out_parsed is None:
                out_parsed = perc.encode_outcome_bytes(
                    span.payload_bytes
                )
        else:
            src_vec = self.ocean.advance_temporal_state(
                src_parsed,
                entity_key=meta.get("entity_key"),
                is_definition=(out_parsed is not None or meta.get("entity_key") is not None),
            )
        return src_vec, out_parsed, meta

    def settle_membrane_batch(
        self,
        batch: MembraneBatch,
        *,
        revise_on_ambient: bool = False,
        update_policy_on_receipt: bool = False,
    ) -> dict[str, Any]:
        """Per-span demux settlement: handles multi-span batches, partial multi-recipient receipts, and calm credit."""
        settled_contacts: list[dict[str, Any]] = []
        settled_calm: list[str] = []
        rejected_spans: list[dict[str, Any]] = []
        common_support_spans: list[dict[str, Any]] = []
        revision_events: list[dict[str, Any]] = []

        contact_spans = [sp for sp in batch.spans if sp.in_reply_to_action_id is not None]
        ambient_spans = sorted(
            (sp for sp in batch.spans if sp.in_reply_to_action_id is None),
            key=lambda sp: (sp.event_id, sp.span_index),
        )

        # Phase 1: Demux and settle directed action reply spans BEFORE any ambient assimilation
        # so inserting or reordering ambient book spans never perturbs reply common support (0.0 diff).
        for span in contact_spans:
            aid = span.in_reply_to_action_id
            assert aid is not None
            contract = self._contracts.get(aid)
            if contract is None:
                rejected_spans.append({"event_id": span.event_id, "reason": "unknown_action_id"})
                continue
            if span.speaker_port not in contract.dispatched_recipients:
                rejected_spans.append(
                    {
                        "event_id": span.event_id,
                        "action_id": aid,
                        "speaker_port": span.speaker_port,
                        "reason": "speaker_not_in_dispatched_recipients",
                    }
                )
                continue
            dedup_key = (span.event_id, aid, span.speaker_port)
            if dedup_key in self._consumed_keys or span.speaker_port in contract.settled_recipients:
                rejected_spans.append({"event_id": span.event_id, "action_id": aid, "reason": "duplicate"})
                continue
            self._consumed_keys.add(dedup_key)

            # Verify Heaven-7 Feedback Section Closure (`p ∘ k = id_B`)
            projected = contract.project_commitment()
            if projected is not None and contract.commitment is not None:
                assert projected == contract.commitment, "Feedback Section Closure p ∘ k = id_B violated!"
                self.verified_section_closures += 1

            src_vec, out_vec, meta = self._decode_span_vectors(span, contract=contract)
            if src_vec is None or out_vec is None:
                rejected_spans.append({"event_id": span.event_id, "action_id": aid, "reason": "unparseable_utf8_outcome"})
                continue

            # Generic syntactic refusal detection (`meta["is_refusal"]`), zero domain-enum indexing!
            is_domain_refusal = bool(span.latent_consequence is None and meta.get("is_refusal", False))

            pre_pred = contract.frozen_pre_prediction
            if pre_pred is None:
                pre_pred = self.ocean.evaluate(src_vec).prediction_mean

            if is_domain_refusal:
                # Port answered "cannot parse non-arithmetic" -> 0 world truth corruption, negative competence signal!
                pre_mse = float((pre_pred ** 2).mean().item())
                post_mse = pre_mse
                realized_gain = 0.0
                rev_res = {
                    "action": "port_domain_refusal",
                    "updated_vids": [],
                    "spawned_vids": [],
                    "split_events": [],
                }
            else:
                pre_mse = float(((pre_pred - out_vec) ** 2).mean().item())
                ev = EvidenceRecord(
                    evidence_id=f"{span.event_id}#{span.span_index}@{span.speaker_port}",
                    origin=EvidenceOrigin.REAL_MEMBRANE,
                    source_vec=src_vec.detach().clone(),
                    action_vec=(
                        span.action_vec.detach().clone()
                        if span.action_vec is not None
                        else (
                            contract.action_vec.detach().clone()
                            if contract.action_vec is not None
                            else torch.zeros(1, dtype=src_vec.dtype)
                        )
                    ),
                    outcome_vec=out_vec.detach().clone(),
                    interlocutor=span.speaker_port,
                    action_id=aid,
                    event_id=span.event_id,
                    span_index=span.span_index,
                    weight=1.0,
                    timestamp=span.timestamp,
                    is_interventional=True,
                    metadata=meta,
                )
                rev_res = self.ocean.revise_with_evidence(ev)
                revision_events.append(rev_res)
                self.ocean.revise_perception(src_vec, out_vec, weight=0.15)

                post_pred = self.ocean.evaluate(src_vec).prediction_mean
                post_mse = float(((post_pred - out_vec) ** 2).mean().item())
                realized_gain = pre_mse - post_mse

            # Propagate real receipt backward through the typed `Point ; Phrase ; Send` SeqProcess!
            act_cost_now = 0.05 if contract.proposal is None else float(contract.proposal.action_cost)
            net_negentropy = float(realized_gain - 0.1 * act_cost_now)
            if contract.inquiry_process is not None and contract.inquiry_cont is not None:
                fb_rcp = Feedback(
                    origin=EvidenceOrigin.REAL_MEMBRANE,
                    target_value=out_vec.detach().clone(),
                    evidence_id=f"{span.event_id}#{span.span_index}@{span.speaker_port}",
                    interlocutor=span.speaker_port,
                    is_interventional=True,
                    weight=1.0,
                    metabolic_cost=act_cost_now,
                    net_negentropy_gain=net_negentropy,
                    timestamp=span.timestamp,
                )
                contract.inquiry_process, _ = contract.inquiry_process.rev(contract.inquiry_cont, fb_rcp)

            # Update self-learned PortActionHolonOp in CausalOcean from actual causal resolution!
            p_cid = CausalId(f"port_action:{span.speaker_port}")
            if p_cid in self.ocean._latest_by_cid:
                _, p_op = self.ocean.register_or_get_port_holon(span.speaker_port)
                comp_signal = -0.50 if is_domain_refusal else float(1.0 / (1.0 + 4.0 * post_mse))
                self.ocean.update_port_holon(
                    span.speaker_port,
                    p_op.record_receipt(
                        src_vec,
                        out_vec,
                        realized_resolution=comp_signal,
                        is_domain_refusal=is_domain_refusal,
                    ),
                )

            # Monotonic partial -> full receipt state machine
            contract.settled_recipients.add(span.speaker_port)
            contract.pending_recipients.discard(span.speaker_port)
            receipt_info = {
                "event_id": span.event_id,
                "span_index": span.span_index,
                "speaker_port": span.speaker_port,
                "pre_mse": pre_mse,
                "post_mse": post_mse,
                "realized_gain": realized_gain,
                "rev_action": rev_res["action"],
            }
            contract.span_receipts.append(receipt_info)
            contract.status = "SETTLED" if not contract.pending_recipients else "PARTIAL_SETTLED"
            self._persist_contract(contract)

            for vstr in rev_res.get("updated_vids", []) + rev_res.get("spawned_vids", []):
                cid_s, ver_s = vstr.rsplit("@v", 1)
                vid = VersionId(CausalId(cid_s), int(ver_s))
                if self.ocean.has_vid(vid):
                    self.ocean.update_economic(vid, cum_gain=realized_gain, exec_cost=0.05)

            if contract.proposal is not None and not contract.pending_recipients:
                # Resolve linked obligation while preserving resolution provenance
                for vstr in rev_res.get("spawned_vids", []) + rev_res.get("updated_vids", []):
                    cid_s, ver_s = vstr.rsplit("@v", 1)
                    self.ocean.resolve_obligation(
                        contract.proposal.source_obligation_cid,
                        VersionId(CausalId(cid_s), int(ver_s)),
                    )
                if update_policy_on_receipt:
                    px = torch.tensor(
                        [
                            float(contract.proposal.abstain_baseline_forecast.get("sink", 0.5)),
                            float(contract.proposal.expected_voi),
                            float(contract.proposal.action_cost),
                        ],
                        dtype=torch.float32,
                    )
                    py = torch.tensor([realized_gain], dtype=torch.float32)
                    self.ocean.revise_policy(px, py, weight=0.25)
                    # Drive Ocean's Metal MetaRevisionProcess (`ℳ`) with real external net negentropy!
                    if not is_domain_refusal and net_negentropy > 0.0:
                        self.ocean.revise_meta_revision(
                            Feedback(
                                origin=EvidenceOrigin.REAL_MEMBRANE,
                                target_value={"realized_gain": realized_gain, "metabolic_cost": 0.1 * act_cost_now},
                                evidence_id=f"meta:{span.event_id}",
                                interlocutor=span.speaker_port,
                                is_interventional=True,
                                net_negentropy_gain=net_negentropy,
                                timestamp=span.timestamp,
                            )
                        )

            common_support_spans.append(
                {
                    "action_id": aid,
                    "event_id": span.event_id,
                    "span_index": span.span_index,
                    "speaker_port": span.speaker_port,
                    "realized_gain": realized_gain,
                }
            )
            settled_contacts.append({"action_id": aid, **receipt_info, "status": contract.status})

        # Phase 2: Process ambient/book spans deterministically and settle calm_lane credits
        for span in ambient_spans:
            if revise_on_ambient:
                src_vec, out_vec, meta = self._decode_span_vectors(span, contract=None)
                if src_vec is not None and out_vec is not None:
                    ev = EvidenceRecord(
                        evidence_id=f"{span.event_id}#{span.span_index}@ambient",
                        origin=EvidenceOrigin.REAL_MEMBRANE,
                        source_vec=src_vec.detach().clone(),
                        action_vec=(
                            span.action_vec.detach().clone()
                            if span.action_vec is not None
                            else torch.zeros(1, dtype=src_vec.dtype)
                        ),
                        outcome_vec=out_vec.detach().clone(),
                        interlocutor=span.speaker_port,
                        event_id=span.event_id,
                        span_index=span.span_index,
                        weight=1.0,
                        timestamp=span.timestamp,
                        is_interventional=False,
                        metadata=meta,
                    )
                    rev_res = self.ocean.revise_with_evidence(ev)
                    revision_events.append(rev_res)
            elif span.latent_source is None:
                # Even without passive weight revision, advance temporal working state from UTF-8 narrative!
                self._decode_span_vectors(span, contract=None)

            # Settle all pending calm_lane items when a real stream observation arrives
            for did in list(self._calm_queue.keys()):
                c = self._calm_queue.pop(did)
                c.settled_recipients.add("ambient")
                c.pending_recipients.clear()
                c.status = "SETTLED"
                self._persist_contract(c)
                settled_calm.append(did)

        return {
            "batch_id": batch.batch_id,
            "settled_contacts": settled_contacts,
            "settled_calm": settled_calm,
            "rejected_spans": rejected_spans,
            "common_support_spans": common_support_spans,
            "revision_events": revision_events,
        }


def math_sqrt_safe(val: float) -> float:
    return (max(0.0, val)) ** 0.5
