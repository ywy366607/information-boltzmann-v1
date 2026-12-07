"""CausalFire: recipient-dependent proposal, async multi-span membrane, and deadlock-free settlement."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Callable

import torch

from mengli_kanli.ocean_store import CausalOcean
from mengli_kanli.schema import (
    CausalId,
    EvidenceOrigin,
    EvidenceRecord,
    ExogenousContextSig,
    OceanEvalTrace,
    OpenObligation,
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


@dataclass
class FireContractNode:
    """Async in-flight contract persisted in isolated CausalOcean lanes (no fixed eviction cap)."""

    action_id: str
    lane: str  # "calm_lane" | "contact_lane"
    dispatched_recipients: frozenset[str]
    created_tick: int
    expire_after_ticks: int = 40
    proposal: DependentFireProposal | None = None
    settled_recipients: set[str] = field(default_factory=set)
    pending_recipients: set[str] = field(default_factory=set)
    frozen_pre_prediction: torch.Tensor | None = None
    source_vec: torch.Tensor | None = None
    action_vec: torch.Tensor | None = None
    status: str = "IN_FLIGHT"
    span_receipts: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class MembraneSpan:
    """Single incoming UTF-8 span inside a possibly multi-span heterogeneous MembraneBatch."""

    event_id: str
    span_index: int
    speaker_port: str
    in_reply_to_action_id: str | None
    payload_bytes: bytes
    latent_source: torch.Tensor
    latent_consequence: torch.Tensor
    timestamp: int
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
        contract = FireContractNode(
            action_id=aid,
            lane="contact_lane",
            dispatched_recipients=frozenset(actual_recipients),
            created_tick=int(current_tick),
            expire_after_ticks=self.expire_after_ticks,
            proposal=proposal,
            settled_recipients=set(),
            pending_recipients=set(actual_recipients),
            frozen_pre_prediction=pre_trace.prediction_mean.detach().clone(),
            source_vec=source_vec.detach().clone(),
            action_vec=None if action_vec is None else action_vec.detach().clone(),
            status="IN_FLIGHT",
        )
        self._contracts[aid] = contract
        self._persist_contract(contract)
        return contract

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
        """Moves stale IN_FLIGHT external requests to EXPIRED_DORMANT without deleting or starving calm_lane."""
        retired = []
        for aid, c in self._contracts.items():
            if c.status == "IN_FLIGHT" and (current_tick - c.created_tick) > c.expire_after_ticks:
                c.status = "EXPIRED_DORMANT"
                self._persist_contract(c)
                retired.append(aid)
        return retired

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

            # Frozen pre-assimilation common support measurement isolated strictly to this span
            pre_pred = contract.frozen_pre_prediction
            if pre_pred is None:
                pre_pred = self.ocean.evaluate(span.latent_source).prediction_mean
            pre_mse = float(((pre_pred - span.latent_consequence) ** 2).mean().item())

            ev = EvidenceRecord(
                evidence_id=f"{span.event_id}#{span.span_index}@{span.speaker_port}",
                origin=EvidenceOrigin.REAL_MEMBRANE,
                source_vec=span.latent_source.detach().clone(),
                action_vec=(
                    span.action_vec.detach().clone()
                    if span.action_vec is not None
                    else (
                        contract.action_vec.detach().clone()
                        if contract.action_vec is not None
                        else torch.zeros(1, dtype=span.latent_source.dtype)
                    )
                ),
                outcome_vec=span.latent_consequence.detach().clone(),
                interlocutor=span.speaker_port,
                action_id=aid,
                event_id=span.event_id,
                span_index=span.span_index,
                weight=1.0,
                timestamp=span.timestamp,
                is_interventional=True,
            )
            rev_res = self.ocean.revise_with_evidence(ev)
            revision_events.append(rev_res)

            post_pred = self.ocean.evaluate(span.latent_source).prediction_mean
            post_mse = float(((post_pred - span.latent_consequence) ** 2).mean().item())
            realized_gain = pre_mse - post_mse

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
                ev = EvidenceRecord(
                    evidence_id=f"{span.event_id}#{span.span_index}@ambient",
                    origin=EvidenceOrigin.REAL_MEMBRANE,
                    source_vec=span.latent_source.detach().clone(),
                    action_vec=(
                        span.action_vec.detach().clone()
                        if span.action_vec is not None
                        else torch.zeros(1, dtype=span.latent_source.dtype)
                    ),
                    outcome_vec=span.latent_consequence.detach().clone(),
                    interlocutor=span.speaker_port,
                    event_id=span.event_id,
                    span_index=span.span_index,
                    weight=1.0,
                    timestamp=span.timestamp,
                    is_interventional=False,
                )
                rev_res = self.ocean.revise_with_evidence(ev)
                revision_events.append(rev_res)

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
