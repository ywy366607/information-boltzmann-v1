"""G0 read-only, membrane-provenance-checked shadow admission gate.

Preserves the exact V13 `body_port` contract (`Frame`, `Offer`, `Proposal`,
`Ticket`, `bind`, `admit`, `ObservedReceipt`, `settle_shadow`) while keeping all
shadow state strictly outside `vars(engine)` (via a WeakKeyDictionary) so
checkpoint serialization, RNG state, optimizer moments, world cursors, and
pending actual actions (e.g. `action:1192`) remain bit-identical.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal
from weakref import WeakKeyDictionary

Kind = Literal["read", "ask", "answer", "defer"]


@dataclass(frozen=True)
class Offer:
    key: str
    kind: Kind
    estimated_cost: int
    capability: str


@dataclass(frozen=True)
class Frame:
    session: str
    version: int
    budget: int
    offers: tuple[Offer, ...]
    factual_receipts: tuple[str, ...]
    shadow_only: bool = True


@dataclass(frozen=True)
class Proposal:
    session: str
    version: int
    offer: Offer


@dataclass(frozen=True)
class Ticket:
    session: str
    version: int
    offer_key: str
    receipt: str
    lane: str


@dataclass(frozen=True)
class ObservedReceipt:
    session: str
    ticket_version: int
    offer_key: str
    receipt: str
    nonce: str
    actual: bool


def bind(frame: Frame, policy_key: str) -> Proposal | None:
    admissible = [o for o in frame.offers if o.key == policy_key]
    if len(admissible) != 1:
        return None
    return Proposal(frame.session, frame.version, admissible[0])


def admit(f: Frame, p: Proposal | None) -> tuple[str, Ticket | None]:
    if not f.shadow_only:
        return "defer:live-mode-not-implemented", None
    if p is None:
        return "defer:no-proposal", None
    if (p.session, p.version) != (f.session, f.version):
        return "defer:stale", None
    bound = bind(f, p.offer.key)
    if bound is None or bound != p:
        return "defer:scope", None
    offer = p.offer
    if offer.estimated_cost < 0 or offer.estimated_cost > f.budget:
        return "defer:budget", None
    if offer.kind == "defer":
        return "defer:policy", None
    if offer.kind == "read":
        lane = "shadow-read-candidate"
    elif offer.kind == "ask":
        lane = "shadow-question-draft"
    elif offer.kind == "answer":
        if offer.capability not in f.factual_receipts:
            return "defer:no-fact", None
        lane = "shadow-answer-draft"
    else:
        return "defer:kind", None
    return lane, Ticket(f.session, f.version, offer.key, offer.capability, lane)


def settle_shadow(ticket: Ticket, receipt: ObservedReceipt, seen: frozenset[str]) -> frozenset[str]:
    """Accept an externally marked *actual* matched receipt once; zero body learning."""
    if (
        not receipt.actual
        or not receipt.nonce
        or receipt.nonce in seen
        or (receipt.session, receipt.ticket_version, receipt.offer_key, receipt.receipt)
        != (ticket.session, ticket.version, ticket.offer_key, ticket.receipt)
    ):
        return seen
    return seen | {receipt.nonce}


class LifecoreShadowGate:
    """Detached diagnostic observer stored out-of-band from engine/checkpoint state."""

    def __init__(self, *, default_budget: int = 8):
        self.default_budget = int(default_budget)
        self.shadow_log: list[dict[str, Any]] = []
        self.rejected_proposals: list[dict[str, Any]] = []
        self.rejected_receipts: list[dict[str, Any]] = []
        self.settled_receipts: list[dict[str, Any]] = []
        self.pinned_pending_actions: dict[str, dict[str, Any]] = {}
        self.open_tickets: dict[str, Ticket] = {}
        self.seen_nonces: frozenset[str] = frozenset()
        self.factual_receipts: set[str] = set()

    def _snapshot_pending_actions(self, engine) -> None:
        ledger = getattr(engine, "event_horizon_ledger", None)
        if not isinstance(ledger, dict):
            return
        pending = ledger.get("pending")
        if not isinstance(pending, dict):
            return
        for action_id, entry in pending.items():
            if not isinstance(entry, dict):
                continue
            aid = str(action_id)
            if aid not in self.pinned_pending_actions:
                rec_tuple = tuple(str(r) for r in entry.get("recipients", ()))
                ver = int(entry.get("version", 1))
                self.pinned_pending_actions[aid] = dict(
                    action_id=aid,
                    concern_id=str(entry.get("concern_id") or ""),
                    recipients=rec_tuple,
                    body_sequence=int(entry.get("body_sequence", 0)),
                    issued_ext_bytes=int(entry.get("issued_ext_bytes", 0)),
                    pinned=True,
                )
                ticket_key = aid if aid.startswith("action:") else f"action:{aid}"
                if ticket_key not in self.open_tickets:
                    rec_cap = f"{rec_tuple[0]}/v{ver}" if rec_tuple else f"pending/v{ver}"
                    self.open_tickets[ticket_key] = Ticket(
                        session=ticket_key,
                        version=ver,
                        offer_key=ticket_key,
                        receipt=rec_cap,
                        lane="shadow-preexisting-pending",
                    )

    def _selection_session(self, engine) -> tuple[str, int]:
        sel = getattr(engine, "_joint_selection", None)
        rel_id = int(sel.get("relation_identity", 0)) if isinstance(sel, dict) else 0
        rel_ver = int(sel.get("relation_version", 1)) if isinstance(sel, dict) else 1
        return f"rel:{rel_id}", rel_ver

    def record_post_selection(self, engine) -> dict[str, Any]:
        """Strictly read-only observation AFTER _select_contact_draft completes."""
        self._snapshot_pending_actions(engine)
        sel = getattr(engine, "_joint_selection", None)
        out_dec = getattr(engine, "_event_output_decision", None)
        if not isinstance(sel, dict) or not isinstance(out_dec, dict):
            return {"status": "skipped:no-selection"}

        selected_idx = int(sel.get("selected", -1))
        drafts = list(out_dec.get("conditioned_drafts", {}).get("candidates", ()))
        intended = tuple(str(r) for r in out_dec.get("intended_recipients", ()))
        session, version = self._selection_session(engine)
        # Never confuse candidate slate count with membrane byte budget: use explicit byte_budget or default
        budget = max(1, int(sel.get("byte_budget") or out_dec.get("byte_budget") or self.default_budget))

        offers: list[Offer] = []
        for idx, cand in enumerate(drafts):
            obj = str(cand.get("object") or "open")
            words_hex = str(cand.get("words") or "")
            kind: Kind = "read" if obj.startswith("book") or obj.startswith("tool:") else "ask"
            cap = f"{obj}/v{version}"
            cost = max(1, len(words_hex) // 16)
            offers.append(Offer(key=f"cand:{idx}:{obj}", kind=kind, estimated_cost=min(budget, cost), capability=cap))

        if not offers:
            offers.append(Offer(key="defer", kind="defer", estimated_cost=0, capability="defer"))

        frame = Frame(
            session=session,
            version=version,
            budget=budget,
            offers=tuple(offers),
            factual_receipts=tuple(sorted(self.factual_receipts)),
            shadow_only=True,
        )
        chosen_key = (
            offers[selected_idx].key
            if 0 <= selected_idx < len(offers)
            else offers[0].key
        )
        proposal = bind(frame, chosen_key)
        lane, ticket = admit(frame, proposal)
        entry = {
            "session": session,
            "version": version,
            "selected": selected_idx,
            "chosen_key": chosen_key,
            "intended_recipients": intended,
            "lane": lane,
            "budget": budget,
            "admitted": ticket is not None,
        }
        if ticket is not None:
            self.open_tickets[chosen_key] = ticket
            self.shadow_log.append(entry)
        else:
            self.rejected_proposals.append(entry)
        return entry

    def verify_and_settle_receipt(
        self,
        ticket: Ticket,
        *,
        event_id: str,
        action_id: str,
        responder: str,
        intended_recipients: tuple[str, ...],
        first_exposure_consumed: bool,
        issued_version: int,
        payload_nonempty: bool,
        internal_committed: bool = True,
        membrane_backed: bool = True,
    ) -> dict[str, Any]:
        """Strict membrane-provenance check before calling V13 `settle_shadow`."""
        reason: str | None = None
        if not membrane_backed or not event_id or not action_id:
            reason = "reject:no-membrane-provenance"
        elif not payload_nonempty or not first_exposure_consumed:
            reason = "reject:unconsumed-or-empty"
        elif responder not in intended_recipients:
            reason = "reject:wrong-responder"
        elif int(issued_version) != int(ticket.version):
            reason = "reject:stale-version"

        nonce = f"{action_id}|{event_id}|{responder}"
        if nonce in self.seen_nonces:
            reason = reason or "reject:duplicate-nonce"

        if reason is not None:
            rec_rej = {
                "reason": reason,
                "event_id": event_id,
                "action_id": action_id,
                "responder": responder,
                "nonce": nonce,
                "internal_committed": bool(internal_committed),
            }
            self.rejected_receipts.append(rec_rej)
            return {"accepted": False, **rec_rej}

        receipt = ObservedReceipt(
            session=ticket.session,
            ticket_version=ticket.version,
            offer_key=ticket.offer_key,
            receipt=ticket.receipt,
            nonce=nonce,
            actual=True,
        )
        updated = settle_shadow(ticket, receipt, self.seen_nonces)
        accepted = updated is not self.seen_nonces and len(updated) > len(self.seen_nonces)
        if not accepted:
            rec_rej = {
                "reason": "reject:settle-mismatch",
                "event_id": event_id,
                "action_id": action_id,
                "responder": responder,
                "nonce": nonce,
            }
            self.rejected_receipts.append(rec_rej)
            return {"accepted": False, **rec_rej}

        self.seen_nonces = updated
        fact_cap = f"{responder}/event:{event_id}"
        self.factual_receipts.add(fact_cap)
        settled = {
            "accepted": True,
            "event_id": event_id,
            "action_id": action_id,
            "responder": responder,
            "nonce": nonce,
            "fact_cap": fact_cap,
        }
        self.settled_receipts.append(settled)
        return settled

    def record_post_receive(
        self,
        engine,
        *,
        shared_targets=(),
        membrane_batch=None,
        pending_list=(),
    ) -> list[dict[str, Any]]:
        """Read-only observation after real membrane receive; verifies provenance chain."""
        self._snapshot_pending_actions(engine)
        if not shared_targets and membrane_batch is None:
            return []

        pending_by_aid = {
            str(p.get("action_id")): p for p in pending_list if isinstance(p, dict) and p.get("action_id")
        }
        first_spans = {}
        if membrane_batch is not None:
            for span in getattr(membrane_batch, "spans", ()):
                if getattr(span, "exposure_kind", None) == "first_exposure":
                    first_spans[str(span.event_id)] = span

        results: list[dict[str, Any]] = []
        for item in shared_targets or ():
            # shared_contact.completed yields (key, issued, responder, payload_bytes)
            key, issued, responder, payload_bytes = item
            event_id, action_id = str(key[0]), str(key[1])
            pend = pending_by_aid.get(action_id) or {}
            recipients = tuple(str(r) for r in issued.get("recipients", ()))
            span = first_spans.get(event_id)
            consumed_ok = span is not None or bool(payload_bytes)
            ticket_key = action_id if action_id.startswith("action:") else f"action:{action_id}"
            ticket = self.open_tickets.get(ticket_key) or self.open_tickets.get(action_id)
            if ticket is None:
                rej = {
                    "reason": "reject:unregistered-ticket",
                    "event_id": event_id,
                    "action_id": action_id,
                    "responder": str(responder),
                    "nonce": f"{action_id}|{event_id}|{responder}",
                    "internal_committed": True,
                }
                self.rejected_receipts.append(rej)
                results.append({"accepted": False, **rej})
                continue
            results.append(
                self.verify_and_settle_receipt(
                    ticket,
                    event_id=event_id,
                    action_id=action_id,
                    responder=str(responder),
                    intended_recipients=recipients,
                    first_exposure_consumed=consumed_ok,
                    issued_version=int(key[3]) if len(key) > 3 else int(pend.get("version", 1)),
                    payload_nonempty=bool(payload_bytes),
                    membrane_backed=bool(event_id and action_id),
                )
            )
        return results


_SHADOW_GATES: WeakKeyDictionary[object, LifecoreShadowGate] = WeakKeyDictionary()
_NON_WEAKREF_GATES: dict[int, LifecoreShadowGate] = {}


def attach_shadow_gate(engine: object, gate: LifecoreShadowGate | None = None) -> LifecoreShadowGate:
    if gate is None:
        gate = LifecoreShadowGate()
    try:
        _SHADOW_GATES[engine] = gate
    except TypeError:
        _NON_WEAKREF_GATES[id(engine)] = gate
    return gate


def detach_shadow_gate(engine: object) -> None:
    try:
        _SHADOW_GATES.pop(engine, None)
    except TypeError:
        pass
    _NON_WEAKREF_GATES.pop(id(engine), None)


def get_shadow_gate(engine: object) -> LifecoreShadowGate | None:
    try:
        gate = _SHADOW_GATES.get(engine)
        if gate is not None:
            return gate
    except TypeError:
        pass
    return _NON_WEAKREF_GATES.get(id(engine))
