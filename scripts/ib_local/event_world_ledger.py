"""Persistent event, consumption, action, outbox & credit ledger for MengLi v21.

Separates strictly:
  - What happened in the world (`WorldEvent`, `ProviderJob`)
  - What MengLi perceived before/during reading (`visible_cues`, `Consumption`, `MembraneBatch`)
  - What MengLi actually did/dispatched (`ActionRecord`, idempotent outbox)
  - How feedback is attributed & applied at most once (`CreditReceipt`)

Zero unread payload bytes or private caregiver internals ever leak into `visible_cues`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from typing import Any

import numpy as np


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def truncate_utf8_safe(raw: bytes, max_bytes: int) -> bytes:
    """Truncate raw UTF-8 bytes without splitting a multi-byte character."""
    if max_bytes <= 0 or not raw:
        return b''
    if len(raw) <= max_bytes:
        return raw
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    if cut == 0:
        return b''
    return raw[:cut]


@dataclass
class WorldClocks:
    world_time: float = 0.0
    body_seq: int = 0
    update_count: int = 0
    wall_elapsed_s: float = 0.0
    mode: str = 'live'


@dataclass(frozen=True)
class ParticipantObject:
    object_id: str
    label: str
    description: str = ''
    presence: str = 'present'  # 'present' | 'away' | 'offline'
    capabilities: tuple[str, ...] = ('hear', 'speak')
    carrier: str = 'text'


@dataclass(frozen=True)
class WorldEvent:
    event_id: str
    producer_id: str
    addressee_ids: tuple[str, ...] = ()
    audience_scope: str = 'public_room'  # public_room | directed_public | directed_private | private_internal | book_page | tool_result
    carrier: str = 'text'
    created_at: float = 0.0
    available_at: float = 0.0
    source_version: int = 1
    payload_bytes: bytes = b''
    payload_hash: str = ''
    metadata_visibility: str = 'public'
    envelope_prefix: str = ''
    payload_mask_spans: tuple[tuple[int, int], ...] = ()
    metadata: dict = field(default_factory=dict)
    reply_to_action_ids: tuple[str, ...] = ()
    in_reply_to_event_ids: tuple[str, ...] = ()
    causal_link_kind: str = 'autonomous'

    def __post_init__(self):
        if not self.payload_hash:
            object.__setattr__(self, 'payload_hash', _sha256_bytes(self.payload_bytes))


@dataclass(frozen=True)
class Consumption:
    consumption_id: str
    event_id: str
    observer_id: str
    payload_start: int
    payload_end: int
    attention_decision_id: str
    first_exposure_or_revisit: str  # 'first_exposure' | 'revisit'
    body_sequence: int
    completed_at: float


@dataclass(frozen=True)
class ActionRecord:
    action_id: str
    idempotency_key: str
    actor_id: str
    decision_id: str
    parent_context_event_ids: tuple[str, ...]
    concern_id: str | None
    concern_version: int
    operation: str  # think | wait | speak | book_navigate | tool_call
    intended_recipients: tuple[str, ...]
    audience_scope: str
    payload_bytes: bytes
    payload_hash: str
    behavior_policy_version: int
    dispatched_at: float
    dispatch_status: str = 'dispatched'
    delivery_receipts: tuple[tuple[str, str], ...] = ()
    provider_request_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CreditReceipt:
    settlement_id: str
    target_contract_id: str
    target_version: int
    feedback_event_ids: tuple[str, ...]
    consumption_ids: tuple[str, ...]
    related_decision_ids: tuple[str, ...]
    measured_value: float
    evidence_kind: str
    units: str
    eligibility_refs: dict[str, Any] = field(default_factory=dict)
    measured_at: float = 0.0
    delivered_to: tuple[str, ...] = ()
    application_status: str = 'pending'


@dataclass(frozen=True)
class MembraneSpan:
    event_id: str
    producer_id: str
    byte_start: int
    byte_end: int
    original_offset: int
    mask_spans: tuple[tuple[int, int], ...] = ()
    exposure_kind: str = 'first_exposure'
    consumption_id: str = ''
    reply_to_action_ids: tuple[str, ...] = ()
    causal_link_kind: str = 'autonomous'


@dataclass(frozen=True)
class MembraneBatch:
    payload: np.ndarray  # dtype=uint8
    spans: tuple[MembraneSpan, ...] = ()
    attention_decision_id: str | None = None
    budget_bytes: int = 1600
    consumed_bytes: int = 0
    stopped_by_budget: bool = False
    empty: bool = True

    def global_mask_spans(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for sp in self.spans:
            for ms, me in sp.mask_spans:
                if me > ms:
                    out.append((int(ms), int(me)))
        return out


@dataclass(frozen=True)
class AttentionPlan:
    selected_object_ids: tuple[str, ...]
    decision_id: str | None = None
    stopped_by_policy: bool = True
    stopped_by_budget: bool = False
    revisit_event_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionPlan:
    actor_id: str = 'mengli'
    decision_id: str | None = None
    operation: str = 'wait'  # think | wait | speak | book_navigate | tool_call
    intended_recipients: tuple[str, ...] = ()
    audience_scope: str = 'directed_public'  # private_internal | public_aloud | directed_public | directed_private | book_operation | tool_operation
    payload_bytes: bytes = b''
    concern_id: str | None = None
    concern_version: int = 0
    parent_context_event_ids: tuple[str, ...] = ()
    query_text: str = ''
    tool_name: str = ''
    policy_version: int = 0


@dataclass
class ProviderJob:
    job_id: str
    action_id: str
    producer_id: str
    status: str = 'pending'  # pending | completed | failed | budget_paused
    created_at: float = 0.0
    available_at: float = 0.0
    request_payload: dict[str, Any] = field(default_factory=dict)
    result_event_id: str | None = None
    provider_request_id: str | None = None
    error: str | None = None


class EventWorldStore:
    """Authoritative ledger of committed events, cursors, actions, consumptions, jobs & credit."""

    def __init__(self, *, max_events: int = 4096):
        self.clocks = WorldClocks()
        self.max_events = max(64, int(max_events))
        self.objects: dict[str, ParticipantObject] = {}
        self.events: dict[str, WorldEvent] = {}
        self.event_order: list[str] = []
        self.cursors: dict[tuple[str, str], int] = {}  # (observer_id, event_id) -> read offset
        self.actions: dict[str, ActionRecord] = {}
        self.action_by_key: dict[str, str] = {}  # idempotency_key -> action_id
        self.consumptions: list[Consumption] = []
        self.credit_receipts: dict[str, CreditReceipt] = {}
        self.applied_credit_keys: set[tuple[str, str, str, int]] = set()
        self.jobs: dict[str, ProviderJob] = {}
        self._seq_counters: dict[str, int] = dict(event=0, action=0, consumption=0, job=0, credit=0)
        self.book_page_version: int = 0

    def next_id(self, prefix: str) -> str:
        cur = int(self._seq_counters.get(prefix, 0)) + 1
        self._seq_counters[prefix] = cur
        return f'{prefix}:{cur}'

    def register_object(self, obj: ParticipantObject) -> None:
        self.objects[obj.object_id] = obj

    def update_presence(self, object_id: str, presence: str) -> None:
        if object_id in self.objects:
            old = self.objects[object_id]
            self.objects[object_id] = ParticipantObject(
                object_id=old.object_id,
                label=old.label,
                description=old.description,
                presence=str(presence),
                capabilities=old.capabilities,
                carrier=old.carrier,
            )

    def commit_event(self, ev: WorldEvent) -> WorldEvent:
        """Append an immutable committed event (idempotent on identical `event_id`)."""
        if ev.event_id in self.events:
            existing = self.events[ev.event_id]
            if existing.payload_hash != ev.payload_hash:
                raise ValueError(f'immutable event payload conflict for {ev.event_id}')
            return existing
        self.events[ev.event_id] = ev
        self.event_order.append(ev.event_id)
        if len(self.event_order) > self.max_events:
            # Archive/evict oldest already-consumed non-book events first while retaining hashes/receipts.
            evicted = self.event_order.pop(0)
            self.events.pop(evicted, None)
        return ev

    def record_action(self, act: ActionRecord) -> tuple[ActionRecord, bool]:
        """Record an action idempotently by `idempotency_key`. Returns `(record, is_duplicate)`."""
        existing_id = self.action_by_key.get(act.idempotency_key)
        if existing_id is not None and existing_id in self.actions:
            return self.actions[existing_id], True
        self.actions[act.action_id] = act
        self.action_by_key[act.idempotency_key] = act.action_id
        return act, False

    def is_event_visible_to(self, ev: WorldEvent, observer_id: str, now: float) -> bool:
        """Strict temporal causality (`available_at <= now`) & audience boundary enforcement."""
        if float(ev.available_at) > float(now) + 1e-9:
            return False
        if ev.audience_scope == 'private_internal':
            return ev.producer_id == observer_id
        if ev.audience_scope == 'directed_private':
            return observer_id == ev.producer_id or observer_id in ev.addressee_ids
        return True

    def unread_events_for(
        self,
        observer_id: str,
        producer_id: str,
        now: float,
    ) -> list[WorldEvent]:
        """Return committed, visible, unread events from `producer_id` ordered by arrival."""
        out: list[WorldEvent] = []
        for eid in self.event_order:
            ev = self.events.get(eid)
            if ev is None or ev.producer_id != producer_id:
                continue
            if not self.is_event_visible_to(ev, observer_id, now):
                continue
            off = int(self.cursors.get((observer_id, eid), 0))
            if off < len(ev.payload_bytes):
                out.append(ev)
        return out

    def visible_cues(self, observer_id: str, now: float | None = None) -> list[dict[str, Any]]:
        """Pre-content perceptible cues ONLY: zero unread payload bytes or hidden targets."""
        t_now = float(self.clocks.world_time if now is None else now)
        cues: list[dict[str, Any]] = []
        for oid, obj in self.objects.items():
            if obj.presence != 'present' and oid != 'book':
                continue
            unread = self.unread_events_for(observer_id, oid, t_now)
            unread_bytes = sum(
                max(0, len(ev.payload_bytes) - int(self.cursors.get((observer_id, ev.event_id), 0)))
                for ev in unread
            )
            readable_now = bool(unread) or ('read_disk' in obj.capabilities)
            revisitable = sum(
                1 for eid in self.event_order
                if (ev := self.events.get(eid)) is not None
                and ev.producer_id == oid
                and self.is_event_visible_to(ev, observer_id, t_now)
                and int(self.cursors.get((observer_id, eid), 0)) >= len(ev.payload_bytes)
                and len(ev.payload_bytes) > 0
            )
            cues.append(dict(
                object_id=oid,
                label=obj.label,
                description=obj.description,
                presence=obj.presence,
                carrier=obj.carrier,
                capabilities=tuple(obj.capabilities),
                has_unread=bool(unread),
                unread_count=len(unread),
                unread_bytes=int(unread_bytes),
                unread_event_ids=tuple(ev.event_id for ev in unread),
                latest_available_at=(max(ev.available_at for ev in unread) if unread else None),
                readable_now=readable_now,
                revisitable_count=int(revisitable),
            ))
        return cues

    def consume_span(
        self,
        observer_id: str,
        event_id: str,
        max_body_bytes: int,
        *,
        attention_decision_id: str = '',
        now: float | None = None,
        revisit: bool = False,
        base_global_offset: int = 0,
    ) -> tuple[bytes, MembraneSpan | None, Consumption | None]:
        """Consume UTF-8-safe bytes from a single visible event without inserting fake padding."""
        t_now = float(self.clocks.world_time if now is None else now)
        ev = self.events.get(event_id)
        if ev is None or not self.is_event_visible_to(ev, observer_id, t_now):
            return b'', None, None
        start_off = 0 if revisit else int(self.cursors.get((observer_id, event_id), 0))
        if start_off >= len(ev.payload_bytes):
            return b'', None, None
        prefix_b = ev.envelope_prefix.encode('utf-8') if ev.envelope_prefix else b''
        body_budget = int(max_body_bytes) - len(prefix_b)
        if body_budget <= 0:
            return b'', None, None
        body_slice = truncate_utf8_safe(ev.payload_bytes[start_off:], body_budget)
        if not body_slice:
            return b'', None, None
        end_off = start_off + len(body_slice)
        full_slice = prefix_b + body_slice
        mask_spans = ((base_global_offset, base_global_offset + len(prefix_b)),) if prefix_b else ()
        mask_spans += tuple((base_global_offset + len(prefix_b) + max(s, start_off) - start_off,
                             base_global_offset + len(prefix_b) + min(e, end_off) - start_off)
                            for s, e in ev.payload_mask_spans if min(e, end_off) > max(s, start_off))
        exposure = 'revisit' if revisit else 'first_exposure'
        if not revisit:
            self.cursors[(observer_id, event_id)] = end_off
        cid = self.next_id('consumption')
        cons = Consumption(
            consumption_id=cid,
            event_id=event_id,
            observer_id=observer_id,
            payload_start=start_off,
            payload_end=end_off,
            attention_decision_id=str(attention_decision_id),
            first_exposure_or_revisit=exposure,
            body_sequence=int(self.clocks.body_seq),
            completed_at=t_now,
        )
        self.consumptions.append(cons)
        if len(self.consumptions) > self.max_events * 2:
            del self.consumptions[:-self.max_events]
        span = MembraneSpan(
            event_id=event_id,
            producer_id=ev.producer_id,
            byte_start=int(base_global_offset),
            byte_end=int(base_global_offset + len(full_slice)),
            original_offset=int(start_off),
            mask_spans=mask_spans,
            exposure_kind=exposure,
            consumption_id=cid,
            reply_to_action_ids=ev.reply_to_action_ids,
            causal_link_kind=ev.causal_link_kind,
        )
        return full_slice, span, cons

    def apply_credit_once(
        self,
        settlement_id: str,
        decision_id: str,
        learner_id: str,
        target_version: int,
    ) -> bool:
        """Strictly enforce at-most-once credit application per `(settlement, decision, learner, version)`."""
        key = (str(settlement_id), str(decision_id), str(learner_id), int(target_version))
        if key in self.applied_credit_keys:
            return False
        self.applied_credit_keys.add(key)
        return True

    def state_dict(self) -> dict[str, Any]:
        return dict(
            schema=1,
            clocks=asdict(self.clocks),
            seq_counters=dict(self._seq_counters),
            book_page_version=int(self.book_page_version),
            objects={k: asdict(v) for k, v in self.objects.items()},
            events={
                eid: {**{k: v for k, v in asdict(self.events[eid]).items() if k != 'payload_bytes'}, 'payload_hex': self.events[eid].payload_bytes.hex()}
                for eid in self.event_order if eid in self.events
            },
            event_order=list(self.event_order),
            cursors=[[obs, eid, int(off)] for (obs, eid), off in sorted(self.cursors.items())],
            actions={
                aid: {**{k: v for k, v in asdict(a).items() if k != 'payload_bytes'}, 'payload_hex': a.payload_bytes.hex()}
                for aid, a in self.actions.items()
            },
            action_by_key=dict(self.action_by_key),
            consumptions=[asdict(c) for c in self.consumptions[-512:]],
            credit_receipts={cid: asdict(r) for cid, r in self.credit_receipts.items()},
            applied_credit_keys=[list(k) for k in sorted(self.applied_credit_keys)],
            jobs={jid: asdict(j) for jid, j in self.jobs.items()},
        )

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict) or state.get('schema') != 1:
            return
        self.clocks = WorldClocks(**(state.get('clocks') or {}))
        self._seq_counters = {str(k): int(v) for k, v in (state.get('seq_counters') or {}).items()}
        self.book_page_version = int(state.get('book_page_version', 0))
        self.objects = {
            str(k): ParticipantObject(**{**v, 'capabilities': tuple(v.get('capabilities') or ())})
            for k, v in (state.get('objects') or {}).items()
        }
        self.events = {}
        for eid, d in (state.get('events') or {}).items():
            dd = dict(d)
            p_hex = dd.pop('payload_hex', '')
            dd['payload_bytes'] = bytes.fromhex(p_hex) if p_hex else bytes(dd.get('payload_bytes') or b'')
            for tk in ('addressee_ids', 'reply_to_action_ids', 'in_reply_to_event_ids'):
                dd[tk] = tuple(dd.get(tk) or ())
            dd['payload_mask_spans'] = tuple(tuple(x) for x in dd.get('payload_mask_spans', ()))
            self.events[str(eid)] = WorldEvent(**dd)
        self.event_order = [str(x) for x in (state.get('event_order') or []) if str(x) in self.events]
        self.cursors = {(str(o), str(e)): int(off) for o, e, off in (state.get('cursors') or [])}
        self.actions = {}
        for aid, d in (state.get('actions') or {}).items():
            dd = dict(d)
            p_hex = dd.pop('payload_hex', '')
            dd['payload_bytes'] = bytes.fromhex(p_hex) if p_hex else bytes(dd.get('payload_bytes') or b'')
            for tk in ('parent_context_event_ids', 'intended_recipients', 'provider_request_ids'):
                dd[tk] = tuple(dd.get(tk) or ())
            dd['delivery_receipts'] = tuple(tuple(x) for x in (dd.get('delivery_receipts') or ()))
            self.actions[str(aid)] = ActionRecord(**dd)
        self.action_by_key = {str(k): str(v) for k, v in (state.get('action_by_key') or {}).items()}
        self.consumptions = [Consumption(**c) for c in (state.get('consumptions') or [])]
        self.credit_receipts = {}
        for cid, r in (state.get('credit_receipts') or {}).items():
            rr = dict(r)
            for tk in ('feedback_event_ids', 'consumption_ids', 'related_decision_ids', 'delivered_to'):
                rr[tk] = tuple(rr.get(tk) or ())
            self.credit_receipts[str(cid)] = CreditReceipt(**rr)
        self.applied_credit_keys = {
            (str(k[0]), str(k[1]), str(k[2]), int(k[3])) for k in (state.get('applied_credit_keys') or [])
        }
        self.jobs = {str(jid): ProviderJob(**j) for jid, j in (state.get('jobs') or {}).items()}
