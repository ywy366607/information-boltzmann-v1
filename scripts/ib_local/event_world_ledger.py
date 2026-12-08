"""Persistent event, consumption, action, outbox & credit ledger for MengLi v21.

Separates strictly:
  - What happened in the world (`WorldEvent`, `ProviderJob`)
  - What MengLi perceived before/during reading (`visible_cues`, `Consumption`, `MembraneBatch`)
  - What MengLi actually did/dispatched (`ActionRecord`, idempotent outbox)
  - How feedback is attributed & applied at most once (`CreditReceipt`)

Zero unread payload bytes or private caregiver internals ever leak into `visible_cues`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
from typing import Any

import numpy as np

from scripts.ib_local.world_source import truncate_utf8_safe


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
class EventReference:
    """An explicit outgoing quote/point, distinct from causal ancestry.

    The bytes are frozen when issued. Only a previously consumed interval may
    be selected; eviction of the original event cannot change a sent message.
    """
    event_id: str
    payload_start: int
    payload_end: int
    payload_hex: str
    request_action_id: str | None = None
    request_hex: str = ''

    def content_bytes(self) -> bytes:
        """The communicated local exchange, without expanding its ancestors.

        A request is the observer's own issued expression, not inferred from
        a reply or retrieved from someone else's private conversation.
        """
        reply = bytes.fromhex(self.payload_hex)
        if self.request_action_id is None:
            if self.request_hex:
                raise ValueError('reference request has no originating action')
            return reply
        return b'Earlier expression:\n' + bytes.fromhex(self.request_hex) + b'\nObserved reply:\n' + reply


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
    references: tuple[EventReference, ...] = ()
    query_text: str | None = None  # Older records did not persist explicit queries.
    open_call_ref: str | None = None
    open_call_version: int = 0
    contact_preview: dict[str, Any] | None = None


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
    references: tuple[EventReference, ...] = ()


@dataclass
class ProviderJob:
    job_id: str
    action_id: str
    producer_id: str
    status: str = 'pending'  # pending | completed | failed | budget_paused
    created_at: float = 0.0
    available_at: float = 0.0
    request_payload: dict[str, Any] = field(default_factory=dict)
    result_event_ids: tuple[str, ...] = ()
    provider_request_id: str | None = None
    error: str | None = None


class EventWorldStore:
    """Authoritative ledger of committed events, cursors, actions, consumptions, jobs & credit."""

    def __init__(self, *, max_events: int = 4096, max_consumed_ambient_pages: int = 24):
        self.clocks = WorldClocks()
        self.max_events = max(64, int(max_events))
        self.max_consumed_ambient_pages = max(1, int(max_consumed_ambient_pages))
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
        self.shared_passage: EventReference | None = None
        self.scene_scope: str | None = None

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

    def _is_fully_consumed(self, event_id: str, observer_id: str = 'mengli') -> bool:
        ev = self.events.get(event_id)
        if ev is None:
            return True
        return int(self.cursors.get((observer_id, event_id), 0)) >= len(ev.payload_bytes)

    def _can_retire(self, event_id: str, observer_id: str = 'mengli') -> bool:
        return (self.events[event_id].metadata.get('speech_end') != 'speaking'
                and (self.shared_passage is None or self.shared_passage.event_id != event_id)
                and (not self.in_current_scene(self.events[event_id])
                     or self._is_fully_consumed(event_id, observer_id)))

    def in_current_scene(self, event: WorldEvent) -> bool:
        return event.metadata.get('scene_scope') == self.scene_scope

    def share_read_passage(self, event_id: str, start: int, end: int):
        """Keep a single place in the joint activity, never grant access to the rest of the page."""
        event = self.events[event_id]
        if event.producer_id != 'book' or not 0 <= start < end <= self.cursors.get(('mengli', event_id), 0):
            raise ValueError('a shared reading place must refer to a consumed book interval')
        self.shared_passage = EventReference(event_id, start, end, event.payload_bytes[start:end].hex())

    def _prune_consumed_ambient_pages(self, observer_id: str = 'mengli') -> None:
        """Keep at most `max_consumed_ambient_pages` already-consumed ambient pages; never evict unread."""
        consumed_ambient = [
            eid for eid in self.event_order
            if (ev := self.events.get(eid)) is not None
            and ev.causal_link_kind == 'ambient_page'
            and self._can_retire(eid, observer_id)
        ]
        excess = len(consumed_ambient) - self.max_consumed_ambient_pages
        if excess <= 0:
            return
        to_evict = set(consumed_ambient[:excess])
        self.event_order = [eid for eid in self.event_order if eid not in to_evict]
        for eid in to_evict:
            self.events.pop(eid, None)

    def commit_event(self, ev: WorldEvent) -> WorldEvent:
        """Append an immutable committed event (idempotent on identical `event_id`)."""
        if ev.event_id in self.events:
            existing = self.events[ev.event_id]
            if existing.payload_hash != ev.payload_hash:
                raise ValueError(f'immutable event payload conflict for {ev.event_id}')
            return existing
        if self.scene_scope is not None:
            ev = replace(ev, metadata={**ev.metadata, 'scene_scope': self.scene_scope})
        self.events[ev.event_id] = ev
        self.event_order.append(ev.event_id)
        if ev.causal_link_kind == 'ambient_page':
            self._prune_consumed_ambient_pages()
        while len(self.event_order) > self.max_events:
            # Prefer evicting oldest consumed ambient page, then oldest consumed event; never evict unread if avoidable.
            evicted = next(
                (eid for eid in self.event_order
                 if (e := self.events.get(eid)) is not None
                 and e.causal_link_kind == 'ambient_page'
                 and self._can_retire(eid)),
                None,
            )
            if evicted is None:
                evicted = next((eid for eid in self.event_order if self._can_retire(eid)), None)
            if evicted is None:
                # Outstanding deliveries can temporarily exceed the retained-history budget.
                break
            self.event_order.remove(evicted)
            self.events.pop(evicted, None)
        return ev

    def append_speech(self, event_id: str, payload: bytes, end: str = 'speaking') -> WorldEvent:
        """Append arrivals to one utterance. Existing read intervals remain immutable."""
        ev = self.events[event_id]
        if ev.metadata.get('speech_end') != 'speaking':
            raise ValueError('speech is no longer open')
        payload.decode('utf-8')
        ev = replace(ev, payload_bytes=ev.payload_bytes + payload, payload_hash='',
                     metadata={**ev.metadata, 'speech_end': end})
        self.events[event_id] = ev
        return ev

    def record_action(self, act: ActionRecord) -> tuple[ActionRecord, bool]:
        """Record an action idempotently by `idempotency_key`. Returns `(record, is_duplicate)`."""
        existing_id = self.action_by_key.get(act.idempotency_key)
        if existing_id is not None and existing_id in self.actions:
            existing = self.actions[existing_id]
            intent = ('actor_id', 'decision_id', 'parent_context_event_ids', 'concern_id',
                      'concern_version', 'operation', 'intended_recipients', 'audience_scope',
                      'payload_bytes', 'behavior_policy_version', 'references', 'contact_preview')
            if (any(getattr(existing, k) != getattr(act, k) for k in intent)
                    or (existing.query_text is not None and existing.query_text != act.query_text)):
                raise ValueError('idempotency key reused for a different action')
            return existing, True
        self.actions[act.action_id] = act
        self.action_by_key[act.idempotency_key] = act.action_id
        return act, False

    def is_event_visible_to(self, ev: WorldEvent, observer_id: str, now: float, *, revisit: bool = False) -> bool:
        """Strict temporal causality (`available_at <= now`) & audience boundary enforcement."""
        if ev.metadata.get('ambient_edition_replaced') and not revisit:
            return False
        observed_elsewhere = (revisit and self.scene_scope is None
                              and self.cursors.get((observer_id, ev.event_id), 0) > 0)
        if ((not self.in_current_scene(ev) and not observed_elsewhere)
                or float(ev.available_at) > float(now) + 1e-9):
            return False
        if ev.audience_scope == 'private_internal':
            return ev.producer_id == observer_id
        if ev.audience_scope == 'directed_private':
            return observer_id == ev.producer_id or observer_id in ev.addressee_ids
        return True

    def observed_references(self, observer_id: str, max_bytes: int, now: float) -> list[EventReference]:
        """Read-only candidates made from known bytes, never unread event tails."""
        result = []
        for eid in self.event_order:
            ev = self.events[eid]
            end = int(self.cursors.get((observer_id, eid), 0))
            if end <= 0 or not self.is_event_visible_to(ev, observer_id, now, revisit=True):
                continue
            raw = truncate_utf8_safe(ev.payload_bytes[:end], max_bytes)
            if raw:
                reference = EventReference(eid, 0, len(raw), raw.hex())
                # Keep the actual local operation with its known outcome. A
                # causal ancestor is never recursively copied into this frame.
                if len(ev.reply_to_action_ids) == 1:
                    aid = ev.reply_to_action_ids[0]
                    action = self.actions.get(aid)
                    if (action is not None and action.actor_id == observer_id
                            and action.payload_bytes
                            and dict(action.delivery_receipts).get(ev.producer_id) == 'delivered'):
                        exchange = EventReference(eid, 0, len(raw), raw.hex(),
                                                  aid, action.payload_bytes.hex())
                        if len(exchange.content_bytes()) <= max_bytes:
                            reference = exchange
                result.append(reference)
        return result

    def reference_cues(self, observer_id, budget, now, *, occupied, shared=None):
        """Offer previously consumed intervals, with a private body key only for the same operation."""
        refs = self.observed_references(observer_id, budget, now)
        if shared is not None and shared not in refs and len(shared.content_bytes()) <= budget:
            self.validate_reference(shared, observer_id, now)
            refs.append(shared)
        occupied = set(occupied)
        result = []
        for ref in refs:
            choice = 'reference:' + ref.event_id
            while choice in occupied:
                choice = ':' + choice
            occupied.add(choice)
            cue = dict(object_id=choice, reference=asdict(ref), has_unread=False)
            if ref == shared:
                cue['shared_with'] = 'mother'
            saved = self.events[ref.event_id].metadata.get('_observed_condition', {}).get(observer_id)
            if (saved and ref.payload_start == 0 and ref.payload_end == saved['payload_end']
                    and ref.request_action_id == saved.get('request_action_id')):
                cue['condition_key'] = saved['body_key']
            result.append(cue)
        return result

    def retain_observed_condition(self, observer_id, event_id, payload_end, key, *, request_action_id=None):
        """Store one private address in the lifetime of the observed event."""
        event = self.events.get(event_id)
        if event is None or not 0 < payload_end <= self.cursors.get((observer_id, event_id), 0):
            return
        saved = event.metadata.setdefault('_observed_condition', {})
        if payload_end >= saved.get(observer_id, {}).get('payload_end', 0):
            entry = dict(payload_end=int(payload_end), body_key=key)
            if request_action_id is not None:
                entry['request_action_id'] = request_action_id
            saved[observer_id] = entry

    def validate_reference(self, reference: EventReference, observer_id: str, now: float) -> bytes:
        """Validate an explicit communication action before any world side effect."""
        ev = self.events.get(reference.event_id)
        if ev is None or not self.is_event_visible_to(ev, observer_id, now, revisit=True):
            raise ValueError('reference source is absent or unavailable')
        start, end = reference.payload_start, reference.payload_end
        seen = int(self.cursors.get((observer_id, reference.event_id), 0))
        if not (0 <= start < end <= seen <= len(ev.payload_bytes)):
            raise ValueError('reference must name previously consumed bytes')
        raw = bytes.fromhex(reference.payload_hex)
        if raw != ev.payload_bytes[start:end]:
            raise ValueError('reference bytes differ from their observed source')
        if reference.request_action_id is not None:
            action = self.actions.get(reference.request_action_id)
            if (action is None or action.actor_id != observer_id
                    or reference.request_action_id not in ev.reply_to_action_ids
                    or dict(action.delivery_receipts).get(ev.producer_id) != 'delivered'
                    or bytes.fromhex(reference.request_hex) != action.payload_bytes):
                raise ValueError('reference request differs from its actual issued action')
        return reference.content_bytes()

    def _visible_events(self, observer_id, now, producer_id=None):
        """Iterate in arrival order with the observer's remaining bytes at this instant."""
        for eid in self.event_order:
            ev = self.events.get(eid)
            if ev is None or (producer_id is not None and ev.producer_id != producer_id):
                continue
            if self.is_event_visible_to(ev, observer_id, now):
                yield ev, max(0, len(ev.payload_bytes) - self.cursors.get((observer_id, eid), 0))

    def unread_events_for(self, observer_id: str, producer_id: str, now: float) -> list[WorldEvent]:
        return [ev for ev, remaining in self._visible_events(observer_id, now, producer_id) if remaining]

    def visible_cues(self, observer_id: str, now: float | None = None, *,
                     only_reply_actions=None, skip_reply_actions=()) -> list[dict[str, Any]]:
        """Describe unread events at one instant; linked and calm reads share the same visibility law."""
        t_now = self.clocks.world_time if now is None else float(now)
        only = None if only_reply_actions is None else frozenset(only_reply_actions)
        skip = frozenset(skip_reply_actions or ())
        by_object = {}
        unread_sizes = {}
        revisitable = {}
        for ev, remaining in self._visible_events(observer_id, t_now):
            oid = ev.producer_id
            if not remaining:
                if ev.payload_bytes:
                    revisitable[oid] = revisitable.get(oid, 0) + 1
                continue
            if only is not None and only.isdisjoint(ev.reply_to_action_ids):
                continue
            if skip and not skip.isdisjoint(ev.reply_to_action_ids):
                continue
            by_object.setdefault(oid, []).append(ev)
            unread_sizes[oid] = unread_sizes.get(oid, 0) + remaining

        cues = []
        for oid, obj in self.objects.items():
            unread = by_object.get(oid, ())
            if obj.presence != 'present' and oid != 'book' and not unread:
                continue
            readable_now = bool(unread) or ('read_disk' in obj.capabilities)
            cues.append(dict(
                object_id=oid,
                label=obj.label,
                description=obj.description,
                presence=obj.presence,
                carrier=obj.carrier,
                capabilities=tuple(obj.capabilities),
                has_unread=bool(unread),
                unread_count=len(unread),
                unread_bytes=unread_sizes.get(oid, 0),
                unread_event_ids=tuple(ev.event_id for ev in unread),
                latest_available_at=(max(ev.available_at for ev in unread) if unread else None),
                readable_now=readable_now,
                revisitable_count=revisitable.get(oid, 0),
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
        if ev is None or not self.is_event_visible_to(ev, observer_id, t_now, revisit=revisit):
            return b'', None, None
        start_off = 0 if revisit else int(self.cursors.get((observer_id, event_id), 0))
        if start_off >= len(ev.payload_bytes):
            return b'', None, None
        prefix_b = ev.envelope_prefix.encode('utf-8') if ev.envelope_prefix else b''
        body_budget = int(max_body_bytes) - len(prefix_b)
        if body_budget <= 0:
            return b'', None, None
        observed_end = self.cursors.get((observer_id, event_id), 0) if revisit else len(ev.payload_bytes)
        body_slice = truncate_utf8_safe(ev.payload_bytes[start_off:observed_end], body_budget)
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
            if (observer_id == 'mengli' and ev.producer_id == 'book'
                    and ev.causal_link_kind == 'mediated_book_navigation' and ev.metadata.get('bookmark')):
                # Mother explicitly offered her own page. Only the prefix now read is common.
                self.share_read_passage(event_id, 0, end_off)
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
            max_events=self.max_events, max_consumed_ambient_pages=self.max_consumed_ambient_pages,
            clocks=asdict(self.clocks),
            seq_counters=dict(self._seq_counters),
            book_page_version=int(self.book_page_version),
            **({'scene_scope': self.scene_scope} if self.scene_scope is not None else {}),
            shared_passage=asdict(self.shared_passage) if self.shared_passage is not None else None,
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
            consumptions=[asdict(c) for c in self.consumptions],
            credit_receipts={cid: asdict(r) for cid, r in self.credit_receipts.items()},
            applied_credit_keys=[list(k) for k in sorted(self.applied_credit_keys)],
            jobs={jid: asdict(j) for jid, j in self.jobs.items()},
        )

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict) or state.get('schema') != 1:
            return
        self.max_events = max(64, int(state.get('max_events', self.max_events)))
        self.max_consumed_ambient_pages = max(1, int(state.get('max_consumed_ambient_pages', self.max_consumed_ambient_pages)))
        self.clocks = WorldClocks(**(state.get('clocks') or {}))
        self._seq_counters = {str(k): int(v) for k, v in (state.get('seq_counters') or {}).items()}
        self.book_page_version = int(state.get('book_page_version', 0))
        self.scene_scope = state.get('scene_scope')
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
        mark = state.get('shared_passage')
        self.shared_passage = None
        if mark:
            ref = EventReference(**mark)
            self.validate_reference(ref, 'mengli', self.clocks.world_time)
            self.share_read_passage(ref.event_id, ref.payload_start, ref.payload_end)
        self.actions = {}
        for aid, d in (state.get('actions') or {}).items():
            dd = dict(d)
            p_hex = dd.pop('payload_hex', '')
            dd['payload_bytes'] = bytes.fromhex(p_hex) if p_hex else bytes(dd.get('payload_bytes') or b'')
            for tk in ('parent_context_event_ids', 'intended_recipients', 'provider_request_ids'):
                dd[tk] = tuple(dd.get(tk) or ())
            dd['delivery_receipts'] = tuple(tuple(x) for x in (dd.get('delivery_receipts') or ()))
            dd['references'] = tuple(EventReference(**r) for r in dd.get('references', ()))
            self.actions[str(aid)] = ActionRecord(**dd)
        self.action_by_key = {str(k): str(v) for k, v in (state.get('action_by_key') or {}).items()}
        self.consumptions = [Consumption(**c) for c in (state.get('consumptions') or [])]
        self.credit_receipts = {}
        for cid, r in (state.get('credit_receipts') or {}).items():
            rr = dict(r)
            for tk in ('feedback_event_ids', 'consumption_ids', 'related_decision_ids', 'delivered_to'):
                rr[tk] = tuple(rr.get(tk) or ())
            self.credit_receipts[str(cid)] = CreditReceipt(**rr)
        self.applied_credit_keys = set()
        for key in state.get('applied_credit_keys') or []:
            if len(key) == 3 and key[1] == 'peer_expression_scaffold':
                key = (key[0], 'observational_dialogue', key[1], key[2])
            settlement, decision, learner, version = key
            self.applied_credit_keys.add((str(settlement), str(decision), str(learner), int(version)))
        self.jobs = {}
        jobs = state.get('jobs') or {}
        legacy_pages = {}
        if any('result_event_id' in j for j in jobs.values()):
            for eid in self.event_order:
                event = self.events[eid]
                if event.causal_link_kind == 'mediated_book_navigation' and len(event.reply_to_action_ids) == 1:
                    legacy_pages.setdefault(event.reply_to_action_ids[0], []).append(eid)
        for jid, saved in jobs.items():
            fields = dict(saved)
            single = fields.pop('result_event_id', None)
            if 'result_event_ids' in fields:
                fields['result_event_ids'] = tuple(fields['result_event_ids'])
            elif single:
                # Old compound deliveries persisted the last event on the job.
                # Only mother's own page operation can be its companion.
                fields['result_event_ids'] = tuple(dict.fromkeys(
                    [*legacy_pages.get(fields['action_id'], ()), single]))
            self.jobs[str(jid)] = ProviderJob(**fields)


def verify_external_reply_receipt(
    store,
    *,
    event_id: str,
    action_id: str,
    expected_recipients: tuple[str, ...] | list[str],
    actor_id: str = 'mengli',
    issued_version: int = 1,
    learner_id: str = 'open_call_resume',
    require_unused: bool = True,
) -> tuple[bool, str]:
    """Verify an incoming event satisfies strict membrane provenance, consumption, and idempotency."""
    if store is None:
        return False, 'missing_event_store'
    ev = store.events.get(str(event_id))
    if ev is None:
        return False, 'missing_reply_event'
    aid = str(action_id)
    if ev.reply_to_action_ids != (aid,):
        return False, 'reply_action_mismatch'
    if ev.producer_id not in set(str(r) for r in expected_recipients):
        return False, 'unexpected_responder'
    if not ev.payload_bytes:
        return False, 'empty_reply_payload'
    if int(store.cursors.get((str(actor_id), str(event_id)), 0)) < len(ev.payload_bytes):
        return False, 'unconsumed_reply_payload'
    if ev.metadata.get('speech_end') in ('speaking', 'budget', 'interrupted', 'transport_error'):
        return False, f"incomplete_reply:{ev.metadata.get('speech_end')}"
    if require_unused:
        key = (str(event_id), aid, str(learner_id), int(issued_version))
        if key in store.applied_credit_keys:
            return False, 'duplicate_reply_receipt'
    return True, 'ok'
