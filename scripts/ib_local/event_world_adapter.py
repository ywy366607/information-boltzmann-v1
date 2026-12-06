"""Event-driven world adapter separating arrivals, visible cues, consumption, dispatch & credit (v21).

Wraps an existing `UnifiedWorldPort` without mutating MengLi's single-port architecture:
  1. `poll_arrivals(now)`   — receives finished events (human inbox, outbox jobs, proactive opens).
                               NEVER calls the Mother LLM just because MengLi looks/polls.
  2. `visible_cues(obs, now)` — exposes pre-content presence & unread metadata ONLY.
  3. `consume(plan, budget)`  — reads committed bytes from selected sources into a `MembraneBatch`.
  4. `dispatch(action, key)`  — idempotent outbox delivery separating private thought, public aloud,
                               directed multi-recipient speech, book search, and tool calls.
  5. `deliver_credit(engine, receipt)` — routes measured feedback to eligible `in` and `reply_to`
                                         `out` decisions at most once.
"""
from __future__ import annotations
from dataclasses import replace

import copy
from typing import Any

import time
import json
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import numpy as np

from scripts.ib_local.body_mirror import (
    BodyMirrorSnapshot,
    capture_body_mirror,
    clean_utf8_excerpt,
    format_caregiver_turn,
)
from scripts.ib_local.event_world_ledger import (
    ActionPlan,
    ActionRecord,
    AttentionPlan,
    CreditReceipt,
    EventReference,
    EventWorldStore,
    MembraneBatch,
    MembraneSpan,
    ParticipantObject,
    ProviderJob,
    WorldEvent,
)
from scripts.ib_local.world_dialogue import parse_mother_direction
from scripts.ib_local.mengli_harness.mengli_world_client import DeliveryUnconfirmed


class EventWorldAdapter:
    """5-method event-driven adapter backing `UnifiedWorldPort` under v21 causality."""

    def __init__(
        self,
        port,
        store: EventWorldStore | None = None,
        *,
        default_budget_bytes: int = 1600,
        api_budget_calls: int = 0,
        defer_jobs: bool = False,
    ):
        self.port = port
        self.store = store if store is not None else EventWorldStore()
        self.default_budget_bytes = max(64, int(default_budget_bytes))
        self.api_budget_calls = int(api_budget_calls)  # 0 = unlimited
        self.api_calls_used: int = 0
        self.defer_jobs = bool(defer_jobs)
        self.stream_mother = False
        self._mother_speech = None
        self.budget_exhausted: bool = False
        self._last_monotonic = time.monotonic()
        self.outbox_journal = None
        self.growth = None
        self.sync_objects_from_port()

    def enter_growth_world(self):
        if self.growth is None:
            from scripts.ib_local.growth_world import GrowthWorld
            self.growth = GrowthWorld()
            self.store.scene_scope = 'growth_home'
            self.store.shared_passage = None
            self.port.books.page.clear()
            self.sync_objects_from_port()

    def _ambient_book(self, response_bytes, holdout_bytes):
        if self.growth is not None:
            return self.growth.ambient()
        return self.port.take_ambient(response_bytes, holdout_bytes)

    def adopt_reading_edition(self, edition):
        """Replace open background pages while retaining witnessed references and live replies."""
        for eid, event in self.store.events.items():
            if (event.causal_link_kind == 'ambient_page' and not event.reply_to_action_ids
                    and event.metadata.get('book_edition') != edition):
                self.store.events[eid] = replace(event, metadata={**event.metadata,
                    'ambient_edition_replaced': True})
        self.store.shared_passage = None
        if self.port.private_reading is not None:
            self.port.private_reading.reunion_pending = self.port.mother_present

    def _address_book(self, query, response_bytes, holdout_bytes, *, action=None, expression=None):
        if self.growth is not None:
            if action is None:
                return self.growth.contact(query)
            references = [(ref, self.store.events[ref.event_id]) for ref in action.references]
            return self.growth.contact(expression, operation=action.operation, references=references,
                                       actor=action.actor_id)
        edition = self.port.english_sidecar
        if edition is not None and edition.sections and action is not None:
            section_hint = None
            for ref in action.references:
                event = self.store.events[ref.event_id]
                if event.metadata.get('book_edition') == edition.sha256:
                    section_hint = event.metadata.get('book_section')
                    break
            words = expression or ''
            response, continuation, info = edition.take(words.encode('utf-8'), response_bytes,
                holdout_bytes, section_hint=section_hint)
            return response, continuation, dict(info, retrieval_query=words)
        return self.port.books.navigate(query.encode('utf-8'), query, response_bytes, holdout_bytes)

    def _accept_growth_offer(self, action, expression):
        if (self.growth is None or action.actor_id != 'mengli' or not self.port.mother_present
                or not {'mother', 'book'}.intersection(action.intended_recipients)):
            return None
        answer = expression.lower().strip().rstrip('!.?')
        if action.operation != 'point' and answer not in ('yes', 'yes please', 'please', 'again'):
            return None
        offers = []
        for ref in action.references:
            event = self.store.events[ref.event_id]
            if (ref.payload_start == 0 and ref.payload_end == len(event.payload_bytes)
                    and self.growth.matches_situation(event.metadata.get('growth_offer_state'))
                    and 'mother_offer:' + event.event_id not in self.store.action_by_key):
                offers.append(event)
        return offers[0] if len(offers) == 1 else None

    def _standing_growth_offers(self):
        return {event.metadata['growth_offer'] for event in self.store.events.values()
                if self.growth.matches_situation(event.metadata.get('growth_offer_state'))
                and 'mother_offer:' + event.event_id not in self.store.action_by_key}

    def _repeatable_growth_pour(self, event):
        actor = self.store.actions.get(event.metadata.get('growth_action_id'))
        if actor is None or actor.actor_id != 'mother' or actor.operation != 'world_act':
            return None
        return self.growth.repeat_pour(event)

    def _mark_growth_gesture_response(self, event, child_action):
        """Give the lead back after either a reenactment or a point that a caregiver acts on."""
        if self.growth.gesture_demonstration is not None or child_action is None:
            return
        meta = event.metadata
        if (meta.get('growth_kind') != 'changed' or meta.get('growth_actor') != 'mother'
                or child_action.actor_id != 'mengli'):
            return
        command = meta.get('query_text')
        if meta.get('growth_gesture_demonstration') or any(
                (offer := self.store.events.get(ref.event_id)) is not None
                and ref.payload_start == 0 and ref.payload_end == len(offer.payload_bytes)
                and command is not None and offer.metadata.get('growth_offer') == command
                for ref in child_action.references):
            self.growth.gesture_demonstration = event.event_id

    def _shared_growth_example(self):
        now = self.store.clocks.world_time
        for eid in reversed(self.store.event_order):
            event = self.store.events[eid]
            size = len(event.payload_bytes)
            if (0 < size <= self.default_budget_bytes
                    and self.store.cursors.get(('mengli', eid)) == size
                    and self.store.is_event_visible_to(event, 'mother', now)
                    and self._repeatable_growth_pour(event)):
                return EventReference(eid, 0, size, event.payload_bytes.hex())
        return None

    def bind_outbox_journal(self, path):
        """Write-ahead external side effects; orphan requests require reconciliation."""
        self.outbox_journal = Path(path)
        self.outbox_journal.parent.mkdir(parents=True, exist_ok=True)
        if self.outbox_journal.exists():
            known = set(self.store.actions) | {job.action_id for job in self.store.jobs.values()}
            for line in self.outbox_journal.read_text(encoding='utf-8').splitlines():
                item = json.loads(line)
                if item['kind'] == 'request' and item['action_id'] not in known:
                    raise RuntimeError('outbox request beyond checkpoint requires reconciliation: ' + item['action_id'])

    def _journal(self, kind, action_id, **data):
        if self.outbox_journal is None:
            return
        with self.outbox_journal.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(kind=kind, action_id=action_id, **data), ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def sync_objects_from_port(self) -> None:
        roster = getattr(self.port, 'presence_roster', {}) or {}
        for oid, meta in roster.items():
            oid_s = str(oid)
            caps: tuple[str, ...]
            if oid_s == 'book':
                caps = ('read_disk', 'navigate')
            elif oid_s.startswith('tool:'):
                caps = ('call', 'read_result')
            else:
                caps = ('hear', 'speak')
            self.store.register_object(ParticipantObject(
                object_id=oid_s,
                label=str(meta.get('label', oid_s)),
                description=('Pages about the things we can see and change together.'
                             if oid_s == 'book' and self.growth is not None
                             else str(meta.get('description', ''))),
                presence='present',
                capabilities=caps,
                carrier='text',
            ))
        for oid in list(self.store.objects.keys()):
            if oid not in roster and oid != 'book':
                self.store.update_presence(oid, 'away')

    def _now(self, now: float | None = None) -> float:
        stamp = time.monotonic()
        if now is not None:
            self.store.clocks.mode = 'explicit'
            self.store.clocks.world_time = max(self.store.clocks.world_time, float(now))
        elif self.store.clocks.mode == 'live':
            elapsed = max(0.0, stamp - self._last_monotonic)
            self.store.clocks.world_time += elapsed
            self.store.clocks.wall_elapsed_s += elapsed
        self._last_monotonic = stamp
        return float(self.store.clocks.world_time)

    # ------------------------------------------------------------------
    # 1. poll_arrivals(now) — NEVER invokes Mother generation!
    # ------------------------------------------------------------------
    def poll_arrivals(self, now: float | None = None, *, complete_ready_jobs: bool = True) -> list[str]:
        """Collect arrived external messages & completed provider jobs without generating new ones."""
        t_now = self._now(now)
        self.sync_objects_from_port()
        arrived: list[str] = []
        if self.mother_speaking:
            arrived.extend(self._receive_mother_speech())

        for message in self.port.incoming_messages():
            ev = self.commit_external_message(**message, available_at=t_now)
            arrived.append(ev.event_id)
        if arrived:
            self.sync_objects_from_port()

        # Finalize any outbox jobs whose `available_at <= now` and have a staged payload.
        if complete_ready_jobs:
            for jid, job in list(self.store.jobs.items()):
                if job.status == 'pending' and float(job.available_at) <= t_now + 1e-9:
                    job.status = 'completed'
                    arrived.extend(eid for eid in job.result_event_ids if eid in self.store.events)
        return arrived

    @property
    def mother_speaking(self):
        return self._mother_speech is not None

    def finish_mother_speech(self, *, interrupt=False):
        if not self.mother_speaking:
            return []
        if interrupt:
            self.port.caregiver.interrupt_speech()
        return self._receive_mother_speech(wait=True)

    def _start_mother_speech(self, **context):
        queue = Queue()
        self._mother_speech = dict(context=context, queue=queue, raw='', sent='', event_id=None)

        def read_provider():
            try:
                reply = self.port.caregiver.reply(context['turn'], on_speech=lambda delta: queue.put(('text', delta)))
                queue.put(('complete', reply))
            except Exception as exc:
                queue.put(('error', exc))

        Thread(target=read_provider, name='mother-speech', daemon=True).start()

    def _receive_mother_speech(self, *, wait=False):
        speech = self._mother_speech
        queue, ctx = speech['queue'], speech['context']
        arrived = []
        terminal = None
        while terminal is None:
            try:
                kind, value = queue.get(block=wait)
            except Empty:
                break
            if kind == 'text':
                speech['raw'] += value
            else:
                terminal = kind, value
        # Hold control directives and do not pass them through the audible stream.
        prefix = speech['raw'].lstrip().split('@', 1)[0].rstrip()
        if prefix and not prefix.startswith(('(', '（', '*')) and prefix != speech['sent']:
            if speech['event_id'] is None:
                job, stored = ctx['job'], ctx['stored']
                now = self._now()
                eid = self.store.next_id('event')
                self.store.commit_event(WorldEvent(
                    event_id=eid, producer_id='mother', addressee_ids=('mengli',),
                    audience_scope='directed_public', created_at=now, available_at=now + ctx['latency_s'],
                    payload_bytes=prefix.encode('utf-8'),
                    envelope_prefix='妈妈：' if getattr(self.port, 'envelope_tags', True) else '',
                    metadata={**ctx['metadata'], 'speech_end': 'speaking'},
                    reply_to_action_ids=(stored.action_id,) if stored else (),
                    in_reply_to_event_ids=stored.parent_context_event_ids if stored else (),
                    causal_link_kind='reply' if stored else 'autonomous',
                ))
                job.result_event_ids = (eid,)
                speech['event_id'] = eid
            else:
                self.store.append_speech(speech['event_id'], prefix[len(speech['sent']):].encode('utf-8'))
            speech['sent'] = prefix
            arrived.append(speech['event_id'])
        if terminal is not None:
            self._mother_speech = None
            kind, value = terminal
            if kind == 'error':
                if speech['event_id'] is not None:
                    self.store.append_speech(speech['event_id'], b'', 'transport_error')
                ctx['job'].status = 'needs_reconciliation'
                ctx['job'].error = str(value)
                if isinstance(value, DeliveryUnconfirmed):
                    return list(dict.fromkeys(arrived))
                raise value
            arrived.extend(self._finish_caregiver_turn(value, **ctx, speech=speech))
        return list(dict.fromkeys(arrived))

    def commit_external_message(
        self,
        *,
        producer_id: str,
        text: str,
        envelope_prefix: str = '',
        addressee_ids: tuple[str, ...] = ('mengli',),
        audience_scope: str = 'public_room',
        available_at: float | None = None,
        reply_to_action_ids: tuple[str, ...] = (),
        in_reply_to_event_ids: tuple[str, ...] = (),
        causal_link_kind: str = 'autonomous',
        event_id: str | None = None,
    ) -> WorldEvent:
        """Explicitly commit a completed world event (e.g. proactive Mother utterance or participant line)."""
        t_now = self._now()
        avail = t_now if available_at is None else float(available_at)
        eid = event_id or self.store.next_id('event')
        body = text.strip()
        payload_b = (body + '\n').encode('utf-8') if body else b''
        if payload_b and len(payload_b) < 2:
            payload_b = payload_b + b'\n'
        ev = WorldEvent(
            event_id=eid,
            producer_id=str(producer_id),
            addressee_ids=tuple(str(x) for x in addressee_ids),
            audience_scope=str(audience_scope),
            carrier='text',
            created_at=t_now,
            available_at=avail,
            source_version=int(self.store.book_page_version if producer_id == 'book' else 1),
            payload_bytes=payload_b,
            envelope_prefix=envelope_prefix,
            reply_to_action_ids=tuple(str(x) for x in reply_to_action_ids),
            in_reply_to_event_ids=tuple(str(x) for x in in_reply_to_event_ids),
            causal_link_kind=str(causal_link_kind),
        )
        return self.store.commit_event(ev)

    # ------------------------------------------------------------------
    # 2. visible_cues(observer_id, now) — Pre-content perceptible cues ONLY
    # ------------------------------------------------------------------
    def visible_cues(self, observer_id: str = 'mengli', now: float | None = None, *,
                     only_reply_actions=None, skip_reply_actions=()) -> list[dict[str, Any]]:
        self.sync_objects_from_port()
        return self.store.visible_cues(str(observer_id), self._now(now),
                                       only_reply_actions=only_reply_actions, skip_reply_actions=skip_reply_actions)

    def readable_cues(self, observer_id='mengli', *, now=None):
        return [cue for cue in self.visible_cues(observer_id=observer_id, now=now) if cue.get('readable_now')]

    def outgoing_cues(self):
        """MengLi's possible addressees and references at one world instant."""
        recipients = [cue for cue in self.visible_cues()
                      if cue.get('presence') == 'present' or cue['object_id'] == 'book']
        shared = self.store.shared_passage if self.port.separate_bookmarks else None
        if self.growth is not None and self.port.mother_present:
            passage = self.store.shared_passage
            if passage is not None and (event := self.store.events.get(passage.event_id)) is not None:
                if (event.metadata.get('growth_place') == self.growth.place
                        and self.store.is_event_visible_to(event, 'mother', self.store.clocks.world_time)):
                    shared = passage
            if self.growth.gesture_demonstration is None:
                shared = self._shared_growth_example() or shared
        references = self.store.reference_cues(
            'mengli', self.default_budget_bytes, self.store.clocks.world_time,
            occupied=(cue['object_id'] for cue in recipients),
            shared=shared,
        )
        return recipients, references

    def validate_references(self, references, actor_id='mengli'):
        """Apply the same provenance and byte limit at selection and at delivery."""
        now = self.store.clocks.world_time
        size = sum(len(self.store.validate_reference(ref, actor_id, now)) for ref in references)
        if size > self.default_budget_bytes:
            raise ValueError('reference payload exceeds the existing world byte budget')

    def linked_reply_objects(
        self,
        action_ids: set[str] | tuple[str, ...] | list[str],
        *,
        observer_id: str = 'mengli',
        now: float | None = None,
    ) -> set[str]:
        """Return readable object IDs holding unread replies linked to `action_ids`."""
        ids = {str(x) for x in (action_ids or ()) if str(x)}
        if not ids:
            return set()
        cues = self.visible_cues(observer_id, now, only_reply_actions=ids)
        return {cue['object_id'] for cue in cues if cue['has_unread']}

    def has_linked_unread_reply(
        self,
        action_ids: set[str] | tuple[str, ...] | list[str],
        *,
        observer_id: str = 'mengli',
        now: float | None = None,
    ) -> bool:
        """Whether any readable object currently holds an unread reply to `action_ids`."""
        return bool(self.linked_reply_objects(action_ids, observer_id=observer_id, now=now))

    def calm_consumable_cues(
        self,
        *,
        observer_id: str = 'mengli',
        now: float | None = None,
        skip_reply_actions: set[str] | tuple[str, ...] | list[str] = (),
    ) -> list[dict[str, Any]]:
        """Filter readable cues strictly to objects carrying unlinked calm-consumable events."""
        skip_ids = {str(aid) for aid in skip_reply_actions or () if aid}
        cues = self.visible_cues(observer_id, now, skip_reply_actions=skip_ids)
        return [cue for cue in cues if cue['has_unread']]

    def replenish_ambient_book(
        self,
        budget_bytes: int | None = None,
        *,
        observer_id: str = 'mengli',
        now: float | None = None,
        skip_reply_actions: set[str] | tuple[str, ...] | list[str] = (),
    ) -> WorldEvent | None:
        """Commit one fresh ambient book/dialogue page when calm reading has no unlinked unread book events.

        Zero caregiver API calls; leaves `poll_arrivals` strictly pure and never
        overwrites or consumes linked pending-action replies.
        """
        if not hasattr(self.port, 'take_ambient'):
            return None
        has_source = (
            self.growth is not None
            or getattr(self.port, 'english_sidecar', None) is not None
            or getattr(self.port, 'dialogue_demo', None) is not None
            or bool(getattr(self.port, 'ambient_book_in_calm', False))
        )
        if not has_source:
            return None
        t_now = self._now(now)
        obs = str(observer_id)
        skip_ids = {str(x) for x in (skip_reply_actions or ()) if str(x)}
        for ev in self.store.unread_events_for(obs, 'book', t_now):
            if not any(str(aid) in skip_ids for aid in ev.reply_to_action_ids):
                return None
        budget = max(64, int(budget_bytes or self.default_budget_bytes))
        half = max(32, budget // 2)
        resp, cont, info = self._ambient_book(half, budget - half)
        return self._commit_book_page(resp, cont, info, kind='ambient_page',
                                      available_at=t_now, prefix=True)

    def _commit_book_page(self, response, continuation, info, *, kind, available_at,
                          prefix=True, action=None, query=None):
        """Keep source bytes, speaker masks and their offsets in one coordinate system."""
        raw = bytes(response) + bytes(continuation)
        if not raw:
            return None
        metadata = {k: info[k] for k in ('source', 'channel', 'source_transitions', 'bookmark',
                                        'book_edition', 'book_section', 'book_section_title') if k in info}
        metadata.update((key, value) for key, value in info.items() if key.startswith('growth_'))
        metadata['interaction_kind'] = info.get('channel', 'storybook_ambient') if query is None else 'book_search'
        if 'growth_kind' in metadata:
            metadata['interaction_kind'] = 'growth_' + metadata['growth_kind']
        if query is not None:
            metadata['query_text'] = query
        masks = tuple((int(a), int(b)) for a, b in info.get('envelope_mask_spans', ()))
        if any(not 0 <= a <= b <= len(raw) for a, b in masks):
            raise ValueError('book source mask falls outside its payload')
        private = self.port.separate_bookmarks and kind != 'mediated_book_navigation'
        self.store.book_page_version += 1
        return self.store.commit_event(WorldEvent(
            event_id=self.store.next_id('event'), producer_id='book', carrier='book',
            addressee_ids=('mengli',), audience_scope='directed_private' if private else 'book_page',
            created_at=self.store.clocks.world_time, available_at=available_at,
            source_version=self.store.book_page_version, payload_bytes=raw,
            payload_mask_spans=masks, metadata=metadata,
            envelope_prefix='书页：' if prefix and self.port.envelope_tags else '',
            reply_to_action_ids=(action.action_id,) if action else (),
            in_reply_to_event_ids=action.parent_context_event_ids if action else (),
            causal_link_kind=kind))

    # ------------------------------------------------------------------
    # 3. consume(plan, ...) — Strictly reads ALREADY committed/available bytes
    # ------------------------------------------------------------------
    def consume(
        self,
        plan: AttentionPlan,
        *,
        observer_id: str = 'mengli',
        budget_bytes: int | None = None,
        now: float | None = None,
        exclusive_reply_actions: set[str] | None = None,
        skip_reply_actions: set[str] | None = None,
    ) -> MembraneBatch:
        """Read selected sources strictly from already-committed events or passive disk book.

        ZERO LLM calls; unchosen book leaves storybook cursor untouched; empty inbox reads 0 bytes.
        """
        t_now = self._now(now)
        budget = max(1, int(budget_bytes or self.default_budget_bytes))
        rem = budget
        chunks: list[bytes] = []
        spans: list[MembraneSpan] = []
        decision_id = str(plan.decision_id or '')
        stopped_by_budget = bool(plan.stopped_by_budget)
        claimed_action = None

        def source_read_budget(index):
            """Reserve bytes for later selected nonempty sources, including linked replies."""
            reserved_unread = 0
            later_claimed = claimed_action
            for later_oid in plan.selected_object_ids[index + 1:]:
                for ev_l in self.store.unread_events_for(observer_id, str(later_oid), t_now):
                    if skip_reply_actions and any(aid in skip_reply_actions for aid in ev_l.reply_to_action_ids):
                        continue
                    linked_l = [aid for aid in ev_l.reply_to_action_ids if aid in (exclusive_reply_actions or ())]
                    if linked_l:
                        if later_claimed is not None and later_claimed not in linked_l:
                            continue
                        later_claimed = linked_l[0] if later_claimed is None else later_claimed
                    cur_l = self.store.cursors.get((observer_id, ev_l.event_id), 0)
                    prefix_len_l = len(ev_l.envelope_prefix.encode('utf-8')) if ev_l.envelope_prefix else 0
                    reserved_unread += prefix_len_l + max(0, len(ev_l.payload_bytes) - cur_l)
            if reserved_unread > 0:
                source_budget = rem - reserved_unread if rem > reserved_unread else max(1, rem // 2)
                source_budget = min(rem, int(source_budget))
            else:
                source_budget = min(rem, int(budget))
            return source_budget

        def read_event(eid, *, revisit=False, byte_limit=None):
            nonlocal rem
            payload, span, observation = self.store.consume_span(
                observer_id, eid, min(rem, byte_limit) if byte_limit is not None else rem, attention_decision_id=decision_id, now=t_now,
                revisit=revisit, base_global_offset=budget - rem,
            )
            if span is not None:
                chunks.append(payload)
                spans.append(span)
                rem -= len(payload)
                if self.growth is not None and not revisit and observer_id == 'mengli':
                    event = self.store.events[eid]
                    self.growth.observe(event, observation)
                    if (event.metadata.get('growth_place') == self.growth.place
                            and event.metadata.get('growth_kind') != 'offer'):
                        self.store.share_read_passage(eid, 0, observation.payload_end)
                        self.port.books.page[:] = event.payload_bytes[:observation.payload_end]
                        self.port._observe_gaze_object(
                            'book', event.payload_bytes[observation.payload_start:observation.payload_end],
                            fuse_body_state=False,
                        )

        # Explicit revisit events requested first, if any.
        for eid in plan.revisit_event_ids:
            if rem <= 0:
                stopped_by_budget = True
                break
            read_event(str(eid), revisit=True)

        for idx, oid in enumerate(plan.selected_object_ids):
            if rem <= 0:
                stopped_by_budget = True
                break
            oid_s = str(oid)
            unread = self.store.unread_events_for(observer_id, oid_s, t_now)
            if unread:
                source_remaining = source_read_budget(idx)
                for ev in unread:
                    if skip_reply_actions and any(aid in skip_reply_actions for aid in ev.reply_to_action_ids):
                        continue  # Leave linked pending replies unread for receive_step settlement.
                    linked = [aid for aid in ev.reply_to_action_ids if aid in (exclusive_reply_actions or ())]
                    if linked:
                        if claimed_action is not None and claimed_action not in linked:
                            continue  # Leave the other action's bytes unread for its own settlement.
                        claimed_action = linked[0] if claimed_action is None else claimed_action
                    if rem <= 0:
                        stopped_by_budget = True
                        break
                    before_read = rem
                    read_event(ev.event_id, byte_limit=source_remaining)
                    source_remaining -= before_read - rem
                    if source_remaining <= 0:
                        break
            elif oid_s == 'book':
                # Passive reading from existing storybook on disk ONLY when MengLi chose `book`!
                if rem >= 8:
                    book_b = source_read_budget(idx)
                    resp_b, cont_b, info_b = self._ambient_book(
                        max(1, book_b // 2), max(1, book_b - max(1, book_b // 2)),
                    )
                    ev_book = self._commit_book_page(
                        resp_b, cont_b, info_b, kind='book_page', available_at=t_now, prefix=bool(chunks))
                    if ev_book is not None:
                        read_event(ev_book.event_id, byte_limit=book_b)

        full_bytes = b''.join(chunks)
        payload = np.frombuffer(full_bytes, dtype=np.uint8).copy() if full_bytes else np.empty((0,), dtype=np.uint8)
        return MembraneBatch(
            payload=payload,
            spans=tuple(spans),
            attention_decision_id=plan.decision_id,
            budget_bytes=budget,
            consumed_bytes=int(len(payload)),
            stopped_by_budget=stopped_by_budget,
            empty=(len(payload) == 0),
        )

    # ------------------------------------------------------------------
    # 4. dispatch(action_plan, idempotency_key) — Real actions -> world
    # ------------------------------------------------------------------
    def _latest_mother_speech(self, listener_id: str, now: float) -> WorldEvent | None:
        return next((ev for eid in reversed(self.store.event_order)
                     if (ev := self.store.events.get(eid)) is not None
                     and ev.producer_id == 'mother' and listener_id in ev.addressee_ids
                     and 'speech_end' in ev.metadata and ev.payload_bytes
                     and self.store.is_event_visible_to(ev, listener_id, now)), None)

    def _build_mother_packet_for_action(self, *, utt_text: str, audience_scope: str,
                                      utterance_bytes: bytes | None = None, references=(), parent_events=()) -> tuple[str, BodyMirrorSnapshot, str, str]:
        perspective = 'book_only' if self.port.separate_bookmarks else self.port._next_perspective_mode()
        # Preparing or navigating to a page advances the corpus cursor before the
        # child reads it. Use the last publicly shared, actually consumed passage.
        shared_page = b''
        if not references and not self.port.separate_bookmarks:
            for read in reversed(self.store.consumptions):
                if read.observer_id != 'mengli':
                    continue
                event = self.store.events.get(read.event_id)
                if (event and event.producer_id == 'book'
                        and self.store.is_event_visible_to(event, 'mother', self.store.clocks.world_time)
                        and read.payload_end > read.payload_start):
                    shared_page = event.payload_bytes[read.payload_start:read.payload_end]
                    break
        include_book = bool(shared_page)
        snap = capture_body_mirror(
            None if self.port.separate_bookmarks else getattr(self.port, '_engine_ref', None),
            utterance_bytes=utterance_bytes if utterance_bytes is not None else utt_text.encode('utf-8'),
            recent_book_bytes=shared_page,
            recent_metal_g=getattr(self.port, 'recent_metal_g', ()),
        )
        heard_mother = [
            self.store.events[eid] for eid in parent_events
            if self.store.cursors.get(('mengli', eid), 0) > 0
            and eid in self.store.events and self.store.events[eid].producer_id == 'mother'
        ]
        trig = 'child_replied' if heard_mother else 'child_spoke'
        notes = list(getattr(self.port, '_pending_tool_notes', ()) or ())
        roster_notice = getattr(self.port, '_roster_dirty_notice', None)
        if roster_notice:
            notes.append(roster_notice)
            self.port._roster_dirty_notice = None
        if self.growth is not None:
            notes.append(self.growth.caregiver_context())
            standing = self._standing_growth_offers()
            if standing:
                notes.append('These offers still stand: ' + '; '.join(sorted(standing))
                             + '. A gesture or a word can give you a concrete next move to show.')
        if getattr(self.port.caregiver, 'policy', None) in (
            'umwelt_mother_v3', 'umwelt_mother_v3_en',
        ):
            latest = self._latest_mother_speech('mengli', self.store.clocks.world_time)
            if latest is not None:
                exposed = self.store.cursors.get(('mengli', latest.event_id), 0)
                if not exposed:
                    notes.append('你最近一段话已到达房间，梦漓还没有听取。她此刻说的内容可能另有所指。')
                elif exposed < len(latest.payload_bytes) and latest not in heard_mother:
                    notes.append('你最近一段话她只听到一部分，此刻说什么由她自己决定。')
                elif exposed == len(latest.payload_bytes):
                    if latest.metadata['speech_end'] == 'finished':
                        notes.append('你最近一段话她已经听完。')
                    else:
                        notes.append('你最近一段话已到达的部分，她已经听取。')
            if heard_mother:
                recent = max(heard_mother, key=lambda event: event.created_at)
                read_end = self.store.cursors[('mengli', recent.event_id)]
                if read_end < len(recent.payload_bytes):
                    notes.append('这次发言前只接触了你前一段话的开头「'
                                 + recent.payload_bytes[:read_end].decode('utf-8', 'replace')[-100:].strip()
                                 + '」，余下的还没听取')
                elif latest is not None and recent.event_id != latest.event_id:
                    notes.append('这次开口前她还听过你较早说的一段，末尾是「'
                                 + recent.payload_bytes.decode('utf-8', 'replace')[-72:].strip() + '」。')
                if recent.metadata.get('speech_end') == 'budget':
                    notes.append('服务预算截住了你那段话，话头还在。看梦漓现在的反应，自主决定接着讲还是换个方向。')
                elif recent.metadata.get('speech_end') == 'speaking':
                    notes.append('梦漓在你还在讲的时候开口了，先听听她接了什么。')
        quoted = ('\n\n'.join(r.content_bytes().decode('utf-8', 'replace') for r in references)
                  if references else None)
        if audience_scope == 'public_aloud':
            notes.append('这句话在房间里说出，听众由在场的人自行判断。')
        pkt = format_caregiver_turn(
            snap,
            perspective_mode=perspective,
            trigger_kind=trig,
            extra_note='；'.join(notes) or None,
            pointed_content=quoted,
            send_target=('none' if audience_scope == 'public_aloud' else 'mother'),
            observe_target='mother',
            include_book_excerpt=include_book,
            allow_mother_directives=True,
            has_parent=('parent' in getattr(self.port, 'presence_roster', {})),
            prev_trace=(self.port.recent_traces[-1] if getattr(self.port, 'recent_traces', None) else None),
            turn_number=int(getattr(self.port, 'mother_turns', 0)),
        )
        if self.port.separate_bookmarks:
            note = self._shared_reading_note()
            if note and not references and not any(note in tail for who, tail in
                    self.port.mother_transcript[-2 * self.port.history:] if who == 'child'):
                pkt += note
            pkt += '\n' + self._private_reading_context()
        return pkt, snap, perspective, trig

    def _private_reading_context(self):
        raw, mark = self.port.private_reading.current()
        passage = raw.decode('utf-8', 'replace')
        label = f"[妈妈自己的书签 {mark['edition'][:12]} {mark['start']}–{mark['end']}]"
        full = label + ' ' + passage
        history = self.port.mother_transcript[-2 * self.port.history:]
        if any(role == 'child' and full in tail for role, tail in history):
            return '你的书签仍在上一段。可以接着聊天、翻书或安静。'
        return (full +
                '\n这段是你独自读的。孩子独自读到什么，听她自己说。你可以分享、询问、换话题或安静。'
                '想把眼前这段原文递给她，在末尾写 @翻书:我的书签；想自己接着读，写 @翻书:自己续读。')

    def _shared_reading_note(self):
        ref = self.store.shared_passage
        if ref is None:
            return ''
        # Keep the room's reminder outside the child's utterance and the private bookmark.
        text = bytes.fromhex(ref.payload_hex).decode('utf-8', 'replace')
        return '\n[两人上次共读的原文] ' + text

    def open_reading_reunion(self):
        """One opportunity on entering the room, independent of the child's actions and attention."""
        if not (self.port.separate_bookmarks and self.port.private_reading.reunion_pending
                and self.port.mother_present and self.port.caregiver is not None):
            return
        if self.api_budget_calls > 0 and self.api_calls_used >= self.api_budget_calls:
            self.budget_exhausted = True
            return
        prompt = ('[环世界：妈妈来到共读处] 这次由你决定是否先开口。可以接昨天的话，'
                  '也可以安静地一起读（@安静陪伴）。\n' + self._private_reading_context() + self._shared_reading_note())
        self.port.private_reading.reunion_pending = False
        self._caregiver_turn(prompt, capture_body_mirror(None), 'book_only', 'mother_proactive')
        self.port.mother_proactive_turns += 1

    def open_growth_conversation(self):
        growth = self.growth
        if (growth is None or growth.place in growth.welcomed_places or growth.seen_revision != growth.revision
                or not self.port.mother_present or self.port.caregiver is None or self.mother_speaking):
            return
        if self.api_budget_calls > 0 and self.api_calls_used >= self.api_budget_calls:
            self.budget_exhausted = True
            return
        growth.welcomed_places.add(growth.place)
        self._caregiver_turn(
            growth.caregiver_context() + self._shared_reading_note()
            + '\n' + growth.caregiver_opening(),
            capture_body_mirror(None), 'book_only', 'mother_proactive',
        )
        self.port.mother_proactive_turns += 1

    def _caregiver_turn(self, pkt, snap, perspective, trig, *, stored=None, references=(), latency_s=0.):
        if self.mother_speaking:
            self.finish_mother_speech(interrupt=True)
        origin = stored.action_id if stored else self.store.next_id('reading_reunion')
        request_key = stored.idempotency_key if stored else origin
        t_now = self._now()
        plan = self.port.care_plan_tracker.current_plan()
        turn = self.port.mother_transcript[-2 * self.port.history:] + [('child', pkt)]
        if hasattr(self.port.caregiver, 'begin_turn'):
            self.port.caregiver.begin_turn(
                caregiver='mother', plan=plan, cycle=int(getattr(self.port, '_cycle_hint', 0) or self.store.clocks.body_seq),
                response_bytes=self.default_budget_bytes,
                **({'opening_id': origin} if stored is None else {}),
            )
        jid = self.store.next_id('job')
        job = ProviderJob(job_id=jid, action_id=origin, producer_id='mother',
                          status='in_flight', created_at=t_now, available_at=t_now,
                          request_payload=dict(turn=turn), provider_request_id=request_key)
        self.store.jobs[jid] = job
        self.api_calls_used += 1
        self._journal('request', origin, idempotency_key=request_key, turn=turn)
        metadata = dict(perspective_mode=perspective, trigger_kind=trig,
                        care_stage=self.port.care_plan_tracker.stage, care_plan_version=plan['version'],
                        mirror_excerpt=snap.stumble_excerpt if perspective == 'mirror_visible' else '',
                        book_excerpt=snap.book_excerpt)
        if references:
            metadata.update(reference_event_ids=[r.event_id for r in references],
                            reference_bytes=sum(len(r.content_bytes()) for r in references))
        self._last_dispatch_metadata = metadata
        context = dict(turn=turn, job=job, snap=snap, perspective=perspective, stored=stored,
                       references=references, latency_s=latency_s, metadata=metadata,
                       growth_before=self.growth.situation() if self.growth is not None else None)
        if self.stream_mother:
            self._start_mother_speech(**context)
            return []
        try:
            raw_reply = self.port.caregiver.reply(turn)
        except DeliveryUnconfirmed as exc:
            job.status = 'needs_reconciliation'
            job.error = str(exc)
            return []
        except Exception as exc:
            job.status = 'needs_reconciliation'
            job.error = str(exc)
            raise
        return self._finish_caregiver_turn(raw_reply, **context)

    def _finish_caregiver_turn(self, raw_reply, *, turn, job, snap, perspective, stored,
                               references, latency_s, metadata, speech=None, growth_before=None):
        reply_to = (job.action_id,) if stored else ()
        parents = stored.parent_context_event_ids if stored else ()
        speech_end = getattr(self.port.caregiver, 'last_speech_end', None) if speech is not None else None
        spoken_event = speech['event_id'] if speech is not None else None
        produced_event_ids = []
        try:
            self._journal('result', job.action_id, raw_reply=str(raw_reply), speech_end=speech_end)
            t_now = self._now()
            self.port.mother_transcript = (turn + [('mother', str(raw_reply).strip())])[-2 * self.port.history:]
            if hasattr(self.port.caregiver, 'commit_turn'):
                self.port.caregiver.commit_turn()
            if self.port.separate_bookmarks:
                for ref in references:
                    event = self.store.events.get(ref.event_id)
                    if event is not None and event.producer_id == 'book':
                        # Provider accepted the pointing action, including when Mother elects silence.
                        self.store.share_read_passage(ref.event_id, ref.payload_start, ref.payload_end)
            raw = str(raw_reply).strip()
            speech_text, world_mode, world_command = raw, '', ''
            if self.growth is not None:
                from scripts.ib_local.growth_world import caregiver_action
                speech_text, world_mode, world_command = caregiver_action(raw)
            m_out, m_query, clean_reply = parse_mother_direction(speech_text)
            incomplete = speech_end in ('budget', 'interrupted')
            if incomplete and m_out in ('book', 'parent'):
                # An unfinished control directive never changes the room.
                m_out, m_query, clean_reply = 'mengli', '', speech['sent']

            mother_results = []
            ev_m = None
            if self.port.separate_bookmarks and m_out == 'book' and m_query == '自己续读':
                self.port.private_reading.advance()
                m_out = 'mengli' if clean_reply else 'none'
            if world_command and speech_end in (None, 'finished'):
                self.port.mother_turns += 1
                when = t_now + float(latency_s)
                if self.growth.matches_situation(growth_before) and world_mode == 'act':
                    action = ActionPlan(
                        actor_id='mother', operation='world_act', intended_recipients=('book',),
                        payload_bytes=world_command.encode('utf-8'), parent_context_event_ids=parents,
                    )
                    receipt = self.dispatch(action, idempotency_key='mother_world:' + job.job_id,
                                            latency_s=latency_s, reply_for=stored)
                    mother_results.extend(receipt.get('produced_event_ids', ()))
                    if mother_results:
                        ev_m = self.store.events[mother_results[-1]]
                elif self.growth.matches_situation(growth_before):
                    if world_command not in self._standing_growth_offers():
                        page, continuation, info = self.growth.offer(world_command)
                        ev_m = self._commit_book_page(page, continuation, info, kind='book_page',
                                                      available_at=when, action=stored)
                        if ev_m is not None:
                            mother_results.append(ev_m.event_id)
                else:
                    page, continuation, info = self.growth.contact('')
                    ev_m = self._commit_book_page(page, continuation, info, kind='book_page',
                                                  available_at=when, action=stored)
            elif (m_out == 'none' or (not clean_reply and m_out != 'book')) and not spoken_event:
                # Mother chooses `@安静陪伴`: zero spoken event produced, Mother stays quietly present!
                self.port.mother_turns += 1
                if speech_end != 'interrupted':
                    self.port.mother_quiet_turns += 1
            elif m_out == 'book' and m_query:
                if self.port.separate_bookmarks and m_query == '我的书签':
                    resp_b, bookmark = self.port.private_reading.current()
                    cont_b = b''
                    page_info = dict(source='text', bookmark=bookmark,
                        **self.port.private_reading.book.section_metadata(bookmark['start']))
                else:
                    resp_b, cont_b, page_info = self._address_book(m_query, 256, 256)
                self.port.mother_turns += 1
                self.port.mother_book_turns += 1
                ev_book = self._commit_book_page(
                    resp_b, cont_b, page_info, kind='mediated_book_navigation',
                    available_at=t_now + float(latency_s), action=stored, query=m_query)
                if ev_book is not None:
                    mother_results.append(ev_book.event_id)
                ev_m = ev_book
            elif clean_reply or spoken_event:
                self.port.mother_turns += 1
            if spoken_event is not None:
                # Keep every heard byte, including punctuation and paragraph spacing. Closing
                # a completed utterance contributes its newline, interruption does not.
                final_spoken = speech_text
                if incomplete:
                    final_spoken = final_spoken.split('@', 1)[0].rstrip()
                elif m_out == 'book' and not final_spoken.startswith('@'):
                    final_spoken = final_spoken.rsplit('@', 1)[0].rstrip()
                remaining = final_spoken[len(speech['sent']):] if final_spoken.startswith(speech['sent']) else ''
                if speech_end in (None, 'finished'):
                    remaining += '\n'
                ev_m = self.store.append_speech(spoken_event, remaining.encode('utf-8'), speech_end or 'finished')
            elif clean_reply and m_out != 'none':
                if stored is None:
                    link = 'autonomous'
                elif (m_out == 'book' and m_query) or not any(mark in clean_reply for mark in ('?', '？', '吗')):
                    link = 'reply'
                else:
                    link = 'clarification'
                ev_m = self.commit_external_message(
                    producer_id='mother',
                    text=clean_reply,
                    envelope_prefix=('妈妈：' if getattr(self.port, 'envelope_tags', True) else ''),
                    addressee_ids=('mengli',),
                    audience_scope='directed_public',
                    available_at=t_now + float(latency_s),
                    reply_to_action_ids=reply_to,
                    in_reply_to_event_ids=parents,
                    causal_link_kind=link,
                )
            usage = (getattr(self.port.caregiver, 'last_telemetry', None) or {}).get('api_usage') or {}
            meta = dict(**metadata,
                        caregiver_cache_hit_tokens=usage.get('cache_hit_tokens'),
                        caregiver_cache_miss_tokens=usage.get('cache_miss_tokens'),
                        caregiver_prompt_tokens=usage.get('prompt_tokens'))
            if speech_end:
                meta['speech_end'] = speech_end
            if perspective == 'mirror_visible':
                self.port.mirror_visible_turns += 1
            else:
                self.port.book_only_turns += 1
            self._last_dispatch_metadata = meta
            if ev_m is not None:
                ev_m = replace(ev_m, metadata={**ev_m.metadata, **meta})
                self.store.events[ev_m.event_id] = ev_m
            if stored is not None:
                self.port.care_plan_tracker.observe_turn(utterance_kind=snap.utterance_kind,
                metal_g=None, turn_index=self.port.mother_turns)
            self.port.turns_since_reflection += 1
            self.port._event_completed_mother = int(getattr(self.port, '_event_completed_mother', 0)) + 1
            if ev_m is not None:
                if ev_m.event_id not in mother_results:
                    mother_results.append(ev_m.event_id)
                job.result_event_ids = tuple(mother_results)
                job.available_at = ev_m.available_at
                job.status = 'pending' if self.defer_jobs or latency_s > 0.0 else 'completed'
                if job.status == 'completed':
                    produced_event_ids.extend(mother_results)
            else:
                job.status = 'completed'
            job.request_payload = {}
        except Exception as exc:
            job.status = 'needs_reconciliation'
            job.error = str(exc)
            raise
        return produced_event_ids

    def dispatch(
        self,
        action: ActionPlan,
        *,
        idempotency_key: str,
        now: float | None = None,
        latency_s: float = 0.0,
        reply_for: ActionRecord | None = None,
        demonstrate_gesture: bool = False,
    ) -> dict[str, Any]:
        """Idempotently dispatch an action; objects decide autonomously whether to produce a new event."""
        t_now = self._now(now)
        # Causal ancestors are not an outgoing reference. The latter is an
        # explicit learned action carrying only previously observed bytes.
        if str(idempotency_key) not in self.store.action_by_key:
            self.validate_references(action.references, str(action.actor_id))
        aid = self.store.action_by_key.get(str(idempotency_key)) or self.store.next_id('action')
        payload_b = bytes(action.payload_bytes or b'')
        utt_text = payload_b.decode('utf-8', 'replace') if payload_b else ''
        import hashlib
        p_hash = hashlib.sha256(payload_b).hexdigest()
        draft_rec = ActionRecord(
            action_id=aid,
            idempotency_key=str(idempotency_key),
            actor_id=str(action.actor_id),
            decision_id=str(action.decision_id or ''),
            parent_context_event_ids=tuple(dict.fromkeys(
                tuple(str(x) for x in action.parent_context_event_ids) +
                tuple(r.event_id for r in action.references))),
            concern_id=action.concern_id,
            concern_version=int(action.concern_version),
            operation=str(action.operation),
            intended_recipients=tuple(str(x) for x in action.intended_recipients),
            audience_scope=str(action.audience_scope),
            payload_bytes=payload_b,
            payload_hash=p_hash,
            behavior_policy_version=int(action.policy_version),
            dispatched_at=t_now,
            query_text=action.query_text,
            references=tuple(action.references),
        )
        stored, is_dup = self.store.record_action(draft_rec)
        if is_dup:
            return dict(
                action_id=stored.action_id,
                duplicate=True,
                dispatch_status=stored.dispatch_status,
                delivery_receipts=dict(stored.delivery_receipts),
            )

        self._last_dispatch_metadata = {}
        reference_text = '\n\n'.join(r.content_bytes().decode('utf-8', 'replace') for r in action.references)
        delivery_text = '\n\n'.join(t for t in (utt_text, reference_text) if t)
        query_payload = '\n\n'.join(t for t in (action.query_text or utt_text, reference_text) if t)
        deliveries: dict[str, str] = {}
        produced_event_ids: list[str] = []

        # 1) Private thought or wait: ZERO world exposure, ZERO API call.
        if action.operation in ('think', 'wait') or action.audience_scope == 'private_internal':
            self.store.actions[stored.action_id] = replace(stored, dispatch_status='internal_only')
            return dict(
                action_id=stored.action_id,
                duplicate=False,
                dispatch_status='internal_only',
                delivery_receipts={},
                produced_event_ids=[],
            )

        # 2) Explicit book search / page turn.
        offer = self._accept_growth_offer(action, utt_text)
        demonstration = None
        if offer is None and (self.growth is not None and self.growth.gesture_demonstration is None
                              and action.actor_id == 'mengli' and action.operation == 'point'
                              and self.port.mother_present and 'mother' in action.intended_recipients
                              and len(action.references) == 1):
            ref = action.references[0]
            event = self.store.events[ref.event_id]
            if ref.payload_start == 0 and ref.payload_end == len(event.payload_bytes):
                command = self._repeatable_growth_pour(event)
                if command is not None:
                    demonstration = (event, command)
        if offer is not None or demonstration is not None:
            event, command = ((offer, offer.metadata['growth_offer']) if offer is not None
                              else demonstration)
            response = ActionPlan(
                actor_id='mother', operation='world_act', intended_recipients=('book',),
                payload_bytes=command.encode('utf-8'),
                parent_context_event_ids=(event.event_id, *stored.parent_context_event_ids),
            )
            key = ('mother_offer:' + event.event_id if offer is not None
                   else 'mother_demonstration:' + stored.action_id)
            receipt = self.dispatch(response, idempotency_key=key, latency_s=latency_s,
                                    reply_for=stored, demonstrate_gesture=demonstration is not None)
            produced_event_ids.extend(receipt.get('produced_event_ids', ()))
            deliveries.update((oid, 'delivered') for oid in ('mother', 'book')
                              if oid in action.intended_recipients)
        elif action.operation == 'book_navigate' or 'book' in action.intended_recipients:
            q_txt = query_payload
            resp_b, cont_b, info_b = self._address_book(
                q_txt, min(512, self.default_budget_bytes // 2), min(512, self.default_budget_bytes // 2),
                action=action, expression=action.query_text or utt_text,
            )
            if info_b.get('growth_kind'):
                info_b.update(growth_actor=stored.actor_id, growth_action_id=stored.action_id)
                if demonstrate_gesture and info_b['growth_kind'] == 'changed':
                    info_b['growth_gesture_demonstration'] = True
            ev_b = self._commit_book_page(resp_b, cont_b, info_b, kind='book_page',
                                          available_at=t_now + float(latency_s),
                                          action=reply_for or stored, query=info_b.get('retrieval_query', q_txt))
            deliveries['book'] = 'delivered'
            if ev_b is not None:
                produced_event_ids.append(ev_b.event_id)
                if self.growth is not None:
                    self._mark_growth_gesture_response(ev_b, reply_for)

        # Deliver registered objects in the established order (tools before listeners).
        for rid in sorted(action.intended_recipients, key=lambda oid: not oid.startswith('tool:')):
            if rid in ('book', 'mother', 'parent'):
                continue
            handler = self.port.handler_for(rid)
            if handler is None:
                continue
            tool = rid.startswith('tool:')
            result = handler(query_payload if tool else delivery_text)
            deliveries[rid] = 'delivered'
            text = str(result if tool else result or '').strip()
            if tool or text:
                reply = self.commit_external_message(
                    producer_id=rid, text=text,
                    envelope_prefix=f'[工具:{rid[5:]}] ' if tool else '',
                    addressee_ids=('mengli',) if tool else (str(action.actor_id),),
                    audience_scope='tool_result' if tool else 'directed_public',
                    available_at=t_now + float(latency_s),
                    reply_to_action_ids=(stored.action_id,),
                    in_reply_to_event_ids=stored.parent_context_event_ids,
                    causal_link_kind='tool_result' if tool else 'reply',
                )
                produced_event_ids.append(reply.event_id)
        if 'parent' in action.intended_recipients and 'parent' in getattr(self.port, 'presence_roster', {}):
            deliveries['parent'] = 'delivered'
            if hasattr(self.port, '_pending_tool_notes') and delivery_text:
                self.port._pending_tool_notes.append(f'孩子对爸爸说：「{delivery_text[:96]}」')
                del self.port._pending_tool_notes[:-3]

        addressing_mother = 'mother' in action.intended_recipients
        speaking_aloud = action.audience_scope == 'public_aloud' and action.operation == 'speak' and bool(utt_text)
        mother_hears = (
            self.port.caregiver is not None
            and getattr(self.port, 'mother_present', True)
            and (addressing_mother or speaking_aloud)
        )
        if mother_hears:
            deliveries['mother'] = 'delivered'
        # An overheard aside stays in the room. Pending speech leaves room for listening,
        # a directed address, or a follow-up linked to a real exposure.
        pending_speech = self.mother_speaking
        current_speech = self._mother_speech['event_id'] if pending_speech else None
        if mother_hears and not addressing_mother and self.stream_mother and not pending_speech:
            latest = self._latest_mother_speech(stored.actor_id, t_now)
            if latest is not None:
                exposed = self.store.cursors.get((stored.actor_id, latest.event_id), 0)
                if exposed < len(latest.payload_bytes.rstrip(b'\n')):
                    current_speech = latest.event_id
                    pending_speech = True
        follows_speech = (current_speech is not None and current_speech in stored.parent_context_event_ids
                          and self.store.cursors.get((stored.actor_id, current_speech), 0) > 0)
        if (offer is None and demonstration is None and mother_hears
                and (not pending_speech or addressing_mother or follows_speech)):
            if self.api_budget_calls > 0 and self.api_calls_used >= self.api_budget_calls:
                self.budget_exhausted = True
                jid = self.store.next_id('job')
                self.store.jobs[jid] = ProviderJob(
                    job_id=jid,
                    action_id=stored.action_id,
                    producer_id='mother',
                    status='budget_paused',
                    created_at=t_now,
                    available_at=t_now,
                    request_payload=dict(utt_text=utt_text),
                    error='api_budget_exhausted',
                )
            else:
                pkt, snap, perspective, trig = self._build_mother_packet_for_action(
                    utt_text=utt_text,
                    audience_scope=action.audience_scope,
                    utterance_bytes=payload_b,
                    references=action.references, parent_events=action.parent_context_event_ids,
                )
                produced_event_ids.extend(self._caregiver_turn(
                    pkt, snap, perspective, trig, stored=stored, references=action.references, latency_s=latency_s))

        updated_act = ActionRecord(**{
            **stored.__dict__,
            'delivery_receipts': tuple(sorted(deliveries.items())),
        })
        self.store.actions[stored.action_id] = updated_act
        return dict(
            action_id=stored.action_id,
            duplicate=False,
            dispatch_status='dispatched',
            delivery_receipts=deliveries,
            produced_event_ids=produced_event_ids,
            reference_bytes=sum(len(r.content_bytes()) for r in action.references),
        )

    # ------------------------------------------------------------------
    # 5. deliver_credit(engine, receipt) — Multi-decision trajectory credit
    # ------------------------------------------------------------------
    def deliver_credit(self, engine, receipt: CreditReceipt, *, deferred_decisions=()) -> list[dict]:
        """Deliver measured feedback from one settlement event to all eligible past decisions."""
        gp = getattr(getattr(engine, 'model', None), 'gaze_pointer', None)
        results: list[dict] = []
        target_ids = [d for d in receipt.related_decision_ids if d not in deferred_decisions]
        # Also include parent `out` decisions whose replies were consumed by this batch!
        seen = set(target_ids)
        feedback_ids = ()
        if receipt.consumption_ids and receipt.feedback_event_ids:
            # A reread can teach attention; only new incoming bytes credit their sender.
            wanted = set(receipt.consumption_ids)
            fresh = set()
            for read in reversed(self.store.consumptions):
                if read.consumption_id in wanted:
                    wanted.remove(read.consumption_id)
                    if read.observer_id == 'mengli' and read.first_exposure_or_revisit == 'first_exposure':
                        fresh.add(read.event_id)
                    if not wanted:
                        break
            feedback_ids = tuple(eid for eid in receipt.feedback_event_ids if eid in fresh)
        for eid in feedback_ids:
            ev = self.store.events.get(eid)
            if ev is None:
                continue
            for aid in ev.reply_to_action_ids:
                act = self.store.actions.get(aid)
                if act is not None and act.decision_id and act.decision_id not in seen and act.decision_id not in deferred_decisions:
                    seen.add(act.decision_id)
                    target_ids.append(act.decision_id)

        prior_receipt = self.store.credit_receipts.get(receipt.settlement_id)
        if prior_receipt is not None and prior_receipt.target_version == receipt.target_version:
            prior_return = prior_receipt.eligibility_refs.get('trajectory_return', {})
            if prior_receipt.application_status == 'applied' or 'return_clock' in prior_return:
                return [dict(decision_id=did, applied=False, application_status='duplicate_skipped')
                        for did in target_ids]

        trajectory = {}
        if gp is not None and hasattr(gp, 'settle_trajectory_credit'):
            trajectory = gp.settle_trajectory_credit(
                target_ids, settlement_id=receipt.settlement_id,
                measured_value=receipt.measured_value,
                evidence_kind=receipt.evidence_kind,
                target_version=receipt.target_version, discount=float(engine.gamma),
                **({'excluded_future_decisions': deferred_decisions} if deferred_decisions else {}))
            results = trajectory['decisions']
            for r in results:
                if r.get('applied') or r.get('application_status') == 'skipped_stale_policy_lag':
                    self.store.applied_credit_keys.add((receipt.settlement_id, r['decision_id'], 'gaze_pointer', receipt.target_version))
        else:
            for did in target_ids:
                key = (receipt.settlement_id, did, 'gaze_pointer', receipt.target_version)
                if key in self.store.applied_credit_keys:
                    r = dict(decision_id=did, applied=False, application_status='duplicate_skipped')
                elif gp is not None and hasattr(gp, 'settle_decision_credit'):
                    r = gp.settle_decision_credit(did, settlement_id=receipt.settlement_id,
                        measured_value=receipt.measured_value, evidence_kind=receipt.evidence_kind,
                        target_version=receipt.target_version)
                    if r.get('applied'):
                        self.store.applied_credit_keys.add(key)
                else:
                    r = dict(decision_id=did, applied=False, application_status='no_gaze_pointer')
                results.append(r)

        stored_receipt = CreditReceipt(**{
            **receipt.__dict__,
            'related_decision_ids': tuple(target_ids),
            'delivered_to': tuple(r.get('decision_id', '') for r in results if r.get('applied')),
            'application_status': 'applied' if trajectory.get('applied') or any(r.get('applied') for r in results) else 'recorded_only',
            'eligibility_refs': {**receipt.eligibility_refs, 'trajectory_return': {k:v for k,v in trajectory.items() if k != 'decisions'}},
        })
        self.store.credit_receipts[receipt.settlement_id] = stored_receipt
        return results

    def state_dict(self) -> dict[str, Any]:
        if self.mother_speaking:
            raise RuntimeError('finish the open caregiver speech before checkpointing')
        return dict(
            schema=1,
            default_budget_bytes=int(self.default_budget_bytes),
            api_budget_calls=int(self.api_budget_calls),
            api_calls_used=int(self.api_calls_used),
            defer_jobs=bool(self.defer_jobs),
            budget_exhausted=bool(self.budget_exhausted),
            **({'growth_world': self.growth.state_dict()} if self.growth is not None else {}),
            store=self.store.state_dict(),
        )

    def load_state_dict(self, state: dict[str, Any] | None, *, resume_growth_world: bool = True) -> None:
        if not isinstance(state, dict) or state.get('schema') != 1:
            return
        self.default_budget_bytes = int(state.get('default_budget_bytes', self.default_budget_bytes))
        self.api_budget_calls = int(state.get('api_budget_calls', self.api_budget_calls))
        self.api_calls_used = int(state.get('api_calls_used', 0))
        self.defer_jobs = bool(state.get('defer_jobs', self.defer_jobs))
        self.budget_exhausted = bool(state.get('budget_exhausted', False))
        self.store.load_state_dict(state.get('store'))
        saved_growth = state.get('growth_world')
        self.growth = None
        if saved_growth is not None:
            if resume_growth_world:
                from scripts.ib_local.growth_world import GrowthWorld
                self.growth = GrowthWorld(saved_growth)
            else:
                self.store.scene_scope = None
                self.store.shared_passage = None
                self.port.books.page.clear()
        if self.growth is not None and self.growth.gesture_demonstration is None:
            # Earlier growth checkpoints already carry the physical event and the outgoing reference.
            for eid in self.store.event_order:
                event = self.store.events[eid]
                if len(event.reply_to_action_ids) != 1:
                    continue
                self._mark_growth_gesture_response(event, self.store.actions.get(event.reply_to_action_ids[0]))
                if self.growth.gesture_demonstration is not None:
                    self.growth.gesture_witnessed = (
                        self.store.cursors.get(('mengli', eid)) == len(event.payload_bytes))
                    break
        for job in self.store.jobs.values():
            if job.status == 'in_flight':
                job.status = 'needs_reconciliation'
        self._last_monotonic = time.monotonic()
        self.sync_objects_from_port()
