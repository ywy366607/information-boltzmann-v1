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

import copy
from typing import Any

import time
import json
import os
from pathlib import Path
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
    EventWorldStore,
    MembraneBatch,
    MembraneSpan,
    ParticipantObject,
    ProviderJob,
    WorldEvent,
)
from scripts.ib_local.unified_world_port import parse_mother_direction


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
        self.budget_exhausted: bool = False
        self._last_monotonic = time.monotonic()
        self.outbox_journal = None
        self.sync_objects_from_port()

    def bind_outbox_journal(self, path):
        """Write-ahead external side effects; orphan requests require reconciliation."""
        self.outbox_journal = Path(path)
        self.outbox_journal.parent.mkdir(parents=True, exist_ok=True)
        if self.outbox_journal.exists():
            known = set(self.store.actions)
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
                description=str(meta.get('description', '')),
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

        # Poll existing inbox / participant queue into committed events.
        if hasattr(self.port, '_poll_inbox'):
            self.port._poll_inbox()
        while getattr(self.port, '_participant_queue', None):
            msg = self.port._participant_queue.popleft()
            speaker = str(msg.get('speaker') or '爸爸')
            text_s = str(msg.get('text') or '').strip()
            if not text_s:
                continue
            if 'parent' not in self.port.presence_roster:
                self.port.presence_roster['parent'] = dict(kind='parent', label=speaker, description='爸爸实时陪伴与对话')
                self.sync_objects_from_port()
            ev = self.commit_external_message(
                producer_id='parent',
                text=text_s,
                envelope_prefix=f'{speaker}：',
                audience_scope='public_room',
                available_at=t_now,
                causal_link_kind='autonomous',
            )
            arrived.append(ev.event_id)

        # Finalize any outbox jobs whose `available_at <= now` and have a staged payload.
        if complete_ready_jobs:
            for jid, job in list(self.store.jobs.items()):
                if job.status == 'pending' and float(job.available_at) <= t_now + 1e-9:
                    if job.result_event_id and job.result_event_id in self.store.events:
                        job.status = 'completed'
                        arrived.append(job.result_event_id)
        return arrived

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
    def visible_cues(self, observer_id: str = 'mengli', now: float | None = None) -> list[dict[str, Any]]:
        self.sync_objects_from_port()
        return self.store.visible_cues(observer_id=str(observer_id), now=self._now(now))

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

        # Explicit revisit events requested first, if any.
        for eid in plan.revisit_event_ids:
            if rem <= 0:
                stopped_by_budget = True
                break
            slice_b, span, _ = self.store.consume_span(
                observer_id, str(eid), rem,
                attention_decision_id=decision_id, now=t_now, revisit=True,
                base_global_offset=sum(len(c) for c in chunks),
            )
            if span is not None:
                chunks.append(slice_b)
                spans.append(span)
                rem -= len(slice_b)

        for oid in plan.selected_object_ids:
            if rem <= 0:
                stopped_by_budget = True
                break
            oid_s = str(oid)
            unread = self.store.unread_events_for(observer_id, oid_s, t_now)
            if unread:
                for ev in unread:
                    linked = [aid for aid in ev.reply_to_action_ids if aid in (exclusive_reply_actions or ())]
                    if linked:
                        if claimed_action is not None and claimed_action not in linked:
                            continue  # Leave the other action's bytes unread for its own settlement.
                        claimed_action = linked[0] if claimed_action is None else claimed_action
                    if rem <= 0:
                        stopped_by_budget = True
                        break
                    slice_b, span, _ = self.store.consume_span(
                        observer_id, ev.event_id, rem,
                        attention_decision_id=decision_id, now=t_now, revisit=False,
                        base_global_offset=sum(len(c) for c in chunks),
                    )
                    if span is not None:
                        chunks.append(slice_b)
                        spans.append(span)
                        rem -= len(slice_b)
            elif oid_s == 'book':
                # Passive reading from existing storybook on disk ONLY when MengLi chose `book`!
                if rem >= 8:
                    book_b = min(rem, int(budget))
                    resp_b, cont_b, info_b = self.port.take_ambient(
                        max(1, book_b // 2), max(1, book_b - max(1, book_b // 2)),
                    )
                    raw_b = bytes(np.concatenate((resp_b, cont_b)).astype(np.uint8, copy=False))
                    if raw_b:
                        self.store.book_page_version += 1
                        ev_book = WorldEvent(
                            event_id=self.store.next_id('event'),
                            producer_id='book',
                            addressee_ids=('mengli',),
                            audience_scope='book_page',
                            carrier='book',
                            created_at=t_now,
                            available_at=t_now,
                            source_version=int(self.store.book_page_version),
                            payload_bytes=raw_b,
                            payload_mask_spans=tuple(tuple(x) for x in info_b.get('envelope_mask_spans', ())),
                            metadata={k: info_b[k] for k in ('source', 'channel', 'source_transitions') if k in info_b},
                            envelope_prefix=('书页：' if getattr(self.port, 'envelope_tags', True) and chunks else ''),
                            causal_link_kind='book_page',
                        )
                        self.store.commit_event(ev_book)
                        slice_b, span, _ = self.store.consume_span(
                            observer_id, ev_book.event_id, rem,
                            attention_decision_id=decision_id, now=t_now, revisit=False,
                            base_global_offset=sum(len(c) for c in chunks),
                        )
                        if span is not None:
                            chunks.append(slice_b)
                            spans.append(span)
                            rem -= len(slice_b)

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
    def _build_mother_packet_for_action(self, *, utt_text: str, audience_scope: str, utterance_bytes: bytes | None = None) -> tuple[str, BodyMirrorSnapshot, str, str]:
        perspective = self.port._next_perspective_mode() if hasattr(self.port, '_next_perspective_mode') else 'book_only'
        include_book = bool(self.port.shared_page_bytes)
        snap = capture_body_mirror(
            getattr(self.port, '_engine_ref', None),
            utterance_bytes=utterance_bytes if utterance_bytes is not None else utt_text.encode('utf-8'),
            recent_book_bytes=(bytes(self.port.shared_page_bytes) if include_book else b''),
            recent_metal_g=getattr(self.port, 'recent_metal_g', ()),
        )
        trig = 'child_replied' if getattr(self.port, 'awaiting_reply_from', None) == 'mother' else 'child_spoke'
        extra_note = '；'.join(self.port._pending_tool_notes) if getattr(self.port, '_pending_tool_notes', None) else None
        if audience_scope == 'public_aloud':
            extra_note = ((extra_note + '；') if extra_note else '') + '孩子刚才出声自言自语（未专门叫你，在场听见）'
        pkt = format_caregiver_turn(
            snap,
            perspective_mode=perspective,
            trigger_kind=trig,
            extra_note=extra_note,
            send_target=('none' if audience_scope == 'public_aloud' else 'mother'),
            observe_target='mother',
            include_book_excerpt=include_book,
            allow_mother_directives=True,
            has_parent=('parent' in getattr(self.port, 'presence_roster', {})),
            prev_trace=(self.port.recent_traces[-1] if getattr(self.port, 'recent_traces', None) else None),
            turn_number=int(getattr(self.port, 'mother_turns', 0)),
        )
        return pkt, snap, perspective, trig

    def dispatch(
        self,
        action: ActionPlan,
        *,
        idempotency_key: str,
        now: float | None = None,
        latency_s: float = 0.0,
    ) -> dict[str, Any]:
        """Idempotently dispatch an action; objects decide autonomously whether to produce a new event."""
        t_now = self._now(now)
        aid = self.store.next_id('action')
        payload_b = bytes(action.payload_bytes or b'')
        utt_text = payload_b.decode('utf-8', 'replace') if payload_b else ''
        import hashlib
        p_hash = hashlib.sha256(payload_b).hexdigest()
        draft_rec = ActionRecord(
            action_id=aid,
            idempotency_key=str(idempotency_key),
            actor_id=str(action.actor_id),
            decision_id=str(action.decision_id or ''),
            parent_context_event_ids=tuple(str(x) for x in action.parent_context_event_ids),
            concern_id=action.concern_id,
            concern_version=int(action.concern_version),
            operation=str(action.operation),
            intended_recipients=tuple(str(x) for x in action.intended_recipients),
            audience_scope=str(action.audience_scope),
            payload_bytes=payload_b,
            payload_hash=p_hash,
            behavior_policy_version=int(action.policy_version),
            dispatched_at=t_now,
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
        deliveries: dict[str, str] = {}
        produced_event_ids: list[str] = []

        # 1) Private thought or wait: ZERO world exposure, ZERO API call.
        if action.operation in ('think', 'wait') or action.audience_scope == 'private_internal':
            return dict(
                action_id=stored.action_id,
                duplicate=False,
                dispatch_status='internal_only',
                delivery_receipts={},
                produced_event_ids=[],
            )

        # 2) Explicit book search / page turn.
        if action.operation == 'book_navigate' or 'book' in action.intended_recipients:
            q_txt = action.query_text or utt_text
            resp_b, cont_b, info_b = self.port._navigate_book(
                q_txt.encode('utf-8'), q_txt, min(512, self.default_budget_bytes // 2), min(512, self.default_budget_bytes // 2),
            )
            page_b = bytes(np.concatenate((resp_b, cont_b)).astype(np.uint8, copy=False))
            self.store.book_page_version += 1
            ev_b = self.commit_external_message(
                producer_id='book',
                text=page_b.decode('utf-8', 'ignore'),
                envelope_prefix=('书页：' if getattr(self.port, 'envelope_tags', True) else ''),
                audience_scope='book_page',
                available_at=t_now + float(latency_s),
                reply_to_action_ids=(stored.action_id,),
                in_reply_to_event_ids=action.parent_context_event_ids,
                causal_link_kind='book_page',
            )
            from dataclasses import replace
            ev_b = replace(ev_b, metadata={**ev_b.metadata, 'interaction_kind': 'book_search', 'query_text': q_txt})
            self.store.events[ev_b.event_id] = ev_b
            deliveries['book'] = 'delivered'
            produced_event_ids.append(ev_b.event_id)

        # 3) Tool invocation.
        for rid in action.intended_recipients:
            if rid.startswith('tool:') and hasattr(self.port, '_registered_tools'):
                tname = rid.split(':', 1)[1]
                fn = self.port._registered_tools.get(tname)
                if callable(fn):
                    out_txt = str(fn(action.query_text or utt_text)).strip()
                    ev_t = self.commit_external_message(
                        producer_id=rid,
                        text=out_txt,
                        envelope_prefix=f'[工具:{tname}] ',
                        audience_scope='tool_result',
                        available_at=t_now + float(latency_s),
                        reply_to_action_ids=(stored.action_id,),
                        in_reply_to_event_ids=action.parent_context_event_ids,
                        causal_link_kind='tool_result',
                    )
                    deliveries[rid] = 'delivered'
                    produced_event_ids.append(ev_t.event_id)

        # 4) Deliver speech to intended social recipients (or present listeners on public_aloud).
        if 'parent' in action.intended_recipients and 'parent' in getattr(self.port, 'presence_roster', {}):
            deliveries['parent'] = 'delivered'
            if hasattr(self.port, '_pending_tool_notes') and utt_text:
                self.port._pending_tool_notes.append(f'孩子对爸爸说：「{utt_text[:96]}」')
                del self.port._pending_tool_notes[:-3]

        mother_hears = (
            self.port.caregiver is not None
            and getattr(self.port, 'mother_present', True)
            and (
                'mother' in action.intended_recipients
                or (action.audience_scope == 'public_aloud' and action.operation == 'speak' and bool(utt_text))
            )
        )
        if mother_hears:
            deliveries['mother'] = 'delivered'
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
                )
                plan = self.port.care_plan_tracker.current_plan()
                turn = self.port.mother_transcript[-2 * self.port.history:] + [('child', pkt)]
                if hasattr(self.port.caregiver, 'begin_turn'):
                    self.port.caregiver.begin_turn(
                        caregiver='mother', plan=plan, cycle=int(getattr(self.port, '_cycle_hint', 0) or self.store.clocks.body_seq),
                        response_bytes=self.default_budget_bytes,
                    )
                jid = self.store.next_id('job')
                job = ProviderJob(job_id=jid, action_id=stored.action_id, producer_id='mother',
                                  status='in_flight', created_at=t_now, available_at=t_now,
                                  request_payload=dict(turn=turn), provider_request_id=stored.idempotency_key)
                self.store.jobs[jid] = job
                self.api_calls_used += 1
                self._journal('request', stored.action_id, idempotency_key=stored.idempotency_key, turn=turn)
                try:
                    raw_reply = self.port.caregiver.reply(turn)
                except Exception as exc:
                    job.status = 'needs_reconciliation'
                    job.error = str(exc)
                    raise
                self._journal('result', stored.action_id, raw_reply=str(raw_reply))
                job.status = 'completed'
                t_now = self._now()
                self.port.mother_transcript = (turn + [('mother', str(raw_reply).strip())])[-2 * self.port.history:]
                if hasattr(self.port.caregiver, 'commit_turn'):
                    self.port.caregiver.commit_turn()
                m_out, m_query, clean_reply = parse_mother_direction(str(raw_reply))

                ev_m = None
                if m_out == 'none' or (not clean_reply and m_out != 'book'):
                    # Mother chooses `@安静陪伴`: zero spoken event produced, Mother stays quietly present!
                    self.port.mother_turns += 1
                    self.port.mother_quiet_turns += 1
                elif m_out == 'book' and m_query:
                    resp_b, cont_b, _ = self.port._navigate_book(m_query.encode('utf-8'), m_query, 256, 256)
                    page_txt = (bytes(resp_b) + bytes(cont_b)).decode('utf-8', 'replace')
                    self.port.mother_turns += 1
                    self.port.mother_book_turns += 1
                    # A page remains a book event even when Mother requested it.
                    ev_book = self.commit_external_message(
                        producer_id='book', text=page_txt,
                        envelope_prefix=('书页：' if getattr(self.port, 'envelope_tags', True) else ''),
                        addressee_ids=('mengli',), audience_scope='directed_public',
                        available_at=t_now + float(latency_s),
                        reply_to_action_ids=(stored.action_id,),
                        in_reply_to_event_ids=action.parent_context_event_ids,
                        causal_link_kind='mediated_book_navigation')
                    ev_m = ev_book
                    if clean_reply:
                        ev_m = self.commit_external_message(
                            producer_id='mother', text=clean_reply,
                            envelope_prefix=('妈妈：' if getattr(self.port, 'envelope_tags', True) else ''),
                            addressee_ids=('mengli',), audience_scope='directed_public',
                            available_at=t_now + float(latency_s),
                            reply_to_action_ids=(stored.action_id,),
                            in_reply_to_event_ids=action.parent_context_event_ids,
                            causal_link_kind='reply')
                elif clean_reply:
                    self.port.mother_turns += 1
                    ev_m = self.commit_external_message(
                        producer_id='mother',
                        text=clean_reply,
                        envelope_prefix=('妈妈：' if getattr(self.port, 'envelope_tags', True) else ''),
                        addressee_ids=('mengli',),
                        audience_scope='directed_public',
                        available_at=t_now + float(latency_s),
                        reply_to_action_ids=(stored.action_id,),
                        in_reply_to_event_ids=action.parent_context_event_ids,
                        causal_link_kind='clarification' if ('?' in clean_reply or '？' in clean_reply or '吗' in clean_reply) else 'reply',
                    )
                from dataclasses import replace
                usage = (getattr(self.port.caregiver, 'last_telemetry', None) or {}).get('api_usage') or {}
                meta = dict(perspective_mode=perspective, trigger_kind=trig,
                            care_stage=self.port.care_plan_tracker.stage, care_plan_version=plan['version'],
                            mirror_excerpt=snap.stumble_excerpt if perspective == 'mirror_visible' else '',
                            book_excerpt=snap.book_excerpt,
                            caregiver_cache_hit_tokens=usage.get('cache_hit_tokens'),
                            caregiver_cache_miss_tokens=usage.get('cache_miss_tokens'),
                            caregiver_prompt_tokens=usage.get('prompt_tokens'))
                if perspective == 'mirror_visible':
                    self.port.mirror_visible_turns += 1
                else:
                    self.port.book_only_turns += 1
                self._last_dispatch_metadata = meta
                if ev_m is not None:
                    ev_m = replace(ev_m, metadata=meta)
                    self.store.events[ev_m.event_id] = ev_m
                self.port.care_plan_tracker.observe_turn(utterance_kind=snap.utterance_kind,
                    metal_g=None, turn_index=self.port.mother_turns)
                self.port.turns_since_reflection += 1
                self.port._event_completed_mother = int(getattr(self.port, '_event_completed_mother', 0)) + 1
                if ev_m is not None:
                    self.store.jobs[jid] = ProviderJob(
                        job_id=jid,
                        action_id=stored.action_id,
                        producer_id='mother',
                        status=('pending' if (self.defer_jobs or latency_s > 0.0) else 'completed'),
                        created_at=t_now,
                        available_at=ev_m.available_at,
                        result_event_id=ev_m.event_id,
                    )
                    if not self.defer_jobs and latency_s <= 0.0:
                        produced_event_ids.append(ev_m.event_id)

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
        )

    # ------------------------------------------------------------------
    # 5. deliver_credit(engine, receipt) — Multi-decision trajectory credit
    # ------------------------------------------------------------------
    def deliver_credit(self, engine, receipt: CreditReceipt) -> list[dict]:
        """Deliver measured feedback from one settlement event to all eligible past decisions."""
        gp = getattr(getattr(engine, 'model', None), 'gaze_pointer', None)
        results: list[dict] = []
        target_ids = list(receipt.related_decision_ids)
        # Also include parent `out` decisions whose replies were consumed by this batch!
        seen = set(target_ids)
        for eid in receipt.feedback_event_ids:
            ev = self.store.events.get(eid)
            if ev is None:
                continue
            for aid in ev.reply_to_action_ids:
                act = self.store.actions.get(aid)
                if act is not None and act.decision_id and act.decision_id not in seen:
                    seen.add(act.decision_id)
                    target_ids.append(act.decision_id)

        for did in target_ids:
            credit_key = (receipt.settlement_id, did, 'gaze_pointer', receipt.target_version)
            if credit_key in self.store.applied_credit_keys:
                results.append(dict(decision_id=did, applied=False, application_status='duplicate_skipped'))
                continue
            if gp is not None and hasattr(gp, 'settle_decision_credit'):
                r = gp.settle_decision_credit(
                    did,
                    settlement_id=receipt.settlement_id,
                    measured_value=receipt.measured_value,
                    evidence_kind=receipt.evidence_kind,
                    target_version=receipt.target_version,
                )
            else:
                r = dict(decision_id=did, applied=False, application_status='no_gaze_pointer')
            if r.get('applied') or r.get('application_status') == 'skipped_stale_policy_lag':
                self.store.applied_credit_keys.add(credit_key)
            results.append(r)

        stored_receipt = CreditReceipt(**{
            **receipt.__dict__,
            'related_decision_ids': tuple(target_ids),
            'delivered_to': tuple(r.get('decision_id', '') for r in results if r.get('applied')),
            'application_status': 'applied' if any(r.get('applied') for r in results) else 'recorded_only',
        })
        self.store.credit_receipts[receipt.settlement_id] = stored_receipt
        return results

    def state_dict(self) -> dict[str, Any]:
        return dict(
            schema=1,
            default_budget_bytes=int(self.default_budget_bytes),
            api_budget_calls=int(self.api_budget_calls),
            api_calls_used=int(self.api_calls_used),
            defer_jobs=bool(self.defer_jobs),
            budget_exhausted=bool(self.budget_exhausted),
            store=self.store.state_dict(),
        )

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict) or state.get('schema') != 1:
            return
        self.default_budget_bytes = int(state.get('default_budget_bytes', self.default_budget_bytes))
        self.api_budget_calls = int(state.get('api_budget_calls', self.api_budget_calls))
        self.api_calls_used = int(state.get('api_calls_used', 0))
        self.defer_jobs = bool(state.get('defer_jobs', self.defer_jobs))
        self.budget_exhausted = bool(state.get('budget_exhausted', False))
        self.store.load_state_dict(state.get('store'))
        for job in self.store.jobs.values():
            if job.status == 'in_flight':
                job.status = 'needs_reconciliation'
        self._last_monotonic = time.monotonic()
        self.sync_objects_from_port()
