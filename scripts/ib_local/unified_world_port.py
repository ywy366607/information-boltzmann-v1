"""Single unified UTF-8 world interaction port for MengLi.

Keeps MengLi's body strictly single-ported (1 UTF-8 input/output byte stream,
zero per-participant neural heads or extra gradient ports) while multiplexing
multiple world-side channels cleanly:

  1. ``LiveParticipantChannel`` — live human parent or guest input (immediate
     preemption via in-process queue or append-only JSONL inbox file). Recorded
     into the existing DSH Mother session as ``actual_parent_care`` observations
     so Mother remembers who spoke without ever fabricating it as her own words.
  2. ``ToolChannel`` — pluggable tool demonstrations or tool invocations
     returning ``[工具:名称]`` observation bytes through the same UTF-8 stream.
  3. ``DshMirrorCaregiverChannel`` — wraps the EXISTING ``FamilyCaregiver`` /
     ``DshMother`` session (never a second parallel Mother), firing on
     contingent ALIF spikes with cooldown, alternating ``mirror_visible`` and
     ``book_only`` perspectives, and keeping ``system_prompt`` + prior prefix
     100% immutable for high DeepSeek server-side KV prompt-cache hit rates.
  4. ``StorybookChannel`` — high-throughput local reading (``take_ambient`` at
     0 API calls for 1600B H-Net calm flow, plus fast local fallback on
     cooldown spikes), with optional sidecar Chinese corpus interleaving that
     never disturbs inherited English ``NaturalTextWorld`` addresses.
"""
from __future__ import annotations

from collections import deque
import copy
import json
import math
from pathlib import Path
import re
from typing import Callable

import numpy as np

from scripts.ib_local.body_mirror import (
    AdaptiveCarePlanTracker,
    CARE_REFLECTION_FORMAT,
    STAGE_INFANT,
    build_five_element_reflection_dossier,
    build_learning_trace,
    classify_utterance,
    clean_utf8_excerpt,
    parse_mother_reflection,
)
from scripts.ib_local.world_books import WorldBooks
from scripts.ib_local.world_dialogue import parse_mother_direction as parse_mother_direction
from scripts.ib_local.world_port_checkpoint import WorldPortCheckpoint, activity_counters
from scripts.ib_local.world_streams import MultiSourceEventStream, PrivateReading

ObservationalDialogueStream = MultiSourceEventStream


def _scheduled_fraction(index: int, ratio: float) -> bool:
    return math.floor((index + 1) * ratio + 1e-12) > math.floor(index * ratio + 1e-12)


class UnifiedWorldPort(WorldPortCheckpoint):
    """Unified world-side multiplexer over a single UTF-8 body boundary."""

    def __init__(
        self,
        base,
        *,
        caregiver=None,
        history: int = 8,
        ambient_policy: str = 'reply',
        mother_cooldown: int = 3,
        mother_max_gap: int = 8,
        mirror_ratio: float = 0.7,
        auto_commit: bool = False,
        inbox_path: str | Path | None = None,
        sidecar_corpus: str | Path | None = None,
        sidecar_mix_ratio: float = 0.0,
        english_corpus: str | Path | None = None,
        separate_bookmarks: bool = False,
        dialogue_demo_corpus: str | Path | None = None,
        dialogue_demo_ratio: float = 0.0,
        initial_stage: str = STAGE_INFANT,
        user_plan_text: str | None = None,
        respond_on_child_speech: bool = True,
    ):
        if type(history) is not int or not 1 <= history <= 32:
            raise ValueError('mother context history must lie in [1, 32]')
        if ambient_policy not in ('reply', 'quiet'):
            raise ValueError('unknown ambient navigation policy')
        if mother_cooldown < 0 or mother_max_gap < 1:
            raise ValueError('mother_cooldown >= 0 and mother_max_gap >= 1 required')
        if not (0.0 <= float(mirror_ratio) <= 1.0):
            raise ValueError('mirror_ratio must lie in [0, 1]')
        if not (0.0 <= float(sidecar_mix_ratio) <= 1.0):
            raise ValueError('sidecar_mix_ratio must lie in [0, 1]')
        if not (0.0 <= float(dialogue_demo_ratio) <= 1.0):
            raise ValueError('dialogue_demo_ratio must lie in [0, 1]')

        self.base = base
        self.caregiver = caregiver
        self.history = int(history)
        self.ambient_policy = ambient_policy
        self.mother_cooldown = int(mother_cooldown)
        self.mother_max_gap = int(mother_max_gap)
        self.mirror_ratio = float(mirror_ratio)
        self.auto_commit = bool(auto_commit)
        self.inbox_path = None if inbox_path is None else Path(inbox_path)
        self.inbox_offset = 0
        self.sidecar_mix_ratio = float(sidecar_mix_ratio) if sidecar_corpus is not None else 0.0
        self.books = WorldBooks(base, english_corpus=english_corpus, chinese_corpus=sidecar_corpus)
        self.dialogue_demo_ratio = float(dialogue_demo_ratio) if dialogue_demo_corpus is not None else 0.0
        self.dialogue_demo = (
            None if dialogue_demo_corpus is None else MultiSourceEventStream(dialogue_demo_corpus)
        )
        self.dialogue_reads = 0
        self.event_ledger: list[dict] = []
        self.event_ledger_cap: int = 64
        # Open Yoneda / Presence Roster & Membrane protocol settings:
        #   - Any external object (person, tool, book) can join/leave dynamically.
        #   - Every incoming Membrane slice can carry an explicit source envelope
        #     (`[来自:妈妈]`, `[来自:书页]`, `[来自:工具:...]`) so MengLi learns
        #     each black-box object purely through its interaction morphisms.
        #   - When Mother is present, active speech (`spoke == True`) is NEVER
        #     silently dropped to unrelated book pages by quiet-checkin cooldown.
        self.private_reading = (PrivateReading(self.english_sidecar, reunion_pending=caregiver is not None)
                                if separate_bookmarks else None)
        self.mother_present = (caregiver is not None)
        self.respond_on_child_speech = bool(respond_on_child_speech)
        self.envelope_tags = True
        self.presence_roster: dict[str, dict] = {'book': dict(kind='book', label='书页', description='阅读与检索书页')}
        if caregiver is not None:
            self.presence_roster['mother'] = dict(kind='caregiver', label='妈妈', description='陪读、回应与讲解')
        self.active_floor: str = 'book'
        self.active_interlocutor: str | None = ('mother' if caregiver is not None else None)
        self.awaiting_reply_from: str | None = None
        self.pending_social_followup: bool = False
        self.pure_social_replies: bool = True
        self.teaching_expectations: list[dict] = []
        self.mother_return_at_elapsed: float | None = None
        self._diet_weights: dict[str, float] | None = None
        self.turns_since_name_call: int = 3
        self.recent_mother_openings: list[str] = []
        self._roster_dirty_notice: str | None = None
        self._object_handlers: dict[str, Callable[[str], str]] = {}

        # Clean DSH-aligned caregiver transcript (updated ONLY on actual Mother/Parent turns).
        self.mother_transcript: list[tuple[str, str]] = []
        self.care_plan_tracker = AdaptiveCarePlanTracker(
            initial_stage=initial_stage,
            user_plan_text=user_plan_text,
        )

        # Scheduling & channel state.
        self.ambient_reads = 0
        self.sidecar_reads = 0
        self.spike_turns = 0
        self.spikes_since_mother = int(mother_max_gap)  # eligible on first quiet pause if desired
        self.quiet_spikes_since_mother = 0
        self.mother_turns = 0
        self.mother_proactive_turns = 0
        self.mother_responsive_turns = 0
        self.book_navigation_turns = 0
        self.explicit_addressed_turns = 0
        self.mirror_visible_turns = 0
        self.book_only_turns = 0
        self.parent_turns = 0
        self.tool_turns = 0
        self.ambient_fallback_turns = 0
        self.self_evolution_turns = 0
        self.inner_monologue_turns = 0
        self.mother_quiet_turns = 0
        self.mother_book_turns = 0
        self.recent_metal_g: list[float] = []
        self.mirror_g: list[float] = []
        self.book_only_g: list[float] = []
        self.recent_stumbles: list[str] = []
        self.recent_traces: list[dict] = []
        self.reflections_done = 0
        self.turns_since_reflection = 0

        self._participant_queue: deque[dict] = deque()
        self._tool_demo_queue: deque[dict] = deque()
        self._pending_tool_notes: list[str] = []
        self._pending_commit: dict | None = None
        self._force_next_mother = False
        self._engine_ref = None
        self._cycle_hint = 0
        self.event_world_v21 = None

        # Preserve compatibility with code inspecting `world.mother`.
        self.mother = caregiver

    def attach_event_world_v21(self, adapter=None):
        """Attach an event-driven v21 `EventWorldAdapter` onto this unified port."""
        from scripts.ib_local.event_world_adapter import EventWorldAdapter
        if adapter is not None:
            self.event_world_v21 = adapter
        elif self.event_world_v21 is None:
            self.event_world_v21 = EventWorldAdapter(self)
        return self.event_world_v21

    def __getattr__(self, name: str):
        return getattr(self.__dict__['base'], name)

    def attach_engine(self, engine) -> None:
        """Bind a read-only engine reference for third-person bodily mirroring & GazeObjectPointer."""
        self._engine_ref = engine
        if getattr(self, '_deferred_gaze_state', None) is not None:
            from scripts.ib_local import gaze_pointer as _gp
            if _gp.enabled(engine):
                pointer = engine.model.gaze_pointer
                if not pointer.__dict__.get('_body_checkpoint_owned', False):
                    pointer.load_dynamic_state(self._deferred_gaze_state)
                self._deferred_gaze_state = None

    def _gaze_pointer(self):
        from scripts.ib_local import gaze_pointer as _gp
        return self._engine_ref.model.gaze_pointer if _gp.enabled(self._engine_ref) else None

    def _gaze_candidates(self, *, child_vocal: bool = True) -> list[tuple[str, bytes]]:
        # During silent reading, respect `mother_cooldown` so Mother lets MengLi read quietly
        # instead of monologuing every 15s; when MengLi speaks (`child_vocal=True`), Mother is always responsive.
        quiet_mother_cooldown = (
            (not child_vocal)
            and self.mother_cooldown > 0
            and self.spikes_since_mother < self.mother_cooldown
            and self.awaiting_reply_from != 'mother'
        )
        out: list[tuple[str, bytes]] = []
        for oid, meta in self.presence_roster.items():
            if oid == 'mother' and quiet_mother_cooldown:
                continue
            intro = f'[来自:{meta.get("label", oid)}] {meta.get("description", "")}'.encode('utf-8')
            out.append((oid, intro))
        if not out:
            for oid, meta in self.presence_roster.items():
                intro = f'[来自:{meta.get("label", oid)}] {meta.get("description", "")}'.encode('utf-8')
                out.append((oid, intro))
        return out

    def prepare_gaze_candidates(self, utterance: bytes) -> tuple[list[tuple[str, bytes]] | None, dict]:
        """Pre-world hook for `world_cycle_step`: return `(candidates, meta)` if GazePointer should choose target.

        Returns `(None, meta)` if a live external preemption (Dad inbox / tool demo),
        explicit `@target`, legacy `[tool:...]`, or forced Mother turn already determines the target.
        """
        self._poll_inbox()
        utterance_bytes = bytes(utterance) if utterance else b''
        child_clean = clean_utf8_excerpt(utterance_bytes, max_chars=180)
        child_vocal = (classify_utterance(utterance_bytes)['kind'] != 'silent')
        if (
            self._participant_queue
            or self._tool_demo_queue
            or self._force_next_mother
            or self._parse_explicit_target(child_clean) is not None
            or self._match_registered_tool(child_clean) is not None
        ):
            return None, dict(overridden=True)
        alif_st = getattr(self._engine_ref, 'alif_executive_state', None) or {}
        nll_ema = float(alif_st.get('nll_ema', 0.0) or 0.0)
        nll_last = float(alif_st.get('last_piece_nll', 0.0) or 0.0)
        nll_norm = (nll_last - nll_ema) if (nll_ema > 0.0 and nll_last > 0.0) else 0.0
        return self._gaze_candidates(child_vocal=child_vocal), dict(
            stumble_ratio=self._current_stumble_ratio(),
            nll_norm=nll_norm,
            last_speaker=self.active_interlocutor,
            awaiting_from=self.awaiting_reply_from,
        )

    def _observe_gaze_object(self, obj_id: str, raw_bytes: bytes, *, fuse_body_state: bool = True) -> None:
        gp = self._gaze_pointer()
        if gp is not None and raw_bytes:
            gp.observe_object(self._engine_ref, obj_id, raw_bytes, fuse_body_state=fuse_body_state)

    def set_cycle_hint(self, cycle: int) -> None:
        self._cycle_hint = int(cycle)

    def set_user_plan(self, text: str | None) -> dict:
        return self.care_plan_tracker.set_user_plan(text, turn_index=self.mother_turns)

    def force_next_mother(self) -> None:
        self._force_next_mother = True

    def has_pending_interrupt(self) -> bool:
        """Return True if an external human/tool event or open Social Floor awaits MengLi's immediate turn.

        Real-world turn-taking physics:
          - If Dad/guest speaks (inbox/queue) or a tool demo arrives, MengLi hears it immediately
            instead of waiting through 3-6KB of unrelated calm reading.
          - If Mother or Dad just spoke/asked (`awaiting_reply_from is not None`), MengLi gets her
            immediate reply turn BEFORE unrelated storybook pages wash out working memory.
        """
        self._poll_inbox()
        if getattr(self, 'event_world_v21', None) is not None:
            return bool(self._participant_queue or self._tool_demo_queue)
        return bool(
            self._participant_queue
            or self._tool_demo_queue
            or self.awaiting_reply_from is not None
        )

    def has_followup_opportunity(self) -> bool:
        """Return True when Mother just responded aloud or chose `@安静陪伴`, offering an immediate reply turn."""
        if getattr(self, 'event_world_v21', None) is not None:
            return False
        return bool(self.pending_social_followup)

    def diet_policy_summary(self) -> dict:
        """Return simplex-normalized multi-source reading/dialogue diet weights and mirror ratio."""
        if isinstance(getattr(self, '_diet_weights', None), dict):
            w = self._diet_weights
            e = float(w.get('english', 0.0))
            c = float(w.get('chinese', 0.0))
            d = float(w.get('dialogue', 0.0))
        else:
            d = float(self.dialogue_demo_ratio) if self.dialogue_demo is not None else 0.0
            reading = max(0.0, 1.0 - d)
            c = reading * (float(self.sidecar_mix_ratio) if self.sidecar is not None else 0.0)
            e = reading - c
        tot = e + c + d
        if tot <= 0.0:
            e, c, d = 1.0, 0.0, 0.0
        else:
            e, c, d = e / tot, c / tot, d / tot
        return dict(
            english_weight=round(e, 4),
            chinese_weight=round(c, 4),
            dialogue_weight=round(d, 4),
            mirror_ratio=round(float(self.mirror_ratio), 4),
            has_chinese_sidecar=(self.sidecar is not None),
            has_dialogue_corpus=(self.dialogue_demo is not None),
        )

    def advance_scene(self, elapsed_seconds: float, *, accompany_minutes: float,
                      solo_minutes: float) -> list[str]:
        """Apply world time once before the body's turn, including a caregiver's own opening."""
        if self.caregiver is None:
            return []
        notices = []
        if accompany_minutes > 0 and solo_minutes > 0:
            phase = elapsed_seconds % (60 * (accompany_minutes + solo_minutes))
            accompany = phase < 60 * accompany_minutes
            if accompany and not self.mother_present:
                self.join_mother()
                notices.append('Mother joined co-reading')
            elif not accompany and self.mother_present and self.awaiting_reply_from != 'mother':
                self.leave_scene('mother')
                notices.append('Mother stepped away for solo reading')
        if self.maybe_auto_return_mother(elapsed_seconds):
            notices.append('Mother returned on schedule')
        if self.private_reading is not None and self.event_world_v21 is not None:
            self.event_world_v21.open_reading_reunion()
        if self.event_world_v21 is not None and self.event_world_v21.growth is not None:
            self.event_world_v21.open_growth_conversation()
        return notices

    def maybe_auto_return_mother(self, elapsed_seconds: float) -> bool:
        """Return Mother to the Umwelt automatically when her scheduled solo interval expires."""
        if (
            not self.mother_present
            and self.mother_return_at_elapsed is not None
            and float(elapsed_seconds) >= float(self.mother_return_at_elapsed)
            and self.caregiver is not None
        ):
            self.join_mother()
            self.mother_return_at_elapsed = None
            return True
        return False

    def enqueue_participant(self, text: str, *, speaker: str = '爸爸', role: str = 'parent') -> None:
        """Queue a live human parent or guest utterance for immediate preemption."""
        cleaned = str(text).strip()
        if not cleaned:
            raise ValueError('participant text must be non-empty')
        self._participant_queue.append(dict(speaker=str(speaker).strip() or '爸爸',
                                            role=str(role), text=cleaned))

    def enqueue_tool_demo(self, tool_name: str, output: str) -> None:
        """Queue a caregiver/system tool demonstration delivered on the same byte port."""
        cleaned = str(output).strip()
        if not cleaned:
            raise ValueError('tool output must be non-empty')
        self._tool_demo_queue.append(dict(tool_name=str(tool_name).strip() or '工具', output=cleaned))

    def register_tool(self, name: str, fn: Callable[[str], str], *, description: str = '工具调用') -> None:
        """Register a world-side tool callable via `[tool:<name> <arg>]` or `@工具:<name> <arg>`."""
        key = str(name).strip().lower()
        if not key or not callable(fn):
            raise ValueError('tool requires a non-empty name and callable')
        self._mount_handler(f'tool:{key}', fn, kind='tool', label=f'工具:{key}', description=description)

    def register_object(self, obj_id: str, handler: Callable[[str], str], *,
                        label: str | None = None, description: str = '外部交互对象') -> None:
        key = str(obj_id).strip().lower()
        if not key or not callable(handler):
            raise ValueError('object requires a non-empty id and callable handler')
        self._mount_handler(key, handler, kind='object', label=label or key, description=description)

    def _mount_handler(self, identity, handler, **metadata):
        self._object_handlers[identity] = handler
        self.presence_roster[identity] = metadata
        self._roster_dirty_notice = self._format_roster_notice()

    def handler_for(self, identity):
        return self._object_handlers.get(identity)

    def incoming_messages(self):
        """Drain arrived inbox items after the consumer commits each event."""
        self._poll_inbox()
        for queue in (self._participant_queue, self._tool_demo_queue):
            while queue:
                item = queue[0]
                if queue is self._participant_queue:
                    identity, label, body = 'parent', item['speaker'], item['text']
                    meta = dict(kind='parent', label=label, description='爸爸实时陪伴与对话')
                    prefix = f'{label}：'
                else:
                    label, body = item['tool_name'], item['output']
                    identity = f'tool:{label.lower()}'
                    meta = dict(kind='tool', label=f'工具:{label}', description='工具示范')
                    prefix = f'[工具:{label}] '
                if identity not in self.presence_roster:
                    self.presence_roster[identity] = meta
                    self._roster_dirty_notice = self._format_roster_notice()
                yield dict(producer_id=identity, text=body, envelope_prefix=prefix)
                queue.popleft()

    def leave_scene(self, obj_id: str) -> None:
        """Remove an object or caregiver from the active Umwelt presence roster."""
        key = str(obj_id).strip().lower()
        if key == 'mother':
            if self.separate_bookmarks and self.mother_present and self.caregiver is not None:
                self.private_reading.advance()
            self.mother_present = False
            self.presence_roster.pop('mother', None)
            if self.active_interlocutor == 'mother':
                self.active_interlocutor = None
            if self.awaiting_reply_from == 'mother':
                self.awaiting_reply_from = None
            if self.active_floor == 'mother':
                self.active_floor = 'book'
        else:
            self._object_handlers.pop(key, None)
            self.presence_roster.pop(key, None)
            if self.active_interlocutor == key:
                self.active_interlocutor = ('mother' if self.mother_present else None)
        self._roster_dirty_notice = self._format_roster_notice()

    @property
    def separate_bookmarks(self) -> bool:
        return self.private_reading is not None

    def join_mother(self) -> None:
        """Bring Mother back into the active Umwelt presence roster."""
        if self.caregiver is None:
            raise ValueError('no caregiver configured')
        if self.separate_bookmarks and not self.mother_present:
            self.private_reading.reunion_pending = True
        self.mother_present = True
        self.presence_roster['mother'] = dict(kind='caregiver', label='妈妈', description='陪读、回应与讲解')
        if self.active_interlocutor is None:
            self.active_interlocutor = 'mother'
        self._roster_dirty_notice = self._format_roster_notice()

    def _format_roster_notice(self) -> str:
        items = []
        for meta in self.presence_roster.values():
            desc = str(meta.get('description') or '').strip()
            items.append(f'{meta["label"]}({desc})' if desc else str(meta['label']))
        return '[在场] ' + '；'.join(items)

    def _parse_explicit_target(self, child_text: str) -> tuple[str, str] | None:
        """Parse optional explicit addressing (`@妈妈`, `@书页`, `@工具:calc`, `@obj_id`) from MengLi's stream."""
        if not child_text:
            return None
        m_tool = re.match(r'^\s*@(?:工具|tool)[:：]([^\s:：]+)(?:[:：]\s*|\s+)?(.*)$', child_text, re.IGNORECASE)
        if m_tool:
            tname = m_tool.group(1).strip().lower()
            if self.handler_for(f'tool:{tname}') is not None:
                return f'tool:{tname}', (m_tool.group(2) or '').strip()
        m = re.match(r'^\s*@([^\s:：]+)(?:[:：]\s*|\s+)?(.*)$', child_text)
        if not m:
            return None
        raw_target = m.group(1).strip()
        payload = (m.group(2) or '').strip()
        low = raw_target.lower()
        if low in ('书页', '书', 'book', 'text'):
            return 'book', payload
        if low in ('妈妈', 'mother', 'mama'):
            return 'mother', payload
        if low in ('爸爸', 'parent', 'dad'):
            return 'parent', payload
        if self.handler_for(f'tool:{low}') is not None:
            return f'tool:{low}', payload
        if self.handler_for(low) is not None:
            return low, payload
        for oid, meta in self.presence_roster.items():
            if meta.get('label', '').lower() == low:
                return oid, payload
        return None

    def _poll_inbox(self) -> None:
        if self.inbox_path is None or not self.inbox_path.exists():
            return
        size = self.inbox_path.stat().st_size
        if size <= self.inbox_offset:
            return
        with self.inbox_path.open('rb') as f:
            f.seek(self.inbox_offset)
            chunk = f.read()
        self.inbox_offset += len(chunk)
        for line in chunk.decode('utf-8', 'replace').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self.enqueue_participant(line, speaker='爸爸', role='parent')
                continue
            kind = msg.get('kind', 'participant')
            if kind == 'care_plan':
                self.set_user_plan(msg.get('text'))
            elif kind == 'tool_demo' and msg.get('output'):
                self.enqueue_tool_demo(msg.get('tool_name', '工具'), msg['output'])
            elif msg.get('text'):
                self.enqueue_participant(
                    msg['text'],
                    speaker=msg.get('speaker', '爸爸'),
                    role=msg.get('role', 'parent'),
                )

    @property
    def shared_page_bytes(self):
        return self.books.page

    @shared_page_bytes.setter
    def shared_page_bytes(self, value):
        self.books.page[:] = value

    @property
    def shared_page_cap(self):
        return self.books.page_cap

    @property
    def last_book_source(self):
        return self.books.source

    @property
    def english_sidecar(self):
        return self.books.english

    @property
    def sidecar(self):
        return self.books.chinese

    def _use_sidecar_now(self) -> bool:
        if self.sidecar is None or self.sidecar_mix_ratio <= 0.0:
            return False
        return _scheduled_fraction(self.ambient_reads, self.sidecar_mix_ratio)

    def _use_dialogue_demo_now(self) -> bool:
        if self.dialogue_demo is None or self.dialogue_demo_ratio <= 0.0:
            return False
        return _scheduled_fraction(self.ambient_reads, self.dialogue_demo_ratio)

    def _next_perspective_mode(self) -> str:
        """Deterministically allocate the configured share of mirrored turns."""
        return 'mirror_visible' if _scheduled_fraction(self.mother_turns, self.mirror_ratio) else 'book_only'

    def _finalize_membrane_event(
        self,
        info: dict,
        *,
        speaker_id: str,
        addressee_id: str,
        is_action_consequence: bool,
        source_transitions: list[dict],
        record_ledger: bool = True,
    ) -> dict:
        """Attach the canonical 5-part Membrane event contract & persist a compact ledger entry."""
        out = dict(info)
        norm_trans = [
            dict(
                offset=int(tr['offset']),
                speaker_id=str(tr['speaker_id']),
                addressee_id=str(tr['addressee_id']),
                mask_start=int(tr.get('mask_start', tr['offset'])),
                mask_end=int(tr.get('mask_end', tr['offset'])),
            )
            for tr in source_transitions
        ]
        out['event_schema'] = 1
        out['speaker_id'] = str(speaker_id)
        out['addressee_id'] = str(addressee_id)
        out['is_action_consequence'] = bool(is_action_consequence)
        out['source_transitions'] = norm_trans
        if not out.get('envelope_mask_spans'):
            derived_spans = [
                (int(tr['mask_start']), int(tr['mask_end']))
                for tr in norm_trans
                if int(tr['mask_end']) > int(tr['mask_start'])
            ]
            if derived_spans:
                out['envelope_mask_spans'] = derived_spans
        if record_ledger:
            entry = dict(
                event_schema=1,
                cycle=int(self._cycle_hint or self.spike_turns),
                channel=str(out.get('channel') or ''),
                speaker_id=str(speaker_id),
                addressee_id=str(addressee_id),
                send_target_id=out.get('send_target_id'),
                observe_target_id=out.get('observe_target_id'),
                interaction_mode=out.get('interaction_mode'),
                mother_out=out.get('mother_out'),
                is_action_consequence=bool(is_action_consequence),
                source_transitions=norm_trans,
                child_text=str(out.get('child_text') or '')[:96],
                reply_excerpt=str(out.get('mother_reply') or '')[:120],
            )
            self.event_ledger.append(entry)
            if len(self.event_ledger) > self.event_ledger_cap:
                del self.event_ledger[:-self.event_ledger_cap]
        return out

    def take_ambient(self, response_bytes: int, holdout_bytes: int):
        """High-throughput calm sensory reading: ZERO caregiver API calls."""
        if self._use_dialogue_demo_now():
            resp, cont, info = self.dialogue_demo.take_ambient(response_bytes, holdout_bytes)
            self.dialogue_reads += 1
            self.ambient_reads += 1
            observed_speakers = info.pop('observed_speakers', ())
            for oid, body_b in observed_speakers:
                # Only update live GazeObjectPointer fingerprints for actual in-room objects;
                # offline multi-speaker corpora must NEVER bloat or pollute the room gaze roster.
                if oid in self.presence_roster:
                    self._observe_gaze_object(oid, body_b[:256], fuse_body_state=False)
            raw_info = dict(
                info,
                channel='observational_dialogue',
                source='observational_dialogue',
                mother_bytes=0,
                mixed_world_event='observational_dialogue',
            )
            return resp, cont, self._finalize_membrane_event(
                raw_info,
                speaker_id=str(info.get('speaker_id') or 'multi'),
                addressee_id=str(info.get('addressee_id') or 'observer'),
                is_action_consequence=False,
                source_transitions=list(info.get('source_transitions') or []),
            )
        source = 'chinese_storybook' if self._use_sidecar_now() else 'text'
        resp, cont, info = self.books.read(response_bytes, holdout_bytes, source=source)
        if source == 'chinese_storybook':
            self.sidecar_reads += 1
        self.ambient_reads += 1
        self.books.remember(resp, cont)
        self._observe_gaze_object('book', bytes(resp[:256]), fuse_body_state=False)
        raw_info = dict(
            info,
            channel='storybook_ambient',
            source=info.get('source', 'text'),
            mother_bytes=0,
            mixed_world_event='ambient_read',
        )
        return resp, cont, self._finalize_membrane_event(
            raw_info,
            speaker_id='book',
            addressee_id='mengli',
            is_action_consequence=False,
            source_transitions=[dict(offset=0, speaker_id='book', addressee_id='mengli', mask_start=0, mask_end=0)],
            record_ledger=False,
        )

    def _match_registered_tool(self, child_text: str) -> tuple[str, str] | None:
        if not child_text:
            return None
        m = re.search(r'\[tool:([a-zA-Z0-9_-]+)(?:\s+([^\]]+))?\]', child_text)
        if not m:
            return None
        name = m.group(1).lower()
        fn = self.handler_for(f'tool:{name}')
        if fn is None:
            return None
        arg = (m.group(2) or '').strip()
        try:
            out = str(fn(arg)).strip()
        except Exception as exc:
            out = f'error: {exc}'
        return name, out or 'ok'

    def _current_stumble_ratio(self) -> float:
        alif_st = getattr(self._engine_ref, 'alif_executive_state', None) if self._engine_ref is not None else None
        if not isinstance(alif_st, dict):
            return 1.0
        burst_nll = float(alif_st.get('last_burst_nll', 0.0) or 0.0)
        nll_ema = float(alif_st.get('nll_ema', 0.0) or 0.0)
        if burst_nll > 0.0 and nll_ema > 0.0:
            return burst_nll / max(nll_ema, 1e-4)
        return 1.0

    def take(self, utterance: bytes, response_bytes: int, holdout_bytes: int, *, planned_target: dict | None = None):
        """Deliver the selected native protocol; v21 never enters synchronous routing."""
        if self.event_world_v21 is not None:
            from scripts.ib_local.event_world_runtime import transport_take
            return transport_take(self._engine_ref, utterance)
        from scripts.ib_local.legacy_world_routing import take_legacy
        return take_legacy(self, utterance, response_bytes, holdout_bytes, planned_target=planned_target)

    def commit_pending_turn(
        self,
        *,
        metal_g: float | None = None,
        evidence_available: bool = True,
        boundary_context: dict | None = None,
    ) -> dict | None:
        """Commit an open DSH caregiver turn & settle GazeObjectPointer credit AFTER body learning."""
        if isinstance(metal_g, (int, float)) and math.isfinite(metal_g):
            self.recent_metal_g.append(float(metal_g))
            if len(self.recent_metal_g) > 16:
                del self.recent_metal_g[:-16]

        gaze_receipt = None
        gp = self._gaze_pointer()
        if gp is not None and self.event_world_v21 is None:
            b_ctx = boundary_context
            if b_ctx is None and self._engine_ref is not None:
                b_ctx = getattr(self._engine_ref, '_gaze_boundary_context', None)
                self._engine_ref._gaze_boundary_context = None
            eff_ev = (
                bool(b_ctx['evidence_available'])
                if isinstance(b_ctx, dict) and 'evidence_available' in b_ctx
                else bool(evidence_available)
            )
            gaze_receipt = gp.settle_credit(
                metal_g,
                evidence_available=eff_ev,
                boundary_context=b_ctx,
            )

        if self.event_world_v21 is not None and getattr(self, '_event_completed_mother', 0):
            self._event_completed_mother = 0
            return dict(committed='mother', gaze=None)
        if self._pending_commit is None:
            return (dict(committed=None, gaze=gaze_receipt) if gaze_receipt is not None else None)
        pending = self._pending_commit
        if self.caregiver is not None and hasattr(self.caregiver, 'commit_turn'):
            self.caregiver.commit_turn()
        self.mother_transcript = (pending['turn'] + [('mother', pending['reply'])])[-2 * self.history:]
        stage_changed = False
        if pending['kind'] == 'mother':
            self.turns_since_reflection += 1
            if pending.get('stumble_excerpt'):
                self.recent_stumbles.append(str(pending['stumble_excerpt'])[:72])
                del self.recent_stumbles[:-8]
            if isinstance(metal_g, (int, float)) and math.isfinite(metal_g):
                if pending.get('perspective_mode') == 'mirror_visible':
                    self.mirror_g.append(float(metal_g))
                    del self.mirror_g[:-16]
                elif pending.get('perspective_mode') == 'book_only':
                    self.book_only_g.append(float(metal_g))
                    del self.book_only_g[:-16]
            stage_changed = self.care_plan_tracker.observe_turn(
                utterance_kind=pending['utterance_kind'] or 'silent',
                metal_g=metal_g,
                turn_index=self.mother_turns,
            )
        self._pending_commit = None
        return dict(committed=pending['kind'], stage_changed=stage_changed,
                    stage=self.care_plan_tracker.stage,
                    plan_version=self.care_plan_tracker.version,
                    gaze=gaze_receipt)

    def record_learning_trace(self, row: dict, *, cycle: int = 0) -> dict:
        """Build and retain the shared 5-stage factual learning trace after each executed cycle."""
        prev = self.recent_traces[-1] if self.recent_traces else None
        trace = build_learning_trace(self._engine_ref, row, cycle=int(cycle), prev_trace=prev)
        situation = trace['situation']
        if self.event_world_v21 is not None and situation.get('action_id'):
            action = self.event_world_v21.store.actions.get(situation['action_id'])
            if action is not None:
                situation['parent_context_event_ids'] = list(action.parent_context_event_ids)
                situation['reference_event_ids'] = [ref.event_id for ref in action.references]
                situation['send_target'] = ','.join(action.intended_recipients) or 'none'
        # Scheduling polls carry no speech evidence and must not crowd out actual interaction.
        if trace['situation'].get('activity') == 'wait':
            return trace
        self.recent_traces.append(trace)
        if len(self.recent_traces) > 24:
            del self.recent_traces[:-24]
        return trace

    def maybe_reflect_and_adapt(
        self,
        *,
        reflect_every_turns: int = 16,
        cycle: int = 0,
        recent_flux: dict | None = None,
        notes_path: str | Path | None = None,
        work_dir: str | Path | None = None,
        elapsed_seconds: float = 0.0,
        enable_agent_tools: bool = False,
        max_tool_rounds: int = 4,
    ) -> dict | None:
        """Periodic Mother Agent reflection using full Five-Element + Causal Bank + Episode dossier."""
        if (self.caregiver is None or reflect_every_turns <= 0
                or self.turns_since_reflection < int(reflect_every_turns)
                or (self.event_world_v21 is not None and self.event_world_v21.mother_speaking)
                or self._pending_commit is not None):
            return None
        auto = getattr(self.caregiver, 'automatic', self.caregiver)
        if not hasattr(auto, 'reflect'):
            return None
        plan = self.care_plan_tracker.current_plan()
        diet_policy = self.diet_policy_summary()
        pedagogy = getattr(auto, 'policy', None) in ('umwelt_mother_v3', 'umwelt_mother_v3_en')
        if self.separate_bookmarks:
            # The caregiver may reflect on what actually crossed her boundary.
            # The privileged observer's logs and tool archive contain the other reader's text.
            enable_agent_tools = False
            dossier = ('请根据你亲历的对话更新伴读手记。保留你们共同提过的事与尚未听懂的地方。\n'
                       + plan['text'] + '\n' + self.care_plan_tracker.mengli_model_summary + '\n'
                       + '\n'.join(text for _, text in self.mother_transcript[-2 * self.history:]))
            if pedagogy:
                dossier += '\n' + CARE_REFLECTION_FORMAT
        else:
            dossier = build_five_element_reflection_dossier(
                self._engine_ref,
                cycle=int(cycle or self._cycle_hint or self.spike_turns),
                mother_turns=int(self.mother_turns),
                care_stage=self.care_plan_tracker.stage,
                plan_version=int(plan['version']),
                current_plan_text=plan['text'],
                prior_mengli_model=self.care_plan_tracker.mengli_model_summary,
                recent_kinds=self.care_plan_tracker.recent_kinds,
                recent_metal_g=self.recent_metal_g,
                mirror_g=self.mirror_g,
                book_only_g=self.book_only_g,
                recent_stumbles=self.recent_stumbles,
                recent_flux=recent_flux,
                presence_labels=[m['label'] for m in self.presence_roster.values()],
                recent_traces=self.recent_traces[-16:],
                teaching_expectations=self.teaching_expectations,
                diet_policy=diet_policy,
                enable_agent_tools=bool(enable_agent_tools),
                use_care_team_evidence=pedagogy,
            )
        tool_calls = []
        if enable_agent_tools:
            from scripts.ib_local.mother_agent_tools import run_reflection_tool_loop
            res = run_reflection_tool_loop(
                auto.reflect,
                dossier,
                engine=self._engine_ref,
                port=self,
                work_dir=work_dir,
                cycle=int(cycle or self._cycle_hint or self.spike_turns),
                elapsed_seconds=float(elapsed_seconds),
                max_rounds=int(max_tool_rounds),
            )
            tool_calls = list(res.get('tool_calls') or [])
        else:
            res = auto.reflect(dossier)
        parsed = parse_mother_reflection(res.get('raw', ''))
        plan_updated = self.care_plan_tracker.apply_mother_reflection(
            new_care_plan=(parsed['new_care_plan'] if parsed['update_plan'] else None),
            mengli_model=parsed['mengli_model'],
            turn_index=self.mother_turns,
        )
        self.turns_since_reflection = 0
        self.reflections_done += 1
        if notes_path is not None:
            p = Path(notes_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            import time as _t
            ts = _t.strftime('%Y-%m-%d %H:%M:%S')
            entry = [
                f'\n## [{ts}] 第 {cycle or self._cycle_hint} 轮 · 妈妈自主复盘 #{self.reflections_done}（累计互动 {self.mother_turns} 轮）',
            ]
            if parsed['mengli_model']:
                entry.append(f'- **梦漓模型**：{parsed["mengli_model"]}')
            if parsed['progress_note']:
                entry.append(f'- **阶段手记**：{parsed["progress_note"]}')
            if tool_calls:
                calls_str = '；'.join(f'{tc["tool"]}({"ok" if tc["ok"] else "err"})' for tc in tool_calls)
                entry.append(f'- **工具调用**：{calls_str}')
            if plan_updated:
                entry.append(f'- **育儿计划更新（v{self.care_plan_tracker.version}）**：{parsed["new_care_plan"]}')
            else:
                entry.append(f'- **育儿计划**：保持 v{self.care_plan_tracker.version} 不变')
            with p.open('a', encoding='utf-8') as f:
                f.write('\n'.join(entry) + '\n')
        return dict(
            reflection_index=int(self.reflections_done),
            plan_updated=bool(plan_updated),
            plan_version=int(self.care_plan_tracker.version),
            tool_calls=tool_calls,
            diet_policy=self.diet_policy_summary(),
            **parsed,
        )

    def telemetry_summary(self) -> dict:
        usage_totals = None
        provider_hit_rate = None
        summary_version = None
        if self.caregiver is not None:
            auto = getattr(self.caregiver, 'automatic', self.caregiver)
            usage_totals = copy.deepcopy(getattr(auto, 'usage_totals', None))
            ckpt_ref = getattr(auto, 'checkpoint_ref', None) or {}
            summary_version = ckpt_ref.get('summary_version')
            if isinstance(usage_totals, dict):
                ru = usage_totals.get('reply_usage') or {}
                hit, miss = ru.get('cache_hit_tokens'), ru.get('cache_miss_tokens')
                if isinstance(hit, (int, float)) and isinstance(miss, (int, float)) and (hit + miss) > 0:
                    provider_hit_rate = float(hit) / float(hit + miss)
        gp = self._gaze_pointer()
        return dict(
            **activity_counters(self),
            mother_present=bool(self.mother_present),
            active_floor=self.active_floor,
            last_book_source=self.last_book_source,
            active_interlocutor=self.active_interlocutor,
            awaiting_reply_from=self.awaiting_reply_from,
            turns_since_name_call=int(self.turns_since_name_call),
            care_stage=self.care_plan_tracker.stage,
            care_plan_version=int(self.care_plan_tracker.version),
            stage_transitions=copy.deepcopy(self.care_plan_tracker.transitions),
            gaze_pointer=(gp.diagnostics() if gp is not None else None),
            summary_version=summary_version,
            provider_hit_rate=provider_hit_rate,
            usage_totals=usage_totals,
        )
