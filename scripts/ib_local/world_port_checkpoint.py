"""Persistence for the unified world port and its schema-1 compatibility fields."""
from collections import deque
import copy

from scripts.ib_local.body_mirror import MIRROR_VERSION


_READ_COUNTERS = (
    'ambient_reads',
    'sidecar_reads',
    'dialogue_reads',
    'spike_turns',
    'spikes_since_mother',
    'quiet_spikes_since_mother',
    'mother_turns',
    'mother_responsive_turns',
    'mother_proactive_turns',
    'book_navigation_turns',
    'explicit_addressed_turns',
)
_REPLY_COUNTERS = (
    'mirror_visible_turns',
    'book_only_turns',
    'parent_turns',
    'tool_turns',
    'ambient_fallback_turns',
    'self_evolution_turns',
    'inner_monologue_turns',
    'mother_quiet_turns',
    'mother_book_turns',
)


def _counters(port, names) -> dict[str, int]:
    return {name: int(getattr(port, name)) for name in names}


def activity_counters(port) -> dict[str, int]:
    combined = _counters(port, _READ_COUNTERS + _REPLY_COUNTERS)
    for internal in ('dialogue_reads', 'spikes_since_mother', 'quiet_spikes_since_mother'):
        del combined[internal]
    return combined


class WorldPortCheckpoint:
    def state_dict(self, *, copy_arrays: bool = True) -> dict:
        if self._pending_commit is not None:
            raise RuntimeError('cannot checkpoint UnifiedWorldPort with an uncommitted caregiver turn')
        base_state = self.base.state_dict() if copy_arrays else self.base.checkpoint_state_dict()
        gp = self._gaze_pointer()
        state = dict(
            base_state,
            mother_transcript=copy.deepcopy(self.mother_transcript),
            mother_history=int(self.history),
            mother_ambient_policy=self.ambient_policy,
            mother_unified_port=dict(
                schema=1,
                mother_cooldown=int(self.mother_cooldown),
                mother_max_gap=int(self.mother_max_gap),
                mirror_ratio=float(self.mirror_ratio),
                **self.books.state_dict(),
                **_counters(self, _READ_COUNTERS),
                mother_present=bool(self.mother_present),
                active_floor=self.active_floor,
                active_interlocutor=self.active_interlocutor,
                awaiting_reply_from=self.awaiting_reply_from,
                turns_since_name_call=int(self.turns_since_name_call),
                **_counters(self, _REPLY_COUNTERS),
                recent_metal_g=list(self.recent_metal_g),
                recent_traces=copy.deepcopy(self.recent_traces[-24:]),
                turns_since_reflection=int(self.turns_since_reflection),
                reflections_done=int(self.reflections_done),
                mirror_version=MIRROR_VERSION,
                inbox_offset=int(self.inbox_offset),
                pending_participants=list(self._participant_queue),
                pending_tool_demos=list(self._tool_demo_queue),
                **(self.private_reading.state_dict() if self.private_reading is not None else
                   dict(mother_bookmark=None, reading_reunion_pending=False)),
                dialogue_sha256=self.dialogue_demo.sha256 if self.dialogue_demo is not None else None,
                dialogue_cursor=(None if self.dialogue_demo is None else int(self.dialogue_demo.cursor)),
                care_plan_tracker=self.care_plan_tracker.state_dict(),
                pending_tool_notes=list(self._pending_tool_notes),
                event_ledger=copy.deepcopy(self.event_ledger),
                gaze_dynamic_state=(gp.export_dynamic_state() if gp is not None and
                                    not gp.__dict__.get('_body_checkpoint_owned', False) else None),
                pending_social_followup=bool(self.pending_social_followup),
                teaching_expectations=copy.deepcopy(self.teaching_expectations),
                mother_return_at_elapsed=self.mother_return_at_elapsed,
                diet_weights=copy.deepcopy(self._diet_weights),
                sidecar_mix_ratio=float(self.sidecar_mix_ratio),
                dialogue_demo_ratio=float(self.dialogue_demo_ratio),
                event_world_v21=(self.event_world_v21.state_dict() if self.event_world_v21 is not None else None),
            ),
        )
        if self.caregiver is not None and hasattr(self.caregiver, 'state_dict'):
            state['mother_provider_state'] = self.caregiver.state_dict()
        return state

    def checkpoint_state_dict(self) -> dict:
        return self.state_dict(copy_arrays=False)

    def load_state_dict(self, state: dict, *, resume_growth_world: bool = True) -> None:
        state = dict(state)
        state.pop('mother_history', None)
        transcript = state.pop('mother_transcript', [])
        state.pop('mother_ambient_policy', None)
        provider = state.pop('mother_provider_state', None)
        uwp = state.pop('mother_unified_port', None) or state.pop('unified_world_port', None)

        self.base.load_state_dict(state)
        self.mother_transcript = [tuple(pair) for pair in copy.deepcopy(transcript)][-2 * self.history:]
        if provider is not None and self.caregiver is not None and hasattr(self.caregiver, 'load_state_dict'):
            self.caregiver.load_state_dict(provider)

        if isinstance(uwp, dict) and uwp.get('schema') == 1:
            self.books.restore(uwp)
            for name in _READ_COUNTERS + _REPLY_COUNTERS:
                default = self.mother_max_gap if name == 'spikes_since_mother' else 0
                setattr(self, name, int(uwp.get(name, default)))
            self.mother_present = bool(uwp.get('mother_present', self.caregiver is not None))
            self.active_floor = str(uwp.get('active_floor', 'book'))
            self.active_interlocutor = uwp.get('active_interlocutor', self.active_interlocutor)
            self.awaiting_reply_from = uwp.get('awaiting_reply_from', None)
            self.turns_since_name_call = int(uwp.get('turns_since_name_call', 3))
            self.recent_metal_g = [float(x) for x in uwp.get('recent_metal_g', [])]
            raw_traces = uwp.get('recent_traces')
            self.recent_traces = (
                copy.deepcopy(raw_traces[-24:])
                if isinstance(raw_traces, list) else []
            )
            self.turns_since_reflection = int(uwp.get('turns_since_reflection', 0))
            self.reflections_done = int(uwp.get('reflections_done', 0))
            self.inbox_offset = int(uwp.get('inbox_offset', 0))
            self._participant_queue = deque(uwp.get('pending_participants', ()))
            self._tool_demo_queue = deque(uwp.get('pending_tool_demos', ()))
            if self.private_reading is not None:
                self.private_reading.restore(uwp)
            if self.dialogue_demo is not None and uwp.get('dialogue_cursor') is not None:
                same_dialogue = uwp.get('dialogue_sha256') in (None, self.dialogue_demo.sha256)
                self.dialogue_demo.cursor = int(uwp['dialogue_cursor']) % self.dialogue_demo.scene_count if same_dialogue else 0
            if isinstance(uwp.get('care_plan_tracker'), dict):
                self.care_plan_tracker.load_state_dict(uwp['care_plan_tracker'])
            self._pending_tool_notes = list(uwp.get('pending_tool_notes', []))
            raw_ledger = uwp.get('event_ledger')
            self.event_ledger = (
                copy.deepcopy(raw_ledger[-self.event_ledger_cap:])
                if isinstance(raw_ledger, list) else []
            )
            gaze_state = uwp.get('gaze_dynamic_state')
            if isinstance(gaze_state, dict):
                gp = self._gaze_pointer()
                if gp is not None:
                    if not gp.__dict__.get('_body_checkpoint_owned', False):
                        gp.load_dynamic_state(gaze_state)
                else:
                    self._deferred_gaze_state = copy.deepcopy(gaze_state)
            self.pending_social_followup = bool(uwp.get('pending_social_followup', False))
            raw_exp = uwp.get('teaching_expectations')
            self.teaching_expectations = (copy.deepcopy(raw_exp[-8:]) if isinstance(raw_exp, list) else [])
            m_ret = uwp.get('mother_return_at_elapsed')
            self.mother_return_at_elapsed = (None if m_ret is None else float(m_ret))
            dw = uwp.get('diet_weights')
            self._diet_weights = (copy.deepcopy(dw) if isinstance(dw, dict) else None)
            if uwp.get('sidecar_mix_ratio') is not None and self.sidecar is not None:
                self.sidecar_mix_ratio = float(uwp['sidecar_mix_ratio'])
            if uwp.get('dialogue_demo_ratio') is not None and self.dialogue_demo is not None:
                self.dialogue_demo_ratio = float(uwp['dialogue_demo_ratio'])
            ev_state = uwp.get('event_world_v21')
            if isinstance(ev_state, dict):
                self.attach_event_world_v21()
                self.event_world_v21.load_state_dict(ev_state, resume_growth_world=resume_growth_world)
        self._pending_commit = None
