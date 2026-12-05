"""Synchronous caregiver compatibility for old world-port runs."""
import re

import numpy as np

from scripts.ib_local.body_mirror import BodyMirrorSnapshot, capture_body_mirror, clean_utf8_excerpt, format_caregiver_turn
from scripts.ib_local.legacy_world_routing import (
    _assemble_packed_response, _build_pack_transitions, _plan_prefix_pack, _plan_roster_prefix,
)
from scripts.ib_local.world_dialogue import (
    _NAME_OPENING_RE, _interaction_label_zh, _terms, parse_mother_direction,
)


def _stage_mother_commit(port, turn, reply, snapshot, perspective):
    port._pending_commit = dict(
        kind='mother',
        turn=turn,
        reply=reply,
        utterance_kind=snapshot.utterance_kind,
        perspective_mode=perspective,
        stumble_excerpt=(snapshot.stumble_excerpt if perspective == 'mirror_visible' else ''),
    )
    port._pending_tool_notes.clear()
    port.spikes_since_mother = 0
    port.quiet_spikes_since_mother = 0
    port.mother_turns += 1


def _commit_if_automatic(port, perspective):
    if perspective == 'mirror_visible':
        port.mirror_visible_turns += 1
    else:
        port.book_only_turns += 1
    telemetry = getattr(port.caregiver, 'last_telemetry', None) or {}
    if port.auto_commit:
        port.commit_pending_turn()
        telemetry = getattr(port.caregiver, 'last_telemetry', None) or telemetry
    return telemetry


def take_mother_turn(
    self, trigger_pair, utterance_bytes, child_clean, child_display,
    child_vocal, cycle_num, explicit_target, send_target, observe_target,
    gaze_decision, interaction_mode, response_bytes, holdout_bytes,
):
    trigger_kind, routing_reason = trigger_pair
    self._force_next_mother = False
    perspective_mode = self._next_perspective_mode()
    # Determine honestly whether Mother and MengLi are currently looking at the book together:
    #   - `(spoke/silent, mother/none, mother)` -> pure face-to-face chat (`include_book_excerpt=False`)!
    #   - `(spoke/silent, mother, book)` or legacy mode -> shared co-reading (`include_book_excerpt=True`).
    include_book_excerpt = (
        observe_target != 'mother'
        if observe_target is not None
        else True
    )
    snapshot: BodyMirrorSnapshot = capture_body_mirror(
        self._engine_ref,
        utterance_bytes=utterance_bytes,
        recent_book_bytes=(bytes(self.shared_page_bytes) if include_book_excerpt else b''),
        recent_metal_g=self.recent_metal_g,
    )
    extra_note = '；'.join(self._pending_tool_notes) if self._pending_tool_notes else None
    # Economical anti-cliché cue: ONLY emit when recent openings actually repeated
    # or name was just used — avoids repeating 100+ tokens of boilerplate every turn.
    cue_parts = []
    if self.mother_turns > 0 and self.turns_since_name_call < 3:
        cue_parts.append('本轮略去称呼')
    recent_stems = list(self.recent_mother_openings[-4:])
    stale = []
    for st_txt in recent_stems:
        low_s = st_txt.lower()
        if (any(k in st_txt for k in (
                '我听着呢', '我听到了', '我听到你', '嗯，我听',
                '妈妈听到了', '妈妈看到了', '妈妈听见了', '妈妈收着了', '妈妈接着了',
            ))
                or any(k in low_s for k in ('i hear you', "i'm listening", "i'm right here", 'good try'))
                or recent_stems.count(st_txt) >= 2):
            if st_txt not in stale:
                stale.append(st_txt)
    if stale:
        cue_parts.append(f'换新起句，避开“{"/".join(stale[:2])}”')
    opening_cue = '；'.join(cue_parts) if cue_parts else None
    packet = format_caregiver_turn(
        snapshot,
        perspective_mode=perspective_mode,
        trigger_kind=trigger_kind,
        extra_note=extra_note,
        opening_cue=opening_cue,
        send_target=send_target,
        observe_target=observe_target,
        include_book_excerpt=include_book_excerpt,
        allow_mother_directives=True,
        has_parent=('parent' in self.presence_roster),
        prev_trace=(self.recent_traces[-1] if self.recent_traces else None),
        current_gaze=gaze_decision,
        turn_number=self.mother_turns,
    )
    plan = self.care_plan_tracker.current_plan()
    turn = self.mother_transcript[-2 * self.history:] + [('child', packet)]

    if hasattr(self.caregiver, 'begin_turn'):
        self.caregiver.begin_turn(
            caregiver='mother',
            plan=plan,
            cycle=cycle_num,
            response_bytes=response_bytes,
        )
    raw_reply = self.caregiver.reply(turn)
    if not isinstance(raw_reply, str) or not raw_reply.strip():
        raise RuntimeError('mother returned no usable reply; world not advanced')

    # Symmetric Mother directionality: parse & strip `@安静陪伴` / `@翻书:<kw>` / `@对爸爸` / `@对梦漓`
    # BEFORE a single byte reaches MengLi's UTF-8 Membrane.
    mother_out, mother_book_query, reply = parse_mother_direction(raw_reply)
    if mother_out == 'parent' and 'parent' not in self.presence_roster:
        mother_out = 'mengli'
    if mother_out in ('mengli', 'parent') and not reply:
        mother_out = 'none'

    eff_send_id = send_target or ('mother' if child_vocal else 'none')
    eff_obs_id = observe_target or 'mother'
    mother_action_caused = (
        trigger_kind in ('child_spoke', 'child_replied')
        or eff_send_id == 'mother'
        or eff_obs_id == 'mother'
    )

    # Case M1: Mother actively chooses `@安静陪伴` (`mother_out == 'none'`, 0 spoken Mother bytes).
    # Preserves live conversation waiting (`active_floor == 'mother'`) without jumping into book reading.
    if mother_out == 'none':
        _stage_mother_commit(self, turn, '@安静陪伴', snapshot, perspective_mode)
        self.mother_quiet_turns += 1
        self.mother_present = True
        self.active_floor = 'mother'
        self.active_interlocutor = 'mother'
        self.awaiting_reply_from = 'mother'
        self.pending_social_followup = True
        telemetry = _commit_if_automatic(self, perspective_mode)
        api_usage = telemetry.get('api_usage') or {}
        empty_buf = np.empty(0, dtype=np.uint8)
        return empty_buf, empty_buf.copy(), self._finalize_membrane_event(
            dict(
                channel='mother_quiet_presence',
                source='self_evolution',
                speaker='mother',
                target_object_id=eff_send_id,
                send_target_id=eff_send_id,
                observe_target_id=eff_obs_id,
                interaction_mode=interaction_mode,
                interaction_label_zh=_interaction_label_zh(eff_send_id, eff_obs_id, child_vocal, self.active_floor),
                self_evolution_beat=True,
                mother_out='none',
                trigger_kind=trigger_kind,
                routing_reason=f'{routing_reason}:mother_quiet',
                gaze_decision=gaze_decision,
                active_floor=self.active_floor,
                explicit_target=explicit_target,
                perspective_mode=perspective_mode,
                care_stage=self.care_plan_tracker.stage,
                care_plan_version=int(plan['version']),
                utterance_kind=snapshot.utterance_kind,
                book_excerpt='',
                text_reply='',
                mirror_excerpt=snapshot.stumble_excerpt if perspective_mode == 'mirror_visible' else '',
                mirror_trigger_cause=snapshot.trigger_cause if perspective_mode == 'mirror_visible' else '',
                navigation_response_bytes=0,
                book_body_bytes=0,
                mother_bytes=0,
                envelope_prefix_bytes=0,
                envelope_mask_spans=[],
                mother_reply='',
                child_text=child_display,
                caregiver_prompt_tokens=api_usage.get('prompt_tokens'),
                caregiver_cache_hit_tokens=api_usage.get('cache_hit_tokens'),
                caregiver_cache_miss_tokens=api_usage.get('cache_miss_tokens'),
                caregiver_source=telemetry.get('source'),
                ambient_match=0,
                holdout_position_fresh=True,
                match=0,
            ),
            speaker_id='mother',
            addressee_id='mengli',
            is_action_consequence=mother_action_caused,
            source_transitions=[],
        )

    # Track name-opening & cliché-opening cadence when Mother speaks aloud.
    if reply:
        if _NAME_OPENING_RE.search(reply[:14]):
            self.turns_since_name_call = 0
        elif ('梦漓' in reply) or ('mengli' in reply.lower()):
            self.turns_since_name_call = min(self.turns_since_name_call, 1)
        else:
            self.turns_since_name_call += 1
        first_clause = re.split(r'[。！？!?\n—–-]', reply, maxsplit=1)[0].strip()[:14]
        if first_clause:
            self.recent_mother_openings.append(first_clause)
            del self.recent_mother_openings[:-6]

    # Pure social replies deliver ONLY Mother's spoken UTF-8 bytes with 0 forced book padding.
    # Book bytes appear ONLY when Mother explicitly chooses `@翻书:<kw>`.
    if reply and mother_out == 'book' and mother_book_query:
        pack_plan = _plan_prefix_pack(self, reply, response_bytes, source_label='妈妈')
        book_body_bytes = int(pack_plan['book_body_bytes'])
        ambient, heldout, info = self.books.navigate(
            mother_book_query.encode('utf-8'), mother_book_query, book_body_bytes, holdout_bytes,
        )
        self.mother_book_turns += 1
        self.book_navigation_turns += 1
        response, said_len, env_prefix_len, env_mask_spans = _assemble_packed_response(pack_plan, ambient)
        self._observe_gaze_object('mother', f'妈妈：{reply}'.encode('utf-8'))
    elif reply:
        prefix_parts = []
        if self._roster_dirty_notice:
            prefix_parts.append(self._roster_dirty_notice + '\n')
            self._roster_dirty_notice = None
        if self.envelope_tags:
            prefix_parts.append('妈妈：')
        prefix_bytes = ''.join(prefix_parts).encode('utf-8')
        body_bytes = (reply.strip() + '\n').encode('utf-8')
        if len(body_bytes) < 2:
            body_bytes = body_bytes + b'\n'
        prefix_arr = np.frombuffer(prefix_bytes, dtype=np.uint8).copy()
        body_arr = np.frombuffer(body_bytes, dtype=np.uint8).copy()
        response = np.concatenate((prefix_arr, body_arr)) if len(prefix_arr) > 0 else body_arr
        heldout = np.empty((0,), dtype=np.uint8)
        ambient = np.empty((0,), dtype=np.uint8)
        said_len = int(len(response))
        env_prefix_len = int(len(prefix_arr))
        env_mask_spans = [(0, env_prefix_len)] if env_prefix_len > 0 else []
        info = dict(
            start=0,
            anchor=0,
            match=0,
            source='mother',
            holdout_position_fresh=True,
        )
        self._observe_gaze_object('mother', f'妈妈：{reply}'.encode('utf-8'))
    else:
        # Pure `@翻书:<kw>` without spoken text: deliver newly turned page cleanly!
        tag_arr, env_prefix_len, book_body_bytes, env_mask_spans = _plan_roster_prefix(self, response_bytes)
        if mother_out == 'book' and mother_book_query:
            ambient, heldout, info = self.books.navigate(
                mother_book_query.encode('utf-8'), mother_book_query, book_body_bytes, holdout_bytes,
            )
            self.mother_book_turns += 1
            self.book_navigation_turns += 1
        else:
            ambient, heldout, info = self.books.read(book_body_bytes, holdout_bytes)
        response = np.concatenate((tag_arr, ambient)) if env_prefix_len > 0 else ambient
        said_len = 0
    self.books.remember(ambient, heldout)
    if mother_out == 'book':
        self._observe_gaze_object('book', bytes(ambient[:256]) if len(ambient) > 0 else bytes(heldout[:256]))

    transcript_reply = (
        f'@翻书:{mother_book_query} {reply}'.strip() if mother_out == 'book'
        else (f'@对爸爸 {reply}'.strip() if mother_out == 'parent' else reply)
    )
    _stage_mother_commit(self, turn, transcript_reply, snapshot, perspective_mode)
    self.active_interlocutor = 'mother'
    if trigger_kind == 'mother_proactive':
        self.mother_proactive_turns += 1
    else:
        self.mother_responsive_turns += 1
    if mother_out == 'book':
        self.active_floor = 'book'
        self.awaiting_reply_from = None
        self.pending_social_followup = False
    else:
        # Open multi-turn dialogue: stay on Mother floor regardless of turn count or trailing `?`.
        self.active_floor = 'mother'
        self.awaiting_reply_from = 'mother'
        self.pending_social_followup = True
    telemetry = _commit_if_automatic(self, perspective_mode)
    api_usage = telemetry.get('api_usage') or {}
    event_addressee = 'parent' if mother_out == 'parent' else 'mengli'
    event_speaker = 'mother' if reply else 'book'
    if reply:
        mother_trans = _build_pack_transitions(
            'mother', event_addressee, said_len, env_prefix_len, env_mask_spans, int(len(response) + len(heldout)),
        )
    else:
        mother_trans = [dict(
            offset=0, speaker_id='book', addressee_id='mengli', mask_start=0, mask_end=env_prefix_len,
        )]
    if mother_out == 'parent':
        mother_action_caused = False
    turned_preview = clean_utf8_excerpt(bytes(ambient), max_chars=240) if mother_out == 'book' else ''
    return response, heldout, self._finalize_membrane_event(
        dict(
            {k: v for k, v in info.items() if k != 'text_reply'},
            channel='dsh_mother',
            source='mother',
            speaker=event_speaker,
            target_object_id='mother',
            send_target_id=eff_send_id,
            observe_target_id=eff_obs_id,
            interaction_mode=interaction_mode,
            interaction_label_zh=_interaction_label_zh(eff_send_id, eff_obs_id, child_vocal, self.active_floor),
            mother_out=mother_out,
            mother_book_query=(mother_book_query if mother_out == 'book' else ''),
            include_book_excerpt=bool(include_book_excerpt),
            trigger_kind=trigger_kind,
            routing_reason=routing_reason,
            gaze_decision=gaze_decision,
            active_floor=self.active_floor,
            explicit_target=explicit_target,
            perspective_mode=perspective_mode,
            care_stage=self.care_plan_tracker.stage,
            care_plan_version=int(plan['version']),
            utterance_kind=snapshot.utterance_kind,
            book_excerpt=(turned_preview or snapshot.book_excerpt),
            text_reply=(turned_preview if (mother_out == 'book' and not reply) else ''),
            mirror_excerpt=snapshot.stumble_excerpt if perspective_mode == 'mirror_visible' else '',
            mirror_trigger_cause=snapshot.trigger_cause if perspective_mode == 'mirror_visible' else '',
            navigation_response_bytes=int(len(response)),
            book_body_bytes=int(len(ambient)),
            mother_bytes=said_len,
            envelope_prefix_bytes=env_prefix_len,
            envelope_mask_spans=env_mask_spans,
            mother_reply=reply,
            child_text=child_display,
            caregiver_prompt_tokens=api_usage.get('prompt_tokens'),
            caregiver_cache_hit_tokens=api_usage.get('cache_hit_tokens'),
            caregiver_cache_miss_tokens=api_usage.get('cache_miss_tokens'),
            caregiver_source=telemetry.get('source'),
            ambient_match=int(info.get('match', 0)),
            match=len(_terms(child_clean) & _terms(reply)) if (child_clean and reply) else 0,
        ),
        speaker_id=event_speaker,
        addressee_id=event_addressee,
        is_action_consequence=mother_action_caused,
        source_transitions=mother_trans,
    )
