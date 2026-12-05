"""Compatibility for pre-v21 synchronous world routing; not loaded by event transport."""
from __future__ import annotations
import numpy as np
import torch
from scripts.ib_local.world_source import truncate_utf8_safe
from scripts.ib_local.body_mirror import (
    classify_utterance, clean_utf8_excerpt,
)
from scripts.ib_local.world_dialogue import (
    _interaction_label_zh, _is_vocal_mother_call, _is_vocal_parent_call, _terms,
)


def _build_pack_transitions(
    primary_speaker_id: str,
    addressee_id: str,
    said_len: int,
    env_prefix_len: int,
    env_mask_spans: list[tuple[int, int]],
    total_len: int,
) -> list[dict]:
    """Construct exact byte-offset source transitions for a packed speaker/tool + book-resume chunk."""
    transitions: list[dict] = [
        dict(
            offset=0,
            speaker_id=str(primary_speaker_id),
            addressee_id=str(addressee_id),
            mask_start=0,
            mask_end=int(env_prefix_len),
        )
    ]
    if int(said_len) < int(total_len):
        book_mask_end = int(said_len)
        for s, e in env_mask_spans:
            if int(s) == int(said_len):
                book_mask_end = int(e)
                break
        transitions.append(dict(
            offset=int(said_len),
            speaker_id='book',
            addressee_id='mengli',
            mask_start=int(said_len),
            mask_end=book_mask_end,
        ))
    return transitions


def _plan_roster_prefix(self, response_bytes: int) -> tuple[np.ndarray, int, int, list[tuple[int, int]]]:
    """Plan optional `[在场] ...\\n` notice BEFORE consuming storybook bytes."""
    response_bytes = int(response_bytes)
    if self.envelope_tags and self._roster_dirty_notice:
        raw_tag = (self._roster_dirty_notice + '\n').encode('utf-8')
        self._roster_dirty_notice = None
        tag_bytes = truncate_utf8_safe(raw_tag, response_bytes)
        tag_arr = np.frombuffer(tag_bytes, dtype=np.uint8).copy()
        env_prefix_len = int(len(tag_arr))
        book_body_bytes = max(0, response_bytes - env_prefix_len)
        spans = [(0, env_prefix_len)] if env_prefix_len > 0 else []
        return tag_arr, env_prefix_len, book_body_bytes, spans
    return np.empty((0,), dtype=np.uint8), 0, response_bytes, []


def _plan_prefix_pack(
    self,
    text: str,
    response_bytes: int,
    *,
    source_label: str | None = None,
) -> dict:
    """Compute exact identity/utterance bytes and remaining `book_body_bytes` BEFORE slicing the book."""
    response_bytes = int(response_bytes)
    body = text.strip()
    prefix_text = ''
    if self._roster_dirty_notice:
        prefix_text += self._roster_dirty_notice + '\n'
        self._roster_dirty_notice = None
    if self.envelope_tags and source_label:
        if source_label in ('妈妈', '爸爸'):
            prefix_text += f'{source_label}：'
        elif source_label != '书页':
            prefix_text += f'[{source_label}] '

    prefix_bytes = truncate_utf8_safe(prefix_text.encode('utf-8'), response_bytes)
    prefix_mask_len = len(prefix_bytes)
    body_plus_nl = (body + '\n').encode('utf-8')
    avail_body = max(0, response_bytes - prefix_mask_len)
    if len(body_plus_nl) <= avail_body:
        said_bytes = prefix_bytes + body_plus_nl
    elif avail_body > 0:
        body_cut = truncate_utf8_safe(body.encode('utf-8'), avail_body - 1)
        pad_len = avail_body - len(body_cut)
        said_bytes = prefix_bytes + body_cut + (b'\n' * pad_len)
    else:
        said_bytes = prefix_bytes + (b'\n' * max(0, response_bytes - len(prefix_bytes)))

    said_len = len(said_bytes)
    rem = max(0, response_bytes - said_len)
    book_tag_bytes = b''
    if rem > 0 and self.envelope_tags:
        cand_tag = '书页：'.encode('utf-8')
        if rem > len(cand_tag) + 4:
            book_tag_bytes = cand_tag
    book_body_bytes = max(0, rem - len(book_tag_bytes))
    return dict(
        said_bytes=said_bytes,
        said_len=said_len,
        prefix_mask_len=prefix_mask_len,
        book_tag_bytes=book_tag_bytes,
        book_body_bytes=book_body_bytes,
        response_bytes=response_bytes,
    )


def _assemble_packed_response(plan: dict, ambient: np.ndarray) -> tuple[np.ndarray, int, int, list[tuple[int, int]]]:
    """Assemble exact-length `response` from pre-planned speech/headers + exact-length `ambient`."""
    said = np.frombuffer(plan['said_bytes'], dtype=np.uint8).copy()
    said_len = int(plan['said_len'])
    prefix_mask_len = int(plan['prefix_mask_len'])
    book_tag = np.frombuffer(plan['book_tag_bytes'], dtype=np.uint8).copy()
    book_body_bytes = int(plan['book_body_bytes'])

    mask_spans: list[tuple[int, int]] = []
    if prefix_mask_len > 0:
        mask_spans.append((0, prefix_mask_len))
    if len(book_tag) > 0:
        mask_spans.append((said_len, said_len + int(len(book_tag))))

    parts = [said]
    if len(book_tag) > 0:
        parts.append(book_tag)
    if book_body_bytes > 0:
        parts.append(ambient[:book_body_bytes])
    response = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return response, said_len, prefix_mask_len, mask_spans


def _mother_trigger_kind(
    self,
    child_clean: str,
    explicit_target: str | None = None,
    vocal_mother_call: bool = False,
) -> tuple[str, str] | None:
    """Strict Yoneda three-party routing: return `(trigger_kind, routing_reason)` or `None`.

    Morphism separation between `Hom(MengLi, Book)` and `Hom(MengLi, Mother)`:
      1. Explicit `@书页` / `@工具:...` / `@对象` -> NEVER Mother (`None`).
      2. Explicit `@妈妈` or natural vocal call (`妈妈` / `Mama`) -> Mother (`child_spoke` / `child_replied`).
      3. Active Social Floor (`active_floor == 'mother'` / `awaiting_reply_from == 'mother'`):
         - If MengLi speaks -> `child_replied` (`social_floor_reply`), Book does NOT jump.
         - If MengLi stays silent -> `None` (respect silence, floor returns to Book).
      4. Active Book Floor (`active_floor == 'book'`):
         - Unaddressed non-empty speech -> `None`! Routed to **Book navigation** (`Hom(MengLi, Book)`).
         - Quiet pause -> Mother gently initiates co-reading (`mother_proactive` / `co_reading_opening`)
           when `quiet_spikes_since_mother >= mother_max_gap` or on a strong stumble after `mother_cooldown`,
           opening the Social Floor for MengLi's next turn.
    """
    if self.caregiver is None or not self.mother_present:
        return None
    if explicit_target is not None and explicit_target != 'mother':
        return None
    if explicit_target == 'mother':
        trig = 'child_replied' if self.awaiting_reply_from == 'mother' else 'child_spoke'
        return trig, 'explicit_mother'
    if vocal_mother_call:
        trig = 'child_replied' if self.awaiting_reply_from == 'mother' else 'child_spoke'
        return trig, 'vocal_call_mother'
    if self._force_next_mother:
        if child_clean:
            trig = 'child_replied' if self.awaiting_reply_from == 'mother' else 'child_spoke'
            return trig, 'forced_mother'
        return 'mother_proactive', 'forced_mother'
    if self.awaiting_reply_from == 'mother' or self.active_floor == 'mother':
        if child_clean:
            return 'child_replied', 'social_floor_reply'
        return None
    if child_clean and self.respond_on_child_speech:
        return 'child_spoke', 'co_reading_child_speech'
    if not child_clean:
        if self.quiet_spikes_since_mother >= self.mother_max_gap:
            return 'mother_proactive', 'co_reading_opening'
        if (self.spikes_since_mother >= self.mother_cooldown
                and self._current_stumble_ratio() >= 1.25):
            return 'mother_proactive', 'stumble_co_reading'
    return None



def take_legacy(self, utterance, response_bytes, holdout_bytes, *, planned_target=None):
    if response_bytes < 1 or holdout_bytes < 1:
        raise ValueError('positive response and holdout lengths required')
    if self._pending_commit is not None:
        raise RuntimeError('previous unified caregiver turn has not been committed')

    self._poll_inbox()
    self.spike_turns += 1
    self.pending_social_followup = False
    utterance_bytes = bytes(utterance) if utterance else b''
    child_clean = clean_utf8_excerpt(utterance_bytes, max_chars=180)
    child_vocal = (classify_utterance(utterance_bytes)['kind'] != 'silent')
    child_display = child_clean or ('[咿呀声]' if child_vocal else '')
    cycle_num = int(self._cycle_hint or self.spike_turns)

    # Priority 1: Live human parent or guest input (immediate preemption, ZERO book jump).
    if self._participant_queue:
        return _live_participant(self, child_clean, cycle_num, response_bytes, holdout_bytes)

    # Parse optional explicit Yoneda target (`@书页`, `@妈妈`, `@工具:calc`, `@dynamic_obj`).
    parsed = self._parse_explicit_target(child_clean)
    explicit_target = parsed[0] if parsed is not None else None
    explicit_payload = parsed[1] if parsed is not None else ''
    if explicit_target is not None:
        self.explicit_addressed_turns += 1

    # Pre-linguistic Biological Dual-Channel Pointer (`GazeObjectPointer`):
    # Orthogonal `(u, out, in)` factorization over `(O ∪ {'none'})²`:
    #   - `send_target` (`out`): who receives MengLi's utterance `u` (`'none'` = pure self-talk).
    #   - `observe_target` (`in`): who MengLi pulls sensory observation from (`'none'` = self-evolution).
    gaze_decision = None
    gaze_target = None
    send_target: str | None = None
    observe_target: str | None = None
    interaction_mode: str | None = None
    gp = self._gaze_pointer()
    valid_dual_ids = set(self.presence_roster.keys()) | {'none'}
    if (
        explicit_target is None
        and not self._tool_demo_queue
        and not self._force_next_mother
        and self._match_registered_tool(child_clean) is None
    ):
        if isinstance(planned_target, dict):
            p_send = planned_target.get('send_target', planned_target.get('target_id'))
            p_obs = planned_target.get('observe_target', planned_target.get('target_id'))
            if p_send in valid_dual_ids and p_obs in valid_dual_ids:
                gaze_decision = planned_target
                send_target = str(p_send)
                observe_target = str(p_obs)
                gaze_target = str(planned_target.get('target_id') or (observe_target if observe_target != 'none' else send_target))
        elif gp is not None:
            alif_st = getattr(self._engine_ref, 'alif_executive_state', None) or {}
            nll_ema = float(alif_st.get('nll_ema', 0.0) or 0.0)
            nll_last = float(alif_st.get('last_piece_nll', 0.0) or 0.0)
            nll_norm = (nll_last - nll_ema) if (nll_ema > 0.0 and nll_last > 0.0) else 0.0
            gaze_decision = gp.select_interaction(
                self._engine_ref,
                candidates=self._gaze_candidates(child_vocal=child_vocal),
                utterance_bytes=utterance_bytes,
                stumble_ratio=self._current_stumble_ratio(),
                nll_norm=nll_norm,
                last_speaker=self.active_interlocutor,
                awaiting_from=self.awaiting_reply_from,
            )
            send_target = str(gaze_decision['send_target'])
            observe_target = str(gaze_decision['observe_target'])
            gaze_target = str(gaze_decision['target_id'])

    if send_target is not None and observe_target is not None:
        from scripts.ib_local.gaze_pointer import classify_interaction_mode
        interaction_mode = classify_interaction_mode(child_vocal, send_target, observe_target)

    # Priority 2.0: Pure self-evolution / inner monologue (`in == 'none'`).
    # Zero Mother API call, zero storybook cursor advance; body runs self-hearing + BFSS + hippocampal replay.
    if observe_target == 'none' and explicit_target is None:
        if send_target == 'mother' and child_clean:
            self._pending_tool_notes.append(f'孩子刚刚自顾自朝你这边念了一句：「{child_clean[:96]}」')
            del self._pending_tool_notes[:-3]
        elif send_target == 'parent' and child_clean:
            p_label = str((self.presence_roster.get('parent') or {}).get('label') or '爸爸')
            self._pending_tool_notes.append(f'孩子刚刚自顾自朝{p_label}那边念了一句：「{child_clean[:96]}」')
            del self._pending_tool_notes[:-3]
        self.self_evolution_turns += 1
        if child_vocal:
            self.inner_monologue_turns += 1
        self.spikes_since_mother += 1
        empty_buf = np.empty(0, dtype=np.uint8)
        return empty_buf, empty_buf.copy(), self._finalize_membrane_event(
            dict(
                channel=('inner_monologue' if child_vocal else 'self_evolution'),
                source='self_evolution',
                speaker='mengli',
                target_object_id=send_target,
                send_target_id=send_target,
                observe_target_id='none',
                interaction_mode=interaction_mode,
                interaction_label_zh=_interaction_label_zh(send_target, 'none', child_vocal, self.active_floor),
                self_evolution_beat=True,
                navigation_response_bytes=0,
                envelope_prefix_bytes=0,
                gaze_decision=gaze_decision,
                routing_reason=(f'dual_{interaction_mode}' if interaction_mode else 'dual_self_evolution'),
                active_floor=self.active_floor,
                mother_bytes=0,
                mother_reply='',
                child_text=child_display,
                holdout_position_fresh=True,
                match=0,
            ),
            speaker_id='mengli',
            addressee_id=str(send_target),
            is_action_consequence=True,
            source_transitions=[],
        )

    # Priority 2A: Explicit book navigation (`@书页 ...`) — MengLi chooses to read/search the book.
    if explicit_target == 'book':
        return _addressed_book(
            self, utterance_bytes, child_clean, explicit_payload, response_bytes,
            holdout_bytes,
        )

    # Priority 2B: Tool demonstration, `@工具:name`, legacy `[tool:name arg]`, dynamic object, OR Gaze -> tool/object.
    exchange = _tool_exchange(
        self, child_clean, explicit_target, explicit_payload, gaze_target,
        gaze_decision, send_target, observe_target, response_bytes, holdout_bytes,
    )
    if exchange is not None:
        return exchange

    # Priority 2C: Parent/Guest Social Floor reply, explicit/vocal call to Dad, OR Gaze -> `parent`.
    # Keeps Dad's turn clean (ZERO hidden book jump!) and notifies Mother what MengLi said to Dad.
    vocal_parent_call = (explicit_target is None and _is_vocal_parent_call(child_clean))
    gaze_to_parent = (send_target == 'parent' or observe_target == 'parent' or gaze_target == 'parent')
    on_parent_floor = (
        self.active_floor == 'parent'
        and self.awaiting_reply_from not in (None, 'mother')
        and explicit_target is None
        and gaze_target is None
        and not _is_vocal_mother_call(child_clean)
    )
    if explicit_target == 'parent' or vocal_parent_call or gaze_to_parent or (on_parent_floor and child_clean):
        return _reply_to_parent(
            self, child_clean, explicit_target, on_parent_floor, gaze_to_parent,
            gaze_decision, response_bytes, holdout_bytes,
        )

    # Priority 3: Mother routing — via MengLi's orthogonal dual-channel `(out, in)` pointer
    # (`observe_target == 'mother'`, or `send_target == 'mother'` while observing `'book'`),
    # or fallback presence/floor rules when dual pointer is disabled.
    if send_target is not None and observe_target is not None:
        mother_engaged = (
            self.caregiver is not None
            and self.mother_present
            and (
                observe_target == 'mother'
                or (send_target == 'mother' and observe_target == 'book')
            )
        )
        if mother_engaged:
            if child_vocal and send_target == 'mother':
                trig = 'child_replied' if self.awaiting_reply_from == 'mother' else 'child_spoke'
                trigger_pair = (trig, 'gaze_mother_speak')
            elif child_vocal:
                trigger_pair = ('child_spoke', f'dual_{interaction_mode or "monologue_watching_mother"}')
            else:
                trigger_pair = ('mother_proactive', 'gaze_mother_look')
        else:
            trigger_pair = None
    else:
        vocal_call = (explicit_target is None and _is_vocal_mother_call(child_clean))
        trigger_pair = _mother_trigger_kind(self,
            child_clean,
            explicit_target=explicit_target,
            vocal_mother_call=vocal_call,
        )
    if trigger_pair is not None:
        from scripts.ib_local.legacy_caregiver import take_mother_turn
        return take_mother_turn(
            self, trigger_pair, utterance_bytes, child_clean, child_display,
            child_vocal, cycle_num, explicit_target, send_target, observe_target,
            gaze_decision, interaction_mode, response_bytes, holdout_bytes,
        )

    # Priority 4: Book Floor (`observe_target == 'book'` or legacy fallback).
    # Under orthogonal `(u, out, in)`:
    #   - `out == 'book'` + speech -> `book_search` (semantic HybridBookIndex lookup & page flip!)
    #   - `out == 'none'` + speech -> `read_aloud_solo` (self-talk while reading calmly; ZERO jump!)
    #   - silent                   -> `quiet_reading` (calm sequential reading).
    return _book_floor(
        self, utterance_bytes, child_clean, child_vocal, gaze_target,
        gaze_decision, send_target, observe_target, interaction_mode, response_bytes,
        holdout_bytes,
    )


def _live_participant(self, child_clean, cycle_num, response_bytes, holdout_bytes):
    msg = self._participant_queue.popleft()
    speaker = msg['speaker']
    role = msg['role']
    raw_text = msg['text']
    delivered_text = f'[{speaker}] {raw_text}'
    if 'parent' not in self.presence_roster:
        self.presence_roster['parent'] = dict(kind='parent', label=speaker, description='爸爸实时陪伴与对话')
        self._roster_dirty_notice = self._format_roster_notice()
    pack_plan = _plan_prefix_pack(self, raw_text, response_bytes, source_label=speaker)
    ambient, heldout, info = self.books.read(pack_plan['book_body_bytes'], holdout_bytes)
    response, said_len, env_prefix_len, env_mask_spans = _assemble_packed_response(pack_plan, ambient)
    self.books.remember(ambient, heldout)
    self._observe_gaze_object('parent', f'{speaker}：{raw_text}'.encode('utf-8'))
    self.active_interlocutor = 'parent'
    self.awaiting_reply_from = 'parent'
    self.active_floor = 'parent'

    if self.caregiver is not None and hasattr(self.caregiver, 'begin_turn'):
        plan = self.care_plan_tracker.current_plan()
        child_entry = child_clean or '[本次未开口]'
        turn = self.mother_transcript[-2 * self.history:] + [('child', child_entry)]
        self.caregiver.begin_turn(
            caregiver='parent',
            text=delivered_text,
            plan=plan,
            cycle=cycle_num,
            response_bytes=response_bytes,
        )
        reply = self.caregiver.reply(turn)
        self._pending_commit = dict(
            kind='parent',
            turn=turn,
            reply=reply,
            utterance_kind=None,
        )
        if self.auto_commit:
            self.commit_pending_turn()
    self.parent_turns += 1
    part_trans = _build_pack_transitions(
        'parent', 'mengli', said_len, env_prefix_len, env_mask_spans, response_bytes + holdout_bytes,
    )
    return response, heldout, self._finalize_membrane_event(
        dict(
            {k: v for k, v in info.items() if k != 'text_reply'},
            channel='live_participant',
            source='parent',
            speaker=speaker,
            target_object_id='parent',
            participant_role=role,
            routing_reason='live_participant',
            active_floor=self.active_floor,
            book_excerpt=clean_utf8_excerpt(bytes(self.shared_page_bytes), max_chars=220),
            mother_bytes=said_len,
            book_body_bytes=int(len(ambient)),
            envelope_prefix_bytes=env_prefix_len,
            envelope_mask_spans=env_mask_spans,
            mother_reply=delivered_text,
            child_text=child_clean,
            ambient_match=int(info.get('match', 0)),
            match=len(_terms(child_clean) & _terms(raw_text)) if child_clean else 0,
        ),
        speaker_id='parent',
        addressee_id='mengli',
        is_action_consequence=False,
        source_transitions=part_trans,
    )


def _addressed_book(self, utterance_bytes, child_clean, explicit_payload, response_bytes, holdout_bytes):
    query_bytes = explicit_payload.encode('utf-8') if explicit_payload else utterance_bytes
    query_clean = explicit_payload or child_clean
    tag_arr, env_prefix_len, book_body_bytes, env_mask_spans = _plan_roster_prefix(self, response_bytes)
    book_resp, cont, info = self.books.navigate(query_bytes, query_clean, book_body_bytes, holdout_bytes)
    self.books.remember(book_resp, cont)
    self._observe_gaze_object('book', bytes(book_resp[:256]) if len(book_resp) > 0 else bytes(cont[:256]))
    self.active_floor = 'book'
    self.awaiting_reply_from = None
    self.spikes_since_mother += 1
    self.book_navigation_turns += 1
    self.ambient_fallback_turns += 1
    resp = np.concatenate((tag_arr, book_resp)) if env_prefix_len > 0 else book_resp
    page_preview = clean_utf8_excerpt(bytes(book_resp), max_chars=240)
    return resp, cont, self._finalize_membrane_event(
        dict(
            info,
            channel='book_addressed',
            source=info.get('source', 'text'),
            speaker='book',
            target_object_id='book',
            navigation_response_bytes=int(len(resp)),
            book_body_bytes=int(len(book_resp)),
            envelope_prefix_bytes=env_prefix_len,
            envelope_mask_spans=env_mask_spans,
            explicit_target='book',
            routing_reason='explicit_book',
            active_floor=self.active_floor,
            mother_bytes=0,
            text_reply=page_preview,
            book_excerpt=page_preview,
            child_text=child_clean,
        ),
        speaker_id='book',
        addressee_id='mengli',
        is_action_consequence=True,
        source_transitions=[dict(
            offset=0, speaker_id='book', addressee_id='mengli',
            mask_start=0, mask_end=env_prefix_len,
        )],
    )


def _tool_exchange(
    self, child_clean, explicit_target, explicit_payload, gaze_target,
    gaze_decision, send_target, observe_target, response_bytes, holdout_bytes,
):
    tool_hit = None
    tool_obj_id = None
    dual_tool_target = None
    if send_target is not None and (send_target.startswith('tool:') or self.handler_for(send_target) is not None):
        dual_tool_target = send_target
    elif observe_target is not None and (observe_target.startswith('tool:') or self.handler_for(observe_target) is not None):
        dual_tool_target = observe_target
    eff_tool_target = explicit_target if explicit_target is not None else (dual_tool_target or gaze_target)
    eff_tool_payload = explicit_payload if explicit_target is not None else child_clean
    tool_from_demo = False
    if self._tool_demo_queue:
        demo = self._tool_demo_queue.popleft()
        tool_hit = ('tool', demo['tool_name'], demo['output'])
        tool_obj_id = f'tool:{demo["tool_name"]}'
        tool_from_demo = True
    elif eff_tool_target is not None and eff_tool_target.startswith('tool:'):
        tname = eff_tool_target.split(':', 1)[1]
        fn = self.handler_for(eff_tool_target)
        if fn is not None:
            try:
                tout = str(fn(eff_tool_payload)).strip() or 'ok'
            except Exception as exc:
                tout = f'error: {exc}'
            tool_hit = ('tool', tname, tout)
            tool_obj_id = eff_tool_target
    elif eff_tool_target is not None and self.handler_for(eff_tool_target) is not None:
        handler = self.handler_for(eff_tool_target)
        label = self.presence_roster.get(eff_tool_target, {}).get('label', eff_tool_target)
        try:
            dout = str(handler(eff_tool_payload)).strip() or 'ok'
        except Exception as exc:
            dout = f'error: {exc}'
        tool_hit = ('object', label, dout)
        tool_obj_id = eff_tool_target
    else:
        legacy_tool = self._match_registered_tool(child_clean)
        if legacy_tool is not None:
            tool_hit = ('tool', legacy_tool[0], legacy_tool[1])
            tool_obj_id = f'tool:{legacy_tool[0]}'

    if tool_hit is not None:
        obj_kind, obj_name, obj_out = tool_hit
        src_label = f'工具:{obj_name}' if obj_kind == 'tool' else obj_name
        delivered_text = f'[{src_label}] {obj_out}'
        pack_plan = _plan_prefix_pack(self, obj_out, response_bytes, source_label=src_label)
        ambient, heldout, info = self.books.read(pack_plan['book_body_bytes'], holdout_bytes)
        response, said_len, env_prefix_len, env_mask_spans = _assemble_packed_response(pack_plan, ambient)
        self.books.remember(ambient, heldout)
        if tool_obj_id is not None:
            self._observe_gaze_object(tool_obj_id, delivered_text.encode('utf-8'))
        self._pending_tool_notes.append(f'刚刚与「{src_label}」交互，返回：{obj_out[:96]}')
        del self._pending_tool_notes[:-3]
        self.tool_turns += 1
        self.spikes_since_mother += 1
        self.active_floor = 'book'
        self.awaiting_reply_from = None
        via_gaze = (explicit_target is None and gaze_target == tool_obj_id)
        t_id = str(tool_obj_id or src_label)
        tool_trans = _build_pack_transitions(
            t_id, 'mengli', said_len, env_prefix_len, env_mask_spans, response_bytes + holdout_bytes,
        )
        return response, heldout, self._finalize_membrane_event(
            dict(
                {k: v for k, v in info.items() if k != 'text_reply'},
                channel=('tool' if obj_kind == 'tool' else 'dynamic_object'),
                source=('tool' if obj_kind == 'tool' else 'object'),
                speaker=src_label,
                target_object_id=t_id,
                tool_name=obj_name,
                explicit_target=explicit_target,
                gaze_decision=gaze_decision,
                routing_reason=(('gaze_tool' if obj_kind == 'tool' else 'gaze_object') if via_gaze else ('explicit_tool' if obj_kind == 'tool' else 'explicit_object')),
                active_floor=self.active_floor,
                mother_bytes=said_len,
                book_body_bytes=int(len(ambient)),
                envelope_prefix_bytes=env_prefix_len,
                envelope_mask_spans=env_mask_spans,
                mother_reply=delivered_text,
                child_text=child_clean,
                ambient_match=int(info.get('match', 0)),
                match=len(_terms(child_clean) & _terms(obj_out)) if child_clean else 0,
            ),
            speaker_id=t_id,
            addressee_id='mengli',
            is_action_consequence=(not tool_from_demo),
            source_transitions=tool_trans,
        )
    return None


def _reply_to_parent(
    self, child_clean, explicit_target, on_parent_floor, gaze_to_parent,
    gaze_decision, response_bytes, holdout_bytes,
):
    parent_meta = self.presence_roster.get('parent') or {}
    parent_label = str(parent_meta.get('label') or '爸爸')
    tag_arr, env_prefix_len, book_body_bytes, env_mask_spans = _plan_roster_prefix(self, response_bytes)
    book_resp, heldout, info = self.books.read(book_body_bytes, holdout_bytes)
    self.books.remember(book_resp, heldout)
    if child_clean:
        self._pending_tool_notes.append(f'孩子刚刚对{parent_label}说：「{child_clean[:96]}」')
        del self._pending_tool_notes[:-3]
    self.active_floor = 'book'
    self.awaiting_reply_from = None
    self.spikes_since_mother += 1
    ambient = np.concatenate((tag_arr, book_resp)) if env_prefix_len > 0 else book_resp
    ch_name = 'reply_to_parent' if (on_parent_floor or self.active_interlocutor == 'parent') else 'call_parent'
    r_reason = (
        'gaze_parent' if gaze_to_parent
        else 'social_floor_reply' if on_parent_floor
        else ('explicit_parent' if explicit_target == 'parent' else 'vocal_call_parent')
    )
    return ambient, heldout, self._finalize_membrane_event(
        dict(
            {k: v for k, v in info.items() if k != 'text_reply'},
            channel=ch_name,
            source='parent_reply',
            speaker=parent_label,
            target_object_id='parent',
            navigation_response_bytes=int(len(ambient)),
            book_body_bytes=int(len(book_resp)),
            envelope_prefix_bytes=env_prefix_len,
            envelope_mask_spans=env_mask_spans,
            explicit_target=explicit_target,
            gaze_decision=gaze_decision,
            routing_reason=r_reason,
            active_floor=self.active_floor,
            mother_bytes=0,
            mother_reply='',
            child_text=child_clean,
        ),
        speaker_id='book',
        addressee_id='mengli',
        is_action_consequence=True,
        source_transitions=[dict(
            offset=0, speaker_id='book', addressee_id='mengli',
            mask_start=0, mask_end=env_prefix_len,
        )],
    )


def _book_floor(
    self, utterance_bytes, child_clean, child_vocal, gaze_target,
    gaze_decision, send_target, observe_target, interaction_mode, response_bytes,
    holdout_bytes,
):
    is_navigation = bool(child_clean) and (send_target is None or send_target == 'book')
    tag_arr, env_prefix_len, book_body_bytes, env_mask_spans = _plan_roster_prefix(self, response_bytes)
    if is_navigation:
        book_resp, cont, info = self.books.navigate(utterance_bytes, child_clean, book_body_bytes, holdout_bytes)
        self.book_navigation_turns += 1
        channel = 'book_navigation'
        routing_reason = 'gaze_book_search' if (send_target == 'book' or gaze_target == 'book') else 'book_floor_navigation'
    else:
        book_resp, cont, info = self.books.read(book_body_bytes, holdout_bytes)
        self.quiet_spikes_since_mother += 1
        is_read_aloud = bool(child_vocal and send_target == 'none')
        channel = ('read_aloud_solo' if is_read_aloud else 'storybook_spike_fallback')
        routing_reason = (
            'dual_read_aloud_solo' if is_read_aloud
            else ('gaze_book_read' if (observe_target == 'book' or gaze_target == 'book') else 'quiet_book_continue')
        )
    self.books.remember(book_resp, cont)
    self._observe_gaze_object('book', bytes(book_resp[:256]) if len(book_resp) > 0 else bytes(cont[:256]))
    self.spikes_since_mother += 1
    self.active_floor = 'book'
    self.awaiting_reply_from = None
    self.ambient_fallback_turns += 1
    resp = np.concatenate((tag_arr, book_resp)) if env_prefix_len > 0 else book_resp
    gaze_chose_book = (
        (observe_target == 'book' or gaze_target == 'book')
        and isinstance(gaze_decision, dict)
        and bool(gaze_decision.get('sampled', False))
    )
    book_action_caused = bool(is_navigation or gaze_chose_book)
    page_preview = clean_utf8_excerpt(bytes(book_resp), max_chars=240)
    return resp, cont, self._finalize_membrane_event(
        dict(
            info,
            channel=channel,
            source=info.get('source', 'text'),
            speaker='book',
            target_object_id='book',
            send_target_id=(send_target if send_target is not None else ('book' if is_navigation else 'none')),
            observe_target_id=(observe_target if observe_target is not None else 'book'),
            interaction_mode=interaction_mode,
            navigation_response_bytes=int(len(resp)),
            book_body_bytes=int(len(book_resp)),
            envelope_prefix_bytes=env_prefix_len,
            envelope_mask_spans=env_mask_spans,
            routing_reason=routing_reason,
            gaze_decision=gaze_decision,
            active_floor=self.active_floor,
            mother_bytes=0,
            text_reply=page_preview,
            book_excerpt=page_preview,
            child_text=child_clean,
        ),
        speaker_id='book',
        addressee_id='mengli',
        is_action_consequence=book_action_caused,
        source_transitions=[dict(
            offset=0, speaker_id='book', addressee_id='mengli',
            mask_start=0, mask_end=env_prefix_len,
        )],
    )


@torch.no_grad()
def select_and_condition_target(engine, utterance: bytes, record: dict) -> dict | None:
    """Pre-world target-conditioned action selection: a = (target_id, utterance).

    Runs AFTER `_utter()` drafts `utterance` and BEFORE `causal_use_value.begin()`
    and `world.take()`, so:
      1. Wood's causal model evaluates `p(response | body, target_i, utterance)`
         for every in-scene object `i` via `a_tilde = a(u) + delta(k_i)`.
      2. Fast gaze habit + slow causal consequence prior jointly select `target_id`.
      3. `engine._internal_action[selected]` and the frozen causal query reflect
         the chosen target BEFORE `begin_use` freezes expectations.
    """
    from scripts.ib_local import gaze_pointer as _gp
    if not _gp.enabled(engine):
        return None
    prep = getattr(engine.world, 'prepare_gaze_candidates', None)
    if not callable(prep):
        return None
    candidates, meta = prep(utterance)
    if not candidates:
        return None

    gp = engine.model.gaze_pointer
    selected = int(record['choice'])
    for cid, intro in candidates:
        gp.ensure_object(engine, cid, intro)

    causal_values = None
    observe_causal_values = None
    null_causal_value = None
    state = getattr(engine, '_program_question_state', None)
    base_actions = getattr(engine, '_internal_action', None)
    base_src = getattr(engine, '_internal_source', None)
    has_wood = (
        state is not None
        and torch.is_tensor(base_actions)
        and torch.is_tensor(base_src)
        and selected < len(base_actions)
        and len(candidates) >= 1
    )
    has_cond_weights = (
        float(gp.target_to_action.weight.detach().abs().max().item()) > 0.0
        or float(gp._dual().observe_to_action.weight.detach().abs().max().item()) > 0.0
    )
    prior_status = 'unavailable_state' if not has_wood else 'unconditioned'
    prior_error = None
    if has_wood and has_cond_weights:
        try:
            from scripts.ib_local.causal_relation_program import mechanism
            from scripts.ib_local.causal_use_value import queries as use_queries
            from scripts.ib_local.finite_use_value import expected as finite_expected
            from scripts.ib_local.learnable_precision_scales import effective_ridge

            model = engine.model
            ridge = effective_ridge(model, engine.relation_ridge)
            raw_act = base_actions[selected:selected + 1]
            facts = use_queries(engine, state)
            # One batched evaluation for every `out` object, every `in` object and the
            # genuine null action (unconditioned a(u)); `'none'` is scored by the same
            # consequence model instead of an arbitrary 0 baseline, so a single book
            # in solo reading is compared against actually staying with herself.
            m_cands = len(candidates)
            out_acts = [gp.condition_action(raw_act, cid, observe_id=None) for cid, _ in candidates]
            in_acts = [gp.condition_action(raw_act, None, observe_id=cid) for cid, _ in candidates]
            cond_acts = torch.cat(out_acts + in_acts + [raw_act], dim=0)
            src_rows = base_src.reshape(1, -1).expand(cond_acts.shape[0], -1)
            dist = mechanism(model, state, src_rows, cond_acts, ridge=ridge)
            if getattr(engine, 'causal_use_arm', None) == 'C2' and facts:
                vals = finite_expected(engine, state, src_rows, cond_acts, dist, facts)
                causal_values = {cid: float(vals[i].item()) * 10.0 for i, (cid, _) in enumerate(candidates)}
                observe_causal_values = {cid: float(vals[m_cands + i].item()) * 10.0 for i, (cid, _) in enumerate(candidates)}
                null_causal_value = float(vals[2 * m_cands].item()) * 10.0
                prior_status = 'evaluated'
            else:
                causal_values = {cid: 0.0 for cid, _ in candidates}
                observe_causal_values = {cid: 0.0 for cid, _ in candidates}
                null_causal_value = 0.0
                prior_status = 'no_facts'
        except Exception as error:
            causal_values = None
            observe_causal_values = None
            null_causal_value = None
            prior_status = 'error'
            prior_error = f'{type(error).__name__}: {error}'[:240]
    elif has_wood:
        prior_status = 'unconditioned'

    gaze_dec = gp.select_interaction(
        engine,
        candidates=candidates,
        utterance_bytes=utterance,
        causal_values=causal_values,
        observe_causal_values=observe_causal_values,
        null_causal_value=null_causal_value,
        stumble_ratio=float(meta.get('stumble_ratio', 1.0)),
        nll_norm=float(meta.get('nll_norm', 0.0)),
        last_speaker=meta.get('last_speaker'),
        awaiting_from=meta.get('awaiting_from'),
    )
    gaze_dec['prior_status'] = prior_status
    if prior_error:
        gaze_dec['prior_error'] = prior_error
    chosen_id = gaze_dec['target_id']
    chosen_send = gaze_dec.get('send_target', chosen_id)
    chosen_obs = gaze_dec.get('observe_target', chosen_id)

    # Propagate chosen `(out, in)` condition into `_internal_action[selected]` and mother forecast
    # BEFORE `causal_use_value.begin()` freezes the pre-world expectation.
    if torch.is_tensor(base_actions) and selected < len(base_actions):
        delta = gp.target_offset(chosen_send, observe_id=chosen_obs, like=base_actions[selected])
        if float(delta.abs().max().item()) > 0.0:
            engine._internal_action = base_actions.clone()
            engine._internal_action[selected] = base_actions[selected] + delta
            forecasts = getattr(engine, '_program_forecasts', None)
            if isinstance(forecasts, dict) and state is not None and torch.is_tensor(base_src):
                forecasts['path']['mother'].pop('finite_expected', None)
                try:
                    from scripts.ib_local.causal_relation_program import mechanism
                    from scripts.ib_local.learnable_precision_scales import effective_ridge
                    ridge = effective_ridge(engine.model, engine.relation_ridge)
                    src_row = base_src.reshape(1, -1)
                    d_new = mechanism(engine.model, state, src_row, engine._internal_action, ridge=ridge)
                    forecasts['path']['mother'] = d_new
                except Exception:
                    pass
    return gaze_dec
