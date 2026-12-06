"""One source-aware observation/learning/continuation transition.

The real stream is unchanged: caregiver bytes, background response, background
continuation. Each observed source is split into a learning prefix and a still
unlearned suffix. Score the suffix before/after learning that prefix, then learn
the suffix as part of the same life. Neither imagined text nor a source label
is a reward. The score is the existing joint predictive improvement, applied
to every observed source instead of only the background.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from scripts.ib_local.body_weight_update import protect_body_update
from scripts.ib_local import expression_feedback
from scripts.ib_local.language_navigation_kanli_v4c import (
    EVIDENCE_MEASURED_EXTERNAL,
    EVIDENCE_PENDING_UNMEASURED,
)
from scripts.ib_local.navigation_live_witness import frozen_table_logp
from scripts.ib_local.navigation_settlement import (
    remember_action, replay_expression, settle_previous_action, settlement_code,
)
from scripts.ib_local.revision_rules import Revision, revision_of
from scripts.ib_local.self_evolution import SelfEvolutionCompleted, complete_self_evolution
from scripts.ib_local.world_observation import (
    INTERACTIVE_SOURCES, StreamPiece, observe_piece, observed_pieces, predict_score, read_endpoint,
    read_isolated_reply, settle_sources, settle_sources_by_event,
)


def _pre_decision_baseline_context(engine) -> str:
    """Strictly pre-decision Umwelt presence context before sampling any action."""
    world = getattr(engine, 'world', None)
    if world is None:
        return 'default'
    roster = getattr(world, 'presence_roster', None)
    if isinstance(roster, dict):
        return 'mother_present' if 'mother' in roster else 'solo_scene'
    mother_present = getattr(world, 'mother_present', None)
    if mother_present is not None:
        return 'mother_present' if bool(mother_present) else 'solo_scene'
    return 'default'



def world_cycle_step(engine, directions, age_ablate=False, *, expressing=False):
    """Replace the primitive event; all existing outer learning/credit hooks run."""
    if age_ablate:
        raise ValueError('age ablation must use the declared source-aware stream contract')
    memory = engine.model.memory
    engine._identified_event_fact = None
    engine._gaze_boundary_context = None
    witness_pre = engine.witness_nll()
    source_time = int(memory.clock)
    pre_decision_ctx = _pre_decision_baseline_context(engine)
    from scripts.ib_local.event_participation import active_expression, pending_expressions
    from scripts.ib_local.event_world_runtime import adapter_of
    event_adapter = adapter_of(engine)
    receiving = event_adapter is not None and getattr(engine, '_event_receive_batch', None) is not None
    pending_expression = (active_expression(engine)
                          if receiving and getattr(engine, '_event_linked_reply', False) else None)
    slow_reply = getattr(engine, '_event_slow_reply', None) if pending_expression is not None else None
    roster = getattr(getattr(engine, 'world', None), 'presence_roster', None)
    engine._candidate_participants = tuple(sorted(k for k in roster if k != 'book')) if isinstance(roster, dict) else ('mother',)
    if event_adapter is not None:
        # Routing and observation order already exist at this boundary. The
        # causal query has to see the participant before _utter prepares it.
        ids = (tuple(s.producer_id for s in engine._event_receive_batch.spans)
               if receiving else tuple(getattr(engine, '_event_output_decision', {}).get('intended_recipients', ())))
        engine._current_target_participant = ids[0] if ids and (receiving or len(ids) == 1) else 'open'
        if slow_reply is not None:
            engine._current_target_participant = slow_reply.producer_id
    if pending_expression is not None:
        utterance, record = b'', pending_expression['record']
        engine._pending_record = record
    else:
        utterance, record = engine._utter()
    own = len(utterance)
    probabilities = torch.tensor(record['choice_logits']).softmax(-1)
    value_now = float((probabilities*torch.tensor(record['values'])).sum())
    planned_target = None
    if event_adapter is None:
        from scripts.ib_local.legacy_world_routing import select_and_condition_target
        planned_target = select_and_condition_target(engine, utterance, record)
    if isinstance(planned_target, dict):
        pt = str(planned_target.get('send_target') or planned_target.get('target_id') or 'mother')
        engine._current_target_participant = ('mother' if pt in ('book', 'none', '') else pt)
    elif event_adapter is None:
        engine._current_target_participant = 'mother'
    from scripts.ib_local.causal_use_value import begin as begin_use, settle as settle_use
    if pending_expression is not None:
        engine.causal_use_pending = pending_expression['causal_use']
    else:
        begin_use(engine, record)
    from scripts.ib_local import bounded_reading_option
    option = None if event_adapter is not None else bounded_reading_option.begin(engine)
    target_args = {} if planned_target is None else {'planned_target': planned_target}
    response, heldout, info = engine.world.take(utterance, engine.response_bytes, engine.holdout_bytes, **target_args)
    engine._wood_match = info['match'] > 0
    if info.get('self_evolution_beat'):
        row = complete_self_evolution(
            engine=engine,
            utterance=utterance,
            record=record,
            probabilities=probabilities,
            value_now=value_now,
            witness_pre=witness_pre,
            info=info,
            option=option,
            baseline_context=pre_decision_ctx,
        )
        if expressing:
            return row
        raise SelfEvolutionCompleted(row)
    external, pieces = observed_pieces(response, heldout, info)
    root_piece_count = len(pieces)
    inheritance_reply = None
    if receiving and pending_expression and (pending_expression.get('causal_use') or {}).get('selective_inheritance'):
        from scripts.ib_local.selective_inheritance import reply_span
        inheritance_reply = reply_span(pending_expression, info['membrane_batch'], event_adapter.store)
    causal_reply_target = None
    recipient_replies = {}
    expression_replies = {}
    shared_targets = ()
    if receiving:
        from scripts.ib_local import shared_contact
        shared_targets = shared_contact.completed(event_adapter.store, info['membrane_batch'],
                                                  pending_expressions(engine))
        expression_replies = expression_feedback.prepare(engine, pending_expressions(engine), info['membrane_batch'])
        contracts = {p['action_id']: p['recipient_condition'] for p in pending_expressions(engine)
                     if p.get('recipient_condition') is not None and p.get('shared_contact') is None}
        for span in info['membrane_batch'].spans:
            if (span.exposure_kind != 'first_exposure' or span.original_offset != 0
                    or len(span.reply_to_action_ids) != 1):
                continue
            issued = contracts.get(span.reply_to_action_ids[0])
            if issued is None:
                continue
            recipient_replies[span.event_id] = (span, dict(
                source=issued['source'], neutral=issued['neutral'],
                action=issued.get('by_recipient', {}).get(span.producer_id, issued['action']),
                event_id=span.event_id))
        from scripts.ib_local.lifecore_shadow_gate import get_shadow_gate
        _sg = get_shadow_gate(engine)
        if _sg is not None:
            _sg.record_post_receive(
                engine,
                shared_targets=shared_targets,
                membrane_batch=info.get('membrane_batch'),
                pending_list=pending_expressions(engine),
            )
    isolated_endpoints = {}
    for span, condition in recipient_replies.values():
        if span.byte_start:
            endpoint = read_isolated_reply(engine, external[span.byte_start:span.byte_end])
            isolated_endpoints[span.event_id] = endpoint
            vars(engine).setdefault('_boundary_recipient_observed', []).append(dict(condition, endpoint=endpoint))
    if slow_reply is not None:
        info['linked_reply_event_id'] = slow_reply.event_id
        if slow_reply.original_offset:
            event = event_adapter.store.events[slow_reply.event_id]
            complete_raw = event.envelope_prefix.encode('utf-8') + event.payload_bytes
            causal_reply_target = read_isolated_reply(engine, np.frombuffer(complete_raw, dtype=np.uint8).copy())
            info['response_target_reactivated_bytes'] = len(complete_raw)
        elif slow_reply.byte_start:
            causal_reply_target = isolated_endpoints.get(slow_reply.event_id)
            if causal_reply_target is None:
                causal_reply_target = read_isolated_reply(engine, external[slow_reply.byte_start:slow_reply.byte_end])
    for event_id, feedback in expression_replies.items():
        span = feedback['span']
        if 'forecast' in feedback and span.byte_start:
            endpoint = isolated_endpoints.get(event_id)
            if endpoint is None:
                endpoint = read_isolated_reply(engine, external[span.byte_start:span.byte_end])
            expression_feedback.record_endpoint(expression_replies, event_id, endpoint)
    block_end, block_info, block_error_start = len(external), info, 0
    timeline, heard_probs, errors, norms, credits, readings = [], [], [], [], [], []
    actor, actor_norm, policy_error, td = None, 0., 0., None
    delayed, advantage = None, 0.
    age_delivery = None
    pending = engine.pending
    first_diag, outcome_diag = None, {}
    write_side_diagnostics = None
    utterance_probs = np.asarray(record['probs'] if own else [], np.float32).reshape(-1, 256)
    raw_spans = info.get('envelope_mask_spans')
    if isinstance(raw_spans, (list, tuple)) and raw_spans:
        env_mask_spans = [(int(s), int(e)) for s, e in raw_spans if int(e) > int(s)]
    else:
        env_mask_end = max(0, int(info.get('envelope_prefix_bytes', 0)))
        env_mask_spans = [(0, env_mask_end)] if env_mask_end > 0 else []
    self_speech_nll = None
    draft_raw_action_l2 = None
    for index, piece in enumerate(pieces):
        chunk = external[piece.start:piece.end]
        action_tail = utterance[-1] if index == 0 and own else pending
        # Clip ALL masked identity-header spans overlapping this piece `[piece.start, piece.end)`,
        # including mid-piece speaker switches, and never drop masking on all-header pieces.
        from scripts.ib_local.alif_executive import _merge_mask_spans, _span_masked_table_probs
        piece_spans = _merge_mask_spans(
            [(sp_s - piece.start, sp_e - piece.start) for sp_s, sp_e in env_mask_spans],
            len(chunk),
        )
        # The frozen pre-update table is queried on the future suffix BEFORE
        # any byte of that suffix is committed to the live table.
        probe_raw, old_logp = None, None
        if piece.probe_start is not None:
            suffix = external[piece.probe_start:piece.probe_end]
            probe_raw = np.concatenate((chunk[-1:], suffix))
            prefix = np.concatenate((np.array([action_tail], np.uint8), chunk, suffix[:-1]))
            old_logp = torch.as_tensor(frozen_table_logp(engine.table, prefix)[len(chunk):],
                                      device=engine.device)[None]
        chunk_probs = _span_masked_table_probs(engine.table, int(action_tail), chunk, piece_spans)
        heard_probs.append(chunk_probs)
        if index == 0:
            raw = np.concatenate((np.array([pending], np.uint8),
                                  np.frombuffer(utterance, np.uint8), chunk))
            probs = np.concatenate((utterance_probs, chunk_probs))
        else:
            raw, probs = np.concatenate((np.array([pending], np.uint8), chunk)), chunk_probs
        ids, target, logp = engine._inputs(raw, probs)
        mask = torch.ones_like(target, dtype=torch.float32)
        if index == 0:
            if own > 0:
                mask[:, :own] = 0
            for ps, pe in piece_spans:
                mask[:, own + ps:own + pe] = 0
            # Finish the independent draft gradient before building the live
            # text graph. Both still read the same pre-update parameters.
            actor, actor_norm, policy_error = replay_expression(engine, target, own, record)
        else:
            for ps, pe in piece_spans:
                mask[:, ps:pe] = 0
        # Draft replay above uses speech context. Actual bytes have their own scoring scope.
        loss, next_state, features, diag = observe_piece(
            engine, directions, ids, target, logp,
            own=own if index == 0 else None,
            mask=mask if index == 0 or piece_spans else None,
        )
        timeline.append(features.detach())
        ce = F.cross_entropy(diag['logits'][0].detach(), target[0], reduction='none').cpu().numpy()
        if index == 0 and own > 0:
            self_speech_nll = float(ce[:own].mean())
        ce_keep = ce[mask[0].detach().cpu().numpy() > 0.5]
        errors.append(ce_keep if len(ce_keep) else (ce[own:] if (index == 0 and own < len(ce)) else ce))
        if index == 0:
            first_diag = diag
            delayed, advantage, td = settle_previous_action(engine, value_now)
        reading = None
        if probe_raw is not None:
            # q conditions speech only; the unlearned suffix is world input.
            q = getattr(engine.model, '_question_context', None)
            engine.model._question_context = None
            try:
                before = predict_score(engine, probe_raw, next_state, old_logp)
            finally:
                engine.model._question_context = q
            new_logp = torch.as_tensor(frozen_table_logp(engine.table, prefix)[len(chunk):],
                                      device=engine.device)[None]
            reading = dict(source=piece.source, event_id=piece.event_id, bytes=len(probe_raw)-1, pre=before)
        reply_endpoint = None
        recipient_reply, condition = recipient_replies.get(piece.event_id, (None, None))
        for span in (inheritance_reply, slow_reply if causal_reply_target is None else None,
                     recipient_reply if recipient_reply is not None and not recipient_reply.byte_start else None):
            if span is None or piece.event_id != span.event_id or piece.end != span.byte_end:
                continue
            if reply_endpoint is None:
                reply_endpoint = read_endpoint(engine, chunk[-1], next_state)
            if span is inheritance_reply:
                engine._event_inheritance_read = (span, reply_endpoint)
            if span is slow_reply:
                causal_reply_target = reply_endpoint
            if span is recipient_reply:
                vars(engine).setdefault('_boundary_recipient_observed', []).insert(
                    0, dict(condition, endpoint=reply_endpoint.detach().clone()))
        feedback = expression_replies.get(piece.event_id)
        if feedback and 'forecast' in feedback and 'target' not in feedback and piece.end == feedback['span'].byte_end:
            if reply_endpoint is None:
                reply_endpoint = read_endpoint(engine, chunk[-1], next_state)
            expression_feedback.record_endpoint(expression_replies, piece.event_id, reply_endpoint)
        if index == root_piece_count-1:
            all_features = torch.cat(timeline)
            short_at = min(own+memory.short, len(all_features)-1)
            long_at = min(memory.long, len(all_features)-1)
            source, action, long = all_features[0], all_features[own], all_features[long_at]
            if getattr(engine,'variable_expression_schema',None)==1:
                source=engine._expression_decision_source.reshape(-1)
            if torch.is_tensor(getattr(engine, '_internal_boundary', None)):
                source=engine._internal_boundary.reshape(-1)
            if pending_expression is not None:
                if pending_expression.get('source') is not None:
                    source = pending_expression['source'].to(engine.device).reshape(-1)
                if pending_expression.get('action') is not None:
                    action = pending_expression['action'].to(engine.device).reshape(-1)
            raw_action_for_gaze = action.detach().clone()
            drafts = getattr(engine, '_draft_actions', None)
            if drafts and record['choice'] < len(drafts):
                draft_raw_action_l2 = float((drafts[record['choice']] - raw_action_for_gaze).norm().item())
            actual_target_id = info.get('send_target_id') or info.get('target_object_id')
            actual_observe_id = info.get('observe_target_id')
            from scripts.ib_local import gaze_pointer as _gp
            if receiving and pending_expression is not None and 'conditioned_action' in pending_expression:
                # Issued address set and its decision-time geometry survive
                # intervening reads and changes of gaze or object fingerprints.
                action = pending_expression['conditioned_action'].to(action).reshape(-1)
            elif (event_adapter is None or pending_expression is not None) and _gp.enabled(engine) and (actual_target_id is not None or actual_observe_id is not None):
                # A checkpoint's pre-repair pending action keeps its inherited
                # condition until settled. New receipts carry the sent tensor.
                action = engine.model.gaze_pointer.condition_action(
                    action, actual_target_id, observe_id=actual_observe_id,
                )
            if receiving:
                # Features predict the NEXT byte: the final observed byte is
                # carried as `pending`, so its true endpoint is one read-only
                # continuation from next_state. No synthetic suffix is needed.
                batch_target = reply_endpoint if reply_endpoint is not None else read_endpoint(engine, chunk[-1], next_state)
                if slow_reply is not None and causal_reply_target is None:
                    raise RuntimeError('complete linked reply was not read')
                engine._mother_boundary_target = causal_reply_target if slow_reply is not None else batch_target
                if slow_reply is not None and len(info['membrane_batch'].spans) > 1:
                    engine._event_batch_endpoint = batch_target
                if getattr(engine, 'boundary_intervention_pending', None) is not None:
                    from scripts.ib_local.boundary_intervention import observe
                    observe(engine, batch_target)
            else:
                engine._capture_mother_response_boundary(all_features, own, len(external), info)
            outcome_loss, outcome_diag = engine._outcome_loss(source, action, long)
            loss = loss+engine.outcome_weight*outcome_loss
            observer = getattr(engine, '_selector_age_observer', None)
            if observer is not None and delayed is not None:
                age_delivery = observer.delivery(engine, td.get('advantage_head', advantage))
        elif option is not None and index >= root_piece_count:
            anchor_scale = float(engine.reading_option_spec.get('hippocampal_anchor_scale', 0.0))
            if anchor_scale > 0.0:
                from scripts.ib_local.alif_executive import hippocampal_anchor_loss
                anchor_loss, anchor_diag = hippocampal_anchor_loss(engine, features)
                if (anchor_diag['wood_replay_samples'] + anchor_diag['internal_transition_samples'] +
                        anchor_diag['causal_program_replay']) > 0:
                    loss = loss + (engine.outcome_weight * anchor_scale) * anchor_loss
                option.setdefault('hippocampal_anchors', []).append(anchor_diag)
        step_outcome = outcome_diag if index == root_piece_count - 1 else None
        if index == root_piece_count - 1 and shared_targets:
            diag['_shared_contact_targets'] = shared_targets
        with protect_body_update(engine, outcome=step_outcome, observe_write=True):
            norm = engine._advance(loss, features, diag, next_state,
                actor=delayed if index == root_piece_count-1 else None,
                advantage=advantage if index == root_piece_count-1 else 0.)
        if step_outcome is not None or write_side_diagnostics is None:
            write_side_diagnostics = getattr(engine, '_last_write_side_diagnostics', None)
        if 'shared_contact_learning' in diag:
            info['shared_contact_learning'] = diag['shared_contact_learning']
        norms.append(norm)
        credits.append(diag.get('read_credit'))
        pending = int(chunk[-1])
        if reading is not None:
            reading['post'] = predict_score(engine, probe_raw, engine.recurrent, new_logp)
            readings.append(reading)
        if option is not None and piece.end == block_end:
            block_nll = float(np.concatenate(errors[block_error_start:]).mean())
            more = bounded_reading_option.completed_block(engine, option, block_nll, block_info)
            if more:
                # Fast contextual retrieval has its own 960B cadence. Holding
                # an action does not pin the eight working fact anchors.
                if getattr(engine, 'past_present_coevolution_schema', None) == 1 or hasattr(engine.model.body, 'coevolution'):
                    from scripts.ib_local.past_present_coevolution import refresh_workset
                    option.setdefault('workset_refreshes', []).append(refresh_workset(engine))
                # The just-finished block has committed learning and S/P before
                # the world supplies another actual contiguous reading block.
                r, h, next_info = engine.world.take(b'', engine.response_bytes, engine.holdout_bytes)
                engine._wood_match = next_info['match'] > 0
                data, extra = observed_pieces(r, h, next_info)
                if len(data) != 960 or next_info['source'] != 'text':
                    raise ValueError('continued reading must deliver exactly 960 natural bytes')
                offset = len(external)
                if int(next_info['start']) != int(block_info['start'])+960:
                    raise ValueError('continued reading changed the actual world cursor')
                # The root reply target stays at its actual first 480B port;
                # source accounting covers every additional real byte.
                info = dict(info)
                if 'text_source_bytes' in info:
                    info['text_source_bytes'] = {k: v+next_info['text_source_bytes'][k]
                                                for k, v in info['text_source_bytes'].items()}
                    info['text_holdout_source_bytes'] = {k: v+next_info['text_source_bytes'][k]
                        for k, v in info['text_holdout_source_bytes'].items()}
                info['holdout_previously_seen_bytes'] += (
                    next_info['response_previously_seen_bytes']+next_info['holdout_previously_seen_bytes'])
                info['holdout_position_fresh'] = info['holdout_previously_seen_bytes'] == 0
                external = np.concatenate((external, data))
                pieces.extend(StreamPiece(p.source, offset+p.start, offset+p.end,
                    None if p.probe_start is None else offset+p.probe_start,
                    None if p.probe_end is None else offset+p.probe_end) for p in extra)
                block_end, block_info, block_error_start = len(external), next_info, len(errors)
    if delayed is not None:
        engine.delayed_applied += 1
    engine.pending = pending
    witness_post = engine.witness_nll()
    text_gain = (settle_sources_by_event(readings, allow_empty=True)
                 if event_adapter is not None else settle_sources(readings))
    episode_words = pending_expression['words'] if pending_expression is not None else utterance
    if getattr(engine, 'causal_use_arm', None) == 'C2':
        # Allocation depends on observed content and existing retention credit,
        # not on this event's reward. Know the actual individual/merged event
        # before scoring U, then publish its reward before any downstream read.
        slot, merged = memory.commit_experience(source, action, all_features[short_at], long,
            engine.model.encoder, episode_words, 0., source_time, observed_horizon=int(long_at))
        from scripts.ib_local.identified_event_credit import capture
        ep_pid = slow_reply.producer_id if slow_reply is not None else (info.get('speaker_id') or info.get('target_object_id'))
        capture(engine, source=source, action=action, short=all_features[short_at], long=long,
                words=episode_words, source_time=source_time, slot=slot, merged=merged, participant_id=ep_pid)
        g, use_receipt = settle_use(engine, text_gain, slot=slot, merged=merged)
        if not merged:
            memory.progress[slot] = g
    else:
        g, use_receipt = settle_use(engine, text_gain)
        slot, merged = memory.commit_experience(source, action, all_features[short_at], long,
            engine.model.encoder, episode_words, g, source_time, observed_horizon=int(long_at))
    if hasattr(engine, 'settlement_versions'):
        code = settlement_code(engine.settlement_kind)
        old = int(engine.settlement_versions[slot])
        engine.settlement_versions[slot] = code if not merged or old == code else 2
    evidence_available = bool(
        use_receipt is None
        or (
            bool(use_receipt.get('target_available', False))
            and (
                'finite_U' not in use_receipt
                or bool((use_receipt.get('finite_U') or {}).get('committed', False))
                or bool((use_receipt.get('finite_U') or {}).get('measured', False))
            )
        )
    )
    from scripts.ib_local import gaze_pointer as _gp
    if _gp.enabled(engine):
        engine._gaze_boundary_context = dict(
            model=engine.model,
            source=source.detach().clone(),
            raw_action=raw_action_for_gaze,
            actual_target_id=info.get('send_target_id') or info.get('target_object_id'),
            actual_observe_id=info.get('observe_target_id'),
            boundary_target=(
                None if getattr(engine, '_mother_boundary_target', None) is None
                else engine._mother_boundary_target.detach().clone()
            ),
            evidence_available=evidence_available,
        )
    ext_ev_kind = EVIDENCE_MEASURED_EXTERNAL if evidence_available else EVIDENCE_PENDING_UNMEASURED
    memory.option[slot] = record['choice']
    memory.feeling[slot] = record['feeling']
    remember_action(
        engine, record, actor, gain=g, slot=slot,
        evidence_kind=ext_ev_kind,
        evidence_available=evidence_available,
        baseline_context=pre_decision_ctx,
    )
    option_receipt = bounded_reading_option.finish(engine, option)
    if option_receipt is not None:
        engine.prev.update(duration_blocks=option_receipt['blocks'], raw_terminal_gain=g)
        engine.prev['g'] = g*option_receipt['terminal_gain_discount']
    engine.intero_raw = np.array([float(np.mean(np.concatenate(errors))), 100*g,
                                 float(first_diag['latent'])])
    engine.intero_stats.update(engine.intero_raw)
    nll = np.concatenate(errors)
    mother = int(info.get('mother_bytes', 0)) if info.get('source') in INTERACTIVE_SOURCES else 0
    try:
        utterance.decode('utf-8'); utf8 = True
    except UnicodeDecodeError:
        utf8 = False
    # Legacy names remain explicit aliases for one source, never presented as
    # the new aggregate. The full source ledger is the authoritative score.
    ambient = next((v for v in readings if v['source'] == 'ambient'), None)
    pre = ambient['pre'] if ambient else None
    post = ambient['post'] if ambient else None
    expression_credit, expression_updates = expression_feedback.learn(engine, expression_replies, readings)
    return dict(mode=engine.mode, choice=('silence','generate','reuse')[record['choice']],
        choice_probability=probabilities.tolist(), reused_slot=record['reused_slot'],
        utterance_hex=utterance.hex(), utf8_valid=utf8, spoke=bool(own),
        truncated=record['truncated'], external_bytes=len(external), self_bytes=own,
        world=info, response_nll=float(nll[:len(response)].mean()),
        self_speech_nll=self_speech_nll,
        draft_raw_action_l2=draft_raw_action_l2,
        mother_response_nll=float(nll[:mother].mean()) if mother else None,
        ambient_response_nll=float(nll[mother:len(response)].mean()) if mother<len(response) else None,
        heldout_pre_nll=pre, heldout_post_nll=post,
        progress=pre-post if ambient else None, fresh=bool(info['holdout_position_fresh']),
        joint_pre_nll=pre, joint_post_nll=post, joint_progress=pre-post if ambient else None,
        witness_pre=witness_pre,witness_post=witness_post,witness_g=witness_pre-witness_post,
        settlement_kind=engine.settlement_kind, settlement=g, metal_g=g, usable_signal=g,
        evidence_available=evidence_available,
        evidence_kind=ext_ev_kind,
        baseline_context=pre_decision_ctx,
        target_object_id=info.get('target_object_id'),
        send_target_id=info.get('send_target_id'),
        observe_target_id=info.get('observe_target_id'),
        interaction_mode=info.get('interaction_mode'),
        witnesses=len(engine.w_ids),witness_admitted=engine.w_admitted,admitted=False,
        td_previous=td,value_now=value_now,delayed_actor_applied=engine.delayed_applied,
        actor_norm=actor_norm,policy_replay_max_error=policy_error,
        **({'selector_age_delivery': age_delivery} if age_delivery is not None else {}),
        short_loss=float(first_diag['latent']),long_loss=float(first_diag['latent_long']),**outcome_diag,
        episode_slot=slot,episode_merged=merged,age_component_ablation=None,
        gradient_norms=norms,updates=len(pieces)+int(td is not None and engine.mode != 'silence')+expression_updates,
        expression_feedback=expression_credit,
        read_credit=dict(response=credits[0],heldout=credits[-1]),
        habit_logits=record['habit_logits'],imagination_offset=record['offset'],
        imagined_value=record['values'],precision=engine.precision(),
        critic_rms=None if engine.critic_error is None else float(np.sqrt(engine.critic_error)),
        interoception=engine.intero_raw.tolist(),
        causal_use=use_receipt,
        **({'three_tier_gate': getattr(engine, 'three_tier_gate_last', None)}
           if revision_of(engine) >= Revision.THREE_TIER else {}),
        **({'write_side_diagnostics': write_side_diagnostics}
           if revision_of(engine) >= Revision.THREE_TIER else {}),
        **({'bounded_reading_option': option_receipt} if option_receipt is not None else {}),
        world_learning=dict(schema=1,readings=readings,settlement=text_gain,
            source_roles=[p.source for p in pieces],training_pieces=len(pieces),
            external_bytes_once=len(external),counterfactual_scope='same actual future suffix before/after prefix learning',
            meaning='equal-role mean predictive gain; actual stream and observations retained'))


def receive_relation_step(engine, directions, age_ablate=False, *, observe=None):
    """Learn the observed bytes, store their boundary, then commit the priced relation."""
    archive = getattr(engine.model, '_causal_archive', None)
    if archive is not None:
        archive.prepare()
    previous = engine.internal_pending
    old_question_weight = engine.model.question_reactivation.weight.detach().clone()
    row, before = (engine._receive_observation(directions, age_ablate) if observe is None
                   else observe(engine, directions, age_ablate))
    engine._store_response_boundary(row, before)
    engine._store_question_receipt(row)
    engine._commit_observed_relation(row, archive, previous, old_question_weight)
    return row
