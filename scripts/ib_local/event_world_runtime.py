"""Event transport around the existing complete body, not a second learner.

Receive and expression are separate checkpointable body boundaries. Expression
is heard once by the native internal-beat path. Its actor and frozen causal
query remain carried until the selected observation has actually arrived.
"""
from __future__ import annotations

import copy
import math
import numpy as np
import torch

from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan, CreditReceipt


# Decision-time readouts travel with the pending action. Recurrent state,
# parameters, optimizer moments and learned evidence continue to evolve.
_DECISION_FIELDS = (
    '_shared_question_receipt', '_generative_query', '_generated_program_forecasts',
    '_internal_source', '_internal_action', '_internal_forecast', '_internal_next_latent',
    '_internal_stay_latent', '_internal_encoder_weight', '_internal_packet',
    '_internal_offset', '_internal_delivered_offset', '_forecast', '_batch_baseline',
    '_episodic_decision_read', '_mother_pre_encoder', '_use_transport_pending',
    '_joint_selection', '_joint_proposals', '_joint_proposal_replay_error',
)


def capture_decision_context(engine):
    names = set(_DECISION_FIELDS) | {k for k in vars(engine) if k.startswith(('_program_', '_wood_'))}
    return copy.deepcopy({k: getattr(engine, k) for k in names if hasattr(engine, k)})


def restore_reply_context(engine, pending):
    from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints
    from scripts.ib_local.finite_use_value import score_state
    context = pending.get('decision_context')
    if context is None:
        # Older snapshots can resume only while their current query still names
        # the frozen action's question; otherwise the missing context is unknowable.
        expected = pending['causal_use']['finite']['state'].binding.identity
        if engine._program_question_state.binding.identity != expected:
            raise RuntimeError('pending reply checkpoint lacks its original decision context')
    else:
        for name, value in copy.deepcopy(context).items():
            setattr(engine, name, value)
    original = engine._program_question_state
    bank = engine.model.causal_relations
    live = bank.state(original.index)
    if (live.identity, live.generation) != (original.identity, original.generation):
        raise RuntimeError('pending reply relation identity was recycled')
    # Rebase this same question onto its current persisted supports. Intervening
    # learning stays committed; only this incoming event's marginal U is paid.
    question = _row(engine.model._causal_archive, original.binding.identity)
    state = _with_constraints(engine.model._causal_archive, live, question)
    engine._program_question_state = state
    engine._shared_question_receipt['version'] = question['version']
    for key in ('identity', 'generation', 'version'):
        engine._program_question_roles[key] = getattr(state, key)
    engine._program_question_roles['unknown_version'] = question['version']
    receipt = copy.deepcopy(pending['causal_use'])
    receipt['finite']['settlement_state'] = score_state(state)
    pending['causal_use'] = receipt
    # The next internal transition is observed at the actual receive boundary.
    engine._capture_boundary()


def adapter_of(engine):
    return getattr(engine.world, 'event_world_v21', None)


def pending_expressions(engine):
    active = getattr(engine, '_event_pending_expression', None)
    items = list(getattr(engine, '_event_deferred_expressions', ()))
    if active is not None and all(p['action_id'] != active['action_id'] for p in items):
        items.append(active)
    return items


def carry_expressions(engine, items, active=None):
    if active is None and items:
        active = items[-1]
    engine._event_pending_expression = active
    engine._event_deferred_expressions = [p for p in items if active is None or p['action_id'] != active['action_id']]
    adapter = adapter_of(engine)
    gp = getattr(engine.model, 'gaze_pointer', None)
    if adapter is not None and gp is not None:
        gp._protected_event_decisions = {
            adapter.store.actions[p['action_id']].decision_id
            for p in items if p['action_id'] in adapter.store.actions}


def select_input(engine, adapter, budget, now=None):
    adapter.poll_arrivals(now)
    # This decision selects bytes to read, not whom to address. Presence-only
    # objects remain available to output routing; STOP represents waiting.
    cues = [c for c in adapter.visible_cues(now=now) if c.get('readable_now', False)]
    gp = getattr(engine.model, 'gaze_pointer', None)
    if gp is None:
        raise RuntimeError('v21 requires the shared gaze scorer')
    dec = gp.select_attention_sequence(engine, cues, budget_bytes=budget, rng=engine.rng)
    plan = AttentionPlan(tuple(dec['selected_object_ids']), dec['decision_id'],
                         dec['stopped_by_policy'], dec['stopped_by_budget'])
    batch = adapter.consume(plan, budget_bytes=budget, now=now,
                            exclusive_reply_actions={p['action_id'] for p in pending_expressions(engine)})
    return batch, plan, dec


def prepare_recipients(engine):
    adapter = adapter_of(engine)
    cues = adapter.visible_cues()
    gp = engine.model.gaze_pointer
    dec = gp.select_action_recipients(engine, cues, utterance_bytes=b'', rng=engine.rng)
    engine._event_output_decision = dec
    # Existing language conditioning head receives the public recipient set.
    # Keep the ordered identities as the authoritative routing record.
    ids = tuple(dec['intended_recipients'])
    if ids:
        keys = torch.stack([gp.relative_fingerprint(i) for i in ids])
        engine._event_recipient_context = keys.sum(0) / max(1, len(ids)) ** 0.5
    else:
        engine._event_recipient_context = None
    return dec


def transport_take(engine, utterance):
    """Called at the native world's boundary. Receiving never dispatches."""
    adapter = adapter_of(engine)
    batch = getattr(engine, '_event_receive_batch', None)
    if batch is not None:
        social = [s for s in batch.spans if s.producer_id != 'book']
        first = batch.spans[0] if batch.spans else None
        info = dict(match=0, source='object' if social else 'text', channel='event_receive',
                    membrane_batch=batch, envelope_mask_spans=batch.global_mask_spans(),
                    mother_bytes=(social[0].byte_end if social and social[0].byte_start == 0 else 0),
                    speaker_id=first.producer_id if first else None,
                    target_object_id=first.producer_id if first else None,
                    observe_target_id=first.producer_id if first else None,
                    send_target_id=None, interaction_mode='event_receive',
                    holdout_position_fresh=True, holdout_previously_seen_bytes=0,
                    response_previously_seen_bytes=0, start=0)
        from scripts.ib_local.event_observation import batch_observation
        info.update(batch_observation(adapter, batch))
        return batch.payload, np.empty(0, np.uint8), info

    dec = engine._event_output_decision
    ids = tuple(dec['intended_recipients'])
    operation = 'speak' if utterance else 'wait'
    scope = ('directed_public' if ids else 'public_aloud') if utterance else 'private_internal'
    plan = ActionPlan(decision_id=dec['decision_id'], operation=operation,
                      intended_recipients=ids, audience_scope=scope, payload_bytes=utterance,
                      parent_context_event_ids=tuple(getattr(engine, '_event_last_consumed', ())),
                      policy_version=dec['policy_version'])
    receipt = adapter.dispatch(plan, idempotency_key=adapter.store.next_id('body_dispatch'))
    engine._event_dispatch_receipt = receipt
    engine._event_action_plan = plan
    # Freeze the real pre-response contract before the native internal path
    # clears its temporary no-observation receipt.
    engine._event_frozen_use = copy.deepcopy(getattr(engine, 'causal_use_pending', None))
    return np.empty(0, np.uint8), np.empty(0, np.uint8), dict(
        match=0, source='none', channel='event_expression', self_evolution_beat=True,
        child_text=bytes(utterance).decode('utf-8', 'replace'),
        send_target_ids=list(ids), audience_scope=scope, action_id=receipt['action_id'],
        **getattr(adapter, '_last_dispatch_metadata', {}),
        interaction_mode=('directed_speech' if ids else 'public_aloud') if utterance else 'chosen_silence',
        send_target_id=(ids[0] if len(ids) == 1 else None),
        observe_target_id='none', target_object_id=None, mother_bytes=0,
        holdout_position_fresh=False, holdout_previously_seen_bytes=0,
    )


def step(engine, directions, *, now=None, budget_bytes=None):
    from scripts.ib_local.world_learning_cycle import _SelfEvolutionCompleted
    adapter = adapter_of(engine)
    if adapter is None:
        raise RuntimeError('event world is not attached')
    adapter.poll_arrivals(now)
    phase = getattr(engine, '_event_phase', 'receive')
    saved_mode = engine.mode
    carried = pending_expressions(engine)
    # Completed no-response actions have no future external target. Preserve the
    # native previous record for internal credit, without dropping transient 502 /
    # `needs_reconciliation`, `failed`, `in_flight`, or `pending` jobs.
    for item in list(carried):
        aid = item['action_id']
        jobs = [j for j in adapter.store.jobs.values() if j.action_id == aid]
        replied = any(aid in e.reply_to_action_ids for e in adapter.store.events.values())
        if not replied and all(j.status == 'completed' and j.result_event_id is None for j in jobs):
            engine.prev = item['previous']
            carried = [p for p in carried if p['action_id'] != aid]
    carry_expressions(engine, carried)
    pending = getattr(engine, '_event_pending_expression', None)
    # This is a memory/resource bound on outstanding contracts, not a prescribed
    # dialogue duration. A full queue receives until a contract can be settled.
    capacity = int(getattr(engine, 'event_pending_capacity', 8))
    if phase == 'express' and len(carried) >= capacity:
        phase = 'receive'
        engine._event_phase = phase
    batch = plan = decision = None
    if phase == 'receive':
        budget = min(int(budget_bytes or adapter.default_budget_bytes), int(engine.model.max_chunk))
        batch, plan, decision = select_input(engine, adapter, budget, now)
        if batch.empty:
            # No content was consumed: this polling attempt has no learning
            # target. Do not evict a real delayed action with empty-read traces.
            gp = engine.model.gaze_pointer
            gp._pending_ledger.pop(decision.get('decision_id'), None)
            # An empty observation is a scheduling boundary, not a zero reward.
            # With no outstanding expression the body may next initiate speech.
            engine._event_phase = 'express' if len(carried) < capacity else 'receive'
            return dict(kind='event_wait', external_bytes=0, self_bytes=0, updates=0,
                        evidence_available=False, evidence_kind='pending_unmeasured',
                        event_world=dict(phase='receive', attention_decision=decision,
                                         event_ids=[], transport_only=True))
        linked_ids = {aid for span in batch.spans for aid in span.reply_to_action_ids}
        pending = next((p for p in carried if p['action_id'] in linked_ids), None)
        linked_pending = pending is not None
        if linked_pending:
            carry_expressions(engine, carried, pending)
        engine._event_linked_reply = bool(linked_pending)
        if linked_pending:
            restore_reply_context(engine, pending)
        engine._event_receive_batch = batch
        engine._policy_replay_fallback = False
        if not linked_pending:
            engine._joint_selection = dict(sampled=False, reason='attention_read')
            engine._joint_proposals = []
            engine._joint_proposal_replay_error = 0.0
        engine.mode = 'silence'  # No second expression or replay of already heard own bytes.
    else:
        prepare_recipients(engine)
    try:
        try:
            row = engine.step(directions)
        except _SelfEvolutionCompleted as done:
            row = done.row
    finally:
        engine.mode = saved_mode
        engine._event_receive_batch = None
        engine._event_linked_reply = False
        engine._event_recipient_context = None

    adapter.store.clocks.body_seq += 1
    if phase == 'express':
        ctx = getattr(engine, '_gaze_boundary_context', None) or {}
        dispatch = engine._event_dispatch_receipt
        chosen_q_state = getattr(engine, '_program_question_state', None)
        chosen_ptids = tuple(getattr(chosen_q_state, 'prior_template_ids', ()) or ())
        chosen_trials = tuple(getattr(chosen_q_state, 'trial_requests', ()) or ())
        if chosen_ptids or chosen_trials:
            prior_n = len(getattr(chosen_q_state, 'prior_constraints', ()) or ())
            exec_list = [
                dict(
                    template_id=str(tid),
                    version=int(ver),
                    participation='shared_prior',
                    prior_count=prior_n,
                )
                for tid, ver in chosen_ptids
            ]
            seen_e = {(x['template_id'], x['version']) for x in exec_list}
            for tr in chosen_trials:
                key_t = (str(tr.template_id), int(tr.version))
                if key_t not in seen_e:
                    seen_e.add(key_t)
                    exec_list.append(dict(
                        template_id=key_t[0],
                        version=key_t[1],
                        participation='probation_trial',
                        prior_count=0,
                    ))
            executed_templates = tuple(exec_list)
        else:
            executed_templates = tuple(
                getattr(engine, '_turn_executed_templates', ())
                or getattr(engine.model, '_last_executed_templates', ())
                or ()
            )
        voi_altered = bool(getattr(engine, '_turn_voi_altered_choice', False))
        last_expr = getattr(engine, '_last_expression_receipt', None) or {}
        out_dec = getattr(engine, '_event_output_decision', None) or {}
        handover_meta = dict(
            stops=copy.deepcopy(last_expr.get('stops') or []),
            handover_concern_delta=float(last_expr.get('handover_concern_delta', 0.0) or 0.0),
            handover_concern_features=tuple(last_expr.get('handover_concern_features') or ()),
        )
        # The native expression path already computed the exact actor score
        # and self-heard once. Carry it; never reconstruct it under new weights.
        new_pending = dict(
            record=copy.deepcopy(engine._pending_record),
            words=bytes(engine._event_action_plan.payload_bytes),
            previous=engine.prev,
            causal_use=engine._event_frozen_use,
            decision_context=capture_decision_context(engine),
            executed_templates=executed_templates,
            voi_altered_choice=voi_altered,
            voi_receipt=copy.deepcopy(out_dec.get('voi_receipt')),
            handover_receipt=handover_meta,
            source=ctx.get('source'), action=ctx.get('raw_action'),
            action_id=dispatch['action_id'],
        )
        engine._turn_executed_templates = []
        engine.model._last_executed_templates = []
        engine._turn_voi_altered_choice = False
        carry_expressions(engine, carried + [new_pending], new_pending)
        engine.prev = None  # pending external credit must not be paid as immediate zero
        engine._event_phase = 'receive'
        row['event_world'] = dict(phase=phase, dispatch=dispatch,
                                 recipients=list(engine._event_action_plan.intended_recipients))
    else:
        consumed = tuple(dict.fromkeys(s.event_id for s in batch.spans))
        engine._event_last_consumed = consumed
        # Native finite-U stays the policy objective. Text gain remains telemetry.
        receipt = CreditReceipt(
            settlement_id=adapter.store.next_id('settlement'),
            target_contract_id=str(engine.settlement_kind), target_version=1,
            feedback_event_ids=consumed,
            consumption_ids=tuple(s.consumption_id for s in batch.spans),
            related_decision_ids=tuple(getattr(engine, '_event_calm_decisions', ())) + (plan.decision_id,),
            measured_value=float(row.get('metal_g', 0.0)),
            evidence_kind=('measured_external' if row.get('evidence_available') else 'unavailable'),
            units='nats_per_latent_coordinate', measured_at=adapter.store.clocks.world_time,
        )
        results = adapter.deliver_credit(engine, receipt)
        engine._event_calm_decisions = []
        from scripts.ib_local import stage1_prior_and_ledger as _st1
        from scripts.ib_local import stage2_generative_templates as _st2
        from scripts.ib_local import stage3_autocatalytic_loop as _st3
        archive = getattr(engine.model, '_causal_archive', None)
        clock_now = int(getattr(engine.model.memory, 'clock', 0))
        executed_tmpls = ()
        settle_ctx_early = getattr(engine, '_last_decision_settlement_context', None) or {}
        real_base_early = settle_ctx_early.get('base_state')
        real_base_ptids = tuple(getattr(real_base_early, 'prior_template_ids', ()) or ())
        real_base_trials = tuple(getattr(real_base_early, 'trial_requests', ()) or ())
        if real_base_ptids or real_base_trials:
            prior_n_early = len(getattr(real_base_early, 'prior_constraints', ()) or ())
            exec_early = [
                dict(
                    template_id=str(tid),
                    version=int(ver),
                    participation='shared_prior',
                    prior_count=prior_n_early,
                )
                for tid, ver in real_base_ptids
            ]
            seen_early = {(x['template_id'], x['version']) for x in exec_early}
            for tr in real_base_trials:
                key_t = (str(tr.template_id), int(tr.version))
                if key_t not in seen_early:
                    seen_early.add(key_t)
                    exec_early.append(dict(
                        template_id=key_t[0],
                        version=key_t[1],
                        participation='probation_trial',
                        prior_count=0,
                    ))
            executed_tmpls = tuple(exec_early)
            voi_altered = bool(
                pending.get('voi_altered_choice', False)
                if (pending is not None and linked_pending)
                else getattr(engine, '_turn_voi_altered_choice', False)
            )
        elif pending is not None and linked_pending:
            executed_tmpls = tuple(pending.get('executed_templates') or ())
            voi_altered = bool(pending.get('voi_altered_choice', False))
        else:
            executed_tmpls = tuple(
                getattr(engine, '_turn_executed_templates', ())
                or getattr(engine.model, '_last_executed_templates', ())
                or ()
            )
            voi_altered = bool(getattr(engine, '_turn_voi_altered_choice', False))
        primary_tmpl = executed_tmpls[0] if executed_tmpls else None
        already_settled = (
            _st1.enabled(engine.model)
            and archive is not None
            and _st1.has_use_ledger_settlement(archive, receipt.settlement_id)
        )
        if _st1.enabled(engine.model) and archive is not None and not already_settled:
            cu = getattr(engine, 'causal_use_last', None) or {}
            unk_obj = getattr(getattr(engine, '_program_question_state', None), 'binding', None)
            unk_id = str(cu.get('unknown') or (unk_obj.identity if unk_obj is not None else 'unknown:0'))
            rel_info = cu.get('relation') or [0, 0, 0]
            rel_id = int(rel_info[0]) if isinstance(rel_info, (list, tuple)) and len(rel_info) > 0 else 0
            rel_ver = int(rel_info[2]) if isinstance(rel_info, (list, tuple)) and len(rel_info) > 2 else 0
            cur_pid = str(cu.get('participant_id') or getattr(engine, '_current_target_participant', None) or 'mother')
            prem_hash = _st1.premise_contract_hash(cur_pid, str((cu.get('finite_U') or {}).get('role') or 'mother'), rel_id)
            comps = cu.get('comparisons') or []
            b_mean = (sum(c.get('before', 0.0) for c in comps) / len(comps)) if comps else None
            a_mean = (sum(c.get('after', 0.0) for c in comps) / len(comps)) if comps else None
            fu = cu.get('finite_U') or {}
            obs_targets = tuple(fu.get('supports') or ())
            g_val = float(row.get('metal_g', 0.0))
            if not row.get('evidence_available'):
                m_status = 'unmeasured'
            elif g_val > 1e-4:
                m_status = 'settled_pos'
            elif g_val < -1e-4:
                m_status = 'settled_neg'
            else:
                m_status = 'settled_zero'
            comp_shifted = bool(comps and any(abs(float(c.get('after', 0.0)) - float(c.get('before', 0.0))) > 1e-6 for c in comps))
            altered = bool(executed_tmpls and (voi_altered or comp_shifted))
            primary_origin_op = None
            if primary_tmpl is not None:
                t_obj = _st2.load_template(
                    archive,
                    str(primary_tmpl['template_id']),
                    version=(int(primary_tmpl['version']) if primary_tmpl.get('version') is not None else None),
                )
                if t_obj is not None:
                    primary_origin_op = t_obj.metadata.get('origin_op_id')
            settle_ctx = getattr(engine, '_last_decision_settlement_context', None) or {}
            engine._last_decision_settlement_context = None
            last_obs_ev = settle_ctx.get('incoming_evidence') or getattr(engine, '_last_observed_evidence', None)
            dec_target = settle_ctx.get('incoming_decision_target')
            real_base_state = settle_ctx.get('base_state')
            cf_contribs = (
                _st2.measure_template_counterfactual_contributions(
                    engine.model,
                    archive,
                    executed_tmpls,
                    incoming_evidence=last_obs_ev,
                    base_state=real_base_state,
                    incoming_decision_target=dec_target,
                    ridge=float(getattr(engine, 'relation_ridge', 0.1)),
                )
                if (_st2.enabled(engine.model) and executed_tmpls and row.get('evidence_available'))
                else {}
            )
            primary_cf = cf_contribs.get(str(primary_tmpl['template_id']), {}) if primary_tmpl is not None else {}
            if primary_tmpl is not None and primary_tmpl['template_id'] in cf_contribs:
                ledger_gain = float(primary_cf['marginal_delta']) if primary_cf.get('measured') else None
                ledger_status = (
                    'unmeasured' if not primary_cf.get('measured')
                    else ('settled_pos' if ledger_gain > 1e-4 else ('settled_neg' if ledger_gain < -1e-4 else 'settled_zero'))
                )
            else:
                ledger_gain = g_val if row.get('evidence_available') else None
                ledger_status = m_status
            _st1.record_use_ledger(
                archive,
                use_id=f'use:{receipt.settlement_id}',
                created_clock=clock_now,
                source_event_ids=consumed,
                action_id=(pending['action_id'] if (pending is not None and linked_pending) else None),
                reply_to_action_id=(pending['action_id'] if (pending is not None and linked_pending) else None),
                unknown_id=unk_id,
                relation_id=rel_id,
                relation_version=rel_ver,
                program_id=(str(primary_tmpl['template_id']) if primary_tmpl is not None else None),
                program_version=(int(primary_tmpl['version']) if primary_tmpl is not None else None),
                premise_hash=prem_hash,
                coord_ver=_st1.coordinate_version(engine.model),
                used_at_decision=str(plan.decision_id),
                policy_version=int(decision.get('policy_version', 0)),
                retrieved=bool(consumed),
                altered_decision=altered,
                prediction_before_norm=b_mean,
                prediction_after_norm=a_mean,
                observed_target_ids=obs_targets,
                settlement_id=str(receipt.settlement_id),
                measurement_status=ledger_status,
                external_bytes=int(row.get('external_bytes', 0) or 0),
                origin_op_id=primary_origin_op,
                realized_gain_nats=ledger_gain,
            )
            if _st2.enabled(engine.model) and last_obs_ev is not None:
                from scripts.ib_local.causal_relation_program import Port as _Port
                non_seed_act = [t for t in _st2.list_templates(archive, active_only=True) if not t.metadata.get('seed')]
                frozen_prediction = ((pending.get('causal_use') or {}).get('formal_prediction')
                    if pending is not None and linked_pending
                    else (getattr(engine, 'causal_use_pending', None) or {}).get('formal_prediction'))
                if frozen_prediction is not None and row.get('evidence_available'):
                    _st2.record_common_event_prequential_scores(
                        engine.model,
                        archive,
                        non_seed_act,
                        last_obs_ev,
                        target_port=_Port.MOTHER,
                        ridge=float(getattr(engine, 'relation_ridge', 0.1)),
                        clock=clock_now,
                        frozen_snapshot=frozen_prediction,
                    )
                cur_frame = _st2.load_inference_frame(archive, unk_id, active_only=True)
                if cur_frame is not None:
                    upd_frame = _st2.update_frame_with_evidence(
                        archive, engine.model, cur_frame, last_obs_ev, templates=non_seed_act or None,
                        ridge=float(getattr(engine, 'relation_ridge', 0.1)), clock=clock_now,
                    )
                    lw_f = torch.tensor(upd_frame.log_weights, dtype=torch.float64)
                    w_f = lw_f.exp()
                    ent_f = float(-(w_f * lw_f.clamp_min(-50.0)).sum())
                    engine._stage3_last_template_entropy = ent_f
                    if len(upd_frame.candidate_ids) >= 2 and ent_f > 0.5 * math.log(len(upd_frame.candidate_ids)):
                        engine._active_concern = dict(unknown_id=unk_id, evidence_count=len(obs_targets), open_roles=(upd_frame.target_role,), entropy=ent_f)
                elif len(non_seed_act) >= 2:
                    inf_res = _st2.infer_missing_role(
                        engine.model, non_seed_act,
                        {_Port.CONDITION: last_obs_ev.source, _Port.ACTION: last_obs_ev.action, 'observed': last_obs_ev.outcome},
                        'template', archive=archive, stack_unknown_id=unk_id, clock=clock_now,
                        ridge=float(getattr(engine, 'relation_ridge', 0.1)),
                        observed_event_ids=((str(last_obs_ev.fact_id),) if last_obs_ev.fact_id else ()),
                    )
                    ent_f = float(inf_res.get('entropy_nats', 0.0))
                    engine._stage3_last_template_entropy = ent_f
                    if inf_res.get('open_concern'):
                        engine._active_concern = dict(unknown_id=unk_id, evidence_count=len(obs_targets), open_roles=('template',), entropy=ent_f)
            if _st3.enabled(engine.model) and executed_tmpls:
                seen_credit_tids: set[str] = set()
                for item in executed_tmpls:
                    tid = str(item['template_id'])
                    if tid in seen_credit_tids:
                        continue
                    seen_credit_tids.add(tid)
                    _st3.update_proposal_stats(
                        archive,
                        template_id=tid,
                        event_kind='executed',
                        clock=clock_now,
                    )
                    cf_item = cf_contribs.get(tid, {})
                    if row.get('evidence_available') and cf_item.get('measured') and cf_item.get('separable', True):
                        cf_delta = float(cf_item['marginal_delta'])
                        _st3.update_proposal_stats(
                            archive,
                            template_id=tid,
                            hit=(cf_delta > 1e-4),
                            event_kind='utility_settled',
                            dl_gain_nats=cf_delta,
                            clock=clock_now,
                        )
                        lc_res = _st2.update_template_lifecycle_from_use(archive, tid, cf_delta, clock=clock_now)
                        if lc_res.get('promoted'):
                            engine._stage3_promoted_templates_count = int(getattr(engine, '_stage3_promoted_templates_count', 0) or 0) + 1
        if _st3.enabled(engine.model) and archive is not None and row.get('evidence_available') and not already_settled:
            g_settled = float(row.get('metal_g', 0.0))
            dec_voi_rcpt = (decision or {}).get('voi_receipt')
            if dec_voi_rcpt is not None:
                row['stage3_voi_update'] = _st3.update_voi_policy_from_consequence(
                    engine,
                    archive,
                    voi_receipt=dec_voi_rcpt,
                    realized_g=g_settled,
                    clock=clock_now,
                )
            out_voi_rcpt = (pending or {}).get('voi_receipt') if linked_pending else None
            if out_voi_rcpt is not None:
                out_voi_upd = _st3.update_voi_policy_from_consequence(
                    engine,
                    archive,
                    voi_receipt=out_voi_rcpt,
                    realized_g=g_settled,
                    clock=clock_now,
                )
                row['stage3_out_voi_update'] = out_voi_upd
                row.setdefault('stage3_voi_update', out_voi_upd)
        if _st3.enabled(engine.model) and archive is not None and linked_pending and row.get('evidence_available') and not already_settled:
            h_rcpt = (pending or {}).get('handover_receipt') or {}
            if h_rcpt.get('stops') and h_rcpt.get('handover_concern_features'):
                row['stage3_handover_update'] = _st3.update_handover_policy_from_consequence(
                    engine,
                    archive,
                    stops=h_rcpt['stops'],
                    features=h_rcpt['handover_concern_features'],
                    realized_g=float(row.get('metal_g', 0.0)),
                    clock=clock_now,
                )
        engine._turn_executed_templates = []
        engine.model._last_executed_templates = []
        engine._turn_voi_altered_choice = False
        if _st2.enabled(engine.model) and archive is not None:
            recv_n = int(getattr(engine, '_stage2_receive_ticks', 0) or 0) + 1
            engine._stage2_receive_ticks = recv_n
            interval = max(1, int(getattr(engine, 'stage2_calm_interval', 4) or 4))
            if (recv_n % interval) == 0:
                st2_diag = _st2.induce_templates_in_calm_window(
                    engine,
                    max_candidates=int(getattr(engine, 'stage2_max_candidates', 8) or 8),
                    budget_ms=max(200.0, float(getattr(engine, 'stage2_budget_ms', 250.0) or 250.0)),
                    proposal_weights=getattr(engine, '_stage3_proposal_weights', None),
                    learning_action=getattr(engine, '_stage3_next_learning_action', None),
                    origin_op_id=getattr(engine, '_stage3_active_op_id', None),
                )
                row['stage2_templates'] = st2_diag
                if _st3.enabled(engine.model):
                    row['stage3_autocatalytic'] = _st3.run_stage3_closed_loop_step(
                        engine,
                        cues=adapter.visible_cues(),
                        stage2_diag=st2_diag,
                        clock=clock_now,
                    )
        if pending is not None and linked_pending:
            prior = pending['previous']
            prior.update(g=float(row.get('metal_g', 0.0)), slot=row.get('episode_slot'),
                         evidence_available=bool(row.get('evidence_available')),
                         evidence_kind=row.get('evidence_kind', 'pending_unmeasured'))
            engine.prev = prior
        if linked_pending:
            carried = [p for p in carried if p['action_id'] != pending['action_id']]
        carry_expressions(engine, carried)
        engine._event_phase = 'express' if len(carried) < capacity else 'receive'
        if carried and not linked_pending:
            engine.prev = None
        row['event_world'] = dict(phase=phase, event_ids=list(consumed),
                                 consumption_ids=list(receipt.consumption_ids),
                                 credit_results=results, attention_decision=decision,
                                 native_settlement=engine.settlement_kind)
    return row
