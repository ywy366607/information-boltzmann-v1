"""Advance an internal boundary and consolidate actual experiences without pulling the world."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer
from scripts.ib_local.language_navigation_kanli_v4c import (
    EVIDENCE_DEFINED_ZERO_IMMEDIATE,
    EVIDENCE_INTERNAL_CONSOLIDATION,
)
from scripts.ib_local.navigation_settlement import remember_action, replay_expression, settle_previous_action


class SelfEvolutionCompleted(Exception):
    """Internal control-flow signal: zero-observation self-evolution beat finished cleanly.

    Bypasses outer episode-slot post-commit hooks (which assume a real external observation
    was written to `memory[slot]`), preventing fabricated `long_successor == source` episodes
    from entering episodic memory, Wood replay, causal relations, or internal transitions.
    """
    def __init__(self, row: dict):
        super().__init__('self_evolution_completed')
        self.row = row


def _clear_question_context(model) -> None:
    if hasattr(model, '_question_context'):
        model._question_context = None
    if hasattr(model, '_question_input_mask'):
        model._question_input_mask = None
    if hasattr(model, '_question_output_mask'):
        model._question_output_mask = None


def _hear_own_expression(engine, utterance, utterance_probs, raw_self, ids_s, target_s, logp_s,
                         *, start_state=None, final_probability=None):
    """Advance the spoken prefix and read its endpoint without writing the Fast Table."""
    self_speech_nll = None
    if utterance:
        own = len(utterance)
        from scripts.ib_local.adaptive_hamiltonian import bridge_state
        from scripts.ib_local.language_action import peek
        from scripts.ib_local.question_language_port import observation_scope
        last_b = int(utterance[-1])
        p_last = final_probability if final_probability is not None else peek(engine.table, last_b)
        raw_full = np.concatenate((raw_self, np.array([last_b], np.uint8)))
        probs_full = np.concatenate((utterance_probs, np.asarray(p_last, np.float32).reshape(1, 256)), axis=0)
        ids_full = torch.as_tensor(raw_full[:-1].astype(np.int64), device=engine.device)[None]
        logp_full = torch.as_tensor(np.log(np.maximum(probs_full, 1e-6)), device=engine.device)[None]
        base_state = engine.recurrent if start_state is None else start_state
        start_state = bridge_state(engine.model, base_state.detach())
        with torch.no_grad():
            logits_self, next_state, _, h_self, _ = engine.model.predict_observed(ids_s, start_state, logp_s)
            self_speech_nll = float(F.cross_entropy(logits_self[0].float(), target_s[0]).item())
            with observation_scope(engine.model, own, own + 1):
                _, _, _, h_full, _ = engine.model.predict_observed(ids_full, start_state, logp_full, decode=False)
        engine.recurrent = next_state.detach()
        engine.pending = last_b
        feat_for_anchor = h_self.detach()
        raw_action_for_gaze = h_full[own].detach().clone().reshape(-1)
    else:
        base_src = getattr(engine, '_expression_decision_source', None)
        if not torch.is_tensor(base_src):
            base_src = getattr(engine, '_internal_source', None)
        if torch.is_tensor(base_src):
            feat_for_anchor = base_src.detach().reshape(1, -1)
        else:
            feat_for_anchor = torch.zeros(1, engine.model.encoder.in_features, device=engine.device)
        raw_action_for_gaze = feat_for_anchor[-1].detach().clone()
    return self_speech_nll, feat_for_anchor, raw_action_for_gaze


def _consolidate(engine, source, action, long_vec, feat_for_anchor, own, delayed, advantage):
    """Replay existing memories and evaluate the same held-out transitions before and after."""
    from scripts.ib_local.alif_executive import hippocampal_anchor_loss
    from scripts.ib_local.navigation_internal_rollout import next_boundary_prediction

    memory = engine.model.memory
    holdout_slots = None
    enc_tgt_pre = None
    self_cons_pre = None
    self_cons_post = None
    self_cons_fixed_post = None
    self_cons_coord_shift = None
    self_cons_norm_pre = None
    self_cons_norm_post = None
    self_cons_norm_g = 0.0
    self_cons_g = 0.0
    self_cons_samples = 0
    if hasattr(memory, 'internal_valid'):
        valid_int = (
            memory.occupied & memory.internal_valid & (memory.count == 1)
            & (memory.internal_stamp == memory.last_write)
        )
        pending_int = getattr(engine, 'internal_pending', None)
        if isinstance(pending_int, dict) and 'slot' in pending_int and pending_int['slot'] is not None:
            valid_int = valid_int.clone()
            valid_int[int(pending_int['slot'])] = False
        all_int_slots = torch.nonzero(valid_int).flatten()
        if len(all_int_slots) >= 24:
            n_hold = min(16, len(all_int_slots) // 4)
            probe_seed = ((int(getattr(memory, 'clock', 0)) * 1315423911) ^ int(len(all_int_slots)) ^ int(own)) & 0xFFFFFFFF
            probe_rng = np.random.default_rng(probe_seed)
            picks = probe_rng.choice(len(all_int_slots), n_hold, replace=False)
            holdout_slots = all_int_slots[torch.as_tensor(picks, device=all_int_slots.device)]
            self_cons_samples = int(len(holdout_slots))
            with torch.no_grad():
                h_src = memory.source[holdout_slots]
                h_act = memory.action[holdout_slots]
                h_nxt = memory.internal_next[holdout_slots]
                pred_pre = next_boundary_prediction(engine.model, h_src, h_act)
                enc_tgt_pre = engine.model.encoder(h_nxt).detach()
                self_cons_pre = float(F.mse_loss(pred_pre, enc_tgt_pre).item())
                self_cons_norm_pre = float(
                    F.mse_loss(F.normalize(pred_pre, dim=-1, eps=1e-6), F.normalize(enc_tgt_pre, dim=-1, eps=1e-6)).item()
                )

    engine.model._wood_nll = torch.zeros(2, device=engine.device)
    engine.model._near_outcome = long_vec
    engine._mother_boundary_target = None
    engine._exclude_internal_slots = holdout_slots
    try:
        outcome_loss, outcome_diag = engine._outcome_loss(source, action, long_vec)
        anchor_loss, anchor_diag = hippocampal_anchor_loss(
            engine, feat_for_anchor, exclude_internal_slots=holdout_slots,
        )
    finally:
        engine._exclude_internal_slots = None
    has_anchor = (
        anchor_diag['wood_replay_samples']
        + anchor_diag['internal_transition_samples']
        + anchor_diag['causal_program_replay']
    ) > 0 and anchor_loss.requires_grad
    total_loss = float(getattr(engine, 'outcome_weight', 0.1)) * outcome_loss
    if has_anchor:
        total_loss = total_loss + float(getattr(engine, 'outcome_weight', 0.1)) * anchor_loss

    updates_done = 0
    norms: list[float] = []
    if total_loss.requires_grad or delayed is not None:
        engine.optimizer.zero_grad(set_to_none=True)
        if total_loss.requires_grad:
            total_loss.backward()
        if delayed is not None:
            for p, g in zip(engine.params, delayed):
                if g is not None:
                    term = (-float(advantage)) * g.to(p.device, dtype=p.dtype)
                    p.grad = term if p.grad is None else (p.grad + term)
            engine.delayed_applied += 1
        grad_sq = 0.0
        for group in engine.groups:
            live = [p for p in group if p.grad is not None]
            if live:
                gn = float(torch.nn.utils.clip_grad_norm_(live, 1.0, foreach=True))
                grad_sq += gn * gn
        with protect_body_update(engine):
            step_optimizer(engine)
        norms.append(float(grad_sq ** 0.5))
        updates_done = 1

    if holdout_slots is not None and self_cons_pre is not None and enc_tgt_pre is not None:
        with torch.no_grad():
            h_src = memory.source[holdout_slots]
            h_act = memory.action[holdout_slots]
            h_nxt = memory.internal_next[holdout_slots]
            pred_post = next_boundary_prediction(engine.model, h_src, h_act)
            enc_tgt_post = engine.model.encoder(h_nxt).detach()
            self_cons_post = float(F.mse_loss(pred_post, enc_tgt_post).item())
            self_cons_fixed_post = float(F.mse_loss(pred_post, enc_tgt_pre).item())
            self_cons_coord_shift = float(F.mse_loss(enc_tgt_post, enc_tgt_pre).item())
            self_cons_norm_post = float(
                F.mse_loss(F.normalize(pred_post, dim=-1, eps=1e-6), F.normalize(enc_tgt_post, dim=-1, eps=1e-6)).item()
            )
        self_cons_norm_g = float(self_cons_norm_pre - self_cons_norm_post)
        rel_imp = self_cons_norm_g / max(float(self_cons_norm_pre), 0.05)
        self_cons_g = float(max(-0.05, min(0.05, 0.05 * rel_imp)))
    self_cons = dict(
        self_cons_pre=self_cons_pre,
        self_cons_post=self_cons_post,
        self_cons_fixed_pre=self_cons_pre,
        self_cons_fixed_post=self_cons_fixed_post,
        self_cons_coord_shift=self_cons_coord_shift,
        self_cons_norm_pre=self_cons_norm_pre,
        self_cons_norm_post=self_cons_norm_post,
        self_cons_norm_g=float(self_cons_norm_g),
        self_cons_g=float(self_cons_g),
        self_cons_samples=int(self_cons_samples),
    )
    return outcome_diag, anchor_diag, norms, updates_done, self_cons


def complete_self_evolution(
    *,
    engine,
    utterance: bytes,
    record: dict,
    probabilities: torch.Tensor,
    value_now: float,
    witness_pre: float,
    info: dict,
    option,
    baseline_context: str = 'default',
) -> dict:
    """Execute a genuine zero-external-pull internal self-evolution / self-talk beat (`in == 'none'`).

    Preserves continuous biological self-evolution WITHOUT fabricating observed memory transitions
    or leaking speech `_question_context` into world/witness scoring:
      1. Policy replay (`_policy_grad`) & delayed TD settlement run FIRST against the exact
         pre-turn state (`engine.recurrent`, `engine.bfss_momenta`) so `variable_expression`
         and `autonomous_cycle` boundary credit match bit-for-bit.
      2. If MengLi spoke (`u != b''`, pure self-talk / inner monologue), her 32-layer GDN
         hears her own bytes under `no_grad()` (zero LM cross-entropy self-training, zero Fast Table writes).
      3. Speech `_question_context` is explicitly cleared immediately after self-hearing (and in `finally:`)
         so `witness_post` and the next turn's `witness_pre` are never biased by leaked speech context.
      4. Hamiltonian BFSS `(S, P)` quiet physics evolves her recurrent state and momenta and refreshes
         live `PhaseSpaceBoltzmann` phase state.
      5. `_outcome_loss` + `hippocampal_anchor_loss` consolidate real historical memories without
         advancing `memory.clock` or writing any fabricated zero-observation episode slot.
    """
    from scripts.ib_local import bounded_reading_option, gaze_pointer as _gp
    from scripts.ib_local import phase_space_boltzmann as _psb
    from scripts.ib_local.alif_executive import _step_quiet_physics

    own = len(utterance)
    pending = int(engine.pending)
    utterance_probs = np.asarray(record['probs'], np.float32).reshape(-1, 256)

    try:
        from scripts.ib_local.variable_expression import issued_proposal, proposal_context
        issued = issued_proposal(engine, record)
        handover = issued.get('handover') if isinstance(issued, dict) else None
        has_shared_start = own > 0 and isinstance(handover, dict) and 'start_state' in handover
        # 1. Policy replay & delayed TD settlement FIRST (strictly before mutating recurrent/BFSS state!).
        if own > 0:
            init_b = int(handover['start_byte']) if has_shared_start else pending
            raw_self = np.concatenate((np.array([init_b], np.uint8), np.frombuffer(utterance, np.uint8)))
            ids_s, target_s, logp_s = engine._inputs(raw_self, utterance_probs)
        else:
            raw_self = None
            raw_dummy = np.array([pending, pending], np.uint8)
            prob_dummy = np.full((1, 256), 1.0 / 256.0, dtype=np.float32)
            ids_s, target_s, logp_s = engine._inputs(raw_dummy, prob_dummy)

        actor, actor_norm, policy_error = replay_expression(engine, target_s, own, record)

        delayed, advantage, td = settle_previous_action(engine, value_now)

        with proposal_context(engine.model, issued):
            self_speech_nll, feat_for_anchor, raw_action_for_gaze = _hear_own_expression(
                engine, utterance, utterance_probs, raw_self, ids_s, target_s, logp_s,
                start_state=(handover['start_state'] if has_shared_start else None),
                final_probability=(handover.get('final_probability') if has_shared_start else None),
            )

        # Clear speech-only question context immediately after self-hearing so witness scoring
        # and the next turn's witness_pre are never contaminated by leftover speech q.
        _clear_question_context(engine.model)

        bfss_change = _step_quiet_physics(engine)
        if _psb.enabled(engine):
            engine.model.phase_boltzmann.refresh_live_phase_state(engine, update_ema=False)

        # 3. Outcome & hippocampal consolidation on real historical memories, bracketed by a
        #    disjoint observe-only probe using an isolated local RNG (never shifting engine.replay_rng).
        if torch.is_tensor(getattr(engine, '_internal_boundary', None)):
            source = engine._internal_boundary.reshape(-1).detach().clone()
        elif getattr(engine, 'variable_expression_schema', None) == 1 and torch.is_tensor(
            getattr(engine, '_expression_decision_source', None)
        ):
            source = engine._expression_decision_source.reshape(-1).detach().clone()
        else:
            source = feat_for_anchor[0].detach().clone()
        draft_raw_action_l2 = None
        drafts = getattr(engine, '_draft_actions', None)
        if drafts and record['choice'] < len(drafts):
            draft_raw_action_l2 = float((drafts[record['choice']] - raw_action_for_gaze).norm().item())
        action = raw_action_for_gaze
        actual_send_id = info.get('send_target_id') or info.get('target_object_id')
        if _gp.enabled(engine):
            gp = engine.model.gaze_pointer
            if getattr(engine.world, 'event_world_v21', None) is not None:
                action = gp.recipient_action(action, engine._event_recipient_keys,
                                             getattr(engine, '_event_reference_key', None)).detach()
            else:
                action = gp.condition_action(action, actual_send_id, observe_id='none')
        long_vec = raw_action_for_gaze.detach().clone()

        q_logits_mod = getattr(engine.model, 'question_to_logits', None)
        q_hidden_mod = getattr(engine.model, 'question_to_hidden', None)
        q_logits_before = None if q_logits_mod is None else q_logits_mod.weight.detach().clone()
        q_hidden_before = None if q_hidden_mod is None else q_hidden_mod.weight.detach().clone()
        outcome_diag, anchor_diag, norms, updates_done, self_cons = _consolidate(
            engine, source, action, long_vec, feat_for_anchor, own, delayed, advantage,
        )

        # 4. Zero external bytes were observed: do NOT pad/advance memory.clock or commit a fabricated
        #    `long_successor == source` episode into episodic memory / Wood / causal relations.
        #    Settle pre-world causal_use & native_amortization receipts with `committed=False, slot=None`
        #    so per-turn teacher queues/checks reset cleanly without recording any fake world label.
        from scripts.ib_local.causal_use_value import settle as settle_use
        engine._resumed_open_call_outcome = None
        engine._finite_use_commit_pending = None
        engine._mother_boundary_target = None
        engine._internal_label = None
        if getattr(engine, 'causal_use_schema', None) == 1 and getattr(engine, 'causal_use_pending', None) is not None:
            _, use_receipt = settle_use(engine, 0.0, slot=None, merged=False)
        else:
            engine.causal_use_pending = None
            use_receipt = dict(skipped='self_evolution_no_external_observation')

        witness_post = engine.witness_nll()
        witness_g = float(witness_pre - witness_post)
        credit_mode = str(getattr(engine, 'self_cons_credit_mode', 'observe'))
        has_witness = len(getattr(engine, 'w_ids', ())) > 0
        if has_witness:
            g = witness_g
            ev_avail = True
        elif credit_mode == 'apply' and self_cons['self_cons_samples'] > 0:
            g = self_cons['self_cons_g']
            ev_avail = True
        else:
            g = witness_g
            ev_avail = False
        slot, merged = None, False

        # Update bodily interoception honestly for this internal self-evolution beat.
        self_cons_norm_post = self_cons['self_cons_norm_post']
        intero_surprise = (
            float(self_speech_nll)
            if self_speech_nll is not None
            else float(self_cons_norm_post if self_cons_norm_post is not None else outcome_diag.get('outcome_error', 0.0))
        )
        engine.intero_raw = np.array([
            intero_surprise,
            100.0 * float(g),
            float(outcome_diag.get('outcome_error', 0.0)),
        ], dtype=np.float64)
        engine.intero_stats.update(engine.intero_raw)

        option_receipt = bounded_reading_option.finish(engine, option)
        if _gp.enabled(engine):
            engine._gaze_boundary_context = dict(
                model=engine.model,
                source=source.detach().clone(),
                raw_action=raw_action_for_gaze,
                actual_target_id=actual_send_id,
                actual_observe_id='none',
                boundary_target=None,
                evidence_available=ev_avail,
            )

        self_ev_kind = EVIDENCE_INTERNAL_CONSOLIDATION if ev_avail else EVIDENCE_DEFINED_ZERO_IMMEDIATE
        remember_action(
            engine, record, actor, gain=g, slot=None,
            evidence_kind=self_ev_kind,
            evidence_available=ev_avail,
            baseline_context=baseline_context,
        )
        try:
            utterance.decode('utf-8')
            utf8 = True
        except UnicodeDecodeError:
            utf8 = False

        internal_channel = str(info.get('channel') or info.get('interaction_mode') or 'inner_monologue')
        internal_q_ctx = None
        q_turn_ctx = getattr(engine, '_question_turn_context', None)
        q_turn_rec = getattr(engine, '_question_turn_receipt', None)
        if q_logits_mod is not None and torch.is_tensor(q_turn_ctx):
            scope_cleared = (
                getattr(engine.model, '_question_context', None) is None
                and getattr(engine.model, '_question_input_mask', None) is None
                and getattr(engine.model, '_question_output_mask', None) is None
            )
            q_out = q_logits_mod(q_turn_ctx)
            internal_q_ctx = dict(
                context_norm=float(q_turn_ctx.norm()),
                support=(int(q_turn_rec['valid'].sum()) if isinstance(q_turn_rec, dict) and 'valid' in q_turn_rec else 0),
                slots=(q_turn_rec['slots'].tolist() if isinstance(q_turn_rec, dict) and 'slots' in q_turn_rec else []),
                stamps=(q_turn_rec['stamps'].tolist() if isinstance(q_turn_rec, dict) and 'stamps' in q_turn_rec else []),
                post_update_logit_norm=float(q_out.detach().norm()),
                decision_logit_norm=float(getattr(engine, '_question_initial_logit_norm', 0.0)),
                decision_byte_probability_tv=float(getattr(engine, '_question_initial_probability_tv', 0.0)),
                weight_step=(0.0 if q_logits_before is None else float((q_logits_mod.weight.detach() - q_logits_before).norm())),
                scope_cleared=scope_cleared,
            )
            if q_hidden_mod is not None:
                internal_q_ctx['conditional_transition'] = dict(
                    schema=1,
                    parameter_step=(0.0 if q_hidden_before is None else float((q_hidden_mod.weight.detach() - q_hidden_before).norm())),
                    input_positions=own + 1,
                    direct_speech_output_positions=own,
                    direct_world_output_positions=0,
                    scope_cleared=scope_cleared,
                )

        internal_causal_program = None
        q_roles = getattr(engine, '_program_question_roles', None)
        if isinstance(q_roles, dict):
            internal_causal_program = dict(
                evidence_committed=False,
                roles=dict(q_roles),
                pre_question=getattr(engine, '_program_pre_question', None),
            )

        internal_shared_unknown = None
        sq_rec = getattr(engine, '_shared_question_receipt', None)
        if getattr(engine, 'shared_unknown_schema', None) is not None and isinstance(sq_rec, dict):
            from scripts.ib_local.question_evidence_chain import (
                enabled as _qc_enabled,
                load_progress,
                record_concern_transition,
                record_participation,
                save_progress,
            )
            concern_tr = record_concern_transition(
                engine,
                sq_rec,
                internal_beat=True,
                channel=internal_channel,
                event_clock=int(getattr(engine, 'autonomous_event_clock', 0)),
                bfss_state_change=float(bfss_change),
                self_bytes=int(own),
            )
            q_chain_on = _qc_enabled(engine)
            archive = getattr(engine.model, '_causal_archive', None)
            if q_chain_on and archive is not None:
                with archive.db:
                    record_participation(
                        archive,
                        unknown_id=sq_rec['identity'],
                        episode_id=None,
                        event_clock=int(getattr(engine, 'autonomous_event_clock', 0)),
                        question_version=int(sq_rec['version']),
                        turn_kind='internal_self_evolution',
                        admitted=False,
                        admission_score=1.0 if concern_tr and concern_tr['transition'] in ('opened', 'continued', 'recalled') else 0.0,
                        admission_reason='internal_self_evolution_participation',
                        channel=internal_channel,
                    )
                    prog = load_progress(archive, sq_rec['identity'])
                    prog['internal_beats'] = int(prog.get('internal_beats', 0)) + 1
                    prog['last_channel'] = internal_channel
                    save_progress(archive, sq_rec['identity'], prog)
            q_state = getattr(engine, '_program_question_state', None)
            internal_shared_unknown = dict(
                sq_rec,
                concern_transition=concern_tr,
                revision=dict(
                    identity=sq_rec['identity'],
                    committed=False,
                    evidence_admitted=False,
                    participation_recorded=bool(q_chain_on and archive is not None),
                    version_before=int(sq_rec['version']),
                    version_after=int(sq_rec['version']),
                    support=(len({e.fact_id for e in q_state.constraints}) if q_state is not None else 0),
                    observed_episode=None,
                    meaning='internal self-evolution concern participation without external episode commit',
                ),
                candidate_count=(len(engine._binding_choices[-1]['features']) if getattr(engine, '_binding_choices', None) else 1),
                evidence_before=(len({e.fact_id for e in q_state.constraints}) if q_state is not None else 0),
                program_port=(q_state.binding.port.value if q_state is not None and q_state.binding is not None else sq_rec.get('role')),
            )

        internal_gen_rel = None
        if hasattr(engine, 'generative_relation_schema') and hasattr(engine, '_generative_query'):
            internal_gen_rel = dict(
                schema=1,
                query_role=engine._generative_query['role'],
                query_probabilities=list(engine._generative_query['alternatives']),
                internal_admission=list(getattr(engine, '_internal_admission', [])),
                internal_budget_hit=bool(getattr(engine, '_internal_budget_hit', False)),
                binding_replay_error=getattr(engine, '_binding_replay_error', None),
                same_U=True,
                observed_response_bound=False,
            )

        internal_joint_lang = None
        if isinstance(getattr(engine, '_joint_selection', None), dict) and hasattr(engine, '_joint_proposals'):
            internal_joint_lang = dict(
                engine._joint_selection,
                candidates=[v['words'].hex() for v in engine._joint_proposals],
                replay_max_error=getattr(engine, '_joint_proposal_replay_error', None),
                executed=(record['choice'] == 1),
                policy_credit='internal self-evolution exact one-byte path',
            )

        internal_row = dict(
            mode=engine.mode,
            choice=('silence', 'generate', 'reuse')[record['choice']],
            choice_probability=probabilities.tolist(),
            reused_slot=record['reused_slot'],
            utterance_hex=utterance.hex(),
            utf8_valid=utf8,
            spoke=bool(own),
            truncated=record['truncated'],
            external_bytes=0,
            self_bytes=own,
            world=info,
            response_nll=0.0,
            self_speech_nll=self_speech_nll,
            draft_raw_action_l2=draft_raw_action_l2,
            mother_response_nll=None,
            ambient_response_nll=None,
            heldout_pre_nll=None,
            heldout_post_nll=None,
            progress=None,
            fresh=True,
            joint_pre_nll=None,
            joint_post_nll=None,
            joint_progress=None,
            witness_pre=witness_pre,
            witness_post=witness_post,
            witness_g=witness_g,
            settlement_kind=engine.settlement_kind,
            settlement=g,
            metal_g=g,
            usable_signal=g,
            evidence_available=ev_avail,
            evidence_kind=self_ev_kind,
            baseline_context=baseline_context,
            target_object_id=info.get('target_object_id'),
            send_target_id=info.get('send_target_id'),
            observe_target_id='none',
            interaction_mode=info.get('interaction_mode'),
            witnesses=len(engine.w_ids),
            witness_admitted=engine.w_admitted,
            admitted=False,
            td_previous=td,
            value_now=value_now,
            delayed_actor_applied=engine.delayed_applied,
            actor_norm=actor_norm,
            policy_replay_max_error=policy_error,
            short_loss=0.0,
            long_loss=0.0,
            **outcome_diag,
            episode_slot=slot,
            episode_merged=merged,
            age_component_ablation=None,
            gradient_norms=norms,
            updates=updates_done,
            read_credit=dict(response=None, heldout=None),
            habit_logits=record['habit_logits'],
            imagination_offset=record['offset'],
            imagined_value=record['values'],
            precision=engine.precision(),
            critic_rms=None if engine.critic_error is None else float(np.sqrt(engine.critic_error)),
            interoception=engine.intero_raw.tolist(),
            causal_use=use_receipt,
            **({'question_context': internal_q_ctx} if internal_q_ctx is not None else {}),
            **({'causal_program': internal_causal_program} if internal_causal_program is not None else {}),
            **({'shared_unknown': internal_shared_unknown} if internal_shared_unknown is not None else {}),
            **({'generative_relation': internal_gen_rel} if internal_gen_rel is not None else {}),
            **({'joint_language_search': internal_joint_lang} if internal_joint_lang is not None else {}),
            self_evolution=dict(
                bfss_state_change=float(bfss_change),
                self_heard_bytes=int(own),
                self_speech_nll=self_speech_nll,
                self_cons_credit_mode=credit_mode,
                **self_cons,
                memory_committed=False,
                **anchor_diag,
            ),
            **({'bounded_reading_option': option_receipt} if option_receipt is not None else {}),
            world_learning=dict(
                schema=1,
                readings=[],
                settlement=0.0,
                source_roles=['self_evolution'],
                training_pieces=0,
                external_bytes_once=0,
                counterfactual_scope='zero-external-pull internal consolidation',
                meaning='endogenous BFSS + hippocampal replay without pulling external streams',
            ),
        )
        if hasattr(engine, 'plasticity_contract_state') or int(getattr(engine.optimizer, 'cpd_schema', 0) or 0) >= 3:
            from scripts.ib_local.plasticity_contract import finish_update
            finish_update(engine, internal_row)
        return internal_row
    finally:
        _clear_question_context(engine.model)
