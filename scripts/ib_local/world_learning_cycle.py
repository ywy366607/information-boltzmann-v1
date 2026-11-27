"""One source-aware observation/learning/continuation transition.

The real stream is unchanged: caregiver bytes, background response, background
continuation. Each observed source is split into a learning prefix and a still
unlearned suffix. Score the suffix before/after learning that prefix, then learn
the suffix as part of the same life. Neither imagined text nor a source label
is a reward. The score is the existing joint predictive improvement, applied
to every observed source instead of only the background.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from scripts.ib_local.language_navigation_kanli_v4c import (
    EVIDENCE_DEFINED_ZERO_IMMEDIATE,
    EVIDENCE_INTERNAL_CONSOLIDATION,
    EVIDENCE_MEASURED_EXTERNAL,
    EVIDENCE_PENDING_UNMEASURED,
)
from scripts.ib_local.navigation_live_witness import frozen_table_logp
from scripts.ib_local.navigation_settlement import settlement_code
from scripts.ib_local.navigation_gain_units import td_gain_target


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


@dataclass(frozen=True)
class StreamPiece:
    source: str
    start: int
    end: int
    probe_start: int | None = None
    probe_end: int | None = None
    event_id: str | None = None
    mask_spans: tuple[tuple[int, int], ...] = ()
    exposure_kind: str = 'first_exposure'


_INTERACTIVE_SOURCES = ('mother', 'parent', 'tool', 'object')


def observed_pieces_from_spans(batch) -> tuple[np.ndarray, list[StreamPiece]]:
    """Build single-port learning pieces strictly from a `MembraneBatch`'s event spans.

    Never stitches across distinct events/sources; handles empty batches cleanly without padding.
    """
    data = np.asarray(batch.payload, dtype=np.uint8)
    if len(data) == 0 or not getattr(batch, 'spans', ()):
        return data, []
    pieces: list[StreamPiece] = []
    for sp in batch.spans:
        s, e = int(sp.byte_start), int(sp.byte_end)
        if e <= s:
            continue
        unmasked_start = s
        for ms, me in sorted(sp.mask_spans):
            if int(ms) <= unmasked_start < int(me):
                unmasked_start = min(e, int(me))
        unmasked_len = e - unmasked_start
        if e - s == 1 or unmasked_len < 2:
            pieces.append(StreamPiece(
                source=str(sp.producer_id), start=s, end=e,
                event_id=sp.event_id, mask_spans=sp.mask_spans, exposure_kind=sp.exposure_kind,
            ))
        else:
            middle = unmasked_start + unmasked_len // 2
            pieces.append(StreamPiece(
                source=str(sp.producer_id), start=s, end=middle,
                probe_start=middle, probe_end=e,
                event_id=sp.event_id, mask_spans=sp.mask_spans, exposure_kind=sp.exposure_kind,
            ))
            pieces.append(StreamPiece(
                source=str(sp.producer_id), start=middle, end=e,
                event_id=sp.event_id, mask_spans=sp.mask_spans, exposure_kind=sp.exposure_kind,
            ))
    if pieces and (pieces[0].start != 0 or pieces[-1].end != len(data)):
        raise ValueError('membrane span partition does not match payload boundaries')
    return data, pieces


def observed_pieces(response, continuation, info):
    """Partition only actual observations, preserving every byte and its order."""
    if isinstance(info, dict) and info.get('membrane_batch') is not None:
        return observed_pieces_from_spans(info['membrane_batch'])
    data = np.concatenate((response, continuation)).astype(np.uint8, copy=False)
    src = info.get('source')
    is_interactive = src in _INTERACTIVE_SOURCES
    mother = int(info.get('mother_bytes', 0)) if is_interactive else 0
    if not 0 <= mother <= len(response):
        raise ValueError('invalid actual caregiver boundary')
    fg_role = str(src) if is_interactive else 'mother'
    env_prefix = int(info.get('envelope_prefix_bytes', 0) or 0) if is_interactive else 0
    ranges = [(fg_role, 0, mother), ('ambient', mother, len(data))]
    pieces = []
    for source, start, end in ranges:
        if start == end:
            continue
        if end-start == 1:
            pieces.append(StreamPiece(source, start, end))
        elif start == 0 and is_interactive and 0 < env_prefix < end and (end - env_prefix) >= 2:
            middle = env_prefix + (end - env_prefix) // 2
            pieces.extend((StreamPiece(source, start, middle, middle, end),
                           StreamPiece(source, middle, end)))
        else:
            middle = start+(end-start)//2
            pieces.extend((StreamPiece(source, start, middle, middle, end),
                           StreamPiece(source, middle, end)))
    if not pieces or pieces[0].start != 0 or pieces[-1].end != len(data):
        raise ValueError('actual observation stream is incomplete')
    return data, pieces


def settle_sources(readings):
    """Product-of-source geometric score, reported in nats/byte per source.

    Equal source roles, rather than a manually tuned mother/background weight.
    Within each source all scored suffix bytes contribute once. A singleton
    source has no future sample and is explicitly unavailable, never zero gain.
    """
    valid = [r for r in readings if r['bytes'] > 0]
    if not valid or not all(np.isfinite(r['pre']) and np.isfinite(r['post']) for r in valid):
        raise ValueError('finite, genuinely scored future observations required')
    return float(np.mean([r['pre']-r['post'] for r in valid]))


def settle_sources_by_event(readings, *, allow_empty: bool = False) -> float:
    """Aggregate scored bytes within each `event_id` first so re-chunking never creates a 2nd reward."""
    valid = [r for r in readings if r.get('bytes', 0) > 0]
    if not valid:
        if allow_empty:
            return 0.0
        raise ValueError('finite, genuinely scored future observations required')
    if not all(np.isfinite(r['pre']) and np.isfinite(r['post']) for r in valid):
        raise ValueError('non-finite prediction score in readings')
    grouped: dict[str, tuple[float, int]] = {}
    for idx, r in enumerate(valid):
        key = str(r.get('event_id') or f'__src:{r.get("source", idx)}:{idx}')
        diff = float(r['pre'] - r['post'])
        b = int(r['bytes'])
        prev_sum, prev_b = grouped.get(key, (0.0, 0))
        grouped[key] = (prev_sum + diff * b, prev_b + b)
    per_event = [s / b for s, b in grouped.values() if b > 0]
    return float(np.mean(per_event)) if per_event else 0.0


def _predict_score(engine, raw, state, logp):
    ids = torch.as_tensor(raw[:-1].astype(np.int64), device=engine.device)[None]
    target = torch.as_tensor(raw[1:].astype(np.int64), device=engine.device)[None]
    with torch.no_grad():
        logits, _, _ = engine.model.predict(ids, state.detach(), logp)
        return float(F.cross_entropy(logits.flatten(0, 1), target.flatten()))


@torch.no_grad()
def _select_and_condition_target(engine, utterance: bytes, record: dict) -> dict | None:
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


class _SelfEvolutionCompleted(Exception):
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


def _complete_self_evolution_beat(
    *,
    engine,
    utterance: bytes,
    record: dict,
    probabilities: torch.Tensor,
    value_now: float,
    witness_pre: float,
    source_time: int,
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
    from scripts.ib_local.alif_executive import _step_quiet_physics, hippocampal_anchor_loss

    memory = engine.model.memory
    own = len(utterance)
    pending = int(engine.pending)
    utterance_probs = np.asarray(record['probs'], np.float32).reshape(-1, 256)

    try:
        # 1. Policy replay & delayed TD settlement FIRST (strictly before mutating recurrent/BFSS state!).
        if own > 0:
            raw_self = np.concatenate((np.array([pending], np.uint8), np.frombuffer(utterance, np.uint8)))
            ids_s, target_s, logp_s = engine._inputs(raw_self, utterance_probs)
        else:
            raw_dummy = np.array([pending, pending], np.uint8)
            prob_dummy = np.full((1, 256), 1.0 / 256.0, dtype=np.float32)
            ids_s, target_s, logp_s = engine._inputs(raw_dummy, prob_dummy)

        actor, actor_norm, policy_error, td = None, 0.0, 0.0, None
        delayed, advantage = None, 0.0
        if engine.mode != 'silence':
            actor, replay = engine._policy_grad(target_s, own, record)
            from scripts.ib_local.navigation_direct_read import replay_error
            policy_error = replay_error(replay, record)
            if policy_error > 1e-3:
                raise RuntimeError(f'sampled self-evolution policy replay differs: {policy_error}')
            actor_norm = float(torch.stack([g.norm() for g in actor if g is not None]).norm())

        if engine.prev is not None:
            same = engine.prev.get('settlement_kind', 'witness') == engine.settlement_kind
            td = engine._settle_previous(
                td_gain_target(engine, engine.prev['g'], value_now, same),
                same_kind=same,
            )
            if not same:
                td['objective_boundary'] = True
            delayed, advantage = td.pop('actor'), td['advantage']

        # 2. Self-hearing (when MengLi spoke `u != b''`) + continuous Hamiltonian BFSS `(S, P)` self-evolution.
        self_speech_nll = None
        if own > 0:
            from scripts.ib_local.adaptive_hamiltonian import bridge_state
            from scripts.ib_local.language_action import peek
            from scripts.ib_local.question_language_port import observation_scope
            last_b = int(utterance[-1])
            p_last = peek(engine.table, last_b)
            raw_full = np.concatenate((raw_self, np.array([last_b], np.uint8)))
            probs_full = np.concatenate((utterance_probs, np.asarray(p_last, np.float32).reshape(1, 256)), axis=0)
            ids_full = torch.as_tensor(raw_full[:-1].astype(np.int64), device=engine.device)[None]
            logp_full = torch.as_tensor(np.log(np.maximum(probs_full, 1e-6)), device=engine.device)[None]
            start_state = bridge_state(engine.model, engine.recurrent.detach())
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

        # Clear speech-only question context immediately after self-hearing so witness scoring
        # and the next turn's witness_pre are never contaminated by leftover speech q.
        _clear_question_context(engine.model)

        bfss_change = _step_quiet_physics(engine)
        if _psb.enabled(engine):
            engine.model.phase_boltzmann.refresh_live_phase_state(engine, update_ema=False)

        # 3. Outcome & hippocampal consolidation on real historical memories, bracketed by a
        #    disjoint observe-only probe using an isolated local RNG (never shifting engine.replay_rng).
        if getattr(engine, 'variable_expression_schema', None) == 1 and torch.is_tensor(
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
            action = engine.model.gaze_pointer.condition_action(action, actual_send_id, observe_id='none')
        long_vec = raw_action_for_gaze.detach().clone()

        holdout_slots = None
        enc_tgt_pre = None
        self_cons_pre = None
        self_cons_post = None
        self_cons_fixed_pre = None
        self_cons_fixed_post = None
        self_cons_coord_shift = None
        self_cons_norm_pre = None
        self_cons_norm_post = None
        self_cons_norm_g = 0.0
        self_cons_g = 0.0
        self_cons_samples = 0
        if hasattr(memory, 'internal_valid'):
            from scripts.ib_local.navigation_internal_rollout import next_boundary_prediction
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
                    self_cons_fixed_pre = self_cons_pre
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
        q_logits_mod = getattr(engine.model, 'question_to_logits', None)
        q_hidden_mod = getattr(engine.model, 'question_to_hidden', None)
        q_logits_before = None if q_logits_mod is None else q_logits_mod.weight.detach().clone()
        q_hidden_before = None if q_hidden_mod is None else q_hidden_mod.weight.detach().clone()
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
            from scripts.ib_local import encoder_subspace_metric as _esm
            with _esm.apply_to_step(engine):
                engine.optimizer.step()
            norms.append(float(grad_sq ** 0.5))
            updates_done = 1

        if holdout_slots is not None and self_cons_pre is not None and enc_tgt_pre is not None:
            from scripts.ib_local.navigation_internal_rollout import next_boundary_prediction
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

        # 4. Zero external bytes were observed: do NOT pad/advance memory.clock or commit a fabricated
        #    `long_successor == source` episode into episodic memory / Wood / causal relations.
        #    Settle pre-world causal_use & native_amortization receipts with `committed=False, slot=None`
        #    so per-turn teacher queues/checks reset cleanly without recording any fake world label.
        from scripts.ib_local.causal_use_value import settle as settle_use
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
        elif credit_mode == 'apply' and self_cons_samples > 0:
            g = float(self_cons_g)
            ev_avail = True
        else:
            g = witness_g
            ev_avail = False
        slot, merged = None, False

        # Update bodily interoception honestly for this internal self-evolution beat.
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
        engine.prev = dict(
            g=g,
            slot=None,
            actor=actor,
            inputs=record['critic_inputs'][record['choice']].detach(),
            value=float(record['values'][record['choice']]),
            choice=record['choice'],
            settlement_kind=engine.settlement_kind,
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
                self_cons_pre=self_cons_pre,
                self_cons_post=self_cons_post,
                self_cons_fixed_pre=self_cons_fixed_pre,
                self_cons_fixed_post=self_cons_fixed_post,
                self_cons_coord_shift=self_cons_coord_shift,
                self_cons_norm_pre=self_cons_norm_pre,
                self_cons_norm_post=self_cons_norm_post,
                self_cons_norm_g=float(self_cons_norm_g),
                self_cons_g=float(self_cons_g),
                self_cons_samples=int(self_cons_samples),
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
            from scripts.ib_local.plasticity_contract import record_step_receipt, settle_attributed_encoder_feedback
            fb = settle_attributed_encoder_feedback(engine, internal_row)
            record_step_receipt(engine, internal_row, feedback_receipt=fb)
        return internal_row
    finally:
        _clear_question_context(engine.model)


def world_cycle_step(engine, directions, age_ablate=False):
    """Replace the primitive event; all existing outer learning/credit hooks run."""
    if age_ablate:
        raise ValueError('age ablation must use the declared source-aware stream contract')
    memory = engine.model.memory
    engine._identified_event_fact = None
    engine._gaze_boundary_context = None
    witness_pre = engine.witness_nll()
    source_time = int(memory.clock)
    pre_decision_ctx = _pre_decision_baseline_context(engine)
    from scripts.ib_local.event_world_runtime import adapter_of, transport_take
    event_adapter = adapter_of(engine)
    receiving = event_adapter is not None and getattr(engine, '_event_receive_batch', None) is not None
    pending_expression = (getattr(engine, '_event_pending_expression', None)
                          if receiving and getattr(engine, '_event_linked_reply', False) else None)
    if pending_expression is not None:
        utterance, record = b'', pending_expression['record']
        engine._pending_record = record
    else:
        utterance, record = engine._utter()
    own = len(utterance)
    probabilities = torch.tensor(record['choice_logits']).softmax(-1)
    value_now = float((probabilities*torch.tensor(record['values'])).sum())
    planned_target = None if event_adapter is not None else _select_and_condition_target(engine, utterance, record)
    if isinstance(planned_target, dict):
        pt = str(planned_target.get('send_target') or planned_target.get('target_id') or 'mother')
        engine._current_target_participant = ('mother' if pt in ('book', 'none', '') else pt)
    elif event_adapter is not None:
        ids = (tuple(dict.fromkeys(s.producer_id for s in engine._event_receive_batch.spans))
               if receiving else tuple(getattr(engine, '_event_output_decision', {}).get('intended_recipients', ())))
        engine._current_target_participant = ids[0] if len(ids) == 1 else None
    else:
        engine._current_target_participant = 'mother'
    roster = getattr(getattr(engine, 'world', None), 'presence_roster', None)
    engine._candidate_participants = tuple(sorted(k for k in roster if k != 'book')) if isinstance(roster, dict) else ('mother',)
    from scripts.ib_local.causal_use_value import begin as begin_use, settle as settle_use
    if pending_expression is not None:
        engine.causal_use_pending = pending_expression['causal_use']
    else:
        begin_use(engine, record)
    from scripts.ib_local import bounded_reading_option
    option = None if event_adapter is not None else bounded_reading_option.begin(engine)
    if event_adapter is not None:
        response, heldout, info = engine.world.take(utterance, engine.response_bytes, engine.holdout_bytes)
    elif planned_target is not None:
        response, heldout, info = engine.world.take(utterance, engine.response_bytes, engine.holdout_bytes, planned_target=planned_target)
    else:
        response, heldout, info = engine.world.take(utterance, engine.response_bytes, engine.holdout_bytes)
    if info.get('self_evolution_beat'):
        row = _complete_self_evolution_beat(
            engine=engine,
            utterance=utterance,
            record=record,
            probabilities=probabilities,
            value_now=value_now,
            witness_pre=witness_pre,
            source_time=source_time,
            info=info,
            option=option,
            baseline_context=pre_decision_ctx,
        )
        raise _SelfEvolutionCompleted(row)
    external, pieces = observed_pieces(response, heldout, info)
    root_piece_count = len(pieces)
    block_end, block_info, block_error_start = len(external), info, 0
    timeline, heard_probs, errors, norms, credits, readings = [], [], [], [], [], []
    actor, actor_norm, policy_error, td = None, 0., 0., None
    delayed, advantage = None, 0.
    age_delivery = None
    pending = engine.pending
    first_diag, outcome_diag = None, {}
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
            if engine.mode != 'silence':
                actor, replay = engine._policy_grad(target, own, record)
                from scripts.ib_local.navigation_direct_read import replay_error
                policy_error = replay_error(replay, record)
                if policy_error > 1e-3:
                    raise RuntimeError(f'sampled world-cycle policy replay differs: {policy_error}')
                actor_norm = float(torch.stack([g.norm() for g in actor if g is not None]).norm())
        else:
            for ps, pe in piece_spans:
                mask[:, ps:pe] = 0
        has_piece_mask = bool(piece_spans)
        from scripts.ib_local.question_language_port import observation_scope
        from scripts.ib_local.native_retention_feedback import measure as measure_retention
        # Scope only the actual first prefix. Speculative drafts and their
        # policy replay run outside this scope, under the original speech q.
        if index == 0:
            with observation_scope(engine.model, own, ids.shape[1]):
                loss, next_state, features, diag = engine.model.objective(
                    ids, target, engine.recurrent, logp, directions, score_mask=mask)
                measure_retention(engine, ids, target, engine.recurrent, logp, diag, mask)
        else:
            if has_piece_mask:
                loss, next_state, features, diag = engine.model.objective(
                    ids, target, engine.recurrent, logp, directions, score_mask=mask)
                measure_retention(engine, ids, target, engine.recurrent, logp, diag, mask)
            else:
                loss, next_state, features, diag = engine.model.objective(
                    ids, target, engine.recurrent, logp, directions)
                measure_retention(engine, ids, target, engine.recurrent, logp, diag)
        timeline.append(features.detach())
        ce = F.cross_entropy(diag['logits'][0].detach(), target[0], reduction='none').cpu().numpy()
        if index == 0 and own > 0:
            self_speech_nll = float(ce[:own].mean())
        ce_keep = ce[mask[0].detach().cpu().numpy() > 0.5]
        errors.append(ce_keep if len(ce_keep) else (ce[own:] if (index == 0 and own < len(ce)) else ce))
        if index == 0:
            first_diag = diag
            if engine.prev is not None:
                same = engine.prev.get('settlement_kind', 'witness') == engine.settlement_kind
                td = engine._settle_previous(
                    td_gain_target(engine, engine.prev['g'], value_now, same),
                    same_kind=same,
                )
                if not same:
                    td['objective_boundary'] = True
                delayed, advantage = td.pop('actor'), td['advantage']
        reading = None
        if probe_raw is not None:
            # q conditions speech only; the unlearned suffix is world input.
            q = getattr(engine.model, '_question_context', None)
            engine.model._question_context = None
            try:
                before = _predict_score(engine, probe_raw, next_state, old_logp)
            finally:
                engine.model._question_context = q
            new_logp = torch.as_tensor(frozen_table_logp(engine.table, prefix)[len(chunk):],
                                      device=engine.device)[None]
            reading = dict(source=piece.source, event_id=piece.event_id, bytes=len(probe_raw)-1, pre=before)
        if index == root_piece_count-1:
            all_features = torch.cat(timeline)
            short_at = min(own+memory.short, len(all_features)-1)
            long_at = min(memory.long, len(all_features)-1)
            source, action, long = all_features[0], all_features[own], all_features[long_at]
            if getattr(engine,'variable_expression_schema',None)==1:
                source=engine._expression_decision_source.reshape(-1)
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
            if _gp.enabled(engine) and (actual_target_id is not None or actual_observe_id is not None):
                action = engine.model.gaze_pointer.condition_action(
                    action, actual_target_id, observe_id=actual_observe_id,
                )
            if receiving:
                # Features predict the NEXT byte: the final observed byte is
                # carried as `pending`, so its true endpoint is one read-only
                # continuation from next_state. No synthetic suffix is needed.
                from scripts.ib_local.language_action import peek
                with torch.no_grad():
                    last_id = torch.as_tensor([[int(chunk[-1])]], device=engine.device)
                    last_logp = torch.as_tensor(peek(engine.table, int(chunk[-1])),
                                               device=engine.device)[None, None]
                    q = getattr(engine.model, '_question_context', None)
                    engine.model._question_context = None
                    try:
                        _, _, _, endpoint, _ = engine.model.predict_observed(
                            last_id, next_state.detach(), last_logp, decode=False)
                    finally:
                        engine.model._question_context = q
                    engine._mother_boundary_target = endpoint.reshape(-1, endpoint.shape[-1])[-1].detach().clone()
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
        from scripts.ib_local import encoder_subspace_metric as _esm
        with _esm.apply_to_step(engine):
            norm = engine._advance(loss, features, diag, next_state,
                actor=delayed if index == root_piece_count-1 else None,
                advantage=advantage if index == root_piece_count-1 else 0.)
        norms.append(norm)
        credits.append(diag.get('read_credit'))
        pending = int(chunk[-1])
        if reading is not None:
            reading['post'] = _predict_score(engine, probe_raw, engine.recurrent, new_logp)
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
        ep_pid = info.get('speaker_id') or info.get('target_object_id')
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
    engine.prev = dict(g=g, slot=slot, actor=actor,
        inputs=record['critic_inputs'][record['choice']].detach(),
        value=float(record['values'][record['choice']]), choice=record['choice'],
        settlement_kind=engine.settlement_kind,
        evidence_kind=ext_ev_kind,
        evidence_available=evidence_available,
        baseline_context=pre_decision_ctx)
    option_receipt = bounded_reading_option.finish(engine, option)
    if option_receipt is not None:
        engine.prev.update(duration_blocks=option_receipt['blocks'], raw_terminal_gain=g)
        engine.prev['g'] = g*option_receipt['terminal_gain_discount']
    engine.intero_raw = np.array([float(np.mean(np.concatenate(errors))), 100*g,
                                 float(first_diag['latent'])])
    engine.intero_stats.update(engine.intero_raw)
    nll = np.concatenate(errors)
    mother = int(info.get('mother_bytes', 0)) if info.get('source') in _INTERACTIVE_SOURCES else 0
    try:
        utterance.decode('utf-8'); utf8 = True
    except UnicodeDecodeError:
        utf8 = False
    # Legacy names remain explicit aliases for one source, never presented as
    # the new aggregate. The full source ledger is the authoritative score.
    ambient = next((v for v in readings if v['source'] == 'ambient'), None)
    pre = ambient['pre'] if ambient else None
    post = ambient['post'] if ambient else None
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
        gradient_norms=norms,updates=len(pieces)+int(td is not None and engine.mode != 'silence'),
        read_credit=dict(response=credits[0],heldout=credits[-1]),
        habit_logits=record['habit_logits'],imagination_offset=record['offset'],
        imagined_value=record['values'],precision=engine.precision(),
        critic_rms=None if engine.critic_error is None else float(np.sqrt(engine.critic_error)),
        interoception=engine.intero_raw.tolist(),
        causal_use=use_receipt,
        **({'bounded_reading_option': option_receipt} if option_receipt is not None else {}),
        world_learning=dict(schema=1,readings=readings,settlement=text_gain,
            source_roles=[p.source for p in pieces],training_pieces=len(pieces),
            external_bytes_once=len(external),counterfactual_scope='same actual future suffix before/after prefix learning',
            meaning='equal-role mean predictive gain; actual stream and observations retained'))


def event_world_step(engine, adapter, directions, *, budget_bytes=None, now=None,
                     dispatch_idempotency_key=None):
    """Compatibility entry into the production native-body event scheduler."""
    from scripts.ib_local.event_world_runtime import step
    if getattr(engine.world, 'event_world_v21', None) is not adapter:
        raise ValueError('adapter must belong to the engine world')
    return step(engine, directions, now=now, budget_bytes=budget_bytes)
