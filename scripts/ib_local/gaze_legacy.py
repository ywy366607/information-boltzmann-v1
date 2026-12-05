"""Pre-v21 single/dual-choice routing; retained for old checkpoints and explicit callers."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
from scripts.ib_local.gaze_sensory import classify_interaction_mode, encode_sensory_bytes, read_body_state


class LegacyGazeRouting:
    @torch.no_grad()
    def select_interaction(
        self,
        engine,
        *,
        candidates: list[tuple[str, bytes]],
        utterance_bytes: bytes,
        causal_values: dict[str, float] | None = None,
        observe_causal_values: dict[str, float] | None = None,
        null_causal_value: float | None = None,
        stumble_ratio: float = 1.0,
        nll_norm: float = 0.0,
        last_speaker: str | None = None,
        awaiting_from: str | None = None,
        allow_null_out: bool = True,
        allow_null_in: bool = True,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """Factorized O(1) `(out, in)` interaction selection over `(O ∪ {∅})²`.

        Orthogonal separation:
          - `utterance_bytes` decides whether MengLi speaks and what she says.
          - `send_target` (`out`) selects who receives her speech (`'none'` = pure self-talk / monologue).
          - `observe_target` (`in`) selects who she actively observes (`'none'` = no external pull / quiet self-evolution).
        """
        if not candidates:
            raise ValueError('gaze_pointer requires at least one in-scene candidate object')
        ids = [cid for cid, _ in candidates]
        for cid, intro in candidates:
            self.ensure_object(engine, cid, intro)

        dev = self.device
        dual = self._dual()
        spoke = bool(utterance_bytes)
        h = read_body_state(engine, d_model=self.d_model, device=dev)
        u = encode_sensory_bytes(engine, utterance_bytes, d_model=self.d_model, device=dev)
        has_speech = 1.0 if spoke else 0.0
        stumble_c = max(-1.0, min(3.0, float(stumble_ratio) - 1.0))
        nll_c = max(-2.0, min(4.0, float(nll_norm)))
        awaiting_flag = 1.0 if awaiting_from is not None else 0.0
        ctx = torch.tensor([stumble_c, has_speech, nll_c, awaiting_flag], device=dev, dtype=torch.float32)

        keys = torch.stack([self.relative_fingerprint(cid) for cid in ids], dim=0)  # [M, d_model]
        obj_states = self._other_state_batch(ids)
        rec_rows = [
            [1.0 if (last_speaker is not None and cid == last_speaker) else 0.0,
             1.0 if (awaiting_from is not None and cid == awaiting_from) else 0.0]
            for cid in ids
        ]
        recency = torch.tensor(rec_rows, device=dev, dtype=torch.float32)  # [M, 2]

        def _build_prior(vals_dict: dict[str, float] | None, include_null: bool) -> tuple[torch.Tensor, dict[str, float] | None]:
            n_tot = len(ids) + (1 if include_null else 0)
            if not vals_dict:
                return torch.zeros(n_tot, device=dev, dtype=torch.float32), None
            raw_vals = [float(vals_dict.get(cid, 0.0)) for cid in ids]
            null_v = 0.0
            if null_causal_value is not None and math.isfinite(float(null_causal_value)):
                null_v = float(null_causal_value)
            if not all(math.isfinite(v) for v in raw_vals):
                return torch.zeros(n_tot, device=dev, dtype=torch.float32), None
            # `'none'` enters the centering set with its own evaluated consequence value
            # (unconditioned action through the same causal model), so with a single
            # external object (solo book reading) Wood compares `book` against actually
            # not pulling input, independent of the overall level of expected value.
            all_vals = raw_vals + ([null_v] if include_null else [])
            mean_v = sum(all_vals) / float(len(all_vals))
            centered = [max(-2.0, min(2.0, (v - mean_v) * self.causal_prior_scale)) for v in all_vals]
            return (
                torch.tensor(centered, device=dev, dtype=torch.float32),
                {cid: round(raw_vals[i], 5) for i, cid in enumerate(ids)},
            )

        out_prior_full, causal_map = _build_prior(causal_values, bool(allow_null_out))
        obs_vals_eff = observe_causal_values if observe_causal_values is not None else causal_values
        in_prior_full, observe_map = _build_prior(obs_vals_eff, bool(allow_null_in))

        # 1) OUT channel (`send_target`): active whenever MengLi speaks; `'none'` when silent.
        out_ids = list(ids) + (['none'] if allow_null_out else [])
        out_sampled = False
        out_idx = None
        out_causal_prior = None
        if not spoke:
            send_target = 'none'
            send_probs_map = {'none': 1.0}
            send_habit_map = {'none': 0.0}
            out_entropy = 0.0
        else:
            out_obj_logits = self._compute_habit_logits(h, u, ctx, keys, recency, obj_states=obj_states)
            out_habit = (
                torch.cat((out_obj_logits, dual.out_null_logit.reshape(1)), dim=0)
                if allow_null_out else out_obj_logits
            )
            out_causal_prior = out_prior_full
            out_total = out_habit + out_causal_prior
            out_probs_t = F.softmax(out_total, dim=-1)
            out_probs_np = out_probs_t.detach().cpu().numpy().astype(np.float64)
            out_probs_np = out_probs_np / max(float(out_probs_np.sum()), 1e-12)
            out_idx = int(rng.choice(len(out_ids), p=out_probs_np)) if rng is not None else int(torch.multinomial(out_probs_t.clamp_min(1e-8), 1).item())
            send_target = out_ids[out_idx]
            out_sampled = (len(out_ids) > 1)
            out_entropy = float((-(out_probs_t * F.log_softmax(out_total, dim=-1)).sum()).item())
            send_probs_map = {cid: round(float(out_probs_np[i]), 4) for i, cid in enumerate(out_ids)}
            send_habit_map = {cid: round(float(out_habit[i].item()), 4) for i, cid in enumerate(out_ids)}

        # 2) IN channel (`observe_target`): always selects who MengLi actively observes (`O ∪ {∅}`).
        in_ids = list(ids) + (['none'] if allow_null_in else [])
        in_obj_logits = self._compute_observe_logits(h, u, ctx, keys, recency, obj_states=obj_states)
        in_habit = (
            torch.cat((in_obj_logits, dual.in_null_logit.reshape(1)), dim=0)
            if allow_null_in else in_obj_logits
        )
        in_causal_prior = in_prior_full
        in_total = in_habit + in_causal_prior
        in_probs_t = F.softmax(in_total, dim=-1)
        in_probs_np = in_probs_t.detach().cpu().numpy().astype(np.float64)
        in_probs_np = in_probs_np / max(float(in_probs_np.sum()), 1e-12)
        in_idx = int(rng.choice(len(in_ids), p=in_probs_np)) if rng is not None else int(torch.multinomial(in_probs_t.clamp_min(1e-8), 1).item())
        observe_target = in_ids[in_idx]
        in_sampled = (len(in_ids) > 1)
        in_entropy = float((-(in_probs_t * F.log_softmax(in_total, dim=-1)).sum()).item())
        in_probs_map = {cid: round(float(in_probs_np[i]), 4) for i, cid in enumerate(in_ids)}
        in_habit_map = {cid: round(float(in_habit[i].item()), 4) for i, cid in enumerate(in_ids)}

        # Primary legacy `target_id` for backwards-compatible telemetry & Wood consumers.
        primary_id = observe_target if observe_target != 'none' else (send_target if send_target != 'none' else 'none')
        mode_tag = classify_interaction_mode(spoke, send_target, observe_target)

        self._pending = dict(
            dual_channel=True,
            target_id=primary_id,
            send_target=send_target,
            observe_target=observe_target,
            interaction_mode=mode_tag,
            spoke=spoke,
            ids=list(ids),
            out_ids=list(out_ids),
            in_ids=list(in_ids),
            out_idx=out_idx,
            in_idx=in_idx,
            out_sampled=out_sampled,
            in_sampled=in_sampled,
            allow_null_out=bool(allow_null_out),
            allow_null_in=bool(allow_null_in),
            h=h.detach(),
            u=u.detach(),
            ctx=ctx.detach(),
            keys=keys.detach(),
            obj_states=(None if obj_states is None else obj_states.detach()),
            recency=recency.detach(),
            out_causal_prior=(None if out_causal_prior is None else out_causal_prior.detach()),
            in_causal_prior=in_causal_prior.detach(),
            probs=in_probs_map,
            send_probs=send_probs_map,
            observe_probs=in_probs_map,
            entropy=0.5 * (out_entropy + in_entropy) if out_sampled else in_entropy,
        )
        dec = dict(
            target_id=primary_id,
            send_target=send_target,
            observe_target=observe_target,
            interaction_mode=mode_tag,
            probs=in_probs_map,
            send_probs=send_probs_map,
            observe_probs=in_probs_map,
            habit_logits=in_habit_map,
            send_habit_logits=send_habit_map,
            causal_values=causal_map,
            observe_causal_values=observe_map,
            null_causal_value=(None if null_causal_value is None or causal_map is None else round(float(null_causal_value), 5)),
            observe_causal_prior={cid: round(float(in_prior_full[i].item()), 4) for i, cid in enumerate(in_ids)},
            entropy=round(float(self._pending['entropy']), 4),
            num_candidates=len(ids),
            sampled=bool(out_sampled or in_sampled),
            dual_channel=True,
        )
        self.last_decision = dec
        return dec


    @torch.no_grad()
    def select_target(
        self,
        engine,
        *,
        candidates: list[tuple[str, bytes]],
        utterance_bytes: bytes,
        causal_values: dict[str, float] | None = None,
        observe_causal_values: dict[str, float] | None = None,
        stumble_ratio: float = 1.0,
        nll_norm: float = 0.0,
        last_speaker: str | None = None,
        awaiting_from: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """Select in-scene Umwelt target by fusing fast gaze habit + slow causal consequence prior."""
        if not candidates:
            raise ValueError('gaze_pointer requires at least one in-scene candidate object')

        ids = [cid for cid, _ in candidates]
        for cid, intro in candidates:
            self.ensure_object(engine, cid, intro)

        if len(ids) == 1:
            self._pending = None
            dec = dict(
                target_id=ids[0],
                probs={ids[0]: 1.0},
                habit_logits={ids[0]: 0.0},
                causal_values=({ids[0]: float(causal_values[ids[0]])} if causal_values and ids[0] in causal_values else None),
                entropy=0.0,
                num_candidates=1,
                sampled=False,
            )
            self.last_decision = dec
            return dec

        dev = self.device
        h = read_body_state(engine, d_model=self.d_model, device=dev)
        u = encode_sensory_bytes(engine, utterance_bytes, d_model=self.d_model, device=dev)
        has_speech = 1.0 if utterance_bytes else 0.0
        stumble_c = max(-1.0, min(3.0, float(stumble_ratio) - 1.0))
        nll_c = max(-2.0, min(4.0, float(nll_norm)))
        awaiting_flag = 1.0 if awaiting_from is not None else 0.0
        ctx = torch.tensor([stumble_c, has_speech, nll_c, awaiting_flag], device=dev, dtype=torch.float32)

        key_list = [self.relative_fingerprint(cid) for cid in ids]
        keys = torch.stack(key_list, dim=0)  # [M, d_model]

        rec_rows = []
        for cid in ids:
            is_last = 1.0 if (last_speaker is not None and cid == last_speaker) else 0.0
            is_wait = 1.0 if (awaiting_from is not None and cid == awaiting_from) else 0.0
            rec_rows.append([is_last, is_wait])
        recency = torch.tensor(rec_rows, device=dev, dtype=torch.float32)  # [M, 2]

        habit_logits = self._compute_habit_logits(h, u, ctx, keys, recency)
        causal_prior = torch.zeros_like(habit_logits)
        causal_map = None
        if causal_values:
            raw_vals = [float(causal_values.get(cid, 0.0)) for cid in ids]
            if all(math.isfinite(v) for v in raw_vals):
                mean_v = sum(raw_vals) / float(len(raw_vals))
                centered = [max(-2.0, min(2.0, (v - mean_v) * self.causal_prior_scale)) for v in raw_vals]
                causal_prior = torch.tensor(centered, device=dev, dtype=torch.float32)
                causal_map = {cid: round(raw_vals[i], 5) for i, cid in enumerate(ids)}

        total_logits = habit_logits + causal_prior
        probs_t = F.softmax(total_logits, dim=-1)
        probs_np = probs_t.detach().cpu().numpy().astype(np.float64)
        probs_np = probs_np / max(float(probs_np.sum()), 1e-12)

        if rng is not None:
            chosen_idx = int(rng.choice(len(ids), p=probs_np))
        else:
            chosen_idx = int(torch.multinomial(probs_t.clamp_min(1e-8), 1).item())
        chosen_id = ids[chosen_idx]

        log_p = F.log_softmax(total_logits, dim=-1)
        entropy = float((-(probs_t * log_p).sum()).item())
        probs_map = {cid: round(float(probs_np[i]), 4) for i, cid in enumerate(ids)}
        habit_map = {cid: round(float(habit_logits[i].item()), 4) for i, cid in enumerate(ids)}

        self._pending = dict(
            target_id=chosen_id,
            chosen_idx=chosen_idx,
            ids=list(ids),
            h=h.detach(),
            u=u.detach(),
            ctx=ctx.detach(),
            keys=keys.detach(),
            recency=recency.detach(),
            causal_prior=causal_prior.detach(),
            probs=probs_map,
            entropy=entropy,
        )
        dec = dict(
            target_id=chosen_id,
            probs=probs_map,
            habit_logits=habit_map,
            causal_values=causal_map,
            entropy=round(entropy, 4),
            num_candidates=len(ids),
            sampled=True,
        )
        self.last_decision = dec
        return dec


    def settle_credit(
        self,
        metal_g: float | None,
        *,
        evidence_available: bool = True,
        boundary_context: dict | None = None,
    ) -> dict | None:
        """Update GazeObjectPointer from real `metal_g` AND target-conditioned response boundary MSE.

        Never updates gaze policy from missing-evidence zero gain (`evidence_available=False`).
        """
        pending = self._pending
        self._pending = None

        g_valid = (
            bool(evidence_available)
            and metal_g is not None
            and isinstance(metal_g, (int, float))
            and math.isfinite(metal_g)
        )

        # Check if we have a target-conditioned boundary supervision signal for `target_to_action` / `observe_to_action`.
        has_boundary = (
            isinstance(boundary_context, dict)
            and boundary_context.get('boundary_target') is not None
            and boundary_context.get('source') is not None
            and boundary_context.get('raw_action') is not None
            and (
                str(boundary_context.get('actual_target_id') or '') in self.fingerprints
                or str(boundary_context.get('actual_observe_id') or '') in self.fingerprints
            )
            and boundary_context.get('model') is not None
        )

        # Even when an un-scored internal turn (`in == 'none'`) has `g_valid == False`,
        # keep symmetric Active-Inference entropy regularization active on dual-channel
        # decisions (with ZERO reward/advantage) to prevent one-way dark-room collapse.
        dual_entropy_only = (
            pending is not None
            and bool(pending.get('dual_channel'))
            and (not g_valid)
            and bool(pending.get('out_sampled') or pending.get('in_sampled'))
        )

        if (pending is None or (not g_valid and not dual_entropy_only)) and not has_boundary:
            return None

        dev = self.device
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        gaze_adv = None
        entropy_val = None
        g_val = float(metal_g) if g_valid else None
        boundary_mse_val = None
        other_model_receipt = None
        target_id = (
            pending['target_id'] if pending is not None
            else str(boundary_context['actual_target_id']) if has_boundary
            else None
        )

        # Deferred state update payload for `_OtherWorldModel` (applied after optimizer step).
        pending_other_update = None

        with torch.enable_grad():
            if pending is not None and (g_valid or dual_entropy_only):
                if g_valid:
                    steps = int(self.step_count.item())
                    base_g = float(self.baseline_g.item()) if steps > 0 else g_val
                    gaze_adv = max(-0.25, min(0.25, g_val - base_g))
                if pending.get('dual_channel'):
                    dual = self._dual()
                    ent_terms = []
                    p_obj_states = pending.get('obj_states')
                    if pending.get('out_sampled') and pending.get('out_idx') is not None:
                        o_obj = self._compute_habit_logits(
                            pending['h'], pending['u'], pending['ctx'], pending['keys'], pending['recency'],
                            obj_states=p_obj_states,
                        )
                        o_h = (
                            torch.cat((o_obj, dual.out_null_logit.reshape(1)), dim=0)
                            if pending.get('allow_null_out') else o_obj
                        )
                        o_logits = o_h + pending['out_causal_prior']
                        o_lp = F.log_softmax(o_logits, dim=-1)
                        o_ent = -(o_lp.exp() * o_lp).sum()
                        if g_valid:
                            total_loss = total_loss - (gaze_adv * o_lp[int(pending['out_idx'])])
                        total_loss = total_loss - (self.entropy_coef * o_ent)
                        ent_terms.append(float(o_ent.item()))
                    if pending.get('in_sampled') and pending.get('in_idx') is not None:
                        i_obj = self._compute_observe_logits(
                            pending['h'], pending['u'], pending['ctx'], pending['keys'], pending['recency'],
                            obj_states=p_obj_states,
                        )
                        i_h = (
                            torch.cat((i_obj, dual.in_null_logit.reshape(1)), dim=0)
                            if pending.get('allow_null_in') else i_obj
                        )
                        i_logits = i_h + pending['in_causal_prior']
                        i_lp = F.log_softmax(i_logits, dim=-1)
                        i_ent = -(i_lp.exp() * i_lp).sum()
                        if g_valid:
                            total_loss = total_loss - (gaze_adv * i_lp[int(pending['in_idx'])])
                        total_loss = total_loss - (self.entropy_coef * i_ent)
                        ent_terms.append(float(i_ent.item()))
                    entropy_val = (sum(ent_terms) / len(ent_terms)) if ent_terms else 0.0
                else:
                    chosen_idx = int(pending['chosen_idx'])
                    habit_logits = self._compute_habit_logits(
                        pending['h'], pending['u'], pending['ctx'], pending['keys'], pending['recency'],
                    )
                    logits = habit_logits + pending['causal_prior']
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    entropy = -(probs * log_probs).sum()
                    entropy_val = float(entropy.item())
                    total_loss = total_loss - (gaze_adv * log_probs[chosen_idx]) - (self.entropy_coef * entropy)

            if has_boundary:
                model = boundary_context['model']
                src = boundary_context['source'].detach().to(device=dev, dtype=torch.float32).reshape(1, -1)
                raw_act = boundary_context['raw_action'].detach().to(device=dev, dtype=torch.float32).reshape(1, -1)
                tgt_feat = boundary_context['boundary_target'].detach().to(device=dev, dtype=torch.float32).reshape(1, -1)
                tid = str(boundary_context['actual_target_id'])
                obs_tid = boundary_context.get('actual_observe_id')
                if raw_act.shape[-1] == self.d_model and hasattr(model, 'encoder'):
                    act_scale = raw_act.detach().norm(dim=-1, keepdim=True).clamp_min(1.0)
                    cond_act = raw_act + self._compute_delta(tid, act_scale, observe_id=obs_tid)
                    enc_w = model.encoder.weight
                    enc_dev, enc_dt = enc_w.device, enc_w.dtype
                    src_m = src.to(device=enc_dev, dtype=enc_dt)
                    cond_m = cond_act.to(device=enc_dev, dtype=enc_dt)
                    tgt_m = tgt_feat.to(device=enc_dev, dtype=enc_dt)
                    enc_tgt = model.encoder(tgt_m).detach()
                    # Match Wood's actual causal prior (`causal_relation_program.py`):
                    # `long_predictor(cat(z_s, z_a)) + mother_from_boundary(...)`.
                    def _base_boundary_pred(act_tensor_m: torch.Tensor) -> torch.Tensor:
                        if hasattr(model, 'long_predictor'):
                            z_s = model.encoder(src_m).detach()
                            z_a = model.encoder(act_tensor_m)
                            bp = model.long_predictor(torch.cat((z_s, z_a), -1))
                            return bp + model.mother_from_boundary(bp) if hasattr(model, 'mother_from_boundary') else bp
                        if hasattr(model, 'internal_transition'):
                            z_s = model.encoder(src_m).detach()
                            z_a = model.encoder(act_tensor_m)
                            bp = z_s + model.internal_transition(torch.cat((z_s, z_a - z_s), -1))
                            return bp + model.mother_from_boundary(bp) if hasattr(model, 'mother_from_boundary') else bp
                        return model.encoder(act_tensor_m)

                    pred = _base_boundary_pred(cond_m)
                    b_mse = F.mse_loss(pred.float(), enc_tgt.float()).to(device=dev, dtype=torch.float32)
                    boundary_mse_val = float(b_mse.item())
                    total_loss = total_loss + self.boundary_loss_weight * b_mse

                    # Per-object persistent Other/World latent state prediction + 1-step BPTT gate learning (opt-in).
                    eff_obs = (
                        str(obs_tid)
                        if bool(getattr(self, 'enable_other_world', False))
                        and obs_tid not in (None, '', 'none') and str(obs_tid) in self.fingerprints
                        else (
                            tid
                            if bool(getattr(self, 'enable_other_world', False))
                            and tid not in (None, '', 'none') and tid in self.fingerprints
                            else None
                        )
                    )
                    if eff_obs is not None:
                        d_lat = int(enc_tgt.shape[-1])
                        owm = self._ensure_other_world(d_lat)
                        dual = self._dual()
                        k_in = dual.k_in_proj(self.relative_fingerprint(eff_obs)).detach().reshape(1, -1)
                        k_out = (
                            self.k_proj(self.relative_fingerprint(tid)).detach().reshape(1, -1)
                            if tid not in (None, '', 'none') and tid in self.fingerprints
                            else torch.zeros(1, self.d_gaze, device=dev, dtype=torch.float32)
                        )
                        prev_tr = self._other_prev_transitions.get(eff_obs)
                        if prev_tr is not None and prev_tr[0].numel() == d_lat:
                            z_pp, z_pa, k_prev = (t.to(device=dev, dtype=torch.float32) for t in prev_tr)
                            gate_prev = owm.state_gate(z_pp, z_pa, k_prev)
                            z_obj_for_pred = (1.0 - gate_prev) * z_pp + gate_prev * z_pa
                        else:
                            z_cur0 = self.other_states.get(eff_obs)
                            if z_cur0 is not None and z_cur0.numel() == d_lat:
                                z_obj_for_pred = z_cur0.to(device=dev, dtype=torch.float32).reshape(1, d_lat)
                            else:
                                z_obj_for_pred = torch.zeros(1, d_lat, device=dev, dtype=torch.float32)
                        base_f = pred.detach().float().to(device=dev).reshape(1, d_lat)
                        tgt_f = enc_tgt.detach().float().to(device=dev).reshape(1, d_lat)
                        z_pred = base_f + owm.predict_residual(base_f, z_obj_for_pred, k_in, k_out)
                        obj_mse = F.mse_loss(z_pred, tgt_f)
                        total_loss = total_loss + self.boundary_loss_weight * obj_mse

                        # Counterfactual action-conditioned sensitivity: how much MengLi's speech
                        # shifts her prediction of this object's response boundary vs silence.
                        action_shift_val = 0.0
                        with torch.no_grad():
                            if float((raw_act - src).norm().item()) > 1e-4:
                                sil_scale = src.norm(dim=-1, keepdim=True).clamp_min(1.0)
                                sil_cond = (src + self._compute_delta(tid, sil_scale, observe_id=obs_tid)).to(
                                    device=enc_dev, dtype=enc_dt,
                                )
                                sil_base_f = _base_boundary_pred(sil_cond).float().to(device=dev).reshape(1, d_lat)
                                sil_z_pred = sil_base_f + owm.predict_residual(
                                    sil_base_f, z_obj_for_pred.detach(), k_in, k_out,
                                )
                                action_shift_val = float((z_pred.detach() - sil_z_pred).norm().item())

                        pending_other_update = dict(
                            obj_id=eff_obs,
                            d_lat=d_lat,
                            tgt_f=tgt_f.detach(),
                            k_in=k_in.detach(),
                            base_mse=float(b_mse.item()),
                            pred_mse=float(obj_mse.item()),
                            gain=float(b_mse.item()) - float(obj_mse.item()),
                            action_shift=action_shift_val,
                        )

            if total_loss.requires_grad and bool(torch.isfinite(total_loss).all()):
                # Restrict autograd strictly to GazeObjectPointer + `_dual_channel` + `_other_world_model`
                # so frozen body modules (`encoder`, `long_predictor`, `mother_from_boundary`) never get `.grad`.
                main_params = [p for p in self.parameters() if p.requires_grad]
                dual_params = [p for p in self._dual().parameters() if p.requires_grad]
                owm_cur: _OtherWorldModel | None = (
                    self.__dict__.get('_other_world_model')
                    if bool(getattr(self, 'enable_other_world', False)) else None
                )
                other_params = [p for p in owm_cur.parameters() if p.requires_grad] if owm_cur is not None else []
                all_params = main_params + dual_params + other_params
                grads = torch.autograd.grad(total_loss, all_params, allow_unused=True)
                self._opt.zero_grad(set_to_none=True)
                self._dual_opt.zero_grad(set_to_none=True)
                if self._other_opt is not None:
                    self._other_opt.zero_grad(set_to_none=True)
                main_has_grad = False
                dual_has_grad = False
                other_has_grad = False
                main_finite = True
                dual_finite = True
                other_finite = True
                n_main = len(main_params)
                n_dual = len(dual_params)
                for p, g in zip(main_params, grads[:n_main]):
                    if g is not None:
                        if not bool(torch.isfinite(g).all()):
                            main_finite = False
                        else:
                            p.grad = g.detach()
                            main_has_grad = True
                for p, g in zip(dual_params, grads[n_main:n_main + n_dual]):
                    if g is not None:
                        if not bool(torch.isfinite(g).all()):
                            dual_finite = False
                        else:
                            p.grad = g.detach()
                            dual_has_grad = True
                for p, g in zip(other_params, grads[n_main + n_dual:]):
                    if g is not None:
                        if not bool(torch.isfinite(g).all()):
                            other_finite = False
                        else:
                            p.grad = g.detach()
                            other_has_grad = True
                if main_has_grad and main_finite:
                    torch.nn.utils.clip_grad_norm_(main_params, 1.0)
                    self._opt.step()
                if dual_has_grad and dual_finite:
                    torch.nn.utils.clip_grad_norm_(dual_params, 1.0)
                    self._dual_opt.step()
                    with torch.no_grad():
                        dual_m = self._dual()
                        if not bool(torch.isfinite(dual_m.in_null_logit).all()):
                            dual_m.in_null_logit.zero_()
                        if not bool(torch.isfinite(dual_m.out_null_logit).all()):
                            dual_m.out_null_logit.zero_()
                        dual_m.in_null_logit.clamp_(-3.0, 1.5)
                        dual_m.out_null_logit.clamp_(-3.0, 1.5)
                if other_has_grad and other_finite and self._other_opt is not None:
                    torch.nn.utils.clip_grad_norm_(other_params, 1.0)
                    self._other_opt.step()

        with torch.no_grad():
            if pending_other_update is not None:
                eff_obs = pending_other_update['obj_id']
                d_lat = pending_other_update['d_lat']
                owm = self._ensure_other_world(d_lat)
                z_cur = self.other_states.get(eff_obs)
                if z_cur is None or z_cur.numel() != d_lat:
                    z_cur = torch.zeros(1, d_lat, device=dev, dtype=torch.float32)
                else:
                    z_cur = z_cur.to(device=dev, dtype=torch.float32).reshape(1, d_lat)
                tgt_f = pending_other_update['tgt_f']
                k_in = pending_other_update['k_in']
                gate_now = owm.state_gate(z_cur, tgt_f, k_in)
                z_next = (1.0 - gate_now) * z_cur + gate_now * tgt_f
                self._other_prev_transitions[eff_obs] = (z_cur.detach(), tgt_f.detach(), k_in.detach())
                self.other_states[eff_obs] = z_next.detach()
                gate_mean = float(gate_now.mean().item())
                prev_ema = self.other_model_ema.get(eff_obs)
                if prev_ema is None:
                    self.other_model_ema[eff_obs] = dict(
                        count=1,
                        base_mse=pending_other_update['base_mse'],
                        pred_mse=pending_other_update['pred_mse'],
                        gain=pending_other_update['gain'],
                        gate_mean=gate_mean,
                        action_shift=pending_other_update['action_shift'],
                    )
                else:
                    a_ema = 0.1
                    prev_ema['count'] = int(prev_ema.get('count', 0)) + 1
                    prev_ema['base_mse'] = (1.0 - a_ema) * float(prev_ema['base_mse']) + a_ema * pending_other_update['base_mse']
                    prev_ema['pred_mse'] = (1.0 - a_ema) * float(prev_ema['pred_mse']) + a_ema * pending_other_update['pred_mse']
                    prev_ema['gain'] = (1.0 - a_ema) * float(prev_ema['gain']) + a_ema * pending_other_update['gain']
                    prev_ema['gate_mean'] = (1.0 - a_ema) * float(prev_ema['gate_mean']) + a_ema * gate_mean
                    prev_ema['action_shift'] = (1.0 - a_ema) * float(prev_ema['action_shift']) + a_ema * pending_other_update['action_shift']
                other_model_receipt = dict(
                    object_id=eff_obs,
                    base_mse=round(pending_other_update['base_mse'], 6),
                    pred_mse=round(pending_other_update['pred_mse'], 6),
                    gain=round(pending_other_update['gain'], 6),
                    gate_mean=round(gate_mean, 4),
                    action_shift=round(pending_other_update['action_shift'], 5),
                )
            if pending is not None and g_valid and entropy_val is not None:
                steps = int(self.step_count.item())
                if steps == 0:
                    self.baseline_g.fill_(g_val)
                    self.mean_entropy.fill_(entropy_val)
                else:
                    d = self.baseline_decay
                    self.baseline_g.mul_(d).add_((1.0 - d) * g_val)
                    self.mean_entropy.mul_(d).add_((1.0 - d) * entropy_val)
                self.step_count.add_(1)
                self.target_counts[target_id] = int(self.target_counts.get(target_id, 0)) + 1
                prev_ema = self.target_g_ema.get(target_id)
                self.target_g_ema[target_id] = g_val if prev_ema is None else (0.8 * prev_ema + 0.2 * g_val)
                mode_tag = pending.get('interaction_mode')
                if isinstance(mode_tag, str) and mode_tag:
                    self.interaction_mode_counts[mode_tag] = int(self.interaction_mode_counts.get(mode_tag, 0)) + 1
            if boundary_mse_val is not None:
                self.boundary_steps.add_(1)

        return dict(
            target_id=target_id,
            send_target=(pending.get('send_target') if pending is not None else None),
            observe_target=(pending.get('observe_target') if pending is not None else None),
            interaction_mode=(pending.get('interaction_mode') if pending is not None else None),
            metal_g=(None if g_val is None else round(g_val, 6)),
            evidence_available=bool(g_valid),
            advantage=(None if gaze_adv is None else round(gaze_adv, 6)),
            boundary_mse=(None if boundary_mse_val is None else round(boundary_mse_val, 6)),
            other_model=other_model_receipt,
            entropy=(None if entropy_val is None else round(entropy_val, 4)),
            step_count=int(self.step_count.item()),
            boundary_steps=int(self.boundary_steps.item()),
            probs=(dict(pending['probs']) if pending is not None else None),
        )
