"""Pre-linguistic Biological Object-Pointing / Gaze Steering (`GazeObjectPointer`).

Inspired by Drosophila Central Complex steering (`E-PG` / `PFL3`) and human infant
pre-linguistic gaze & pointing (direction precedes syntax and self-other models):

  1. Strictly O(1) parameters independent of the number of Umwelt objects M.
     Zero per-person or per-tool output heads — any new person, agent, or tool
     can be hot-plugged into the scene with zero architecture changes.
  2. Each in-scene object `i` maintains a live sensory fingerprint `k_i in R^d`
     computed purely from that object's actual incoming UTF-8 bytes & style
     through MengLi's own byte embedding + 32-layer GDN bodily state, paired
     with a stable `target_object_id` for evidence provenance and settlement.
  3. Unified Target-Conditioned Action `a = (target_id, utterance)`:
     `target_to_action(k_i)` maps object fingerprint `k_i` to a residual action
     condition `delta(k_i) in R^d` (zero-init at birth), forming
     `a_tilde(i, u) = a(u) + delta(k_i)`.
     - Slow causal model (`causal_relations`) evaluates `p(response | Z, i, u)`
       for every in-scene object `i` BEFORE world delivery.
     - Fast gaze pointer provides rapid habit preference `q(h_t, u_t) · W_k k_i`.
     - Fast habit + slow causal prior jointly select `target_id`.
  4. Dual learning & exact optimizer recovery:
     - Gaze habit updates from real settled `metal_g` ONLY when valid response
       boundary evidence was available (`evidence_available == True`).
     - `target_to_action` updates from real response-boundary prediction MSE
       across ALL sources (`book`, `mother`, `parent`, `tool`, `object`),
       teaching the causal space to distinguish outcomes of the same utterance
       aimed at different objects.
     - Full Adam optimizer state (`exp_avg`, `exp_avg_sq`, `step`) is serialized
       bit-exactly in float32 base64 so save + reload reproduces the exact next
       learning step (`< 1e-6`).
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.ib_local.gaze_sensory import (
    _b64_to_tensor, _resolve_model_dim_and_device, _tensor_to_b64, classify_interaction_mode, encode_sensory_bytes, read_body_state,
)


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.ib_local.gaze_other_world import _OtherWorldModel


class _DualChannelHead(nn.Module):
    """Companion O(1) observation-pointer (`in`) + null-channel (`∅`) head.

    Kept outside `GazeObjectPointer`'s `nn.Module` child tree and serialized bit-exactly
    inside `export_dynamic_state()` so existing schema-2 checkpoints load with `strict=True`.
    """

    def __init__(self, d_model: int, d_gaze: int, device: torch.device):
        super().__init__()
        self.q_in_state = nn.Linear(d_model, d_gaze, bias=False, device=device, dtype=torch.float32)
        self.q_in_utt = nn.Linear(d_model, d_gaze, bias=False, device=device, dtype=torch.float32)
        self.q_in_ctx = nn.Linear(4, d_gaze, bias=True, device=device, dtype=torch.float32)
        self.k_in_proj = nn.Linear(d_model, d_gaze, bias=False, device=device, dtype=torch.float32)
        self.recency_in = nn.Parameter(torch.zeros(2, device=device, dtype=torch.float32))
        self.observe_to_action = nn.Linear(d_model, d_model, bias=False, device=device, dtype=torch.float32)
        # Mild negative initial bias on `∅` (~15% initial self-talk / self-evolution curiosity, learned freely from metal_g).
        self.out_null_logit = nn.Parameter(torch.tensor(-0.7, device=device, dtype=torch.float32))
        self.in_null_logit = nn.Parameter(torch.tensor(-0.9, device=device, dtype=torch.float32))

        nn.init.zeros_(self.q_in_state.weight)
        nn.init.zeros_(self.q_in_utt.weight)
        nn.init.zeros_(self.q_in_ctx.weight)
        nn.init.zeros_(self.q_in_ctx.bias)
        nn.init.orthogonal_(self.k_in_proj.weight)
        nn.init.zeros_(self.observe_to_action.weight)


class _SequentialSelectHead(nn.Module):
    """Companion O(1) sequential multi-select + STOP head (`v21`) kept outside `nn.Module` child tree."""

    def __init__(self, d_model: int, d_gaze: int, device: torch.device):
        super().__init__()
        self.sel_in_proj = nn.Linear(d_model, d_gaze, bias=False, device=device, dtype=torch.float32)
        self.sel_out_proj = nn.Linear(d_model, d_gaze, bias=False, device=device, dtype=torch.float32)
        self.stop_in_head = nn.Linear(d_gaze + 3, 1, bias=True, device=device, dtype=torch.float32)
        self.stop_out_head = nn.Linear(d_gaze + 3, 1, bias=True, device=device, dtype=torch.float32)
        self.unread_cue_weight = nn.Parameter(torch.tensor(0.5, device=device, dtype=torch.float32))
        nn.init.zeros_(self.sel_in_proj.weight)
        nn.init.zeros_(self.sel_out_proj.weight)
        nn.init.zeros_(self.stop_in_head.weight)
        nn.init.zeros_(self.stop_in_head.bias)
        nn.init.zeros_(self.stop_out_head.weight)
        nn.init.zeros_(self.stop_out_head.bias)


from scripts.ib_local.gaze_checkpoint import GazeCheckpoint


class GazeObjectPointer(GazeCheckpoint, nn.Module):
    """Constant-parameter O(1) dynamic cross-attention pointer + target-action conditioning."""

    def __init__(
        self,
        d_model: int,
        *,
        d_gaze: int = 64,
        lr: float = 1.5e-3,
        entropy_coef: float = 0.025,
        causal_prior_scale: float = 1.0,
        boundary_loss_weight: float = 0.25,
        fp_ema: float = 0.25,
        baseline_decay: float = 0.90,
        enable_other_world: bool = False,
        device: torch.device | str = 'cpu',
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_gaze = int(d_gaze)
        self.lr = float(lr)
        self.entropy_coef = float(entropy_coef)
        self.causal_prior_scale = float(causal_prior_scale)
        self.boundary_loss_weight = float(boundary_loss_weight)
        self.fp_ema = float(fp_ema)
        self.baseline_decay = float(baseline_decay)
        self.enable_other_world = bool(enable_other_world)

        dev = torch.device(device)
        # Zero-init query, recency & target_to_action -> exact uniform curiosity & zero distortion at birth.
        self.q_state = nn.Linear(self.d_model, self.d_gaze, bias=False, device=dev, dtype=torch.float32)
        self.q_utt = nn.Linear(self.d_model, self.d_gaze, bias=False, device=dev, dtype=torch.float32)
        self.q_ctx = nn.Linear(4, self.d_gaze, bias=True, device=dev, dtype=torch.float32)
        self.k_proj = nn.Linear(self.d_model, self.d_gaze, bias=False, device=dev, dtype=torch.float32)
        self.target_to_action = nn.Linear(self.d_model, self.d_model, bias=False, device=dev, dtype=torch.float32)
        self.recency_weight = nn.Parameter(torch.zeros(2, device=dev, dtype=torch.float32))

        nn.init.zeros_(self.q_state.weight)
        nn.init.zeros_(self.q_utt.weight)
        nn.init.zeros_(self.q_ctx.weight)
        nn.init.zeros_(self.q_ctx.bias)
        nn.init.orthogonal_(self.k_proj.weight)
        nn.init.zeros_(self.target_to_action.weight)

        self.register_buffer('baseline_g', torch.tensor(0.0, device=dev, dtype=torch.float32))
        self.register_buffer('step_count', torch.tensor(0, device=dev, dtype=torch.long))
        self.register_buffer('mean_entropy', torch.tensor(0.0, device=dev, dtype=torch.float32))
        self.register_buffer('boundary_steps', torch.tensor(0, device=dev, dtype=torch.long))

        self._opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        # Companion `(out, in)` dual-channel head kept outside `state_dict()` for strict=True compatibility.
        dual = _DualChannelHead(self.d_model, self.d_gaze, dev)
        self.__dict__['_dual_channel'] = dual
        self._dual_opt = torch.optim.Adam(dual.parameters(), lr=self.lr)
        seq = _SequentialSelectHead(self.d_model, self.d_gaze, dev)
        self.__dict__['_seq_head'] = seq
        self._seq_opt = torch.optim.Adam(seq.parameters(), lr=self.lr)
        # Companion per-object persistent Other/World latent state model (lazily sized to `encoder.out_features`).
        self.__dict__['_other_world_model'] = None
        self._other_opt: torch.optim.Optimizer | None = None
        self.other_states: dict[str, torch.Tensor] = {}
        self._other_prev_transitions: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.other_model_ema: dict[str, dict[str, float]] = {}
        self.fingerprints: dict[str, torch.Tensor] = {}
        self.fp_center: torch.Tensor | None = None
        self.fp_center_ema: float = 0.05
        self.max_rel_delta_norm: float = 0.45
        self.target_counts: dict[str, int] = {}
        self.target_g_ema: dict[str, float] = {}
        self.interaction_mode_counts: dict[str, int] = {}
        self.last_decision: dict | None = None
        self._pending: dict | None = None
        self._pending_ledger: OrderedDict[str, dict] = OrderedDict()
        self._max_pending_ledger: int = 64
        self._policy_version: int = 0
        self._event_return_clock: int = 0
        self._decision_seq: int = 0
        self._applied_credit_keys: set[tuple[str, str, str, int]] = set()

    def select_interaction(self, *args, **kwargs):
        from scripts.ib_local.gaze_legacy import LegacyGazeRouting
        return LegacyGazeRouting.select_interaction(self, *args, **kwargs)

    def select_target(self, *args, **kwargs):
        from scripts.ib_local.gaze_legacy import LegacyGazeRouting
        return LegacyGazeRouting.select_target(self, *args, **kwargs)

    def settle_credit(self, *args, **kwargs):
        from scripts.ib_local.gaze_legacy import LegacyGazeRouting
        return LegacyGazeRouting.settle_credit(self, *args, **kwargs)

    @property
    def device(self) -> torch.device:
        return self.recency_weight.device

    @torch.no_grad()
    def _refresh_fp_center(self, *, snap: bool = False) -> None:
        """Track smooth unweighted centroid across known objects to strip shared cone anisotropy."""
        if len(self.fingerprints) < 2:
            return
        centroid = torch.stack(
            [v.to(device=self.device, dtype=torch.float32) for v in self.fingerprints.values()],
            dim=0,
        ).mean(dim=0)
        if self.fp_center is None or snap:
            self.fp_center = centroid.detach()
        else:
            a = self.fp_center_ema
            self.fp_center = ((1.0 - a) * self.fp_center.to(self.device) + a * centroid).detach()

    def relative_fingerprint(self, obj_id: str) -> torch.Tensor:
        """Return unit-normalized global-mean-centered object fingerprint `k_rel_i`.

        Strips the shared byte/body common component (`cos ~ 0.995`) without batch-only
        collapse: persists `fp_center` across turns so a lone in-scene object retains its
        exact coordinate when another object leaves.
        """
        key = str(obj_id)
        if key not in self.fingerprints:
            return torch.zeros(self.d_model, device=self.device, dtype=torch.float32)
        raw = self.fingerprints[key].to(device=self.device, dtype=torch.float32)
        if self.fp_center is None:
            if len(self.fingerprints) >= 2:
                self._refresh_fp_center(snap=True)
            else:
                return torch.zeros_like(raw)
        diff = raw - self.fp_center.to(device=self.device, dtype=torch.float32)
        dn = float(diff.norm().item())
        if dn < 1e-4:
            return torch.zeros_like(raw)
        return diff / dn

    def _dual(self) -> _DualChannelHead:
        dual: _DualChannelHead = self.__dict__['_dual_channel']
        if dual.out_null_logit.device != self.device:
            dual.to(self.device)
        return dual

    def _seq(self) -> _SequentialSelectHead:
        seq: _SequentialSelectHead = self.__dict__['_seq_head']
        if seq.unread_cue_weight.device != self.device:
            seq.to(self.device)
        return seq

    def _ensure_other_world(self, d_latent: int) -> _OtherWorldModel:
        from scripts.ib_local.gaze_other_world import _OtherWorldModel
        owm: _OtherWorldModel | None = self.__dict__.get('_other_world_model')
        if owm is None or int(owm.d_latent) != int(d_latent):
            owm = _OtherWorldModel(int(d_latent), self.d_gaze, self.device)
            self.__dict__['_other_world_model'] = owm
            self._other_opt = torch.optim.Adam(owm.parameters(), lr=self.lr)
        elif owm.pred_out.bias.device != self.device:
            owm.to(self.device)
        return owm

    def _other_state_batch(self, ids: list[str]) -> torch.Tensor | None:
        if not bool(getattr(self, 'enable_other_world', False)):
            return None
        owm: _OtherWorldModel | None = self.__dict__.get('_other_world_model')
        if owm is None or not ids:
            return None
        d_lat = int(owm.d_latent)
        rows = []
        for cid in ids:
            st = self.other_states.get(str(cid))
            if st is not None and st.numel() == d_lat:
                rows.append(st.to(device=self.device, dtype=torch.float32).reshape(d_lat))
            else:
                rows.append(torch.zeros(d_lat, device=self.device, dtype=torch.float32))
        return torch.stack(rows, dim=0)  # [M, d_latent]

    def _compute_delta(
        self,
        obj_id: str | None,
        act_scale: torch.Tensor | float,
        *,
        observe_id: str | None = None,
    ) -> torch.Tensor:
        """Differentiable scale-matched bounded residual `delta_out(k_rel_out) + delta_in(k_rel_in)`."""
        raw_v = torch.zeros(self.d_model, device=self.device, dtype=torch.float32)
        if obj_id is not None and str(obj_id) != 'none' and str(obj_id) in self.fingerprints:
            raw_v = raw_v + self.target_to_action(self.relative_fingerprint(str(obj_id)))
        if observe_id is not None and str(observe_id) != 'none' and str(observe_id) in self.fingerprints:
            raw_v = raw_v + self._dual().observe_to_action(self.relative_fingerprint(str(observe_id)))
        v_norm = raw_v.norm(dim=-1, keepdim=True)
        bounded = raw_v / (1.0 + v_norm / self.max_rel_delta_norm)
        return bounded * act_scale

    def ensure_object(self, engine, obj_id: str, intro_bytes: bytes) -> torch.Tensor:
        key = str(obj_id)
        if key == 'none':
            return torch.zeros(self.d_model, device=self.device, dtype=torch.float32)
        if key not in self.fingerprints:
            vec = encode_sensory_bytes(engine, intro_bytes, d_model=self.d_model, device=self.device)
            if float(vec.norm()) < 1e-5:
                g = torch.Generator(device='cpu')
                g.manual_seed(abs(hash(key)) % (2 ** 31 - 1) + 1)
                vec = F.normalize(torch.randn(self.d_model, generator=g), dim=-1).to(self.device)
            self.fingerprints[key] = vec.detach()
            self._refresh_fp_center()
        return self.fingerprints[key]

    @torch.no_grad()
    def target_offset(
        self,
        obj_id: str | None,
        *,
        observe_id: str | None = None,
        like: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return detached scale-matched residual `delta_out + delta_in` in body action space."""
        dev = like.device if like is not None else self.device
        dt = like.dtype if like is not None else torch.float32
        has_out = (obj_id is not None and str(obj_id) != 'none' and str(obj_id) in self.fingerprints)
        has_in = (observe_id is not None and str(observe_id) != 'none' and str(observe_id) in self.fingerprints)
        if not has_out and not has_in:
            if like is not None and like.ndim >= 2:
                return torch.zeros_like(like)
            return torch.zeros(self.d_model, device=dev, dtype=dt)
        if like is not None:
            act_scale = like.detach().to(device=self.device, dtype=torch.float32).norm(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            act_scale = 1.0
        delta = self._compute_delta(obj_id, act_scale, observe_id=observe_id)
        return delta.to(device=dev, dtype=dt).detach()

    @torch.no_grad()
    def condition_action(
        self,
        action: torch.Tensor,
        obj_id: str | None,
        *,
        observe_id: str | None = None,
    ) -> torch.Tensor:
        """Form target-conditioned action a_tilde(out, in, u) = a(u) + delta_out + delta_in."""
        if action.shape[-1] != self.d_model:
            return action
        delta = self.target_offset(obj_id, observe_id=observe_id, like=action)
        return action + delta

    @torch.no_grad()
    def condition_action_per_object(
        self,
        action: torch.Tensor,
        recipient_ids: tuple[str, ...] | list[str],
    ) -> dict[str, torch.Tensor]:
        """Keep per-recipient conditioned action predictions separate instead of collapsing via mean."""
        return {str(rid): self.condition_action(action, str(rid)) for rid in recipient_ids if str(rid) != 'none'}

    def recipient_keys(self, recipient_ids):
        """The sent address set, retaining presence as well as identity.

        Centered keys are useful for comparing objects, but their sum can be
        zero when everyone is addressed. Outgoing action content must retain
        that distinction from addressing nobody. Raw sensory fingerprints
        preserve it without adding a coordinate or object-specific parameter.
        """
        ids = tuple(dict.fromkeys(str(i) for i in recipient_ids if str(i) != 'none'))
        if not ids:
            return self.target_to_action.weight.new_empty((0, self.d_model))
        return torch.stack([self.fingerprints[i].to(self.target_to_action.weight) for i in ids])

    def recipient_action(self, action, keys, reference_key=None):
        """Shared outgoing condition; a receive choice never changes a sent action.

        The public address set already conditions drafting by sum/sqrt(count).
        Use that same set here and during real consequence learning. No extra
        head or per-object parameter is introduced.
        """
        if reference_key is not None:
            action = action + reference_key.to(action)
        if not len(keys):
            return action
        key = keys.to(self.target_to_action.weight).sum(0) / math.sqrt(len(keys))
        delta = self.target_to_action(key)
        delta = delta / (1 + delta.norm() / self.max_rel_delta_norm)
        scale = action.detach().norm(dim=-1, keepdim=True).clamp_min(1.)
        return action + delta.to(action) * scale

    def learn_received_response(self, engine, pending, target, *, event_ids):
        """Teach the existing address map from an identified, actually heard reply.

        Neural prediction and finite revision are learned by the native body.
        This block-coordinate step learns the address map with its existing
        optimizer, using the same mechanism and no added policy reward.
        """
        keys, source, action = (pending.get(k) for k in ('recipient_keys', 'source', 'action'))
        if target is None or keys is None or not len(keys) or source is None or action is None:
            return dict(applied=False, reason='no_issued_address_target')
        token = ('response_condition:' + repr(tuple(event_ids)),
                 str(pending['action_id']), 'response_condition', 1)
        if token in self._applied_credit_keys:
            return dict(applied=False, reason='duplicate')
        from scripts.ib_local.causal_relation_program import mechanism
        from scripts.ib_local.joint_response import predictive_score

        model = engine.model
        weight = model.encoder.weight
        source = source.detach().reshape(1, -1).to(weight)
        action = action.detach().reshape(1, -1).to(weight)
        state = pending['decision_context']['_program_question_state']
        bank = model.causal_relations
        if (int(bank.identity[state.index]), int(bank.generation[state.index])) != (state.identity, state.generation):
            return dict(applied=False, reason='retired_relation')
        with torch.enable_grad():
            conditioned = self.recipient_action(action, keys, pending.get('reference_key'))
            prediction = mechanism(model, state, source, conditioned, ridge=engine.relation_ridge)
            label = model.encoder(target.detach().reshape(1, -1).to(weight)).detach()
            loss = -predictive_score(model, prediction, label).mean()
            grad, = torch.autograd.grad(loss, (self.target_to_action.weight,))
        if not bool(torch.isfinite(loss) & torch.isfinite(grad).all()):
            raise FloatingPointError('nonfinite identified response condition update')
        self._opt.zero_grad(set_to_none=True)
        self.target_to_action.weight.grad = grad
        torch.nn.utils.clip_grad_norm_((self.target_to_action.weight,), 1.)
        self._opt.step()
        self.boundary_steps.add_(1)
        self._applied_credit_keys.add(token)
        return dict(applied=True, score=float(-loss.detach()), gradient_norm=float(grad.norm()))

    @torch.no_grad()
    def observe_object(self, engine, obj_id: str, raw_bytes: bytes, *, fuse_body_state: bool = True) -> None:
        """Update object `obj_id`'s sensory fingerprint from actual bytes crossing the Membrane."""
        key = str(obj_id)
        if not raw_bytes:
            return
        byte_vec = encode_sensory_bytes(engine, raw_bytes, d_model=self.d_model, device=self.device)
        if float(byte_vec.norm()) < 1e-5:
            return
        if fuse_body_state:
            body_vec = read_body_state(engine, d_model=self.d_model, device=self.device)
            if float(body_vec.norm()) > 1e-5:
                obs = F.normalize(0.65 * byte_vec + 0.35 * body_vec, dim=-1, eps=1e-6)
            else:
                obs = byte_vec
        else:
            obs = byte_vec
        prev = self.fingerprints.get(key)
        if prev is None:
            self.fingerprints[key] = obs.detach()
        else:
            a = self.fp_ema
            self.fingerprints[key] = F.normalize((1.0 - a) * prev.to(self.device) + a * obs, dim=-1, eps=1e-6).detach()
        self._refresh_fp_center()

    def _compute_habit_logits(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        ctx: torch.Tensor,
        keys: torch.Tensor,
        recency: torch.Tensor,
        obj_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q_state(h) + self.q_utt(u) + self.q_ctx(ctx)  # [d_g]
        k = self.k_proj(keys)                                   # [M, d_g]
        owm: _OtherWorldModel | None = (
            self.__dict__.get('_other_world_model')
            if bool(getattr(self, 'enable_other_world', False)) else None
        )
        if owm is not None and obj_states is not None:
            k = k + owm.state_to_out_key(obj_states.to(device=k.device, dtype=k.dtype))
        scores = torch.matmul(k, q) / math.sqrt(float(self.d_gaze))
        scores = scores + torch.matmul(recency, self.recency_weight)
        return scores

    def _compute_observe_logits(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        ctx: torch.Tensor,
        keys: torch.Tensor,
        recency: torch.Tensor,
        obj_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dual = self._dual()
        q = dual.q_in_state(h) + dual.q_in_utt(u) + dual.q_in_ctx(ctx)  # [d_g]
        k = dual.k_in_proj(keys)                                        # [M, d_g]
        owm: _OtherWorldModel | None = (
            self.__dict__.get('_other_world_model')
            if bool(getattr(self, 'enable_other_world', False)) else None
        )
        if owm is not None and obj_states is not None:
            k = k + owm.state_to_in_key(obj_states.to(device=k.device, dtype=k.dtype))
        scores = torch.matmul(k, q) / math.sqrt(float(self.d_gaze))
        scores = scores + torch.matmul(recency, dual.recency_in)
        return scores


    def _record_pending_decision(self, entry: dict, *, engine=None) -> str:
        self._decision_seq += 1
        did = f'dec_{entry["kind"]}:{self._decision_seq}'
        entry['decision_id'] = did
        # Freeze the decision-time baseline and score eligibility, including STOP.
        baselines = self.__dict__.setdefault('_event_baselines', {})
        entry['baseline_key'] = str(entry['kind']) + ':' + ','.join(sorted(
            entry.get('baseline_ids', entry.get('ids', ()))))
        entry['baseline_at_decision'] = float(baselines.get(entry['baseline_key'], 0.0))
        dev = self.device
        if entry.get('sampled') and entry.get('steps_meta'):
            with torch.enable_grad():
                obj_s = entry.get('obj_states')
                replay = self._eval_sequential_logits(
                    kind=entry['kind'], h=entry['h'].to(dev), u=entry['u'].to(dev), ctx=entry['ctx'].to(dev),
                    keys=entry['keys'].to(dev), recency=entry['recency'].to(dev),
                    obj_states=(None if obj_s is None else obj_s.to(dev)),
                    unread_flags=entry['unread_flags'].to(dev), prior_vec=entry['prior_vec'].to(dev),
                    steps_meta=entry['steps_meta'], stop_logit_bias=float(entry.get('stop_logit_bias', 0.0)))
                params = list(self.parameters()) + list(self._dual().parameters()) + list(self._seq().parameters())
                entry['behavior_logp'] = float(replay['path_logp'].detach())
                prefix_credit = replay.get('prefix_credit')
                gradients = torch.autograd.grad(replay['path_logp'], params, allow_unused=True,
                                                retain_graph=prefix_credit is not None)
                for i, g in enumerate(gradients):
                    if g is not None:
                        entry[f'eligibility_{i}'] = g.detach().cpu().clone()
                if prefix_credit is not None:
                    for i, g in enumerate(torch.autograd.grad(prefix_credit, params, allow_unused=True)):
                        if g is not None and torch.count_nonzero(g):
                            entry[f'prefix_eligibility_{i}'] = g.detach().cpu().clone()
        else:
            entry['behavior_logp'] = 0.0
        if entry.pop('compact_score_trace', False):
            # Delayed updates consume the frozen score eligibility, not a
            # second replay over every historical candidate. Keep causal
            # choice identities without a per-decision copy of the whole pool.
            for key in ('h', 'u', 'ctx', 'keys', 'obj_states', 'recency', 'unread_flags', 'prior_vec'):
                entry.pop(key, None)
            entry['steps_meta'] = [{'local_choice': st['local_choice']} for st in entry['steps_meta']]
            entry['ids'] = list(entry['baseline_ids'])
        for key, value in list(entry.items()):
            if torch.is_tensor(value):
                entry[key] = value.detach().cpu().clone()
        self._pending_ledger[did] = entry
        while len(self._pending_ledger) > self._max_pending_ledger:
            # A restored body can record calm attention before its first executive
            # step. Derive protection from the live contracts at eviction time.
            from scripts.ib_local.event_participation import pending_expressions
            adapter = getattr(getattr(engine, 'world', None), 'event_world_v21', None)
            actions = {} if adapter is None else adapter.store.actions
            protected = {actions[item['action_id']].decision_id for item in pending_expressions(engine)
                         if item['action_id'] in actions} if actions else set()
            disposable = next((k for k, v in self._pending_ledger.items()
                               if k != did and k not in protected and bool(v.get('settled', False))), None)
            if disposable is None:
                disposable = next((k for k, v in self._pending_ledger.items()
                                   if k != did and k not in protected and v.get('kind') == 'in'), None)
            if disposable is None:
                disposable = next((k for k in self._pending_ledger if k != did and k not in protected), None)
            if disposable is None:
                raise RuntimeError('Pending credit capacity is smaller than live event contracts')
            self._close_return_trace(self._pending_ledger[disposable])
            del self._pending_ledger[disposable]
        return did


    def _eval_sequential_logits(
        self,
        *,
        kind: str,
        h: torch.Tensor,
        u: torch.Tensor,
        ctx: torch.Tensor,
        keys: torch.Tensor,
        recency: torch.Tensor,
        obj_states: torch.Tensor | None,
        unread_flags: torch.Tensor,
        prior_vec: torch.Tensor,
        steps_meta: list[dict] | None = None,
        max_picks: int = 4,
        est_bytes: list[int] | None = None,
        budget_bytes: int = 1600,
        stop_logit_bias: float = 0.0,
        rng: np.random.Generator | None = None,
        conditional_values=None,
        conditional_budget: int = 0,
        first_step_only: bool = False,
    ) -> dict:
        dev = self.device
        dual = self._dual()
        seq = self._seq()
        if kind == 'in':
            base_obj_logits = self._compute_observe_logits(h, u, ctx, keys, recency, obj_states=obj_states) + prior_vec
            k_proj = dual.k_in_proj(keys)
            proj = seq.sel_in_proj
            stop_head = seq.stop_in_head
            stop_base = dual.in_null_logit
        else:
            base_obj_logits = self._compute_habit_logits(h, u, ctx, keys, recency, obj_states=obj_states) + prior_vec
            k_proj = self.k_proj(keys)
            proj = seq.sel_out_proj
            stop_head = seq.stop_out_head
            stop_base = dual.out_null_logit

        def candidate_scores(selected, available):
            selected_fp = (keys[selected].sum(0) if selected
                           else torch.zeros(self.d_model, device=dev, dtype=torch.float32))
            selected_key = proj(selected_fp)
            scores = (
                base_obj_logits[available]
                + torch.matmul(k_proj[available], selected_key) / math.sqrt(float(self.d_gaze))
                + seq.unread_cue_weight * unread_flags[available]
            )
            return scores, selected_key

        def append_stop(scores, selected_key, selected, available, budget_norm):
            unread = unread_flags[available] > 0.5
            any_unread = float(unread.any().item()) if available else 0.0
            stop_feat = torch.cat((
                selected_key,
                torch.tensor([len(selected) / 4.0, budget_norm, any_unread],
                             device=dev, dtype=torch.float32),
            ), dim=0)
            stop_logit = stop_base.reshape(1) + stop_head(stop_feat).reshape(1) + float(stop_logit_bias)
            if kind == 'in':
                first_unread = not selected and any_unread > 0.5
                awaited = (unread & (recency[available, 1] > 0.5)
                           if recency is not None else torch.zeros_like(unread))
                if first_unread or bool(awaited.any()):
                    stop_cap = scores[unread if first_unread else awaited].max().reshape(1)
                    stop_logit = stop_logit - torch.clamp_min(stop_logit - stop_cap, 0.0).detach()
            return torch.cat((scores, stop_logit), dim=0)

        m_cnt = int(keys.shape[0])
        if first_step_only:
            available = list(range(m_cnt))
            scores, selected_key = candidate_scores([], available)
            return {'first_probs': append_stop(scores, selected_key, [], available, 1.).softmax(0)}
        if steps_meta is not None:
            # Exact replay mode (called with grad enabled inside settle_decision_credit).
            total_logp = torch.zeros((), device=dev, dtype=torch.float32)
            prefix_credit = None
            initial_use = steps_meta[0].get('prefix_stop_return') if steps_meta else None
            ent_list = []
            chosen_so_far: list[int] = []
            for st in steps_meta:
                avail = list(st['avail'])
                local_choice = int(st['local_choice'])
                b_norm = float(st['budget_norm'])
                cand_logits, selected_key = candidate_scores(chosen_so_far, avail)
                if 'causal_offset' in st:
                    cand_logits = cand_logits + cand_logits.new_tensor(st['causal_offset'])
                all_logits = append_stop(cand_logits, selected_key, chosen_so_far, avail, b_norm)
                lp = F.log_softmax(all_logits, dim=-1)
                ent = -(lp.exp() * lp).sum()
                total_logp = total_logp + lp[local_choice]
                if initial_use is not None and 'prefix_stop_return' in st:
                    # Same realized-use units as the return, before the planning
                    # temperature or exploratory bonus. This is constant at
                    # the prefix for every possible next draw, including STOP.
                    inherited = max(-0.25, min(0.25, st['prefix_stop_return'] - initial_use))
                    if inherited:
                        term = inherited * lp[local_choice]
                        prefix_credit = term if prefix_credit is None else prefix_credit + term
                ent_list.append(ent)
                if local_choice < len(avail):
                    chosen_so_far.append(avail[local_choice])
            mean_ent = torch.stack(ent_list).mean() if ent_list else torch.zeros((), device=dev, dtype=torch.float32)
            return dict(path_logp=total_logp, mean_entropy=mean_ent, prefix_credit=prefix_credit)

        # Inference sampling mode.
        avail = list(range(m_cnt))
        chosen_indices: list[int] = []
        sampled_steps: list[dict] = []
        step_probs_out: list[dict] = []
        total_logp_val = 0.0
        rem_budget = max(0, int(budget_bytes))
        stopped_by_policy = False
        stopped_by_budget = False
        cap_picks = max(1, min(m_cnt, int(max_picks)))

        for _step in range(cap_picks):
            if kind == 'out' and est_bytes is not None:
                affordable = [i for i in avail if int(est_bytes[i]) <= rem_budget]
                stopped_by_budget |= len(affordable) != len(avail)
                avail = affordable
            if not avail:
                stopped_by_policy = False
                break
            if kind == 'in' and rem_budget <= 0:
                stopped_by_budget = True
                break
            b_norm = (rem_budget / max(1.0, float(budget_bytes))) if kind == 'in' or est_bytes is not None else 1.0
            cand_logits, selected_key = candidate_scores(chosen_indices, avail)
            causal_offset = None
            if conditional_values is not None and conditional_budget > 0:
                # Deterministic proposal ranking has no extra policy draw.
                # All affordable candidates remain in the final softmax.
                count = min(len(avail), int(conditional_budget))
                local = torch.topk(cand_logits, count).indices.tolist()
                proposals = [avail[i] for i in local]
                forecast = conditional_values(tuple(chosen_indices), tuple(proposals))
                proposed, stop_value = forecast[:2]
                proposed = cand_logits.new_tensor(proposed)
                if proposed.numel() != len(local) or not bool(torch.isfinite(proposed).all()) or not math.isfinite(stop_value):
                    raise ValueError('finite matched conditional use values required')
                causal_offset = torch.zeros_like(cand_logits)
                causal_offset[local] = ((proposed-float(stop_value))*self.causal_prior_scale).clamp(-2., 2.)
                cand_logits = cand_logits + causal_offset
            all_logits = append_stop(cand_logits, selected_key, chosen_indices, avail, b_norm)
            probs_t = F.softmax(all_logits, dim=-1)
            log_probs_t = F.log_softmax(all_logits, dim=-1)
            probs_np = probs_t.detach().cpu().numpy().astype(np.float64)
            probs_np = probs_np / max(float(probs_np.sum()), 1e-12)
            local_choice = int(rng.choice(len(all_logits), p=probs_np)) if rng is not None else int(torch.multinomial(probs_t.clamp_min(1e-8), 1).item())
            total_logp_val += float(log_probs_t[local_choice].item())
            sampled_steps.append(dict(avail=list(avail), local_choice=local_choice, budget_norm=b_norm))
            if causal_offset is not None:
                sampled_steps[-1]['causal_offset'] = causal_offset.detach().cpu().tolist()
                if len(forecast) == 3:
                    stop_return = float(forecast[2])
                    if not math.isfinite(stop_return):
                        raise ValueError('finite stop return for the selected prefix required')
                    sampled_steps[-1]['prefix_stop_return'] = stop_return
            step_probs_out.append(dict(
                probs={str(idx): round(float(probs_np[k]), 4) for k, idx in enumerate(avail)},
                stop_prob=round(float(probs_np[-1]), 4),
            ))
            if local_choice == len(avail):
                stopped_by_policy = True
                break
            picked_idx = avail.pop(local_choice)
            chosen_indices.append(picked_idx)
            if kind == 'in' and est_bytes is not None:
                rem_budget = max(0, rem_budget - max(1, int(est_bytes[picked_idx])))
                if rem_budget <= 0:
                    stopped_by_budget = True
                    break
            elif est_bytes is not None:
                rem_budget -= int(est_bytes[picked_idx])
        return dict(
            chosen_indices=chosen_indices,
            steps_meta=sampled_steps,
            step_probs=step_probs_out,
            path_logp=total_logp_val,
            stopped_by_policy=stopped_by_policy,
            stopped_by_budget=stopped_by_budget,
        )

    def _resolve_causal_prior(self, ids, *, causal_values=None):
        prior = torch.zeros(len(ids), device=self.device, dtype=torch.float32)
        if causal_values:
            raw = [float(causal_values.get(cid, 0.0)) for cid in ids]
            if all(math.isfinite(v) for v in raw):
                # STOP is an available alternative. An explicit null forecast
                # must survive even when there is just one external object.
                mean = float(causal_values.get('none', sum(raw) / len(raw)))
                if not math.isfinite(mean):
                    raise ValueError('finite null consequence prior required')
                prior = torch.tensor([max(-2., min(2., (v-mean)*self.causal_prior_scale)) for v in raw],
                                     device=self.device, dtype=torch.float32)
        return prior

    def _sequence_context(self, engine, utterance_bytes, stumble_ratio, nll_norm, awaiting_from):
        dev = self.device
        h = read_body_state(engine, d_model=self.d_model, device=dev)
        u = encode_sensory_bytes(engine, utterance_bytes, d_model=self.d_model, device=dev)
        ctx = torch.tensor([
            max(-1.0, min(3.0, float(stumble_ratio) - 1.0)),
            1.0 if utterance_bytes else 0.0,
            max(-2.0, min(4.0, float(nll_norm))),
            1.0 if awaiting_from is not None else 0.0,
        ], device=dev, dtype=torch.float32)
        return h, u, ctx

    def _cue_context(self, cues, ids, last_speaker, awaiting_from):
        dev = self.device
        obj_states = self._other_state_batch(ids)
        if awaiting_from is None:
            awaiting_ids: set[str] = set()
        elif isinstance(awaiting_from, str):
            awaiting_ids = {awaiting_from}
        else:
            awaiting_ids = {str(x) for x in awaiting_from if x is not None}
        recency = torch.tensor([
            [1.0 if (last_speaker is not None and cid == last_speaker) else 0.0,
             1.0 if cid in awaiting_ids else 0.0]
            for cid in ids
        ], device=dev, dtype=torch.float32)
        unread_flags = torch.tensor(
            [1.0 if bool(c.get('has_unread', False)) else 0.0 for c in cues],
            device=dev, dtype=torch.float32,
        )
        return obj_states, recency, unread_flags

    @torch.no_grad()
    def select_attention_sequence(
        self,
        engine,
        cues: list[dict],
        *,
        utterance_bytes: bytes = b'',
        max_picks: int = 4,
        budget_bytes: int = 1600,
        stumble_ratio: float = 1.0,
        nll_norm: float = 0.0,
        last_speaker: str | None = None,
        awaiting_from: str | set[str] | tuple[str, ...] | list[str] | None = None,
        causal_values: dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """Select an ordered attention sequence over perceptible cues + STOP BEFORE reading unread bytes."""
        if not cues:
            did = self._record_pending_decision(dict(
                kind='in', sampled=False, ids=[], selected_ids=[], steps_meta=[],
                policy_version=int(self._policy_version),
            ), engine=engine)
            dec = dict(
                decision_id=did, kind='in', selected_object_ids=(),
                stopped_by_policy=True, stopped_by_budget=False,
                path_logp=0.0,
                step_probs=[], sampled=False,
                policy_version=int(self._policy_version),
            )
            self.last_decision = dec
            return dec

        ids = [str(c['object_id']) for c in cues]
        for c in cues:
            oid = str(c['object_id'])
            intro = f'[来自:{c.get("label", oid)}] {c.get("description", "")}'.encode('utf-8')
            self.ensure_object(engine, oid, intro)

        h, u, ctx = self._sequence_context(engine, utterance_bytes, stumble_ratio, nll_norm, awaiting_from)
        keys = torch.stack([self.relative_fingerprint(cid) for cid in ids], dim=0)
        obj_states, recency, unread_flags = self._cue_context(cues, ids, last_speaker, awaiting_from)
        est_bytes = [
            int(c.get('unread_bytes', 0)) if bool(c.get('has_unread', False)) else 256
            for c in cues
        ]
        prior_vec = self._resolve_causal_prior(ids, causal_values=causal_values)

        res = self._eval_sequential_logits(
            kind='in', h=h, u=u, ctx=ctx, keys=keys, recency=recency, obj_states=obj_states,
            unread_flags=unread_flags, prior_vec=prior_vec, max_picks=max_picks,
            est_bytes=est_bytes, budget_bytes=budget_bytes, rng=rng,
        )
        selected_ids = tuple(ids[i] for i in res['chosen_indices'])
        did = self._record_pending_decision(dict(
            kind='in',
            sampled=bool(res['steps_meta']),
            ids=list(ids),
            selected_ids=list(selected_ids),
            steps_meta=res['steps_meta'],
            h=h.detach(),
            u=u.detach(),
            ctx=ctx.detach(),
            keys=keys.detach(),
            obj_states=(None if obj_states is None else obj_states.detach()),
            recency=recency.detach(),
            unread_flags=unread_flags.detach(),
            prior_vec=prior_vec.detach(),
            policy_version=int(self._policy_version),
        ), engine=engine)
        dec = dict(
            decision_id=did,
            kind='in',
            selected_object_ids=selected_ids,
            stopped_by_policy=bool(res['stopped_by_policy']),
            stopped_by_budget=bool(res['stopped_by_budget']),
            path_logp=float(res['path_logp']),
            step_probs=res['step_probs'],
            sampled=bool(res['steps_meta']),
            policy_version=int(self._policy_version),
        )
        self.last_decision = dec
        return dec

    @torch.no_grad()
    def select_action_recipients(
        self,
        engine,
        cues: list[dict],
        *,
        utterance_bytes: bytes = b'',
        operation: str = 'speak',
        max_picks: int = 3,
        budget_bytes: int = 1600,
        stumble_ratio: float = 1.0,
        nll_norm: float = 0.0,
        last_speaker: str | None = None,
        awaiting_from: str | set[str] | tuple[str, ...] | list[str] | None = None,
        causal_values: dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
        conditional_values=None,
        retain_condition=None,
        utterance_key: torch.Tensor | None = None,
        impression_only: bool = False,
    ) -> dict | None:
        """Read an address impression or sample the one actual outgoing decision."""
        dev = self.device
        if operation in ('think', 'wait') or not cues:
            if impression_only:
                return None
            did = self._record_pending_decision(dict(
                kind='out', operation=str(operation), sampled=False, ids=[], selected_ids=[],
                steps_meta=[], policy_version=int(self._policy_version),
            ), engine=engine)
            return dict(
                decision_id=did, kind='out', operation=str(operation),
                intended_recipients=(), stopped_by_policy=True, stopped_by_budget=False,
                path_logp=0.0,
                step_probs=[], sampled=False,
                policy_version=int(self._policy_version),
            )

        ids = [str(c['object_id']) for c in cues]
        for c in cues:
            oid = str(c['object_id'])
            if c.get('reference') is not None:
                continue  # Known content is not another person's identity/fingerprint.
            intro = f'[来自:{c.get("label", oid)}] {c.get("description", "")}'.encode('utf-8')
            self.ensure_object(engine, oid, intro)

        h, u, ctx = self._sequence_context(engine, utterance_bytes, stumble_ratio, nll_norm, awaiting_from)
        if utterance_key is not None:
            u = utterance_key.to(u)
            ctx[1] = 1.
        from scripts.ib_local.gaze_sensory import encode_sensory_batch
        from scripts.ib_local.event_world_ledger import EventReference
        references = [c for c in cues if c.get('reference') is not None]
        reference_keys = {}
        for cue in references:
            saved = cue.get('condition_key')
            if saved is not None:
                key = torch.as_tensor(saved, device=dev, dtype=torch.float32)
                if key.shape == (self.d_model,) and bool(torch.isfinite(key).all()) and float(key.norm()) > 0:
                    reference_keys[cue['object_id']] = F.normalize(key, dim=-1, eps=1e-6)
        unread = [c for c in references if c['object_id'] not in reference_keys]
        raw_reference_keys = encode_sensory_batch(engine,
            [EventReference(**c['reference']).content_bytes() for c in unread],
            d_model=self.d_model, device=dev)
        reference_keys.update({c['object_id']: key for c, key in zip(unread, raw_reference_keys)})
        center = self.fp_center.to(dev) if self.fp_center is not None else 0.
        keys = torch.stack([
            F.normalize(reference_keys[cid] - center, dim=-1, eps=1e-6)
            if cid in reference_keys else self.relative_fingerprint(cid) for cid in ids], dim=0)
        # A bookmark is perceived together with the known reader. The condition
        # passed to consequence prediction still carries the original content alone.
        for i, cue in enumerate(cues):
            reader = cue.get('shared_with')
            if reader is not None and reader in self.fingerprints and cue.get('reference') is not None:
                partner = self.relative_fingerprint(reader).to(keys)
                keys[i] = F.normalize(keys[i] + partner, dim=-1, eps=1e-6)
        obj_states, recency, unread_flags = self._cue_context(cues, ids, last_speaker, awaiting_from)
        stop_bias = 0.0
        prior_vec = self._resolve_causal_prior(ids, causal_values=causal_values)
        if references:
            # One reference choice has a uniform base measure over known events.
            # Merely retaining more events must not multiply its prior mass.
            from collections import Counter
            variants = Counter(c['reference']['event_id'] for c in references)
            # A shared excerpt and a longer private reading divide the same event's mass.
            prior_vec = prior_vec + prior_vec.new_tensor([
                -math.log(len(variants) * variants[c['reference']['event_id']])
                if c.get('reference') is not None else 0. for c in cues])
        conditional = None
        if conditional_values is not None:
            def conditional(selected, proposals):
                return conditional_values(tuple(ids[i] for i in selected),
                                          tuple(ids[i] for i in proposals), reference_keys)
        res = self._eval_sequential_logits(
            kind='out', h=h, u=u, ctx=ctx, keys=keys, recency=recency, obj_states=obj_states,
            unread_flags=unread_flags, prior_vec=prior_vec, max_picks=max_picks,
            est_bytes=([len(EventReference(**c['reference']).content_bytes())
                        if c.get('reference') is not None else 0 for c in cues] if references else None),
            budget_bytes=budget_bytes, stop_logit_bias=stop_bias, rng=rng,
            conditional_values=conditional,
            conditional_budget=int(getattr(engine, 'joint_proposal_budget', 0)),
            first_step_only=impression_only,
        )
        if impression_only:
            # STOP contributes a zero key. No RNG draw or decision ID is issued.
            weights = res['first_probs']
            keys = self.recipient_keys(ids)
            keys = torch.cat((keys, keys.new_zeros(1, self.d_model)))
            return dict(mean=weights @ keys, weights=weights, keys=keys, objects=(*ids, None))
        selected_ids = tuple(ids[i] for i in res['chosen_indices'])
        if retain_condition is not None and res['steps_meta']:
            retain_condition(selected_ids, reference_keys)
        chosen_refs = [c for c in cues if c['object_id'] in selected_ids and c.get('reference') is not None]
        did = self._record_pending_decision(dict(
            kind='out',
            operation=str(operation),
            compact_score_trace=bool(references),
            recipient_ids=[i for i in selected_ids if i not in reference_keys],
            sampled=bool(res['steps_meta']),
            ids=list(ids),
            baseline_ids=[i for i in ids if i not in reference_keys],
            selected_ids=list(selected_ids),
            steps_meta=res['steps_meta'],
            h=h.detach(),
            u=u.detach(),
            ctx=ctx.detach(),
            keys=keys.detach(),
            obj_states=(None if obj_states is None else obj_states.detach()),
            recency=recency.detach(),
            unread_flags=unread_flags.detach(),
            prior_vec=prior_vec.detach(),
            stop_logit_bias=float(stop_bias),
            policy_version=int(self._policy_version),
        ), engine=engine)
        return dict(
            decision_id=did,
            kind='out',
            operation=str(operation),
            intended_recipients=tuple(i for i in selected_ids if i not in reference_keys),
            references=[c['reference'] for c in chosen_refs],
            stopped_by_policy=bool(res['stopped_by_policy']),
            stopped_by_budget=bool(res['stopped_by_budget']),
            path_logp=float(res['path_logp']),
            step_probs=res['step_probs'],
            sampled=bool(res['steps_meta']),
            policy_version=int(self._policy_version),
        )

    def _close_return_trace(self, entry: dict) -> None:
        """Learn the decision-context baseline once, from its observed return."""
        if entry.get('return_closed') or 'return_start' not in entry:
            return
        entry['return_closed'] = True
        key = entry.get('baseline_key', str(entry['kind']))
        baselines = self.__dict__.setdefault('_event_baselines', {})
        value = float(entry['observed_return'])
        old = float(baselines.get(key, value))
        baselines[key] = self.baseline_decay * old + (1-self.baseline_decay) * value

    def settle_decision_credit(
        self, decision_id: str, *, settlement_id: str,
        measured_value: float | None, evidence_kind: str = 'measured_external',
        target_version: int = 1, learner_id: str = 'gaze_pointer',
        max_policy_lag: int = 16,
    ) -> dict:
        """Single-decision compatibility entry, using the same return update."""
        result = self.settle_trajectory_credit(
            (str(decision_id),), settlement_id=settlement_id,
            measured_value=measured_value, evidence_kind=evidence_kind,
            target_version=target_version, learner_id=learner_id,
            max_policy_lag=max_policy_lag, include_future=False)
        return result['decisions'][0]

    def settle_trajectory_credit(
        self, decision_ids, *, settlement_id: str, measured_value: float | None,
        discount: float = 1.0, evidence_kind: str = 'measured_external',
        target_version: int = 1, learner_id: str = 'gaze_pointer',
        max_policy_lag: int = 16, include_future: bool = True,
        excluded_future_decisions=(), apply_prefix_baseline: bool = False,
    ) -> dict:
        """Pay one measured return increment through bounded frozen score traces.

        A trace opens on its first directly attributed measured consequence.
        Subsequent measured settlements extend that trace's finite return; they
        do not assert that a particular old fact caused the new observation.
        The existing policy-lag and pending-capacity bounds close the window.
        All trace gradients are summed on CPU before one original optimizer step.
        """
        ids = list(dict.fromkeys(map(str, decision_ids)))
        sid, lid, ver = str(settlement_id), str(learner_id), int(target_version)
        batch_key = (sid, '__trajectory_return__', lid, ver)
        valid = (str(evidence_kind) != 'unavailable'
                 and isinstance(measured_value, (int, float))
                 and math.isfinite(float(measured_value)))
        def status(did, name):
            return dict(decision_id=did, applied=False, application_status=name)
        if not valid:
            return dict(applied=False, decisions=[status(d, 'unavailable_evidence') for d in ids])
        if ((include_future and batch_key in self._applied_credit_keys)
                or (not include_future and ids and all((sid, d, lid, ver) in self._applied_credit_keys for d in ids))):
            return dict(applied=False, decisions=[status(d, 'duplicate_skipped') for d in ids])
        if not math.isfinite(float(discount)) or not 0 <= discount <= 1:
            raise ValueError('Return discount must lie in [0, 1]')
        clock = self._event_return_clock
        if include_future:
            self._applied_credit_keys.add(batch_key)
        direct = set(ids)
        candidates = ids + [d for d, e in self._pending_ledger.items()
                            if include_future and d not in direct
                            and 'return_start' in e and not e.get('return_closed')
                            and d not in excluded_future_decisions]
        g_val = float(measured_value)
        accum = {}
        results, future_count, participating = [], 0, 0
        for did in candidates:
            entry = self._pending_ledger.get(did)
            key = (sid, did, lid, ver)
            result = None
            if entry is None:
                result = status(did, 'missing_decision')
            elif key in self._applied_credit_keys:
                result = status(did, 'duplicate_skipped')
            elif entry.get('return_closed') or self._policy_version - int(entry.get('policy_version', 0)) > max_policy_lag:
                self._close_return_trace(entry)
                entry['settled'] = True
                result = status(did, 'skipped_stale_policy_lag')
            else:
                # Only direct evidence opens a trace: unrelated or out-of-order
                # observations cannot silently open another pending action.
                first_return = 'return_start' not in entry
                if first_return:
                    entry['return_start'] = clock
                    entry['return_discount'] = float(discount)
                    entry['observed_return'] = 0.0
                    entry['paid_advantage'] = 0.0
                age = clock - int(entry['return_start'])
                entry['observed_return'] += float(entry['return_discount']) ** age * g_val
                advantage = max(-0.25, min(0.25, entry['observed_return'] - float(entry.get('baseline_at_decision', 0.0))))
                correction = advantage - float(entry['paid_advantage'])
                entry['paid_advantage'] = advantage
                sampled = bool(entry.get('sampled')) and bool(entry.get('steps_meta'))
                use_prefix = first_return and (include_future or apply_prefix_baseline) and evidence_kind == 'measured_external'
                prefix_applied = False
                if sampled and (correction or use_prefix):
                    for name, eligibility in entry.items():
                        if name.startswith('eligibility_'):
                            if not correction:
                                continue
                            i, term = int(name[len('eligibility_'):]), eligibility * -correction
                        elif use_prefix and name.startswith('prefix_eligibility_'):
                            i, term = int(name[len('prefix_eligibility_'):]), eligibility
                            prefix_applied = True
                        else:
                            continue
                        if i in accum:
                            accum[i].add_(term)
                        else:
                            accum[i] = term.clone()
                if not entry.get('settled'):
                    for oid in entry.get('recipient_ids', entry.get('selected_ids', ())):
                        self.target_counts[oid] = int(self.target_counts.get(oid, 0)) + 1
                        old = self.target_g_ema.get(oid)
                        self.target_g_ema[oid] = g_val if old is None else 0.8 * old + 0.2 * g_val
                entry['settled'] = True
                participating += 1
                future_count += int(did not in direct)
                result = dict(applied=True, application_status='applied' if sampled else 'baseline_only_unsampled',
                              decision_id=did, kind=str(entry['kind']),
                              lag=self._policy_version - int(entry.get('policy_version', 0)),
                              advantage=advantage, return_correction=correction,
                              observed_return=entry['observed_return'], return_age=age)
                if prefix_applied:
                    result['issued_prefix_credit'] = True
            if did in direct:
                if result['applied'] or result['application_status'] == 'skipped_stale_policy_lag':
                    self._applied_credit_keys.add(key)
                results.append(result)
        self._step_accumulated_gradients(accum)
        self._event_return_clock += 1
        if participating:
            with torch.no_grad():
                if int(self.step_count.item()) == 0:
                    self.baseline_g.fill_(g_val)
                else:
                    self.baseline_g.mul_(self.baseline_decay).add_((1-self.baseline_decay)*g_val)
                self.step_count.add_(1)
        return dict(applied=bool(participating), decisions=results,
                    future_trace_count=future_count, trace_count=participating,
                    return_clock=clock, policy_version=self._policy_version)

    def _step_accumulated_gradients(self, accum: dict[int, torch.Tensor]) -> bool:
        """Apply accumulated policy gradients once across base, dual, and sequential heads."""
        offset = 0
        for opt, params in ((self._opt, list(self.parameters())),
                            (self._dual_opt, list(self._dual().parameters())),
                            (self._seq_opt, list(self._seq().parameters()))):
            opt.zero_grad(set_to_none=True)
            live = []
            for i, param in enumerate(params):
                if offset + i in accum:
                    param.grad = accum[offset + i].to(param)
                    live.append(param)
            if live:
                torch.nn.utils.clip_grad_norm_(live, 1.0)
                opt.step()
            offset += len(params)
        if accum:
            self._policy_version += 1
            return True
        return False

    def settle_idle_input_refusal(self, decision_id: str, *, metabolic_floor: float = 0.02) -> dict:
        """Charge opportunity and metabolic cost when input gaze chooses step-0 STOP despite unread events."""
        did = str(decision_id)
        entry = self._pending_ledger.pop(did, None)
        if (entry is None or entry.get('kind') != 'in' or entry.get('selected_ids')
                or not (bool(entry.get('sampled')) and bool(entry.get('steps_meta')))):
            return dict(decision_id=did, applied=False, application_status='skipped')
        baseline = float(entry.get('baseline_at_decision', 0.0))
        advantage = -min(0.25, max(baseline, float(metabolic_floor)))
        accum = {}
        for name, eligibility in entry.items():
            if name.startswith('eligibility_'):
                i = int(name[len('eligibility_'):])
                accum[i] = eligibility.detach().cpu().clone() * (-advantage)
        stepped = self._step_accumulated_gradients(accum)
        return dict(
            decision_id=did,
            applied=stepped,
            application_status='applied_idle_refusal' if stepped else 'no_grad',
            advantage=advantage,
            policy_version=int(self._policy_version),
        )


    def _supply_metrics(self) -> dict:
        """SADL-inspired upstream separation telemetry (raw cone vs centered relative keys)."""
        keys = sorted(self.fingerprints.keys())
        if len(keys) < 2:
            return dict(raw_fp_max_cos=None, rel_fp_max_cos=None, delta_unit_sep=None)
        raw_max = -1.0
        rel_max = -1.0
        d_sep_max = 0.0
        with torch.no_grad():
            raws = [self.fingerprints[k].to(self.device) for k in keys]
            rels = [self.relative_fingerprint(k) for k in keys]
            deltas = [self._compute_delta(k, 1.0) for k in keys]
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    rc = float(F.cosine_similarity(raws[i][None], raws[j][None]).item())
                    raw_max = max(raw_max, rc)
                    if float(rels[i].norm()) > 1e-4 and float(rels[j].norm()) > 1e-4:
                        kc = float(F.cosine_similarity(rels[i][None], rels[j][None]).item())
                        rel_max = max(rel_max, kc)
                    d_sep_max = max(d_sep_max, float((deltas[i] - deltas[j]).norm().item()))
        return dict(
            raw_fp_max_cos=round(raw_max, 5),
            rel_fp_max_cos=round(rel_max, 5),
            delta_unit_sep=round(d_sep_max, 5),
        )

    def diagnostics(self) -> dict:
        supply = self._supply_metrics()
        return dict(
            schema=2,
            centered_target_v1=True,
            d_model=self.d_model,
            d_gaze=self.d_gaze,
            param_count=sum(p.numel() for p in self.parameters()),
            step_count=int(self.step_count.item()),
            boundary_steps=int(self.boundary_steps.item()),
            target_to_action_norm=round(float(self.target_to_action.weight.detach().norm().item()), 6),
            raw_fp_max_cos=supply['raw_fp_max_cos'],
            rel_fp_max_cos=supply['rel_fp_max_cos'],
            delta_unit_sep=supply['delta_unit_sep'],
            baseline_g=round(float(self.baseline_g.item()), 6),
            mean_entropy=round(float(self.mean_entropy.item()), 4),
            known_objects=sorted(self.fingerprints.keys()),
            target_counts=dict(self.target_counts),
            target_g_ema={k: round(float(v), 6) for k, v in self.target_g_ema.items()},
            interaction_mode_counts=dict(self.interaction_mode_counts),
            other_world_model={
                k: {mk: (int(mv) if mk == 'count' else round(float(mv), 5)) for mk, mv in v.items()}
                for k, v in self.other_model_ema.items()
            },
            last_decision=copy.deepcopy(self.last_decision),
        )


def enabled(engine) -> bool:
    return (
        engine is not None
        and getattr(engine, 'gaze_pointer_schema', None) in (1, 2)
        and hasattr(getattr(engine, 'model', None), 'gaze_pointer')
        and isinstance(engine.model.gaze_pointer, GazeObjectPointer)
    )


def configure(
    engine,
    config: dict | None = None,
    *,
    d_gaze: int = 64,
    lr: float = 1.5e-3,
    entropy_coef: float = 0.025,
    causal_prior_scale: float = 1.0,
    boundary_loss_weight: float = 0.25,
    fp_ema: float = 0.25,
    baseline_decay: float = 0.90,
    enable_other_world: bool = False,
    initialize: bool = True,
) -> GazeObjectPointer:
    """Attach opt-in O(1) GazeObjectPointer cleanly to MengLi's model."""
    d_model, device = _resolve_model_dim_and_device(engine)
    if hasattr(engine.model, 'gaze_pointer') and isinstance(engine.model.gaze_pointer, GazeObjectPointer):
        mod = engine.model.gaze_pointer
        mod.enable_other_world = bool(enable_other_world)
    else:
        mod = GazeObjectPointer(
            d_model,
            d_gaze=d_gaze,
            lr=lr,
            entropy_coef=entropy_coef,
            causal_prior_scale=causal_prior_scale,
            boundary_loss_weight=boundary_loss_weight,
            fp_ema=fp_ema,
            baseline_decay=baseline_decay,
            enable_other_world=enable_other_world,
            device=device,
        )
        engine.model.gaze_pointer = mod
    engine.gaze_pointer_schema = 2
    engine._gaze_boundary_context = None
    try:
        from scripts.ib_local import run_navigation_residual_wood as _legacy
        _legacy._DERIVED.add('_gaze_boundary_context')
    except Exception:
        pass
    if config is not None:
        config['gaze_pointer'] = dict(
            schema=2,
            d_gaze=int(d_gaze),
            lr=float(lr),
            entropy_coef=float(entropy_coef),
            causal_prior_scale=float(causal_prior_scale),
            boundary_loss_weight=float(boundary_loss_weight),
            fp_ema=float(fp_ema),
            baseline_decay=float(baseline_decay),
            enable_other_world=bool(enable_other_world),
        )
    return mod


def diagnostics(engine) -> dict | None:
    if not enabled(engine):
        return None
    return engine.model.gaze_pointer.diagnostics()
