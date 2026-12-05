"""Lossless gaze routing/checkpoint state, including old companion heads."""
from __future__ import annotations
from collections import OrderedDict
import copy
import torch
from torch.nn import functional as F
from scripts.ib_local.gaze_sensory import _tensor_to_b64, _b64_to_tensor


def capture_body_gaze(engine):
    pointer = getattr(engine.model, 'gaze_pointer', None)
    return None if pointer is None else pointer.export_dynamic_state()


def restore_body_gaze(engine, checkpoint):
    """Restore body-owned policy state, accepting its old world-owned location."""
    pointer = getattr(engine.model, 'gaze_pointer', None)
    if pointer is None:
        return
    payload = checkpoint.get('gaze_dynamic_state')
    if not isinstance(payload, dict):
        world = checkpoint.get('world') or {}
        port = world.get('mother_unified_port') or world.get('unified_world_port') or {}
        payload = port.get('gaze_dynamic_state')
    if isinstance(payload, dict):
        pointer.load_dynamic_state(copy.deepcopy(payload))
        pointer.__dict__['_body_checkpoint_owned'] = True


class GazeCheckpoint:
    def _export_opt(self, opt: torch.optim.Optimizer) -> dict:
        raw = opt.state_dict()
        enc_state = {}
        for pid, st in raw.get('state', {}).items():
            enc_st = {}
            for k, v in st.items():
                if torch.is_tensor(v):
                    enc_st[k] = dict(__tensor__=True, **_tensor_to_b64(v))
                else:
                    enc_st[k] = v
            enc_state[str(pid)] = enc_st
        return dict(state=enc_state, param_groups=copy.deepcopy(raw.get('param_groups', [])))


    def _load_opt(self, opt: torch.optim.Optimizer, payload: dict | None) -> None:
        if not isinstance(payload, dict) or 'state' not in payload:
            return
        dec_state = {}
        for pid_str, st in payload['state'].items():
            dec_st = {}
            for k, v in st.items():
                if isinstance(v, dict) and v.get('__tensor__'):
                    target_dev = torch.device('cpu') if k == 'step' else self.device
                    dec_st[k] = _b64_to_tensor(v, device=target_dev)
                else:
                    dec_st[k] = v
            dec_state[int(pid_str)] = dec_st
        restored = dict(state=dec_state, param_groups=copy.deepcopy(payload.get('param_groups', [])))
        opt.load_state_dict(restored)


    def _export_optimizer_state(self) -> dict:
        return self._export_opt(self._opt)


    def _load_optimizer_state(self, payload: dict | None) -> None:
        self._load_opt(self._opt, payload)


    def export_dynamic_state(self) -> dict:
        """Export exact fingerprints, global center, dual-channel & optional Other/World weights + bit-exact Adam state."""
        dual = self._dual()
        dual_weights = {k: _tensor_to_b64(v) for k, v in dual.state_dict().items()}
        owm: _OtherWorldModel | None = (
            self.__dict__.get('_other_world_model')
            if bool(getattr(self, 'enable_other_world', False)) else None
        )
        other_payload = {}
        if owm is not None:
            other_payload = dict(
                other_world_v1=True,
                other_model_d_latent=int(owm.d_latent),
                other_model_weights_b64={k: _tensor_to_b64(v) for k, v in owm.state_dict().items()},
                other_model_optimizer_state_b64=(
                    None if self._other_opt is None else self._export_opt(self._other_opt)
                ),
                other_states_b64={k: _tensor_to_b64(v.detach().cpu().float()) for k, v in self.other_states.items()},
                other_prev_transitions_b64={
                    k: [_tensor_to_b64(t.detach().cpu().float()) for t in trip]
                    for k, trip in self._other_prev_transitions.items()
                },
                other_model_ema=copy.deepcopy(self.other_model_ema),
            )
        seq = self._seq()
        seq_weights = {k: _tensor_to_b64(v) for k, v in seq.state_dict().items()}
        ledger_out = []
        for did, ent in list(self._pending_ledger.items())[-self._max_pending_ledger:]:
            ser = {}
            for k, v in ent.items():
                if torch.is_tensor(v):
                    ser[k] = dict(__tensor__=True, **_tensor_to_b64(v.detach().cpu().float()))
                else:
                    ser[k] = copy.deepcopy(v)
            ledger_out.append([did, ser])
        return dict(
            schema=2,
            centered_target_v1=True,
            dual_channel_v1=True,
            sequential_v21=True,
            event_baselines=dict(self.__dict__.get('_event_baselines', {})),
            verified_contact_work=copy.deepcopy(getattr(self, 'verified_contact_work', {})),
            fingerprints={k: v.detach().cpu().float().tolist() for k, v in self.fingerprints.items()},
            fingerprints_b64={k: _tensor_to_b64(v.detach().cpu().float()) for k, v in self.fingerprints.items()},
            fp_center=(None if self.fp_center is None else self.fp_center.detach().cpu().float().tolist()),
            fp_center_b64=(None if self.fp_center is None else _tensor_to_b64(self.fp_center.detach().cpu().float())),
            target_counts=dict(self.target_counts),
            target_g_ema={k: float(v) for k, v in self.target_g_ema.items()},
            interaction_mode_counts=dict(self.interaction_mode_counts),
            optimizer_state_b64=self._export_optimizer_state(),
            dual_weights_b64=dual_weights,
            dual_optimizer_state_b64=self._export_opt(self._dual_opt),
            seq_weights_b64=seq_weights,
            seq_optimizer_state_b64=self._export_opt(self._seq_opt),
            event_return_clock=int(self._event_return_clock),
            policy_version=int(self._policy_version),
            decision_seq=int(self._decision_seq),
            applied_credit_keys=[list(k) for k in sorted(self._applied_credit_keys)[-512:]],
            pending_ledger=ledger_out,
            **other_payload,
        )


    def load_dynamic_state(self, state: dict | None) -> None:
        if not isinstance(state, dict) or state.get('schema') not in (1, 2):
            return
        self.fingerprints = {}
        self.verified_contact_work = copy.deepcopy(state.get('verified_contact_work', {}))
        fp_b64 = state.get('fingerprints_b64')
        if isinstance(fp_b64, dict) and fp_b64:
            for k, payload in fp_b64.items():
                t = _b64_to_tensor(payload, device=self.device).float()
                if t.numel() == self.d_model:
                    self.fingerprints[str(k)] = t.detach()
        else:
            for k, vals in (state.get('fingerprints') or {}).items():
                t = torch.tensor(vals, device=self.device, dtype=torch.float32)
                if t.numel() == self.d_model:
                    self.fingerprints[str(k)] = F.normalize(t, dim=-1, eps=1e-6).detach()
        center_b64 = state.get('fp_center_b64')
        center_vals = state.get('fp_center')
        if isinstance(center_b64, dict) and center_b64.get('b64'):
            ct = _b64_to_tensor(center_b64, device=self.device).float()
            self.fp_center = ct.detach() if ct.numel() == self.d_model else None
        elif center_vals is not None:
            ct = torch.tensor(center_vals, device=self.device, dtype=torch.float32)
            self.fp_center = ct.detach() if ct.numel() == self.d_model else None
        else:
            self.fp_center = None
            self._refresh_fp_center(snap=True)
        self.target_counts = {str(k): int(v) for k, v in (state.get('target_counts') or {}).items()}
        self.target_g_ema = {str(k): float(v) for k, v in (state.get('target_g_ema') or {}).items()}
        self.interaction_mode_counts = {str(k): int(v) for k, v in (state.get('interaction_mode_counts') or {}).items()}
        if state.get('schema') == 2 and state.get('optimizer_state_b64') is not None:
            self._load_optimizer_state(state['optimizer_state_b64'])
        if state.get('dual_channel_v1') and isinstance(state.get('dual_weights_b64'), dict):
            dual = self._dual()
            restored_w = {k: _b64_to_tensor(v, device=self.device) for k, v in state['dual_weights_b64'].items()}
            dual.load_state_dict(restored_w, strict=False)
            if state.get('dual_optimizer_state_b64') is not None:
                self._load_opt(self._dual_opt, state['dual_optimizer_state_b64'])
        self.other_states = {}
        self._other_prev_transitions = {}
        self.other_model_ema = {}
        if state.get('other_world_v1') and isinstance(state.get('other_model_weights_b64'), dict):
            d_lat = int(state.get('other_model_d_latent') or 0)
            if d_lat > 0:
                owm = self._ensure_other_world(d_lat)
                owm_w = {k: _b64_to_tensor(v, device=self.device) for k, v in state['other_model_weights_b64'].items()}
                owm.load_state_dict(owm_w, strict=False)
                if state.get('other_model_optimizer_state_b64') is not None and self._other_opt is not None:
                    self._load_opt(self._other_opt, state['other_model_optimizer_state_b64'])
                for k, payload in (state.get('other_states_b64') or {}).items():
                    self.other_states[str(k)] = _b64_to_tensor(payload, device=self.device).float().detach()
                for k, trip in (state.get('other_prev_transitions_b64') or {}).items():
                    if isinstance(trip, list) and len(trip) == 3:
                        self._other_prev_transitions[str(k)] = tuple(
                            _b64_to_tensor(p, device=self.device).float().detach() for p in trip
                        )
                if isinstance(state.get('other_model_ema'), dict):
                    self.other_model_ema = copy.deepcopy(state['other_model_ema'])
        if not state.get('centered_target_v1'):
            with torch.no_grad():
                self.target_to_action.weight.zero_()
            self._opt.state.pop(self.target_to_action.weight, None)
        if state.get('sequential_v21') and isinstance(state.get('seq_weights_b64'), dict):
            seq = self._seq()
            restored_sw = {k: _b64_to_tensor(v, device=self.device) for k, v in state['seq_weights_b64'].items()}
            seq.load_state_dict(restored_sw, strict=False)
            if state.get('seq_optimizer_state_b64') is not None:
                self._load_opt(self._seq_opt, state['seq_optimizer_state_b64'])
        self._event_baselines = dict(state.get('event_baselines', {}))
        self._event_return_clock = int(state.get('event_return_clock', 0))
        self._policy_version = int(state.get('policy_version', 0))
        self._decision_seq = int(state.get('decision_seq', 0))
        self._applied_credit_keys = {
            (str(k[0]), str(k[1]), str(k[2]), int(k[3])) for k in (state.get('applied_credit_keys') or [])
        }
        self._pending_ledger = OrderedDict()
        for did, ser in (state.get('pending_ledger') or []):
            ent = {}
            for k, v in ser.items():
                if isinstance(v, dict) and v.get('__tensor__'):
                    ent[k] = _b64_to_tensor(v, device='cpu' if k.startswith(('eligibility_', 'prefix_eligibility_'))
                                            else self.device)
                else:
                    ent[k] = copy.deepcopy(v)
            self._pending_ledger[str(did)] = ent
        self._pending = None
