"""GDN byte prediction conditioned by the fast table."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from scripts.ib_local.gated_deltanet import GatedDeltaNetLM


LEXICAL = ("source.embedding.weight", "decoder.weight", "decoder.bias")
FLOOR = 1e-6


class TableGDN(nn.Module):
    """GatedDeltaNetLM plus table injection; the base is built first so its weights match."""

    def __init__(self, base: GatedDeltaNetLM, use_table: bool, inject_layer: int = 1):
        super().__init__()
        self.base, self.use_table, self.inject_layer = base, use_table, inject_layer
        if use_table:
            d = base.d
            self.table_key = nn.Linear(256, d, bias=False)
            self.table_value = nn.Linear(256, d, bias=False)
            nn.init.normal_(self.table_value.weight, std=0.02)
            self.key_norm, self.query_norm = nn.RMSNorm(d), nn.RMSNorm(d)
            self.mix = nn.Linear(d, 1)
            nn.init.zeros_(self.mix.weight)
            nn.init.constant_(self.mix.bias, math.log(math.expm1(0.5)))

    def initial_state(self, batch, device=None):
        state = self.base.initial_state(batch, device=device)
        if hasattr(self, 'coevolution'):
            state = torch.cat((state, state.new_zeros(*state.shape[:-1],
                               self.coevolution.state_size)), -1)
        return state

    def forward(self, ids, targets, state, table_logp):
        logits, next_state, diagnostics = self.predict(ids, state, table_logp)
        loss = F.cross_entropy(logits.reshape(-1, self.base.vocab_size), targets.reshape(-1))
        return loss, next_state, diagnostics

    def _input_field(self, ids, embeddings=None):
        h = self.base.source.embedding(ids) if embeddings is None else embeddings
        field = getattr(self, 'coevolution', None)
        if field is not None and field.native:
            return field.condition(self._coev_owner(), h), None, (None, None, None)
        projections = (None, None, None) if field is None else field.prepare(self._coev_owner(), *ids.shape)
        return h, field, projections

    def _run_layer_slice(self, start, end, h, state, table_logp, field, incoming,
                         field_keys, field_bias, diagnostics, skip_diagnostics):
        base = self.base
        states = []
        for index in range(start, end):
            layer = base.layers[index]
            if self.use_table and index == self.inject_layer:
                f = table_logp - table_logp.mean(-1, keepdim=True)
                key = self.key_norm(self.table_key(f))
                gate = torch.sigmoid((self.query_norm(h) * key).sum(-1, keepdim=True)
                                     / math.sqrt(base.d))
                h = h + gate * self.table_value(f)
                if not skip_diagnostics:
                    diagnostics["table_gate_mean"] = gate.detach().mean()
            packed = state[index]
            if field is not None:
                h, incoming, work_diag = field.exchange(layer, h, incoming,
                    packed[:, layer.state_size:], field_keys, field_bias)
                packed = packed[:, :layer.state_size]
            h, next_state, layer_diag = layer(h, packed)
            if field is not None:
                next_state = torch.cat((next_state, incoming[:, -1].flatten(1)), -1)
                layer_diag.update(work_diag)
            states.append(next_state)
            if not skip_diagnostics:
                for key_name, value in layer_diag.items():
                    diagnostics[f"l{index}_{key_name}"] = value
        return h, states, incoming

    def predict_hnet_enc(self, ids, state, table_logp, prev_k, has_prev):
        """H-Net §2.4 stage 1: outer encoder [0..enc_layers) + causal 1-byte router."""
        base = self.base
        hnet = self.hnet_chunker
        skip_diagnostics = getattr(self, '_decode_no_diagnostics', False) and not torch.is_grad_enabled()
        h, field, (incoming, field_keys, field_bias) = self._input_field(ids)
        if getattr(base, "self_oracle", False):
            from scripts.ib_local.self_state import marker_letter_mask
            mask = marker_letter_mask(ids)
            for layer in base.layers:
                layer.write_mask = mask
        diag = {}
        h_enc, enc_states, inc_enc = self._run_layer_slice(
            0, hnet.enc_layers, h, state, table_logp, field, incoming,
            field_keys, field_bias, diag, skip_diagnostics)
        p_t, b_t, k_t = hnet.route_step(h_enc, prev_k, has_prev)
        return h_enc, p_t, b_t, k_t, torch.stack(enc_states, 0), inc_enc, field_keys, field_bias

    def predict_hnet_core(self, h_enc, p_t, state, prev_z_bar, inc_enc, field_keys, field_bias):
        """H-Net §2.4 stage 2 (boundary-only): 24 deep core layers + EMA dechunk update."""
        base = self.base
        hnet = self.hnet_chunker
        core_start = hnet.enc_layers
        core_end = base.num_layers - hnet.dec_layers
        skip_diagnostics = getattr(self, '_decode_no_diagnostics', False) and not torch.is_grad_enabled()
        field = None if inc_enc is None else self.coevolution
        diag = {}
        z_t, core_states, inc_core = self._run_layer_slice(
            core_start, core_end, h_enc, state, None, field, inc_enc,
            field_keys, field_bias, diag, skip_diagnostics)
        z_bar = hnet.dechunk_update(z_t, p_t, prev_z_bar)
        return z_bar, torch.stack(core_states, 0), inc_core

    def predict_hnet_dec(self, h_enc, z_bar, state, table_logp, inc_bar, field_keys, field_bias,
                         *, decode=True, endpoint=False, span_summary=False):
        """H-Net §2.4 stage 3: skip residual + outer decoder [core_end..num_layers) + logits."""
        base = self.base
        hnet = self.hnet_chunker
        core_end = base.num_layers - hnet.dec_layers
        skip_diagnostics = getattr(self, '_decode_no_diagnostics', False) and not torch.is_grad_enabled()
        field = None if inc_bar is None else self.coevolution
        diag = {}
        h = hnet.combine_skip(z_bar, h_enc)
        h, dec_states, _ = self._run_layer_slice(
            core_end, base.num_layers, h, state, table_logp, field, inc_bar,
            field_keys, field_bias, diag, skip_diagnostics)
        dec_stack = torch.stack(dec_states, 0)
        if span_summary:
            diag['span_sum'] = base.final_norm(h).sum(dim=1)
        if not decode:
            if endpoint:
                diag['endpoint'] = base.final_norm(h[:, -1:])
            return None, dec_stack, diag
        h = base.final_norm(h)
        logits = base.decoder(h)
        if not torch.is_grad_enabled():
            diag['decoder_input'] = h
        if self.use_table:
            weight = F.softplus(self.mix(h))
            logits = logits + weight * table_logp
            if not skip_diagnostics:
                diag["table_weight_mean"] = weight.detach().mean()
        return logits, dec_stack, diag

    def predict(self, ids, state, table_logp, *, decode=True, endpoint=False, span_summary=False,
                embeddings=None):
        if not (decode or endpoint or span_summary) and torch.is_grad_enabled():
            raise ValueError('state-only execution is for known no-gradient payloads')
        base = self.base
        hnet = getattr(self, 'hnet_chunker', None)
        step_st = getattr(self, '_hnet_step_state', None)
        total = getattr(step_st, 'observation_length', None)
        stream = step_st if total is not None else None
        hnet_active = (hnet is not None and hnet.active_for(total or ids.shape[1]))
        if embeddings is not None and hnet_active:
            raise ValueError('embedded perturbations require the direct recurrent transition')
        if hnet_active and step_st is not None and stream is None and ids.shape[1] == 1:
            hnet._pending_ratio_loss = None
            core_start = hnet.enc_layers
            core_end = base.num_layers - hnet.dec_layers
            h_enc, p_t, b_t, k_t, enc_st, inc_enc, f_keys, f_bias = self.predict_hnet_enc(
                ids, state, table_logp, step_st.prev_k, step_st.has_prev)
            step_st.prev_k = k_t
            step_st.has_prev = True
            step_st.steps += 1
            if bool(b_t[0].item()):
                step_st.boundaries += 1
                z_bar, core_st, inc_core = self.predict_hnet_core(
                    h_enc, p_t, state, step_st.prev_z_bar, inc_enc, f_keys, f_bias)
                step_st.prev_z_bar = z_bar
                step_st.prev_inc = inc_core
            else:
                core_st = state[core_start:core_end]
                z_bar = step_st.prev_z_bar
                inc_core = step_st.prev_inc
            logits, dec_st, diagnostics = self.predict_hnet_dec(
                h_enc, z_bar, state, table_logp, inc_core, f_keys, f_bias, decode=decode,
                endpoint=endpoint, span_summary=span_summary)
            next_state = torch.cat((enc_st, core_st, dec_st), dim=0)
            return logits, next_state, diagnostics
        skip_diagnostics = getattr(self, '_decode_no_diagnostics', False) and not torch.is_grad_enabled()
        diagnostics, states = {}, []
        h, field, (incoming, field_keys, field_bias) = self._input_field(ids, embeddings)
        if getattr(base, "self_oracle", False):
            from scripts.ib_local.self_state import marker_letter_mask
            mask = marker_letter_mask(ids)
            for layer in base.layers:
                layer.write_mask = mask
        hnet_pack = None
        core_start = hnet.enc_layers if hnet_active else -1
        core_end = (base.num_layers - hnet.dec_layers) if hnet_active else -1
        if hnet is not None and not hnet_active:
            hnet._pending_ratio_loss = None
        for index, layer in enumerate(base.layers):
            if hnet_active and index == core_start:
                p_b, b_mask, r_loss = hnet.route(h, stream=stream)
                hnet._pending_ratio_loss = r_loss if torch.is_grad_enabled() else None
                hnet_pack = hnet.chunk(h, p_b, b_mask, incoming=(incoming if field is not None else None))
                h = hnet_pack['x_chunk']
                if not hnet_pack['M_max']:
                    diagnostics['hnet_core_empty'] = True
                if field is not None:
                    incoming = hnet_pack['incoming_chunk']
                if not skip_diagnostics:
                    diagnostics["hnet_boundary_rate"] = b_mask.detach().mean()
                    diagnostics["hnet_ratio_loss"] = r_loss.detach()
            elif hnet_active and index == core_end:
                h, inc_up = hnet.dechunk(h, hnet_pack, incoming_chunk=(incoming if field is not None else None),
                                         stream=stream)
                if field is not None:
                    incoming = inc_up
                hnet_pack = None
            if hnet_pack is not None and not hnet_pack['M_max']:
                states.append(state[index])
                if not skip_diagnostics:
                    diagnostics[f'l{index}_alpha_mean'] = h.new_zeros(())
                continue
            if self.use_table and index == self.inject_layer:
                f = table_logp - table_logp.mean(-1, keepdim=True)
                key = self.key_norm(self.table_key(f))
                gate = torch.sigmoid((self.query_norm(h) * key).sum(-1, keepdim=True)
                                     / math.sqrt(base.d))
                h = h + gate * self.table_value(f)
                if not skip_diagnostics:
                    diagnostics["table_gate_mean"] = gate.detach().mean()
            packed = state[index]
            if field is not None:
                h, incoming, work_diag = field.exchange(layer, h, incoming,
                    packed[:, layer.state_size:], field_keys, field_bias)
                packed = packed[:, :layer.state_size]
            if (hnet_pack is not None and h.shape[0] > 1
                    and int(hnet_pack['counts'].min().item()) < int(hnet_pack['M_max'])):
                # Exact B>1 padded deep-core state: step each row strictly up to its own boundary
                # count `m` so shorter rows' recurrent state is never over-advanced through padding.
                B_cur = h.shape[0]
                counts_l = hnet_pack['counts'].tolist()
                h_rows, st_rows = [], []
                layer_diag = {}
                for bi in range(B_cur):
                    m_i = max(1, int(counts_l[bi]))
                    h_i, st_i, diag_i = layer(h[bi:bi + 1, :m_i], packed[bi:bi + 1])
                    if m_i < h.shape[1]:
                        h_i = F.pad(h_i, (0, 0, 0, h.shape[1] - m_i))
                    h_rows.append(h_i)
                    st_rows.append(st_i)
                    layer_diag = diag_i
                h = torch.cat(h_rows, dim=0)
                next_state = torch.cat(st_rows, dim=0)
            else:
                h, next_state, layer_diag = layer(h, packed)
            if field is not None:
                if (hnet_pack is not None and h.shape[0] > 1
                        and int(hnet_pack['counts'].min().item()) < int(hnet_pack['M_max'])):
                    last_inc = torch.stack([
                        incoming[bi, max(0, int(hnet_pack['counts'][bi].item()) - 1)].flatten()
                        for bi in range(h.shape[0])
                    ], dim=0)
                    next_state = torch.cat((next_state, last_inc), -1)
                else:
                    next_state = torch.cat((next_state, incoming[:, -1].flatten(1)), -1)
                layer_diag.update(work_diag)
            states.append(next_state)
            for key_name, value in layer_diag.items():
                diagnostics[f"l{index}_{key_name}"] = value
        if span_summary:
            diagnostics['span_sum'] = base.final_norm(h).sum(dim=1)
        if not decode:
            if endpoint:
                diagnostics['endpoint'] = base.final_norm(h[:, -1:])
            return None, torch.stack(states, 0), diagnostics
        h = base.final_norm(h)
        logits = base.decoder(h)
        if endpoint:
            diagnostics['endpoint'] = h[:, -1:]
        if ids.shape[1] == 1 and not torch.is_grad_enabled():
            diagnostics['decoder_input'] = h
        if self.use_table:
            weight = F.softplus(self.mix(h))
            logits = logits + weight * table_logp
            if not skip_diagnostics:
                diagnostics["table_weight_mean"] = weight.detach().mean()
        if not skip_diagnostics:
            diagnostics["alpha_mean"] = torch.stack(
                [diagnostics[f"l{i}_alpha_mean"] for i in range(base.num_layers)]).mean()
        return logits, torch.stack(states, 0), diagnostics
