"""Explicit opt-in S/P migration for the existing continuous navigation body.

The observed CUDA recurrence evaluates memory and contact momentum from the
same residual. Reference layers use their bounded replay. Imagined forwards
cannot write P. Internal evolution happens at the decision boundary.
"""
from __future__ import annotations

import torch

from scripts.ib_local.bfss_gdn_capture import matrix_view, observed_momentum, quiet_packed
from scripts.ib_local.navigation_internal_rollout import InternalRolloutBody, InternalRolloutEngine


class MomentumBody(InternalRolloutBody):
    def objective(self, *args, **kwargs):
        if not getattr(self, '_momentum_active', False):
            return super().objective(*args, **kwargs)
        if hasattr(self, 'head_coupling'):
            from scripts.ib_local.adaptive_hamiltonian import bridge_state
            args = (*args[:2], bridge_state(self, args[2]), *args[3:])
        layers = self.body.base.layers
        captured = [None] * len(layers)
        native = {}
        handles = []
        adaptive = getattr(self, 'head_coupling', None)
        contact = getattr(adaptive, 'contact', None)
        for i, layer in enumerate(layers):
            impedance = adaptive.impedance[i, ..., 0, 0] if contact is not None else None
            if contact is not None and args[0].is_cuda:
                entry = dict(input=(self._momentum_current[i], contact.sensitivity_s[:, i],
                                   contact.sensitivity_p[:, i], impedance, contact.phi[i].detach()))
                layer._observed_contact = native[i] = entry

            def capture(module, inputs, output, index=i):
                x, before = inputs
                entry = native.get(index)
                joint = entry.pop('result', None) if entry is not None else None
                if joint is not None:
                    p, es, ep, correction = joint
                    contact.sensitivity_s[:, index].copy_(es)
                    contact.sensitivity_p[:, index].copy_(ep)
                    contact.observations[index].add_(x.shape[1])
                    entry['used'] = True
                    zero = p.new_zeros(())
                    captured[index] = (p, zero, correction, zero)
                    return
                impedance = adaptive.impedance[index, ..., 0, 0] if contact is not None else None
                s, p, correction = observed_momentum(module, x.detach(), before.detach(),
                    self._momentum_current[index], contact=contact, layer_index=index,
                    impedance=impedance)
                actual = matrix_view(module, output[1].detach())
                error = (s-actual).abs().max()
                scale = actual.abs().max()
                captured[index] = (p, error, correction, scale)
            handles.append(layer.register_forward_hook(capture))
        try:
            result = super().objective(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
            for index in native:
                del layers[index]._observed_contact
        if result[3].get('hnet_core_empty'):
            for i, item in enumerate(captured):
                if item is None:
                    momentum = self._momentum_current[i]
                    zero = momentum.new_zeros(())
                    captured[i] = (momentum, zero, zero, zero)
        if any(item is None for item in captured):
            raise RuntimeError('S/P event capture missed a layer')
        # One host transfer per window, rather than 3 synchronizations per layer.
        summary=torch.stack([torch.stack((x[1],x[2],x[3])) for x in captured]).detach().cpu().tolist()
        for index,(error,correction,scale) in enumerate(summary):
            if error>2e-5+2e-4*scale:
                raise RuntimeError(f'S/P observed replay disagrees at layer {index}: {error}')
            captured[index]=(captured[index][0],error,correction)
        self._momentum_captured = captured
        result[3]['bfss_shared_observation_layers'] = sum(bool(entry.get('used')) for entry in native.values())
        return result


class MomentumEngine(InternalRolloutEngine):
    def _advance(self, loss, features, diagnostics, next_state, actor=None, advantage=0.):
        captured = self.model._momentum_captured
        adaptive = getattr(self.model.body.base, '_adaptive_quiet', None)
        active_trace = adaptive is not None and int(adaptive.trace_steps) > 0
        result = super()._advance(loss, features, diagnostics, next_state, actor, advantage)
        if active_trace:
            adaptive.consume()
        self.bfss_momenta = [item[0].detach() for item in captured]
        self.model._momentum_current = self.bfss_momenta
        self._bfss_event_errors.extend(item[1] for item in captured)
        self._bfss_corrections.extend(item[2] for item in captured)
        self.model._momentum_captured = None
        return result

    def _prepare_bfss_step(self):
        self._bfss_event_errors = []
        self._bfss_corrections = []
        # The control suppresses quiet motion only; it still follows the real
        # S/P event writes so a later decision never resumes with stale P.
        self.model._momentum_active = True
        self.model._momentum_current = self.bfss_momenta
        before = self.recurrent
        if self.bfss_enabled:
            self.recurrent, self.bfss_momenta = quiet_packed(
                self.model.body.base, self.recurrent, self.bfss_momenta,
                dt=self.bfss_dt, frequency=self.bfss_frequency,
                coupling=self.bfss_coupling, steps=self.bfss_steps)
            self.model._momentum_current = self.bfss_momenta
        return float((self.recurrent-before).norm())

    def step(self, directions, age_ablate=False):
        distance = self._prepare_bfss_step()
        result = super().step(directions, age_ablate)
        return self.finish_bfss(result, distance)

    def finish_bfss(self, result, distance):
        result['bfss_dynamics'] = dict(enabled=self.bfss_enabled,
            internal_steps=self.bfss_steps if self.bfss_enabled else 0,
            state_change=distance, momentum_norms=[float(p.norm()) for p in self.bfss_momenta],
            event_replay_max_error=max(self._bfss_event_errors, default=0.),
            event_correction_norms=self._bfss_corrections)
        return result


def configure_momentum(engine, *, enabled=True, dt=.01, frequency=.8, coupling=.01, steps=1):
    """Migrate an existing decision-boundary individual without resetting S."""
    if type(engine) not in (InternalRolloutEngine, MomentumEngine):
        raise TypeError('S/P migration requires the existing internal rollout individual')
    if type(engine.model) not in (InternalRolloutBody, MomentumBody):
        raise TypeError('unsupported body')
    if dt < 0 or frequency <= 0 or coupling < 0 or type(steps) is not int or steps < 0:
        raise ValueError('invalid dynamics configuration')
    if not hasattr(engine, 'bfss_momenta'):
        base = engine.model.body.base
        engine.bfss_momenta = [torch.zeros_like(matrix_view(layer, engine.recurrent[i]))
                               for i, layer in enumerate(base.layers)]
    engine.__class__ = MomentumEngine
    engine.model.__class__ = MomentumBody
    engine.bfss_enabled = bool(enabled)
    engine.bfss_dt, engine.bfss_frequency = float(dt), float(frequency)
    engine.bfss_coupling, engine.bfss_steps = float(coupling), steps
    engine.bfss_schema = 1
    engine.model._momentum_active = False
    engine.model._momentum_current = engine.bfss_momenta
    return engine
