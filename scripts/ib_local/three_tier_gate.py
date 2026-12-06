"""Three-tier epistemic cost gate and write-side Metal-Water diagnostics (schema=15).

Implements the cheap O(1) pre-recall gate verified in
`lean/CGBAxioms/reviews/LawConsolidation.lean` (`section ThreeTierDistillation`):
  - Tier 0 (`direct_slow`): high slow margin / low residual / no local veto -> skip
    redundant memory rollout and external inquiry.
  - Tier 1 (`memory_recall`): fast causal store resolves the decision margin
    (`vop <= c_ask`) -> use cognitive offloading, skip external inquiry.
  - Tier 2 (`external_probe`): unresolved fork, cold start, or localized
    counterexample veto -> issue active external probe.

Also provides a zero-mutation read-only observer for write-side optimizer
friction (`BudgetedAdamW` coherence gate, gradient-displacement cosine, and
occupied-memory Gram drift) so optimizer upgrades are triggered by evidence.
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
from scripts.ib_local.revision_rules import Revision, revision_of


def _register_derived() -> None:
    try:
        from scripts.ib_local import run_navigation_residual_wood as legacy
        legacy._DERIVED.update({
            '_three_tier_sketch',
            '_last_write_side_diagnostics',
            '_pending_shared_response_write',
            'three_tier_gate_last',
        })
    except Exception:
        pass


_register_derived()


DEFAULT_C_GATE = 1e-4
DEFAULT_C_MEM = 2e-3
DEFAULT_C_ASK = 1e-2
DEFAULT_VETO_SIGMA = 0.25


def gaussian_linear_loss(z: float) -> float:
    """Exact Gaussian linear loss L(z) = phi(z) - z * Phi(-z) = E[max(0, Z - z)]."""
    if not math.isfinite(z):
        return 0.0
    if z <= -8.0:
        return -z
    if z >= 10.0:
        return 0.0
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * math.erfc(z / math.sqrt(2.0))
    return max(0.0, phi - z * tail)


def value_of_recall(delta_v: float, sigma: float) -> float:
    """Upper bound on expected decision value gained from recalling Water."""
    if not (math.isfinite(delta_v) and math.isfinite(sigma)) or sigma <= 0.0:
        return 0.0
    dv = max(0.0, float(delta_v))
    return float(sigma) * gaussian_linear_loss(dv / float(sigma))


class WaterSubspaceSketch:
    """Lightweight RAM epistemic sketch derived lazily from Water/RelationBank.

    Holds zero neural parameters and zero checkpoint tensors; tracks per-relation
    slow-vs-posterior residual EMA and localized counterexample veto spikes.
    """

    def __init__(self, *, c_gate: float = DEFAULT_C_GATE, c_mem: float = DEFAULT_C_MEM,
                 c_ask: float = DEFAULT_C_ASK, veto_sigma: float = DEFAULT_VETO_SIGMA):
        self.c_gate = float(c_gate)
        self.c_mem = float(c_mem)
        self.c_ask = float(c_ask)
        self.veto_sigma = float(veto_sigma)
        self.residual_ema: dict[int, float] = {}
        self.vetoed_relations: dict[int, float] = {}
        self.counts: dict[str, int] = dict(direct_slow=0, memory_recall=0, external_probe=0)
        self.veto_reopens: int = 0
        self.last_decision: dict[str, Any] | None = None

    def observe_residual(self, relation_id: int | None, residual_rms: float, *,
                         alpha: float = 0.35, clear_veto: bool = False) -> None:
        if relation_id is None or relation_id < 0 or not math.isfinite(residual_rms):
            return
        rid = int(relation_id)
        val = max(0.0, float(residual_rms))
        old = self.residual_ema.get(rid)
        self.residual_ema[rid] = val if old is None else (1.0 - alpha) * old + alpha * val
        if clear_veto and rid in self.vetoed_relations:
            del self.vetoed_relations[rid]

    def mark_veto(self, relation_id: int | None, *, spike: float | None = None) -> None:
        if relation_id is None or relation_id < 0:
            return
        rid = int(relation_id)
        s = self.veto_sigma if spike is None else max(self.veto_sigma, float(spike))
        self.vetoed_relations[rid] = max(self.vetoed_relations.get(rid, 0.0), s)

    def sigma_for(self, relation_id: int | None, fallback_sigma: float) -> tuple[float, bool]:
        rid = -1 if relation_id is None else int(relation_id)
        base_sig = self.residual_ema.get(rid, max(0.0, float(fallback_sigma)))
        veto_sig = self.vetoed_relations.get(rid, 0.0)
        if veto_sig > 0.0:
            return max(base_sig, veto_sig), True
        return base_sig, False


def sketch_of(engine) -> WaterSubspaceSketch:
    sk = getattr(engine, '_three_tier_sketch', None)
    if not isinstance(sk, WaterSubspaceSketch):
        sk = WaterSubspaceSketch()
        engine._three_tier_sketch = sk
    return sk


def record_local_veto(engine, relation_id: int | None, *, odds: float | None = None) -> None:
    if engine is None or revision_of(engine) < Revision.THREE_TIER:
        return
    spike = None if odds is None else max(DEFAULT_VETO_SIGMA, min(1.0, abs(float(odds)) * 0.1))
    sketch_of(engine).mark_veto(relation_id, spike=spike)


def record_distillation_residual(engine, relation_id: int | None, residual_rms: float, *,
                                 verified: bool = False) -> None:
    if engine is None or revision_of(engine) < Revision.THREE_TIER:
        return
    sketch_of(engine).observe_residual(relation_id, residual_rms, clear_veto=verified)


def _slow_margin(values: torch.Tensor | list[float] | None) -> float:
    if values is None:
        return 0.0
    if torch.is_tensor(values):
        flat = values.detach().reshape(-1)
        if flat.numel() < 2 or not bool(torch.isfinite(flat).all()):
            return 0.0
        top2 = torch.topk(flat, 2).values
        return max(0.0, float((top2[0] - top2[1]).item()))
    arr = [float(v) for v in values if math.isfinite(float(v))]
    if len(arr) < 2:
        return 0.0
    arr.sort(reverse=True)
    return max(0.0, arr[0] - arr[1])


@torch.no_grad()
def decide_tier(
    engine,
    state,
    slow_values: torch.Tensor | list[float] | None,
    *,
    residual_rms: float | None = None,
    support_count: int | None = None,
    vop_estimate: float | None = None,
    c_mem: float | None = None,
    c_ask: float | None = None,
    record_stats: bool = True,
) -> dict[str, Any]:
    """Evaluate the cheap O(1) three-tier epistemic cost gate."""
    t0 = time.perf_counter()
    sk = sketch_of(engine)
    cm = sk.c_mem if c_mem is None else float(c_mem)
    ca = sk.c_ask if c_ask is None else float(c_ask)
    rid = getattr(state, 'identity', None)
    if support_count is None:
        direct_n = len(getattr(state, 'constraints', ()) or ())
        inh_n = len(getattr(state, 'inherited', ()) or ())
        if direct_n == 0 and inh_n == 0 and hasattr(state, 'valid') and torch.is_tensor(state.valid):
            direct_n = int(state.valid.sum().item())
        support_count = direct_n + inh_n
    support_count = int(support_count)

    # Check localized inheritance negative-odds veto in addition to sketch veto.
    inh = getattr(state, 'inheritance', None)
    inh_veto = bool(inh is not None and len(inh) >= 2 and float(inh[1]) < 0.0)
    fallback_sig = (float(residual_rms) if residual_rms is not None and math.isfinite(residual_rms)
                    else (0.15 if support_count == 0 else 0.08 / math.sqrt(1.0 + support_count)))
    sigma_eff, sketch_veto = sk.sigma_for(rid, fallback_sig)
    if residual_rms is not None and math.isfinite(residual_rms):
        sigma_eff = max(float(residual_rms), sk.vetoed_relations.get(-1 if rid is None else int(rid), 0.0))
    veto_active = bool(sketch_veto or inh_veto)
    if inh_veto:
        sigma_eff = max(sigma_eff, sk.veto_sigma)

    delta_v = _slow_margin(slow_values)
    vor = value_of_recall(delta_v, sigma_eff)
    vop = (float(vop_estimate) if vop_estimate is not None and math.isfinite(vop_estimate)
           else (vor if support_count == 0 else vor / math.sqrt(1.0 + support_count)))

    from scripts.ib_local.lifecore_open_world import (
        OpenInterfaceSchema,
        OpenPortSpec,
        compare_open_candidates,
    )

    iface = getattr(engine, '_r4_interface', None)
    if not isinstance(iface, OpenInterfaceSchema):
        iface = OpenInterfaceSchema(
            ports={
                'body:slow_weights': OpenPortSpec(
                    port_id='body:slow_weights', label='Slow Weights',
                    kind='body_realization', presence='present',
                    capabilities=('direct_slow', 'predict'), read_only=True, boundary_side='body',
                ),
                'body:memory_recall': OpenPortSpec(
                    port_id='body:memory_recall', label='Causal Recall',
                    kind='body_realization', presence='present',
                    capabilities=('memory_recall', 'recall'), read_only=True, boundary_side='body',
                ),
                'world:external': OpenPortSpec(
                    port_id='world:external', label='External World',
                    kind='world_participant', presence='present',
                    capabilities=('external_probe', 'probe', 'contact'), read_only=False, boundary_side='external',
                ),
            }
        )
    else:
        for req_spec in (
            OpenPortSpec(port_id='body:slow_weights', label='Slow Weights', kind='body_realization',
                         capabilities=('direct_slow', 'predict'), read_only=True, boundary_side='body'),
            OpenPortSpec(port_id='body:memory_recall', label='Causal Recall', kind='body_realization',
                         capabilities=('memory_recall', 'recall'), read_only=True, boundary_side='body'),
            OpenPortSpec(port_id='world:external', label='External World', kind='world_participant',
                         capabilities=('external_probe', 'probe', 'contact'), read_only=False, boundary_side='external'),
        ):
            if iface.port(req_spec.port_id) is None:
                iface = iface.with_port(req_spec)

    if veto_active:
        probe_gain = max(vop, ca + sigma_eff)
        probe_cost = ca
    elif support_count > 0:
        probe_gain = max(0.0, vor - cm) + vop
        probe_cost = ca
    else:
        probe_gain = vop if (vop > ca or vor <= cm) else (ca + (vor - cm))
        probe_cost = ca

    candidates = [
        {
            'tier': 'direct_slow',
            'port_id': 'body:slow_weights',
            'op': 'direct_slow',
            'skip_memory': True,
            'skip_external_probe': True,
            'feasible': True,
            'value_gain': 0.0,
            'cost': 0.0,
            'veto_penalty': (max(vor, vop, ca) + sigma_eff) if veto_active else 0.0,
            'tie_order': 0,
        },
        {
            'tier': 'memory_recall',
            'port_id': 'body:memory_recall',
            'op': 'memory_recall',
            'skip_memory': False,
            'skip_external_probe': True,
            'feasible': bool(support_count > 0 and not veto_active),
            'value_gain': vor,
            'cost': cm,
            'veto_penalty': 0.0,
            'tie_order': 1,
        },
        {
            'tier': 'external_probe',
            'port_id': 'world:external',
            'op': 'external_probe',
            'skip_memory': False,
            'skip_external_probe': False,
            'feasible': True,
            'value_gain': probe_gain,
            'cost': probe_cost,
            'veto_penalty': 0.0,
            'tie_order': 2,
        },
    ]

    proto = getattr(engine, '_r4_protocol', None)
    best, ranked = compare_open_candidates(
        candidates,
        iface,
        protocol=proto,
        authorized_ports=getattr(engine, '_r4_authorized_ports', None),
        exploration_weight=float(getattr(engine, '_r4_explore_weight', 0.0)),
    )
    if best is None:
        tier = 'direct_slow'
        skip_memory = True
        skip_external_probe = True
        chosen_action = 'membrane_blocked_defer'
    else:
        tier = str(best['tier'])
        skip_memory = bool(best['skip_memory'])
        skip_external_probe = bool(best['skip_external_probe'])
        chosen_action = f"{best['port_id']}:{best['op']}"

    if record_stats:
        sk.counts[tier] = sk.counts.get(tier, 0) + 1
        if veto_active and value_of_recall(delta_v, fallback_sig) <= cm:
            sk.veto_reopens += 1

    gate_ms = (time.perf_counter() - t0) * 1000.0
    decision = dict(
        tier=tier,
        skip_memory=skip_memory,
        skip_external_probe=skip_external_probe,
        chosen_action=chosen_action,
        candidate_count=len(ranked),
        delta_v_slow=round(delta_v, 6),
        sigma_eff=round(sigma_eff, 6),
        vor=round(vor, 6),
        vop=round(vop, 6),
        veto_active=veto_active,
        support_count=support_count,
        relation_id=(None if rid is None else int(rid)),
        c_gate=sk.c_gate,
        c_mem=cm,
        c_ask=ca,
        gate_ms=round(gate_ms, 4),
    )
    if record_stats:
        sk.last_decision = decision
    return decision


@torch.no_grad()
def snapshot_write_diagnostics(engine) -> dict[str, Any] | None:
    """Capture pre-step parameter and gradient snapshots (read-only, zero mutation)."""
    if revision_of(engine) < Revision.THREE_TIER:
        return None
    model = engine.model
    enc = getattr(model, 'encoder', None)
    enc_w = getattr(enc, 'weight', None)
    watched: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if (name == 'encoder.weight'
                or name.startswith('long_predictor.')
                or name.startswith('mother_from_boundary.')
                or name.startswith('relation_basis.')):
            watched[name] = (p.detach().clone(), p.grad.detach().clone())
    if not watched:
        return None
    enc_gnorm = (float(enc_w.grad.detach().float().norm().item())
                 if enc_w is not None and enc_w.grad is not None else 0.0)
    pred_sq = sum(float(g.float().square().sum().item())
                  for k, (_, g) in watched.items() if k != 'encoder.weight')
    return dict(
        watched=watched,
        encoder_grad_norm=enc_gnorm,
        predictor_grad_norm=math.sqrt(pred_sq),
    )


@torch.no_grad()
def finish_write_diagnostics(engine, snap: dict[str, Any] | None,
                             revision_learning: dict[str, Any] | None = None, *,
                             raw_encoder_delta=None, response_write=None) -> dict[str, Any] | None:
    """Measure committed displacement after encoder protection and response refinement."""
    if snap is None or revision_of(engine) < Revision.THREE_TIER:
        return None
    model = engine.model
    opt = getattr(engine, 'optimizer', None)
    watched = snap['watched']
    neg_g_dot_d = 0.0
    g_sq = 0.0
    d_sq = 0.0
    enc_delta = None
    gate_means = []
    held_fracs = []
    for name, p in model.named_parameters():
        if name not in watched:
            continue
        w0, g0 = watched[name]
        delta = (p.detach() - w0).float()
        gf = g0.float()
        neg_g_dot_d += float(((-gf) * delta).sum().item())
        g_sq += float(gf.square().sum().item())
        d_sq += float(delta.square().sum().item())
        if name == 'encoder.weight':
            enc_delta = delta
        if opt is not None and p in opt.state:
            st = opt.state[p]
            gt = st.get('cpd_gate', st.get('budget_gate'))
            if torch.is_tensor(gt):
                gate_means.append(float(gt.float().mean().item()))
                held_fracs.append(float((gt == 0).float().mean().item()))

    g_norm = math.sqrt(g_sq)
    d_norm = math.sqrt(d_sq)
    cos = (neg_g_dot_d / (g_norm * d_norm)) if (g_norm > 1e-12 and d_norm > 1e-12) else 0.0
    mean_gate = (sum(gate_means) / len(gate_means)) if gate_means else None
    mean_held = (sum(held_fracs) / len(held_fracs)) if held_fracs else None

    gram_drift = raw_gram_drift = None
    if enc_delta is not None and hasattr(model, 'memory'):
        try:
            from scripts.ib_local.encoder_subspace_metric import memory_gram_matrix
            c_bar, count = memory_gram_matrix(model.memory)
            if c_bar is not None and count > 0 and c_bar.shape[0] == enc_delta.shape[1]:
                ed = enc_delta.to(c_bar.device, dtype=c_bar.dtype)
                gram_drift = float((ed @ c_bar * ed).sum().item())
                if raw_encoder_delta is not None:
                    raw = raw_encoder_delta.to(c_bar.device, dtype=c_bar.dtype)
                    raw_gram_drift = float((raw @ c_bar * raw).sum().item())
        except Exception:
            gram_drift = None

    distilled = int((revision_learning or {}).get('distilled_to_slow_weights', 0) or 0)
    gate_suppressed = bool(distilled > 0 and mean_gate is not None and mean_gate < 0.25)
    direction_fought = bool(distilled > 0 and d_norm > 1e-12 and cos < 0.1)
    memory_drifted = bool(distilled > 0 and gram_drift is not None and gram_drift > 1e-4)

    diag = dict(
        encoder_grad_norm=round(float(snap['encoder_grad_norm']), 6),
        predictor_grad_norm=round(float(snap['predictor_grad_norm']), 6),
        step_displacement_norm=round(d_norm, 6),
        grad_step_cosine=round(cos, 6),
        budget_gate_mean=(None if mean_gate is None else round(mean_gate, 6)),
        budget_gate_held_frac=(None if mean_held is None else round(mean_held, 6)),
        encoder_gram_drift=(None if gram_drift is None else round(gram_drift, 8)),
        raw_encoder_gram_drift=(None if raw_gram_drift is None else round(raw_gram_drift, 8)),
        distilled_to_slow_weights=distilled,
        write_friction_flags=dict(
            gate_suppressed=gate_suppressed,
            direction_fought=direction_fought,
            memory_drifted=memory_drifted,
            optimizer_upgrade_triggered=bool(gate_suppressed or direction_fought or memory_drifted),
        ),
    )
    if response_write is not None:
        diag['response_write'] = response_write
    engine._last_write_side_diagnostics = diag
    return diag


class WriteObservation:
    """Measure one optimizer proposal and finish the shared write after protection."""

    def __init__(self, engine, revision_learning):
        self.engine = engine
        self.revision_learning = revision_learning
        self.batch = vars(engine).pop('_pending_shared_response_write', None)
        self.snapshot = None
        self.raw_encoder_delta = None

    def step(self, optimizer_step, *args, before=None, **kwargs):
        self.snapshot = snapshot_write_diagnostics(self.engine)
        if before is not None:
            before()
        result = optimizer_step(*args, **kwargs)
        self.raw_encoder_delta = None
        if self.snapshot is not None and 'encoder.weight' in self.snapshot['watched']:
            before, _ = self.snapshot['watched']['encoder.weight']
            self.raw_encoder_delta = self.engine.model.encoder.weight.detach() - before
        return result

    def finish(self):
        engine, batch, snap = self.engine, self.batch, self.snapshot
        response_write = None
        if (self.batch is not None and snap is not None and self.revision_learning is not None and
                'mother_from_boundary.weight' in snap['watched']):
            from scripts.ib_local.shared_response_write import apply
            response_write = apply(engine, batch, snap['watched']['mother_from_boundary.weight'][0])
            if batch.delayed is not None:
                scope, earlier_event, later_event = batch.delayed
                delayed_applied = response_write['choice_sensitive_applied']
                if not delayed_applied and batch.fallback is not None:
                    response_write = apply(engine, batch.fallback,
                                           snap['watched']['mother_from_boundary.weight'][0])
                response_write['earlier_event'] = earlier_event
                response_write['later_event'] = later_event
                response_write['cross_event_applied'] = delayed_applied
                if delayed_applied:
                    carry = engine._slow_choice_carry
                    if carry.get(scope, {}).get('event') == earlier_event:
                        del carry[scope]
        engine._last_write_side_diagnostics = finish_write_diagnostics(
            engine, snap, self.revision_learning, raw_encoder_delta=self.raw_encoder_delta,
            response_write=response_write)
