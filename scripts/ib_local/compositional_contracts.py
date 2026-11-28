"""Typed compositional contracts for MengLi's probabilistic program core.

Enforces strict separation among the four distinct statistical quantities:
  1. `mdl_delta_total`: structural admission and compression value.
  2. `predictive_log_score`: prequential log predictive density `log p_F(y_t | x_t, H_<t)`
     evaluated on a common arrived event set, target port, and coordinate version
     (signed; negative values are preserved, never clamped at 0).
  3. `counterfactual_gain`: marginal utility delta relative to `without_template`
     or `parent_template`, governing probation, promotion, retirement, and credit.
  4. `proposal_logit`: search/exploration allocation using hit rate, cost, and credit.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import torch


VALID_SCORE_KINDS = frozenset({
    'mdl_delta_total',
    'predictive_log_score',
    'counterfactual_gain',
    'proposal_logit',
    'mixture_weight',
})

VALID_REDUCTIONS = frozenset({
    'sum',
    'mean_per_dim',
    'per_event_mean_per_dim',
    'scalar',
})


@dataclass(frozen=True)
class ScoreQuantity:
    """Self-describing scalar score preventing silent cross-unit, cross-target, or cross-event mixing."""
    value: float
    kind: str
    reduction: str
    target_signature: str
    reference_measure: str
    reference_model: str
    evidence_set: tuple[str, ...] = ()
    effective_count: float = 0.0
    coordinate_version: str = ''
    measured_status: str = 'measured'

    def __post_init__(self) -> None:
        if self.kind not in VALID_SCORE_KINDS:
            raise ValueError(f'unknown score kind: {self.kind!r}')
        if self.reduction not in VALID_REDUCTIONS:
            raise ValueError(f'unknown score reduction: {self.reduction!r}')
        if not math.isfinite(float(self.value)):
            raise ValueError(f'non-finite score value: {self.value!r}')

    def to_record(self) -> dict[str, Any]:
        return dict(
            value=float(self.value),
            kind=str(self.kind),
            reduction=str(self.reduction),
            target_signature=str(self.target_signature),
            reference_measure=str(self.reference_measure),
            reference_model=str(self.reference_model),
            evidence_set=list(self.evidence_set),
            effective_count=float(self.effective_count),
            coordinate_version=str(self.coordinate_version),
            measured_status=str(self.measured_status),
        )


def assert_compatible_scores(
    a: ScoreQuantity,
    b: ScoreQuantity,
    *,
    require_same_reference: bool = True,
    require_same_events: bool = False,
) -> None:
    """Reject comparing or combining scores with incompatible kinds, reductions, targets, coordinates, or events."""
    if a.kind != b.kind:
        raise ValueError(f'incompatible score kinds: {a.kind!r} vs {b.kind!r}')
    if a.reduction != b.reduction:
        raise ValueError(f'incompatible score reductions: {a.reduction!r} vs {b.reduction!r}')
    if a.target_signature != b.target_signature:
        raise ValueError(f'incompatible score target_signature: {a.target_signature!r} vs {b.target_signature!r}')
    if a.coordinate_version and b.coordinate_version and a.coordinate_version != b.coordinate_version:
        raise ValueError(f'incompatible coordinate_version: {a.coordinate_version!r} vs {b.coordinate_version!r}')
    if require_same_reference and a.reference_model != b.reference_model:
        raise ValueError(f'incompatible reference_model: {a.reference_model!r} vs {b.reference_model!r}')
    if require_same_events and tuple(sorted(a.evidence_set)) != tuple(sorted(b.evidence_set)):
        raise ValueError(
            f'incompatible evidence_set for common-event predictive combination: '
            f'{len(a.evidence_set)} vs {len(b.evidence_set)} events'
        )


def prequential_combination_log_weights(
    scores: tuple[ScoreQuantity, ...] | list[ScoreQuantity],
    *,
    temperature: float = 1.0,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute normalized log-weights from verified common-event prequential predictive log-scores.

    Enforces `assert_compatible_scores(..., require_same_events=True)` at the
    actual combination boundary and preserves signed negative log-densities
    (never clamps at 0).
    """
    q_list = tuple(scores)
    if not q_list:
        return torch.empty(0, dtype=dtype, device=device)
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f'positive finite temperature required, got {temperature!r}')
    ref = q_list[0]
    if ref.kind != 'predictive_log_score':
        raise ValueError(f'predictive combination requires kind="predictive_log_score", got {ref.kind!r}')
    for q in q_list[1:]:
        assert_compatible_scores(ref, q, require_same_reference=True, require_same_events=True)
    # Preserve full signed differences among negative log-scores (no max(0, ...) clamp!).
    vals = torch.tensor([float(q.value) / temp for q in q_list], dtype=dtype, device=device)
    return vals.log_softmax(0)


@dataclass(frozen=True)
class TrialEvaluationRequest:
    """Explicit request to evaluate a probation structure without perturbing formal predictions."""
    template_id: str
    version: int
    parent_template_id: str | None = None
    lifecycle_status: str = 'probation'
    reason: str = 'probation_trial_slot'

    def to_record(self) -> dict[str, Any]:
        return dict(
            template_id=str(self.template_id),
            version=int(self.version),
            parent_template_id=(None if self.parent_template_id is None else str(self.parent_template_id)),
            lifecycle_status=str(self.lifecycle_status),
            reason=str(self.reason),
        )


@dataclass(frozen=True)
class BeliefSnapshotRef:
    """Immutable identity of a template's belief state at a specific version, evidence set, and mapping."""
    template_id: str
    template_version: int
    evidence_eids: tuple[int, ...]
    evidence_digest: str
    mapping_version: str
    structure_signature: str
    feature_mask: str | None = None

    @property
    def snapshot_key(self) -> str:
        payload = json.dumps(
            dict(
                template_id=str(self.template_id),
                template_version=int(self.template_version),
                evidence_digest=str(self.evidence_digest),
                mapping_version=str(self.mapping_version),
                structure_signature=str(self.structure_signature),
                feature_mask=(None if self.feature_mask is None else str(self.feature_mask)),
            ),
            sort_keys=True,
            separators=(',', ':'),
        )
        return f'snap:{hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]}'


def evidence_digest_for_eids(eids: tuple[int, ...] | list[int], weights: dict[int, float] | None = None) -> str:
    """Deterministic digest over canonical sorted `(eid, weight)` pairs."""
    canon = []
    for raw in sorted(set(int(e) for e in eids if int(e) > 0)):
        w = 1.0 if weights is None else float(weights.get(raw, 1.0))
        canon.append([raw, round(w, 10)])
    raw_bytes = json.dumps(canon, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw_bytes).hexdigest()[:16]


def extract_template_eids(template) -> tuple[int, ...]:
    """Extract canonical deduplicated positive episode IDs referenced by a template."""
    out: list[int] = []
    seen: set[int] = set()
    for ref in getattr(template, 'evidence_refs', ()) or ():
        if isinstance(ref, str) and ref.startswith('episode:'):
            try:
                eid = int(ref.split(':', 1)[1])
            except ValueError:
                continue
            if eid > 0 and eid not in seen:
                seen.add(eid)
                out.append(eid)
    return tuple(out)


def belief_snapshot_ref_for_template(
    template,
    *,
    mapping_ver: str,
    structure_sig: str,
    feature_mask: str | None,
    evidence_eids: tuple[int, ...] | list[int] | None = None,
    weights: dict[int, float] | None = None,
) -> BeliefSnapshotRef:
    eids = tuple(int(e) for e in (extract_template_eids(template) if evidence_eids is None else evidence_eids) if int(e) > 0)
    digest = evidence_digest_for_eids(eids, weights=weights)
    return BeliefSnapshotRef(
        template_id=str(getattr(template, 'template_id', '')),
        template_version=int(getattr(template, 'version', 1) or 1),
        evidence_eids=eids,
        evidence_digest=digest,
        mapping_version=str(mapping_ver or ''),
        structure_signature=str(structure_sig or ''),
        feature_mask=(None if feature_mask is None else str(feature_mask)),
    )


def template_mdl_score(template, *, coord_ver: str = '') -> ScoreQuantity:
    """Total description-length saving score strictly for structural admission and retention."""
    meta = getattr(template, 'metadata', None) or {}
    is_composed = bool(meta.get('composed_from'))
    if 'mdl_delta_total' in meta and meta['mdl_delta_total'] is not None:
        val = float(meta['mdl_delta_total'])
        status = 'measured'
    elif not is_composed:
        val = float(getattr(template, 'dl_gain_nats', 0.0) or 0.0)
        status = 'measured'
    else:
        val = 0.0
        status = 'not_applicable'
    refs = tuple(str(r) for r in (getattr(template, 'evidence_refs', ()) or ()))
    return ScoreQuantity(
        value=val,
        kind='mdl_delta_total',
        reduction='sum',
        target_signature='joint_member_evidence:mother',
        reference_measure='nats_total',
        reference_model='independent_local_fits',
        evidence_set=refs,
        effective_count=float(len(refs)),
        coordinate_version=str(coord_ver),
        measured_status=status,
    )


def template_counterfactual_score(template, *, coord_ver: str = '') -> ScoreQuantity:
    """Counterfactual marginal utility gain relative to `without_template` or `parent_template`.

    Strictly governs probation promotion, retirement, and realized utility credit —
    never substituted for absolute prequential predictive density `log p_F(y)`.
    """
    meta = getattr(template, 'metadata', None) or {}
    is_composed = bool(meta.get('composed_from'))
    if 'counterfactual_gain' in meta and meta['counterfactual_gain'] is not None:
        val = float(meta['counterfactual_gain'])
        status = 'measured'
    elif is_composed and str(meta.get('lifecycle_status', 'active')) != 'probation':
        val = float(getattr(template, 'dl_gain_nats', 0.0) or 0.0)
        status = 'measured'
    else:
        val = 0.0
        status = 'unmeasured'
    refs = tuple(str(r) for r in (getattr(template, 'evidence_refs', ()) or ()))
    return ScoreQuantity(
        value=val,
        kind='counterfactual_gain',
        reduction='per_event_mean_per_dim',
        target_signature=('composed_vs_parent:mother+decision' if is_composed else 'atomic_vs_without:mother'),
        reference_measure='nats_per_dim_per_event',
        reference_model=('parent_template' if is_composed else 'without_template_base_state'),
        evidence_set=refs,
        effective_count=float(meta.get('probation_uses', getattr(template, 'amortized_uses', 0)) or 0),
        coordinate_version=str(coord_ver),
        measured_status=status,
    )


def uniform_predictive_score(
    *,
    target_port: str = 'mother',
    coord_ver: str = '',
) -> ScoreQuantity:
    """Neutral uninformative predictive score when competing candidates share no arrived events yet."""
    return ScoreQuantity(
        value=0.0,
        kind='predictive_log_score',
        reduction='per_event_mean_per_dim',
        target_signature=f'prequential:{target_port}',
        reference_measure='nats_per_dim_per_event',
        reference_model='uniform_uninformative_prior',
        evidence_set=(),
        effective_count=0.0,
        coordinate_version=str(coord_ver),
        measured_status='unmeasured_uniform_prior',
    )


def template_proposal_bonus(
    template,
    *,
    cf_gain: float | None = None,
    coord_ver: str = '',
) -> ScoreQuantity:
    """Bounded search/exploration bonus driven strictly by realized counterfactual utility (never raw MDL sum)."""
    if cf_gain is not None and math.isfinite(float(cf_gain)):
        base_cf = float(cf_gain)
        status = 'measured'
    else:
        cq = template_counterfactual_score(template, coord_ver=coord_ver)
        base_cf = float(cq.value) if cq.measured_status == 'measured' else 0.0
        status = cq.measured_status
    # Preserve signed contrast cleanly within bounded exploration step [-0.5, +1.0].
    bounded = 0.25 * max(-2.0, min(4.0, base_cf))
    return ScoreQuantity(
        value=bounded,
        kind='proposal_logit',
        reduction='scalar',
        target_signature='search_proposal_allocation',
        reference_measure='logit_units',
        reference_model='realized_counterfactual_utility',
        evidence_set=(),
        effective_count=float(getattr(template, 'amortized_uses', 0) or 0),
        coordinate_version=str(coord_ver),
        measured_status=status,
    )


# ---------------------------------------------------------------------------
# Formal Lean-backed generative-learning contract receipts (2026-11-28)
# Corresponds to:
#   - lean/CGBAxioms/reviews/GenerativeLearningSpectral.lean
#   - lean/CGBAxioms/reviews/GenerativeLearningStatistics.lean
#   - lean/CGBAxioms/reviews/GenerativeLearningResource.lean
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionalReference:
    """Frozen pre-outcome functional identity shared by all spectral, statistical, and resource receipts."""
    target_signature: str
    target_ports: tuple[str, ...]
    target_dim: int
    target_metric: str
    participant_scope: str = 'mother'
    concern_id: str = ''
    concern_version: int = 1
    mapping_version: str = ''
    coordinate_version: str = ''
    structure_signature: str = ''
    template_id: str = ''
    template_version: int = 0
    belief_snapshot_key: str = ''
    evidence_event_ids: tuple[str, ...] = ()
    evidence_weights: tuple[tuple[str, float], ...] = ()
    evaluation_event_ids: tuple[str, ...] = ()
    exposure_unit: str = 'external_bytes'
    resource_unit: str = 'compute_ms_and_bytes'
    resource_clock_interval: tuple[int, int] = (0, 0)
    frozen_pre_outcome: bool = False

    @property
    def reference_hash(self) -> str:
        payload = json.dumps(self.to_record(), sort_keys=True, separators=(',', ':'))
        return f'fref:{hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]}'

    def to_record(self) -> dict[str, Any]:
        return dict(
            target_signature=str(self.target_signature),
            target_ports=list(self.target_ports),
            target_dim=int(self.target_dim),
            target_metric=str(self.target_metric),
            participant_scope=str(self.participant_scope),
            concern_id=str(self.concern_id),
            concern_version=int(self.concern_version),
            mapping_version=str(self.mapping_version),
            coordinate_version=str(self.coordinate_version),
            structure_signature=str(self.structure_signature),
            template_id=str(self.template_id),
            template_version=int(self.template_version),
            belief_snapshot_key=str(self.belief_snapshot_key),
            evidence_event_ids=list(self.evidence_event_ids),
            evidence_weights=[[str(k), float(v)] for k, v in self.evidence_weights],
            evaluation_event_ids=list(self.evaluation_event_ids),
            exposure_unit=str(self.exposure_unit),
            resource_unit=str(self.resource_unit),
            resource_clock_interval=[int(self.resource_clock_interval[0]), int(self.resource_clock_interval[1])],
            frozen_pre_outcome=bool(self.frozen_pre_outcome),
        )


def build_functional_reference(
    *,
    target_signature: str,
    target_ports: tuple[str, ...] | list[str] = ('mother',),
    target_dim: int = 0,
    target_metric: str = 'prequential_log_score_per_dim',
    participant_scope: str = 'mother',
    concern_id: str = '',
    concern_version: int = 1,
    mapping_version: str = '',
    coordinate_version: str = '',
    structure_signature: str = '',
    template_id: str = '',
    template_version: int = 0,
    belief_snapshot_key: str = '',
    evidence_event_ids: tuple[str, ...] | list[str] = (),
    evidence_weights: dict[str, float] | tuple[tuple[str, float], ...] | list[tuple[str, float]] = (),
    evaluation_event_ids: tuple[str, ...] | list[str] = (),
    exposure_unit: str = 'external_bytes',
    resource_unit: str = 'compute_ms_and_bytes',
    resource_clock_interval: tuple[int, int] = (0, 0),
    frozen_pre_outcome: bool = False,
) -> FunctionalReference:
    if isinstance(evidence_weights, dict):
        ew = tuple((str(k), float(v)) for k, v in sorted(evidence_weights.items()))
    else:
        ew = tuple((str(k), float(v)) for k, v in evidence_weights)
    return FunctionalReference(
        target_signature=str(target_signature),
        target_ports=tuple(str(p) for p in target_ports),
        target_dim=max(0, int(target_dim)),
        target_metric=str(target_metric),
        participant_scope=str(participant_scope or 'mother'),
        concern_id=str(concern_id or ''),
        concern_version=int(concern_version),
        mapping_version=str(mapping_version or ''),
        coordinate_version=str(coordinate_version or ''),
        structure_signature=str(structure_signature or ''),
        template_id=str(template_id or ''),
        template_version=int(template_version),
        belief_snapshot_key=str(belief_snapshot_key or ''),
        evidence_event_ids=tuple(str(e) for e in evidence_event_ids),
        evidence_weights=ew,
        evaluation_event_ids=tuple(str(e) for e in evaluation_event_ids),
        exposure_unit=str(exposure_unit),
        resource_unit=str(resource_unit),
        resource_clock_interval=(int(resource_clock_interval[0]), int(resource_clock_interval[1])),
        frozen_pre_outcome=bool(frozen_pre_outcome),
    )


@dataclass(frozen=True)
class DataEvidenceCertificate:
    """Un-ridged `S_xx` target-coverage certificate strictly separated from ridged numerical conditioning.

    Instantiates `GenerativeLearningSpectral.lean`:
      - `gram_quadratic`, `gram_posSemidef`
      - `target_coercivity_from_pullback` (`z^T B^T S_xx B z >= g z^T B^T B z`)
      - `unseen_target_direction_blocks_gap`
      - `ridge_gap_without_evidence`
      - `coercivity_trace_budget` (`N * g <= tr(S_xx)`)
    """
    feat_dim: int
    target_dim: int
    basis_rank: int
    basis_source: str
    g_data_estimate: float
    g_data_residual_margin: float
    g_data_certified_lower: float
    s_xx_trace: float
    target_pullback_trace: float
    trace_budget_upper: float
    covered_target_dim: int
    nullspace_dim: int
    has_unseen_target_direction: bool
    ridge: float
    precision_min_eig_estimate: float
    precision_max_eig_estimate: float
    precision_cond_estimate: float
    ridge_only_artifact: bool
    n_eff: float
    raw_count: int
    evidence_count: int
    coordinate_version: str = ''
    mapping_version: str = ''
    belief_snapshot_key: str = ''
    is_numerical_estimate: bool = True

    def to_record(self) -> dict[str, Any]:
        return dict(
            feat_dim=int(self.feat_dim),
            target_dim=int(self.target_dim),
            basis_rank=int(self.basis_rank),
            basis_source=str(self.basis_source),
            g_data_estimate=float(self.g_data_estimate),
            g_data_residual_margin=float(self.g_data_residual_margin),
            g_data_certified_lower=float(self.g_data_certified_lower),
            s_xx_trace=float(self.s_xx_trace),
            target_pullback_trace=float(self.target_pullback_trace),
            trace_budget_upper=float(self.trace_budget_upper),
            covered_target_dim=int(self.covered_target_dim),
            nullspace_dim=int(self.nullspace_dim),
            has_unseen_target_direction=bool(self.has_unseen_target_direction),
            ridge=float(self.ridge),
            precision_min_eig_estimate=float(self.precision_min_eig_estimate),
            precision_max_eig_estimate=float(self.precision_max_eig_estimate),
            precision_cond_estimate=float(self.precision_cond_estimate),
            ridge_only_artifact=bool(self.ridge_only_artifact),
            n_eff=float(self.n_eff),
            raw_count=int(self.raw_count),
            evidence_count=int(self.evidence_count),
            coordinate_version=str(self.coordinate_version),
            mapping_version=str(self.mapping_version),
            belief_snapshot_key=str(self.belief_snapshot_key),
            is_numerical_estimate=bool(self.is_numerical_estimate),
        )


@dataclass(frozen=True)
class ExecutedStepCertificate:
    """Actual finite-step update contraction receipt including CPD gating, ESM projection, and drift `d`.

    Instantiates `GenerativeLearningSpectral.lean`:
      - `exact_update_energy`: `||e - eta A e||^2 = ||e||^2 - 2 eta <e, A e> + eta^2 ||A e||^2`
      - `executed_step_contraction`: `q = 1 - 2 eta g + eta^2 L^2` with `0 <= q < 1` check
      - `varying_step_product_bound` via `compose_step_contraction_product`
    """
    step_id: str
    clock: int
    eta: float
    operator_source: str
    error_norm_sq_before: float
    error_norm_sq_after_actual: float
    error_norm_sq_linear_pred: float
    linear_quad_e_Ae: float
    linear_norm_sq_Ae: float
    exact_energy_identity_residual: float
    g_exec_estimate: float
    L_exec_estimate: float
    contraction_q: float
    q_strictly_contractive: bool
    perturbation_d_norm_sq: float
    actual_ratio: float
    cpd_gate_mean: float = 1.0
    esm_drift_reduction: float = 1.0
    esm_anchor_scale: float = 1.0
    coordinate_version: str = ''
    functional_reference_hash: str = ''
    certificate_kind: str = 'observed_displacement'
    operator_bound_available: bool = False
    reference_registered_pre_step: bool = False

    def to_record(self) -> dict[str, Any]:
        return dict(
            step_id=str(self.step_id),
            clock=int(self.clock),
            eta=float(self.eta),
            operator_source=str(self.operator_source),
            error_norm_sq_before=float(self.error_norm_sq_before),
            error_norm_sq_after_actual=float(self.error_norm_sq_after_actual),
            error_norm_sq_linear_pred=float(self.error_norm_sq_linear_pred),
            linear_quad_e_Ae=float(self.linear_quad_e_Ae),
            linear_norm_sq_Ae=float(self.linear_norm_sq_Ae),
            exact_energy_identity_residual=float(self.exact_energy_identity_residual),
            g_exec_estimate=float(self.g_exec_estimate),
            L_exec_estimate=float(self.L_exec_estimate),
            contraction_q=float(self.contraction_q),
            q_strictly_contractive=bool(self.q_strictly_contractive),
            perturbation_d_norm_sq=float(self.perturbation_d_norm_sq),
            actual_ratio=float(self.actual_ratio),
            cpd_gate_mean=float(self.cpd_gate_mean),
            esm_drift_reduction=float(self.esm_drift_reduction),
            esm_anchor_scale=float(self.esm_anchor_scale),
            coordinate_version=str(self.coordinate_version),
            functional_reference_hash=str(self.functional_reference_hash),
            certificate_kind=self.certificate_kind,
            operator_bound_available=self.operator_bound_available,
            reference_registered_pre_step=self.reference_registered_pre_step,
        )


def compute_executed_step_certificate(
    e_before: torch.Tensor,
    e_after: torch.Tensor,
    Ae: torch.Tensor,
    eta: float,
    *,
    step_id: str = '',
    clock: int = 0,
    operator_source: str = 'actual_cpd_esm_step',
    cpd_gate_mean: float = 1.0,
    esm_drift_reduction: float = 1.0,
    esm_anchor_scale: float = 1.0,
    coordinate_version: str = '',
    functional_reference_hash: str = '',
    executed_operator: torch.Tensor | None = None,
    reference_registered_pre_step: bool = False,
) -> ExecutedStepCertificate:
    """Compute exact finite-step energy identity and contraction factor for `e^+ = e - eta A e + d`."""
    eta_f = float(eta)
    if not math.isfinite(eta_f) or eta_f < 0.0:
        raise ValueError(f'non-negative finite eta required, got {eta!r}')
    e0 = e_before.detach().double().reshape(-1)
    e1 = e_after.detach().double().reshape(-1).to(e0.device)
    ae = Ae.detach().double().reshape(-1).to(e0.device)
    if e0.shape != e1.shape or e0.shape != ae.shape:
        raise ValueError(f'shape mismatch in executed step certificate: {e0.shape}, {e1.shape}, {ae.shape}')

    e_lin = e0 - eta_f * ae
    d_vec = e1 - e_lin
    norm_sq_0 = float((e0 * e0).sum().item())
    norm_sq_1 = float((e1 * e1).sum().item())
    norm_sq_lin = float((e_lin * e_lin).sum().item())
    quad_e_ae = float((e0 * ae).sum().item())
    norm_sq_ae = float((ae * ae).sum().item())
    rhs_exact = norm_sq_0 - 2.0 * eta_f * quad_e_ae + (eta_f * eta_f) * norm_sq_ae
    identity_res = abs(norm_sq_lin - rhs_exact)
    d_norm_sq = float((d_vec * d_vec).sum().item())

    if norm_sq_0 > 1e-18:
        g_est = quad_e_ae / norm_sq_0
        l_est = math.sqrt(max(0.0, norm_sq_ae / norm_sq_0))
        q_val = 1.0 - 2.0 * eta_f * g_est + (eta_f * eta_f) * (l_est * l_est)
        actual_ratio = norm_sq_1 / norm_sq_0
    else:
        g_est = 0.0
        l_est = 0.0
        q_val = 1.0
        actual_ratio = 1.0
    operator_available = executed_operator is not None
    if operator_available:
        from scripts.ib_local.generative_contract_runtime import operator_bound
        a = executed_operator.detach().double().to(e0.device)
        if a.shape != (e0.numel(), e0.numel()) or not torch.allclose(a @ e0, ae, rtol=1e-9, atol=1e-12):
            raise ValueError('Ae must come from the supplied executed operator in registered coordinates')
        bounds = operator_bound(a)
        g_est, l_est = bounds['g_lower'], bounds['L_upper']
        q_val = 1.0 - 2.0 * eta_f * g_est + eta_f ** 2 * l_est ** 2
    strictly_contr = bool(operator_available and reference_registered_pre_step and functional_reference_hash
                         and math.isfinite(q_val) and 0.0 <= q_val < 1.0)
    return ExecutedStepCertificate(
        step_id=str(step_id or f'step:{int(clock)}'),
        clock=int(clock),
        eta=eta_f,
        operator_source=str(operator_source),
        error_norm_sq_before=norm_sq_0,
        error_norm_sq_after_actual=norm_sq_1,
        error_norm_sq_linear_pred=norm_sq_lin,
        linear_quad_e_Ae=quad_e_ae,
        linear_norm_sq_Ae=norm_sq_ae,
        exact_energy_identity_residual=identity_res,
        g_exec_estimate=g_est,
        L_exec_estimate=l_est,
        contraction_q=q_val,
        q_strictly_contractive=strictly_contr,
        perturbation_d_norm_sq=d_norm_sq,
        actual_ratio=actual_ratio,
        cpd_gate_mean=float(cpd_gate_mean),
        esm_drift_reduction=float(esm_drift_reduction),
        esm_anchor_scale=float(esm_anchor_scale),
        coordinate_version=str(coordinate_version),
        functional_reference_hash=str(functional_reference_hash),
        certificate_kind=('registered_operator_bound' if operator_available else 'observed_displacement'),
        operator_bound_available=operator_available,
        reference_registered_pre_step=bool(reference_registered_pre_step),
    )


def compose_step_contraction_product(certs) -> dict[str, Any]:
    """Compose compatible operator bounds, carrying additive perturbations in norm.

    ||e_(k+1)|| <= sqrt(q_k) ||e_k|| + ||d_k||. Summing squared
    perturbations alone would miss cross terms and later amplification.
    """
    seq = tuple(certs or ())
    reasons = []
    if seq:
        first = seq[0]
        ref, coord = first.functional_reference_hash, first.coordinate_version
        if not ref:
            reasons.append('missing_registered_reference')
        for i, c in enumerate(seq):
            if not c.operator_bound_available or not c.reference_registered_pre_step:
                reasons.append('observed_displacement_only')
            if c.functional_reference_hash != ref or c.coordinate_version != coord:
                reasons.append('reference_or_coordinate_changed')
            if i and (c.clock < seq[i-1].clock or not math.isclose(
                    c.error_norm_sq_before, seq[i-1].error_norm_sq_after_actual,
                    rel_tol=1e-8, abs_tol=1e-12)):
                reasons.append('non_contiguous_steps')
            if not math.isfinite(c.contraction_q) or c.contraction_q < 0:
                reasons.append('invalid_operator_bound')
    else:
        reasons.append('no_steps')
    applicable = not reasons
    upper = math.sqrt(max(0., seq[0].error_norm_sq_before)) if seq else 0.
    prod_q = 1.
    for c in seq:
        prod_q *= max(0., c.contraction_q)
        upper = math.sqrt(max(0., c.contraction_q)) * upper + math.sqrt(c.perturbation_d_norm_sq)
    return dict(
        step_count=len(seq), bound_applicable=applicable,
        unavailable_reasons=sorted(set(reasons)),
        all_strictly_contractive=bool(applicable and all(c.q_strictly_contractive for c in seq)),
        product_q=prod_q if applicable else None,
        mean_q=sum(c.contraction_q for c in seq) / len(seq) if seq else None,
        max_identity_residual=max((c.exact_energy_identity_residual for c in seq), default=0.),
        total_perturbation_d_norm_sq=sum(c.perturbation_d_norm_sq for c in seq),
        energy_upper_with_perturbations=upper ** 2 if applicable else None,
        actual_cumulative_ratio=(seq[-1].error_norm_sq_after_actual / seq[0].error_norm_sq_before
                                 if seq and seq[0].error_norm_sq_before > 1e-18 else None),
    )


@dataclass(frozen=True)
class ProgramIdentificationCertificate:
    """Continuous-density multi-candidate MAP error proxy (`GenerativeLearningStatistics.lean`)."""
    candidate_ids: tuple[str, ...]
    candidate_count: int
    best_template_id: str
    target_port: str
    coordinate_version: str
    common_event_count: int
    common_event_ids: tuple[str, ...]
    prior_weights: tuple[tuple[str, float], ...]
    prior_ratio_prefactor_sum: float
    pairwise_overlap_bc: tuple[tuple[str, float], ...]
    map_error_bound_proxy: float | None
    path_model: str = 'conditional_path_density'
    independent_channels_assumed: bool = False
    measured_status: str = 'measured'
    distribution_experiment: dict | None = None
    observed_log_score_differences: tuple[tuple[str, float], ...] = ()

    def to_record(self) -> dict[str, Any]:
        return dict(
            candidate_ids=list(self.candidate_ids),
            candidate_count=int(self.candidate_count),
            best_template_id=str(self.best_template_id),
            target_port=str(self.target_port),
            coordinate_version=str(self.coordinate_version),
            common_event_count=int(self.common_event_count),
            common_event_ids=list(self.common_event_ids),
            prior_weights=[[str(k), float(v)] for k, v in self.prior_weights],
            prior_ratio_prefactor_sum=float(self.prior_ratio_prefactor_sum),
            pairwise_overlap_bc=[[str(k), float(v)] for k, v in self.pairwise_overlap_bc],
            map_error_bound_proxy=(None if self.map_error_bound_proxy is None else float(self.map_error_bound_proxy)),
            distribution_experiment=self.distribution_experiment,
            observed_log_score_differences=list(self.observed_log_score_differences),
            path_model=str(self.path_model),
            independent_channels_assumed=bool(self.independent_channels_assumed),
            measured_status=str(self.measured_status),
        )


@dataclass(frozen=True)
class CollisionBoundaryReceipt:
    """Target collision risk floor `||y_1 - y_2||^2 / 4` (`merged_targets_error_floor`)."""
    group_a_count: int
    group_b_count: int
    target_dim: int
    cos_threshold: float
    near_input_pair_count: int
    max_near_input_collision_floor: float
    max_near_input_collision_floor_per_dim: float
    mean_group_target_floor: float
    mean_group_target_floor_per_dim: float
    collision_tol_per_dim: float
    collision_exceeds_tol: bool
    action_recommendation: str
    exact_collision_pairs: int = 0
    proven_collision_floor: float = 0.0
    proximity_only: bool = False

    def to_record(self) -> dict[str, Any]:
        return dict(
            group_a_count=int(self.group_a_count),
            group_b_count=int(self.group_b_count),
            target_dim=int(self.target_dim),
            cos_threshold=float(self.cos_threshold),
            near_input_pair_count=int(self.near_input_pair_count),
            max_near_input_collision_floor=float(self.max_near_input_collision_floor),
            max_near_input_collision_floor_per_dim=float(self.max_near_input_collision_floor_per_dim),
            mean_group_target_floor=float(self.mean_group_target_floor),
            mean_group_target_floor_per_dim=float(self.mean_group_target_floor_per_dim),
            collision_tol_per_dim=float(self.collision_tol_per_dim),
            collision_exceeds_tol=bool(self.collision_exceeds_tol),
            action_recommendation=str(self.action_recommendation),
            exact_collision_pairs=self.exact_collision_pairs,
            proven_collision_floor=self.proven_collision_floor,
            proximity_only=self.proximity_only,
        )


@dataclass(frozen=True)
class ResourceDiscoveryReceipt:
    """Full-cost discovery compression receipt including failed ops and pending work (`GenerativeLearningResource.lean`)."""
    clock: int
    verified_discovery_count: int | None
    failed_attempt_count: int
    unmeasured_op_count: int
    pending_op_count: int
    probation_template_count: int
    compression_ratios_r: tuple[float, ...]
    paid_costs_c: tuple[float, ...]
    total_paid_cost_Cn: float
    failed_and_unmeasured_cost: float | None
    pending_cost_c_pending: float
    total_wall_cost_C: float | None
    effective_rate_g: float | None
    cumulative_compression_Kn_ratio: float | None
    pending_exponent_g_cpending: float | None
    pending_overhead_factor: float | None
    effective_envelope_with_pending: float | None
    cost_unit: str = 'recorded_compute_seconds'
    accounting: dict | None = None
    rate_status: str = 'unmeasured_no_burden_receipts'

    def to_record(self) -> dict[str, Any]:
        return dict(
            clock=int(self.clock),
            verified_discovery_count=(None if self.verified_discovery_count is None else int(self.verified_discovery_count)),
            failed_attempt_count=int(self.failed_attempt_count),
            unmeasured_op_count=int(self.unmeasured_op_count),
            pending_op_count=int(self.pending_op_count),
            probation_template_count=int(self.probation_template_count),
            compression_ratios_r=[float(r) for r in self.compression_ratios_r],
            paid_costs_c=[float(c) for c in self.paid_costs_c],
            total_paid_cost_Cn=float(self.total_paid_cost_Cn),
            failed_and_unmeasured_cost=(None if self.failed_and_unmeasured_cost is None else float(self.failed_and_unmeasured_cost)),
            pending_cost_c_pending=float(self.pending_cost_c_pending),
            total_wall_cost_C=(None if self.total_wall_cost_C is None else float(self.total_wall_cost_C)),
            effective_rate_g=(None if self.effective_rate_g is None else float(self.effective_rate_g)),
            cumulative_compression_Kn_ratio=(None if self.cumulative_compression_Kn_ratio is None else float(self.cumulative_compression_Kn_ratio)),
            pending_exponent_g_cpending=(None if self.pending_exponent_g_cpending is None else float(self.pending_exponent_g_cpending)),
            pending_overhead_factor=(None if self.pending_overhead_factor is None else float(self.pending_overhead_factor)),
            effective_envelope_with_pending=(None if self.effective_envelope_with_pending is None else float(self.effective_envelope_with_pending)),
            cost_unit=str(self.cost_unit),
            accounting=self.accounting,
            rate_status=self.rate_status,
        )
