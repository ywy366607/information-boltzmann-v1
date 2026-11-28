"""Typed compositional contracts for MengLi's probabilistic program core.

Implements the explicit value, snapshot, trial-request, and score-compatibility
types shared by execution, belief revision, counterfactual attribution, and
proposal routing so cross-module composition preserves mathematical meaning.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any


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
    """Self-describing scalar score preventing silent cross-unit or cross-target mixing."""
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


def assert_compatible_scores(a: ScoreQuantity, b: ScoreQuantity, *, require_same_reference: bool = True) -> None:
    """Reject comparing or summing scores with incompatible kinds, reductions, targets, or coordinates."""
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
    """Explicit total description-length saving score used for structural retention."""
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


def template_predictive_score(
    template,
    *,
    enc_dim: int = 1,
    coord_ver: str = '',
) -> ScoreQuantity:
    """Commensurable per-event, per-dimension predictive score (`nats / dim / event`) for mixture & inference priors.

    Uses explicitly recorded out-of-sample `predictive_log_score` when available;
    otherwise converts induction total marginal DL onto the exact `nats / dim / event`
    scale so atomic and promoted composed templates share one declared unit and
    reference contract across mixture weights, inference priors, and proposal scores.
    """
    meta = getattr(template, 'metadata', None) or {}
    refs = tuple(str(r) for r in (getattr(template, 'evidence_refs', ()) or ()))
    is_composed = bool(meta.get('composed_from'))
    d_out = max(1, int(enc_dim or 1))
    if 'predictive_log_score' in meta and meta['predictive_log_score'] is not None:
        val = float(meta['predictive_log_score'])
        eff_n = float(meta.get('predictive_score_count', max(1, int(getattr(template, 'amortized_uses', 0) or 1))))
        ref_model = 'prequential_common_target'
        status = 'measured'
    elif not is_composed:
        raw_mdl = float(meta.get('mdl_delta_total', getattr(template, 'dl_gain_nats', 0.0)) or 0.0)
        n_ref = max(1, len(refs))
        val = raw_mdl / float(n_ref * d_out)
        eff_n = float(n_ref)
        ref_model = 'converted_from_mdl_per_dim_event'
        status = 'converted_prior'
    else:
        lifecycle = str(meta.get('lifecycle_status', 'active'))
        if lifecycle == 'probation':
            val = 0.0
            eff_n = float(meta.get('probation_uses', 0) or 0)
            ref_model = 'probation_neutral'
            status = 'unmeasured'
        else:
            val = float(meta.get('counterfactual_gain', getattr(template, 'dl_gain_nats', 0.0)) or 0.0)
            eff_n = float(meta.get('probation_uses', max(1, int(getattr(template, 'amortized_uses', 0) or 1))))
            ref_model = 'converted_from_parent_counterfactual'
            status = 'measured'
    return ScoreQuantity(
        value=val,
        kind='predictive_log_score',
        reduction='per_event_mean_per_dim',
        target_signature='next_event:mother',
        reference_measure='nats_per_dim_per_event',
        reference_model=ref_model,
        evidence_set=refs,
        effective_count=eff_n,
        coordinate_version=str(coord_ver),
        measured_status=status,
    )


def template_counterfactual_score(template, *, coord_ver: str = '') -> ScoreQuantity:
    """Explicit counterfactual marginal gain relative to `without_template` or `parent_template`."""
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


def template_mixture_logit(template, *, enc_dim: int = 1, coord_ver: str = '') -> float:
    """Unified, unit-commensurable log-prior/mixture logit for active templates."""
    pq = template_predictive_score(template, enc_dim=enc_dim, coord_ver=coord_ver)
    uses = max(0, int(getattr(template, 'amortized_uses', 0) or 0))
    return max(0.0, float(pq.value)) + 0.1 * math.log1p(uses)


def template_proposal_bonus(template, *, enc_dim: int = 1, coord_ver: str = '') -> ScoreQuantity:
    """Explicit bounded proposal-routing bonus using normalized per-dim predictive gain (never raw sum DL)."""
    pq = template_predictive_score(template, enc_dim=enc_dim, coord_ver=coord_ver)
    return ScoreQuantity(
        value=0.25 * max(0.0, min(4.0, float(pq.value))),
        kind='proposal_logit',
        reduction='scalar',
        target_signature='search_proposal_allocation',
        reference_measure='logit_units',
        reference_model=pq.reference_model,
        evidence_set=pq.evidence_set,
        effective_count=pq.effective_count,
        coordinate_version=str(coord_ver),
        measured_status=pq.measured_status,
    )
