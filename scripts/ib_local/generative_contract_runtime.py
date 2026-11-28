"""Executable premises for the generative-learning Lean contracts.

Receipts distinguish observed trajectories, numerical operator bounds, and
statistical bounds. A theorem applies only to receipts carrying its premises.
This module never changes policy rewards, model parameters, or global RNGs.
"""
from __future__ import annotations

import hashlib
import json
import math
import zlib
from typing import Any

import torch


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def content_hash(value) -> str:
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()


def ensure_tables(archive) -> None:
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS generative_encoder_frames (
            frame_id TEXT PRIMARY KEY, rows INTEGER NOT NULL, cols INTEGER NOT NULL,
            weight BLOB NOT NULL, bias BLOB
        );
        CREATE TABLE IF NOT EXISTS generative_functional_references (
            reference_hash TEXT PRIMARY KEY, created_clock INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generative_rate_snapshots (
            rate_id TEXT PRIMARY KEY, reference_hash TEXT NOT NULL,
            cutoff_clock INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generative_prediction_snapshots (
            snapshot_id TEXT PRIMARY KEY, created_clock INTEGER NOT NULL,
            reference_hash TEXT NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generative_prediction_outcomes (
            snapshot_id TEXT PRIMARY KEY, event_id TEXT NOT NULL,
            observed_clock INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generative_prediction_scores (
            snapshot_id TEXT NOT NULL, template_id TEXT NOT NULL,
            template_version INTEGER NOT NULL, event_id TEXT NOT NULL,
            target_port TEXT NOT NULL, log_density_joint REAL NOT NULL,
            target_dim INTEGER NOT NULL, coordinate_version TEXT NOT NULL,
            observed_clock INTEGER NOT NULL,
            PRIMARY KEY(snapshot_id,template_id,template_version,event_id,target_port)
        );
        CREATE TABLE IF NOT EXISTS generative_cost_receipts (
            cost_id TEXT PRIMARY KEY, operation_id TEXT NOT NULL,
            phase TEXT NOT NULL, clock INTEGER NOT NULL,
            compute_ms REAL NOT NULL, replay_bytes INTEGER NOT NULL,
            external_bytes INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generative_burden_receipts (
            receipt_id TEXT PRIMARY KEY, reference_hash TEXT NOT NULL,
            start_clock INTEGER NOT NULL, end_clock INTEGER NOT NULL,
            burden_before REAL NOT NULL, burden_after REAL NOT NULL,
            cost_ids_json TEXT NOT NULL, payload TEXT NOT NULL
        );
    ''')


def _insert_immutable(db, table: str, key_name: str, key: str, columns, values):
    row = db.execute(f'SELECT payload FROM {table} WHERE {key_name}=?', (key,)).fetchone()
    payload = values[-1]
    if row is not None:
        if row[0] != payload:
            raise ValueError(f'immutable receipt conflict: {table}/{key}')
        return
    placeholders = ','.join('?' for _ in values)
    db.execute(f'INSERT INTO {table} ({columns}) VALUES ({placeholders})', values)


def freeze_prediction(archive, *, decision_id: str, clock: int, reference,
                      candidates: dict, encoder: dict, context_hash: str = '') -> dict:
    """Persist a decision's predictive distributions before any outcome is attached.

    The caller is the pre-world boundary, not a report generator. All candidate
    versions, priors and encoder coordinates are included in the immutable hash.
    """
    ensure_tables(archive)
    ref = reference.to_record()
    if not ref['frozen_pre_outcome'] or not ref['belief_snapshot_key']:
        raise ValueError('pre-world reference and belief snapshot identity required')
    if not candidates or not decision_id:
        raise ValueError('prediction requires candidates and decision identity')
    register_functional_reference(archive, reference, clock=clock)
    payload = dict(schema=2, decision_id=str(decision_id), created_clock=int(clock),
                   reference=ref, reference_hash=reference.reference_hash,
                   candidates=candidates, encoder=encoder, context_hash=str(context_hash))
    sid = f'prediction:{decision_id}'
    if archive.db.execute('SELECT 1 FROM generative_prediction_outcomes WHERE snapshot_id=?', (sid,)).fetchone():
        raise ValueError('cannot freeze a prediction after its outcome')
    payload['snapshot_id'] = sid
    payload['snapshot_hash'] = content_hash(payload)
    with archive.db:
        _insert_immutable(archive.db, 'generative_prediction_snapshots', 'snapshot_id', sid,
                         'snapshot_id,created_clock,reference_hash,payload',
                         (sid, int(clock), reference.reference_hash, canonical_json(payload)))
    return payload


def register_functional_reference(archive, reference, *, clock: int) -> None:
    ensure_tables(archive)
    if not reference.frozen_pre_outcome or not reference.belief_snapshot_key:
        raise ValueError('only a pre-event functional reference can be registered')
    if reference.resource_clock_interval[0] != int(clock):
        raise ValueError('reference registration clock mismatch')
    with archive.db:
        _insert_immutable(archive.db, 'generative_functional_references', 'reference_hash',
            reference.reference_hash, 'reference_hash,created_clock,payload',
            (reference.reference_hash, int(clock), canonical_json(reference.to_record())))


def freeze_encoder_frame(archive, encoder) -> dict:
    """Content-addressed binary coordinates; avoid repeating large JSON matrices per candidate."""
    ensure_tables(archive)
    w = encoder.weight.detach().float().cpu().contiguous()
    b = None if encoder.bias is None else encoder.bias.detach().float().cpu().contiguous()
    wb, bb = w.numpy().tobytes(), None if b is None else b.numpy().tobytes()
    fid = hashlib.sha256(str(tuple(w.shape)).encode() + wb + (bb or b'')).hexdigest()
    with archive.db:
        archive.db.execute('INSERT OR IGNORE INTO generative_encoder_frames VALUES (?,?,?,?,?)',
            (fid, w.shape[0], w.shape[1], zlib.compress(wb), None if bb is None else zlib.compress(bb)))
    return dict(frame_id=fid)


def encode_frozen_target(archive, frame, raw):
    if 'frame_id' not in frame:  # readable migration of early receipt snapshots
        w = torch.tensor(frame['weight'], dtype=torch.float64)
        b = None if frame['bias'] is None else torch.tensor(frame['bias'], dtype=torch.float64)
    else:
        row = archive.db.execute('SELECT rows,cols,weight,bias FROM generative_encoder_frames WHERE frame_id=?',
                                 (frame['frame_id'],)).fetchone()
        if row is None:
            raise ValueError('missing frozen encoder coordinate frame')
        n, d, wb, bb = row
        w = torch.frombuffer(bytearray(zlib.decompress(wb)), dtype=torch.float32).reshape(n, d).double()
        b = None if bb is None else torch.frombuffer(bytearray(zlib.decompress(bb)), dtype=torch.float32).double()
    return torch.nn.functional.linear(raw.detach().double().cpu(), w, b).reshape(-1)


def _student_components(distribution: dict) -> list[tuple[float, dict]]:
    comps = distribution.get('mixture_components')
    if comps:
        weights = torch.tensor([float(c.get('log_weight', math.log(float(c.get('weight', 1.0)))))
                                for c in comps], dtype=torch.float64).softmax(0).tolist()
        return [(w, c) for w, c in zip(weights, comps)]
    return [(1.0, distribution)]


def freeze_student_distribution(distribution: dict) -> dict:
    """Freeze the normalized diagonal Student-t/mixture density actually scored by the body."""
    if 'scale_matrix' in distribution:
        raise ValueError('full covariance density requires its own marginal implementation')
    if distribution.get('mixture_components'):
        return dict(mixture_components=[dict(freeze_student_distribution(c), log_weight=math.log(w))
                                       for w, c in _student_components(distribution)])
    original_scale = torch.as_tensor(distribution['scale2'])
    mean = torch.as_tensor(distribution['mean']).detach().double().cpu().reshape(-1)
    # Match the body's existing log_score lower bound exactly.
    scale = original_scale.detach().clamp_min(torch.finfo(original_scale.dtype).eps).double().cpu().reshape(-1)
    scale = scale.expand_as(mean)
    df = float(torch.as_tensor(distribution['df']).reshape(-1)[0])
    if not bool(torch.isfinite(mean).all() and torch.isfinite(scale).all()) or not bool((scale > 0).all()) or not math.isfinite(df) or df <= 0:
        raise ValueError('finite normalized Student-t parameters required')
    return dict(mean=mean.tolist(), scale2=scale.tolist(), df=df)


def student_log_density(distribution: dict, target: torch.Tensor) -> torch.Tensor:
    """Joint log density (sum over coordinates), with normalized mixture weights."""
    y = target.detach().double().cpu().reshape(-1)
    vals = []
    for weight, comp in _student_components(distribution):
        m, s = torch.tensor(comp['mean'], dtype=torch.float64), torch.tensor(comp['scale2'], dtype=torch.float64)
        if y.shape != m.shape:
            raise ValueError('target dimension differs from frozen density')
        dist = torch.distributions.StudentT(float(comp['df']), m, s.sqrt())
        vals.append(math.log(weight) + dist.log_prob(y).sum())
    return torch.logsumexp(torch.stack(vals), 0)


def student_overlap_upper(p: dict, q: dict, *, cdf_error: float = 1e-12) -> dict:
    """Numerical upper estimate of BC from marginal CDF partitions, including both tails.

    Cauchy-Schwarz on each bin yields BC(P,Q) <= sum sqrt(P(bin)Q(bin)).
    Marginalization can only increase BC, so the minimum coordinate bound is
    valid for mixtures too; no independence between coordinates is assumed.
    `cdf_error` is an explicit numerical allowance, not an interval proof.
    """
    import numpy as np
    from scipy.special import stdtr

    pc, qc = _student_components(p), _student_components(q)
    d = len(pc[0][1]['mean'])
    if not d or any(len(c['mean']) != d for _, c in pc + qc):
        raise ValueError('density dimensions must match')
    bounds = []
    for j in range(d):
        cuts = []
        for _, c in pc + qc:
            scale = math.sqrt(float(c['scale2'][j]))
            cuts.extend(float(c['mean'][j]) + scale * k for k in (-8, -3, -1, 0, 1, 3, 8))
        edges = np.array([-np.inf, *sorted(set(cuts)), np.inf], dtype=np.float64)
        def masses(comps):
            cdf = np.zeros(len(edges), dtype=np.float64)
            for w, c in comps:
                cdf += w * stdtr(float(c['df']), (edges - c['mean'][j]) / math.sqrt(c['scale2'][j]))
            if not np.isfinite(cdf).all():
                raise FloatingPointError('non-finite Student-t CDF')
            # Two endpoint errors per bin; clipping at one is conservative.
            return np.minimum(1., np.maximum(0., np.diff(cdf)) + 2. * cdf_error)
        b = float(np.sqrt(masses(pc) * masses(qc)).sum())
        bounds.append(min(1., b))
    return dict(overlap_upper_estimate=min(bounds), method='student_t_marginal_cdf_partition',
                coordinate_bounds=bounds, cdf_error_allowance=float(cdf_error),
                is_numerical_estimate=True, interval_certified=False,
                tails_included=True, independent_channels_assumed=False)


def prediction_identification(snapshot: dict) -> dict:
    """Conditional single-event MAP bound for EACH possible generating candidate.

    The observed winner never substitutes for unknown truth. Bounds refer to the
    frozen conditional experiment only; multiplying realized contexts does not
    give a path bound without a uniform conditional certificate.
    """
    candidates = snapshot['candidates']
    ids = tuple(sorted(candidates))
    overlap = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            val = student_overlap_upper(candidates[a]['density'], candidates[b]['density'])
            overlap[(a, b)] = val['overlap_upper_estimate']
    per_truth = {}
    for a in ids:
        pa = float(candidates[a]['prior'])
        if pa <= 0:
            raise ValueError('every candidate needs positive pre-outcome prior')
        per_truth[a] = min(1., sum(math.sqrt(float(candidates[b]['prior']) / pa)
                                  * overlap[tuple(sorted((a, b)))] for b in ids if b != a))
    return dict(snapshot_id=snapshot['snapshot_id'], reference_hash=snapshot['reference_hash'],
                experiment='single_event_conditional_density',
                candidate_versions={k: int(v['version']) for k, v in candidates.items()},
                pairwise_overlap_upper=[dict(a=a, b=b, upper=u) for (a, b), u in overlap.items()],
                error_upper_by_generating_candidate=per_truth,
                worst_case_error_upper=max(per_truth.values(), default=1.),
                assumptions=('generating_density_in_frozen_candidate_set',),
                independent_channels_assumed=False, path_bound_available=False,
                is_numerical_estimate=True, method='marginal_cdf_partition')


def record_cost(archive, *, cost_id: str, operation_id: str, phase: str, clock: int,
                compute_ms: float, replay_bytes: int = 0, external_bytes: int = 0) -> None:
    """Unique phase receipt: reporting the same phase twice is idempotent, not another payment."""
    values = (float(compute_ms), int(replay_bytes), int(external_bytes))
    if not cost_id or not operation_id or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('identified, finite nonnegative actual costs required')
    ensure_tables(archive)
    rec = dict(cost_id=cost_id, operation_id=operation_id, phase=phase, clock=int(clock),
               compute_ms=values[0], replay_bytes=values[1], external_bytes=values[2])
    with archive.db:
        _insert_immutable(archive.db, 'generative_cost_receipts', 'cost_id', cost_id,
                         'cost_id,operation_id,phase,clock,compute_ms,replay_bytes,external_bytes,payload',
                         (cost_id, operation_id, phase, int(clock), *values, canonical_json(rec)))


def record_burden(archive, *, receipt_id: str, reference_hash: str, start_clock: int,
                  end_clock: int, burden_before: float, burden_after: float,
                  cost_ids: tuple[str, ...], metric: str) -> None:
    """Actual before/after burden in one frozen comparison, including worsening (r > 1)."""
    ensure_tables(archive)
    row = archive.db.execute('SELECT created_clock,payload FROM generative_functional_references WHERE reference_hash=?',
                             (reference_hash,)).fetchone()
    if row is None or row[0] > start_clock:
        raise ValueError('burden comparison requires a registered pre-outcome reference')
    if json.loads(row[1])['target_metric'] != metric:
        raise ValueError('burden metric differs from registered functional target')
    if end_clock < start_clock or not math.isfinite(burden_before) or burden_before <= 0 or not math.isfinite(burden_after) or burden_after < 0:
        raise ValueError('ordered comparison and nonnegative finite burden required')
    for cid in cost_ids:
        cost = archive.db.execute('SELECT clock FROM generative_cost_receipts WHERE cost_id=?', (cid,)).fetchone()
        if cost is None:
            raise ValueError(f'unknown cost receipt {cid}')
        if not start_clock < cost[0] <= end_clock:
            raise ValueError('cost receipt outside its burden interval')
    rec = dict(receipt_id=receipt_id, reference_hash=reference_hash, start_clock=start_clock,
               end_clock=end_clock, burden_before=burden_before, burden_after=burden_after,
               cost_ids=list(dict.fromkeys(cost_ids)), metric=metric)
    with archive.db:
        _insert_immutable(archive.db, 'generative_burden_receipts', 'receipt_id', receipt_id,
                         'receipt_id,reference_hash,start_clock,end_clock,burden_before,burden_after,cost_ids_json,payload',
                         (receipt_id, reference_hash, start_clock, end_clock, burden_before, burden_after,
                          canonical_json(rec['cost_ids']), canonical_json(rec)))


def resource_summary(archive, *, cutoff_clock: int | None = None, _fit=False) -> dict:
    """Separated raw paid resources; no synthetic exponent from prediction-score deltas."""
    ensure_tables(archive)
    costs = [json.loads(r[0]) for r in archive.db.execute('SELECT payload FROM generative_cost_receipts ORDER BY clock,cost_id')]
    burdens = [json.loads(r[0]) for r in archive.db.execute('SELECT payload FROM generative_burden_receipts ORDER BY start_clock,receipt_id')]
    rows = costs  # the cutoff partitions fit/validation, never discards later paid costs
    result = dict(cost_receipt_count=len(rows), compute_ms=sum(r['compute_ms'] for r in rows),
                  replay_bytes=sum(r['replay_bytes'] for r in rows), external_bytes=sum(r['external_bytes'] for r in rows),
                  burden_receipts=burdens, rate_status='unmeasured_no_contiguous_burden_segment',
                  fitted_rate_per_compute_second=None, validation_receipts=0,
                  validation_passed=None, total_cost_scope='recorded_learning_operations')
    # Fixed training cutoff: fit only earlier contiguous burden receipts of one
    # reference/metric, then check every later receipt, with all paid compute.
    if not burdens:
        return result
    frozen_rates = [json.loads(r[0]) for r in archive.db.execute('SELECT payload FROM generative_rate_snapshots')]
    if not _fit:
        result['segments'] = []
        for rate in frozen_rates:
            ref, metric, cutoff = rate['reference_hash'], rate['metric'], rate['cutoff_clock']
            if cutoff_clock is not None and cutoff != cutoff_clock:
                continue
            later = [b for b in burdens if b['reference_hash'] == ref and b['metric'] == metric and b['start_clock'] >= cutoff]
            upper, prev_clock, prev_burden = [], cutoff, rate['last_burden']
            for b in later:
                if b['start_clock'] != prev_clock or not math.isclose(b['burden_before'], prev_burden, rel_tol=1e-10, abs_tol=1e-12):
                    break
                c = sum(r['compute_ms'] for r in costs if prev_clock < r['clock'] <= b['end_clock']) / 1000.
                log_ratio = math.log(b['burden_after']/b['burden_before']) if b['burden_after'] > 0 else -math.inf
                upper.append(log_ratio <= -rate['frozen_rate'] * c + 1e-12)
                prev_clock, prev_burden = b['end_clock'], b['burden_after']
            result['segments'].append(dict(rate, validation_receipts=len(upper),
                validation_passed=all(upper) if upper else None,
                uncovered_future_receipts=len(later) - len(upper)))
        if result['segments']:
            result.update(rate_status='heldout_validation' if any(s['validation_receipts'] for s in result['segments']) else 'frozen_awaiting_future_receipts',
                          validation_receipts=sum(s['validation_receipts'] for s in result['segments']))
        return result
    if cutoff_clock is None:
        raise ValueError('fit requires an explicit cutoff')
    groups = {}
    for b in burdens:
        groups.setdefault((b['reference_hash'], b['metric']), []).append(b)
    segments = []
    for (ref, metric), group in groups.items():
        fit = [b for b in group if b['end_clock'] <= cutoff_clock]
        test = [b for b in group if b['start_clock'] >= cutoff_clock]
        sequence = fit + test
        if not fit or (test and fit[-1]['end_clock'] != cutoff_clock) or any(a['end_clock'] != b['start_clock'] or not math.isclose(a['burden_after'], b['burden_before'], rel_tol=1e-10, abs_tol=1e-12)
                          for a, b in zip(sequence, sequence[1:])):
            continue
        def paid(a, b):
            return sum(r['compute_ms'] for r in costs if a < r['clock'] <= b) / 1000.
        rates = []
        for b in fit:
            c = paid(b['start_clock'], b['end_clock'])
            if c <= 0 or b['burden_after'] <= 0:
                break
            rates.append(-math.log(b['burden_after'] / b['burden_before']) / c)
        if len(rates) != len(fit):
            continue
        g = min(rates)  # per-receipt premise, rather than fitting endpoint equality
        checks = [math.log(b['burden_after'] / b['burden_before']) <= -g * paid(b['start_clock'], b['end_clock']) + 1e-12
                  if b['burden_after'] > 0 else True for b in test]
        segments.append(dict(reference_hash=ref, metric=metric, frozen_rate=g,
                             validation_receipts=len(test), validation_passed=all(checks) if checks else None))
    result['segments'] = segments
    if segments:
        result.update(rate_status='heldout_validation' if any(s['validation_receipts'] for s in segments) else 'fitted_awaiting_future_receipts',
                      validation_receipts=sum(s['validation_receipts'] for s in segments))
    return result


def freeze_resource_rate(archive, *, reference_hash: str, cutoff_clock: int, metric: str) -> dict:
    """Fit and persist a rate BEFORE any validation interval is available."""
    ensure_tables(archive)
    if archive.db.execute('SELECT 1 FROM generative_burden_receipts WHERE end_clock>? LIMIT 1', (cutoff_clock,)).fetchone():
        raise ValueError('rate must be frozen before future burden outcomes')
    fit = resource_summary(archive, cutoff_clock=cutoff_clock, _fit=True)
    segment = next((s for s in fit.get('segments', ()) if s['reference_hash'] == reference_hash and s['metric'] == metric), None)
    if segment is None:
        raise ValueError('contiguous actual burden and cost receipts required')
    row = archive.db.execute('SELECT burden_after FROM generative_burden_receipts WHERE reference_hash=? AND end_clock=?',
                             (reference_hash, cutoff_clock)).fetchone()
    if row is None:
        raise ValueError('fit segment must end at the declared cutoff')
    rec = dict(rate_id=f'rate:{reference_hash}:{cutoff_clock}:{metric}', reference_hash=reference_hash,
               metric=metric, cutoff_clock=int(cutoff_clock), frozen_rate=segment['frozen_rate'], last_burden=row[0])
    with archive.db:
        _insert_immutable(archive.db, 'generative_rate_snapshots', 'rate_id', rec['rate_id'],
            'rate_id,reference_hash,cutoff_clock,payload',
            (rec['rate_id'], reference_hash, cutoff_clock, canonical_json(rec)))
    return rec


def operator_bound(operator: torch.Tensor, *, roundoff: float = 1e-12) -> dict:
    """Full matrix bounds on ALL registered coordinates, not one Rayleigh quotient."""
    a = operator.detach().double()
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.numel() or not bool(torch.isfinite(a).all()):
        raise ValueError('finite nonempty square executed operator required')
    g = float(torch.linalg.eigvalsh((a + a.T) / 2.).min())
    L = float(torch.linalg.matrix_norm(a, ord=2))
    margin = float(roundoff) * max(1., L)
    return dict(g_lower=g - margin, L_upper=L + margin, dimension=a.shape[0],
                numerical_margin=margin, is_numerical_estimate=True)


def linearize_functional_transition(transition, error: torch.Tensor, eta: float) -> dict:
    """JVPs of an actual PURE update in registered error coordinates.

    The caller closes over frozen optimizer/teacher/projection state. The full
    Jacobian includes every operation in that transition. Its affine/nonlinear
    remainder stays explicit; the local Jacobian is never a global nonlinear
    contraction claim. No optimizer or model mutation is performed here.
    """
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError('positive finite step required')
    x = error.detach().double().reshape(-1)
    columns = []
    out = None
    for v in torch.eye(x.numel(), dtype=x.dtype, device=x.device):
        value, tangent = torch.func.jvp(transition, (x,), (v,))
        if value.shape != x.shape:
            raise ValueError('transition must preserve registered functional coordinates')
        if out is not None and not torch.equal(out, value):
            raise ValueError('transition is stateful or stochastic; freeze its state and draws first')
        out = value
        columns.append(tangent)
    jacobian = torch.stack(columns, dim=1)
    a = (torch.eye(x.numel(), device=x.device, dtype=x.dtype) - jacobian) / eta
    return dict(error_after=out.detach(), executed_operator=a.detach(),
                Ae=(a @ x).detach(), perturbation=(out - jacobian @ x).detach(),
                **operator_bound(a))


def collision_floor(y1: torch.Tensor, y2: torch.Tensor, prediction_distance_upper: float = 0.) -> float:
    """Triangle/parallelogram lower bound for two constrained predictions.

    A zero upper bound means the SAME effective prediction. A known Lipschitz
    bound times code distance handles nearby but distinguishable codes.
    """
    upper = float(prediction_distance_upper)
    if not math.isfinite(upper) or upper < 0:
        raise ValueError('finite nonnegative prediction-distance upper bound required')
    distance = float((y1.detach().double() - y2.detach().double()).norm())
    return max(0., distance - upper) ** 2 / 4.
