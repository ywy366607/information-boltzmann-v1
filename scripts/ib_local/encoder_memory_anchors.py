"""Persistent fixed-input readout bounds and evidence-backed revision."""
from __future__ import annotations
import math
import torch


def enabled(engine):
    from scripts.ib_local.encoder_subspace_metric import enabled as metric_enabled
    return metric_enabled(engine)


@torch.no_grad()
def seed_initial_anchors(engine, *, max_anchors: int | None = None) -> int:
    """Deterministically seed anchors from occupied valid training slots in `model.memory`."""
    if not enabled(engine):
        return 0
    memory = getattr(getattr(engine, 'model', None), 'memory', None)
    if memory is None:
        return 0
    occ = getattr(memory, 'occupied', None)
    source_buf = getattr(memory, 'source', None)
    if not torch.is_tensor(occ) or not torch.is_tensor(source_buf) or not bool(occ.any()):
        return 0

    eligible = occ.bool()
    count_buf = getattr(memory, 'count', None)
    mother_valid = getattr(memory, 'mother_valid', None)
    if torch.is_tensor(count_buf) and torch.is_tensor(mother_valid):
        strict_valid = eligible & (count_buf == 1) & mother_valid.bool()
        if bool(strict_valid.any()):
            eligible = strict_valid

    slot_ids = torch.nonzero(eligible, as_tuple=False).flatten().tolist()
    if not slot_ids:
        return 0

    last_write = getattr(memory, 'last_write', None)
    if torch.is_tensor(last_write):
        lw_cpu = last_write.detach().cpu()
        slot_ids.sort(key=lambda s: (int(lw_cpu[s]), int(s)))
    else:
        slot_ids.sort()

    st = engine.encoder_subspace_metric_state
    cap = max(1, int(max_anchors if max_anchors is not None else st.get('anchor_capacity', 16)))
    if len(slot_ids) <= cap:
        chosen = slot_ids
    elif cap == 1:
        chosen = [slot_ids[-1]]
    else:
        n = len(slot_ids)
        chosen = [slot_ids[(i * (n - 1)) // (cap - 1)] for i in range(cap)]

    for s in chosen:
        register_anchor(
            engine,
            source_buf[int(s)],
            bound=None,
            episode_id=f'memory_slot:{int(s)}',
            unknown_id='',
            bound_source='engineering_initial_0.25_norm',
        )
    st['seeded_anchor_count'] = len(chosen)
    return len(chosen)


@torch.no_grad()
def register_anchor(
    engine,
    x_vec: torch.Tensor,
    *,
    bound: float | None = None,
    episode_id: str = '',
    unknown_id: str = '',
    bound_source: str | None = None,
) -> dict:
    """Record a versioned fixed-input encoder readout anchor `(x, z0=E x, bound)`."""
    if not enabled(engine):
        raise ValueError('encoder_subspace_metric must be configured before registering anchors')
    st = engine.encoder_subspace_metric_state
    anchors = st.setdefault('anchors', [])
    ep_str = str(episode_id)
    uid_str = str(unknown_id)
    if ep_str:
        for existing in anchors:
            if existing.get('episode_id') == ep_str:
                if uid_str and not existing.get('unknown_id'):
                    existing['unknown_id'] = uid_str
                return existing

    w = engine.model.encoder.weight.detach().float()
    xv = x_vec.detach().float().reshape(-1).to(w.device)
    z0 = (w @ xv)
    b = float(bound) if bound is not None else max(1e-3, 0.25 * float(z0.norm().clamp_min(0.1).item()))
    cap = max(1, int(st.get('anchor_capacity', 16)))
    src_label = str(bound_source or ('explicit' if bound is not None else 'engineering_initial_0.25_norm'))
    entry = dict(
        x=xv.cpu().tolist(),
        z0=z0.cpu().tolist(),
        bound=b,
        bound_source=src_label,
        version=int(st.get('anchor_version', 0)),
        episode_id=ep_str,
        unknown_id=uid_str,
        pending_review=False,
        review_events=0,
    )
    anchors.append(entry)
    if len(anchors) > cap:
        del anchors[: len(anchors) - cap]
    return entry


@torch.no_grad()
def flag_anchors_for_review(engine, unknown_id: str) -> int:
    """Flag anchors for `unknown_id` for corroborated review WITHOUT resetting `z0`."""
    if not enabled(engine):
        return 0
    st = engine.encoder_subspace_metric_state
    st['anchor_review_flags'] = int(st.get('anchor_review_flags', 0)) + 1
    uid_str = str(unknown_id or '')
    if not uid_str:
        return 0
    flagged = 0
    for entry in st.get('anchors') or []:
        if entry.get('unknown_id') == uid_str:
            entry['pending_review'] = True
            entry['review_events'] = int(entry.get('review_events', 0)) + 1
            flagged += 1
    return flagged


def has_pending_review(engine, unknown_id: str) -> bool:
    if not enabled(engine):
        return False
    uid_str = str(unknown_id or '')
    for entry in engine.encoder_subspace_metric_state.get('anchors') or []:
        if entry.get('pending_review') and (not uid_str or entry.get('unknown_id') == uid_str):
            return True
    return False


@torch.no_grad()
def revise_anchors_for_unknown(engine, unknown_id: str, *, force: bool = False) -> int:
    """Re-center `z0` for `unknown_id` only after corroborated evidence (or `force=True`)."""
    if not enabled(engine):
        return 0
    st = engine.encoder_subspace_metric_state
    anchors = st.get('anchors')
    cur_ver = int(st.get('anchor_version', 0))
    if not anchors:
        return cur_ver
    uid_str = str(unknown_id or '')
    targets = [
        entry for entry in anchors
        if (not uid_str or entry.get('unknown_id') == uid_str)
        and (force or bool(entry.get('pending_review', False)))
    ]
    if not targets:
        return cur_ver
    w = engine.model.encoder.weight.detach().float()
    new_ver = cur_ver + 1
    st['anchor_version'] = new_ver
    st['anchor_revisions'] = int(st.get('anchor_revisions', 0)) + 1
    for entry in targets:
        xv = w.new_tensor(entry['x'])
        entry['z0'] = (w @ xv).cpu().tolist()
        entry['version'] = new_ver
        entry['pending_review'] = False
    return new_ver


@torch.no_grad()
def solve_cumulative_anchor_scale(engine, e_before: torch.Tensor, d_prop: torch.Tensor) -> tuple[float, int]:
    """Solve all cumulative readout bounds in one batch, including inward recovery."""
    st = getattr(engine, 'encoder_subspace_metric_state', None) or {}
    anchors = st.get('anchors') or []
    if not anchors:
        return 1.0, 0
    eb, dp = e_before.detach().float(), d_prop.detach().float()
    x = eb.new_tensor([a['x'] for a in anchors])
    z = eb.new_tensor([a['z0'] for a in anchors])
    residual, velocity = x @ eb.T - z, x @ dp.T
    # Match the original float32 dot products and double-precision scalar roots.
    r2 = residual.square().sum(-1).double()
    v2 = velocity.square().sum(-1).double()
    rv = (residual * velocity).sum(-1).double()
    bounds2 = torch.tensor([float(a['bound'])**2 for a in anchors], device=eb.device, dtype=torch.float64)
    inside = r2 <= bounds2 + 1e-12
    stationary = v2 <= 1e-18
    safe_v2 = v2.clamp_min(1e-300)
    root = (-rv + (rv.square() - v2*(r2-bounds2)).clamp_min(0).sqrt()) / safe_v2
    recovery = (-rv / safe_v2).clamp(0, 1)
    infeasible = ~inside & (stationary | (rv >= 0))
    scales = torch.where(inside, torch.where(stationary, torch.ones_like(root), root.clamp(0, 1)),
                         torch.where(infeasible, torch.zeros_like(root), recovery))
    scale, failures = torch.stack((scales.min(), infeasible.sum().double())).cpu().tolist()
    return float(scale), int(failures)


def update_on_event(engine, row: dict) -> dict | None:
    """Flag anchors on surprise; revise ONLY after corroborated evidence; register committed episodes."""
    from scripts.ib_local import encoder_subspace_metric as esm
    if not esm.enabled(engine):
        return None

    su = row.get('shared_unknown') or {}
    uid = str(su.get('identity') or '')
    rev = su.get('revision') or {}
    prog = rev.get('progress') or {}
    anchor_event: dict | None = None

    if bool(prog.get('contradiction_detected', False)):
        flagged = esm.flag_anchors_for_review(engine, uid)
        anchor_event = dict(kind='review_flagged', unknown_id=uid, flagged=int(flagged))
    elif bool(rev.get('committed', False)):
        mg = row.get('metal_g')
        if uid and mg is not None and math.isfinite(float(mg)) and float(mg) > 0.0 and esm.has_pending_review(engine, uid):
            new_ver = esm.revise_anchors_for_unknown(engine, uid, force=False)
            anchor_event = dict(kind='corroborated_revision', unknown_id=uid, anchor_version=int(new_ver))
        slot_val = row.get('episode_slot')
        if slot_val is not None:
            memory = getattr(getattr(engine, 'model', None), 'memory', None)
            src_buf = getattr(memory, 'source', None)
            slot = int(slot_val)
            if torch.is_tensor(src_buf) and 0 <= slot < int(src_buf.shape[0]):
                ep_id = rev.get('episode_id')
                ep_key = (f'episode:{ep_id}' if ep_id is not None else f'slot:{slot}')
                esm.register_anchor(
                    engine,
                    src_buf[slot],
                    episode_id=ep_key,
                    unknown_id=uid,
                    bound_source='engineering_initial_0.25_norm',
                )
    return anchor_event
