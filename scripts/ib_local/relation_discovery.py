"""Deflated nonlinear and composable relation discovery over existing body coordinates.

Proposes candidate low-rank input/output directions from cross-covariance on
residuals left unexplained by the shared neural base AND already-admitted
discovered relations, tests each proposal prequentially on held-out distinct
contexts, splits locally via half-space cuts upon true consequence reversals,
and feeds admitted input/output directions back to unknown binding generation.

Zero neural parameters are added to the body.
"""
from __future__ import annotations

import json
import math
import time
import torch
from torch.nn import functional as F

from scripts.ib_local.causal_relation_program import Port, is_response_port, log_score, relation_features
from scripts.ib_local.revision_rules import Revision, inherited_model_revision, revision_of

MAX_DISCOVERED_RELATIONS = 32
MAX_PARENT_SLOTS = 8
COMP_RANK = 2
COMP_WIDTH = MAX_PARENT_SLOTS * COMP_RANK
_ROLE_NAMES = ('condition', 'action', 'even_tangent', 'composed_parents', 'composed_even', 'parent_modulation')


def enabled(body) -> bool:
    return not getattr(body, '_isolate_discovered_relations', False) and (
        revision_of(body) >= Revision.GENERATIVE_DISCOVERY or inherited_model_revision(body) >= Revision.GENERATIVE_DISCOVERY)


def ensure_tables(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS discovered_relations (
            id TEXT PRIMARY KEY,
            created_clock INTEGER NOT NULL,
            touched_clock INTEGER NOT NULL,
            status TEXT NOT NULL,
            payload TEXT NOT NULL
        );
    ''')


def _load_records(archive, *, active_only: bool = True) -> list[dict]:
    if archive is None:
        return []
    ensure_tables(archive)
    changes = int(archive.db.total_changes)
    cache = getattr(archive, '_discovered_relations_cache', None)
    if cache is not None and cache[0] == changes:
        all_rows = cache[1]
    else:
        rows = archive.db.execute(
            'SELECT id, created_clock, touched_clock, status, payload '
            'FROM discovered_relations ORDER BY created_clock ASC, id ASC'
        ).fetchall()
        all_rows = []
        for rid, created, touched, status, raw in rows:
            p = json.loads(raw)
            p.setdefault('id', rid)
            p.setdefault('created_clock', int(created))
            p.setdefault('touched_clock', int(touched))
            p['status'] = str(status)
            all_rows.append(p)
        archive._discovered_relations_cache = (changes, all_rows)
    if active_only:
        return [r for r in all_rows if r.get('status') == 'active']
    return list(all_rows)


def _save_record(archive, record: dict) -> None:
    ensure_tables(archive)
    rid = str(record['id'])
    created = int(record.get('created_clock', 0))
    touched = int(record.get('touched_clock', created))
    status = str(record.get('status', 'active'))
    blob = json.dumps(record, allow_nan=False)
    with archive.db:
        if archive.db.execute('SELECT 1 FROM discovered_relations WHERE id=?', (rid,)).fetchone() is None:
            cnt = int(archive.db.execute('SELECT COUNT(*) FROM discovered_relations').fetchone()[0])
            if cnt >= MAX_DISCOVERED_RELATIONS:
                victim = archive.db.execute(
                    'SELECT id FROM discovered_relations ORDER BY (status != "active") DESC, touched_clock ASC LIMIT 1'
                ).fetchone()
                if victim is not None:
                    archive.db.execute('DELETE FROM discovered_relations WHERE id=?', (victim[0],))
        archive.db.execute(
            'INSERT OR REPLACE INTO discovered_relations (id, created_clock, touched_clock, status, payload) '
            'VALUES (?, ?, ?, ?, ?)',
            (rid, created, touched, status, blob),
        )
    archive._discovered_relations_cache = None
    # Keep cached LifecoreStore + SQLite version store synchronized on direct _save_record calls
    from scripts.ib_local.lifecore_change import persist_lifecore_object

    store = getattr(archive, '_lifecore_store', None)
    ver = int(record.get('version', 1))
    cl = compile_discovered_record_to_dexec(record)
    lc = record_lifecycle_from_dict(record)
    if store is not None:
        obj = store.register(rid, cl, lifecycle=lc, version=ver, metadata=record)
    else:
        from scripts.ib_local.lifecore_exec import LifecoreObject

        obj = LifecoreObject(obj_id=rid, version=ver, closure=cl, lifecycle=lc, metadata=dict(record))
    persist_lifecore_object(archive, obj, clock=touched)


def even_tangent_features(model, source_enc: torch.Tensor) -> torch.Tensor:
    """Zero-parameter even quadratic-leading feature from long_predictor's input chart."""
    d_lat = source_enc.shape[-1]
    lp = getattr(model, 'long_predictor', None)
    if lp is not None and len(lp) > 0 and hasattr(lp[0], 'weight') and lp[0].weight.shape[1] >= d_lat:
        first = lp[0]
        w_ctx = first.weight[:, :d_lat].to(source_enc)
        bias = None if first.bias is None else first.bias.to(source_enc)
        h = F.linear(source_enc, w_ctx, bias)
    else:
        h = source_enc
    zeta = h * (torch.sigmoid(h) - 0.5)
    return F.normalize(zeta, dim=-1, eps=1e-6)


def _role_slices(d_lat: int, mod_w: int, even_w: int) -> dict[str, slice]:
    c_start = mod_w + even_w
    ce_start = c_start + COMP_WIDTH
    pm_start = ce_start + COMP_WIDTH
    return {
        'condition': slice(0, d_lat),
        'action': slice(d_lat, mod_w),
        'even_tangent': slice(mod_w, c_start),
        'composed_parents': slice(c_start, ce_start),
        'composed_even': slice(ce_start, pm_start),
        'parent_modulation': slice(pm_start, pm_start + 4 * d_lat),
    }


def _compose_features(
    base_feat: torch.Tensor,
    comp_buf: torch.Tensor,
    delta_total: torch.Tensor,
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
) -> torch.Tensor:
    """Append nonlinear parent coordinates plus aligned & cross-subspace parent modulations."""
    comp_even = comp_buf * (torch.sigmoid(comp_buf) - 0.5)
    g_vec = torch.tanh(delta_total)
    g_scalar = torch.tanh(comp_buf.sum(dim=-1, keepdim=True))
    act_delta = action_enc - source_enc
    p_cond_vec = F.normalize(g_vec * source_enc, dim=-1, eps=1e-6)
    p_act_vec = F.normalize(g_vec * act_delta, dim=-1, eps=1e-6)
    p_cond_cross = F.normalize(g_scalar * source_enc, dim=-1, eps=1e-6)
    p_act_cross = F.normalize(g_scalar * act_delta, dim=-1, eps=1e-6)
    return torch.cat(
        (base_feat, comp_buf, comp_even, p_cond_vec, p_act_vec, p_cond_cross, p_act_cross),
        dim=-1,
    )


def _scope_mask(psi: torch.Tensor, rec: dict) -> torch.Tensor:
    mu_in = psi.new_tensor(rec['mu_in']).reshape(1, -1)
    dim = mu_in.shape[-1]
    psi_sub = psi[:, :dim]
    diff = psi_sub - mu_in
    max_r2 = float(rec.get('max_radius_sq', 4.0))
    # Allow novel paraphrases/contexts near the active role cone while blocking distant regimes.
    in_scope = diff.square().sum(-1) <= max(1.0, max_r2 * 4.0)
    cos_min = float(rec.get('min_cos', -1.0))
    if cos_min > -0.99 and float(mu_in.norm()) > 1e-6:
        cos_sim = F.cosine_similarity(psi_sub, mu_in.expand_as(psi_sub), dim=-1)
        in_scope = in_scope & (cos_sim >= cos_min)
    for cut in rec.get('scope_cuts', ()):
        c = psi.new_tensor(cut['center']).reshape(1, -1)
        n = psi.new_tensor(cut['normal']).reshape(-1)
        signed = ((psi_sub[:, :len(n)] - c[:, :len(n)]) * n).sum(-1)
        in_scope = in_scope & (signed > 0.0)
    return in_scope


def record_lifecycle_from_dict(rec: dict):
    """Map a discovered_relations payload to the four orthogonal Lifecore axes."""
    from scripts.ib_local.lifecore_exec import LifecycleState, VersionRef

    raw_lc = rec.get('lifecycle')
    if isinstance(raw_lc, dict):
        return LifecycleState.from_dict(raw_lc)
    legacy_status = str(rec.get('status', 'active'))
    rev_count = int(rec.get('reversal_count', 0))
    cum_gain = float(rec.get('cumulative_post_gain', 0.0))
    post_uses = int(rec.get('post_uses', 0))
    if legacy_status == 'revoked' and rev_count >= 3:
        support = 'falsified'
    elif legacy_status == 'revoked' and (cum_gain < 0.0 or post_uses > 0):
        # Historical unverified negative-post-gain revocations preserved as zombie diagnostic, not falsified
        support = 'unverified_legacy_revoked'
    elif legacy_status == 'revoked':
        support = 'falsified'
    elif rec.get('scope_cuts'):
        support = 'scoped'
    else:
        support = 'supported'
    call_worth = 'deferred_uneconomical' if legacy_status in ('revoked', 'deferred') else 'callable'
    residency = 'warm' if legacy_status in ('revoked', 'deferred') else 'hot'
    refs = tuple(VersionRef(str(pid), 1, pin_mode='tracking') for pid in (rec.get('parent_ids') or ()))
    return LifecycleState(
        support_state=support,
        call_worth=call_worth,
        residency=residency,
        legacy_status=legacy_status,
        reversal_count=rev_count,
        parent_refs=refs,
    )


def compile_discovered_record_to_dexec(rec: dict):
    """Compile a legacy 6-slice record OR deserialize a native D_exec record into a ClosureVal."""
    from scripts.ib_local.lifecore_exec import (
        ClosureVal,
        Guard,
        Primitive,
        TensorTy,
        Value,
        Var,
        VersionRef,
        value_from_dict,
    )

    if rec.get('dexec_closure') is not None:
        raw_cl = rec['dexec_closure']
        return raw_cl if isinstance(raw_cl, ClosureVal) else value_from_dict(raw_cl)

    refs = tuple(VersionRef(str(pid), 1, pin_mode='tracking') for pid in (rec.get('parent_ids') or ()))
    rec_meta = {
        'id': str(rec['id']),
        'mu_in': list(rec['mu_in']),
        'u_in': rec['u_in'],
        'theta': rec['theta'],
        'b_out': list(rec['b_out']),
        'v_out': rec['v_out'],
        'max_radius_sq': float(rec.get('max_radius_sq', 4.0)),
        'min_cos': float(rec.get('min_cos', -1.0)),
        'scope_cuts': list(rec.get('scope_cuts', ())),
        'comp_slot': int(rec.get('comp_slot', -1)),
        'parent_ids': list(rec.get('parent_ids') or ()),
    }
    body = Guard(
        pred_term=Primitive('_disc_parents_ok', (Var('ctx'), Value(refs))),
        then_term=Primitive('_disc_eval_legacy', (Var('ctx'), Value(rec_meta))),
        else_term=Primitive('_disc_eval_masked', (Var('ctx'), Value(rec_meta))),
    )
    return ClosureVal(
        param='ctx',
        body=body,
        captured_env={'record_id': str(rec['id']), 'comp_slot': int(rec.get('comp_slot', -1))},
        version_refs=refs,
        obj_id=str(rec['id']),
        version=int(rec.get('version', 1)),
        param_ty=TensorTy(coord_version=1),
    )


def register_dexec_law(
    archive,
    obj_id: str,
    closure,
    *,
    lifecycle=None,
    created_clock: int = 0,
    touched_clock: int | None = None,
    metadata: dict | None = None,
) -> dict:
    """Persist a native higher-order D_exec ClosureVal into discovered_relations + lifecore_object_versions."""
    from scripts.ib_local.lifecore_exec import LifecycleState, value_to_dict

    lc = lifecycle or LifecycleState()
    if lc.support_state == 'falsified':
        status = 'revoked'
    elif lc.call_worth == 'deferred_uneconomical':
        status = 'deferred'
    else:
        status = 'active'
    rec = dict(metadata or {})
    rec.update(
        id=str(obj_id),
        version=int(closure.version),
        created_clock=int(created_clock),
        touched_clock=int(created_clock if touched_clock is None else touched_clock),
        status=status,
        lifecycle=lc.to_dict(),
        parent_ids=[r.obj_id for r in lc.parent_refs] if lc.parent_refs else [r.obj_id for r in closure.version_refs],
        dexec_closure=value_to_dict(closure),
    )
    _save_record(archive, rec)
    return rec


def run_discovered_dexec_fold(
    model,
    records: list[dict],
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
    *,
    exclude_id: str | None = None,
    write_policy: str = 'overwrite_zero_out_of_scope',
    strict_legacy_revocation: bool | None = None,
    return_all: bool = False,
):
    """Single shared D_exec BoundedLoop fold replacing duplicate matrix evaluators.

    Preserves the two explicitly verified legacy carry write policies:
      - 'overwrite_zero_out_of_scope': evaluate_relations writes coords * mask to comp_buf
      - 'skip_out_of_scope': propose_unknown_binding leaves comp_buf untouched when out of scope
    while executing native D_exec ClosureVals with 4-axis lifecycle, selective cache
    invalidation, single shared Budget, and PINNED/TRACKING resolution.
    """
    from scripts.ib_local.lifecore_change import get_lifecore_store
    from scripts.ib_local.lifecore_exec import (
        Apply,
        BoundedLoop,
        Budget,
        Lambda,
        LifecoreStore,
        OutcomeStatus,
        Primitive,
        PrimitiveRegistry,
        Value,
        Var,
        WeightedDist,
        eval_term,
    )

    # S02 default: 4-axis lifecycle distinguishes truth falsification from economic deferral
    if strict_legacy_revocation is None:
        strict_legacy_revocation = bool(getattr(model, 'strict_legacy_revocation', False))

    f_mod = relation_features(model, source_enc, action_enc)
    f_even = even_tangent_features(model, source_enc)
    base_feat = torch.cat((f_mod, f_even), dim=-1)
    n, d_lat = source_enc.shape
    comp_buf = source_enc.new_zeros((n, COMP_WIDTH))
    delta_total = torch.zeros_like(source_enc)

    archive = getattr(model, '_causal_archive', None)
    if archive is not None and exclude_id is None:
        store = get_lifecore_store(archive, discovered_records=records)
        for r in records:
            rid = str(r['id'])
            existing = store.records.get(rid)
            r_ver = int(r.get('version', 1))
            if existing is not None and int(existing.version) > r_ver:
                # Never overwrite a newer committed store head with a stale in-memory record copy
                continue
            r_sig = (r_ver, str(r.get('status', 'active')), len(r.get('scope_cuts', ())), int(r.get('touched_clock', 0)))
            e_sig = (
                None
                if existing is None
                else (
                    int(existing.version),
                    str(existing.metadata.get('status', 'active')),
                    len(existing.metadata.get('scope_cuts', ())),
                    int(existing.metadata.get('touched_clock', 0)),
                )
            )
            if existing is None or r_sig != e_sig:
                store.register(
                    rid,
                    compile_discovered_record_to_dexec(r),
                    lifecycle=record_lifecycle_from_dict(r),
                    version=r_ver,
                    metadata=r,
                )
    else:
        store = LifecoreStore()
        all_store_recs = _load_records(archive, active_only=False) if archive is not None else []
        seen_ids = set()
        for r in (*all_store_recs, *records):
            rid = str(r['id'])
            if exclude_id is not None and rid == exclude_id:
                continue
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            store.register(
                rid,
                compile_discovered_record_to_dexec(r),
                lifecycle=record_lifecycle_from_dict(r),
                version=int(r.get('version', 1)),
                metadata=r,
            )

    filtered = [r for r in records if exclude_id is None or r['id'] != exclude_id]
    traces: list[dict] = []

    reg = PrimitiveRegistry()
    reg.register(
        '_disc_parents_ok',
        lambda ctx, parent_refs: all(
            store.resolve(ref, strict_legacy_revocation=strict_legacy_revocation)[1] == OutcomeStatus.OK
            for ref in parent_refs
        ),
    )

    def _eval_legacy_rec(ctx, rec_meta, *, masked: bool):
        psi = ctx['psi']
        if masked:
            in_scope = torch.zeros(n, device=psi.device, dtype=torch.bool)
        else:
            in_scope = _scope_mask(psi, rec_meta)
        rid = str(rec_meta['id'])
        obj = store.records.get(rid)
        cache_key = (str(psi.device), str(psi.dtype))
        cached = obj.compiled_cache.get(cache_key) if obj is not None else None
        if cached is None:
            tensors = (
                psi.new_tensor(rec_meta['mu_in']).reshape(1, -1),
                psi.new_tensor(rec_meta['u_in']),
                psi.new_tensor(rec_meta['theta']),
                psi.new_tensor(rec_meta['b_out']).reshape(1, -1),
                psi.new_tensor(rec_meta['v_out']),
            )
            if obj is not None:
                obj.compiled_cache[cache_key] = tensors
        else:
            tensors = cached
        mu_in, u_in, theta, b_out, v_out = tensors
        z = (psi[:, :mu_in.shape[-1]] - mu_in) @ u_in
        coords = z @ theta + b_out
        mask_f = in_scope[:, None].to(source_enc.dtype)
        shift = (coords @ v_out.T) * mask_f
        coords_masked = coords * mask_f
        return {
            'record': rec_meta,
            'psi': psi,
            'in_scope': in_scope,
            'shift': shift,
            'coords': coords,
            'coords_masked': coords_masked,
            'comp_slot': int(rec_meta.get('comp_slot', -1)),
        }

    reg.register('_disc_eval_legacy', lambda ctx, rec_meta: _eval_legacy_rec(ctx, rec_meta, masked=False))
    reg.register('_disc_eval_masked', lambda ctx, rec_meta: _eval_legacy_rec(ctx, rec_meta, masked=True))

    fold_budget = Budget(max_steps=max(256, len(filtered) * 16 + 64))

    def _zero_comp_slot(buf: torch.Tensor, slot: int) -> torch.Tensor:
        if write_policy == 'overwrite_zero_out_of_scope' and 0 <= slot < COMP_WIDTH:
            r_dim = min(COMP_RANK, COMP_WIDTH - slot)
            if r_dim > 0:
                buf = buf.clone()
                buf[:, slot:slot + r_dim] = 0.0
        return buf

    def _fold_step(acc, rec):
        cur_comp, cur_delta = acc['comp_buf'], acc['delta_total']
        psi = _compose_features(base_feat, cur_comp, cur_delta, source_enc, action_enc)
        ctx = {
            'source_enc': source_enc,
            'action_enc': action_enc,
            'psi': psi,
            'comp_buf': cur_comp,
            'delta_total': cur_delta,
        }
        rid = str(rec['id'])
        obj = store.records[rid]
        cl = obj.closure
        comp_slot = int(rec.get('comp_slot', cl.captured_env.get('comp_slot', -1)))
        # Skip economically deferred or locally falsified rules without corrupting comp_buf
        if obj.lifecycle.call_worth == 'deferred_uneconomical' or obj.lifecycle.support_state == 'falsified':
            shift = torch.zeros_like(source_enc)
            in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
            cur_comp = _zero_comp_slot(cur_comp, comp_slot)
            out_dict = {'record': rec, 'psi': psi, 'in_scope': in_scope, 'shift': shift, 'status': OutcomeStatus.FALSIFIED_PREMISE}
        else:
            step_res = eval_term(
                Apply(Value(cl), Var('ctx')),
                {'ctx': ctx},
                primitives=reg,
                store=store,
                budget=fold_budget,
                strict_legacy_revocation=strict_legacy_revocation,
                _is_root=False,
            )
            if step_res.status == OutcomeStatus.FALSIFIED_PREMISE:
                shift = torch.zeros_like(source_enc)
                in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                cur_comp = _zero_comp_slot(cur_comp, comp_slot)
                out_dict = {'record': rec, 'psi': psi, 'in_scope': in_scope, 'shift': shift, 'status': step_res.status}
            elif step_res.status != OutcomeStatus.OK:
                shift = torch.zeros_like(source_enc)
                in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                cur_comp = _zero_comp_slot(cur_comp, comp_slot)
                out_dict = {'record': rec, 'psi': psi, 'in_scope': in_scope, 'shift': shift, 'status': step_res.status}
                if step_res.status == OutcomeStatus.OPEN_PREMISE and isinstance(step_res.outcome, dict):
                    out_dict['open_premise'] = step_res.outcome
            elif isinstance(step_res.outcome, dict) and 'shift' in step_res.outcome:
                out_dict = dict(step_res.outcome)
                shift = out_dict['shift']
                in_scope = out_dict.get('in_scope', torch.ones(n, device=source_enc.device, dtype=torch.bool))
                comp_slot = int(out_dict.get('comp_slot', comp_slot))
                coords_m = out_dict.get('coords_masked')
                if coords_m is not None and 0 <= comp_slot < COMP_WIDTH:
                    r_dim = min(COMP_RANK, coords_m.shape[-1])
                    if comp_slot + r_dim <= COMP_WIDTH:
                        if write_policy == 'overwrite_zero_out_of_scope':
                            cur_comp = cur_comp.clone()
                            cur_comp[:, comp_slot:comp_slot + r_dim] = coords_m[:, :r_dim]
                        elif bool(in_scope.any().item()):
                            cur_comp = cur_comp.clone()
                            cur_coords = out_dict.get('coords', coords_m)
                            cur_comp[:, comp_slot:comp_slot + r_dim] = torch.where(
                                in_scope[:, None],
                                cur_coords[:, :r_dim],
                                cur_comp[:, comp_slot:comp_slot + r_dim],
                            )
            elif isinstance(step_res.outcome, WeightedDist):
                exp_val = step_res.outcome.expectation()
                if torch.is_tensor(exp_val):
                    shift = exp_val.to(source_enc)
                    if shift.ndim == 1:
                        shift = shift.unsqueeze(0).expand_as(source_enc)
                    in_scope = shift.abs().sum(dim=-1) > 0.0
                else:
                    shift = torch.zeros_like(source_enc)
                    in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                out_dict = {
                    'record': rec,
                    'psi': psi,
                    'in_scope': in_scope,
                    'shift': shift,
                    'native_dexec': True,
                    'defect_mass': step_res.outcome.defect_mass,
                }
            elif torch.is_tensor(step_res.outcome):
                shift = step_res.outcome.to(source_enc)
                if shift.ndim == 1:
                    shift = shift.unsqueeze(0).expand_as(source_enc)
                in_scope = shift.abs().sum(dim=-1) > 0.0
                out_dict = {'record': rec, 'psi': psi, 'in_scope': in_scope, 'shift': shift, 'native_dexec': True}
            else:
                shift = torch.zeros_like(source_enc)
                in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                cur_comp = _zero_comp_slot(cur_comp, comp_slot)
                out_dict = {'record': rec, 'psi': psi, 'in_scope': in_scope, 'shift': shift, 'raw_outcome': step_res.outcome}

        if return_all:
            trace_entry = dict(
                record=rec,
                psi=psi,
                in_scope=in_scope,
                shift=shift,
                prior_delta=cur_delta.clone(),
                status=out_dict.get('status', OutcomeStatus.OK),
            )
            if 'open_premise' in out_dict:
                trace_entry['open_premise'] = out_dict['open_premise']
            traces.append(trace_entry)
        return {'comp_buf': cur_comp, 'delta_total': cur_delta + shift}

    reg.register('_disc_fold_step', lambda pair: _fold_step(pair[0], pair[1]))
    loop_term = BoundedLoop(
        step_lambda=Lambda('acc_item', Primitive('_disc_fold_step', (Var('acc_item'),))),
        init_term=Value({'comp_buf': comp_buf, 'delta_total': delta_total}),
        items_term=Value(filtered),
        max_steps=max(64, len(filtered) + 8),
    )
    fold_res = eval_term(
        loop_term,
        {},
        primitives=reg,
        store=store,
        budget=fold_budget,
        strict_legacy_revocation=strict_legacy_revocation,
    )
    final_acc = fold_res.outcome
    comp_buf = final_acc['comp_buf']
    delta_total = final_acc['delta_total']
    if return_all:
        psi_next = _compose_features(base_feat, comp_buf, delta_total, source_enc, action_enc)
        return delta_total, psi_next, f_mod.shape[-1], f_even.shape[-1], traces
    return delta_total


def evaluate_relations(
    model,
    records: list[dict],
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
    *,
    exclude_id: str | None = None,
    return_all: bool = False,
):
    """Execute active legacy and native D_exec discovered relations through ONE BoundedLoop fold."""
    return run_discovered_dexec_fold(
        model,
        records,
        source_enc,
        action_enc,
        exclude_id=exclude_id,
        write_policy='overwrite_zero_out_of_scope',
        return_all=return_all,
    )


@torch.no_grad()
def predict_discovered(model, archive, source_enc: torch.Tensor, action_enc: torch.Tensor, *,
                       exclude_id: str | None = None) -> torch.Tensor:
    if getattr(model, '_isolate_discovered_relations', False) or archive is None or source_enc.numel() == 0:
        return torch.zeros_like(source_enc)
    records = _load_records(archive, active_only=True)
    if not records:
        return torch.zeros_like(source_enc)
    return evaluate_relations(model, records, source_enc, action_enc, exclude_id=exclude_id)


def _body_mother_prior(model, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    prior = model.long_predictor(torch.cat((s, a), -1))
    return prior + model.mother_from_boundary(prior)


def _recent_valid_episodes(archive, limit: int = 24) -> list[dict]:
    """Read recent valid unmerged (s, a, mother) episodes from SQLite without scanning full table."""
    rows = archive.db.execute(
        'SELECT id, payload FROM episodes ORDER BY id DESC LIMIT ?',
        (int(limit * 3),),
    ).fetchall()
    valid = []
    for eid, blob in rows:
        data = archive._unpack(blob)
        if int(data['count']) == 1 and bool(data['mother_valid']) and int(data['mother_stamp']) == int(data['last_write']):
            valid.append(dict(
                episode_id=int(eid),
                source=data['source'],
                action=data['action'],
                mother_next=data['mother_next'],
            ))
            if len(valid) >= limit:
                break
    valid.reverse()
    return valid


def _fit_candidate_svd(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    psi_val: torch.Tensor,
    r_val: torch.Tensor,
    role_slices: dict[str, slice],
    active_parent_ids: list[str],
    *,
    ridge: float = 0.25,
    noise_prior: torch.Tensor | None = None,
) -> dict | None:
    """Fit block-structured shrinkage cross-covariance SVD and compete hypotheses prequentially."""
    n_tr, d_lat = r_tr.shape
    n_val = len(r_val)
    if n_tr < 4 or n_val < 2:
        return None
    psi_tr64 = psi_tr.double()
    r_tr64 = r_tr.double()
    psi_val64 = psi_val.double()
    r_val64 = r_val.double()
    prior64 = (torch.ones(d_lat, device=r_tr.device, dtype=torch.float64)
               if noise_prior is None else noise_prior.detach().double().reshape(d_lat))

    mu_in = psi_tr64.mean(dim=0)
    x_full_tr = psi_tr64 - mu_in
    x_full_va = psi_val64 - mu_in
    r_bar = r_tr64.mean(dim=0)
    y_tr = r_tr64 - r_bar
    d_in = x_full_tr.shape[1]

    sigma2_without = (prior64 + 0.5 * r_tr64.square().sum(0)) / (1.0 + n_tr / 2.0)
    df_tr = 2.0 * (1.0 + n_tr / 2.0)
    base_dist = dict(
        mean=torch.zeros_like(r_val64),
        scale2=((1.0 + 1.0 / n_tr) * sigma2_without)[None, :].expand_as(r_val64),
        df=df_tr,
    )
    ll_without = log_score(base_dist, r_val64)
    mse_without = float(r_val64.square().mean().item())

    hypotheses: list[tuple[str, ...]] = [
        ('condition', 'action', 'even_tangent'),
        ('condition', 'action'),
        ('action',),
        ('even_tangent',),
    ]
    if active_parent_ids:
        hypotheses.extend([
            ('composed_parents', 'composed_even'),
            ('composed_parents', 'composed_even', 'parent_modulation'),
            ('condition', 'action', 'composed_parents', 'composed_even', 'parent_modulation'),
        ])
    hyp_penalty = math.log(max(1, len(hypotheses)))

    best = None
    for h_roles in hypotheses:
        col_indices = []
        for rn in h_roles:
            sl = role_slices[rn]
            col_indices.extend(range(sl.start, sl.stop))
        if not col_indices:
            continue
        idx_t = torch.tensor(col_indices, device=psi_tr64.device, dtype=torch.long)
        x_tr = x_full_tr[:, idx_t]
        if float(x_tr.abs().max().item()) < 1e-8:
            continue
        x_val = x_full_va[:, idx_t]
        tr_var = float(x_tr.square().sum().item()) / max(1, n_tr)
        ux, sx, vhx = torch.linalg.svd(x_tr, full_matrices=False)
        for mult in (0.05, 0.25, 1.0, 4.0, 16.0):
            lam = max(ridge, mult * tr_var)
            inv_std = (sx.square() + lam).sqrt()
            filt = sx / inv_std
            proj_y = (ux.T @ y_tr) * filt[:, None]
            u_c, _, vh_c = torch.linalg.svd(proj_y, full_matrices=False)
            for rank in (1, 2):
                if rank > min(u_c.shape[1], vh_c.shape[0]):
                    continue
                u_sub = vhx.T @ ((filt[:, None] / inv_std[:, None]) * u_c[:, :rank])
                if float(u_sub.norm().item()) < 1e-10:
                    continue
                u_orth_sub, _ = torch.linalg.qr(u_sub, mode='reduced')
                v_orth = vh_c[:rank].T  # [d_lat, rank]

                z_tr = x_tr @ u_orth_sub  # [n_tr, rank]
                y_proj = r_tr64 @ v_orth  # [n_tr, rank]
                b_out = r_bar @ v_orth  # [rank]
                y_centered = y_proj - b_out[None, :]
                z_lam = (max(ridge, float(z_tr.square().sum().item()) / max(1, n_tr * rank))
                         if n_tr >= 16 else ridge)
                z_gram = z_tr.T @ z_tr + z_lam * torch.eye(rank, device=z_tr.device, dtype=torch.float64)
                theta = torch.linalg.solve(z_gram, z_tr.T @ y_centered)

                pred_tr = (z_tr @ theta + b_out[None, :]) @ v_orth.T
                res_tr = r_tr64 - pred_tr
                sigma2_with = (prior64 + 0.5 * res_tr.square().sum(0)) / (1.0 + n_tr / 2.0)

                z_val = x_val @ u_orth_sub
                pred_val = (z_val @ theta + b_out[None, :]) @ v_orth.T
                z_inv = torch.linalg.inv(z_gram)
                lev_val = ((z_val @ z_inv) * z_val).sum(-1).clamp_min(0.0)
                dist_with = dict(
                    mean=pred_val,
                    scale2=(1.0 + lev_val[:, None]) * sigma2_with[None, :],
                    df=df_tr,
                )
                ll_with = log_score(dist_with, r_val64)
                mse_with = float((r_val64 - pred_val).square().mean().item())
                gain = float((ll_with - ll_without).mean().item())
                mdl_threshold = (rank * math.log(1.0 + n_tr)) / max(1.0, float(d_lat * n_val))
                improved_count = int(torch.count_nonzero(ll_with > ll_without).item())
                if gain <= mdl_threshold or improved_count < min(2, n_val) or mse_with >= mse_without:
                    continue
                score = gain - mdl_threshold
                if best is None or score > best['selection_score']:
                    u_orth = psi_tr64.new_zeros((d_in, rank))
                    u_orth[idx_t, :] = u_orth_sub
                    dist_sq = x_full_tr.square().sum(-1)
                    cos_vals = F.cosine_similarity(psi_tr64, mu_in[None, :].expand_as(psi_tr64), dim=-1)
                    supported_roles = list(h_roles)
                    uses_parent = any(
                        r in supported_roles for r in ('composed_parents', 'composed_even', 'parent_modulation')
                    )
                    if uses_parent and 'composed_parents' not in supported_roles:
                        supported_roles.append('composed_parents')
                    best = dict(
                        selection_score=score,
                        rank=rank,
                        supported_roles=supported_roles,
                        parent_ids=(list(active_parent_ids) if uses_parent else []),
                        mu_in=mu_in.float().cpu().tolist(),
                        u_in=u_orth.float().cpu().tolist(),
                        theta=theta.float().cpu().tolist(),
                        b_out=b_out.float().cpu().tolist(),
                        v_out=v_orth.float().cpu().tolist(),
                        max_radius_sq=float(dist_sq.max().item()),
                        min_cos=float(min(0.05, float(cos_vals.min().item()) - 0.15)),
                        val_log_score_gain=gain,
                        mdl_threshold=mdl_threshold,
                        val_mse_before=mse_without,
                        val_mse_after=mse_with,
                        improved_val_count=improved_count,
                        val_count=n_val,
                        train_count=n_tr,
                        action_center=None,
                        action_probe_delta=None,
                    )
    return best


def _next_comp_slot(records: list[dict]) -> int:
    used = {int(r.get('comp_slot', -1)) for r in records if int(r.get('comp_slot', -1)) >= 0}
    for slot in range(0, COMP_WIDTH, COMP_RANK):
        if slot not in used:
            return slot
    if not records:
        return 0
    return int(records[0].get('comp_slot', 0))


@torch.no_grad()
def propose_and_validate(
    engine,
    episodes: list[dict] | None = None,
    *,
    participant_id: str = 'mother',
    ridge: float = 0.25,
) -> dict | None:
    """Propose and prequentially validate a new relation on deflated cross-context residuals."""
    t0 = time.perf_counter()
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return None
    ensure_tables(archive)
    if episodes is None:
        episodes = _recent_valid_episodes(archive, limit=64)
    if len(episodes) < 6:
        return None

    dev = model.encoder.weight.device
    dt = model.encoder.weight.dtype
    s_raw = torch.stack([torch.as_tensor(e['source'], device=dev, dtype=dt).reshape(-1) for e in episodes])
    a_raw = torch.stack([torch.as_tensor(e['action'], device=dev, dtype=dt).reshape(-1) for e in episodes])
    y_raw = torch.stack([torch.as_tensor(e['mother_next'], device=dev, dtype=dt).reshape(-1) for e in episodes])

    s = model.encoder(s_raw)
    a = model.encoder(a_raw)
    y = model.encoder(y_raw)
    prior_body = _body_mother_prior(model, s, a)

    records = _load_records(archive, active_only=True)
    delta_prev, psi_all, mod_w, even_w, traces = evaluate_relations(model, records, s, a, return_all=True)
    r_net = y - prior_body - delta_prev

    # Split oldest ~2/3 vs newest ~1/3, ensuring validation has >= 2 distinct contexts if available.
    split = max(4, (len(episodes) * 2) // 3)
    if split > len(episodes) - 2:
        split = len(episodes) - 2
    s_tr_n = F.normalize(s[:split], dim=-1, eps=1e-6)
    val_indices = []
    for j in range(split, len(episodes)):
        max_cos = float((s_tr_n @ F.normalize(s[j:j + 1], dim=-1, eps=1e-6).T).max().item())
        if max_cos < 0.995:
            val_indices.append(j)
    if len(val_indices) < 2:
        val_indices = list(range(split, len(episodes)))
    train_indices = [i for i in range(len(episodes)) if i not in set(val_indices)]
    if len(train_indices) < 4 or len(val_indices) < 2:
        return None

    tr_idx = torch.tensor(train_indices, device=dev, dtype=torch.long)
    va_idx = torch.tensor(val_indices, device=dev, dtype=torch.long)
    d_lat = s.shape[-1]
    role_slices = _role_slices(d_lat, mod_w, even_w)
    parent_ids = [
        tr['record']['id'] for tr in traces
        if int(tr['record'].get('comp_slot', -1)) >= 0 and bool(tr['in_scope'][tr_idx].any())
    ]
    noise_prior = (model.relation_basis.noise(mother=True)
                   if hasattr(model, 'relation_basis') else None)

    cand = _fit_candidate_svd(
        psi_all[tr_idx], r_net[tr_idx],
        psi_all[va_idx], r_net[va_idx],
        role_slices, parent_ids, ridge=ridge, noise_prior=noise_prior,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if cand is None:
        return None

    counter = int(archive._meta('next_discovered_relation_id', 1))
    rid = f'disc_rel:{counter}'
    clock = int(model.memory.clock)
    comp_slot = _next_comp_slot(records)
    # Construct a canonical action perturbation aligned with the discovered input subspace.
    deltas = (a_raw[tr_idx] - s_raw[tr_idx]).detach()
    best_delta = deltas[int(deltas.norm(dim=-1).argmax())] if len(deltas) else torch.zeros_like(s_raw[0])
    record = dict(
        id=rid,
        created_clock=clock,
        touched_clock=clock,
        status='active',
        participant_id=str(participant_id),
        comp_slot=comp_slot,
        scope_cuts=[],
        reversal_count=0,
        cumulative_post_gain=0.0,
        discovery_ms=float(elapsed_ms),
        anchor_episode=episodes[-1]['episode_id'],
        action_probe_delta=best_delta.float().cpu().tolist(),
        **{k: v for k, v in cand.items() if k not in ('action_center', 'action_probe_delta', 'selection_score')},
    )
    archive._set_meta('next_discovered_relation_id', counter + 1)
    _save_record(archive, record)
    return record


@torch.no_grad()
def observe_consequence(engine, source_raw: torch.Tensor, action_raw: torch.Tensor,
                      outcome_raw: torch.Tensor) -> list[dict]:
    """Verify active discovered relations (both legacy & native D_exec) via persisted learner closures."""
    from scripts.ib_local.lifecore_change import (
        CONSEQUENCE_LEARNER_ID,
        commit_lifecore_change,
        get_lifecore_store,
        run_learner_closure,
    )

    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return []
    records = _load_records(archive, active_only=True)
    if not records:
        return []
    s = model.encoder(source_raw.reshape(1, -1))
    a = model.encoder(action_raw.reshape(1, -1))
    y = model.encoder(outcome_raw.reshape(1, -1))
    prior_body = _body_mother_prior(model, s, a)
    _, _, _, _, traces = evaluate_relations(model, records, s, a, return_all=True)

    store = get_lifecore_store(archive, discovered_records=records)
    strict_legacy = bool(getattr(model, 'strict_legacy_revocation', False))
    events: list[dict] = []
    clock = int(model.memory.clock)
    for item in traces:
        if not bool(item['in_scope'][0].item()):
            continue
        rec = dict(item['record'])
        rid = str(rec['id'])
        shift = item['shift'][0]
        shift_norm2 = float(shift.square().sum().item())
        if shift_norm2 <= 1e-6:
            continue
        r0 = (y - prior_body - item['prior_delta'])[0]
        proj = float((r0 * shift).sum().item())
        err_before = float(r0.square().mean().item())
        err_after = float((r0 - shift).square().mean().item())
        gain = err_before - err_after
        rec['post_uses'] = int(rec.get('post_uses', 0)) + 1
        rec['cumulative_post_gain'] = float(rec.get('cumulative_post_gain', 0.0)) + gain
        rec['touched_clock'] = clock
        if gain > 0.0:
            rec['last_good_sa'] = torch.cat((s[0], a[0]), dim=-1).detach().cpu().tolist()

        has_mu_in = 'mu_in' in rec and rec['mu_in'] is not None
        center_list = None
        normal_list = None
        if has_mu_in:
            psi_star = item['psi'][0].detach().cpu()
            dim = len(rec['mu_in'])
            psi_sub = psi_star[:dim]
            mu_sup = torch.tensor(rec['mu_in'], dtype=psi_sub.dtype)
            diff = mu_sup - psi_sub
            norm_d = float(diff.norm().item())
            if norm_d > 1e-6:
                center_list = (0.5 * (psi_sub + mu_sup)).tolist()
                normal_list = (diff / norm_d).tolist()
        else:
            x_bad = torch.cat((s[0], a[0]), dim=-1).detach().cpu()
            if 'last_good_sa' in rec:
                anchor = torch.tensor(rec['last_good_sa'], dtype=x_bad.dtype)
            else:
                anchor = torch.zeros_like(x_bad)
            diff = anchor - x_bad
            norm_d = float(diff.norm().item())
            if norm_d <= 1e-6:
                diff = -torch.ones_like(x_bad)
                norm_d = float(diff.norm().item())
            if norm_d > 1e-6:
                center_list = (0.5 * (x_bad + anchor)).tolist()
                normal_list = (diff / norm_d).tolist()

        # Persist counters before applying structural / lifecycle edits
        _save_record(archive, rec)

        cur_obj = store.records.get(rid)
        cur_ver = int(cur_obj.version) if cur_obj is not None else int(rec.get('version', 1))
        cur_lc = cur_obj.lifecycle if cur_obj is not None else record_lifecycle_from_dict(rec)
        obs = {
            'target_id': rid,
            'source_version': cur_ver,
            'clock': clock,
            'proj': proj,
            'shift_norm2': shift_norm2,
            'gain': gain,
            'post_uses': rec['post_uses'],
            'cumulative_post_gain': rec['cumulative_post_gain'],
            'mse_gain_val': float(rec.get('val_mse_before', 0.0)) - float(rec.get('val_mse_after', 0.0)),
            'reversal_count': int(cur_lc.reversal_count),
            'support_state': cur_lc.support_state,
            'status': str(rec.get('status', 'active')),
            'strict_legacy_revocation': strict_legacy,
            'has_mu_in': has_mu_in,
            'has_dexec_closure': bool(rec.get('dexec_closure') is not None),
            'center': center_list,
            'normal': normal_list,
        }
        edit, learner_obj = run_learner_closure(
            store,
            CONSEQUENCE_LEARNER_ID,
            obs,
            strict_legacy_revocation=strict_legacy,
        )
        if edit is not None:
            new_obj = commit_lifecore_change(
                archive,
                store,
                edit,
                clock=clock,
                learner_id=None if learner_obj is None else learner_obj.obj_id,
                learner_version=None if learner_obj is None else learner_obj.version,
                outcome_info={
                    'proj': proj,
                    'gain': gain,
                    'post_uses': rec['post_uses'],
                    'cumulative_post_gain': rec['cumulative_post_gain'],
                },
            )
            ev_name = str(edit.payload.get('event_name', edit.edit_kind))
            ev_status = str(edit.payload.get('status', 'revoked' if new_obj.lifecycle.support_state == 'falsified' else ('deferred' if new_obj.lifecycle.call_worth == 'deferred_uneconomical' else 'active')))
            ev = dict(
                id=rid,
                event=ev_name,
                status=ev_status,
                support_state=new_obj.lifecycle.support_state,
                call_worth=new_obj.lifecycle.call_worth,
                version=int(new_obj.version),
                reversal_count=int(new_obj.lifecycle.reversal_count),
                post_uses=rec['post_uses'],
                cumulative_post_gain=rec['cumulative_post_gain'],
            )
            events.append(ev)
    return events


@torch.no_grad()
def propose_unknown_binding(engine, source_raw: torch.Tensor, anchor: str, *,
                            participant_id: str = 'mother') -> dict | None:
    """Derive highest-impact or open-premise unknown binding directly from unified D_exec trace."""
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return None
    records = _load_records(archive, active_only=True)
    if not records:
        return None
    s_raw = source_raw.reshape(1, -1)
    s_enc = model.encoder(s_raw)
    _, _, _, _, traces = run_discovered_dexec_fold(
        model,
        records,
        s_enc,
        s_enc,
        write_policy='skip_out_of_scope',
        return_all=True,
    )

    best_rec = None
    best_score = 0.0
    open_candidate = None
    for item in traces:
        if bool(item['in_scope'][0].item()):
            mag = float(item['shift'][0].norm().item())
            if mag > best_score:
                best_score = mag
                best_rec = item['record']
        elif open_candidate is None and isinstance(item.get('open_premise'), dict):
            open_candidate = (item['record'], item['open_premise'])

    if best_rec is None and open_candidate is None:
        return None
    if best_rec is None and open_candidate is not None:
        best_rec, op_info = open_candidate
        raw_port = str(op_info.get('port') or Port.MOTHER.value)
        try:
            role_port = Port(raw_port)
        except ValueError:
            role_port = Port.MOTHER
        return dict(
            role=role_port,
            source=s_raw,
            action=s_raw,
            target=None,
            anchor=str(anchor),
            participant_id=str(best_rec.get('participant_id', participant_id) or participant_id),
            discovered_relation_id=best_rec['id'],
            parent_discovered_ids=list(best_rec.get('parent_ids', ())),
            open_var=op_info.get('open_var'),
        )
    if 'action' in best_rec.get('supported_roles', ()) and best_rec.get('action_probe_delta') is not None:
        delta_a = s_raw.new_tensor(best_rec['action_probe_delta']).reshape_as(s_raw)
        action_probe = s_raw + delta_a
    else:
        action_probe = s_raw
    return dict(
        role=Port.MOTHER,
        source=s_raw,
        action=action_probe,
        target=None,
        anchor=str(anchor),
        participant_id=str(best_rec.get('participant_id', participant_id) or participant_id),
        discovered_relation_id=best_rec['id'],
        parent_discovered_ids=list(best_rec.get('parent_ids', ())),
    )
