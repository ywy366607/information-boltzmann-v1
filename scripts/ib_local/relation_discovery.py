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
    from scripts.ib_local.lifecore_change import canonical_lifecore, get_lifecore_store

    if canonical_lifecore(archive):
        store = get_lifecore_store(archive, include_warm=(not active_only))
        out = []
        for rid, obj in store.records.items():
            if not rid.startswith("disc_rel:"):
                continue
            lc = obj.lifecycle
            if lc.support_state == "falsified" or lc.legacy_status == "revoked":
                status = "revoked"
            elif lc.call_worth == "deferred_uneconomical":
                status = "deferred"
            else:
                status = "active"
            if active_only and status != "active":
                continue
            rec = dict(obj.metadata, id=rid, version=obj.version, status=status,
                       lifecycle=lc.to_dict(), dexec_closure=obj.closure)
            usage = store.usage_stats.get(rid, {})
            for key in ("post_uses", "cumulative_post_gain", "last_good_sa", "touched_clock"):
                if key in usage:
                    rec[key] = usage[key]
            out.append(rec)
        return sorted(out, key=lambda r: (int(r.get("created_clock", 0)), str(r["id"])))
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


def _save_record(archive, record: dict, *, next_id: int | None = None) -> None:
    from scripts.ib_local.lifecore_change import (
        canonical_lifecore, get_lifecore_store, persist_lifecore_object, update_lifecore_usage,
    )

    if canonical_lifecore(archive):
        from scripts.ib_local.lifecore_exec import LifecoreObject

        store = get_lifecore_store(archive)
        rid, ver = str(record["id"]), int(record.get("version", 1))
        uid = store.ensure_uid(rid)
        metadata = dict(record, lifecore_uid=uid)
        metadata.pop("dexec_closure", None)
        cl = compile_discovered_record_to_dexec(record)
        lc = record_lifecycle_from_dict(record)
        obj = LifecoreObject(rid, ver, cl, lc, metadata)
        with archive.db:
            if next_id is not None:
                archive._set_meta("next_discovered_relation_id", next_id)
            if not persist_lifecore_object(archive, obj, clock=int(record.get("touched_clock", 0))):
                raise RuntimeError(f"cannot persist discovered law {rid}")
        store.register(rid, cl, lifecycle=lc, version=ver, metadata=metadata)
        return

    ensure_tables(archive)
    rid = str(record['id'])
    created = int(record.get('created_clock', 0))
    touched = int(record.get('touched_clock', created))
    status = str(record.get('status', 'active'))
    blob = json.dumps(record, allow_nan=False)
    with archive.db:
        if next_id is not None:
            archive._set_meta("next_discovered_relation_id", next_id)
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
    store = getattr(archive, '_lifecore_store', None)
    ver = int(record.get('version', 1))
    cl = compile_discovered_record_to_dexec(record)
    lc = record_lifecycle_from_dict(record)
    if store is not None:
        prev_hist = store.history.get((rid, ver))
        if prev_hist is not None:
            from scripts.ib_local.lifecore_exec import _semantic_snapshot_key

            if _semantic_snapshot_key(prev_hist.closure, prev_hist.lifecycle) != _semantic_snapshot_key(cl, lc):
                head = store.records.get(rid)
                ver = int(head.version if head is not None else ver) + 1
                record['version'] = ver
                cl = compile_discovered_record_to_dexec(record)
                blob2 = json.dumps(record, allow_nan=False)
                with archive.db:
                    archive.db.execute(
                        'UPDATE discovered_relations SET payload=? WHERE id=?',
                        (blob2, rid),
                    )
                archive._discovered_relations_cache = None
        obj = store.register(rid, cl, lifecycle=lc, version=ver, metadata=record)
    else:
        from scripts.ib_local.lifecore_exec import LifecoreObject

        obj = LifecoreObject(obj_id=rid, version=ver, closure=cl, lifecycle=lc, metadata=dict(record))
    persist_lifecore_object(archive, obj, clock=touched)
    if 'post_uses' in record or 'cumulative_post_gain' in record:
        update_lifecore_usage(
            archive,
            store,
            rid,
            clock=touched,
            post_uses=int(record.get('post_uses', 0)),
            cumulative_post_gain=float(record.get('cumulative_post_gain', 0.0)),
        )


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

    legacy_status = str(rec.get('status', 'active'))
    raw_lc = rec.get('lifecycle')
    if isinstance(raw_lc, dict):
        parsed = LifecycleState.from_dict(raw_lc)
        # Honor direct legacy status mutations (e.g. 'revoked' transition) when explicit
        if legacy_status != 'revoked' or parsed.legacy_status == 'revoked':
            return parsed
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
    """Compile a legacy 6-slice record OR deserialize a native D_exec record into a pure D_exec ClosureVal."""
    from scripts.ib_local.lifecore_exec import (
        Bind,
        ClosureVal,
        Guard,
        Pair,
        PortValTy,
        Primitive,
        Value,
        Var,
        VersionRef,
        value_from_dict,
    )

    if rec.get('dexec_closure') is not None:
        raw_cl = rec['dexec_closure']
        return raw_cl if isinstance(raw_cl, ClosureVal) else value_from_dict(raw_cl)

    refs = tuple(VersionRef(str(pid), 1, pin_mode='tracking') for pid in (rec.get('parent_ids') or ()))
    psi_t = Primitive('ctx_field', (Var('ctx'), Value('psi')))
    mask_t = Primitive(
        'cone_halfspace_mask',
        (psi_t, Var('mu_in'), Var('max_radius_sq'), Var('min_cos'), Var('scope_cuts')),
    )
    coords_t = Primitive(
        'lowrank_bottleneck',
        (psi_t, Var('mu_in'), Var('u_in'), Var('theta'), Var('b_out')),
    )
    zero_shift = Primitive('zeros_like_field', (Var('ctx'), Value('source_enc')))
    shift_t = Primitive('linear_lift', (Var('_c'), Var('v_out')))
    zero_coords = Primitive('mul', (Var('_c'), Value(0.0)))
    body = Bind(
        coords_t,
        '_c',
        Bind(
            mask_t,
            '_m',
            Guard(
                pred_term=Var('_m'),
                then_term=Pair(Pair(shift_t, Var('_c')), Var('_m')),
                else_term=Pair(Pair(zero_shift, zero_coords), Var('_m')),
            ),
            bind_mode='monadic',
        ),
        bind_mode='monadic',
    )
    captured = {
        'record_id': str(rec['id']),
        'comp_slot': int(rec.get('comp_slot', -1)),
        'mu_in': list(rec['mu_in']),
        'u_in': rec['u_in'],
        'theta': rec['theta'],
        'b_out': list(rec['b_out']),
        'v_out': rec['v_out'],
        'max_radius_sq': float(rec.get('max_radius_sq', 4.0)),
        'min_cos': float(rec.get('min_cos', -1.0)),
        'scope_cuts': list(rec.get('scope_cuts', ())),
    }
    return ClosureVal(
        param='ctx',
        body=body,
        captured_env=captured,
        version_refs=refs,
        obj_id=str(rec['id']),
        version=int(rec.get('version', 1)),
        param_ty=PortValTy(port='ctx'),
    )


def register_dexec_law(
    archive,
    obj_id: str | None,
    closure,
    *,
    lifecycle=None,
    created_clock: int = 0,
    touched_clock: int | None = None,
    metadata: dict | None = None,
) -> dict:
    """Persist a native higher-order D_exec ClosureVal into discovered_relations + lifecore_object_versions."""
    from dataclasses import replace as _dc_replace
    from scripts.ib_local.lifecore_exec import LifecycleState, value_to_dict

    counter = int(archive._meta("next_discovered_relation_id", 1)) if obj_id is None else None
    if counter is not None:
        obj_id = f"disc_rel:{counter}"
    bound_closure = _dc_replace(closure, obj_id=str(obj_id), version=int(closure.version))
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
        version=int(bound_closure.version),
        created_clock=int(created_clock),
        touched_clock=int(created_clock if touched_clock is None else touched_clock),
        status=status,
        lifecycle=lc.to_dict(),
        parent_ids=[r.obj_id for r in lc.parent_refs] if lc.parent_refs else [
            r.obj_id for r in bound_closure.version_refs if not str(r.obj_id).startswith('lifecore:comb:')
        ],
        dexec_closure=value_to_dict(bound_closure),
    )
    _save_record(archive, rec, next_id=None if counter is None else counter + 1)
    return rec


def run_discovered_dexec_fold(
    model,
    records: list[dict],
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
    *,
    exclude_id: str | None = None,
    force_eval_id: str | None = None,
    write_policy: str = 'overwrite_zero_out_of_scope',
    strict_legacy_revocation: bool | None = None,
    return_all: bool = False,
    version_store=None,
):
    """Single shared D_exec BoundedLoop fold replacing duplicate matrix evaluators.

    Preserves the two explicitly verified legacy carry write policies:
      - 'overwrite_zero_out_of_scope': evaluate_relations writes coords * mask to comp_buf
      - 'skip_out_of_scope': propose_unknown_binding leaves comp_buf untouched when out of scope
    while executing native D_exec ClosureVals with 4-axis lifecycle, selective cache
    invalidation, single shared Budget, and PINNED/TRACKING resolution.
    """
    from scripts.ib_local.lifecore_change import canonical_lifecore, get_lifecore_store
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

    from scripts.ib_local.preview_runtime import read, read_scope_active, tensor_key

    def chart():
        f_mod = relation_features(model, source_enc, action_enc)
        f_even = even_tangent_features(model, source_enc)
        return (torch.cat((f_mod, f_even), dim=-1), f_mod.shape[-1], f_even.shape[-1],
                source_enc.new_zeros((source_enc.shape[0], COMP_WIDTH)), torch.zeros_like(source_enc))

    share = read_scope_active(model)
    if share:
        chart_params = tuple(
            param for module in (getattr(model, "long_predictor", None), getattr(model, "relation_basis", None))
            if module is not None for param in module.parameters()
        )
        inputs = (source_enc, action_enc, *chart_params)
        chart_values = read(
            model, "lifecore_input_chart", tuple(tensor_key(x) for x in inputs), chart, anchors=inputs,
        )
    else:
        chart_values = chart()
    base_feat, mod_w, even_w, comp_buf, delta_total = chart_values
    n = source_enc.shape[0]

    archive = getattr(model, '_causal_archive', None)
    canonical = canonical_lifecore(archive)
    if version_store is not None:
        store = version_store
    elif canonical:
        store = get_lifecore_store(archive)
    elif archive is not None and exclude_id is None:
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

    def reuse_primitive(fn, args):
        # A revision can change a mask without changing the coordinates it reads.
        # Reuse is over evaluated operands; it never reuses a prior Guard decision.
        keys = tuple(
            tensor_key(x) if torch.is_tensor(x) else id(x) for x in args
        )
        return read(model, fn, keys, lambda: fn(*args), anchors=args)

    reg = PrimitiveRegistry(reuse=reuse_primitive if share else None)
    fold_budget = Budget(
        max_steps=max(256, len(filtered) * 32 + 64),
        withheld_refs=frozenset((exclude_id,)) if canonical and exclude_id is not None else frozenset(),
    )
    track_usage = exclude_id is None
    needed_by_active_child: set[str] = set()
    for r in filtered:
        r_obj = store.records.get(str(r['id']))
        if r_obj is not None and r_obj.lifecycle.support_state != 'falsified' and r_obj.lifecycle.call_worth != 'deferred_uneconomical':
            for pid in (r.get('parent_ids') or ()):
                needed_by_active_child.add(str(pid))
            for pref in r_obj.lifecycle.parent_refs:
                needed_by_active_child.add(str(pref.obj_id))

    def _zero_comp_slot(buf: torch.Tensor, slot: int) -> torch.Tensor:
        if write_policy == 'overwrite_zero_out_of_scope' and 0 <= slot < COMP_WIDTH:
            r_dim = min(COMP_RANK, COMP_WIDTH - slot)
            if r_dim > 0:
                buf = buf.clone()
                buf[:, slot:slot + r_dim] = 0.0
        return buf

    def _fold_step(acc, rec):
        cur_comp, cur_delta = acc['comp_buf'], acc['delta_total']
        carry = (base_feat, cur_comp, cur_delta, source_enc, action_enc)

        def projection():
            if not share:
                return _compose_features(*carry)
            return read(
                model, "lifecore_carry_projection", tuple(tensor_key(x) for x in carry),
                lambda: _compose_features(*carry), anchors=carry,
            )

        rid = str(rec['id'])
        obj = store.records[rid]
        cl = obj.closure
        comp_slot = int(rec.get('comp_slot', cl.captured_env.get('comp_slot', -1)))
        is_deferred = (obj.lifecycle.call_worth == 'deferred_uneconomical') and (rid != force_eval_id)
        is_falsified = obj.lifecycle.support_state == 'falsified'

        evaluated = None
        if is_falsified or (is_deferred and rid not in needed_by_active_child):
            shift = torch.zeros_like(source_enc)
            in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
            cur_comp = _zero_comp_slot(cur_comp, comp_slot)
            out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'status': OutcomeStatus.FALSIFIED_PREMISE if is_falsified else OutcomeStatus.OK}
            psi = projection() if return_all else None
        else:
            psi = projection()
            ctx = dict(source_enc=source_enc, action_enc=action_enc, psi=psi,
                       comp_buf=cur_comp, delta_total=cur_delta)
            step_res = eval_term(
                Apply(Value(cl), Var('ctx')),
                {'ctx': ctx},
                primitives=reg,
                store=store,
                budget=fold_budget,
                strict_legacy_revocation=strict_legacy_revocation,
                _is_root=False,
            )
            evaluated = step_res
            if step_res.status == OutcomeStatus.FALSIFIED_PREMISE:
                shift = torch.zeros_like(source_enc)
                in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                cur_comp = _zero_comp_slot(cur_comp, comp_slot)
                out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'status': step_res.status}
            elif step_res.status != OutcomeStatus.OK:
                shift = torch.zeros_like(source_enc)
                in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                cur_comp = _zero_comp_slot(cur_comp, comp_slot)
                out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'status': step_res.status}
                if step_res.status == OutcomeStatus.OPEN_PREMISE and isinstance(step_res.outcome, dict):
                    out_dict['open_premise'] = step_res.outcome
            elif (
                isinstance(step_res.outcome, tuple)
                and len(step_res.outcome) == 2
                and isinstance(step_res.outcome[0], tuple)
                and len(step_res.outcome[0]) == 2
                and torch.is_tensor(step_res.outcome[0][0])
            ):
                (shift_raw, coords_m), in_scope_raw = step_res.outcome
                shift = shift_raw.to(source_enc)
                if shift.ndim == 1:
                    shift = shift.unsqueeze(0).expand_as(source_enc)
                in_scope = in_scope_raw.reshape(-1).to(device=source_enc.device, dtype=torch.bool)
                if coords_m is not None and 0 <= comp_slot < COMP_WIDTH:
                    r_dim = min(COMP_RANK, coords_m.shape[-1])
                    if comp_slot + r_dim <= COMP_WIDTH:
                        if write_policy == 'overwrite_zero_out_of_scope':
                            cur_comp = cur_comp.clone()
                            cur_comp[:, comp_slot:comp_slot + r_dim] = (coords_m[:, :r_dim] * in_scope[:, None].to(cur_comp.dtype))
                        elif bool(in_scope.any().item()):
                            cur_comp = cur_comp.clone()
                            cur_comp[:, comp_slot:comp_slot + r_dim] = torch.where(
                                in_scope[:, None],
                                coords_m[:, :r_dim].to(cur_comp.dtype),
                                cur_comp[:, comp_slot:comp_slot + r_dim],
                            )
                if is_deferred:
                    shift = torch.zeros_like(source_enc)
                    in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'native_dexec': True}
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
                if is_deferred:
                    # Deferred parent supplies comp_buf dependencies on-demand without emitting standalone shift
                    shift = torch.zeros_like(source_enc)
                    in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
            elif isinstance(step_res.outcome, WeightedDist):
                wdist = step_res.outcome
                # Read full unnormalized integral (int x d mu), NEVER silently renormalizing failed mass
                int_val = wdist.weighted_integral(zero=torch.zeros_like(source_enc))
                if torch.is_tensor(int_val):
                    shift = int_val.to(source_enc)
                    if shift.ndim == 1:
                        shift = shift.unsqueeze(0).expand_as(source_enc)
                    in_scope = shift.abs().sum(dim=-1) > 0.0
                else:
                    shift = torch.zeros_like(source_enc)
                    in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                if is_deferred:
                    shift = torch.zeros_like(source_enc)
                    in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'native_dexec': True}
            elif torch.is_tensor(step_res.outcome):
                shift = step_res.outcome.to(source_enc)
                if shift.ndim == 1:
                    shift = shift.unsqueeze(0).expand_as(source_enc)
                in_scope = shift.abs().sum(dim=-1) > 0.0
                if is_deferred:
                    shift = torch.zeros_like(source_enc)
                    in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'native_dexec': True}
            else:
                shift = torch.zeros_like(source_enc)
                in_scope = torch.zeros(n, device=source_enc.device, dtype=torch.bool)
                cur_comp = _zero_comp_slot(cur_comp, comp_slot)
                out_dict = {'record': rec, 'in_scope': in_scope, 'shift': shift, 'raw_outcome': step_res.outcome}

            if track_usage and not is_deferred:
                st_u = store.usage_stats.get(rid, {})
                n_ex = int(st_u.get('exec_count', 0)) + 1
                s_tot = int(st_u.get('total_eval_steps', 0)) + int(step_res.spent.eval_steps)
                o_tot = int(st_u.get('total_tensor_ops', 0)) + int(step_res.spent.tensor_ops)
                store.record_usage(
                    rid,
                    exec_count=n_ex,
                    total_eval_steps=s_tot,
                    total_tensor_ops=o_tot,
                    mean_eval_steps=float(s_tot) / float(n_ex),
                    mean_tensor_ops=float(o_tot) / float(n_ex),
                )

        if return_all:
            trace_entry = dict(
                record=rec,
                psi=psi,
                in_scope=in_scope,
                shift=shift,
                prior_delta=cur_delta.clone(),
                status=out_dict.get('status', OutcomeStatus.OK),
            )
            if evaluated is not None:
                outcome = evaluated.outcome
                trace_entry['evaluation_version'] = obj.version
                if isinstance(outcome, WeightedDist):
                    trace_entry['dist_meta'] = {
                        'surviving_mass': outcome.surviving_mass(),
                        'defect_mass': outcome.defect_mass,
                        'open_mass': outcome.open_mass,
                        'unexplored_mass': outcome.unexplored_mass,
                        'conditional_mean': outcome.conditional_mean(),
                        'variance': outcome.variance(conditional=True),
                    }
                elif evaluated.status in (OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL):
                    trace_entry['open_premise'] = outcome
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
        return delta_total, psi_next, mod_w, even_w, traces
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
def evaluate_single_law(
    model,
    store,
    law_obj,
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
    *,
    include_deferred: bool = False,
) -> torch.Tensor:
    """Evaluate strictly ONE Lifecore law's own output shift (resolving only its transitive parents cleanly)."""
    if source_enc.numel() == 0 or law_obj is None:
        return torch.zeros_like(source_enc)

    ordered: list[str] = []
    seen: set[str] = set()

    def _visit(oid: str) -> None:
        if oid in seen:
            return
        seen.add(oid)
        obj = store.records.get(oid)
        if obj is None:
            return
        for ref in (*obj.closure.version_refs, *obj.lifecycle.parent_refs):
            _visit(str(ref.obj_id))
        ordered.append(oid)

    _visit(str(law_obj.obj_id))
    recs: list[dict] = []
    for oid in ordered:
        if not str(oid).startswith('disc_rel:'):
            continue
        obj = store.records.get(oid)
        if obj is None:
            continue
        r = dict(obj.metadata or {})
        r.setdefault('id', oid)
        r['version'] = int(obj.version)
        r['dexec_closure'] = obj.closure
        r['lifecycle'] = obj.lifecycle.to_dict()
        r['status'] = (
            'revoked' if obj.lifecycle.support_state == 'falsified'
            else ('deferred' if obj.lifecycle.call_worth == 'deferred_uneconomical' else 'active')
        )
        recs.append(r)
    if not recs:
        return torch.zeros_like(source_enc)
    _, _, _, _, traces = run_discovered_dexec_fold(
        model,
        recs,
        source_enc,
        action_enc,
        force_eval_id=(str(law_obj.obj_id) if include_deferred else None),
        write_policy='overwrite_zero_out_of_scope',
        return_all=True,
        version_store=store,
    )
    if not traces:
        return torch.zeros_like(source_enc)
    return traces[-1]['shift']


@torch.no_grad()
def evaluate_discovered(model, archive, source_enc, action_enc, *, premise=None, effects=True, exclude_id=None):
    """One application supplies the residual and, when requested, its partial effects.

    Related computations use this same fold. An open binding is supplied by
    the caller's actual concern, not chosen from the archive's resident objects.
    """
    shift = torch.zeros_like(source_enc)
    n = len(source_enc)
    variance = source_enc.new_zeros((n, 1))
    open_mass = source_enc.new_zeros(n)
    premises = []
    result = dict(shift=shift, variance=variance, open_mass=open_mass, premises=premises)
    if getattr(model, '_isolate_discovered_relations', False) or archive is None or not source_enc.numel():
        return result
    records = _load_records(archive, active_only=True)
    if records and not effects:
        result["shift"] = evaluate_relations(model, records, source_enc, action_enc, exclude_id=exclude_id)
    if not effects:
        return result

    from scripts.ib_local.lifecore_change import get_lifecore_store
    from scripts.ib_local.lifecore_exec import Apply, Budget, OutcomeStatus, Value, VersionRef, WeightedDist, eval_term

    if records:
        result["shift"], _, _, _, traces = evaluate_relations(
            model, records, source_enc, action_enc, exclude_id=exclude_id, return_all=True,
        )
        for trace in traces:
            partial = trace.get('dist_meta') or {}
            conditional_var = partial.get('variance', 0.0)
            if conditional_var > 0.0:
                variance[trace['in_scope'], 0] += conditional_var
            if partial or 'open_premise' in trace:
                # Different laws can refer to the same missing condition.
                # Report a lower bound on the unresolved union; keep each
                # effect and version for a caller that can actually resolve it.
                mass = float(partial.get("open_mass", "open_premise" in trace))
                open_mass.clamp_min_(mass)
                premises.append(dict(
                    object_id=trace['record']['id'], version=trace['evaluation_version'],
                    status=trace['status'], open_mass=mass,
                    defect_mass=float(partial.get('defect_mass', 0.0)),
                    unexplored_mass=float(partial.get('unexplored_mass', 0.0)),
                    unresolved=trace.get('open_premise'),
                ))

    if premise is not None:
        store = get_lifecore_store(archive)
        ref = VersionRef(premise.identity, 1)
        obj, status = store.resolve(ref, strict_legacy_revocation=False)
        if status == OutcomeStatus.OK and obj is not None:
            for i, (source, action) in enumerate(zip(source_enc, action_enc, strict=True)):
                branch = eval_term(Apply(Value(ref), Value({'s': source, 'a': action})),
                                   store=store, budget=Budget(max_steps=32, withheld_refs=frozenset(
                                       (exclude_id,) if exclude_id is not None else ())))
                if isinstance(branch.outcome, WeightedDist):
                    mass = branch.outcome.open_mass
                    open_mass[i].clamp_min_(mass)
                    premises.append(dict(object_id=obj.obj_id, version=obj.version, row=i,
                                         role=premise.port.value, status=branch.status, open_mass=mass))
    return result


def predict_discovered(model, archive, source_enc, action_enc, *, exclude_id=None):
    return evaluate_discovered(
        model, archive, source_enc, action_enc, effects=False, exclude_id=exclude_id,
    )["shift"]


@torch.no_grad()
def residual_compression_ratio(
    model,
    archive,
    *,
    source_enc: torch.Tensor | None = None,
    action_enc: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute physical residual compression kappa in [0, 1] and unresolved open_mass across D_exec objects."""
    if model is None or archive is None:
        return 0.0, 0.0
    from scripts.ib_local.lifecore_change import get_lifecore_store
    from scripts.ib_local.lifecore_exec import Apply, Budget, WeightedDist, Value, eval_term

    store = get_lifecore_store(archive)
    active_laws = [
        o for rid, o in store.records.items()
        if rid.startswith('disc_rel:')
        and o.lifecycle.call_worth == 'callable'
        and o.lifecycle.support_state in ('supported', 'scoped')
    ]
    open_unknowns = [
        o for rid, o in store.records.items()
        if rid.startswith('unknown:')
        and o.lifecycle.call_worth == 'callable'
        and o.lifecycle.support_state in ('supported', 'scoped')
        and o.lifecycle.residency == 'hot'
    ][:16]
    if not active_laws and not open_unknowns:
        return 0.0, 0.0

    mem = getattr(model, 'memory', None)
    cur_clock = int(getattr(mem, 'clock', 0)) if mem is not None else 0
    db_changes = int(archive.db.total_changes) if getattr(archive, 'db', None) is not None else 0
    cache = store.usage_stats.get('__compression_cache__')
    if cache is not None and cache.get('clock') == cur_clock and cache.get('db_changes') == db_changes:
        return float(cache['kappa']), float(cache['open_mass'])

    kappa = 0.0
    if active_laws and mem is not None and hasattr(mem, 'occupied') and hasattr(model, 'encoder'):
        occ = mem.occupied
        if hasattr(mem, 'mother_valid') and hasattr(mem, 'count'):
            valid_idx = torch.nonzero(occ & mem.mother_valid & (mem.count == 1)).flatten()
        else:
            valid_idx = torch.nonzero(occ).flatten()
        if valid_idx.numel() > 0:
            sel = valid_idx[-8:]
            s_e = model.encoder(mem.source[sel])
            a_e = model.encoder(mem.action[sel])
            y_e = model.encoder(mem.mother_next[sel])
            prior = (_body_mother_prior(model, s_e, a_e)
                     if hasattr(model, 'long_predictor') and hasattr(model, 'mother_from_boundary')
                     else torch.zeros_like(s_e))
            r_before = y_e - prior
            denom = float(r_before.square().sum().item())
            if denom > 1e-6:
                delta = predict_discovered(model, archive, s_e, a_e)
                num = float((r_before - delta).square().sum().item())
                kappa = max(0.0, min(1.0, 1.0 - num / (denom + 1e-6)))
    elif active_laws and source_enc is not None:
        a_e = action_enc if action_enc is not None else source_enc
        delta = predict_discovered(model, archive, source_enc, a_e)
        if float(delta.norm().item()) > 1e-4:
            tot_gain = sum(
                max(0.0, float(store.usage_stats.get(o.obj_id, {}).get('cumulative_post_gain', 0.0)))
                for o in active_laws
            )
            kappa = min(0.85, tot_gain / (tot_gain + 0.5)) if tot_gain > 0.0 else 0.0

    open_mass = max(
        (float(store.usage_stats.get(o.obj_id, {}).get('last_open_mass', 0.0)) for o in active_laws),
        default=0.0,
    )
    if open_unknowns:
        ctx_arg = Value({'a': action_enc[0]}) if action_enc is not None and action_enc.numel() > 0 else Value(None)
        for uo in open_unknowns:
            if ctx_arg.data is None:
                # Query intrinsic support_count open_mass when no action vector provided
                sc = int(uo.closure.captured_env.get('support_count', 0))
                om = 1.0 / (1.0 + max(0, sc))
            else:
                u_res = eval_term(Apply(Value(uo.closure), ctx_arg), {}, store=store, budget=Budget(max_steps=32))
                om = float(u_res.outcome.open_mass) if isinstance(u_res.outcome, WeightedDist) else 0.0
            open_mass = max(open_mass, om)

    store.record_usage('__compression_cache__', clock=cur_clock, db_changes=db_changes, kappa=kappa, open_mass=open_mass)
    return float(kappa), float(open_mass)


def _body_mother_prior(model, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    from scripts.ib_local.causal_relation_program import transition_prior
    return transition_prior(model, s, a, kind=Port.RESPONSE)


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


def _score_heldout_student_t(
    r_tr64: torch.Tensor,
    pred_tr64: torch.Tensor,
    r_val64: torch.Tensor,
    pred_val64: torch.Tensor,
    k_dof: float,
    prior64: torch.Tensor,
    *,
    lev_val: torch.Tensor | None = None,
    min_improved: int | None = None,
) -> dict[str, Any] | None:
    """Shared Student-t prequential held-out MDL comparison for discovery hypotheses."""
    n_tr, d_lat = r_tr64.shape
    n_val = int(r_val64.shape[0])
    df_tr = 2.0 * (1.0 + n_tr / 2.0)
    sigma2_without = (prior64 + 0.5 * r_tr64.square().sum(0)) / (1.0 + n_tr / 2.0)
    base_dist = dict(
        mean=torch.zeros_like(r_val64),
        scale2=((1.0 + 1.0 / n_tr) * sigma2_without)[None, :].expand_as(r_val64),
        df=df_tr,
    )
    ll_without = log_score(base_dist, r_val64)
    mse_without = float(r_val64.square().mean().item())

    res_tr = r_tr64 - pred_tr64
    sigma2_with = (prior64 + 0.5 * res_tr.square().sum(0)) / (1.0 + n_tr / 2.0)
    lev_scale = (1.0 + lev_val[:, None]) if lev_val is not None else 1.0
    dist_with = dict(
        mean=pred_val64,
        scale2=lev_scale * sigma2_with[None, :].expand_as(r_val64),
        df=df_tr,
    )
    ll_with = log_score(dist_with, r_val64)
    mse_with = float((r_val64 - pred_val64).square().mean().item())
    gain = float((ll_with - ll_without).mean().item())
    mdl_threshold = (float(k_dof) * math.log(1.0 + n_tr)) / max(1.0, float(d_lat * n_val))
    improved_count = int(torch.count_nonzero(ll_with > ll_without).item())
    req_imp = min(2, n_val) if min_improved is None else int(min_improved)
    if gain <= mdl_threshold or improved_count < req_imp or mse_with >= mse_without:
        return None
    return {
        'selection_score': gain - mdl_threshold,
        'val_log_score_gain': gain,
        'mdl_threshold': mdl_threshold,
        'val_mse_before': mse_without,
        'val_mse_after': mse_with,
        'improved_val_count': improved_count,
    }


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
                z_val = x_val @ u_orth_sub
                pred_val = (z_val @ theta + b_out[None, :]) @ v_orth.T
                z_inv = torch.linalg.inv(z_gram)
                lev_val = ((z_val @ z_inv) * z_val).sum(-1).clamp_min(0.0)
                metrics = _score_heldout_student_t(
                    r_tr64, pred_tr, r_val64, pred_val, float(rank), prior64, lev_val=lev_val,
                )
                if metrics is None:
                    continue
                if best is None or metrics['selection_score'] > best['selection_score']:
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
                        selection_score=metrics['selection_score'],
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
                        val_log_score_gain=metrics['val_log_score_gain'],
                        mdl_threshold=metrics['mdl_threshold'],
                        val_mse_before=metrics['val_mse_before'],
                        val_mse_after=metrics['val_mse_after'],
                        improved_val_count=metrics['improved_val_count'],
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


REWRITE_OPERATORS = (
    'compose',
    'abstract',
    'apply',
    'refine_guard',
    'replace_subterm',
    'extend_interface',
)


def rw_abstract(
    center: list[float] | torch.Tensor,
    normal: list[float] | torch.Tensor,
    *,
    mode: str = 'guard',
    obj_id: str | None = None,
    version: int = 1,
):
    """Abstract a higher-order combinator ClosureVal parameterised over child laws (f, g)."""
    from scripts.ib_local.lifecore_exec import (
        Apply,
        ClosureVal,
        Guard,
        Lambda,
        Pair,
        PortValTy,
        Primitive,
        Project,
        Value,
        Var,
    )

    c_list = center.detach().cpu().tolist() if torch.is_tensor(center) else list(center)
    n_list = normal.detach().cpu().tolist() if torch.is_tensor(normal) else list(normal)
    if mode == 'serial':
        f_out = Primitive('outcome_vec', (Apply(Project(Var('fns'), 0), Var('ctx')),))
        body = Lambda(
            param='ctx',
            body=Primitive('outcome_vec', (Apply(Project(Var('fns'), 1), Pair(Var('ctx'), f_out)),)),
            param_ty=PortValTy(port='ctx'),
        )
    else:
        body = Lambda(
            param='ctx',
            body=Guard(
                pred_term=Primitive(
                    'latent_halfspace_allow',
                    (Var('ctx'), Value(c_list), Value(n_list), Value(0.0)),
                ),
                then_term=Primitive('outcome_vec', (Apply(Project(Var('fns'), 0), Var('ctx')),)),
                else_term=Primitive('outcome_vec', (Apply(Project(Var('fns'), 1), Var('ctx')),)),
            ),
            param_ty=PortValTy(port='ctx'),
        )
    return ClosureVal(
        param='fns',
        body=body,
        captured_env={},
        version_refs=(),
        obj_id=obj_id,
        version=int(version),
    )


def rw_apply(
    combinator,
    f_term,
    g_term,
    *,
    version_refs: tuple = (),
    version: int = 1,
):
    """Instantiate a higher-order combinator (VersionRef or ClosureVal) on concrete laws (f, g)."""
    from scripts.ib_local.lifecore_exec import (
        Apply,
        ClosureVal,
        Pair,
        PortValTy,
        Value,
        Var,
        VersionRef,
    )

    refs = list(version_refs)
    if isinstance(combinator, VersionRef) and combinator not in refs:
        refs.append(combinator)
    for t in (f_term, g_term):
        if isinstance(t, Value) and isinstance(t.data, VersionRef) and t.data not in refs:
            refs.append(t.data)
    return ClosureVal(
        param='ctx',
        body=Apply(Apply(Value(combinator), Pair(f_term, g_term)), Var('ctx')),
        captured_env={},
        version_refs=tuple(refs),
        version=int(version),
        param_ty=PortValTy(port='ctx'),
    )


def rw_compose(f_term, g_term, *, version_refs: tuple = (), version: int = 1):
    """Residual additive composition of two callable D_exec terms over shared ctx."""
    from scripts.ib_local.lifecore_exec import (
        Apply,
        ClosureVal,
        PortValTy,
        Primitive,
        Value,
        Var,
        VersionRef,
    )

    refs = list(version_refs)
    for t in (f_term, g_term):
        if isinstance(t, Value) and isinstance(t.data, VersionRef) and t.data not in refs:
            refs.append(t.data)
    return ClosureVal(
        param='ctx',
        body=Primitive(
            'add',
            (
                Primitive('outcome_vec', (Apply(f_term, Var('ctx')),)),
                Primitive('outcome_vec', (Apply(g_term, Var('ctx')),)),
            ),
        ),
        captured_env={},
        version_refs=tuple(refs),
        version=int(version),
        param_ty=PortValTy(port='ctx'),
    )


def rw_replace_subterm(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    psi_va: torch.Tensor,
    r_va: torch.Tensor,
    role_slices: dict[str, slice],
    parent_ids: list[str],
    records: list[dict],
    *,
    ridge: float = 0.25,
    noise_prior: torch.Tensor | None = None,
) -> dict | None:
    """Candidate rewrite operator replacing/synthesizing a low-rank SVD subterm."""
    cand_svd = _fit_candidate_svd(
        psi_tr, r_tr, psi_va, r_va,
        role_slices, parent_ids, ridge=ridge, noise_prior=noise_prior,
    )
    if cand_svd is None:
        return None
    comp_slot = _next_comp_slot(records)
    rec_stub = dict(cand_svd, id='__grammar_cand__', comp_slot=comp_slot, version=1)
    closure_lr = compile_discovered_record_to_dexec(rec_stub)
    ast_steps = 8
    score_lr = float(cand_svd['val_log_score_gain']) - float(cand_svd['mdl_threshold']) - 0.002 * ast_steps
    return {
        'grammar_kind': 'lowrank_dexec',
        'rewrite_op': 'replace_subterm',
        'closure': closure_lr,
        'comp_slot': comp_slot,
        'parent_ids': list(cand_svd.get('parent_ids', ())),
        'supported_roles': list(cand_svd.get('supported_roles', ())),
        'rank': int(cand_svd['rank']),
        'selection_score': score_lr,
        'val_mse_before': float(cand_svd['val_mse_before']),
        'val_mse_after': float(cand_svd['val_mse_after']),
        'val_log_score_gain': float(cand_svd['val_log_score_gain']),
        'mdl_threshold': float(cand_svd['mdl_threshold']),
        'extra_metadata': {
            'rewrite_op': 'replace_subterm',
            'rank': int(cand_svd['rank']),
            'improved_val_count': int(cand_svd.get('improved_val_count', 0)),
            'val_count': int(cand_svd.get('val_count', len(r_va))),
            'train_count': int(cand_svd.get('train_count', len(r_tr))),
        },
    }


def rw_refine_guard(
    sa_tr: torch.Tensor,
    r_tr: torch.Tensor,
    sa_va: torch.Tensor,
    r_va: torch.Tensor,
    parent_ids: list[str],
    *,
    prior64: torch.Tensor,
) -> dict | None:
    """Candidate rewrite operator refining a 1st-order piecewise Guard over [s, a]."""
    from scripts.ib_local.lifecore_exec import ClosureVal, Guard, PortValTy, Primitive, Value, Var, VersionRef

    n_va = int(len(r_va))
    if float(r_va.square().mean().item()) <= 1e-5:
        return None
    r_cent = r_tr - r_tr.mean(dim=0, keepdim=True)
    if float(r_cent.norm().item()) <= 1e-4:
        return None
    _, _, vt_r = torch.linalg.svd(r_cent, full_matrices=False)
    proj_tr = r_cent @ vt_r[0]
    pos_mask = proj_tr >= 0.0
    neg_mask = ~pos_mask
    if int(pos_mask.sum().item()) < 2 or int(neg_mask.sum().item()) < 2:
        return None
    mu_pos = sa_tr[pos_mask].mean(dim=0)
    mu_neg = sa_tr[neg_mask].mean(dim=0)
    diff_sa = mu_pos - mu_neg
    diff_norm = float(diff_sa.norm().item())
    shift_pos = r_tr[pos_mask].mean(dim=0)
    shift_neg = r_tr[neg_mask].mean(dim=0)
    if diff_norm <= 1e-4 or float((shift_pos - shift_neg).norm().item()) <= 1e-4:
        return None
    normal = diff_sa / diff_norm
    proj_sa = sa_tr @ normal
    p_min = float(proj_sa[pos_mask].min().item())
    n_max = float(proj_sa[neg_mask].max().item())
    thresh = 0.5 * (p_min + n_max) if p_min >= n_max else float((0.5 * (mu_pos + mu_neg) @ normal).item())
    center = normal * thresh
    tr_gate = ((sa_tr - center[None, :]) * normal[None, :]).sum(dim=-1) >= 0.0
    pred_tr = torch.where(tr_gate[:, None], shift_pos[None, :], shift_neg[None, :])
    if float((r_tr - pred_tr).square().mean().item()) > float(r_tr.square().mean().item()) * 0.6:
        return None
    va_gate = ((sa_va - center[None, :]) * normal[None, :]).sum(dim=-1) >= 0.0
    pred_va = torch.where(va_gate[:, None], shift_pos[None, :], shift_neg[None, :])
    lev_va = torch.where(
        va_gate,
        1.0 / max(1, int(pos_mask.sum().item())),
        1.0 / max(1, int(neg_mask.sum().item())),
    ).double()
    r_tr64, r_va64 = r_tr.double(), r_va.double()
    metrics_pg = _score_heldout_student_t(
        r_tr64, pred_tr.double(), r_va64, pred_va.double(), 2.25, prior64,
        lev_val=lev_va, min_improved=min(2, n_va),
    )
    if metrics_pg is None or metrics_pg['val_mse_after'] >= metrics_pg['val_mse_before'] * 0.5:
        return None
    refs_pg = tuple(VersionRef(str(pid), 1, pin_mode='tracking') for pid in parent_ids)
    body_pg = Guard(
        pred_term=Primitive(
            'latent_halfspace_allow',
            (Var('ctx'), Value(center.detach().cpu().tolist()), Value(normal.detach().cpu().tolist()), Value(0.0)),
        ),
        then_term=Value(shift_pos.detach().cpu()),
        else_term=Value(shift_neg.detach().cpu()),
    )
    cl_pg = ClosureVal(
        param='ctx',
        body=body_pg,
        captured_env={},
        version_refs=refs_pg,
        version=1,
        param_ty=PortValTy(port='ctx'),
    )
    ast_steps = 4
    return {
        'grammar_kind': 'piecewise_guard',
        'rewrite_op': 'refine_guard',
        'closure': cl_pg,
        'comp_slot': -1,
        'parent_ids': list(parent_ids),
        'supported_roles': ['piecewise_guard'],
        'rank': 1,
        'selection_score': float(metrics_pg['selection_score']) - 0.002 * ast_steps,
        'val_mse_before': metrics_pg['val_mse_before'],
        'val_mse_after': metrics_pg['val_mse_after'],
        'val_log_score_gain': metrics_pg['val_log_score_gain'],
        'mdl_threshold': metrics_pg['mdl_threshold'],
        'extra_metadata': {'rewrite_op': 'refine_guard'},
    }


def rw_extend_interface(
    base_ref,
    obs_key: str,
    *,
    center: list[float] | torch.Tensor,
    normal: list[float] | torch.Tensor,
    alt_term=None,
    version: int = 1,
):
    """Extend a law's observable interface via V10 RetractionTransport; missing field suspends as OPEN_PREMISE."""
    from scripts.ib_local.lifecore_exec import (
        Apply,
        ClosureVal,
        Guard,
        PortValTy,
        Primitive,
        RetractionTransport,
        Value,
        Var,
        VersionRef,
    )

    c_list = center.detach().cpu().tolist() if torch.is_tensor(center) else list(center)
    n_list = normal.detach().cpu().tolist() if torch.is_tensor(normal) else list(normal)
    base_call = Primitive('outcome_vec', (Apply(Value(base_ref), Var('ctx')),))
    obs_branch = Guard(
        pred_term=Primitive(
            'latent_halfspace_allow',
            (Primitive('ctx_field', (Var('ctx'), Value(str(obs_key)))), Value(c_list), Value(n_list), Value(0.0)),
        ),
        then_term=alt_term if alt_term is not None else Primitive('neg', (base_call,)),
        else_term=base_call,
    )
    body = Guard(
        pred_term=Primitive('has_key', (Var('ctx'), Value(str(obs_key)))),
        then_term=obs_branch,
        else_term=Var(f'missing_obs:{obs_key}', port=f'obs:{obs_key}'),
    )
    refs = (base_ref,) if isinstance(base_ref, VersionRef) else ()
    src_ver = int(base_ref.version) if isinstance(base_ref, VersionRef) else int(version)
    transport = RetractionTransport(
        in_adapter=Primitive('ctx_field', (Var('ctx'), Value(str(obs_key)))),
        out_patch=None,
        wrapper_param='ctx',
        source_version=src_ver,
        target_version=src_ver + 1,
        certified=True,
    )
    cl = ClosureVal(
        param='ctx',
        body=body,
        captured_env={},
        version_refs=refs,
        version=int(version),
        param_ty=PortValTy(port='ctx'),
    )
    return cl, transport


def register_combinator(
    archive,
    store,
    comb_closure,
    *,
    obj_id: str | None = None,
    metadata: dict | None = None,
    clock: int = 0,
):
    """Persist a reusable higher-order combinator lifecore:comb:<n> into schema-4 SQLite."""
    from dataclasses import replace as _dc_replace
    from scripts.ib_local.lifecore_change import canonical_lifecore, get_lifecore_store, persist_lifecore_object
    from scripts.ib_local.lifecore_exec import LifecycleState

    if store is None and archive is not None:
        store = get_lifecore_store(archive)
    if obj_id is None:
        if archive is not None:
            counter = int(archive._meta('next_lifecore_comb_id', 1))
            with archive.db:
                archive._set_meta('next_lifecore_comb_id', counter + 1)
        else:
            existing = [int(k.split(':')[-1]) for k in store.records if k.startswith('lifecore:comb:') and k.split(':')[-1].isdigit()]
            counter = (max(existing) + 1) if existing else 1
        obj_id = f'lifecore:comb:{counter}'
    bound = _dc_replace(comb_closure, obj_id=str(obj_id), version=int(comb_closure.version))
    meta = dict(metadata or {})
    meta.setdefault('kind', 'higher_order_combinator')
    meta.setdefault('created_clock', int(clock))
    obj = store.register(
        str(obj_id),
        bound,
        lifecycle=LifecycleState(support_state='supported', call_worth='callable', residency='hot'),
        version=int(bound.version),
        metadata=meta,
    )
    if archive is not None and canonical_lifecore(archive):
        persist_lifecore_object(archive, obj)
    return obj


def _propose_from_dexec_grammar(
    model,
    store,
    s: torch.Tensor,
    a: torch.Tensor,
    psi_all: torch.Tensor,
    r_net: torch.Tensor,
    tr_idx: torch.Tensor,
    va_idx: torch.Tensor,
    role_slices: dict[str, slice],
    parent_ids: list[str],
    records: list[dict],
    *,
    ridge: float = 0.25,
    noise_prior: torch.Tensor | None = None,
) -> dict | None:
    """Unified D_exec candidate grammar dispatching over the 6-operator rewrite palette."""
    from scripts.ib_local.lifecore_exec import (
        Apply,
        Budget,
        Lambda,
        Value,
        Var,
        VersionRef,
        eval_term,
    )

    n_tr, d_lat = r_net[tr_idx].shape
    n_va = int(len(va_idx))
    if n_tr < 4 or n_va < 2:
        return None
    r_tr = r_net[tr_idx]
    r_va = r_net[va_idx]
    r_tr64 = r_tr.double()
    r_va64 = r_va.double()
    prior64 = (
        noise_prior.detach().double().reshape(d_lat)
        if noise_prior is not None
        else torch.ones(d_lat, device=r_tr64.device, dtype=torch.float64)
    )
    sa_tr = torch.cat((s[tr_idx], a[tr_idx]), dim=-1)
    sa_va = torch.cat((s[va_idx], a[va_idx]), dim=-1)
    candidates: list[dict] = []

    cand_lr = rw_replace_subterm(
        psi_all[tr_idx], r_tr, psi_all[va_idx], r_va,
        role_slices, parent_ids, records, ridge=ridge, noise_prior=noise_prior,
    )
    if cand_lr is not None:
        candidates.append(cand_lr)

    cand_pg = rw_refine_guard(sa_tr, r_tr, sa_va, r_va, parent_ids, prior64=prior64)
    if cand_pg is not None:
        candidates.append(cand_pg)

    if store is not None and float(r_va.square().mean().item()) > 1e-5:
        existing_laws = [
            o for oid, o in sorted(store.records.items())
            if oid.startswith('disc_rel:')
            and o.lifecycle.support_state in ('supported', 'scoped')
            and o.lifecycle.call_worth == 'callable'
        ][:4]
        existing_combs = [
            o for oid, o in sorted(store.records.items())
            if oid.startswith('lifecore:comb:')
            and o.lifecycle.support_state in ('supported', 'scoped')
            and o.lifecycle.call_worth == 'callable'
        ][:4]
        if existing_laws:
            ctx_tr = {'source_enc': s[tr_idx], 'action_enc': a[tr_idx], 'psi': psi_all[tr_idx]}
            ctx_va = {'source_enc': s[va_idx], 'action_enc': a[va_idx], 'psi': psi_all[va_idx]}
            from scripts.ib_local.preview_runtime import preview_scope

            with preview_scope(model):
                law_preds = {
                    law.obj_id: evaluate_single_law(model, store, law, s, a)
                    for law in existing_laws
                }

            def _eval_cand(cl_cand, *, k_dof: float, lev_va: torch.Tensor, refs_ho: tuple[VersionRef, ...],
                           rewrite_op: str, ast_steps: int, new_comb: dict | None = None):
                res_tr = eval_term(Apply(Value(cl_cand), Var('ctx')), {'ctx': ctx_tr}, store=store, budget=Budget(max_steps=128))
                res_va = eval_term(Apply(Value(cl_cand), Var('ctx')), {'ctx': ctx_va}, store=store, budget=Budget(max_steps=128))
                if res_tr.status.value != 'ok' or res_va.status.value != 'ok':
                    return
                pred_tr, pred_va = res_tr.outcome, res_va.outcome
                if not (torch.is_tensor(pred_tr) and torch.is_tensor(pred_va)):
                    return
                pred_tr, pred_va = pred_tr.to(r_tr), pred_va.to(r_va)
                if float((r_tr - pred_tr).square().mean().item()) > float(r_tr.square().mean().item()) * 0.6:
                    return
                metrics_ho = _score_heldout_student_t(
                    r_tr64, pred_tr.double(), r_va64, pred_va.double(), k_dof, prior64,
                    lev_val=lev_va, min_improved=min(2, n_va),
                )
                if metrics_ho is None or metrics_ho['val_mse_after'] >= metrics_ho['val_mse_before'] * 0.5:
                    return
                item = {
                    'grammar_kind': 'higher_order_combinator',
                    'rewrite_op': rewrite_op,
                    'closure': cl_cand,
                    'comp_slot': -1,
                    'parent_ids': [r.obj_id for r in refs_ho],
                    'supported_roles': ['higher_order_combinator'],
                    'rank': 1,
                    'selection_score': float(metrics_ho['selection_score']) - 0.002 * ast_steps,
                    'val_mse_before': metrics_ho['val_mse_before'],
                    'val_mse_after': metrics_ho['val_mse_after'],
                    'val_log_score_gain': metrics_ho['val_log_score_gain'],
                    'mdl_threshold': metrics_ho['mdl_threshold'],
                    'extra_metadata': {'rewrite_op': rewrite_op},
                }
                if new_comb is not None:
                    item['new_combinator'] = new_comb
                candidates.append(item)

            # apply: reuse already persisted lifecore:comb:* combinators on candidate law pairs
            for comb_obj in existing_combs:
                comb_ref = VersionRef(comb_obj.obj_id, comb_obj.version, 'tracking')
                for i_a, fa in enumerate(existing_laws):
                    for fb in existing_laws[i_a + 1:]:
                        f_ref = VersionRef(fa.obj_id, fa.version, 'tracking')
                        g_ref = VersionRef(fb.obj_id, fb.version, 'tracking')
                        cl_app = rw_apply(comb_ref, Value(f_ref), Value(g_ref), version_refs=(comb_ref, f_ref, g_ref))
                        lev_eq = torch.full((n_va,), 1.0 / max(1, n_tr), device=r_tr.device, dtype=torch.float64)
                        _eval_cand(cl_app, k_dof=1.25, lev_va=lev_eq, refs_ho=(comb_ref, f_ref, g_ref), rewrite_op='apply', ast_steps=4)

            # abstract + apply: synthesize parameter-abstracted combinator H and apply to (fa, fb)
            for fa in existing_laws:
                pa_tr = law_preds[fa.obj_id][tr_idx]
                pa_norm2 = pa_tr.square().sum(dim=-1)
                align = (r_tr * pa_tr).sum(dim=-1)
                good_a = (pa_norm2 > 1e-6) & (align > 0.25 * pa_norm2)
                bad_a = ~good_a
                if int(good_a.sum().item()) < 2 or int(bad_a.sum().item()) < 2:
                    continue
                mu_pos = sa_tr[good_a].mean(dim=0)
                mu_neg = sa_tr[bad_a].mean(dim=0)
                diff_sa = mu_pos - mu_neg
                diff_norm = float(diff_sa.norm().item())
                if diff_norm <= 1e-4:
                    continue
                normal = diff_sa / diff_norm
                proj_sa = sa_tr @ normal
                p_min = float(proj_sa[good_a].min().item())
                n_max = float(proj_sa[bad_a].max().item())
                thresh = 0.5 * (p_min + n_max) if p_min >= n_max else float((0.5 * (mu_pos + mu_neg) @ normal).item())
                center = normal * thresh
                va_gate = ((sa_va - center[None, :]) * normal[None, :]).sum(dim=-1) >= 0.0
                lev_va = torch.where(
                    va_gate,
                    1.0 / max(1, int(good_a.sum().item())),
                    1.0 / max(1, int(bad_a.sum().item())),
                ).double()
                comb_cl = rw_abstract(center, normal, mode='guard')
                f_ref = VersionRef(fa.obj_id, fa.version, 'tracking')
                shift_neg = r_tr[bad_a].mean(dim=0).detach().cpu()
                other_options: list[Any] = [None] + [fb for fb in existing_laws if fb.obj_id != fa.obj_id]
                for fb in other_options:
                    if fb is None:
                        g_term = Lambda('_u', Value(shift_neg))
                        refs_ho = (f_ref,)
                        k_dof = 1.75
                    else:
                        g_ref = VersionRef(fb.obj_id, fb.version, 'tracking')
                        g_term = Value(g_ref)
                        refs_ho = (f_ref, g_ref)
                        k_dof = 1.25
                    cl_ho = rw_apply(comb_cl, Value(f_ref), g_term, version_refs=refs_ho)
                    _eval_cand(
                        cl_ho,
                        k_dof=k_dof,
                        lev_va=lev_va,
                        refs_ho=refs_ho,
                        rewrite_op='abstract',
                        ast_steps=5,
                        new_comb={'closure': comb_cl, 'f_term': Value(f_ref), 'g_term': g_term, 'refs_ho': refs_ho},
                    )

            # compose: serial additive pairing of two existing callable laws
            for i_a, fa in enumerate(existing_laws):
                for fb in existing_laws[i_a + 1:]:
                    f_ref = VersionRef(fa.obj_id, fa.version, 'tracking')
                    g_ref = VersionRef(fb.obj_id, fb.version, 'tracking')
                    cl_cmp = rw_compose(Value(f_ref), Value(g_ref), version_refs=(f_ref, g_ref))
                    lev_eq = torch.full((n_va,), 1.0 / max(1, n_tr), device=r_tr.device, dtype=torch.float64)
                    _eval_cand(cl_cmp, k_dof=1.25, lev_va=lev_eq, refs_ho=(f_ref, g_ref), rewrite_op='compose', ast_steps=5)

    if not candidates:
        return None
    best = max(candidates, key=lambda c: float(c['selection_score']))
    if float(best['val_log_score_gain']) <= float(best['mdl_threshold']):
        return None
    return best


def classify_counterexample_disposition(
    target_id: str,
    source_version: int,
    sa_good: torch.Tensor,
    sa_bad: torch.Tensor,
    err_bad: float,
    noise_scale: float,
    *,
    extra_obs_good: dict | None = None,
    extra_obs_bad: dict | None = None,
    support_good: int = 1,
    support_bad: int = 1,
    shift_good: torch.Tensor | None = None,
    shift_bad: torch.Tensor | None = None,
    base_ref=None,
    inquiry_budget: bool = True,
) -> dict:
    """5-way causal-carrier counterexample disposition without hardcoded 7th slice or default zeroes."""
    from scripts.ib_local.lifecore_exec import (
        ContinuationVal,
        EditSpec,
        Guard,
        OutcomeStatus,
        Primitive,
        Value,
        Var,
        VersionRef,
    )

    if float(err_bad) <= 1.5 * max(float(noise_scale), 1e-6):
        return {'disposition': 'modeled_noise', 'edit': None, 'continuation': None, 'reason': 'within_modeled_noise'}

    sg = sa_good.detach().reshape(-1).cpu().float()
    sb = sa_bad.detach().reshape(-1).cpu().float()
    diff_sa = sg - sb
    sa_dist = float(diff_sa.norm().item())
    if sa_dist > 1e-3:
        normal = diff_sa / sa_dist
        center = 0.5 * (sg + sb)
        if (
            int(support_good) >= 2
            and int(support_bad) >= 2
            and shift_good is not None
            and shift_bad is not None
        ):
            shg = shift_good.detach().reshape(-1).cpu().float()
            shb = shift_bad.detach().reshape(-1).cpu().float()
            n_g, n_b = float(shg.norm().item()), float(shb.norm().item())
            if n_g > 1e-6 and n_b > 1e-6 and float((shg - shb).norm().item()) > 1e-3:
                cos_sim = float(torch.dot(shg, shb).item() / (n_g * n_b))
                if cos_sim < 0.2:
                    body = Guard(
                        pred_term=Primitive(
                            'latent_halfspace_allow',
                            (Var('ctx'), Value(center.tolist()), Value(normal.tolist()), Value(0.0)),
                        ),
                        then_term=Value(shg),
                        else_term=Value(shb),
                    )
                    edit = EditSpec(
                        target_id=str(target_id),
                        source_version=int(source_version),
                        edit_kind='replace_body',
                        payload={'body': body.to_dict(), 'event_name': 'counterexample_structure_split'},
                    )
                    return {
                        'disposition': 'split_structure',
                        'edit': edit,
                        'continuation': None,
                        'reason': 'regime_shift_divergence',
                    }
        edit = EditSpec(
            target_id=str(target_id),
            source_version=int(source_version),
            edit_kind='narrow_scope',
            payload={
                'center': center.tolist(),
                'normal': normal.tolist(),
                'event_name': 'counterexample_narrow',
            },
        )
        return {'disposition': 'narrow_scope', 'edit': edit, 'continuation': None, 'reason': 'sa_separable'}

    if extra_obs_good and extra_obs_bad:
        common_keys = [k for k in sorted(extra_obs_good) if k in extra_obs_bad]
        for key in common_keys:
            vg = torch.as_tensor(extra_obs_good[key], dtype=torch.float32).reshape(-1)
            vb = torch.as_tensor(extra_obs_bad[key], dtype=torch.float32).reshape(-1)
            if vg.shape != vb.shape or vg.numel() == 0:
                continue
            diff_obs = vg - vb
            obs_dist = float(diff_obs.norm().item())
            if obs_dist > 1e-3:
                obs_normal = diff_obs / obs_dist
                obs_center = 0.5 * (vg + vb)
                ref = base_ref if base_ref is not None else VersionRef(str(target_id), int(source_version), 'pinned')
                alt_t = Value(shift_bad.detach().cpu()) if shift_bad is not None else None
                cl_ext, transport = rw_extend_interface(
                    ref, str(key), center=obs_center, normal=obs_normal, alt_term=alt_t, version=int(source_version) + 1,
                )
                edit = EditSpec(
                    target_id=str(target_id),
                    source_version=int(source_version),
                    edit_kind='replace_body',
                    payload={'body': cl_ext.body.to_dict(), 'event_name': 'extend_interface_condition'},
                    transport=transport,
                )
                return {
                    'disposition': 'extend_condition',
                    'edit': edit,
                    'continuation': None,
                    'reason': f'observable_split:{key}',
                }

    if inquiry_budget:
        cont = ContinuationVal(
            waiting_var=f'distinguish:{target_id}',
            waiting_port='external:observation',
            reason=OutcomeStatus.OPEN_PREMISE,
            provenance={
                'kind': 'counterexample_inquiry',
                'target_id': str(target_id),
                'source_version': int(source_version),
            },
        )
        return {'disposition': 'emit_open_premise', 'edit': None, 'continuation': cont, 'reason': 'inseparable_need_evidence'}
    return {'disposition': 'defer', 'edit': None, 'continuation': None, 'reason': 'insufficient_evidence_or_budget'}


@torch.no_grad()
def propose_and_validate(
    engine,
    episodes: list[dict] | None = None,
    *,
    participant_id: str = 'mother',
    ridge: float = 0.25,
) -> dict | None:
    """Propose and prequentially validate a native D_exec law from unified grammar."""
    t0 = time.perf_counter()
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return None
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

    from scripts.ib_local.lifecore_change import get_lifecore_store
    store = get_lifecore_store(archive, discovered_records=records if records else None)
    chosen = _propose_from_dexec_grammar(
        model, store, s, a, psi_all, r_net, tr_idx, va_idx,
        role_slices, parent_ids, records, ridge=ridge, noise_prior=noise_prior,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if chosen is None:
        return None

    clock = int(model.memory.clock)

    closure_chosen = chosen['closure']
    new_comb_spec = chosen.get('new_combinator')
    comb_id_used = None
    if new_comb_spec is not None and store is not None:
        from scripts.ib_local.lifecore_exec import Value, VersionRef

        comb_obj = register_combinator(
            archive,
            store,
            new_comb_spec['closure'],
            clock=clock,
            metadata={
                'kind': 'higher_order_combinator',
                'participant_id': str(participant_id),
            },
        )
        comb_id_used = comb_obj.obj_id
        comb_ref = VersionRef(comb_obj.obj_id, comb_obj.version, 'tracking')
        refs_all = (comb_ref, *tuple(new_comb_spec['refs_ho']))
        closure_chosen = rw_apply(
            comb_ref,
            new_comb_spec['f_term'],
            new_comb_spec['g_term'],
            version_refs=refs_all,
        )
    deltas = (a_raw[tr_idx] - s_raw[tr_idx]).detach()
    best_delta = deltas[int(deltas.norm(dim=-1).argmax())] if len(deltas) else torch.zeros_like(s_raw[0])
    meta = {
        'participant_id': str(participant_id),
        'grammar_kind': str(chosen.get('grammar_kind', 'dexec')),
        'rewrite_op': str(chosen.get('rewrite_op', chosen.get('grammar_kind', 'dexec'))),
        **({'combinator_id': comb_id_used} if comb_id_used is not None else {}),
        'discovery_ms': float(elapsed_ms),
        'anchor_episode': episodes[-1]['episode_id'],
        'action_probe_delta': best_delta.float().cpu().tolist(),
        'supported_roles': list(chosen.get('supported_roles', ())),
        'parent_ids': list(chosen.get('parent_ids', ())),
        'comp_slot': int(chosen.get('comp_slot', -1)),
        'val_mse_before': float(chosen['val_mse_before']),
        'val_mse_after': float(chosen['val_mse_after']),
        'val_log_score_gain': float(chosen['val_log_score_gain']),
        'mdl_threshold': float(chosen['mdl_threshold']),
        'post_uses': 0,
        'cumulative_post_gain': 0.0,
        'scope_cuts': [],
        'reversal_count': 0,
    }
    meta.update(chosen.get('extra_metadata') or {})
    return register_dexec_law(
        archive,
        None,
        closure_chosen,
        created_clock=clock,
        touched_clock=clock,
        metadata=meta,
    )


@torch.no_grad()
def observe_consequence(engine, source_raw: torch.Tensor, action_raw: torch.Tensor,
                      outcome_raw: torch.Tensor) -> list[dict]:
    """Verify active discovered relations (both legacy & native D_exec) via persisted learner & meta-learner closures."""
    from scripts.ib_local.lifecore_change import (
        CONSEQUENCE_LEARNER_ID,
        canonical_lifecore,
        META_LEARNER_ID,
        commit_lifecore_change,
        get_lifecore_store,
        run_learner_closure,
        update_lifecore_usage,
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

        # Store mutable use and the last useful example apart from the semantic edit.
        if not canonical_lifecore(archive):
            _save_record(archive, rec)
        update_lifecore_usage(
            archive,
            store,
            rid,
            clock=clock,
            post_uses=rec['post_uses'],
            cumulative_post_gain=rec['cumulative_post_gain'],
            extra_updates={'last_good_sa': rec['last_good_sa']} if gain > 0.0 else None,
        )
        cur_obj = store.records.get(rid)
        cur_ver = int(cur_obj.version) if cur_obj is not None else int(rec.get('version', 1))
        cur_lc = cur_obj.lifecycle if cur_obj is not None else record_lifecycle_from_dict(rec)
        cl_env = cur_obj.closure.captured_env if cur_obj is not None else {}
        mu_in_vec = rec.get('mu_in')
        if mu_in_vec is None and isinstance(cl_env, dict):
            mu_in_vec = cl_env.get('mu_in')
        has_mu_in = mu_in_vec is not None
        center_list = None
        normal_list = None
        if has_mu_in:
            psi_star = item['psi'][0].detach().cpu()
            dim = len(mu_in_vec)
            psi_sub = psi_star[:dim]
            mu_sup = torch.tensor(mu_in_vec, dtype=psi_sub.dtype)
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
            'has_dexec_closure': bool(rec.get('dexec_closure') is not None or cur_obj is not None),
            'center': center_list,
            'normal': normal_list,
        }
        edit, learner_obj = run_learner_closure(
            store,
            CONSEQUENCE_LEARNER_ID,
            obs,
            strict_legacy_revocation=strict_legacy,
        )
        l_stats = dict(store.usage_stats.get(CONSEQUENCE_LEARNER_ID, {}))
        u_since = int(l_stats.get('uses_since_adapt', 0)) + 1
        w_rev = int(l_stats.get('window_reversals', 0))
        w_false_def = int(l_stats.get('window_false_deferrals', 0))
        obs_rev = int(l_stats.get('observed_reversals', 0))
        update_lifecore_usage(
            archive, store, CONSEQUENCE_LEARNER_ID, clock=clock,
            extra_updates={'uses_since_adapt': u_since},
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
            disp_info = None
            if gain < 0.0 and center_list is not None and normal_list is not None:
                sa_cur = torch.cat((s[0], a[0]), dim=-1).detach().cpu()
                anchor_sa = torch.tensor(rec['last_good_sa'], dtype=sa_cur.dtype) if 'last_good_sa' in rec else torch.zeros_like(sa_cur)
                disp_info = classify_counterexample_disposition(
                    rid,
                    cur_ver,
                    anchor_sa,
                    sa_cur,
                    err_after,
                    max(err_before, 1e-6),
                    support_good=int(rec.get('post_uses', 1)),
                    support_bad=int(new_obj.lifecycle.reversal_count) + 1,
                    inquiry_budget=True,
                )['disposition']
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
                **({'disposition': disp_info} if disp_info is not None else {}),
            )
            events.append(ev)

            if ev_name == 'counterexample_split':
                obs_rev += 1
                w_rev += 1
                update_lifecore_usage(
                    archive,
                    store,
                    CONSEQUENCE_LEARNER_ID,
                    clock=clock,
                    extra_updates={'observed_reversals': obs_rev, 'window_reversals': w_rev},
                )

        # Continuous evidence-driven meta-learning L_1 -> L_2 -> L_3 -> ...
        if learner_obj is not None and (
            (edit is not None and str(edit.payload.get('event_name', '')) == 'counterexample_split')
            or u_since >= 6
        ):
            cur_env = learner_obj.closure.captured_env
            meta_edit, meta_obj = run_learner_closure(
                store,
                META_LEARNER_ID,
                {
                    'learner_id': CONSEQUENCE_LEARNER_ID,
                    'learner_version': int(learner_obj.version),
                    'observed_reversals': obs_rev,
                    'window_reversals': w_rev,
                    'window_false_deferrals': w_false_def,
                    'uses_since_adapt': u_since,
                    'current_reversal_threshold': int(cur_env.get('reversal_threshold', 3)),
                    'current_proj_ratio': float(cur_env.get('reversal_proj_ratio', 0.25)),
                    'current_min_post_uses': int(cur_env.get('min_post_uses', 4)),
                },
                strict_legacy_revocation=strict_legacy,
            )
            if meta_edit is not None:
                new_learner = commit_lifecore_change(
                    archive,
                    store,
                    meta_edit,
                    clock=clock,
                    learner_id=None if meta_obj is None else meta_obj.obj_id,
                    learner_version=None if meta_obj is None else meta_obj.version,
                    outcome_info={'observed_reversals': obs_rev, 'window_reversals': w_rev, 'window_false_deferrals': w_false_def},
                )
                update_lifecore_usage(
                    archive,
                    store,
                    CONSEQUENCE_LEARNER_ID,
                    clock=clock,
                    extra_updates={'window_reversals': 0, 'window_false_deferrals': 0, 'uses_since_adapt': 0},
                )
                events.append(dict(
                    id=CONSEQUENCE_LEARNER_ID,
                    event='meta_learner_adapted',
                    mode=str(meta_edit.payload.get('event_name', 'adapt')),
                    version=int(new_learner.version),
                    observed_reversals=obs_rev,
                ))
    # Also sample up to 4 deferred non-falsified laws to detect false-deferral evidence
    deferred_laws = [
        o for oid, o in sorted(store.records.items())
        if oid.startswith('disc_rel:')
        and o.lifecycle.call_worth == 'deferred_uneconomical'
        and o.lifecycle.support_state != 'falsified'
    ][:4]
    if deferred_laws:
        for d_obj in deferred_laws:
            d_shift = evaluate_single_law(model, store, d_obj, s, a, include_deferred=True)[0]
            if float(d_shift.square().sum().item()) <= 1e-6:
                continue
            r_tot = (y - prior_body)[0]
            g_def = float(r_tot.square().mean().item()) - float((r_tot - d_shift).square().mean().item())
            if g_def > 1e-3:
                l_st = store.usage_stats.get(CONSEQUENCE_LEARNER_ID, {})
                update_lifecore_usage(
                    archive,
                    store,
                    CONSEQUENCE_LEARNER_ID,
                    clock=clock,
                    extra_updates={'window_false_deferrals': int(l_st.get('window_false_deferrals', 0)) + 1},
                )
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
        dm = item.get('dist_meta') or {}
        if isinstance(item.get('open_premise'), dict) or float(dm.get('open_mass', 0.0)) > 0.0:
            if open_candidate is None:
                open_candidate = (item['record'], item.get('open_premise') or {'port': Port.MOTHER.value, 'open_var': 'unknown_premise'})
        if bool(item['in_scope'][0].item()):
            mag = float(item['shift'][0].norm().item()) + float(dm.get('variance', 0.0))
            if mag > best_score:
                best_score = mag
                best_rec = item['record']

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
