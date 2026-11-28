"""Stage I closed-loop primitives: tempered shared-prior inheritance, use_ledger, and prospective forward utility (B_j).

Implements Stage I of `CGB_STAGE1_USE_LEDGER_AND_PRIOR_SATURATION_20261127.md`:
1. Read-only shared/parent prior inheritance (`collect_shared_prior_facts`) so fresh
   unknown pockets inherit the body's existing cross-context mechanism instead of
   resetting to a zero-evidence prior that inflates familiar routine replies.
2. Foreign-key `use_ledger` inside the existing SQLite `causal_archive` tracking which
   experience revised which relation/unknown and altered which future decision.
3. Non-leaking prospective forward utility snapshots (`forward_utility_snapshots`)
   measuring future out-of-pocket predictive improvement B_j with strict event_id
   deduplication and explicit distinction between `unmeasured`, `settled_zero`,
   `settled_pos`, and `settled_neg`.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import torch


def enabled(obj: Any) -> bool:
    return int(getattr(obj, 'stage1_prior_saturation_schema', 0) or 0) >= 1


def _table_columns(archive, table_name: str) -> set[str]:
    return {
        str(r[1])
        for r in archive.db.execute(f'PRAGMA table_info({table_name})').fetchall()
    }


def ensure_stage1_tables(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS use_ledger (
            use_id TEXT PRIMARY KEY,
            created_clock INTEGER NOT NULL,
            source_event_ids TEXT NOT NULL,
            action_id TEXT,
            reply_to_action_id TEXT,
            unknown_id TEXT NOT NULL,
            relation_id INTEGER NOT NULL,
            relation_version INTEGER NOT NULL,
            program_id TEXT,
            program_version INTEGER,
            premise_contract_hash TEXT NOT NULL,
            coordinate_version TEXT NOT NULL,
            used_at_decision TEXT NOT NULL,
            policy_version INTEGER NOT NULL,
            retrieved INTEGER NOT NULL,
            altered_decision INTEGER NOT NULL,
            prediction_before_norm REAL,
            prediction_after_norm REAL,
            observed_target_ids TEXT,
            settlement_id TEXT,
            measurement_status TEXT NOT NULL,
            compute_ms REAL NOT NULL DEFAULT 0.0,
            external_bytes INTEGER NOT NULL DEFAULT 0,
            replay_bytes INTEGER NOT NULL DEFAULT 0,
            provider_cost REAL NOT NULL DEFAULT 0.0,
            origin_op_id TEXT,
            realized_gain_nats REAL,
            eval_coord_mode TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS use_ledger_unknown_idx
            ON use_ledger(unknown_id, created_clock);
        CREATE TABLE IF NOT EXISTS forward_utility_snapshots (
            revision_id TEXT PRIMARY KEY,
            unknown_id TEXT NOT NULL,
            participant_id TEXT NOT NULL,
            premise_contract_hash TEXT NOT NULL,
            coordinate_version TEXT NOT NULL,
            created_clock INTEGER NOT NULL,
            expire_clock INTEGER NOT NULL,
            base_fact_ids TEXT NOT NULL,
            revised_fact_ids TEXT NOT NULL,
            prior_fact_ids TEXT NOT NULL,
            prior_weight REAL NOT NULL,
            matched_event_ids TEXT NOT NULL DEFAULT '[]',
            accumulated_gain REAL NOT NULL DEFAULT 0.0,
            weight_sum REAL NOT NULL DEFAULT 0.0,
            status TEXT NOT NULL,
            arch_version TEXT NOT NULL DEFAULT '',
            origin_op_id TEXT,
            template_id TEXT,
            eval_coord_mode TEXT NOT NULL DEFAULT '',
            admission_contract_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS forward_snapshots_pending_idx
            ON forward_utility_snapshots(status, participant_id, expire_clock);
    ''')
    ul_cols = _table_columns(archive, 'use_ledger')
    for col, ddl in (
        ('origin_op_id', 'TEXT'),
        ('realized_gain_nats', 'REAL'),
        ('eval_coord_mode', "TEXT NOT NULL DEFAULT ''"),
    ):
        if col not in ul_cols:
            archive.db.execute(f'ALTER TABLE use_ledger ADD COLUMN {col} {ddl}')
    fs_cols = _table_columns(archive, 'forward_utility_snapshots')
    for col, ddl in (
        ('arch_version', "TEXT NOT NULL DEFAULT ''"),
        ('origin_op_id', 'TEXT'),
        ('template_id', 'TEXT'),
        ('eval_coord_mode', "TEXT NOT NULL DEFAULT ''"),
        ('admission_contract_json', "TEXT NOT NULL DEFAULT '{}'"),
    ):
        if col not in fs_cols:
            archive.db.execute(f'ALTER TABLE forward_utility_snapshots ADD COLUMN {col} {ddl}')


def configure(
    engine,
    *,
    prior_weight: float = 0.5,
    max_prior_facts: int = 8,
    forward_window: int = 64,
) -> dict:
    w = float(prior_weight)
    if not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError('stage1 prior_weight must lie in [0, 1]')
    cap = max(1, int(max_prior_facts))
    win = max(1, int(forward_window))
    engine.stage1_prior_saturation_schema = 1
    engine.stage1_forward_window = win
    engine.model.stage1_prior_saturation_schema = 1
    engine.model.stage1_prior_weight = w
    engine.model.stage1_max_prior_facts = cap
    archive = getattr(engine.model, '_causal_archive', None)
    if archive is not None:
        ensure_stage1_tables(archive)
    return dict(schema=1, prior_weight=w, max_prior_facts=cap, forward_window=win)


def coordinate_version(model) -> str:
    enc = getattr(model, 'encoder', None)
    w = getattr(enc, 'weight', None)
    if w is None or not torch.is_tensor(w):
        return 'unknown_coord'
    return hashlib.sha256(w.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def coordinate_arch_version(model) -> str:
    """Hash architectural dimensions/modules only (invariant across normal SGD/CPD weight steps)."""
    if model is None:
        return 'unknown_arch'
    enc = getattr(model, 'encoder', None)
    w = getattr(enc, 'weight', None)
    mem = getattr(model, 'memory', None)
    raw_dim = int(mem.source.shape[-1]) if (mem is not None and hasattr(mem, 'source')) else (int(w.shape[1]) if torch.is_tensor(w) and w.ndim >= 2 else 0)
    enc_dim = int(getattr(enc, 'out_features', 0) or (int(w.shape[0]) if torch.is_tensor(w) and w.ndim >= 1 else 0))
    rb = getattr(model, 'relation_basis', None)
    rb_shapes = (
        [[int(s) for s in p.shape] for p in rb.parameters()]
        if rb is not None and hasattr(rb, 'parameters')
        else None
    )
    st4_branch = getattr(model, 'stage4_latent_branch', None)
    st4_dim = (
        int(sum(p.numel() for p in st4_branch.parameters()))
        if st4_branch is not None and hasattr(st4_branch, 'parameters')
        else 0
    )
    payload = json.dumps(
        dict(
            raw_dim=raw_dim,
            enc_dim=enc_dim,
            has_relation_basis=(rb is not None),
            relation_basis_shapes=rb_shapes,
            stage4_branch_numel=st4_dim,
        ),
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def mapping_version(model, *, kind: str = 'mother', transport: bool = False) -> str:
    """Hash every parameter & precision tensor determining `(x, y)` sufficient statistics."""
    if model is None:
        return 'unknown_map'
    h = hashlib.sha256()
    h.update(f'kind={kind};transport={int(bool(transport))};'.encode('utf-8'))

    def _hash_module(name: str, mod) -> None:
        if mod is None:
            return
        h.update(name.encode('utf-8'))
        if torch.is_tensor(mod):
            h.update(mod.detach().cpu().contiguous().numpy().tobytes())
            return
        if hasattr(mod, 'named_parameters'):
            for pn, p in sorted(mod.named_parameters(), key=lambda kv: kv[0]):
                h.update(pn.encode('utf-8'))
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
        if hasattr(mod, 'named_buffers'):
            for bn, b in sorted(mod.named_buffers(), key=lambda kv: kv[0]):
                h.update(bn.encode('utf-8'))
                h.update(b.detach().cpu().contiguous().numpy().tobytes())

    _hash_module('encoder', getattr(model, 'encoder', None))
    _hash_module('relation_basis', getattr(model, 'relation_basis', None))
    if not transport:
        _hash_module('long_predictor', getattr(model, 'long_predictor', None))
        if str(kind) in ('mother', 'Port.MOTHER', 'response'):
            _hash_module('mother_from_boundary', getattr(model, 'mother_from_boundary', None))
    ridge_val = getattr(model, 'causal_relation_ridge', None)
    if ridge_val is not None:
        rf = float(ridge_val.detach()) if torch.is_tensor(ridge_val) else float(ridge_val)
        h.update(f'ridge={rf:.8g}'.encode('utf-8'))
    return h.hexdigest()[:16]


def premise_contract_hash(
    participant_id: str,
    role: str,
    relation_id: int,
    transfer_prior_relation: int | None = None,
) -> str:
    payload = json.dumps(
        dict(
            participant_id=str(participant_id or 'mother'),
            role=str(role),
            relation_id=int(relation_id),
            transfer_prior_relation=(None if transfer_prior_relation is None else int(transfer_prior_relation)),
        ),
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def _extract_eid(fact_id: str) -> int | None:
    if isinstance(fact_id, str) and fact_id.startswith('episode:'):
        try:
            return int(fact_id.split(':', 1)[1])
        except ValueError:
            return None
    return None


@torch.no_grad()
def collect_shared_prior_facts(
    archive,
    bank,
    state,
    *,
    transfer_prior_relation: int | None = None,
    participant_id: str = 'mother',
    exclude_ids: set[int] | frozenset[int] = frozenset(),
    max_episode_id: int | None = None,
    max_facts: int = 8,
    source_condition: torch.Tensor | None = None,
    include_templates: bool | None = None,
    return_provenance: bool = False,
    allow_generic_fallback: bool = False,
):
    """Gather deterministic read-only parent/family/participant MOTHER facts with explicit provenance."""
    from scripts.ib_local.causal_relation_program import is_response_port
    from scripts.ib_local.shared_unknown_bindings import _evidence

    empty_prov = dict(template_ids=(), trial_requests=(), prior_scope='none', counts={})
    if archive is None or max_facts <= 0:
        return ((), empty_prov) if return_provenance else ()

    seen_eids = set(int(e) for e in exclude_ids)
    ordered_eids: list[int] = []
    scope_counts: dict[str, int] = {}
    used_templates: list[tuple[str, int]] = []
    seen_templates: set[tuple[str, int]] = set()
    trial_requests: list = []

    def _add_eid(eid: int, scope_tag: str = 'unknown', tmpl_ref: tuple[str, int] | None = None) -> bool:
        if eid <= 0 or eid in seen_eids:
            return False
        if max_episode_id is not None and eid >= max_episode_id:
            return False
        seen_eids.add(eid)
        ordered_eids.append(eid)
        scope_counts[scope_tag] = scope_counts.get(scope_tag, 0) + 1
        if tmpl_ref is not None and tmpl_ref not in seen_templates:
            seen_templates.add(tmpl_ref)
            used_templates.append(tmpl_ref)
        return len(ordered_eids) >= max_facts

    # 1. Explicit parent relation + current relation evidence ordered deterministically.
    rel_candidates: list[int] = []
    if transfer_prior_relation is not None and int(transfer_prior_relation) > 0:
        rel_candidates.append(int(transfer_prior_relation))
    cur_rel_id = int(getattr(state, 'identity', 0) or 0)
    if cur_rel_id > 0 and cur_rel_id not in rel_candidates:
        rel_candidates.append(cur_rel_id)

    for rid in rel_candidates:
        rows = archive.db.execute(
            'SELECT episode_id FROM evidence WHERE relation_id=? ORDER BY ordinal',
            (rid,),
        ).fetchall()
        for (eid,) in rows:
            if _add_eid(int(eid), 'relation_or_family'):
                break
        if len(ordered_eids) >= max_facts:
            break

    # 2. Sibling relations sharing the same family or parent in GenerativeBank.
    if len(ordered_eids) < max_facts and bank is not None and hasattr(bank, 'family'):
        fam_tensor = bank.family
        parent_tensor = getattr(bank, 'parent', None)
        target_fams: set[int] = set()
        for rid in rel_candidates:
            hits = torch.nonzero(bank.identity == rid).flatten().tolist()
            for idx in hits:
                fv = int(fam_tensor[idx])
                if fv > 0:
                    target_fams.add(fv)
                if parent_tensor is not None:
                    pv = int(parent_tensor[idx])
                    if pv > 0:
                        target_fams.add(pv)
        if target_fams:
            sibling_rids: list[int] = []
            for idx in torch.nonzero(bank.identity > 0).flatten().tolist():
                rid_i = int(bank.identity[idx])
                if rid_i in rel_candidates:
                    continue
                fv = int(fam_tensor[idx])
                pv = int(parent_tensor[idx]) if parent_tensor is not None else 0
                if fv in target_fams or pv in target_fams or rid_i in target_fams:
                    sibling_rids.append(rid_i)
            for rid in sorted(set(sibling_rids)):
                rows = archive.db.execute(
                    'SELECT episode_id FROM evidence WHERE relation_id=? ORDER BY ordinal',
                    (rid,),
                ).fetchall()
                for (eid,) in rows:
                    if _add_eid(int(eid), 'relation_or_family'):
                        break
                if len(ordered_eids) >= max_facts:
                    break

    # 2b. Active Stage II ProgramTemplate evidence matching current scope/relation.
    use_templates = include_templates
    if use_templates is None:
        engine_obj = getattr(archive, 'engine', None)
        model_obj = None if engine_obj is None else getattr(engine_obj, 'model', None)
        use_templates = (
            int(getattr(model_obj, 'stage2_generative_templates_schema', 0) or 0) >= 1
            or int(getattr(engine_obj, 'stage2_generative_templates_schema', 0) or 0) >= 1
        )
    if use_templates:
        has_tmpls = archive.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='generative_templates'"
        ).fetchone()
        if has_tmpls is not None:
            from scripts.ib_local.compositional_contracts import template_counterfactual_score
            from scripts.ib_local.stage2_generative_templates import (
                common_event_prequential_scores,
                list_templates,
            )
            active_tmpls = list_templates(archive, active_only=True)
            probation_composed = []
            eligible_active = []
            for tmpl in active_tmpls:
                if tmpl.metadata.get('seed') or not tmpl.evidence_refs:
                    continue
                if source_condition is not None and not bool(tmpl.applicable(source_condition).all()):
                    continue
                is_prob_comp = bool(
                    tmpl.metadata.get('composed_from')
                    and tmpl.metadata.get('lifecycle_status') == 'probation'
                )
                if is_prob_comp:
                    probation_composed.append(tmpl)
                    continue
                eligible_active.append(tmpl)

            # Rank active templates by compatible common-event prequential predictive log-score
            # (never raw dl_gain_nats where atomic total MDL buries promoted per-dim counterfactuals).
            eng_obj = getattr(archive, 'engine', None)
            mdl_obj = None if eng_obj is None else getattr(eng_obj, 'model', None)
            cver_rank = coordinate_version(mdl_obj) if mdl_obj is not None else ''
            preq_map = (
                common_event_prequential_scores(
                    archive, eligible_active, target_port='mother', coord_ver=cver_rank,
                )
                if eligible_active
                else {}
            )

            def _active_rank_key(t):
                pq = preq_map.get(str(t.template_id))
                has_preq = 1 if (pq is not None and pq.measured_status == 'measured') else 0
                preq_val = float(pq.value) if has_preq else 0.0
                cf_q = template_counterfactual_score(t, coord_ver=cver_rank)
                cf_val = float(cf_q.value) if cf_q.measured_status == 'measured' else 0.0
                is_promoted_comp = 1 if (
                    t.metadata.get('composed_from')
                    and str(t.metadata.get('lifecycle_status', 'active')) == 'active'
                ) else 0
                return (has_preq, preq_val, cf_val, is_promoted_comp, int(t.amortized_uses), str(t.template_id))

            eligible_active.sort(key=_active_rank_key, reverse=True)
            promoted_composed_pool = []
            for tmpl in eligible_active:
                is_promoted_comp = bool(
                    tmpl.metadata.get('composed_from')
                    and str(tmpl.metadata.get('lifecycle_status', 'active')) == 'active'
                )
                if is_promoted_comp:
                    promoted_composed_pool.append(tmpl)
                if len(ordered_eids) >= max_facts:
                    continue
                tmpl_ref = (str(tmpl.template_id), int(tmpl.version))
                for ref in tmpl.evidence_refs:
                    eid = _extract_eid(ref)
                    if eid is not None and _add_eid(eid, 'template_matched', tmpl_ref):
                        break

            # Allow promoted composed templates (which share evidence_refs with their parent atomic template)
            # to be genuinely reused post-promotion when their evidence overlaps selected episodes and their
            # prequential predictive score is competitive with (or unmeasured-neutral relative to) their parent.
            attached_comp = sum(
                1 for tid, _ in used_templates
                if any(
                    str(t.template_id) == tid and bool(t.metadata.get('composed_from'))
                    for t in promoted_composed_pool
                )
            )
            ordered_eid_set = set(ordered_eids)
            used_tid_set = {tid for tid, _ in used_templates}
            for comp_t in promoted_composed_pool:
                if attached_comp >= 2:
                    break
                comp_ref = (str(comp_t.template_id), int(comp_t.version))
                if comp_ref in seen_templates:
                    continue
                parent_tid = str(comp_t.metadata.get('parent_template_id') or comp_t.parent_id or '')
                comp_eids = [e for e in (_extract_eid(r) for r in comp_t.evidence_refs) if e is not None]
                parent_active = bool(parent_tid and parent_tid in used_tid_set)
                overlaps_selected = bool(ordered_eid_set and any(e in ordered_eid_set for e in comp_eids))
                if not (parent_active or overlaps_selected):
                    continue
                pq_c = preq_map.get(str(comp_t.template_id))
                pq_p = preq_map.get(parent_tid) if parent_tid else None
                if (
                    pq_c is not None and pq_p is not None
                    and pq_c.measured_status == 'measured' and pq_p.measured_status == 'measured'
                    and float(pq_c.value) < float(pq_p.value) - 0.25
                ):
                    continue
                seen_templates.add(comp_ref)
                used_templates.append(comp_ref)
                used_tid_set.add(str(comp_t.template_id))
                scope_counts['template_matched'] = scope_counts.get('template_matched', 0) + 1
                attached_comp += 1

            # Emit an explicit TrialEvaluationRequest for the least-tested applicable probation composed template,
            # keeping formal prediction template_ids completely neutral while guaranteeing real evaluation traffic.
            if probation_composed:
                from scripts.ib_local.compositional_contracts import TrialEvaluationRequest
                probation_composed.sort(
                    key=lambda t: (
                        int(t.metadata.get('probation_uses', 0) or 0),
                        int(t.amortized_uses),
                        str(t.template_id),
                    )
                )
                trial_tmpl = probation_composed[0]
                trial_requests.append(
                    TrialEvaluationRequest(
                        template_id=str(trial_tmpl.template_id),
                        version=int(trial_tmpl.version),
                        parent_template_id=(
                            str(trial_tmpl.metadata.get('parent_template_id') or trial_tmpl.parent_id)
                            if (trial_tmpl.metadata.get('parent_template_id') or trial_tmpl.parent_id)
                            else None
                        ),
                        lifecycle_status='probation',
                        reason='probation_trial_slot',
                    )
                )

    # 3. Participant-matched historical episodes from unknown_turns / episodes.
    has_turns_table = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='unknown_turns'"
    ).fetchone()
    turns_nonempty = False
    if has_turns_table is not None:
        turns_nonempty = archive.db.execute('SELECT 1 FROM unknown_turns LIMIT 1').fetchone() is not None
    if len(ordered_eids) < max_facts and has_turns_table is not None:
        if max_episode_id is not None:
            rows = archive.db.execute(
                'SELECT t.episode_id, u.payload FROM unknown_turns t '
                'JOIN unknown_bindings u ON u.id = t.unknown_id '
                'WHERE t.episode_id < ? ORDER BY t.episode_id DESC LIMIT 64',
                (int(max_episode_id),),
            ).fetchall()
        else:
            rows = archive.db.execute(
                'SELECT t.episode_id, u.payload FROM unknown_turns t '
                'JOIN unknown_bindings u ON u.id = t.unknown_id '
                'ORDER BY t.episode_id DESC LIMIT 64'
            ).fetchall()
        for eid, raw_payload in rows:
            try:
                p = json.loads(raw_payload)
            except Exception:
                continue
            pid = str(p.get('participant_id') or p.get('receiver') or 'mother')
            if pid == participant_id and _add_eid(int(eid), 'participant_matched'):
                break

    # 4. Generic episode fallback ONLY when explicitly allowed or when no participant turns exist.
    if len(ordered_eids) < max_facts and (allow_generic_fallback or not turns_nonempty):
        if max_episode_id is not None:
            rows = archive.db.execute(
                'SELECT id FROM episodes WHERE id < ? ORDER BY id DESC LIMIT 64',
                (int(max_episode_id),),
            ).fetchall()
        else:
            rows = archive.db.execute(
                'SELECT id FROM episodes ORDER BY id DESC LIMIT 64'
            ).fetchall()
        for (eid,) in rows:
            if _add_eid(int(eid), 'generic_fallback'):
                break

    prior_evidences = []
    for eid in sorted(ordered_eids):
        try:
            evs = _evidence(archive, eid)
        except (ValueError, KeyError):
            continue
        for ev in evs:
            if is_response_port(ev.kind) and ev.observed:
                prior_evidences.append(ev)
                break
    out_evs = tuple(prior_evidences[:max_facts])
    if not return_provenance:
        return out_evs
    dominant_scope = 'none'
    for tag in ('template_matched', 'relation_or_family', 'participant_matched', 'generic_fallback'):
        if scope_counts.get(tag, 0) > 0:
            dominant_scope = tag
            break
    prov = dict(
        template_ids=tuple(used_templates),
        trial_requests=tuple(trial_requests),
        prior_scope=dominant_scope,
        counts=scope_counts,
    )
    return out_evs, prov


def has_use_ledger_settlement(archive, settlement_id: str | None) -> bool:
    if archive is None or not settlement_id:
        return False
    ensure_stage1_tables(archive)
    row = archive.db.execute(
        'SELECT 1 FROM use_ledger WHERE settlement_id=? LIMIT 1',
        (str(settlement_id),),
    ).fetchone()
    return row is not None


def record_use_ledger(
    archive,
    *,
    use_id: str,
    created_clock: int,
    source_event_ids: tuple[str, ...] | list[str],
    action_id: str | None,
    reply_to_action_id: str | None,
    unknown_id: str,
    relation_id: int,
    relation_version: int,
    program_id: str | None,
    program_version: int | None,
    premise_hash: str,
    coord_ver: str,
    used_at_decision: str,
    policy_version: int,
    retrieved: bool,
    altered_decision: bool,
    prediction_before_norm: float | None,
    prediction_after_norm: float | None,
    observed_target_ids: tuple[str, ...] | list[str],
    settlement_id: str | None,
    measurement_status: str,
    compute_ms: float = 0.0,
    external_bytes: int = 0,
    replay_bytes: int = 0,
    provider_cost: float = 0.0,
    origin_op_id: str | None = None,
    realized_gain_nats: float | None = None,
    eval_coord_mode: str = '',
) -> None:
    if archive is None:
        return
    ensure_stage1_tables(archive)
    with archive.db:
        archive.db.execute(
            '''INSERT OR REPLACE INTO use_ledger (
                use_id, created_clock, source_event_ids, action_id, reply_to_action_id,
                unknown_id, relation_id, relation_version, program_id, program_version,
                premise_contract_hash, coordinate_version, used_at_decision, policy_version,
                retrieved, altered_decision, prediction_before_norm, prediction_after_norm,
                observed_target_ids, settlement_id, measurement_status, compute_ms,
                external_bytes, replay_bytes, provider_cost,
                origin_op_id, realized_gain_nats, eval_coord_mode
            ) VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )''',
            (
                str(use_id),
                int(created_clock),
                json.dumps(list(source_event_ids)),
                action_id,
                reply_to_action_id,
                str(unknown_id),
                int(relation_id),
                int(relation_version),
                program_id,
                program_version,
                str(premise_hash),
                str(coord_ver),
                str(used_at_decision),
                int(policy_version),
                1 if retrieved else 0,
                1 if altered_decision else 0,
                None if prediction_before_norm is None else float(prediction_before_norm),
                None if prediction_after_norm is None else float(prediction_after_norm),
                json.dumps(list(observed_target_ids)),
                settlement_id,
                str(measurement_status),
                float(compute_ms),
                int(external_bytes),
                int(replay_bytes),
                float(provider_cost),
                (None if origin_op_id is None else str(origin_op_id)),
                (None if realized_gain_nats is None else float(realized_gain_nats)),
                str(eval_coord_mode or ''),
            ),
        )


def build_evaluation_admission_record(
    participant_id: str,
    role: str,
    unknown_id: str,
    relation_id: int,
    *,
    transfer_prior_relation: int | None = None,
    concern_version: int = 1,
    scope_signature: str = 'any',
    allowed_transfer_relations: tuple[int, ...] | list[int] = (),
) -> dict:
    """Explicit pre-outcome admission contract governing cross-time/cross-concern snapshot scoring."""
    allowed = sorted(
        {int(r) for r in allowed_transfer_relations if int(r) > 0}
        | ({int(transfer_prior_relation)} if (transfer_prior_relation is not None and int(transfer_prior_relation) > 0) else set())
    )
    return dict(
        participant_id=str(participant_id or 'mother'),
        role=str(role or 'mother'),
        unknown_id=str(unknown_id),
        relation_id=int(relation_id),
        transfer_prior_relation=(None if transfer_prior_relation is None else int(transfer_prior_relation)),
        concern_version=int(concern_version),
        scope_signature=str(scope_signature or 'any'),
        allowed_transfer_relations=allowed,
        premise_hash=premise_contract_hash(
            str(participant_id or 'mother'),
            str(role or 'mother'),
            int(relation_id),
            transfer_prior_relation=transfer_prior_relation,
        ),
    )


def admission_contract_matches(
    snapshot_contract: dict | None,
    incoming_contract: dict | None,
) -> tuple[bool, str]:
    """Validate whether an incoming observation is admissible for a recorded snapshot."""
    if not snapshot_contract or not incoming_contract:
        return False, 'missing_contract'
    if str(snapshot_contract.get('participant_id', 'mother')) != str(incoming_contract.get('participant_id', 'mother')):
        return False, 'participant_mismatch'
    s_role = snapshot_contract.get('role')
    i_role = incoming_contract.get('role')
    if s_role and i_role and str(s_role) != str(i_role):
        return False, 'role_mismatch'
    s_scope = str(snapshot_contract.get('scope_signature') or 'any')
    i_scope = str(incoming_contract.get('scope_signature') or 'any')
    if s_scope != 'any' and i_scope != 'any' and s_scope != i_scope:
        return False, 'scope_mismatch'
    s_prem = snapshot_contract.get('premise_hash')
    i_prem = incoming_contract.get('premise_hash')
    s_uid = snapshot_contract.get('unknown_id')
    i_uid = incoming_contract.get('unknown_id')
    s_cv = snapshot_contract.get('concern_version')
    i_cv = incoming_contract.get('concern_version')
    if s_prem and i_prem and str(s_prem) == str(i_prem):
        uid_ok = (not s_uid or not i_uid or str(s_uid) == str(i_uid))
        cv_ok = (s_cv is None or i_cv is None or int(s_cv) == int(i_cv))
        if uid_ok and cv_ok:
            return True, 'exact_concern'
    s_rel = snapshot_contract.get('relation_id')
    i_rel = incoming_contract.get('relation_id')
    i_allowed = {int(x) for x in (incoming_contract.get('allowed_transfer_relations') or ()) if int(x) > 0}
    s_allowed = {int(x) for x in (snapshot_contract.get('allowed_transfer_relations') or ()) if int(x) > 0}
    if s_rel is not None and int(s_rel) > 0 and int(s_rel) in i_allowed:
        return True, 'explicit_transfer_relation'
    if i_rel is not None and int(i_rel) > 0 and int(i_rel) in s_allowed:
        return True, 'explicit_transfer_relation'
    s_prior = snapshot_contract.get('transfer_prior_relation')
    i_prior = incoming_contract.get('transfer_prior_relation')
    if (s_prior is not None and i_rel is not None and int(s_prior) > 0 and int(s_prior) == int(i_rel)) or (
        i_prior is not None and s_rel is not None and int(i_prior) > 0 and int(i_prior) == int(s_rel)
    ):
        return True, 'explicit_transfer_relation'
    return False, 'premise_mismatch'


def record_forward_snapshot(
    engine,
    *,
    revision_id: str,
    unknown_id: str,
    participant_id: str,
    premise_hash: str,
    base_facts,
    revised_facts,
    prior_facts,
    prior_weight: float,
    current_clock: int,
    origin_op_id: str | None = None,
    template_id: str | None = None,
    admission_contract: dict | None = None,
) -> None:
    archive = getattr(engine.model, '_causal_archive', None)
    if archive is None:
        return
    ensure_stage1_tables(archive)
    window = int(getattr(engine, 'stage1_forward_window', 64) or 64)
    base_ids = [e for e in (_extract_eid(f.fact_id) for f in base_facts) if e is not None]
    rev_ids = [e for e in (_extract_eid(f.fact_id) for f in revised_facts) if e is not None]
    prior_ids = [e for e in (_extract_eid(f.fact_id) for f in prior_facts) if e is not None]
    contract = dict(admission_contract) if admission_contract is not None else dict(
        participant_id=str(participant_id or 'mother'),
        unknown_id=str(unknown_id),
        premise_hash=str(premise_hash),
        concern_version=1,
        scope_signature='any',
        allowed_transfer_relations=[],
    )
    contract_json = json.dumps(contract, sort_keys=True, separators=(',', ':'))
    with archive.db:
        archive.db.execute(
            '''INSERT OR REPLACE INTO forward_utility_snapshots (
                revision_id, unknown_id, participant_id, premise_contract_hash, coordinate_version,
                created_clock, expire_clock, base_fact_ids, revised_fact_ids, prior_fact_ids,
                prior_weight, matched_event_ids, accumulated_gain, weight_sum, status,
                arch_version, origin_op_id, template_id, eval_coord_mode, admission_contract_json
            ) VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,'[]',0.0,0.0,'pending',?,?,?,'',?
            )''',
            (
                str(revision_id),
                str(unknown_id),
                str(participant_id or 'mother'),
                str(premise_hash),
                coordinate_version(engine.model),
                int(current_clock),
                int(current_clock) + window,
                json.dumps(base_ids),
                json.dumps(rev_ids),
                json.dumps(prior_ids),
                float(prior_weight),
                coordinate_arch_version(engine.model),
                (None if origin_op_id is None else str(origin_op_id)),
                (None if template_id is None else str(template_id)),
                contract_json,
            ),
        )


def _load_facts_by_ids(archive, eids: list[int]):
    from scripts.ib_local.causal_relation_program import is_response_port
    from scripts.ib_local.shared_unknown_bindings import _evidence
    loaded = []
    for eid in eids:
        try:
            evs = _evidence(archive, int(eid))
        except (ValueError, KeyError):
            continue
        for ev in evs:
            if is_response_port(ev.kind) and ev.observed:
                loaded.append(ev)
                break
    return tuple(loaded)


@torch.no_grad()
def score_forward_snapshots_on_arrival(
    engine,
    *,
    incoming_evidence,
    event_id: str,
    participant_id: str,
    current_clock: int,
    premise_hash: str | None = None,
    admission_contract: dict | None = None,
) -> list[dict]:
    """Evaluate pending forward utility snapshots on newly arrived observation under mandatory admission/coord contract."""
    from dataclasses import replace
    from scripts.ib_local.causal_relation_program import Port, RelationState, log_score, mechanism

    archive = getattr(engine.model, '_causal_archive', None)
    if archive is None or incoming_evidence is None:
        return []
    ensure_stage1_tables(archive)
    clock_i = int(current_clock)
    pid = str(participant_id or 'mother')
    cur_coord = coordinate_version(engine.model)
    cur_arch = coordinate_arch_version(engine.model)

    # Finalize expired pending snapshots first, preserving explicit distinction
    # between `unmeasured` (no qualifying arrival), `incompatible_arch`, and `settled_zero`.
    expired = archive.db.execute(
        "SELECT revision_id, accumulated_gain, weight_sum, arch_version FROM forward_utility_snapshots "
        "WHERE status='pending' AND expire_clock < ?",
        (clock_i,),
    ).fetchall()
    if expired:
        with archive.db:
            for rev_id, acc, wsum, r_arch in expired:
                if float(wsum) <= 0.0:
                    st = 'incompatible_arch' if (r_arch and str(r_arch) != str(cur_arch)) else 'unmeasured'
                else:
                    mean_g = float(acc) / float(wsum)
                    st = 'settled_pos' if mean_g > 1e-4 else ('settled_neg' if mean_g < -1e-4 else 'settled_zero')
                archive.db.execute(
                    'UPDATE forward_utility_snapshots SET status=? WHERE revision_id=?',
                    (st, rev_id),
                )

    if premise_hash is None and admission_contract is None:
        return []

    candidates = archive.db.execute(
        "SELECT revision_id, unknown_id, premise_contract_hash, coordinate_version, arch_version, "
        "base_fact_ids, revised_fact_ids, prior_fact_ids, prior_weight, matched_event_ids, "
        "accumulated_gain, weight_sum, admission_contract_json "
        "FROM forward_utility_snapshots "
        "WHERE status='pending' AND participant_id=? AND created_clock < ? AND expire_clock >= ? "
        "ORDER BY created_clock ASC LIMIT 16",
        (pid, clock_i, clock_i),
    ).fetchall()
    if not candidates:
        return []

    incoming_eid = _extract_eid(str(event_id))
    ridge = float(getattr(engine, 'relation_ridge', 0.1))
    model = engine.model
    enc_target = incoming_evidence.outcome if incoming_evidence.encoded else model.encoder(incoming_evidence.outcome)
    m = model.memory
    empty_t = torch.empty(0, dtype=torch.long, device=m.slots.device if hasattr(m, 'slots') else model.encoder.weight.device)
    empty_b = torch.empty(0, dtype=torch.bool, device=empty_t.device)

    results: list[dict] = []
    for (
        rev_id,
        uid,
        row_premise_hash,
        row_coord_ver,
        row_arch_ver,
        base_json,
        rev_json,
        prior_json,
        p_weight,
        matched_json,
        acc_gain,
        w_sum,
        row_contract_json,
    ) in candidates:
        arch_s = str(row_arch_ver or '')
        if arch_s:
            if arch_s != str(cur_arch):
                continue
            eval_mode = 'exact_coord' if str(row_coord_ver) == str(cur_coord) else 'same_eval_coord_recomputed'
        else:
            if str(row_coord_ver) != str(cur_coord):
                continue
            eval_mode = 'exact_coord'
        if admission_contract is not None:
            try:
                snap_contract = json.loads(row_contract_json or '{}')
            except Exception:
                snap_contract = {}
            if not snap_contract:
                snap_contract = dict(participant_id=pid, unknown_id=str(uid), premise_hash=str(row_premise_hash))
            ok_adm, adm_mode = admission_contract_matches(snap_contract, admission_contract)
            if not ok_adm:
                continue
        else:
            if str(row_premise_hash) != str(premise_hash):
                continue
            adm_mode = 'premise_hash'
        matched = list(json.loads(matched_json))
        ev_key = str(event_id)
        if ev_key in matched:
            continue
        base_ids = [int(x) for x in json.loads(base_json)]
        rev_ids = [int(x) for x in json.loads(rev_json)]
        prior_ids = [int(x) for x in json.loads(prior_json)]
        if incoming_eid is not None and (incoming_eid in base_ids or incoming_eid in rev_ids):
            continue

        base_facts = _load_facts_by_ids(archive, base_ids)
        rev_facts = _load_facts_by_ids(archive, rev_ids)
        # Deduplicate inherited prior_facts against base/revised local facts so no episode is double-counted.
        prior_facts = _load_facts_by_ids(archive, prior_ids)
        pw = float(p_weight)

        st_base = RelationState(
            identity=0, generation=0, version=0, index=0,
            slots=empty_t, stamps=empty_t, valid=empty_b,
            constraints=base_facts, evidence_bound=True,
            prior_constraints=prior_facts, prior_weight=pw,
        )
        st_rev = replace(st_base, constraints=rev_facts)

        d_base = mechanism(model, st_base, incoming_evidence.source, incoming_evidence.action,
                           kind=Port.MOTHER, ridge=ridge)
        d_rev = mechanism(model, st_rev, incoming_evidence.source, incoming_evidence.action,
                          kind=Port.MOTHER, ridge=ridge)
        s_base = float(log_score(d_base, enc_target).mean())
        s_rev = float(log_score(d_rev, enc_target).mean())
        delta = s_rev - s_base

        matched.append(ev_key)
        new_acc = float(acc_gain) + delta
        new_w = float(w_sum) + 1.0
        with archive.db:
            archive.db.execute(
                'UPDATE forward_utility_snapshots SET matched_event_ids=?, accumulated_gain=?, weight_sum=?, eval_coord_mode=? '
                'WHERE revision_id=?',
                (json.dumps(matched), new_acc, new_w, eval_mode, rev_id),
            )
        results.append(dict(
            revision_id=rev_id,
            unknown_id=uid,
            event_id=ev_key,
            delta=delta,
            accumulated_gain=new_acc,
            mean_gain=new_acc / new_w,
            observations=int(new_w),
            eval_coord_mode=eval_mode,
            admission_match_mode=adm_mode,
        ))
    return results
