"""Unified SQLite-backed Change Engine & Executable D_exec Learners (S02).

Makes learning rules L_t themselves versioned D_exec closures stored in
lifecore_object_versions, producing first-class EditSpec deltas (both for
data/discovered laws and for learning rules L_{t+1} = L_t oplus delta L_t)
committed transactionally to lifecore_change_log.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from scripts.ib_local.lifecore_exec import (
    ArrowTy,
    ClosureVal,
    EditSpec,
    EditTy,
    Guard,
    Lambda,
    LifecycleState,
    LifecoreObject,
    LifecoreStore,
    OutcomeStatus,
    Primitive,
    PrimitiveRegistry,
    ScalarTy,
    Term,
    Value,
    Var,
    VersionRef,
    apply_edit,
    eval_term,
    value_from_dict,
    value_to_dict,
)

CONSEQUENCE_LEARNER_ID = "lifecore:learner:consequence"
META_LEARNER_ID = "lifecore:learner:meta_consequence"


def _archive_is_writable(archive) -> bool:
    if archive is None or getattr(archive, "db", None) is None:
        return False
    flag = getattr(archive, "_lifecore_writable", None)
    if flag is not None:
        return bool(flag)
    return True


def ensure_lifecore_change_tables(archive) -> bool:
    """Ensure SQLite tables for object versions and change logs exist; returns False on read-only DBs."""
    if archive is None or getattr(archive, "db", None) is None:
        return False
    if getattr(archive, "_lifecore_change_tables_ready", False):
        return _archive_is_writable(archive)
    try:
        archive.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS lifecore_object_versions (
                obj_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                closure_json TEXT NOT NULL,
                lifecycle_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                parent_refs_json TEXT NOT NULL,
                created_clock INTEGER NOT NULL,
                is_head INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (obj_id, version)
            );
            CREATE INDEX IF NOT EXISTS idx_lifecore_obj_head
                ON lifecore_object_versions (obj_id, is_head, version);
            CREATE TABLE IF NOT EXISTS lifecore_change_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                clock INTEGER NOT NULL,
                target_id TEXT NOT NULL,
                source_version INTEGER NOT NULL,
                target_version INTEGER NOT NULL,
                learner_id TEXT,
                learner_version INTEGER,
                edit_kind TEXT NOT NULL,
                edit_json TEXT NOT NULL,
                outcome_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_lifecore_change_target
                ON lifecore_change_log (target_id, seq);
            """
        )
        archive._lifecore_writable = True
        archive._lifecore_change_tables_ready = True
        return True
    except sqlite3.OperationalError:
        archive._lifecore_writable = False
        archive._lifecore_change_tables_ready = True
        return False


def _lc_is_reversal(obs: dict[str, Any], proj_ratio: float) -> bool:
    shift_norm2 = float(obs.get("shift_norm2", 0.0))
    if shift_norm2 <= 1e-6:
        return False
    proj = float(obs.get("proj", 0.0))
    return bool(proj < -float(proj_ratio) * shift_norm2)


def _lc_propose_counterexample_edit(obs: dict[str, Any], reversal_threshold: int) -> EditSpec | None:
    center = obs.get("center")
    normal = obs.get("normal")
    if center is None or normal is None:
        return None
    target_id = str(obs["target_id"])
    source_version = int(obs.get("source_version", 1))
    rev_count = int(obs.get("reversal_count", 0)) + 1
    cum_gain = float(obs.get("cumulative_post_gain", 0.0))
    strict_legacy = bool(obs.get("strict_legacy_revocation", False))
    falsified = bool(rev_count >= int(reversal_threshold) and cum_gain < 0.0)
    is_native_dexec = bool(obs.get("has_dexec_closure", False)) and not bool(obs.get("has_mu_in", False))
    clock = int(obs.get("clock", 0))

    if is_native_dexec and not falsified:
        pred = Primitive(
            "latent_halfspace_allow",
            (Var("ctx"), Value(center), Value(normal), Value(float(obs.get("halfspace_threshold", 0.0)))),
        )
        # Keep EditSpec first-class and self-contained inside D_exec
        return EditSpec(
            target_id=target_id,
            source_version=source_version,
            edit_kind="refine_guard",
            payload={
                "predicate": pred.to_dict(),
                "else_term": None,
                "support_state": "scoped",
                "reversal_count": rev_count,
                "scope_cut": {"center": center, "normal": normal, "clock": clock},
                "event_name": "counterexample_split",
            },
        )

    if falsified:
        return EditSpec(
            target_id=target_id,
            source_version=source_version,
            edit_kind="update_lifecycle",
            payload={
                "support_state": "falsified",
                "call_worth": "deferred_uneconomical",
                "residency": "warm",
                "legacy_status": "revoked",
                "reversal_count": rev_count,
                "scope_cut": {"center": center, "normal": normal, "clock": clock},
                "event_name": "counterexample_split",
                "status": "revoked",
            },
        )

    return EditSpec(
        target_id=target_id,
        source_version=source_version,
        edit_kind="update_lifecycle",
        payload={
            "support_state": "scoped",
            "call_worth": "callable",
            "residency": "hot",
            "legacy_status": "active",
            "reversal_count": rev_count,
            "scope_cut": {"center": center, "normal": normal, "clock": clock},
            "event_name": "counterexample_split",
            "status": "active",
        },
    )


def _lc_should_defer_negative_gain(obs: dict[str, Any], min_post_uses: int) -> bool:
    if float(obs.get("shift_norm2", 0.0)) <= 1e-6:
        return False
    if str(obs.get("status", "active")) != "active":
        return False
    post_uses = int(obs.get("post_uses", 0))
    cum_gain = float(obs.get("cumulative_post_gain", 0.0))
    mse_gain_val = max(1e-4, float(obs.get("mse_gain_val", 0.0)))
    return bool((post_uses >= int(min_post_uses) and cum_gain < 0.0) or cum_gain < -mse_gain_val)


def _lc_propose_defer_edit(obs: dict[str, Any], strict_legacy_default: bool) -> EditSpec:
    target_id = str(obs["target_id"])
    source_version = int(obs.get("source_version", 1))
    strict_legacy = bool(obs.get("strict_legacy_revocation", strict_legacy_default))
    rev_count = int(obs.get("reversal_count", 0))
    cur_support = str(obs.get("support_state", "supported"))
    if strict_legacy:
        return EditSpec(
            target_id=target_id,
            source_version=source_version,
            edit_kind="update_lifecycle",
            payload={
                "support_state": "unverified_legacy_revoked",
                "call_worth": "deferred_uneconomical",
                "residency": "warm",
                "legacy_status": "revoked",
                "reversal_count": rev_count,
                "status": "revoked",
                "event_name": "revoked_negative_post_gain",
            },
        )
    # Four-axis S02 invariant: economic deferral NEVER falsifies truth support_state!
    preserved_support = cur_support if cur_support in ("supported", "scoped") else "supported"
    return EditSpec(
        target_id=target_id,
        source_version=source_version,
        edit_kind="update_lifecycle",
        payload={
            "support_state": preserved_support,
            "call_worth": "deferred_uneconomical",
            "residency": "warm",
            "legacy_status": "deferred",
            "reversal_count": rev_count,
            "status": "deferred",
            "event_name": "deferred_negative_post_gain",
        },
    )


def _lc_should_meta_adapt(meta_obs: dict[str, Any], min_reversals_to_tighten: int) -> bool:
    return bool(int(meta_obs.get("observed_reversals", 0)) >= int(min_reversals_to_tighten))


def _lc_propose_meta_edit(meta_obs: dict[str, Any], new_reversal_threshold: int, new_proj_ratio: float) -> EditSpec:
    learner_id = str(meta_obs.get("learner_id", CONSEQUENCE_LEARNER_ID))
    learner_ver = int(meta_obs.get("learner_version", 1))
    target_thr = int(meta_obs.get("next_reversal_threshold", new_reversal_threshold))
    target_ratio = float(meta_obs.get("next_proj_ratio", new_proj_ratio))
    return EditSpec(
        target_id=learner_id,
        source_version=learner_ver,
        edit_kind="update_env",
        payload={
            "updates": {
                "reversal_threshold": target_thr,
                "reversal_proj_ratio": target_ratio,
            },
            "event_name": "meta_learner_tighten",
        },
    )


def register_change_primitives(registry: PrimitiveRegistry) -> PrimitiveRegistry:
    """Attach change-generation primitives used by persisted D_exec learner closures."""
    registry.register("_lc_is_reversal", _lc_is_reversal)
    registry.register("_lc_propose_counterexample_edit", _lc_propose_counterexample_edit)
    registry.register("_lc_should_defer_negative_gain", _lc_should_defer_negative_gain)
    registry.register("_lc_propose_defer_edit", _lc_propose_defer_edit)
    registry.register("_lc_should_meta_adapt", _lc_should_meta_adapt)
    registry.register("_lc_propose_meta_edit", _lc_propose_meta_edit)
    return registry


def build_consequence_learner_closure(
    *,
    reversal_threshold: int = 3,
    reversal_proj_ratio: float = 0.25,
    min_post_uses: int = 4,
    strict_legacy_default: bool = False,
) -> ClosureVal:
    """Default first-class D_exec consequence learning rule L: (E_t) -> EditSpec | None."""
    body = Guard(
        pred_term=Primitive("_lc_is_reversal", (Var("obs"), Var("reversal_proj_ratio"))),
        then_term=Primitive("_lc_propose_counterexample_edit", (Var("obs"), Var("reversal_threshold"))),
        else_term=Guard(
            pred_term=Primitive("_lc_should_defer_negative_gain", (Var("obs"), Var("min_post_uses"))),
            then_term=Primitive("_lc_propose_defer_edit", (Var("obs"), Var("strict_legacy_default"))),
            else_term=Value(None),
        ),
    )
    return ClosureVal(
        param="obs",
        body=body,
        captured_env={
            "reversal_threshold": int(reversal_threshold),
            "reversal_proj_ratio": float(reversal_proj_ratio),
            "min_post_uses": int(min_post_uses),
            "strict_legacy_default": bool(strict_legacy_default),
        },
        obj_id=CONSEQUENCE_LEARNER_ID,
        version=1,
        param_ty=ArrowTy(dom=ScalarTy(), cod=EditTy("relation", "relation")),
    )


def build_meta_consequence_learner_closure(
    *,
    min_reversals_to_tighten: int = 2,
    new_reversal_threshold: int = 2,
    new_proj_ratio: float = 0.15,
) -> ClosureVal:
    """Meta-learner closure returning EditSpec targeting another learner closure (L_{t+1} = L_t oplus dL_t)."""
    body = Guard(
        pred_term=Primitive("_lc_should_meta_adapt", (Var("meta_obs"), Var("min_reversals_to_tighten"))),
        then_term=Primitive(
            "_lc_propose_meta_edit",
            (Var("meta_obs"), Var("new_reversal_threshold"), Var("new_proj_ratio")),
        ),
        else_term=Value(None),
    )
    return ClosureVal(
        param="meta_obs",
        body=body,
        captured_env={
            "min_reversals_to_tighten": int(min_reversals_to_tighten),
            "new_reversal_threshold": int(new_reversal_threshold),
            "new_proj_ratio": float(new_proj_ratio),
        },
        obj_id=META_LEARNER_ID,
        version=1,
        param_ty=ArrowTy(dom=ScalarTy(), cod=EditTy("learner", "learner")),
    )


def persist_lifecore_object(archive, obj: LifecoreObject, *, clock: int = 0) -> bool:
    """Persist an object's version snapshot to lifecore_object_versions (head + immutable history)."""
    if not ensure_lifecore_change_tables(archive):
        return False
    c_json = json.dumps(obj.closure.to_dict(), allow_nan=False)
    l_json = json.dumps(obj.lifecycle.to_dict(), allow_nan=False)
    m_json = json.dumps(value_to_dict(obj.metadata), allow_nan=False)
    refs_json = json.dumps([r.to_dict() for r in obj.closure.version_refs], allow_nan=False)
    try:
        with archive.db:
            archive.db.execute(
                "UPDATE lifecore_object_versions SET is_head=0 WHERE obj_id=? AND version<>?",
                (obj.obj_id, int(obj.version)),
            )
            archive.db.execute(
                "INSERT OR REPLACE INTO lifecore_object_versions "
                "(obj_id, version, closure_json, lifecycle_json, metadata_json, parent_refs_json, created_clock, is_head) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
                (obj.obj_id, int(obj.version), c_json, l_json, m_json, refs_json, int(clock)),
            )
        return True
    except sqlite3.OperationalError:
        archive._lifecore_writable = False
        return False


def _sync_discovered_record_from_object(
    archive, obj: LifecoreObject, edit: EditSpec, *, clock: int
) -> None:
    """Keep discovered_relations JSON payload synchronized when an EditSpec mutates a discovered law."""
    if not _archive_is_writable(archive):
        return
    try:
        row = archive.db.execute(
            "SELECT created_clock, status, payload FROM discovered_relations WHERE id=?",
            (obj.obj_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        return
    if row is None:
        return
    created_clock, old_status, raw_payload = row
    rec = json.loads(raw_payload)
    p = dict(edit.payload)
    lc = obj.lifecycle
    rec["id"] = obj.obj_id
    rec["version"] = int(obj.version)
    rec["touched_clock"] = int(clock)
    rec["lifecycle"] = lc.to_dict()
    rec["reversal_count"] = int(lc.reversal_count)
    if "scope_cut" in p:
        rec.setdefault("scope_cuts", []).append(p["scope_cut"])
    is_legacy_6slice = bool(rec.get("mu_in") is not None and rec.get("dexec_closure") is None)
    if not is_legacy_6slice:
        rec["dexec_closure"] = obj.closure.to_dict()
    if "status" in p:
        new_status = str(p["status"])
    elif lc.support_state == "falsified" or lc.legacy_status == "revoked":
        new_status = "revoked"
    elif lc.call_worth == "deferred_uneconomical":
        new_status = "deferred"
    else:
        new_status = str(old_status)
    rec["status"] = new_status
    blob = json.dumps(rec, allow_nan=False)
    with archive.db:
        archive.db.execute(
            "INSERT OR REPLACE INTO discovered_relations (id, created_clock, touched_clock, status, payload) "
            "VALUES (?, ?, ?, ?, ?)",
            (obj.obj_id, int(created_clock), int(clock), new_status, blob),
        )
    archive._discovered_relations_cache = None
    if is_legacy_6slice and "scope_cut" in p:
        store = getattr(archive, "_lifecore_store", None)
        from scripts.ib_local.relation_discovery import compile_discovered_record_to_dexec

        compiled_cl = compile_discovered_record_to_dexec(rec)
        if store is not None:
            reg_obj = store.register(
                obj.obj_id,
                compiled_cl,
                lifecycle=lc,
                version=int(obj.version),
                metadata=rec,
            )
            persist_lifecore_object(archive, reg_obj, clock=int(clock))


def commit_lifecore_change(
    archive,
    store: LifecoreStore,
    edit: EditSpec,
    *,
    clock: int = 0,
    learner_id: str | None = None,
    learner_version: int | None = None,
    outcome_info: dict[str, Any] | None = None,
) -> LifecoreObject:
    """Apply an EditSpec to store and transactionally persist version history + change log."""
    new_obj = apply_edit(store, edit)
    if ensure_lifecore_change_tables(archive):
        persist_lifecore_object(archive, new_obj, clock=clock)
        _sync_discovered_record_from_object(archive, new_obj, edit, clock=clock)
        try:
            with archive.db:
                archive.db.execute(
                    "INSERT INTO lifecore_change_log "
                    "(clock, target_id, source_version, target_version, learner_id, learner_version, edit_kind, edit_json, outcome_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(clock),
                        edit.target_id,
                        int(edit.source_version),
                        int(new_obj.version),
                        learner_id,
                        None if learner_version is None else int(learner_version),
                        edit.edit_kind,
                        json.dumps(edit.to_dict(), allow_nan=False),
                        json.dumps(value_to_dict(outcome_info or {}), allow_nan=False),
                    ),
                )
        except sqlite3.OperationalError:
            archive._lifecore_writable = False
    return new_obj


def record_external_structural_edit(
    archive,
    *,
    target_id: str,
    edit_kind: str,
    clock: int,
    payload: dict[str, Any] | None = None,
    source_version: int = 1,
    target_version: int | None = None,
    learner_id: str | None = None,
) -> bool:
    """Audit structural edits emitted by GenerativeRelationBank / shared_unknown_bindings into lifecore_change_log."""
    if not ensure_lifecore_change_tables(archive):
        return False
    tv = int(source_version + 1 if target_version is None else target_version)
    edit = EditSpec(
        target_id=str(target_id),
        source_version=int(source_version),
        edit_kind=str(edit_kind),
        payload=dict(payload or {}),
    )
    try:
        sql = (
            "INSERT INTO lifecore_change_log "
            "(clock, target_id, source_version, target_version, learner_id, learner_version, edit_kind, edit_json, outcome_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            int(clock),
            str(target_id),
            int(source_version),
            tv,
            learner_id,
            None,
            str(edit_kind),
            json.dumps(edit.to_dict(), allow_nan=False),
            json.dumps(value_to_dict(payload or {}), allow_nan=False),
        )
        if getattr(archive.db, "in_transaction", False):
            archive.db.execute(sql, params)
        else:
            with archive.db:
                archive.db.execute(sql, params)
        return True
    except sqlite3.OperationalError:
        archive._lifecore_writable = False
        return False


def run_learner_closure(
    store: LifecoreStore,
    learner_id: str,
    arg_val: Any,
    *,
    primitives: PrimitiveRegistry | None = None,
    strict_legacy_revocation: bool = False,
) -> tuple[EditSpec | None, LifecoreObject | None]:
    """Execute a persisted D_exec learner closure L(arg_val) -> EditSpec | None."""
    l_obj = store.records.get(learner_id)
    if l_obj is None:
        return None, None
    reg = primitives.clone() if primitives is not None else PrimitiveRegistry()
    register_change_primitives(reg)
    l_closure = l_obj.closure
    from scripts.ib_local.lifecore_exec import Apply, Budget

    res = eval_term(
        Apply(Value(l_closure), Value(arg_val)),
        {},
        primitives=reg,
        store=store,
        budget=Budget(max_steps=128),
        strict_legacy_revocation=strict_legacy_revocation,
    )
    if res.status != OutcomeStatus.OK:
        return None, l_obj
    out = res.outcome
    return (out if isinstance(out, EditSpec) else None), l_obj


def get_lifecore_store(
    archive,
    *,
    discovered_records: list[dict[str, Any]] | None = None,
    force_reload: bool = False,
) -> LifecoreStore:
    """Return a cached LifecoreStore hydrated from SQLite versions + discovered_relations."""
    if archive is not None and not force_reload:
        cached = getattr(archive, "_lifecore_store", None)
        if cached is not None:
            # Ensure default learners always exist even if DB was recreated or migrated
            if CONSEQUENCE_LEARNER_ID not in cached.records:
                c_obj = cached.register(CONSEQUENCE_LEARNER_ID, build_consequence_learner_closure())
                persist_lifecore_object(archive, c_obj, clock=0)
            if META_LEARNER_ID not in cached.records:
                m_obj = cached.register(META_LEARNER_ID, build_meta_consequence_learner_closure())
                persist_lifecore_object(archive, m_obj, clock=0)
            if discovered_records:
                _hydrate_discovered_into_store(archive, cached, discovered_records, persist_new=False)
            return cached

    store = LifecoreStore()
    if archive is not None and getattr(archive, "db", None) is not None:
        writable = ensure_lifecore_change_tables(archive)
        has_ver_table = False
        try:
            row = archive.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lifecore_object_versions'"
            ).fetchone()
            has_ver_table = row is not None
        except sqlite3.OperationalError:
            has_ver_table = False

        if has_ver_table:
            rows = archive.db.execute(
                "SELECT obj_id, version, closure_json, lifecycle_json, metadata_json, is_head "
                "FROM lifecore_object_versions ORDER BY obj_id ASC, version ASC"
            ).fetchall()
            for obj_id, ver, c_raw, l_raw, m_raw, _is_head in rows:
                cl = value_from_dict(json.loads(c_raw))
                lc = LifecycleState.from_dict(json.loads(l_raw))
                md = value_from_dict(json.loads(m_raw))
                store.register(str(obj_id), cl, lifecycle=lc, version=int(ver), metadata=md)

        if discovered_records is None:
            try:
                from scripts.ib_local.relation_discovery import _load_records

                discovered_records = _load_records(archive, active_only=False)
            except Exception:
                discovered_records = []
        if discovered_records:
            _hydrate_discovered_into_store(archive, store, discovered_records, persist_new=writable)

    elif discovered_records:
        _hydrate_discovered_into_store(None, store, discovered_records, persist_new=False)

    if CONSEQUENCE_LEARNER_ID not in store.records:
        c_obj = store.register(CONSEQUENCE_LEARNER_ID, build_consequence_learner_closure())
        if archive is not None:
            persist_lifecore_object(archive, c_obj, clock=0)
    if META_LEARNER_ID not in store.records:
        m_obj = store.register(META_LEARNER_ID, build_meta_consequence_learner_closure())
        if archive is not None:
            persist_lifecore_object(archive, m_obj, clock=0)

    if archive is not None:
        archive._lifecore_store = store
    return store


def _hydrate_discovered_into_store(
    archive, store: LifecoreStore, records: list[dict[str, Any]], *, persist_new: bool
) -> None:
    from scripts.ib_local.relation_discovery import (
        compile_discovered_record_to_dexec,
        record_lifecycle_from_dict,
    )

    for rec in records:
        rid = str(rec["id"])
        rec_ver = int(rec.get("version", 1))
        existing = store.records.get(rid)
        if existing is not None and int(existing.version) >= rec_ver:
            continue
        obj = store.register(
            rid,
            compile_discovered_record_to_dexec(rec),
            lifecycle=record_lifecycle_from_dict(rec),
            version=rec_ver,
            metadata=rec,
        )
        if persist_new and archive is not None:
            persist_lifecore_object(archive, obj, clock=int(rec.get("touched_clock", rec.get("created_clock", 0))))
