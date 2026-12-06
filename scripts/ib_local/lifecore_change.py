"""Unified SQLite-backed Change Engine & Executable D_exec Learners (S02 -> S03).

Makes consequence and meta-consequence learning rules versioned D_exec closures
stored in lifecore_object_versions, with strict same-version immutability,
separated mutable usage telemetry (lifecore_usage_stats), and single-transaction
atomic commits (SAVEPOINT lifecore_tx) across versioned objects and projections.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from scripts.ib_local.lifecore_exec import (
    Apply,
    Budget,
    ClosureVal,
    EditSpec,
    Guard,
    LifecycleState,
    LifecoreObject,
    LifecoreStore,
    OutcomeStatus,
    PortValTy,
    Primitive,
    PrimitiveRegistry,
    Value,
    Var,
    eval_term,
    stage_edit,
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
    """Ensure SQLite tables for immutable versions, usage stats, and change logs exist."""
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
            CREATE TABLE IF NOT EXISTS lifecore_usage_stats (
                obj_id TEXT PRIMARY KEY,
                post_uses INTEGER NOT NULL DEFAULT 0,
                cumulative_post_gain REAL NOT NULL DEFAULT 0.0,
                gdn_read_credit REAL NOT NULL DEFAULT 0.0,
                touched_clock INTEGER NOT NULL DEFAULT 0,
                extra_json TEXT NOT NULL DEFAULT '{}'
            );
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
    falsified = bool(rev_count >= int(reversal_threshold) and cum_gain < 0.0)
    is_native_dexec = bool(obs.get("has_dexec_closure", False)) and not bool(obs.get("has_mu_in", False))
    clock = int(obs.get("clock", 0))

    if is_native_dexec and not falsified:
        pred = Primitive(
            "latent_halfspace_allow",
            (Var("ctx"), Value(center), Value(normal), Value(float(obs.get("halfspace_threshold", 0.0)))),
        )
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
    """Attach consequence and meta-consequence primitives."""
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
        param_ty=PortValTy(port="obs"),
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
        param_ty=PortValTy(port="meta_obs"),
    )


def _persist_object_row(
    db: sqlite3.Connection, obj: LifecoreObject, *, clock: int = 0
) -> None:
    """Insert an immutable object version row into SQLite; forbids overwriting distinct semantics at same version."""
    c_json = json.dumps(obj.closure.to_dict(), allow_nan=False)
    l_json = json.dumps(obj.lifecycle.to_dict(), allow_nan=False)
    m_json = json.dumps(value_to_dict(obj.metadata), allow_nan=False)
    refs_json = json.dumps([r.to_dict() for r in obj.closure.version_refs], allow_nan=False)

    existing = db.execute(
        "SELECT closure_json, lifecycle_json FROM lifecore_object_versions WHERE obj_id=? AND version=?",
        (obj.obj_id, int(obj.version)),
    ).fetchone()
    db.execute(
        "UPDATE lifecore_object_versions SET is_head=0 WHERE obj_id=? AND version<>?",
        (obj.obj_id, int(obj.version)),
    )
    if existing is not None:
        old_c, old_l = json.loads(existing[0]), json.loads(existing[1])
        new_c, new_l = obj.closure.to_dict(), obj.lifecycle.to_dict()
        if old_c != new_c or old_l.get("support_state") != new_l.get("support_state") or old_l.get("parent_refs") != new_l.get("parent_refs"):
            raise ValueError(
                f"immutable semantic version overwrite forbidden on ({obj.obj_id}, v{int(obj.version)})"
            )
        # Non-semantic call_worth / residency / is_head sync only
        db.execute(
            "UPDATE lifecore_object_versions SET lifecycle_json=?, is_head=1 WHERE obj_id=? AND version=?",
            (l_json, obj.obj_id, int(obj.version)),
        )
        return

    db.execute(
        "INSERT INTO lifecore_object_versions "
        "(obj_id, version, closure_json, lifecycle_json, metadata_json, parent_refs_json, created_clock, is_head) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
        (obj.obj_id, int(obj.version), c_json, l_json, m_json, refs_json, int(clock)),
    )


def persist_lifecore_object(archive, obj: LifecoreObject, *, clock: int = 0) -> bool:
    """Persist an immutable object version row cleanly (read-only safe)."""
    if not ensure_lifecore_change_tables(archive):
        return False
    try:
        if getattr(archive.db, "in_transaction", False):
            _persist_object_row(archive.db, obj, clock=clock)
        else:
            with archive.db:
                _persist_object_row(archive.db, obj, clock=clock)
        return True
    except sqlite3.OperationalError:
        archive._lifecore_writable = False
        return False


def update_lifecore_usage(
    archive,
    store: LifecoreStore | None,
    obj_id: str,
    *,
    clock: int = 0,
    post_uses: int | None = None,
    cumulative_post_gain: float | None = None,
    gdn_read_credit_delta: float | None = None,
    extra_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update mutable execution/telemetry counters WITHOUT rewriting immutable semantic history."""
    stats: dict[str, Any] = {}
    if store is not None:
        stats = dict(store.usage_stats.get(str(obj_id), {}))
    if post_uses is not None:
        stats["post_uses"] = int(post_uses)
    if cumulative_post_gain is not None:
        stats["cumulative_post_gain"] = float(cumulative_post_gain)
    if gdn_read_credit_delta is not None:
        stats["gdn_read_credit"] = float(stats.get("gdn_read_credit", 0.0)) + float(gdn_read_credit_delta)
    stats["touched_clock"] = int(clock)
    if extra_updates:
        stats.update(extra_updates)
    if store is not None:
        store.record_usage(obj_id, **stats)

    if ensure_lifecore_change_tables(archive):
        try:
            row = archive.db.execute(
                "SELECT post_uses, cumulative_post_gain, gdn_read_credit, extra_json "
                "FROM lifecore_usage_stats WHERE obj_id=?",
                (str(obj_id),),
            ).fetchone()
            p_uses = int(row[0]) if row else 0
            c_gain = float(row[1]) if row else 0.0
            g_cred = float(row[2]) if row else 0.0
            ex = json.loads(row[3]) if row else {}
            if post_uses is not None:
                p_uses = int(post_uses)
            if cumulative_post_gain is not None:
                c_gain = float(cumulative_post_gain)
            if gdn_read_credit_delta is not None:
                g_cred += float(gdn_read_credit_delta)
            if extra_updates:
                ex.update(value_to_dict(extra_updates))
            sql = (
                "INSERT OR REPLACE INTO lifecore_usage_stats "
                "(obj_id, post_uses, cumulative_post_gain, gdn_read_credit, touched_clock, extra_json) "
                "VALUES (?, ?, ?, ?, ?, ?)"
            )
            params = (str(obj_id), p_uses, c_gain, g_cred, int(clock), json.dumps(ex, allow_nan=False))
            if getattr(archive.db, "in_transaction", False):
                archive.db.execute(sql, params)
            else:
                with archive.db:
                    archive.db.execute(sql, params)
        except sqlite3.OperationalError:
            archive._lifecore_writable = False
    return stats


def _sync_projection_tables_tx(
    db: sqlite3.Connection, obj: LifecoreObject, edit: EditSpec, *, clock: int
) -> LifecoreObject:
    """Sync legacy SQLite projection tables atomically inside the active SAVEPOINT."""
    p = dict(edit.payload)

    if edit.edit_kind == "share_relation_slot" and p.get("old_families"):
        old_fams = [int(x) for x in p["old_families"]]
        fam = int(p["family"])
        placeholders = ",".join("?" for _ in old_fams)
        rows = db.execute(
            f"SELECT relation_id, payload FROM relation_program WHERE json_extract(payload, '$.family') IN ({placeholders})",
            tuple(old_fams),
        ).fetchall()
        for rid_row, raw_p in rows:
            pdata = json.loads(raw_p)
            if pdata.get("family") != fam:
                pdata["family"] = fam
                db.execute(
                    "UPDATE relation_program SET payload=? WHERE relation_id=?",
                    (json.dumps(pdata, allow_nan=False), rid_row),
                )
    elif edit.edit_kind == "bind_unknown_premise" and "episode_ids" in p and "unknown_id" in p:
        u_id = p["unknown_id"]
        eids = [int(x) for x in p["episode_ids"]]
        db.execute("DELETE FROM unknown_evidence WHERE unknown_id=?", (u_id,))
        db.executemany(
            "INSERT INTO unknown_evidence VALUES (?,?,?)",
            ((u_id, i, eid) for i, eid in enumerate(eids)),
        )
        db.execute("UPDATE unknown_bindings SET version=version+1 WHERE id=?", (u_id,))
        db.execute(
            "INSERT OR REPLACE INTO unknown_turns VALUES (?,?,?)",
            (int(p["observed_episode"]), u_id, int(p["question_version"])),
        )

    row = db.execute(
        "SELECT created_clock, status, payload FROM discovered_relations WHERE id=?",
        (obj.obj_id,),
    ).fetchone()
    if row is None:
        return obj
    created_clock, old_status, raw_payload = row
    rec = json.loads(raw_payload)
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
    db.execute(
        "INSERT OR REPLACE INTO discovered_relations (id, created_clock, touched_clock, status, payload) "
        "VALUES (?, ?, ?, ?, ?)",
        (obj.obj_id, int(created_clock), int(clock), new_status, blob),
    )
    if is_legacy_6slice and "scope_cut" in p:
        from scripts.ib_local.relation_discovery import compile_discovered_record_to_dexec

        compiled_cl = compile_discovered_record_to_dexec(rec)
        return LifecoreObject(
            obj_id=obj.obj_id,
            version=int(obj.version),
            closure=compiled_cl,
            lifecycle=lc,
            metadata=rec,
        )
    return LifecoreObject(
        obj_id=obj.obj_id,
        version=int(obj.version),
        closure=obj.closure,
        lifecycle=lc,
        metadata=rec,
    )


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
    """Validate and atomically commit EditSpec across SQLite (single SAVEPOINT) and LifecoreStore."""
    staged = stage_edit(store, edit)
    parent_meta = dict(staged.metadata)
    spawned: LifecoreObject | None = parent_meta.pop("__spawned_child__", None)
    clean_staged = LifecoreObject(
        obj_id=staged.obj_id,
        version=staged.version,
        closure=staged.closure,
        lifecycle=staged.lifecycle,
        metadata=parent_meta,
    )

    if ensure_lifecore_change_tables(archive):
        db = archive.db
        db.execute("SAVEPOINT lifecore_tx")
        committed_obj = clean_staged
        try:
            committed_obj = _sync_projection_tables_tx(db, clean_staged, edit, clock=clock)
            _persist_object_row(db, committed_obj, clock=clock)
            if spawned is not None:
                _persist_object_row(db, spawned, clock=clock)
            db.execute(
                "INSERT INTO lifecore_change_log "
                "(clock, target_id, source_version, target_version, learner_id, learner_version, edit_kind, edit_json, outcome_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    int(clock),
                    edit.target_id,
                    int(edit.source_version),
                    int(committed_obj.version),
                    learner_id,
                    None if learner_version is None else int(learner_version),
                    edit.edit_kind,
                    json.dumps(edit.to_dict(), allow_nan=False),
                    json.dumps(value_to_dict(outcome_info or {}), allow_nan=False),
                ),
            )
            db.execute("RELEASE SAVEPOINT lifecore_tx")
        except Exception:
            db.execute("ROLLBACK TO SAVEPOINT lifecore_tx")
            db.execute("RELEASE SAVEPOINT lifecore_tx")
            raise
        if hasattr(archive, "_discovered_relations_cache"):
            archive._discovered_relations_cache = None
    else:
        committed_obj = clean_staged

    if spawned is not None:
        store.register(
            spawned.obj_id,
            spawned.closure,
            lifecycle=spawned.lifecycle,
            version=spawned.version,
            metadata=spawned.metadata,
        )
    return store.register(
        committed_obj.obj_id,
        committed_obj.closure,
        lifecycle=committed_obj.lifecycle,
        version=committed_obj.version,
        metadata=committed_obj.metadata,
    )


def run_learner_closure(
    store: LifecoreStore,
    learner_id: str,
    arg_val: Any,
    *,
    primitives: PrimitiveRegistry | None = None,
    strict_legacy_revocation: bool = False,
) -> tuple[Any, LifecoreObject | None]:
    """Execute a persisted D_exec learner closure L(arg_val)."""
    l_obj = store.records.get(learner_id)
    if l_obj is None:
        return None, None
    reg = primitives.clone() if primitives is not None else PrimitiveRegistry()
    register_change_primitives(reg)
    l_closure = l_obj.closure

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
    return res.outcome, l_obj


def _ensure_builtin_learners(archive, store: LifecoreStore) -> None:
    builders = (
        (CONSEQUENCE_LEARNER_ID, build_consequence_learner_closure),
        (META_LEARNER_ID, build_meta_consequence_learner_closure),
    )
    for lid, fn in builders:
        if lid not in store.records:
            obj = store.register(lid, fn())
            if archive is not None:
                persist_lifecore_object(archive, obj, clock=0)


def get_lifecore_store(
    archive,
    *,
    discovered_records: list[dict[str, Any]] | None = None,
    force_reload: bool = False,
) -> LifecoreStore:
    """Return cached LifecoreStore hydrated from immutable SQLite versions + usage stats + discovered_relations."""
    if archive is not None and not force_reload:
        cached = getattr(archive, "_lifecore_store", None)
        if cached is not None:
            _ensure_builtin_learners(archive, cached)
            if discovered_records:
                _hydrate_discovered_into_store(archive, cached, discovered_records, persist_new=False)
            return cached

    store = LifecoreStore()
    if archive is not None and getattr(archive, "db", None) is not None:
        writable = ensure_lifecore_change_tables(archive)
        try:
            has_ver_table = (
                archive.db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lifecore_object_versions'"
                ).fetchone()
                is not None
            )
            has_usage_table = (
                archive.db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lifecore_usage_stats'"
                ).fetchone()
                is not None
            )
        except sqlite3.OperationalError:
            has_ver_table = False
            has_usage_table = False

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

        if has_usage_table:
            urows = archive.db.execute(
                "SELECT obj_id, post_uses, cumulative_post_gain, gdn_read_credit, touched_clock, extra_json "
                "FROM lifecore_usage_stats"
            ).fetchall()
            for obj_id, p_uses, c_gain, g_cred, t_clk, ex_raw in urows:
                ex = value_from_dict(json.loads(ex_raw)) if ex_raw else {}
                store.record_usage(
                    str(obj_id),
                    post_uses=int(p_uses),
                    cumulative_post_gain=float(c_gain),
                    gdn_read_credit=float(g_cred),
                    touched_clock=int(t_clk),
                    **ex,
                )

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

    _ensure_builtin_learners(archive if _archive_is_writable(archive) else None, store)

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
