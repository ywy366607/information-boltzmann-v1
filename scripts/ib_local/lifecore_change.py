"""Unified SQLite-backed Change Engine & Executable D_exec Learners (S02 -> S03).

Makes consequence and meta-consequence learning rules versioned D_exec closures
stored in lifecore_object_versions, with strict same-version immutability,
separated mutable usage telemetry (lifecore_usage_stats), and single-transaction
atomic commits (SAVEPOINT lifecore_tx) across versioned objects and projections.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from dataclasses import replace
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
_CAUSAL_LINEAGE_CTX: ContextVar[dict[str, Any] | None] = ContextVar("cgb_causal_lineage", default=None)


def active_causal_lineage() -> dict[str, Any] | None:
    """Return active causal lineage metadata if executing inside causal_lineage_scope."""
    return _CAUSAL_LINEAGE_CTX.get()


@contextmanager
def causal_lineage_scope(
    engine,
    *,
    experience_id: str,
    participating_versions: tuple[tuple[str, int], ...] = (),
):
    """Associate continuous optimizer steps, read credits, retention feedback, and discrete edits with one experience."""
    model = getattr(engine, "model", engine)
    payload = {
        "experience_id": str(experience_id),
        "participating_versions": [(str(o), int(v)) for o, v in participating_versions],
        "model": model,
    }
    token = _CAUSAL_LINEAGE_CTX.set(payload)
    try:
        yield payload
    finally:
        _CAUSAL_LINEAGE_CTX.reset(token)


def record_lineage_event(target, *, kind: str, detail: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Append a bounded causal lineage record without touching nn.Module parameters or buffers."""
    lin = _CAUSAL_LINEAGE_CTX.get()
    if lin is None:
        return None
    owner = lin.get("model") if lin.get("model") is not None else target
    if owner is None:
        return None
    log = getattr(owner, "_causal_lineage", None)
    if log is None:
        log = []
        object.__setattr__(owner, "_causal_lineage", log)
    entry = {
        "experience_id": lin["experience_id"],
        "kind": str(kind),
        "participating_versions": list(lin["participating_versions"]),
        "detail": dict(detail or {}),
    }
    log.append(entry)
    if len(log) > 64:
        del log[:-64]
    return entry


def _archive_is_writable(archive) -> bool:
    if archive is None or getattr(archive, "db", None) is None:
        return False
    flag = getattr(archive, "_lifecore_writable", None)
    if flag is not None:
        return bool(flag)
    return True


def canonical_lifecore(archive) -> bool:
    meta = getattr(archive, "_meta", None)
    return meta is not None and int(meta("lifecore_schema", 0) or 0) >= 4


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
    clock = int(obs.get("clock", 0))

    if not falsified:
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


def _lc_should_meta_adapt(
    meta_obs: dict[str, Any], min_reversals_to_tighten: int, min_uses_to_relax: int = 6
) -> bool:
    """Continuous evidence-driven meta-adaptation predicate across arbitrary learner versions."""
    w_rev = int(meta_obs.get("window_reversals", meta_obs.get("observed_reversals", 0)))
    cur_thr = int(meta_obs.get("current_reversal_threshold", 3))
    cur_ratio = float(meta_obs.get("current_proj_ratio", 0.25))
    cur_min_uses = int(meta_obs.get("current_min_post_uses", 4))
    uses_since = int(meta_obs.get("uses_since_adapt", 999))
    w_false_def = int(meta_obs.get("window_false_deferrals", 0))

    can_tighten = (
        w_rev >= int(min_reversals_to_tighten)
        and (cur_thr > 1 or cur_ratio > 0.08 or cur_min_uses > 2)
    )
    can_relax = (
        w_rev == 0
        and uses_since >= int(min_uses_to_relax)
        and w_false_def >= 2
        and (cur_ratio < 0.50 or cur_min_uses < 8 or cur_thr < 4)
    )
    return bool(can_tighten or can_relax)


def _lc_propose_meta_edit(
    meta_obs: dict[str, Any],
    min_reversals_to_tighten: int = 2,
    new_proj_ratio: float = 0.15,
) -> EditSpec:
    """Propose bounded continuous tighten or relax EditSpec L_v -> L_{v+1}."""
    learner_id = str(meta_obs.get("learner_id", CONSEQUENCE_LEARNER_ID))
    learner_ver = int(meta_obs.get("learner_version", 1))
    w_rev = int(meta_obs.get("window_reversals", meta_obs.get("observed_reversals", 0)))
    cur_thr = int(meta_obs.get("current_reversal_threshold", 3))
    cur_ratio = float(meta_obs.get("current_proj_ratio", 0.25))
    cur_min_uses = int(meta_obs.get("current_min_post_uses", 4))
    w_false_def = int(meta_obs.get("window_false_deferrals", 0))

    if w_rev >= int(min_reversals_to_tighten) and (cur_thr > 1 or cur_ratio > 0.08 or cur_min_uses > 2):
        default_thr = max(1, cur_thr - 1)
        default_ratio = round(max(0.08, min(float(new_proj_ratio) if learner_ver == 1 else cur_ratio * 0.6, cur_ratio * 0.6)), 4)
        if cur_thr == 1 and cur_ratio <= 0.08:
            default_min_uses = max(2, cur_min_uses - 1)
        else:
            default_min_uses = cur_min_uses
        target_thr = int(meta_obs.get("next_reversal_threshold", default_thr))
        target_ratio = float(meta_obs.get("next_proj_ratio", default_ratio))
        target_min_uses = int(meta_obs.get("next_min_post_uses", default_min_uses))
        return EditSpec(
            target_id=learner_id,
            source_version=learner_ver,
            edit_kind="update_env",
            payload={
                "updates": {
                    "reversal_threshold": target_thr,
                    "reversal_proj_ratio": target_ratio,
                    "min_post_uses": target_min_uses,
                },
                "event_name": "meta_learner_tighten",
            },
        )

    target_thr = min(4, cur_thr + (1 if w_false_def >= 3 else 0))
    target_ratio = round(min(0.50, max(cur_ratio * 1.25, cur_ratio + 0.04)), 4)
    target_min_uses = min(8, cur_min_uses + 1)
    return EditSpec(
        target_id=learner_id,
        source_version=learner_ver,
        edit_kind="update_env",
        payload={
            "updates": {
                "reversal_threshold": target_thr,
                "reversal_proj_ratio": target_ratio,
                "min_post_uses": target_min_uses,
            },
            "event_name": "meta_learner_relax",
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
    min_uses_to_relax: int = 6,
) -> ClosureVal:
    """Continuous meta-learner closure L_v -> EditSpec(L_{v+1}) across arbitrary versions."""
    body = Guard(
        pred_term=Primitive(
            "_lc_should_meta_adapt",
            (Var("meta_obs"), Var("min_reversals_to_tighten"), Var("min_uses_to_relax")),
        ),
        then_term=Primitive(
            "_lc_propose_meta_edit",
            (Var("meta_obs"), Var("min_reversals_to_tighten"), Var("new_proj_ratio")),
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
            "min_uses_to_relax": int(min_uses_to_relax),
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


def object_net_worth(
    store: LifecoreStore,
    obj_id: str,
    *,
    step_cost: float = 1e-4,
    op_cost: float = 2e-4,
    reopen_cost: float = 1e-4,
    verify_cost: float = 1e-4,
) -> float:
    """Local metabolic value minus measured D_exec execution, reopen, and verification cost."""
    st = store.usage_stats.get(str(obj_id), {})
    post_uses = max(1, int(st.get("post_uses", 0)))
    gain = float(st.get("cumulative_post_gain", 0.0)) + float(st.get("gdn_read_credit", 0.0))
    mean_steps = float(st.get("mean_eval_steps", 0.0))
    mean_ops = float(st.get("mean_tensor_ops", 0.0))
    mean_reopen = float(st.get("mean_reopen_ms", 0.0))
    mean_verify = float(st.get("mean_verify_ms", 0.0))
    return (gain / float(post_uses)) - (
        float(step_cost) * mean_steps
        + float(op_cost) * mean_ops
        + float(reopen_cost) * mean_reopen
        + float(verify_cost) * mean_verify
    )


def update_lifecore_usage(
    archive,
    store: LifecoreStore | None,
    obj_id: str,
    *,
    clock: int = 0,
    post_uses: int | None = None,
    cumulative_post_gain: float | None = None,
    gdn_read_credit_delta: float | None = None,
    eval_steps_delta: int | None = None,
    tensor_ops_delta: int | None = None,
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
    if eval_steps_delta is not None or tensor_ops_delta is not None:
        n_exec = int(stats.get("exec_count", 0)) + 1
        s_tot = int(stats.get("total_eval_steps", 0)) + int(eval_steps_delta or 0)
        o_tot = int(stats.get("total_tensor_ops", 0)) + int(tensor_ops_delta or 0)
        stats["exec_count"] = n_exec
        stats["total_eval_steps"] = s_tot
        stats["total_tensor_ops"] = o_tot
        stats["mean_eval_steps"] = float(s_tot) / float(n_exec)
        stats["mean_tensor_ops"] = float(o_tot) / float(n_exec)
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
            if eval_steps_delta is not None or tensor_ops_delta is not None:
                n_ex = int(ex.get("exec_count", 0)) + 1
                st_ex = int(ex.get("total_eval_steps", 0)) + int(eval_steps_delta or 0)
                op_ex = int(ex.get("total_tensor_ops", 0)) + int(tensor_ops_delta or 0)
                ex["exec_count"] = n_ex
                ex["total_eval_steps"] = st_ex
                ex["total_tensor_ops"] = op_ex
                ex["mean_eval_steps"] = float(st_ex) / float(n_ex)
                ex["mean_tensor_ops"] = float(op_ex) / float(n_ex)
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
    db: sqlite3.Connection, obj: LifecoreObject, edit: EditSpec, *, clock: int, canonical: bool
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

    if canonical:
        if obj.obj_id.startswith("disc_rel:"):
            meta = dict(obj.metadata, touched_clock=int(clock))
            meta.pop("dexec_closure", None)
            if "scope_cut" in p:
                meta["scope_cuts"] = [*meta.get("scope_cuts", ()), p["scope_cut"]]
            obj = replace(obj, metadata=meta)
        return obj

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
    if str(edit.target_id) not in store.records and archive is not None and getattr(archive, "db", None) is not None:
        hydrate_lifecore_object(archive, store, str(edit.target_id))
    staged = stage_edit(store, edit)
    parent_meta = dict(staged.metadata)
    spawned: LifecoreObject | None = parent_meta.pop("__spawned_child__", None)
    if spawned is not None and "lifecore_uid" not in spawned.metadata:
        sp_meta = dict(spawned.metadata)
        cand_uid = store.uid_by_obj.get(spawned.obj_id)
        if cand_uid is None:
            cand_uid = int(store._next_uid)
            while cand_uid in store.obj_by_uid:
                cand_uid += 1
        sp_meta["lifecore_uid"] = cand_uid
        spawned = LifecoreObject(
            obj_id=spawned.obj_id,
            version=spawned.version,
            closure=spawned.closure,
            lifecycle=spawned.lifecycle,
            metadata=sp_meta,
        )
    clean_staged = LifecoreObject(
        obj_id=staged.obj_id,
        version=staged.version,
        closure=staged.closure,
        lifecycle=staged.lifecycle,
        metadata=parent_meta,
    )

    lin = active_causal_lineage()
    eff_outcome = dict(outcome_info or {})
    if lin is not None:
        eff_outcome.setdefault("experience_id", lin["experience_id"])
        eff_outcome.setdefault(
            "participating_versions",
            [[str(o), int(v)] for o, v in lin["participating_versions"]],
        )

    if ensure_lifecore_change_tables(archive):
        db = archive.db
        db.execute("SAVEPOINT lifecore_tx")
        committed_obj = clean_staged
        try:
            committed_obj = _sync_projection_tables_tx(db, clean_staged, edit, clock=clock, canonical=canonical_lifecore(archive))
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
                    json.dumps(value_to_dict(eff_outcome), allow_nan=False),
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

    if lin is not None:
        record_lineage_event(
            getattr(archive, "engine", archive),
            kind="discrete_edit",
            detail={
                "target_id": edit.target_id,
                "source_version": int(edit.source_version),
                "target_version": int(committed_obj.version),
                "edit_kind": edit.edit_kind,
            },
        )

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


def _read_lifecore_version(archive, obj_id: str, version: int | None) -> LifecoreObject | None:
    selector = "is_head=1" if version is None else "version=?"
    args = (obj_id,) if version is None else (obj_id, version)
    row = archive.db.execute(
        f"SELECT version, closure_json, lifecycle_json, metadata_json "
        f"FROM lifecore_object_versions WHERE obj_id=? AND {selector}",
        args,
    ).fetchone()
    if row is None:
        return None
    ver, closure, lifecycle, metadata = row
    return LifecoreObject(
        obj_id=obj_id,
        version=int(ver),
        closure=value_from_dict(json.loads(closure)),
        lifecycle=LifecycleState.from_dict(json.loads(lifecycle)),
        metadata=value_from_dict(json.loads(metadata)),
    )


def hydrate_lifecore_object(archive, store: LifecoreStore, obj_id: str):
    """Make a cold head available for an explicit edit."""
    oid = str(obj_id)
    if oid in store.records:
        return store.records[oid]
    if not ensure_lifecore_change_tables(archive):
        return None
    obj = _read_lifecore_version(archive, oid, None)
    if obj is None:
        return None
    return store.register(
        oid, obj.closure, lifecycle=obj.lifecycle, version=obj.version, metadata=obj.metadata,
    )


def get_lifecore_store(
    archive,
    *,
    discovered_records: list[dict[str, Any]] | None = None,
    force_reload: bool = False,
    include_warm: bool = False,
) -> LifecoreStore:
    """Open the immutable version store and its mutable usage records."""
    canonical = canonical_lifecore(archive)
    if archive is not None and not force_reload and not include_warm:
        cached = getattr(archive, "_lifecore_store", None)
        if cached is not None:
            _ensure_builtin_learners(archive, cached)
            if discovered_records and not canonical:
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
            if canonical:
                last_uid = archive.db.execute(
                    "SELECT coalesce(max(CAST(json_extract(metadata_json, '$.lifecore_uid') AS INTEGER)), 0) "
                    "FROM lifecore_object_versions WHERE is_head=1"
                ).fetchone()[0]
                store = LifecoreStore(
                    load_version=lambda oid, ver: _read_lifecore_version(archive, oid, ver),
                    next_uid=int(last_uid) + 1,
                )
                sql = (
                    "SELECT obj_id, version, closure_json, lifecycle_json, metadata_json, is_head "
                    "FROM lifecore_object_versions WHERE is_head=1"
                )
                if not include_warm:
                    sql += (
                        " AND ((obj_id LIKE 'lifecore:%' AND obj_id NOT LIKE 'lifecore:comb:%') "
                        "OR json_extract(lifecycle_json, '$.residency')='hot')"
                    )
            else:
                sql = (
                    "SELECT obj_id, version, closure_json, lifecycle_json, metadata_json, is_head "
                    "FROM lifecore_object_versions"
                )
            rows = archive.db.execute(sql + " ORDER BY obj_id, version")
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

        if not canonical and discovered_records is None:
            try:
                from scripts.ib_local.relation_discovery import _load_records

                discovered_records = _load_records(archive, active_only=False)
            except Exception:
                discovered_records = []
        if discovered_records and not canonical:
            _hydrate_discovered_into_store(archive, store, discovered_records, persist_new=writable)

    elif discovered_records:
        _hydrate_discovered_into_store(None, store, discovered_records, persist_new=False)

    _ensure_builtin_learners(archive if _archive_is_writable(archive) else None, store)

    if archive is not None and not include_warm:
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


def _closure_has_legacy_host_ops(closure: ClosureVal) -> bool:
    raw = json.dumps(closure.to_dict())
    return any(tok in raw for tok in ("_disc_eval_legacy", "_disc_eval_masked", "_disc_parents_ok"))


def rebuild_projections_from_lifecore(engine, *, archive=None) -> dict[str, int]:
    """Reconstruct discovered_relations & GenerativeBank projection buffers purely from Lifecore store."""
    model = engine.model
    arch = archive if archive is not None else getattr(model, "_causal_archive", None)
    if arch is None:
        return {"discovered_relations": 0, "relation_slots": 0}
    store = get_lifecore_store(arch, force_reload=True, include_warm=True)
    disc_count = 0
    if getattr(arch, "db", None) is not None and _archive_is_writable(arch):
        from scripts.ib_local.relation_discovery import ensure_tables

        ensure_tables(arch)
        with arch.db:
            for oid, obj in sorted(store.records.items()):
                if not oid.startswith("disc_rel:"):
                    continue
                rec = dict(obj.metadata or {})
                rec["id"] = oid
                rec["version"] = int(obj.version)
                rec["lifecycle"] = obj.lifecycle.to_dict()
                rec["dexec_closure"] = obj.closure.to_dict()
                st_u = store.usage_stats.get(oid, {})
                if "post_uses" in st_u:
                    rec["post_uses"] = int(st_u["post_uses"])
                if "cumulative_post_gain" in st_u:
                    rec["cumulative_post_gain"] = float(st_u["cumulative_post_gain"])
                lc = obj.lifecycle
                if lc.support_state == "falsified" or lc.legacy_status == "revoked":
                    status = "revoked"
                elif lc.call_worth == "deferred_uneconomical":
                    status = "deferred"
                else:
                    status = "active"
                rec["status"] = status
                created = int(rec.get("created_clock", 0))
                touched = int(rec.get("touched_clock", st_u.get("touched_clock", created)))
                arch.db.execute(
                    "INSERT OR REPLACE INTO discovered_relations (id, created_clock, touched_clock, status, payload) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (oid, created, touched, status, json.dumps(value_to_dict(rec), allow_nan=False)),
                )
                disc_count += 1
        if hasattr(arch, "_discovered_relations_cache"):
            arch._discovered_relations_cache = None

    rel_count = 0
    bank = getattr(model, "causal_relations", None)
    if bank is not None and hasattr(bank, "_materialize_slot_from_lifecore"):
        import torch

        rel_objs = [
            o for oid, o in sorted(store.records.items())
            if oid.startswith("rel_prog:") and "identity" in o.closure.captured_env
        ]
        id_to_slot = {int(bank.identity[s]): s for s in range(bank.capacity) if int(bank.identity[s]) > 0}
        for obj in rel_objs:
            rid_num = int(obj.closure.captured_env["identity"])
            slot = id_to_slot.get(rid_num)
            if slot is None:
                free = [s for s in range(bank.capacity) if int(bank.identity[s]) == 0]
                if not free:
                    continue
                slot = free[0]
                bank.identity[slot] = rid_num
                bank.version[slot] = int(obj.closure.captured_env.get("version", obj.version))
                id_to_slot[rid_num] = slot
            bank._materialize_slot_from_lifecore(slot, obj)
            sup_ids = obj.closure.captured_env.get("support_episode_ids")
            if sup_ids is not None and hasattr(bank, "support_episode_ids"):
                from scripts.ib_local.relation_evidence import install_episode_ids

                install_episode_ids(bank, model, slot, [int(x) for x in sup_ids])
            rel_count += 1
        if rel_count > 0:
            max_id = max(int(bank.identity.max().item()), int(bank.next_identity.item()) - 1)
            bank.next_identity.fill_(max_id + 1)
    return {"discovered_relations": disc_count, "relation_slots": rel_count}


def migrate_archive_to_s04(engine, archive, config: dict[str, Any] | None = None, *, cycle: int = 0) -> dict[str, Any]:
    """Explicit S04 migration: compile all legacy discovered laws, rel_prog & unknowns into canonical LifecoreStore."""
    from scripts.ib_local.lifecore_exec import (
        build_scoped_relation_closure,
        build_unknown_premise_closure,
    )
    from scripts.ib_local.relation_discovery import _load_records, compile_discovered_record_to_dexec

    ensure_lifecore_change_tables(archive)
    store = get_lifecore_store(archive)
    clock_now = int(getattr(getattr(engine.model, "memory", None), "clock", 0))

    # 1. Convert any legacy discovered_relations or _disc_eval_legacy ASTs to native pure D_exec closures
    migrated_disc = 0
    raw_disc = archive.db.execute(
        "SELECT id, created_clock, touched_clock, status, payload FROM discovered_relations ORDER BY created_clock ASC, id ASC"
    ).fetchall() if archive.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovered_relations'").fetchone() else []
    for rid, created, touched, status, blob in raw_disc:
        rec = json.loads(blob)
        rec.setdefault("id", rid)
        rec.setdefault("created_clock", int(created))
        rec.setdefault("touched_clock", int(touched))
        rec["status"] = str(status)
        cur = store.records.get(rid)
        need_compile = cur is None or _closure_has_legacy_host_ops(cur.closure)
        if need_compile:
            rec_no_cl = dict(rec)
            rec_no_cl.pop("dexec_closure", None)
            native_cl = compile_discovered_record_to_dexec(rec_no_cl)
            if cur is None:
                obj = store.register(rid, native_cl, version=int(rec.get("version", 1)), metadata=rec)
                persist_lifecore_object(archive, obj, clock=int(touched))
            else:
                if native_cl.captured_env:
                    env_edit = EditSpec(
                        target_id=rid,
                        source_version=int(cur.version),
                        edit_kind="update_env",
                        payload={"updates": dict(native_cl.captured_env), "event_name": "s04_env_migrate"},
                    )
                    cur = commit_lifecore_change(archive, store, env_edit, clock=clock_now, outcome_info={"migration": "s04"})
                body_edit = EditSpec(
                    target_id=rid,
                    source_version=int(cur.version),
                    edit_kind="replace_body",
                    payload={"body": native_cl.body.to_dict(), "param": native_cl.param, "event_name": "s04_nativize"},
                )
                commit_lifecore_change(archive, store, body_edit, clock=clock_now, outcome_info={"migration": "s04"})
            migrated_disc += 1

    # 2. Migrate GenerativeBank / relations + relation_program rows into canonical rel_prog:* closures
    rel_migrated = 0
    bank = getattr(engine.model, "causal_relations", None)
    has_rel_tbl = archive.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='relations'").fetchone() is not None
    if has_rel_tbl:
        rows = archive.db.execute(
            "SELECT r.id, r.generation, r.version, r.touched, p.payload "
            "FROM relations r LEFT JOIN relation_program p ON p.relation_id=r.id ORDER BY r.id"
        ).fetchall()
        for rid_num, gen, ver, touched, p_raw in rows:
            rel_key = f"rel_prog:{int(rid_num)}"
            if rel_key in store.records:
                continue
            axes_l, bounds_l, signs_l = [], [], []
            fam_val = int(rid_num)
            parent_val = 0
            prog_scores = prog_valid = reorganizations = sup_ids = None
            prog_cursor = 0
            if p_raw:
                pdata = json.loads(p_raw)
                fam_val = int(pdata.get("family", rid_num) or rid_num)
                parent_val = int(pdata.get("parent", 0))
                prog_cursor = int(pdata.get("program_cursor", 0))
                prog_scores = pdata.get("program_scores")
                prog_valid = pdata.get("program_score_valid")
                reorganizations = pdata.get("reorganizations")
                sup_ids = [int(x) for x in pdata.get("support_episode_ids", ()) if int(x) > 0]
                s_val = pdata.get("scope_valid", ())
                s_ax = pdata.get("scope_axes", ())
                s_bd = pdata.get("scope_bounds", ())
                s_sg = pdata.get("scope_signs", ())
                for ok, ax, bd, sg in zip(s_val, s_ax, s_bd, s_sg):
                    if ok:
                        axes_l.append(ax)
                        bounds_l.append(float(bd))
                        signs_l.append(-float(sg))
            cond_val = None
            if bank is not None:
                matches = [s for s in range(bank.capacity) if int(bank.identity[s]) == int(rid_num)]
                if matches:
                    cond_val = bank.condition[matches[0]].detach().cpu().tolist()
            cl_rel = build_scoped_relation_closure(
                int(rid_num),
                axes_l,
                bounds_l,
                signs_l,
                family=fam_val,
                generation=int(gen),
                parent=parent_val,
                condition=cond_val,
                program_scores=prog_scores,
                program_score_valid=prog_valid,
                program_cursor=prog_cursor,
                reorganizations=reorganizations,
                support_episode_ids=sup_ids,
                last_use=int(touched),
                version=1,
            )
            live_bank_ids = (
                {int(bank.identity[s]) for s in range(bank.capacity) if int(bank.identity[s]) > 0}
                if bank is not None
                else set()
            )
            res_mode = "hot" if int(rid_num) in live_bank_ids else "warm"
            lc_rel = LifecycleState(support_state="supported", call_worth="callable", residency=res_mode)
            obj_r = store.register(rel_key, cl_rel, lifecycle=lc_rel, version=1)
            persist_lifecore_object(archive, obj_r, clock=int(touched))
            rel_migrated += 1

    # 3. Migrate unknown_bindings rows into canonical unknown:* closures (keep most recent 16 hot, older warm)
    unk_migrated = 0
    has_unk_tbl = archive.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='unknown_bindings'").fetchone() is not None
    if has_unk_tbl:
        urows = archive.db.execute("SELECT id, payload, version, touched FROM unknown_bindings ORDER BY touched ASC, id ASC").fetchall()
        hot_cutoff = max(0, len(urows) - 16)
        for u_idx, (uid, u_raw, u_ver, u_clk) in enumerate(urows):
            u_key = str(uid) if str(uid).startswith("unknown:") else f"unknown:{uid}"
            if u_key in store.records:
                continue
            pdata = json.loads(u_raw)
            sup_cnt = int(archive.db.execute("SELECT COUNT(*) FROM unknown_evidence WHERE unknown_id=?", (uid,)).fetchone()[0])
            part_id = str(pdata.get("participant_id", "mother") or "mother")
            a_anchor = None
            if pdata.get("action") is not None and hasattr(engine.model, "encoder"):
                import torch

                dev = engine.model.encoder.weight.device
                dt = engine.model.encoder.weight.dtype
                a_t = torch.as_tensor(pdata["action"], device=dev, dtype=dt).reshape(1, -1)
                with torch.no_grad():
                    a_anchor = engine.model.encoder(a_t)[0].detach().cpu().tolist()
            cl_u = build_unknown_premise_closure(
                str(uid),
                support_count=sup_cnt,
                participant_id=part_id,
                action_anchor=a_anchor,
                version=max(1, int(u_ver)),
            )
            u_res = "hot" if u_idx >= hot_cutoff else "warm"
            lc_u = LifecycleState(support_state="supported", call_worth="callable", residency=u_res)
            obj_u = store.register(u_key, cl_u, lifecycle=lc_u, version=max(1, int(u_ver)), metadata={"participant_id": part_id})
            persist_lifecore_object(archive, obj_u, clock=int(u_clk))
            unk_migrated += 1

    with archive.db:
        archive._set_meta("lifecore_schema", 4)
    if hasattr(archive, "_discovered_relations_cache"):
        archive._discovered_relations_cache = None
    summary = {
        "schema": 4,
        "migrated_at_cycle": int(cycle),
        "discovered_laws_nativized": migrated_disc,
        "relations_migrated": rel_migrated,
        "unknowns_migrated": unk_migrated,
        "total_lifecore_objects": len(store.records),
    }
    if config is not None:
        config["lifecore_s04"] = dict(summary)
    return summary


def migrate_checkpoint_to_s04(src_ckpt, dst_work, *, temp_dir=None):
    """Create a fresh S04-native checkpoint + archive copy from a read-only source checkpoint."""
    from pathlib import Path
    import shutil
    from scripts.ib_local.life_runtime import load_strict_engine
    from scripts.ib_local.mother_checkpoint import save as save_ckpt

    src_p = Path(src_ckpt).resolve()
    dst_p = Path(dst_work).resolve()
    tmp_p = Path(temp_dir).resolve() if temp_dir is not None else (dst_p / "tmp_migrate")
    dst_p.mkdir(parents=True, exist_ok=True)
    tmp_p.mkdir(parents=True, exist_ok=True)

    loaded = load_strict_engine(src_p, dst_p, temp_dir=tmp_p, warm_runtime=True)
    engine, config = loaded.engine, loaded.config
    summary = migrate_archive_to_s04(engine, engine.model._causal_archive, config, cycle=int(loaded.cycle))
    body_out = dst_p / "body"
    body_out.mkdir(parents=True, exist_ok=True)
    ckpt_sha = save_ckpt(engine, body_out, int(loaded.cycle), config)
    (body_out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["checkpoint"] = str(body_out / "last.pt.gz")
    summary["checkpoint_sha256"] = ckpt_sha
    engine.model._causal_archive.close()
    shutil.rmtree(tmp_p, ignore_errors=True)
    return summary
