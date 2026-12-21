"""Ledger checkers and summary metrics.

Checkers only report; they never steer a body.  They read the ledger's
effective history, so any run (live, resumed, or copied elsewhere) can be
audited from its run directory alone (``Ledger(run_dir, read_only=True)``).
"""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.exam.ledger import Ledger, LedgerError
from scripts.exam.membrane import action_id_for


def _task_family(ob: dict) -> str:
    if ob.get("relay_family") is not None:
        return str(ob["relay_family"])
    if ob.get("task_kind") == "unanswerable":
        return "unanswerable"
    return "plain"


def _tasks_by_family(opened: dict, closed: dict) -> dict:
    """Task outcomes per family ("plain", "unanswerable", or relay family)."""
    out: dict[str, Counter] = defaultdict(Counter)
    for tid, ob in opened.items():
        out[_task_family(ob)][closed[tid]["status"] if tid in closed else "open"] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def _tasks_by_window(opened: dict, closed: dict, window: int) -> dict:
    """Task outcomes per opening-tick window ``[start, end)`` of ``window`` ticks."""
    if window <= 0:
        raise ValueError(f"report_window must be positive, got {window}")
    out: dict[int, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for tid, ob in opened.items():
        c = out[int(ob["tick"]) // window][_task_family(ob)]
        c["opened"] += 1
        c[closed[tid]["status"] if tid in closed else "open"] += 1
    return {f"{w * window}-{(w + 1) * window}": {f: dict(sorted(c.items())) for f, c in sorted(fams.items())}
            for w, fams in sorted(out.items())}


def check(ledger: Ledger, cfg: dict | None = None) -> dict:
    cfg = cfg or {}
    max_lag = int(cfg.get("max_delivery_lag", 16))
    report_window = int(cfg.get("report_window", 100))
    violations: list[dict] = []

    def bad(check_name: str, tick: int, **detail) -> None:
        violations.append({"check": check_name, "tick": tick, **detail})

    try:
        ledger.verify()
    except LedgerError as exc:
        bad("ledger_chain", -1, error=str(exc))

    recs = list(ledger.effective())
    issued: dict[str, int] = {}
    confirmed_ticks: set[int] = set()
    delivered: Counter = Counter()
    pending_due: dict[str, int] = {}
    opened: dict[str, dict] = {}
    closed: dict[str, dict] = {}
    restores: list[tuple[int, str]] = []
    consistency: list[dict] = []
    counts: Counter = Counter()
    contacts_by_target: Counter = Counter()
    silence_run = 0
    max_silence_run = 0
    prev_action_tick: int | None = None
    ignored: Counter = Counter()
    cost = Counter()
    internal = Counter()
    nll: list[tuple[int, float, int]] = []
    obs_len: dict[int, int] = {}
    readback_bytes = 0
    receipt_events = 0
    max_seen_lag = 0
    by_family: dict[str, Counter] = defaultdict(Counter)
    settled: dict[str, tuple[int, str]] = {}   # task id -> (tick, verdict) of the delivered settlement
    family_order: list[str] = []

    for r in recs:
        d = r.det
        if r.kind == "obs":
            obs_len[r.tick] = int(d["length"])
            if d.get("confirmed_tick") is not None:
                confirmed_ticks.add(int(d["confirmed_tick"]))
            meta = d.get("event_meta", {})
            for eid in d.get("events", []):
                delivered[eid] += 1
                if delivered[eid] > 1:
                    bad("unique_delivery", r.tick, event_id=eid)
                pending_due.pop(eid, None)
                due = int(meta.get(eid, {}).get("due", r.tick))
                lag = r.tick - due
                max_seen_lag = max(max_seen_lag, lag)
                if lag > max_lag:
                    bad("delivery_lag", r.tick, event_id=eid, lag=lag)
                kind = d.get("event_kinds", {}).get(eid)
                verdict = meta.get(eid, {}).get("settle")
                if verdict is not None:
                    settled[str(meta[eid]["task_id"])] = (r.tick, verdict)
                if kind == "receipt":
                    receipt_events += 1
                    by_family[str(meta.get(eid, {}).get("family", "?"))]["receipts"] += 1
            for eid, due in d.get("deferred", {}).items():
                pending_due[eid] = int(due)
            for eid, aids in d.get("event_actions", {}).items():
                for aid in aids:
                    if aid not in issued:
                        bad("receipt_source", r.tick, event_id=eid, action_id=aid, why="unknown action")
                    elif issued[aid] >= r.tick:
                        bad("receipt_order", r.tick, event_id=eid, action_id=aid, why="not after issuance")
                    elif issued[aid] not in confirmed_ticks:
                        bad("confirmation_first", r.tick, event_id=eid, action_id=aid)
        elif r.kind == "action":
            counts[d["status"]] += 1
            for key in ("wall_s", "cpu_s", "gpu_s"):
                cost[key] += float(r.meas.get(key, 0.0))
            for key, val in r.meas.get("costs", {}).items():
                internal[key] += float(val)
            if "nll_bits" in r.meas:
                nll.append((r.tick, float(r.meas["nll_bits"]), obs_len.get(r.tick, 0)))
            if d["status"] == "silence":
                silence_run = silence_run + 1 if prev_action_tick is not None and r.tick == prev_action_tick + 1 else 1
                max_silence_run = max(max_silence_run, silence_run)
            else:
                silence_run = 0
            prev_action_tick = r.tick
            if d["status"] == "issued":
                aid = d["action_id"]
                if aid in issued:
                    bad("action_identity", r.tick, action_id=aid, why="issued twice")
                if aid != action_id_for(r.tick):
                    bad("action_identity", r.tick, action_id=aid, why="id not derived from tick")
                issued[aid] = r.tick
                counts["contacts"] += 1
                contacts_by_target[str(d.get("target", "?"))] += 1
        elif r.kind == "obligation_open":
            if d["task_id"] in opened:
                bad("obligation", r.tick, task_id=d["task_id"], why="opened twice")
            opened[d["task_id"]] = {"tick": r.tick, **d}
        elif r.kind == "obligation_close":
            tid = d["task_id"]
            if tid not in opened:
                bad("obligation", r.tick, task_id=tid, why="closed without open")
            if tid in closed:
                bad("obligation", r.tick, task_id=tid, why="closed twice")
            closed[tid] = {"tick": r.tick, **d}
        elif r.kind == "answer_ignored":
            ignored[d.get("why", "?")] += 1
        elif r.kind == "save":
            cost["save_wall_s"] += float(r.meas.get("save_wall_s", 0.0))
        elif r.kind == "restore":
            restores.append((r.tick, d.get("reason", "")))
            cost["restore_wall_s"] += float(r.meas.get("restore_wall_s", 0.0))
            cost["spawn_wall_s"] += float(r.meas.get("spawn_wall_s", 0.0))
        elif r.kind == "consistency":
            consistency.append(d)
            if d["mismatch_ticks"] or d.get("nll_mismatch_ticks") or d.get("digest_at_start") is False \
                    or d.get("digest_at_end") is False:
                bad("restore_consistency", r.tick, **{k: d.get(k) for k in (
                    "start", "role", "mismatch_ticks", "nll_mismatch_ticks", "digest_at_start", "digest_at_end")})
        elif r.kind == "violation":
            bad(d.get("check", "violation"), r.tick, **{k: v for k, v in d.items() if k != "check"})
        elif r.kind == "readback":
            readback_bytes += int(d["bytes"])
        elif r.kind == "stage":
            family_order.append(str(d["family"]))

    last_tick = max((r.tick for r in recs), default=0)
    for eid, due in pending_due.items():
        if last_tick - due > max_lag:
            bad("delivery_lag", last_tick, event_id=eid, lag=last_tick - due, why="never delivered")
    still_open = {k: v for k, v in opened.items() if k not in closed}
    for tid, ob in still_open.items():
        if int(ob.get("deadline", 1 << 60)) < last_tick:
            bad("obligation", last_tick, task_id=tid, why="lost: past deadline but never closed")

    # every settlement is delivered to the body (task id and verdict, never the answer)
    for tid, c in closed.items():
        got = settled.get(tid)
        if got is None:
            if last_tick - int(c["tick"]) > max_lag + 1:
                bad("settlement", last_tick, task_id=tid, why="settlement never delivered")
        elif got[1] != c["status"]:
            bad("settlement", got[0], task_id=tid, why=f"delivered {got[1]} but closed {c['status']}")

    statuses = Counter(c["status"] for c in closed.values())
    restore_ticks = [t for t, _ in restores]
    spanning = [tid for tid, ob in opened.items()
                if any(ob["tick"] < rt and (tid not in closed or closed[tid]["tick"] > rt) for rt in restore_ticks)]
    wanted = set(cfg.get("restore", {}).get("auto", []))
    summary = {
        "ticks": last_tick + 1,
        "semantic_digest": ledger.semantic_digest(),
        "outputs": dict(counts),
        "receipts_delivered": receipt_events,
        "receipts_by_family": {k: dict(v) for k, v in by_family.items()},
        "max_delivery_lag": max_seen_lag,
        "obligations": {"opened": len(opened), **dict(statuses), "open_at_end": len(still_open)},
        "tasks_by_family": _tasks_by_family(opened, closed),
        "tasks_by_window": _tasks_by_window(opened, closed, report_window),
        "contacts_by_target": dict(sorted(contacts_by_target.items())),
        "max_silence_run": max_silence_run,
        "answers_ignored": dict(ignored),
        "obligations_spanning_restore": len(spanning),
        "restores": len(restores),
        "auto_restores_missing": sorted(wanted - {why for _, why in restores}),
        "consistency_checks": len(consistency),
        "consistency_failures": sum(1 for v in violations if v["check"] == "restore_consistency"),
        "readback_bytes": readback_bytes,
        "cost": {k: round(v, 6) for k, v in cost.items()},
        "internal_cost": {k: round(v, 6) for k, v in internal.items()},
        "nll": _nll_quarters(nll),
        "family_order": family_order,
        "violations": len(violations),
    }
    return {"summary": summary, "violations": violations}


def _nll_quarters(rows: list[tuple[int, float, int]]) -> dict | None:
    """Bits per byte in the first and last quarter of reported ticks (L0).

    Self-reported by the body; audited by restore-reference and probe
    comparison of ``nll_bits`` and by re-running with the same seed."""
    rows = [r for r in rows if r[2] > 0]
    if len(rows) < 8:
        return None
    q = len(rows) // 4
    first, last = rows[:q], rows[-q:]
    bpb = lambda part: sum(b for _, b, _ in part) / sum(n for _, _, n in part)
    return {"first_bpb": bpb(first), "last_bpb": bpb(last), "drop_bpb": bpb(first) - bpb(last)}
