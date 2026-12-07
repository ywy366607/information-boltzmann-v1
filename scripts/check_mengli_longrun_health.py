"""Read-only health check and anomaly detector for MengLi 16025 long run."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

WINDOW_SECONDS = 2400.0
STALE_SECONDS = 300.0
STARTUP_GRACE_SECONDS = 1200.0

API_FATAL_RE = re.compile(
    r"(caregiver harness HTTP (401|402|403)\b|insufficient[_\s]+(?:balance|quota|funds)|quota[_\s]+exceeded|INSUFFICIENT_QUOTA|PAYMENT_REQUIRED|Traceback \(most recent call last\):|CUDA out of memory)",
    re.IGNORECASE,
)
API_TRANSIENT_RE = re.compile(
    r"(caregiver harness HTTP (409|429|500|502|503|504)\b|delivery not confirmed|caregiver harness unavailable|caregiver speech failed)",
    re.IGNORECASE,
)
NUMERIC_NAN_LINE_RE = re.compile(r"\b(?:nan|inf|-inf)\b", re.IGNORECASE)


def _find_process(needle: str) -> list[dict]:
    ps = (
        f"Get-CimInstance Win32_Process | "
        f"Where-Object {{ $_.Name -match '^python' -and $_.CommandLine -like '*run_unified_mengli_life.py*' -and $_.CommandLine -like '*{needle}*' }} | "
        f"Select-Object ProcessId, WorkingSetSize, CreationDate | ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=15,
        )
        out = res.stdout.strip()
        if not out:
            return []
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            parsed = [parsed]
        return [
            {
                "pid": int(p["ProcessId"]),
                "rss_mib": round(int(p.get("WorkingSetSize", 0)) / (1024 ** 2), 1),
            }
            for p in parsed
            if "ProcessId" in p
        ]
    except Exception as exc:
        return [{"error": str(exc)}]


def _query_gpu() -> dict:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        line = res.stdout.strip().splitlines()[0]
        used_mb, total_mb, util = [float(x.strip()) for x in line.split(",")]
        return {
            "vram_used_mib": used_mb,
            "vram_used_gib": round(used_mb / 1024.0, 3),
            "vram_total_mib": total_mb,
            "gpu_util_pct": util,
        }
    except Exception as exc:
        return {"error": str(exc)}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _has_internal_repeat(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) < 12:
        return False
    # Check repeated 3+ char chunk appearing >= 4 times consecutively or overwhelmingly.
    if re.search(r"(.{3,20}?)\1{3,}", cleaned):
        return True
    words = cleaned.split(" ")
    if len(words) >= 8:
        counts: dict[str, int] = {}
        for w in words:
            if len(w) >= 2:
                counts[w] = counts.get(w, 0) + 1
        if counts and max(counts.values()) >= max(5, int(0.6 * len(words))):
            return True
    return False


def _scan_logs(stdout_text: str, stderr_text: str) -> dict:
    combined = (stdout_text + "\n" + stderr_text).splitlines()
    tail_lines = combined[-300:]
    fatal_hits = []
    transient_hits = []
    dialogue_prefix = ("    mengli ", "    reply ", "    stumble:")
    for line in tail_lines:
        if API_FATAL_RE.search(line):
            fatal_hits.append(line[:220])
        if API_TRANSIENT_RE.search(line):
            transient_hits.append(line[:220])
        if not line.startswith(dialogue_prefix) and not line.lstrip().startswith("["):
            # Skip arbitrary text lines; only flag explicit non-finite errors or Loss=NaN
            if re.search(r"(?:loss|nll|grad|mse)\s*[:=]\s*(?:nan|inf|-inf)\b", line, re.IGNORECASE):
                fatal_hits.append(line[:220])

    # Extract interesting stdout markers
    highlights = []
    for line in stdout_text.splitlines():
        if any(
            tag in line
            for tag in (
                "[MOTHER REFLECTION",
                "[SAVE @",
                "[FLUX @",
                "[3-MODEL @",
                "[UMWELT @",
                "later_use",
                "disc_rel",
                "[UNIFIED]",
            )
        ):
            highlights.append(line[:220])
    return {
        "fatal_hits": fatal_hits[-10:],
        "transient_hits": transient_hits[-15:],
        "transient_count_tail300": len(transient_hits),
        "highlights_tail": highlights[-12:],
        "stderr_tail": stderr_text.splitlines()[-20:],
    }


def analyze(work: Path, stdout_path: Path, stderr_path: Path) -> dict:
    needle = work.name
    procs = _find_process(needle)
    gpu = _query_gpu()
    events_path = work / "events.jsonl"
    metrics_path = work / "body" / "metrics.jsonl"
    outbox_path = work / "event_outbox.jsonl"
    ckpt_path = work / "body" / "last.pt.gz"
    report_path = work / "report.json"
    notes_path = work / "mother_notes.md"

    events = _read_jsonl(events_path)
    metrics = _read_jsonl(metrics_path)
    outbox = _read_jsonl(outbox_path)
    stdout_text = _read_text(stdout_path)
    stderr_text = _read_text(stderr_path)
    notes_text = _read_text(notes_path)
    log_scan = _scan_logs(stdout_text, stderr_text)

    now = time.time()
    events_age_s = round(now - events_path.stat().st_mtime, 1) if events_path.exists() else None
    stdout_age_s = round(now - stdout_path.stat().st_mtime, 1) if stdout_path.exists() else None
    ckpt_info = (
        {
            "exists": True,
            "size_mb": round(ckpt_path.stat().st_size / (1024 ** 2), 2),
            "age_seconds": round(now - ckpt_path.stat().st_mtime, 1),
        }
        if ckpt_path.exists()
        else {"exists": False}
    )

    report_exists = report_path.exists()
    report_summary = None
    if report_exists:
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            report_summary = {
                "source_cycle": (rep.get("source") or {}).get("cycle"),
                "output_cycle": (rep.get("output") or {}).get("cycle"),
                "timing": rep.get("timing"),
                "unified_port": {
                    k: (rep.get("unified_port") or {}).get(k)
                    for k in ("mother_turns", "provider_hit_rate", "summary_version", "care_stage", "care_plan_version")
                },
                "evaluation": rep.get("evaluation"),
                "restore_exact": rep.get("restore_exact"),
            }
        except Exception as exc:
            report_summary = {"parse_error": str(exc)}

    latest_ev = events[-1] if events else {}
    max_life_s = float(latest_ev.get("life_seconds") or 0.0)
    cur_cycle = int(latest_ev.get("cycle") or 0)
    total_ext_bytes = sum(int(e.get("external_bytes") or 0) for e in events)

    win_start_s = max(0.0, max_life_s - WINDOW_SECONDS)
    win_events = [e for e in events if float(e.get("life_seconds") or 0.0) >= win_start_s]
    win_bytes = sum(int(e.get("external_bytes") or 0) for e in win_events)
    win_cycles = sorted({int(e.get("cycle") or 0) for e in win_events})
    win_dt = max(1e-6, max_life_s - float(win_events[0].get("life_seconds") or 0.0)) if len(win_events) >= 2 else max(1e-6, max_life_s)

    # Metrics analysis
    interactions = []
    nonfinite_nll = []
    mother_total = 0
    mother_win = 0
    tool_win = 0
    book_reply_win = 0
    express_win = 0
    last_hit_rate = None
    win_nlls = []
    recent_exec_nlls = []
    discovered_events = []
    later_use_events = []

    for m in metrics:
        elapsed = float(m.get("elapsed_seconds") or 0.0)
        in_win = elapsed >= win_start_s
        nll = m.get("response_nll")
        if nll is not None and not math.isfinite(float(nll)):
            nonfinite_nll.append({"cycle": m.get("cycle"), "response_nll": str(nll)})
        elif nll is not None and float(nll) > 0:
            recent_exec_nlls.append(float(nll))
            if in_win:
                win_nlls.append(float(nll))

        world = m.get("world") or {}
        ch = world.get("channel", m.get("learning_trace", {}).get("situation", {}).get("channel", "unknown"))
        act = (m.get("learning_trace") or {}).get("situation", {}).get("activity")
        spoke = bool(m.get("spoke", False))
        child_text = world.get("child_text") or (
            (m.get("learning_trace") or {}).get("expression_choice", {}).get("utterance_text") if spoke else None
        )
        reply_text = world.get("mother_reply")
        received_msgs = world.get("received_messages") or []
        recv_speakers = [str(rm.get("speaker_id") or "") for rm in received_msgs if isinstance(rm, dict)]
        has_mother_recv = (
            ch == "dsh_mother"
            or bool(reply_text)
            or (world.get("mother_bytes") or 0) > 0
            or ("mother" in recv_speakers)
            or (m.get("mother_response_nll") is not None and float(m.get("mother_response_nll") or 0.0) > 0.0)
        )
        has_tool_recv = (
            ch == "tool"
            or str(world.get("speaker_id") or "").startswith("tool:")
            or any(sp.startswith("tool:") for sp in recv_speakers)
        )
        has_book_recv = (
            (world.get("speaker_id") == "book" and act == "receive")
            or ("book" in recv_speakers)
        )

        if has_mother_recv:
            mother_total += 1
            if in_win:
                mother_win += 1
        if in_win:
            if spoke or act == "express" or bool(world.get("child_text")):
                express_win += 1
            if has_tool_recv:
                tool_win += 1
            if has_book_recv:
                book_reply_win += 1

        gen_rel = m.get("generative_relation")
        if isinstance(gen_rel, dict) and (gen_rel.get("admitted") or gen_rel.get("revoked") or gen_rel.get("new_relations")):
            discovered_events.append({"cycle": m.get("cycle"), "gen_rel": gen_rel})
        expr_use = m.get("expression_use_bindings")
        if isinstance(expr_use, dict) and (expr_use.get("settled") or expr_use.get("gain") or expr_use.get("positive_uses")):
            later_use_events.append({"cycle": m.get("cycle"), "expr_use": expr_use})

        t_hit = world.get("caregiver_cache_hit_tokens")
        t_miss = world.get("caregiver_cache_miss_tokens")
        if isinstance(t_hit, (int, float)) and isinstance(t_miss, (int, float)) and (t_hit + t_miss) > 0:
            last_hit_rate = round(float(t_hit) / float(t_hit + t_miss), 4)

        if spoke or child_text or reply_text or has_mother_recv or has_tool_recv:
            interactions.append(
                {
                    "cycle": m.get("cycle"),
                    "elapsed_s": elapsed,
                    "channel": ch,
                    "activity": act,
                    "spoke": spoke,
                    "recv_speakers": recv_speakers,
                    "mengli": child_text,
                    "reply": (reply_text[:220] if isinstance(reply_text, str) else reply_text),
                }
            )

    outbox_pairs = []
    req_by_action: dict[str, str] = {}
    for ob in outbox:
        aid = str(ob.get("action_id") or "")
        if ob.get("kind") == "request":
            turns = ob.get("turn") or []
            if turns:
                msg = str(turns[-1][1])
                m_match = re.search(r"\[梦漓\]\s*(.+?)(?:\n\[|$)", msg, re.DOTALL)
                req_by_action[aid] = (m_match.group(1).strip() if m_match else msg[-160:].strip())
        elif ob.get("kind") == "result":
            outbox_pairs.append(
                {
                    "action_id": aid,
                    "mengli": req_by_action.get(aid, ""),
                    "mother": str(ob.get("raw_reply") or "")[:260],
                }
            )

    # Silence streak across executive spikes
    silent_streak = 0
    for m in reversed(metrics):
        if m.get("kind") == "calm_sensory_piece":
            continue
        if bool(m.get("spoke", False)) or bool((m.get("world") or {}).get("child_text")):
            break
        silent_streak += 1

    # Repetition check on last 10 spoken utterances
    spoken_texts = [
        re.sub(r"\s+", " ", str(it["mengli"]).strip())
        for it in interactions
        if it.get("mengli") and str(it.get("mengli")).strip()
    ]
    last10_spoken = spoken_texts[-10:]
    unique_ratio = (len(set(last10_spoken)) / len(last10_spoken)) if last10_spoken else None
    exact_last4_same = len(last10_spoken) >= 4 and len(set(last10_spoken[-4:])) == 1
    internal_repeats = [t for t in last10_spoken[-5:] if _has_internal_repeat(t)]

    # Decide alerts
    alerts = []
    if log_scan["fatal_hits"]:
        alerts.append(f"FATAL_LOG: {log_scan['fatal_hits'][-1]}")
    if log_scan["transient_count_tail300"] >= 5:
        alerts.append(f"API_TRANSIENT_SURGE: {log_scan['transient_count_tail300']} errors in tail")
    if nonfinite_nll:
        alerts.append(f"NONFINITE_NLL: {nonfinite_nll[:3]}")
    if len(recent_exec_nlls) >= 10:
        last10_nll_mean = sum(recent_exec_nlls[-10:]) / 10.0
        if last10_nll_mean > 4.0:
            alerts.append(f"HIGH_RESPONSE_NLL: last10 mean={last10_nll_mean:.3f}")
    else:
        last10_nll_mean = None

    if gpu.get("vram_used_gib") and gpu["vram_used_gib"] > 3.6:
        alerts.append(f"VRAM_HIGH: {gpu['vram_used_gib']} GiB")

    if len(last10_spoken) >= 6 and unique_ratio is not None and unique_ratio < 0.35:
        alerts.append(f"REPETITION_ALERT: unique_ratio={unique_ratio:.2f} over {len(last10_spoken)} utterances")
    if exact_last4_same:
        alerts.append(f"REPETITION_ALERT: last 4 utterances identical ({last10_spoken[-1][:60]})")
    if len(internal_repeats) >= 2:
        alerts.append(f"REPETITION_ALERT: internal loop in recent speech ({internal_repeats[-1][:60]})")

    if max_life_s >= STARTUP_GRACE_SECONDS:
        if express_win == 0:
            alerts.append("SILENCE_ALERT: 0 utterances in recent 40-min window")
        if silent_streak >= 25:
            alerts.append(f"SILENCE_ALERT: silent for {silent_streak} consecutive executive spikes")
        if express_win >= 10 and mother_win == 0 and tool_win == 0:
            alerts.append(f"MONOLOGUE_ALERT: {express_win} utterances in window with 0 mother & 0 tool replies")

    running = len([p for p in procs if "pid" in p]) > 0
    if running and events_age_s is not None and events_age_s > STALE_SECONDS:
        alerts.append(f"STALLED_ALERT: events.jsonl untouched for {events_age_s}s while process alive")

    if report_exists and not running:
        status = "COMPLETED"
    elif alerts:
        status = "ABORT_RECOMMENDED"
    elif not running and not report_exists:
        status = "ABORT_RECOMMENDED"
        alerts.append("PROCESS_MISSING_WITHOUT_REPORT")
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "alerts": alerts,
        "processes": procs,
        "gpu": gpu,
        "progress": {
            "cycle": cur_cycle,
            "life_seconds": round(max_life_s, 1),
            "life_minutes": round(max_life_s / 60.0, 1),
            "events_count": len(events),
            "metrics_count": len(metrics),
            "total_external_bytes": total_ext_bytes,
            "events_age_seconds": events_age_s,
            "stdout_age_seconds": stdout_age_s,
            "window_bytes": win_bytes,
            "window_bps": round(win_bytes / win_dt, 2),
            "window_cycle_span": [win_cycles[0], win_cycles[-1]] if win_cycles else None,
        },
        "interaction": {
            "mother_replies_total": mother_total,
            "mother_replies_window": mother_win,
            "outbox_mother_results_total": len(outbox_pairs),
            "tool_replies_window": tool_win,
            "book_receives_window": book_reply_win,
            "express_window": express_win,
            "silent_streak_spikes": silent_streak,
            "last_turn_cache_hit_rate": last_hit_rate,
            "last10_exec_nll_mean": round(last10_nll_mean, 4) if last10_nll_mean is not None else None,
            "last10_spoken_unique_ratio": round(unique_ratio, 3) if unique_ratio is not None else None,
            "recent_interactions": interactions[-8:],
            "recent_mother_dialogues": outbox_pairs[-5:],
            "discovered_events_tail": discovered_events[-5:],
            "later_use_events_tail": later_use_events[-5:],
        },
        "checkpoint": ckpt_info,
        "mother_notes_tail": notes_text.splitlines()[-25:],
        "log_scan": log_scan,
        "report_summary": report_summary,
    }


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--stdout", type=Path, required=True)
    ap.add_argument("--stderr", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    result = analyze(args.work.resolve(), args.stdout.resolve(), args.stderr.resolve())
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("HEALTHY", "COMPLETED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
