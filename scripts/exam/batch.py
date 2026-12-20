"""Multi-seed batch runner for the autocatalysis index curriculum.

Reads a plan JSON describing a registry, stage curriculum, seeds, arms, output
root, GPU/CPU budget, and body deny-list.  Generates per-(arm, seed) configs
via ``autocat.make_config``, runs them serially in subprocesses via
``python -m scripts.exam.runner``, resumes by skipping runs that already have
``report.json``, enforces a physical-time budget before starting each next run,
(seed-major, so a stopped batch keeps its pairs), and writes ``out_root/summary.json`` with ``stage_costs``, per-arm slope lists,
and pairwise ``autocat.compare`` results in plan arm order across all three
cost columns.

    python -m scripts.exam.batch PLAN.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.exam import autocat
from scripts.exam.ledger import Ledger

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOOK = REPO_ROOT / "data/exam_corpus_20261220/public/zh.txt"
SEALED_ROOT = "D:/mengli-exam-sealed"
SEALED_ROOTS = (SEALED_ROOT.lower(),)
_NO_SEED_FACTORIES = frozenset({
    "scripts.exam.bodies:TaskBody",
    "scripts.exam.bodies:OracleRelayBody",
    "scripts.exam.bodies:SilentBody",
    "scripts.exam.bodies:AmnesiacBody",
    "scripts.exam.bodies:PeekingBody",
})
_REQUIRED_KEYS = ("registry", "prefix", "families", "stage_ticks", "seeds", "arms", "out_root", "gpu_budget_s")


def _norm_slashes(text: str) -> str:
    return text.replace("\\", "/").rstrip("/").lower()


def _is_sealed_path(raw: str) -> bool:
    """True when ``raw`` points into a sealed family directory."""
    candidates = [raw, str(Path(raw).expanduser().resolve(strict=False))]
    for cand in candidates:
        norm = _norm_slashes(cand)
        for root in SEALED_ROOTS:
            if norm == root or norm.startswith(root + "/"):
                return True
        for part in norm.split("/"):
            folded = part.replace("_", "-")
            if "mengli-exam-sealed" in folded or folded == "sealed":
                return True
    return False


def validate_plan(plan: dict) -> None:
    missing = [k for k in _REQUIRED_KEYS if k not in plan]
    if missing:
        raise ValueError(f"plan missing required keys: {missing}")
    registry = str(plan["registry"])
    if _is_sealed_path(registry):
        raise ValueError(f"refusing to run batch against sealed registry path: {registry}")
    arms = plan["arms"]
    if not isinstance(arms, list) or not arms:
        raise ValueError("plan['arms'] must be a non-empty list")
    seen: set[str] = set()
    for arm in arms:
        name = arm.get("name")
        if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"invalid arm name: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate arm name: {name!r}")
        seen.add(name)
        if not isinstance(arm.get("factory"), str) or not arm["factory"]:
            raise ValueError(f"arm {name!r} missing factory string")
    seeds = plan["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("plan['seeds'] must be a non-empty list")


def _body_cost(report: dict) -> tuple[float, str]:
    cost = report.get("summary", {}).get("cost", {})
    gpu_s = float(cost.get("gpu_s") or 0.0)
    if gpu_s > 0.0:
        return gpu_s, "gpu_s"
    cpu_s = float(cost.get("cpu_s") or 0.0)
    if cpu_s > 0.0:
        return cpu_s, "cpu_s"
    # On Windows time.process_time() has ~15.6 ms ticks, so fast scripted CPU
    # steps can round to 0.0; fall back to step wall_s rather than reporting 0.
    return float(cost.get("wall_s") or 0.0), "wall_s"


def _ledger_state(run_dir: Path) -> str:
    """Return 'none', 'finished', or 'incomplete' for an existing ``run_dir``."""
    ledger_file = run_dir / "ledger.jsonl"
    if not ledger_file.exists() or ledger_file.stat().st_size == 0:
        return "none"
    try:
        led = Ledger(run_dir, read_only=True, repair=False)
        try:
            recs = list(led.effective())
        finally:
            led.close()
    except Exception:
        return "incomplete"
    if not recs:
        return "none"
    return "finished" if recs[-1].kind == "run_end" else "incomplete"


def _archive_stale_dir(run_dir: Path) -> Path:
    n = 1
    while True:
        dest = run_dir.with_name(f"{run_dir.name}.stale_{n}")
        if not dest.exists():
            run_dir.rename(dest)
            return dest
        n += 1


def _build_run_config(plan: dict, arm: dict, seed: int, run_dir: Path, registry_path: Path, book_path: Path) -> dict:
    cfg = autocat.make_config(
        registry=str(registry_path),
        prefix=str(plan["prefix"]),
        seed=int(seed),
        factory=arm["factory"],
        kwargs=arm.get("kwargs") or {},
        run_dir=str(run_dir),
        book=str(book_path),
        stage_ticks=int(plan["stage_ticks"]),
        # The sealed families stay unreadable to every body, whatever the plan says.
        denied=list(dict.fromkeys([*(plan.get("deny") or []), SEALED_ROOT])),
        families=int(plan["families"]) if plan["families"] is not None else None,
    )
    if "deterministic" in plan:
        cfg["deterministic"] = bool(plan["deterministic"])
    pass_seed = arm.get("pass_seed", arm["factory"] not in _NO_SEED_FACTORIES)
    if not pass_seed:
        cfg["body"]["kwargs"].pop("seed", None)
    return cfg


def _summarize(plan: dict, out_root: Path, runs: list[dict], *, spent_s: float, planned_runs: int,
               stopped: bool, stop_reason: str | None, stopped_at: dict | None) -> dict:
    arm_names = [a["name"] for a in plan["arms"]]
    seeds = [int(s) for s in plan["seeds"]]
    completed_runs = len(runs)
    avg_cost = (spent_s / completed_runs) if completed_runs else 0.0

    by_arm_seed: dict[tuple[str, int], dict] = {}
    slopes: dict[str, dict[str, list]] = {
        name: {col: [] for col in autocat.COLUMNS} for name in arm_names
    }
    for entry in runs:
        sc = entry.get("stage_costs")
        if sc is None:
            continue
        by_arm_seed[(entry["arm"], entry["seed"])] = sc
        for col in autocat.COLUMNS:
            slopes[entry["arm"]][col].append(sc["slopes"][col])

    comparisons: list[dict] = []
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            name_a, name_b = arm_names[i], arm_names[j]
            paired_seeds = [
                s for s in seeds
                if (name_a, s) in by_arm_seed and (name_b, s) in by_arm_seed
            ]
            item: dict = {"a": name_a, "b": name_b, "seeds": paired_seeds, "columns": {}}
            if len(paired_seeds) < 2:
                item["skipped"] = f"need >= 2 paired completed seeds (have {len(paired_seeds)})"
            else:
                list_a = [by_arm_seed[(name_a, s)] for s in paired_seeds]
                list_b = [by_arm_seed[(name_b, s)] for s in paired_seeds]
                for col in autocat.COLUMNS:
                    if any(x["slopes"][col] is None for x in list_a + list_b):
                        item["columns"][col] = {"skipped": "need >= 2 families for slope"}
                    else:
                        item["columns"][col] = autocat.compare(list_a, list_b, column=col)
            comparisons.append(item)

    return {
        "plan": {
            "registry": str(plan["registry"]),
            "prefix": str(plan["prefix"]),
            "families": plan["families"],
            "stage_ticks": int(plan["stage_ticks"]),
            "seeds": seeds,
            "arms": arm_names,
            "out_root": str(out_root),
            "gpu_budget_s": float(plan["gpu_budget_s"]),
        },
        "budget": {
            "gpu_budget_s": float(plan["gpu_budget_s"]),
            "spent_s": round(spent_s, 6),
            "completed_runs": completed_runs,
            "planned_runs": planned_runs,
            "avg_cost_s": round(avg_cost, 6),
            "stopped": stopped,
            "stop_reason": stop_reason,
            "stopped_at": stopped_at,
        },
        "runs": runs,
        "slopes": slopes,
        "comparisons": comparisons,
    }


def run_batch(plan: dict) -> dict:
    """Validate ``plan``, execute missing runs serially within budget, and write ``out_root/summary.json``."""
    validate_plan(plan)

    registry_path = Path(plan["registry"]).expanduser().resolve()
    book_path = Path(plan.get("book", DEFAULT_BOOK)).expanduser().resolve()
    out_root = Path(plan["out_root"]).expanduser().resolve()
    cfg_dir = out_root / "configs"
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    gpu_budget_s = float(plan["gpu_budget_s"])
    seeds = [int(s) for s in plan["seeds"]]
    arms = list(plan["arms"])
    planned_runs = len(arms) * len(seeds)

    runs: list[dict] = []
    spent_s = 0.0
    stopped = False
    stop_reason: str | None = None
    stopped_at: dict | None = None

    # Seed-major: every arm runs a seed before the next seed starts, so a batch
    # stopped by its budget still leaves complete pairs for the paired test.
    for seed in seeds:
        if stopped:
            break
        for arm in arms:
            arm_name = arm["name"]
            run_dir = out_root / arm_name / f"seed{seed}"
            report_path = run_dir / "report.json"

            if report_path.exists():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                cost_s, cost_src = _body_cost(report)
                spent_s += cost_s
                runs.append({
                    "arm": arm_name,
                    "seed": seed,
                    "run_dir": str(run_dir),
                    "skipped": True,
                    "returncode": 0 if not report.get("violations") else 1,
                    "cost_s": round(cost_s, 6),
                    "cost_source": cost_src,
                    "violations": len(report.get("violations", [])),
                    "stage_costs": autocat.stage_costs(str(run_dir)),
                })
                continue

            # Check budget before launching the next run.
            if gpu_budget_s <= 0.0:
                stopped = True
                stop_reason = f"gpu_budget_s={gpu_budget_s} <= 0; stopped before starting {arm_name}/seed{seed}"
                stopped_at = {"arm": arm_name, "seed": seed, "run_dir": str(run_dir)}
                break
            if runs:
                avg_s = spent_s / len(runs)
                projected_s = spent_s + avg_s
                if projected_s > gpu_budget_s:
                    stopped = True
                    stop_reason = (
                        f"projected spend {projected_s:.6f}s (spent={spent_s:.6f}s + avg={avg_s:.6f}s) "
                        f"exceeds gpu_budget_s={gpu_budget_s:.6f}s before starting {arm_name}/seed{seed}"
                    )
                    stopped_at = {"arm": arm_name, "seed": seed, "run_dir": str(run_dir)}
                    break

            cfg = _build_run_config(plan, arm, seed, run_dir, registry_path, book_path)
            cfg_path = cfg_dir / f"{arm_name}_seed{seed}.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            cmd = [sys.executable, "-m", "scripts.exam.runner", str(cfg_path)]
            state = _ledger_state(run_dir)
            if state == "finished":
                # report.json was removed after a completed run; preserve the old dir and run fresh.
                _archive_stale_dir(run_dir)
            elif state == "incomplete":
                cmd.append("--resume")

            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            if not report_path.exists():
                stopped = True
                tail = (proc.stderr or proc.stdout or "").strip()[-500:]
                stop_reason = (
                    f"runner failed (exit {proc.returncode}) without writing report.json "
                    f"for {arm_name}/seed{seed}: {tail}"
                )
                stopped_at = {"arm": arm_name, "seed": seed, "run_dir": str(run_dir)}
                break

            report = json.loads(report_path.read_text(encoding="utf-8"))
            cost_s, cost_src = _body_cost(report)
            spent_s += cost_s
            runs.append({
                "arm": arm_name,
                "seed": seed,
                "run_dir": str(run_dir),
                "skipped": False,
                "returncode": proc.returncode,
                "cost_s": round(cost_s, 6),
                "cost_source": cost_src,
                "violations": len(report.get("violations", [])),
                "stage_costs": autocat.stage_costs(str(run_dir)),
            })

    summary = _summarize(
        plan, out_root, runs,
        spent_s=spent_s, planned_runs=planned_runs,
        stopped=stopped, stop_reason=stop_reason, stopped_at=stopped_at,
    )
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan", help="path to batch plan JSON")
    args = ap.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    try:
        summary = run_batch(plan)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary["budget"], ensure_ascii=False, indent=2))
    has_failure = any(r.get("returncode", 0) != 0 for r in summary["runs"])
    if summary["budget"]["stopped"] and "runner failed" in (summary["budget"]["stop_reason"] or ""):
        return 1
    return 1 if has_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
