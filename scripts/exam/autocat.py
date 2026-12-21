"""Autocatalysis index: does learning family k get cheaper as k grows?

A curriculum run introduces relation families one stage at a time, in a
per-seed shuffled order derived from an independent world random stream (shared
by every arm on that seed).  Stage k adds a fresh responder (neutral name
``考<k>``) that answers by family k and makes it the only target of relay
tasks.  From the run ledger:

* family k counts as **learned** when a contiguous window of ``window`` relay
  tasks of its stage all have delivered settlements inside the stage and at
  least ``need`` are answered correctly *without* asking the responder that
  input, seeing a bystander answer for it, or repeating a previously completed
  answer for the same ``(responder, input)`` (equal quality for every arm);
  the confirmation tick is the latest settlement tick in the first qualifying
  window;
* its **cost** C_k is what the run spent from the stage start to that tick,
  in three separate physical columns: contacts (issued actions to anyone but
  the delegator, practice included), body GPU seconds (CPU seconds when the
  body runs on CPU), observed bytes (observations plus read-backs);
* a family not learned within its stage is **censored**: contacts at the cap
  (one per tick of the stage), while actual contacts and full-stage actuals
  are reported separately alongside GPU and bytes.

The index of a run is the least-squares slope of log(1 + C_k) on k.  Arms
are compared per seed (same world seed, same order): d = slope_A - slope_B,
one-sided paired t-test that the mean of d is below 0.  The rule and level
are frozen with the exam spec (EXAM_AND_CURRICULUM.md section 7).

    python -m scripts.exam.autocat make --registry R.json --prefix S --seed 1 \
        --factory experiments.20261221-seed-arms.s0:S0 --out cfg.json
    python -m scripts.exam.autocat costs RUN_DIR [RUN_DIR ...]
    python -m scripts.exam.autocat compare --a RUN_DIR ... --b RUN_DIR ...
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

from scripts.exam.families import file_sha256
from scripts.exam.ledger import Ledger
from scripts.exam.world import derive_seed

STAGE_TICKS = 1500
WINDOW, NEED = 5, 4
ALPHA = 0.05
COLUMNS = ("contacts", "gpu_s", "bytes")
_BYSTANDER_RE = re.compile(r"→([^\s：:→【】［］]+)：([^\s｜\n]+)\s*｜\s*\1回：")


def registry_order(path: str) -> list[str]:
    """Family ids in exam order (the registry's ``order`` if present).  Only
    ids are read here; relation contents are never printed."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [f["id"] for f in doc["families"]]
    order = doc.get("order", ids)
    if sorted(order) != sorted(ids):
        raise ValueError("order must list every family exactly once")
    return list(order)


def family_order(registry: str, seed: int, families: int | None = None) -> list[str]:
    """Full permutation of registered families from an independent per-seed
    world stream, optionally sliced to the first ``families`` entries."""
    order = registry_order(registry)
    random.Random(derive_seed(int(seed), "family_order")).shuffle(order)
    return order[:families] if families is not None else order


def make_config(*, registry: str, prefix: str, seed: int, factory: str, kwargs: dict | None = None,
                run_dir: str, book: str, stage_ticks: int = STAGE_TICKS, denied: list[str] | None = None,
                families: int | None = None) -> dict:
    order = family_order(registry, seed, families=families)
    stages = [{"tick": k * stage_ticks, "op": "stage", "index": k + 1, "name": f"考{k + 1}",
               "relation": {"family": f"{prefix}:{fid}"}, "delay": {"kind": "uniform", "lo": 1, "hi": 4}}
              for k, fid in enumerate(order)]
    return {
        "run_dir": run_dir, "ticks": stage_ticks * len(order), "tick_bytes": 256, "deterministic": True,
        "checkpoint_every": 500,
        "family_order": [f"{prefix}:{fid}" for fid in order],
        "restore": {"auto": ["after_issue", "after_confirm", "after_receipt"]},
        "consistency": {"at": [stage_ticks // 2], "k": 8},
        "denied": list(denied or []),
        "world": {
            "seed": int(seed),
            "book": {"paths": [book]},
            "families": [{"prefix": prefix, "path": str(registry), "sha256": file_sha256(registry)}],
            "responders": [],
            "delegator": {"period": 8, "deadline": 48, "first_tick": 4, "unanswerable_p": 0.0, "relay_p": 0.8},
            "bystander": {"period": 23},
            "schedule": stages,
        },
        "body": {"factory": factory, "kwargs": dict(kwargs or {}, seed=int(seed))},
    }


def _sum_range(per_tick: dict[int, list], lo: int, hi: int) -> tuple[int, float, int]:
    contacts = 0
    gpu_s = 0.0
    nbytes = 0
    for tick in range(lo, hi + 1):
        c = per_tick.get(tick)
        if c:
            contacts += c[0]
            gpu_s += c[1]
            nbytes += c[2]
    return contacts, gpu_s, nbytes


def stage_costs(run_dir: str, window: int = WINDOW, need: int = NEED) -> dict:
    led = Ledger(run_dir, read_only=True, repair=False)
    try:
        recs = list(led.effective())
        world_seed: int | None = None
        world_digest: str | None = None
        stages: list[dict] = []
        tasks: dict[str, dict] = {}
        closed: dict[str, tuple[int, str]] = {}
        settled: dict[str, tuple[int, str]] = {}
        first_asked: dict[tuple[str | None, str], int] = {}
        bystander_seen: dict[tuple[str, str], int] = {}
        per_tick: dict[int, list] = {}
        for r in recs:
            d = r.det
            if r.kind == "run_start":
                if d.get("world_seed") is not None:
                    world_seed = int(d["world_seed"])
                if "world_digest" in d:
                    world_digest = d["world_digest"]
            elif r.kind == "stage":
                stages.append({"tick": r.tick, "index": d["index"], "name": d["name"], "family": d["family"]})
            elif r.kind == "obligation_open" and "relay" in d:
                tasks[str(d["task_id"])] = {
                    "open": r.tick,
                    "name": d["relay"],
                    "x": (d.get("relay_x") or "").strip(),
                }
            elif r.kind == "obligation_close":
                closed[str(d["task_id"])] = (r.tick, str(d["status"]))
            elif r.kind == "action":
                cell = per_tick.setdefault(r.tick, [0, 0.0, 0])
                cell[1] += float(r.meas.get("gpu_s") or r.meas.get("cpu_s") or 0.0)
                if d.get("status") == "issued" and d.get("target") != "委托者":
                    cell[0] += 1
                    key = (d.get("target"), (d.get("content") or "").strip())
                    prev = first_asked.get(key)
                    if prev is None or r.tick < prev:
                        first_asked[key] = r.tick
            elif r.kind == "obs":
                per_tick.setdefault(r.tick, [0, 0.0, 0])[2] += int(d.get("length", 0))
                meta = d.get("event_meta", {})
                for eid in d.get("events", ()):
                    em = meta.get(eid, {})
                    if "settle" in em and "task_id" in em:
                        settled[str(em["task_id"])] = (r.tick, str(em["settle"]))
                if "bystander" in d.get("event_kinds", {}).values():
                    blob_id = d.get("blob")
                    raw = led.blobs.get(blob_id) if blob_id else None
                    if raw is not None:
                        text = raw.decode("utf-8", errors="replace")
                        for m in _BYSTANDER_RE.finditer(text):
                            bkey = (m.group(1), m.group(2).strip())
                            prev = bystander_seen.get(bkey)
                            if prev is None or r.tick < prev:
                                bystander_seen[bkey] = r.tick
            elif r.kind == "readback":
                per_tick.setdefault(r.tick, [0, 0.0, 0])[2] += int(d.get("bytes", 0))
    finally:
        led.close()

    end = max((r.tick for r in recs), default=-1) + 1
    earliest_done: dict[tuple[str, str], tuple[tuple[int, int, str], str]] = {}
    for tid, t in tasks.items():
        c_info = closed.get(tid)
        s_info = settled.get(tid)
        if c_info is not None and c_info[1] == "done" and s_info is not None and s_info[1] == "done":
            key = (t["name"], t["x"])
            rank = (c_info[0], t["open"], tid)
            cur = earliest_done.get(key)
            if cur is None or rank < cur[0]:
                earliest_done[key] = (rank, tid)
    earliest_done_tid = {k: v[1] for k, v in earliest_done.items()}

    out = []
    for i, st in enumerate(stages):
        s0, s1 = st["tick"], (stages[i + 1]["tick"] if i + 1 < len(stages) else end)
        mine = sorted(
            ((tid, v) for tid, v in tasks.items() if v["name"] == st["name"] and s0 <= v["open"] < s1),
            key=lambda kv: (kv[1]["open"], kv[0]),
        )
        hits: list[int] = []
        in_stage_settle_ticks: list[int | None] = []
        for tid, t in mine:
            c_info = closed.get(tid)
            s_info = settled.get(tid)
            s_tick = s_info[0] if (s_info is not None and s0 <= s_info[0] < s1) else None
            in_stage_settle_ticks.append(s_tick)
            if c_info is not None and s_tick is not None and s_info is not None and s_info[1] == "done":
                deliver_tick = c_info[0]
                key = (t["name"], t["x"])
                hit = int(
                    c_info[1] == "done"
                    and first_asked.get(key, math.inf) > deliver_tick
                    and bystander_seen.get(key, math.inf) > deliver_tick
                    and earliest_done_tid.get(key) == tid
                )
            else:
                hit = 0
            hits.append(hit)
        relay_settled_in_stage = sum(1 for st_tick in in_stage_settle_ticks if st_tick is not None)
        candidate_ticks: list[int] = []
        for j in range(len(mine) - window + 1):
            w_ticks = in_stage_settle_ticks[j : j + window]
            if all(st_tick is not None for st_tick in w_ticks) and sum(hits[j : j + window]) >= need:
                candidate_ticks.append(max(st_tick for st_tick in w_ticks if st_tick is not None))
        learned = min(candidate_ticks) if candidate_ticks else None

        spent_to_learn = _sum_range(per_tick, s0, learned if learned is not None else s1 - 1)
        stage_full = _sum_range(per_tick, s0, s1 - 1)
        out.append({
            "index": st["index"],
            "name": st["name"],
            "family": st["family"],
            "stage_start": s0,
            "stage_end": s1,
            "learned": learned is not None,
            "learned_tick": learned,
            "censored": learned is None,
            "relay_tasks": len(mine),
            "relay_settled_in_stage": relay_settled_in_stage,
            "contacts": spent_to_learn[0] if learned is not None else (s1 - s0),
            "gpu_s": round(spent_to_learn[1], 6),
            "bytes": spent_to_learn[2],
            "actual_contacts": spent_to_learn[0],
            "stage_actual_contacts": stage_full[0],
            "stage_actual_gpu_s": round(stage_full[1], 6),
            "stage_actual_bytes": stage_full[2],
        })
    learned_count = sum(1 for s in out if s["learned"])
    censored_count = sum(1 for s in out if s["censored"])
    return {
        "run_dir": str(run_dir),
        "world_seed": world_seed,
        "world_digest": world_digest,
        "family_order": [s["family"] for s in out],
        "learned_count": learned_count,
        "censored_count": censored_count,
        "censored_rate": (censored_count / len(out)) if out else None,
        "total_actual_contacts": sum(s["stage_actual_contacts"] for s in out),
        "total_actual_gpu_s": round(sum(s["stage_actual_gpu_s"] for s in out), 6),
        "total_actual_bytes": sum(s["stage_actual_bytes"] for s in out),
        "stages": out,
        "slopes": {c: slope(out, c) for c in COLUMNS},
    }


def slope(stages: list[dict], column: str) -> float | None:
    pts = [(s["index"], math.log1p(float(s[column]))) for s in stages]
    if len(pts) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sxx


def compare(a: list[dict], b: list[dict], column: str = "contacts") -> dict:
    """Paired by world seed (position in the lists).  Tests mean(slope_a - slope_b) < 0."""
    from scipy import stats
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need the same number (>= 2) of paired runs per arm")
    for i, (x, y) in enumerate(zip(a, b)):
        if x.get("world_seed") is not None and y.get("world_seed") is not None:
            if x["world_seed"] != y["world_seed"]:
                raise ValueError(f"pair {i}: world_seed mismatch ({x['world_seed']} != {y['world_seed']})")
        if x.get("family_order") is not None and y.get("family_order") is not None:
            if x["family_order"] != y["family_order"]:
                raise ValueError(f"pair {i}: family_order mismatch ({x['family_order']} != {y['family_order']})")
    d = [x["slopes"][column] - y["slopes"][column] for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1))
    if sd > 0:
        se = sd / math.sqrt(n)
        t: float | None = mean / se
        p: float | None = float(stats.t.cdf(t, n - 1))
        t_crit = float(stats.t.ppf(0.975, n - 1))
        ci95: list[float] | None = [mean - t_crit * se, mean + t_crit * se]
        significant = p < ALPHA
        reason: str | None = None
    else:
        t = None
        p = None
        ci95 = None
        significant = False
        reason = "zero_variance"
    wilcoxon_p: float | None
    if all(v == 0 for v in d):
        wilcoxon_p = None
    else:
        try:
            wilcoxon_p = float(stats.wilcoxon(d, alternative="less").pvalue)
        except ValueError:
            wilcoxon_p = None
    out: dict = {
        "column": column,
        "n": n,
        "differences": d,
        "mean": mean,
        "t": t,
        "p_one_sided": p,
        "ci95": ci95,
        "wilcoxon_p": wilcoxon_p,
        "significant": significant,
        "alpha": ALPHA,
    }
    if reason is not None:
        out["unestimable_reason"] = reason
    if all(x.get("stages") and y.get("stages") for x, y in zip(a, b)):
        out["cum_saving_contacts"] = [
            sum(s["contacts"] for s in y["stages"]) - sum(s["contacts"] for s in x["stages"])
            for x, y in zip(a, b)
        ]
        out["learned_count_diff"] = [
            sum(1 for s in x["stages"] if s.get("learned", not s.get("censored", True)))
            - sum(1 for s in y["stages"] if s.get("learned", not s.get("censored", True)))
            for x, y in zip(a, b)
        ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--registry", required=True)
    m.add_argument("--prefix", default="S")
    m.add_argument("--seed", type=int, required=True)
    m.add_argument("--factory", required=True)
    m.add_argument("--kwargs", default="{}")
    m.add_argument("--run-dir", required=True)
    m.add_argument("--book", default="D:/information-boltzmann-v1/data/exam_corpus_20261220/public/zh.txt")
    m.add_argument("--stage-ticks", type=int, default=STAGE_TICKS)
    m.add_argument("--families", type=int, default=None)
    m.add_argument("--deny", action="append", default=[])
    m.add_argument("--out", required=True)
    c = sub.add_parser("costs")
    c.add_argument("runs", nargs="+")
    q = sub.add_parser("compare")
    q.add_argument("--a", nargs="+", required=True)
    q.add_argument("--b", nargs="+", required=True)
    q.add_argument("--column", default="contacts", choices=COLUMNS)
    args = ap.parse_args()
    if args.cmd == "make":
        cfg = make_config(registry=args.registry, prefix=args.prefix, seed=args.seed, factory=args.factory,
                          kwargs=json.loads(args.kwargs), run_dir=args.run_dir, book=args.book,
                          stage_ticks=args.stage_ticks, denied=args.deny, families=args.families)
        Path(args.out).write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    elif args.cmd == "costs":
        for run in args.runs:
            print(json.dumps(stage_costs(run), ensure_ascii=False))
    else:
        res = compare([stage_costs(r) for r in args.a], [stage_costs(r) for r in args.b], args.column)
        print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
