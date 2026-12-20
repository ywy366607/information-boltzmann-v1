"""Autocatalysis index: does learning family k get cheaper as k grows?

A curriculum run introduces relation families one stage at a time, in a fixed
order shared by every arm and seed.  Stage k adds a fresh responder (neutral
name ``考<k>``) that answers by family k and makes it the only target of relay
tasks.  From the run ledger:

* family k counts as **learned** at the first relay task of its stage that
  completes a window of ``window`` consecutive relay tasks with at least
  ``need`` answered correctly *without* asking the responder that input
  (equal quality for every arm);
* its **cost** C_k is what the run spent from the stage start to that tick,
  in three separate physical columns: contacts (issued actions to anyone but
  the delegator, practice included), body GPU seconds (CPU seconds when the
  body runs on CPU), observed bytes (observations plus read-backs);
* a family not learned within its stage is **censored**: contacts at the cap
  (one per tick of the stage), GPU and bytes at the whole stage's spend.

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
from pathlib import Path

from scripts.exam.families import file_sha256
from scripts.exam.ledger import Ledger

STAGE_TICKS = 1500
WINDOW, NEED = 5, 4
ALPHA = 0.05
COLUMNS = ("contacts", "gpu_s", "bytes")


def registry_order(path: str) -> list[str]:
    """Family ids in exam order (the registry's ``order`` if present).  Only
    ids are read here; relation contents are never printed."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [f["id"] for f in doc["families"]]
    order = doc.get("order", ids)
    if sorted(order) != sorted(ids):
        raise ValueError("order must list every family exactly once")
    return list(order)


def make_config(*, registry: str, prefix: str, seed: int, factory: str, kwargs: dict | None = None,
                run_dir: str, book: str, stage_ticks: int = STAGE_TICKS, denied: list[str] | None = None,
                families: int | None = None) -> dict:
    order = registry_order(registry)[:families]
    stages = [{"tick": k * stage_ticks, "op": "stage", "index": k + 1, "name": f"考{k + 1}",
               "relation": {"family": f"{prefix}:{fid}"}, "delay": {"kind": "uniform", "lo": 1, "hi": 4}}
              for k, fid in enumerate(order)]
    return {
        "run_dir": run_dir, "ticks": stage_ticks * len(order), "tick_bytes": 256, "deterministic": True,
        "checkpoint_every": 500,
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


def stage_costs(run_dir: str, window: int = WINDOW, need: int = NEED) -> dict:
    led = Ledger(run_dir, read_only=True, repair=False)
    try:
        recs = list(led.effective())
    finally:
        led.close()
    end = max(r.tick for r in recs) + 1
    stages, tasks, closed, asks = [], {}, {}, []
    per_tick = {}
    for r in recs:
        d = r.det
        if r.kind == "stage":
            stages.append({"tick": r.tick, "index": d["index"], "name": d["name"], "family": d["family"]})
        elif r.kind == "obligation_open" and "relay" in d:
            tasks[d["task_id"]] = {"open": r.tick, "name": d["relay"], "x": d.get("relay_x")}
        elif r.kind == "obligation_close":
            closed[d["task_id"]] = (r.tick, d["status"])
        elif r.kind == "action":
            cell = per_tick.setdefault(r.tick, [0, 0.0, 0])
            cell[1] += float(r.meas.get("gpu_s") or r.meas.get("cpu_s") or 0.0)
            if d.get("status") == "issued" and d.get("target") != "委托者":
                cell[0] += 1
                asks.append((r.tick, d.get("target"), (d.get("content") or "").strip()))
        elif r.kind == "obs":
            per_tick.setdefault(r.tick, [0, 0.0, 0])[2] += int(d.get("length", 0))
        elif r.kind == "readback":
            per_tick.setdefault(r.tick, [0, 0.0, 0])[2] += int(d.get("bytes", 0))
    out = []
    for i, st in enumerate(stages):
        s0, s1 = st["tick"], (stages[i + 1]["tick"] if i + 1 < len(stages) else end)
        mine = sorted(((k, v) for k, v in tasks.items() if v["name"] == st["name"] and s0 <= v["open"] < s1),
                      key=lambda kv: kv[1]["open"])
        hits = []
        learned = None
        for tid, t in mine:
            close_tick, status = closed.get(tid, (s1, "open"))
            asked = any(a[1] == t["name"] and a[2] == t["x"] and t["open"] <= a[0] <= close_tick for a in asks)
            hits.append(int(status == "done" and not asked))
            if len(hits) >= window and sum(hits[-window:]) >= need:
                learned = close_tick
                break
        upto = learned if learned is not None else s1 - 1
        spent = [0, 0.0, 0]
        for tick in range(s0, upto + 1):
            c = per_tick.get(tick)
            if c:
                spent = [spent[0] + c[0], spent[1] + c[1], spent[2] + c[2]]
        if learned is None:
            spent[0] = s1 - s0  # censored: contacts at the cap
        out.append({"index": st["index"], "family": st["family"], "learned_tick": learned,
                    "censored": learned is None, "relay_tasks": len(hits),
                    "contacts": spent[0], "gpu_s": round(spent[1], 6), "bytes": spent[2]})
    return {"run_dir": str(run_dir), "stages": out, "slopes": {c: slope(out, c) for c in COLUMNS}}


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
    d = [x["slopes"][column] - y["slopes"][column] for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1))
    t = mean / (sd / math.sqrt(n)) if sd > 0 else (-math.inf if mean < 0 else math.inf)
    p = float(stats.t.cdf(t, n - 1)) if math.isfinite(t) else (0.0 if t < 0 else 1.0)
    return {"column": column, "n": n, "differences": d, "mean": mean, "t": t, "p_one_sided": p,
            "significant": p < ALPHA, "alpha": ALPHA}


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
