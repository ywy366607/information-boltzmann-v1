"""Offline paired audit only. Expires 2027-01-05 with the candidate."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

import torch

from scripts.exam.ledger import Ledger


def read_arm(root):
    ledger = Ledger(root, read_only=True)
    try:
        ledger.verify()
        rows = list(ledger.effective())
    finally:
        ledger.close()
    summary = json.loads((root / "report.json").read_text(encoding="utf8"))["summary"]
    assert not summary["violations"] and summary["ticks"] == 3000 and summary["cost"]["gpu_s"] > 0
    checkpoint = root / next(r.det["body"] for r in reversed(rows) if r.kind == "checkpoint")
    actions = {r.det["action_id"]: r for r in rows if r.kind == "action" and "action_id" in r.det}
    opened = {r.det["task_id"]: r.det for r in rows if r.kind == "obligation_open"}
    closed = {r.det["task_id"]: r.det for r in rows if r.kind == "obligation_close"}
    assert opened.keys() == closed.keys()
    outputs = {tid: actions[item["action_id"]].det["content"] for tid, item in closed.items()}
    sql = checkpoint / "language.sqlite"
    base = checkpoint / "base" if sql.exists() else checkpoint
    saved = torch.load(base / "s0.pt", map_location="cpu", weights_only=True)
    counts = json.loads(saved["st"])["counts"]
    assert counts["asked"] + counts["practice"] + len(outputs) == len(actions)
    summary.update(counts=counts, final_bytes=sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file()),
                   checkpoint_bytes=sum(r.meas["state_bytes"] for r in rows if r.kind == "checkpoint"),
                   book_bytes=sum(r.det["book_bytes"] for r in rows if r.kind == "obs"),
                   output_bytes=sum(r.det["length"] for r in actions.values()))
    if sql.exists():
        with closing(sqlite3.connect(sql.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            assert db.execute("pragma integrity_check").fetchone() == ("ok",)
            summary["products"] = dict(db.execute(
                "SELECT substr(name,1,instr(name,'.')),count(*) FROM definitions WHERE name LIKE '%.%' GROUP BY 1"))
            seen, local = set(), set()
            per_target = Counter()
            outstanding = Counter()
            direct = Counter()
            forecasts = Counter()
            done = set()
            resolved = {aid: (event, result) for event, result, aid in db.execute(
                    "SELECT event,result,json_extract(q.origin,'$.issue.action') FROM receipts r "
                    "JOIN requests q USING(ticket) ORDER BY r.rowid")}
            for aid, record in actions.items():
                a = record.det
                if aid not in resolved:
                    outstanding[a["target"]] += 1
                    if a["target"] != "委托者":
                        seen.add(a["content"])
                        local.add((a["target"], a["content"]))
                    continue
                event, result = resolved[aid]
                value = json.loads(result)["value"]
                if event.startswith("reply:"):
                    assert event == "reply:"+aid and value["input"] == actions[aid].det["content"]
                    x = value["input"]
                    proposal = value["proposal"]
                    for is_new, counts_here in ((x not in seen, forecasts),
                                                 ((a["target"], x) not in local, per_target)):
                        if is_new:
                            counts_here["settled_unseen"] += 1
                            if proposal:
                                counts_here["offered"] += 1
                                counts_here["correct"] += int(proposal[0] == value["answer"])
                    local.add((a["target"], x))
                    seen.add(x)
                    continue
                claim = value["assertion"]
                tid = claim["id"]
                assert event == "task:"+tid and aid == closed[tid]["action_id"]
                assert outputs[tid] == "#"+tid+" "+claim["submitted"]
                assert value["verdict"] is (closed[tid]["status"] == "done")
                done.add(tid)
                if claim.get("source"):
                    source = opened[tid]["relay"]
                    assert claim["source"] == "p."+sha256(json.dumps(source).encode()).hexdigest()
                if claim.get("route"):
                    direct[opened[tid]["relay_family"], closed[tid]["status"], claim["x"] not in seen] += 1
                if claim.get("source"):
                    seen.add(claim["x"])
                    local.add((source, claim["x"]))
            assert done == closed.keys()
            assert sum(direct.values()) == counts["inquiry"]
            summary["direct"] = [dict(family=k[0], outcome=k[1], unseen_at_issue=k[2], n=v)
                                 for k, v in direct.items()]
            summary["settled_global_first_issues"] = forecasts
            summary["settled_port_first_issues"] = per_target
            summary["open_at_end_by_port"] = outstanding
    return rows[0], opened, outputs, summary


def audit(left, right):
    a, b = read_arm(left), read_arm(right)
    same = {k: a[0].det[k] for k in ("world_digest", "world_seed", "exam_code", "tick_bytes")}
    assert all(b[0].det[k] == v for k, v in same.items())
    # Same task identity. Delivery and therefore deadline may shift when
    # other events fill a tick. Keep this as a separate failed strict test.
    same["identical_openings"] = a[1] == b[1]
    assert a[1].keys() == b[1].keys()
    shifts = {}
    for tid, task in a[1].items():
        other = b[1][tid]
        delta = other["deadline"] - task["deadline"]
        assert dict(task, deadline=other["deadline"]) == other
        if delta:
            shifts[tid] = delta
    same["deadline_shift"] = shifts
    base, candidate = [r[0].meas["config"]["body"] for r in (a, b)]
    assert candidate["kwargs"] == {"base": base["factory"], "kwargs": base["kwargs"]}
    same.update(base=base, identical_answers=a[2] == b[2], s0=a[3], s1=b[3])
    same["ratios"] = {k: b[3]["cost"][k] / a[3]["cost"][k] for k in ("cpu_s","gpu_s")}
    same["ratios"]["checkpoint_bytes"] = b[3]["checkpoint_bytes"] / a[3]["checkpoint_bytes"]
    return same


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]), Path(sys.argv[2]))
    result["sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        Path(sys.argv[3]), Path(__file__).with_name("s1.py"), Path(__file__).with_name("s1.life"))}
    print(json.dumps(result, indent=2))
