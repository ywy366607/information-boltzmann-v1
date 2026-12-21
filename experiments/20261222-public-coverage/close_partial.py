"""Read only. Interrupted streams contribute observed actions only. Expires 2026-12-25."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
from coverage_report import ARMS, WD, classify
from close_two import Ledger, load, OUT, evidence
from scripts.exam.autocat import stage_costs


def digest(seq):
    return sha256(json.dumps(seq).encode()).hexdigest()


def main():
    assert (WD/"STOP").exists()
    roots = load(WD/"roots.json")
    raw = dict(stop=(WD/"STOP").read_text(encoding="utf-8-sig"), locked=load(WD/"locked.json"),
               verdict="retired; no renewal or significance test", runs={}, comparisons={})
    families = dict(coverage=classify(), runs={})
    for seed in ("1","2"):
        actions = []
        for arm in ARMS:
            path = Path(roots[seed])/arm/f"seed{seed}"
            key = seed+"_"+arm
            if (path/"report.json").exists():
                seq, rec = evidence(path, 15000)
                rec["batch"] = load(WD/f"{key}.summary.json")
            else:
                with closing(Ledger(path, read_only=True, repair=False)) as ledger:
                    seq = [(r.tick,r.det["blob"]) for r in ledger.effective() if r.kind=="action"]
                assert [i for i,_ in seq] == list(range(len(seq)))
                rec = dict(report=None,path=str(path),action_sha256=digest(seq),
                           ledger_sha256=sha256((path/"ledger.jsonl").read_bytes()).hexdigest())
            actions.append(seq)
            raw["runs"][key] = dict(rec, action_count=len(seq))
            costs = stage_costs(str(path))
            if arm == ARMS[0]:
                world = costs["world_digest"]
            assert costs["world_digest"] == world
            rows = []
            for row in costs["stages"]:
                if row["stage_start"] >= len(seq):
                    continue
                if row["stage_end"] > len(seq):
                    row = {k:row[k] for k in ("family","stage_start","stage_actual_contacts")}
                    row.update(interrupted=True, actions=len(seq)-row["stage_start"])
                rows.append(row)
            families["runs"][key] = rows
            print(key,len(seq),sum(r["stage_actual_contacts"] for r in rows),
                  [r["family"] for r in rows if r.get("learned")],rows[-1]["family"])
        size = min(map(len,actions))
        diff = [i for (i,a),(_,b) in zip(*actions) if a!=b]
        raw["comparisons"][seed] = dict(prefix=size,differences=len(diff),
            first_difference=next(iter(diff),None),hashes=[digest(a[:size]) for a in actions])
        print(raw["comparisons"][seed])
    for name,data in (("raw",raw),("families",families)):
        file = OUT/f"s1_stopped_{name}_20261222.json"
        file.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        assert load(file)==json.loads(json.dumps(data))


if __name__=="__main__":
    main()
