"""Public assessment, read-only inputs. Expires 2026-12-24."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
import sys
from pilot import OUT,ROOT,autocat,pins
from scripts.exam.ledger import Ledger


def digest(data):
    return sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def read(seed,arm):
    folder = OUT/f"{seed}_{arm}"
    report = json.loads((folder/"report.json").read_text(encoding="utf8"))
    scores = autocat.stage_costs(str(folder))
    s = report["summary"]
    assert not report["violations"] and not s["consistency_failures"] and not s["auto_restores_missing"]
    assert scores["world_seed"]==seed
    rows = scores["stages"]
    assert len(rows)==10
    cfg = json.loads((OUT/f"{seed}_{arm}.json").read_text(encoding="utf8"))
    assert cfg["family_order"]==scores["family_order"]
    names = {"p."+digest(r["name"]):r["family"] for r in rows}
    work = [Counter() for _ in rows]
    actions, settlements, opens, closes, tasks = [], {}, {}, {}, []
    with closing(Ledger(folder,read_only=True,repair=False)) as ledger:
        ledger.verify()
        for r in ledger.effective():
            d,t = r.det,r.tick
            if r.kind=="action":
                assert t==len(actions)
                actions.append(d["blob"])
                work[t//1500].update(r.meas.get("costs",{}))
                if d.get("target")=="委托者":
                    tasks.append((t,d.get("content")))
            if r.kind=="checkpoint":
                work[t//1500].update(r.meas)
            if r.kind=="obligation_open" and "relay" in d:
                opens[d["task_id"]] = (t,d["relay"],d["relay_x"])
            if r.kind=="obligation_close":
                closes[d["task_id"]] = d["status"]
            if r.kind=="obs":
                for v in d.get("event_meta",{}).values():
                    if "settle" in v:
                        settlements[str(v["task_id"])] = (t,v["settle"])
        sem = ledger.semantic_digest()
    assert len(actions)==s["ticks"]
    for i,row in enumerate(rows):
        tasks_in = [k for k,(t,p,_) in opens.items() if p==row["name"] and t//1500==i]
        row["outcomes"] = dict(Counter(closes.get(k,"open") for k in tasks_in))
        row["work"] = work[i]
    routes = []
    checkpoint = sorted((folder/"body").glob("ckpt_*/language.sqlite"))[-1]
    with closing(sqlite3.connect(checkpoint.as_uri()+"?mode=ro",uri=True)) as db:
        for data, in db.execute("SELECT result FROM receipts WHERE port LIKE 'task.%' ORDER BY rowid"):
            v = json.loads(data)["value"]
            a = v["assertion"]
            route = a.get("route",[])
            if not route or route==[a["source"]]:
                continue
            tid = a["id"]
            t,p,x = opens[tid]
            sent, = [i for i,txt in tasks if txt==f"#{tid} {a['submitted']}"]
            settled, verdict = settlements[tid]
            assert t<=sent<=settled and a["x"]==x and a["source"]=="p."+digest(p)
            assert (v["verdict"] is True)==(verdict=="done")
            routes.append(dict(id=tid,open=t,sent=sent,settled=settled,target=names[a["source"]],
                               inputs=[names[k] for k in route],verdict=verdict))
    if arm=="cut":
        assert not routes and not any(c["s1_words"] for c in work)
    print(seed,arm,s["ticks"],scores["total_actual_contacts"],scores["learned_count"],
          [r["actual_contacts"] for r in rows],routes,flush=True)
    return dict(scores=scores,summary=s,actions_digest=digest(actions),semantic_digest=sem,
                ledger_sha256=sha256((folder/"ledger.jsonl").read_bytes()).hexdigest(),
                checkpoint=str(checkpoint),transfers=routes),actions,opens


def compare(seed):
    a,x,opens = read(seed,"full")
    b,y,other = read(seed,"cut")
    common = min(len(x),len(y))
    assert a["scores"]["world_digest"]==b["scores"]["world_digest"]
    assert a["scores"]["family_order"]==b["scores"]["family_order"]
    assert {k:v for k,v in opens.items() if v[0]<common}=={k:v for k,v in other.items() if v[0]<common}
    differences = [i for i in range(common) if x[i]!=y[i]]
    rows = list(zip(a["scores"]["stages"],b["scores"]["stages"]))
    m,n = rows[8]
    assert m["family"]=={1:"P:P07",3:"P:P02"}[seed]
    t = m["stage_start"]
    regressions = [u["family"] for u,v in rows if u!=m and v["learned"] and
                   (not u["learned"] or u["actual_contacts"]>v["actual_contacts"])]
    counts = [sum(u["stage_start"]<=i<u["stage_end"] for i in differences) for u,_ in rows]
    gates = [m["learned"] and 2*m["actual_contacts"]<=n["actual_contacts"],
             any(i>=t for i in differences),not regressions]
    lost = [u["family"] for u,v in rows if u["family"]!=m["family"] and
            u["outcomes"].get("done",0)<v["outcomes"].get("done",0)]
    print(seed,"gates",gates,"differences",counts,regressions,flush=True)
    return dict(full=a,cut=b,common=common,differences=counts,
                first=next(iter(differences),None),first_since_target=next((i for i in differences if i>=t),None),
                preregistered_gates=gates,preregistered_pass=all(gates),regressions=regressions,
                fewer_completed=lost,passed=all(gates) and not lost)


if __name__=="__main__":
    hashes = json.loads((OUT/"pins.json").read_text())
    assert hashes==pins()
    if len(sys.argv)>1:
        read(int(sys.argv[1]),sys.argv[2])
    else:
        data = dict(inputs=hashes,pairs=[compare(1),compare(3)])
        data["preregistered_pass"] = all(p["preregistered_pass"] for p in data["pairs"])
        data["decision_note"] = "Original registration plus user non-regression including completed relay counts. The latter was report-only in the registration."
        data["passed"] = all(p["passed"] for p in data["pairs"])
        data["gpu_s"] = sum(p[k]["summary"]["cost"]["gpu_s"] for p in data["pairs"] for k in ("full","cut"))
        assert data["gpu_s"]<=7200
        (ROOT/"results/published/b_coordinate_pairs_20261223.json").write_text(
            json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
