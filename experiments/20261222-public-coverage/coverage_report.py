"""Host-only public report, expires 2026-12-25. Never called by a body."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.exam.families import apply_relation, read_registry

WD = ROOT / "runs/value_once_20261222"
PUBLIC = ROOT / "scripts/exam/public_families.json"
WIDTHS = (4, 5, 6)
ARMS = ("value_full", "value_cut")
DIGEST = "569511408525be96fba246fc32deb0b0e07230d29e2f0b74a8d13b7bb687dcee"


def classify():
    # A positive certificate uses the actual operator definition. A negative
    # certificate eliminates even the superset of all affine maps at one width.
    if sha256(PUBLIC.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("public curriculum changed")
    table = {}
    for fid, spec in read_registry(PUBLIC).items():
        row = table["P:"+fid] = dict(spec=spec, widths={})
        for n in WIDTHS:
            examples = {}
            maps = {(a,b) for a in range(n) for b in range(n)}
            for base in ("abcdef","bacdef","1abcde","abcde1","aaaaaa"):
                x = base[:n]
                y = apply_relation(spec,x)
                examples[x] = y
                maps = {(a,b) for a,b in maps if "".join(x[(a+i*b)%n] for i in range(n)) == y}
                if not maps:
                    break
            if maps:
                if spec == {"type":"reverse"}:
                    formula = (-1,-1)
                elif spec == {"type":"rotate","k":1}:
                    formula = (1,1)
                elif spec == {"type":"swap_pairs"} and n==4:
                    formula = (1,-1)
                else:
                    raise ValueError("no positive proof")
                assert tuple(i%n for i in formula) in maps
                row["widths"][str(n)] = dict(affine=formula)
            else:
                row["widths"][str(n)] = dict(counterexample=examples)
        row["expressible"] = all("affine" in v for v in row["widths"].values())
        row["reason"] = {"P01":"reverse","P05":"rotate","P04":"conditional numeric change",
                         "P06":"nonaffine at 5 and 6","P09":"content-dependent order"}.get(
                             fid,"changes symbols")
    return table


def signatures(table):
    return {fid:tuple(tuple((a+b*i)%n for i in range(n)) for n in WIDTHS
                      for a,b in [row["widths"][str(n)]["affine"]])
            for fid,row in table.items() if row["expressible"]}


def closure(generators):
    identity = tuple(tuple(range(n)) for n in WIDTHS)
    seen, todo = {identity}, [identity]
    while todo:
        current = todo.pop()
        for g in generators:
            word = tuple(tuple(x[i] for i in y) for x,y in zip(current,g))
            if word not in seen:
                seen.add(word)
                todo.append(word)
    return seen


def join(table, costs):
    sig = signatures(table)
    earlier, rows = [], []
    for stage in costs["stages"]:
        fid = stage["family"]
        row = {k:stage[k] for k in ("family","index","learned","learned_tick","censored",
                                   "contacts","actual_contacts","stage_actual_contacts","relay_tasks")}
        row.update(expressible=table[fid]["expressible"],
                   from_earlier_exact=sig.get(fid) in closure([sig[k] for k in earlier]))
        rows.append(row)
        if fid in sig:
            earlier.append(fid)
    if sorted(r["family"] for r in rows)!=sorted(table):
        raise ValueError("incomplete family set")
    return rows


def build():
    table = classify()
    sig = signatures(table)
    out = dict(public_sha256=DIGEST, scope="S1 learned positional maps and words only",
               gpu_seconds="budget only, never compare concurrent arms", families=table,
               exact_other_generators={k:dict(closure_size=len(c),reachable=v in c)
                 for k,v in sig.items() for c in [closure([s for i,s in sig.items() if i!=k])]},
               pairs=[])
    for seed in range(1,9):
        files = [WD/f"{seed}_{arm}.summary.json" for arm in ARMS]
        if not all(f.exists() for f in files):
            continue
        pair = dict(seed=seed)
        for arm,f in zip(ARMS,files):
            batch = json.loads(f.read_text(encoding="utf8"))
            run, = batch["runs"]
            costs = run["stage_costs"]
            if (run["arm"]!=arm or run["returncode"] or run["violations"] or
                    costs["world_seed"]!=seed or batch["plan"]["stage_ticks"]!=1500):
                raise ValueError(f"invalid run {f}")
            if arm==ARMS[0]:
                pair.update(world_digest=costs["world_digest"],order=costs["family_order"])
            if costs["world_digest"]!=pair["world_digest"] or costs["family_order"]!=pair["order"]:
                raise ValueError("different worlds")
            pair[arm] = join(table,costs)
        out["pairs"].append(pair)
    result = WD/"through_8.json"
    if result.exists() and len(out["pairs"])==8:
        out["decision_unmodified"] = json.loads(result.read_text(encoding="utf8"))
    return out


if __name__ == "__main__":
    while True:
        try:
            report = build()
            dest = WD/"public_long_report.json"
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(report,indent=2),encoding="utf8")
            temp.replace(dest)
            if "decision_unmodified" in report or "--watch" not in sys.argv:
                break
        except (PermissionError,json.JSONDecodeError):
            if "--watch" not in sys.argv:
                raise
        if time.time() >= time.mktime((2026,12,25,1,0,0,0,0,-1)) or (WD/"STOP").exists():
            break
        time.sleep(60)

