"""Read-only extension of the B evidence check. Expires 2026-12-24."""
import sys
import json
from trial import ROOT,OUT,pins
import readout

# Point this process's audit reader at the new public run; source files stay fixed.
readout.OUT = OUT


def assess(seed):
    pair = readout.compare(seed)
    a,b = [pair[k]["scores"]["stages"] for k in ("full","cut")]
    losses = []
    assert pair["full"]["summary"]["ticks"]==pair["cut"]["summary"]["ticks"]
    for i,(x,y) in enumerate(zip(a,b)):
        def failure(row,key):
            return row["outcomes"].get(key,0)
        if any(failure(x,key)>failure(y,key) for key in
               set(x["outcomes"]).union(y["outcomes"])-{"done"}):
            losses.append(x["family"])
    target = a[8]["family"]
    settled = [r for r in pair["full"]["transfers"] if r["target"]==target and
               r["verdict"]=="done" and r["settled"]<=(a[8]["learned_tick"] or -1)]
    from contextlib import closing
    with closing(readout.Ledger(OUT/f"{seed}_cut",read_only=True,repair=False)) as led:
        asks = {r.tick for r in led.effective() if r.kind=="action" and
                r.det.get("target")==b[8]["name"] and r.det.get("status")=="issued"}
    causal = [r["id"] for r in settled if r["sent"] in asks]
    pair["B_reference_only"] = {k:pair.pop(k) for k in
                               ("preregistered_pass","preregistered_gates","passed")}
    pair["increased_failures"] = losses
    pair["settled_instead_of_ask"] = causal
    pair["gates"] = dict(cold=b[8]["learned"] and b[8]["actual_contacts"]>=4,
                         saved=a[8]["learned"] and 2*a[8]["actual_contacts"]<=b[8]["actual_contacts"],
                         action=pair["first_since_target"] is not None and bool(causal),
                         quality=not (losses or pair["fewer_completed"] or pair["regressions"]))
    pair["passed"] = all(pair["gates"].values())
    print(seed,pair["gates"],"successful transfers",len(causal),flush=True)
    return pair


if __name__=="__main__":
    hashes = json.loads((OUT/"pins.json").read_text())
    assert hashes==pins()
    if len(sys.argv)>1:
        readout.read(int(sys.argv[1]),sys.argv[2])
    else:
        pairs = [assess(1),assess(3)]
        seconds = sum(p[k]["summary"]["cost"]["gpu_s"] for p in pairs for k in ("full","cut"))
        assert seconds<=7200
        path = ROOT/"results/published/correspondence_pairs_20261224.json"
        path.write_text(json.dumps(dict(inputs=hashes,pairs=pairs,passed=all(p["passed"] for p in pairs),
                                        gpu_s=seconds),indent=2,ensure_ascii=False)+"\n",encoding="utf8")
