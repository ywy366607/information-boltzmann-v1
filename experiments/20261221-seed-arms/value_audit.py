"""Independent paired public decision from complete batch ledgers. Expires 2026-12-25."""
from hashlib import sha256
import json
from pathlib import Path

from scripts.exam.autocat import compare, stage_costs
from scripts.exam.ledger import Ledger


def audit(root, seeds=range(1,9), ticks=15000):
    arms = ("value_full", "value_cut")
    rows = {a: [] for a in arms}
    results = []
    for seed in seeds:
        pair = {}
        for arm in arms:
            path = Path(root[seed] if isinstance(root, dict) else root)/arm/f"seed{seed}"
            report = json.loads((path/"report.json").read_text(encoding="utf8"))
            s = report["summary"]
            if (report["violations"] or s["consistency_failures"] or s["auto_restores_missing"]
                    or s["ticks"] != ticks):
                raise ValueError(f"invalid run {path}")
            led = Ledger(path, read_only=True, repair=False)
            try:
                actions = [(r.tick,r.det["blob"]) for r in led.effective() if r.kind=="action"]
            finally:
                led.close()
            if [t for t,_ in actions] != list(range(ticks)):
                raise ValueError(f"incomplete actions {path}")
            costs = stage_costs(str(path))
            if costs["world_seed"] != seed or len(costs["family_order"]) != 10:
                raise ValueError(f"bad course {path}")
            rows[arm].append(costs)
            pair[arm] = dict(action_sha256=sha256(json.dumps(actions).encode()).hexdigest(),
                             obligations=s["obligations"], physical=s["cost"], internal=s["internal_cost"],
                             **{k:costs[k] for k in ("slopes","censored_rate","learned_count",
                                "total_actual_contacts","family_order","world_digest")})
        a,b = pair.values()
        if not a["world_digest"] or any(a[k]!=b[k] for k in ("family_order","world_digest")):
            raise ValueError("unpaired")
        results.append(dict(seed=seed,different=a["action_sha256"]!=b["action_sha256"],**pair))
    public = list(seeds)==list(range(1,9)) and ticks==15000
    test = compare(*rows.values()) if public else None
    passed = (test["significant"] and test["mean"]<0 and any(r["different"] for r in results)) if public else None
    return dict(pairs=results,contact_test=test,renewal_passed=passed)

