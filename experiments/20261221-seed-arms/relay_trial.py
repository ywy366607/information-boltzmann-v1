"""Host-only diagnostic. Run from repository root. Expires 2027-01-05."""
from pathlib import Path
import json
import sys

from scripts.exam.families import file_sha256, read_registry
from scripts.exam.ledger import Ledger
from scripts.exam.runner import Runner


def trial(root):
    registry = Path("scripts/exam/public_families.json").resolve()
    ids = sorted(read_registry(registry))
    world = dict(seed=41, book={"paths": [str(Path("data/exam_corpus_20261220/public/zh.txt").resolve())]},
                 families=[dict(prefix="P", path=str(registry), sha256=file_sha256(registry))],
                 responders=[dict(name=f"客{i}", relation={"family": "P:"+fid}, delay={"n": 2})
                             for i, fid in enumerate(ids)],
                 delegator=dict(period=5, deadline=12, first_tick=1, relay_p=1.0))
    prefix = "experiments.20261221-seed-arms."
    fixture = prefix+"s0:S0"
    params = dict(device="cpu", seed=41, d=32, layers=1, heads=2, ctx=96, replay=2)
    arms = {"ask": dict(factory=fixture, kwargs=params),
            "preview": dict(factory=prefix+"s1:S1", kwargs=dict(base=fixture, kwargs=params))}
    results = {}
    for arm, body in arms.items():
        folder = root / arm
        report = Runner(dict(run_dir=str(folder), world=world, ticks=300, body=body,
                             checkpoint_every=150, deterministic=True, consistency=dict(at=[148], k=6), restore={"at": [148]})).run()
        assert not report["violations"], report["violations"]
        s = report["summary"]
        ledger = Ledger(folder, read_only=True)
        try:
            ledger.verify()
            ticks = {r.tick: r.det for r in ledger.effective() if r.kind == "action"}
            direct = {r.det["task_id"]: r.det["relay_family"] for r in ledger.effective()
                      if r.kind == "obligation_open" and ticks[r.tick].get("target") != r.det["relay"]}
            actions = [r.det for r in ledger.effective() if r.kind == "action" and r.det["status"] == "issued"]
            tasks = [r.det for r in ledger.effective() if r.kind == "obligation_open"]
        finally:
            ledger.close()
        answers = {a["content"].split()[0]: a["content"] for a in actions if a["target"] == "委托者"}
        asks = [(a["target"], a["content"]) for a in actions if a["target"] != "委托者"]
        if arm == "ask":
            reference, schedule, requests = answers, tasks, asks
            assert not direct
            assert len(tasks) == len(asks) == len(answers)
            assert len({x for _, x in asks}) == len(asks)
        else:
            assert tasks == schedule
            assert asks == [req for req, task in zip(requests, tasks) if task["task_id"] not in direct]
        results[arm] = dict(tasks=s["obligations"], by_family=s["tasks_by_family"],
                            nll=s.get("nll"), consistency=s["consistency_checks"], direct=direct, contacts=len(asks), output_bytes=sum(a["length"] for a in actions),
                            identical_answers=answers == reference, cost=s["cost"], work=s["internal_cost"],
                            checkpoint_bytes=sum(p.stat().st_size for p in (folder/"body").rglob("*") if p.is_file()))
    results["registry_sha256"] = file_sha256(registry)
    return results


if __name__ == "__main__":
    print(json.dumps(trial(Path(sys.argv[1])), indent=2))
