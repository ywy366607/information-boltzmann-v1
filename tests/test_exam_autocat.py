"""Autocatalysis index instrument: staged curriculum, learned-at detection, censoring, paired slopes."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.exam import autocat
from scripts.exam.runner import Runner

PUBLIC = Path(__file__).resolve().parents[1] / "scripts" / "exam" / "public_families.json"
FAMS = {"P02": {"type": "shift", "k": 1}, "P05": {"type": "rotate", "k": 1}, "P06": {"type": "swap_pairs"}}


def _registry(tmp_path: Path) -> str:
    doc = json.loads(PUBLIC.read_text(encoding="utf-8"))
    fams = [f for f in doc["families"] if f["id"] in FAMS]
    path = tmp_path / "curriculum.json"
    path.write_text(json.dumps({"schema": 1, "order": ["P02", "P05", "P06"], "families": fams}), encoding="utf-8")
    return str(path)


def _run(tmp_path: Path, name: str, seed: int, body: dict) -> dict:
    book = tmp_path / "book.txt"
    book.write_bytes(("从前，有一个小女孩，名叫莉莉。" * 80).encode("utf-8"))
    cfg = autocat.make_config(registry=_registry(tmp_path), prefix="C", seed=seed, factory=body["factory"],
                              kwargs=body.get("kwargs"), run_dir=str(tmp_path / name), book=str(book),
                              stage_ticks=140)
    cfg["deterministic"] = False
    cfg["body"]["kwargs"].pop("seed")
    report = Runner(cfg).run()
    assert report["violations"] == []
    return autocat.stage_costs(cfg["run_dir"])


def _oracle(asks):
    relations = {f"考{i + 1}": FAMS[fid] for i, fid in enumerate(["P02", "P05", "P06"])}
    return {"factory": "scripts.exam.bodies:OracleRelayBody", "kwargs": {"relations": relations, "asks": asks}}


def test_curriculum_learned_detection_censoring_and_paired_slope(tmp_path):
    asker = {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"answer_after": 1}}
    a, b = [], []
    for seed in (1, 2):
        grow = _run(tmp_path, f"grow{seed}", seed, _oracle([6, 3, 0]))
        never = _run(tmp_path, f"never{seed}", seed, asker)
        assert [s["family"] for s in grow["stages"]] == ["C:P02", "C:P05", "C:P06"]
        assert not any(s["censored"] for s in grow["stages"])
        contacts = [s["contacts"] for s in grow["stages"]]
        assert contacts[0] > contacts[1] > contacts[2] == 0
        assert all(s["censored"] and s["contacts"] == 140 for s in never["stages"])
        assert grow["slopes"]["contacts"] < 0 and never["slopes"]["contacts"] == 0
        a.append(grow)
        b.append(never)
    res = autocat.compare(a, b)
    assert res["mean"] < 0 and res["n"] == 2
