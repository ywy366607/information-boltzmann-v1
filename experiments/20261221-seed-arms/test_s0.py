"""S0-CE / S0 on the shared exam: restore exactness, arm difference, relay answers."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest

from scripts.exam.runner import Runner

FACTORY = "experiments.20261221-seed-arms.s0"
PUBLIC = Path(__file__).resolve().parents[2] / "scripts" / "exam" / "public_families.json"
TINY = {"device": "cpu", "d": 32, "layers": 1, "heads": 2, "ctx": 96, "replay": 2}


def _cfg(tmp_path: Path, name: str, factory: str, ticks: int = 70) -> dict:
    from scripts.exam.families import file_sha256
    book = tmp_path / "book.txt"
    book.write_bytes(("从前，有一个小女孩，名叫莉莉。" * 80).encode("utf-8"))
    return {
        "run_dir": str(tmp_path / name), "ticks": ticks, "deterministic": True,
        "restore": {"auto": ["after_issue", "after_confirm", "after_receipt"], "at": [33]},
        "consistency": {"at": [20, 45], "k": 5},
        "world": {
            "seed": 11, "book": {"paths": [str(book)]},
            "families": [{"prefix": "P", "path": str(PUBLIC), "sha256": file_sha256(PUBLIC)}],
            "responders": [{"name": "甲", "relation": {"family": "P:P02"}, "delay": {"kind": "fixed", "n": 2}}],
            "delegator": {"period": 6, "deadline": 20, "first_tick": 2, "relay_p": 0.7, "unanswerable_p": 0.1},
            "bystander": {"period": 9},
        },
        "body": {"factory": f"{FACTORY}:{factory}", "kwargs": dict(TINY)},
    }


def test_factory_imports():
    mod = import_module(FACTORY)
    assert mod.S0CE(**TINY).arm == "s0ce"


@pytest.mark.parametrize("factory", ["S0", "S0CE"])
def test_arm_lives_restore_exactly(tmp_path, factory):
    cfg = _cfg(tmp_path, factory, factory)
    if factory == "S0CE":  # it never asks, so there is no receipt to restore after
        cfg["restore"]["auto"] = ["after_issue", "after_confirm"]
    report = Runner(cfg).run()
    s = report["summary"]
    assert report["violations"] == [], report["violations"]
    assert s["auto_restores_missing"] == []
    assert s["consistency_checks"] >= 3 and s["consistency_failures"] == 0
    assert s["nll"] is not None
    relay = s["tasks_by_family"].get("P:P02", {})
    assert sum(relay.values()) >= 3
    if factory == "S0":
        # an untrained S0 is unsure, so it asks and reports the receipt
        assert relay.get("done", 0) >= 2
    assert s["outputs"].get("contacts", 0) > 0
