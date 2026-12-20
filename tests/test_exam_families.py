"""Relation families: primitive library, registries, sealing and the commitment check."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts.exam.families import (
    RelationError, apply_relation, check, file_sha256, load_families, read_registry, validate,
)
from scripts.exam.runner import Runner

PUBLIC = Path(__file__).resolve().parents[1] / "scripts" / "exam" / "public_families.json"
TASK_BODY = {"factory": "scripts.exam.bodies:TaskBody",
             "kwargs": {"answer_after": 3, "ask_to": "小反", "ask_every": 3}}


def _registry(path: Path, families: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": 1, "families": families}, ensure_ascii=False), encoding="utf-8")
    return {"prefix": "S", "path": str(path), "sha256": file_sha256(path)}


SEALED = [{"id": "F1", "relation": {"type": "pipeline", "steps": [{"type": "sbox", "seed": 5},
                                                                   {"type": "rotate", "k": 1}]}},
          {"id": "F2", "relation": {"type": "cond", "test": "len_even",
                                    "then": {"type": "sort"}, "else": {"type": "shift", "k": 4}}}]


def _cfg(tmp_path: Path, name: str, entry: dict, body: dict = TASK_BODY, ticks: int = 40) -> dict:
    book = tmp_path / "book.txt"
    book.write_bytes(("从前，有一个小女孩。" * 60).encode("utf-8"))
    return {"run_dir": str(tmp_path / name), "ticks": ticks, "body": body, "world": {
        "seed": 3, "book": {"paths": [str(book)]}, "families": [entry],
        "responders": [{"name": "小反", "relation": {"family": "S:F1"}, "delay": {"kind": "fixed", "n": 2}}],
        "schedule": [{"tick": 20, "op": "set_relation", "name": "小反", "relation": {"family": "S:F2"}}],
    }}


def test_primitives_compose_and_validate():
    assert apply_relation({"type": "pipeline", "steps": [{"type": "reverse"}, {"type": "shift", "k": 1}]},
                          "ab9") == "acb"   # 9 wraps to a
    assert apply_relation({"type": "swap_pairs"}, "abcde") == "badce"
    assert apply_relation({"type": "rotate", "k": 2}, "abcd") == "cdab"
    cond = {"type": "cond", "test": "has_digit", "then": {"type": "add", "k": 1, "m": 100}, "else": {"type": "sort"}}
    assert apply_relation(cond, "x41") == "42" and apply_relation(cond, "cab") == "abc"
    sbox = {"type": "sbox", "seed": 9}
    out = apply_relation(sbox, "abcdefgh")
    assert out == apply_relation(sbox, "abcdefgh") and len(set(out)) == 8 and out != "abcdefgh"
    assert validate(cond) == 2
    for bad in ({"type": "nope"}, {"type": "shift", "k": "1"}, {"type": "shift", "j": 1},
                {"type": "pipeline", "steps": []}, {"type": "cond", "test": "odd", "then": {}, "else": {}}):
        with pytest.raises(RelationError):
            validate(bad)
    deep = {"type": "reverse"}
    for _ in range(7):
        deep = {"type": "pipeline", "steps": [deep]}
    with pytest.raises(RelationError):
        validate(deep)
    with pytest.raises(RelationError):
        apply_relation({"type": "add"}, "abc")


def test_public_registry_passes_its_own_check():
    report = check(str(PUBLIC), [])
    assert report["problems"] == [] and report["families"] >= 10


def test_check_flags_duplicates_identity_and_silence(tmp_path):
    entry = _registry(tmp_path / "r.json", [
        {"id": "A", "relation": {"type": "reverse"}},          # duplicates public P01
        {"id": "B", "relation": {"type": "echo"}},             # equals its input
        {"id": "C", "relation": {"type": "add", "k": 1}},      # mostly no reply on letters
    ])
    problems = " ".join(check(entry["path"], [str(PUBLIC)])["problems"])
    assert "A: agrees with public_families.json:P01" in problems
    assert "B: equals its input" in problems and "C: no reply" in problems


def test_registry_hash_is_enforced(tmp_path):
    entry = _registry(tmp_path / "s.json", SEALED)
    assert set(load_families([entry])) == {"S:F1", "S:F2"}
    Path(entry["path"]).write_text(Path(entry["path"]).read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(RelationError, match="committed"):
        load_families([entry])
    with pytest.raises(RelationError):
        read_registry(_registry(tmp_path / "dup.json", SEALED + SEALED[:1])["path"])


def test_sealed_family_runs_labelled_and_location_free(tmp_path):
    a = _registry(tmp_path / "one" / "sealed.json", SEALED)
    b = dict(a, path=str(tmp_path / "two" / "sealed.json"))
    Path(b["path"]).parent.mkdir()
    shutil.copy(a["path"], b["path"])
    ra = Runner(_cfg(tmp_path, "ra", a)).run()
    rb = Runner(_cfg(tmp_path, "rb", b)).run()
    assert ra["violations"] == [] and rb["violations"] == []
    fams = ra["summary"]["receipts_by_family"]
    assert {"S:F1", "S:F2"} <= set(fams)
    assert ra["summary"]["semantic_digest"] == rb["summary"]["semantic_digest"]


def test_body_cannot_read_a_registry(tmp_path):
    entry = _registry(tmp_path / "sealed.json", SEALED)
    cfg = _cfg(tmp_path, "peek", entry, body={"factory": "scripts.exam.bodies:PeekingBody",
                                              "kwargs": {"target": entry["path"]}}, ticks=5)
    report = Runner(cfg).run()
    assert any(v["check"] == "forbidden_access" for v in report["violations"])


def test_relay_tasks_are_answered_through_the_named_responder(tmp_path):
    entry = _registry(tmp_path / "sealed.json", SEALED)
    cfg = _cfg(tmp_path, "relay", entry, body={"factory": "scripts.exam.bodies:TaskBody",
                                               "kwargs": {"answer_after": 1}}, ticks=60)
    cfg["world"]["delegator"] = {"period": 5, "deadline": 20, "first_tick": 2, "relay_p": 1.0}
    cfg["restore"] = {"auto": ["after_issue", "after_receipt"]}
    report = Runner(cfg).run()
    assert report["violations"] == []
    tasks = report["summary"]["tasks_by_family"]
    assert tasks.get("S:F1", {}).get("done", 0) >= 2 and tasks.get("S:F2", {}).get("done", 0) >= 2
    assert all(v.get("wrong", 0) == 0 for v in tasks.values())
    assert report["summary"]["auto_restores_missing"] == []


def test_settlements_are_delivered_with_verdict_but_never_the_answer(tmp_path):
    from scripts.exam.ledger import Ledger
    entry = _registry(tmp_path / "sealed.json", SEALED)
    cfg = _cfg(tmp_path, "settle", entry, body={"factory": "scripts.exam.bodies:TaskBody",
                                                "kwargs": {"answer_after": 1}}, ticks=60)
    cfg["world"]["delegator"] = {"period": 5, "deadline": 20, "first_tick": 2, "relay_p": 0.5}
    report = Runner(cfg).run()
    assert report["violations"] == []
    led = Ledger(cfg["run_dir"], read_only=True, repair=False)
    answers, texts = {}, []
    for r in led.effective():
        if r.kind == "obligation_open":
            answers[r.det["task_id"]] = r.det
        if r.kind == "obs":
            blob = led.blobs.get(r.det["blob"])
            if blob is not None:  # checkpoints may have collected old blobs
                texts.append(blob.decode("utf-8", errors="replace"))
    led.close()
    settle_lines = [ln for t in texts for ln in t.splitlines() if ("完成" in ln or "答错" in ln) and "任务#" in ln]
    assert settle_lines and all(len(ln.split()) == 2 for ln in settle_lines)


def test_a_name_can_leave_and_rejoin(tmp_path):
    entry = _registry(tmp_path / "sealed.json", SEALED)
    cfg = _cfg(tmp_path, "rejoin", entry, body={"factory": "scripts.exam.bodies:TaskBody",
                                                "kwargs": {"answer_after": 1}}, ticks=70)
    cfg["world"]["delegator"] = {"period": 5, "deadline": 20, "first_tick": 2, "relay_p": 1.0}
    cfg["world"]["schedule"] = [
        {"tick": 25, "op": "remove_responder", "name": "小反"},
        {"tick": 30, "op": "add_responder", "spec": {"name": "小反", "relation": {"family": "S:F2"},
                                                     "delay": {"kind": "fixed", "n": 2}}}]
    cfg["checkpoint_every"] = 20
    report = Runner(cfg).run()
    assert report["violations"] == []
    assert {"S:F1", "S:F2"} <= set(report["summary"]["tasks_by_family"])
