"""Tests for W1 exam report statistics in scripts.exam.checkers and world.py."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pytest

from scripts.exam import checkers
from scripts.exam.ledger import Ledger
from scripts.exam.runner import Runner

BOOK = ("从前，有一个小女孩，名叫莉莉。有一天，莉莉和妈妈去公园玩。" * 40).encode("utf-8")


def _book(tmp_path: Path) -> str:
    p = tmp_path / "book.txt"
    if not p.exists():
        p.write_bytes(BOOK)
    return str(p)


def _world(tmp_path: Path, *, seed: int = 11, responders: list[dict] | None = None,
           delegator: dict | None = None, bystander: dict | None = None) -> dict:
    w: dict = {"seed": seed, "book": {"paths": [_book(tmp_path)]}}
    if responders is not None:
        w["responders"] = responders
    if delegator is not None:
        w["delegator"] = delegator
    if bystander is not None:
        w["bystander"] = bystander
    return w


def _cfg(tmp_path: Path, name: str, body: dict, world: dict, ticks: int, **extra) -> dict:
    return {"run_dir": str(tmp_path / name), "ticks": ticks, "world": world, "body": body, **extra}


def test_tasks_by_family_all_unanswerable(tmp_path):
    world = _world(
        tmp_path,
        delegator={"period": 10, "deadline": 20, "first_tick": 2, "unanswerable_p": 1.0, "relay_p": 0.0},
    )
    body = {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"answer_after": 1}}
    report = Runner(_cfg(tmp_path, "unans_all", body, world, ticks=60)).run()
    s = report["summary"]
    assert report["violations"] == []
    # Tasks issued at ticks 2, 12, 22, 32, 42, 52 -> 6 opened, all answered by tick 53
    assert s["obligations"] == {"opened": 6, "done": 6, "open_at_end": 0}
    assert s["tasks_by_family"] == {"unanswerable": {"done": 6}}
    assert "plain" not in s["tasks_by_family"]


def test_tasks_by_family_split_and_never_in_obs(tmp_path):
    world = _world(
        tmp_path,
        seed=5,
        responders=[
            {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "fixed", "n": 2}},
        ],
        delegator={"period": 6, "deadline": 20, "first_tick": 2, "unanswerable_p": 0.35, "relay_p": 0.5},
    )
    body = {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"answer_after": 1}}
    cfg = _cfg(tmp_path, "split_mixed", body, world, ticks=160)
    report = Runner(cfg).run()
    s = report["summary"]
    assert report["violations"] == []
    tbf = s["tasks_by_family"]
    assert set(tbf) == {"plain", "unanswerable", "reverse"}
    assert sum(v.get("done", 0) for v in tbf.values()) == s["obligations"]["done"]
    assert sum(sum(v.values()) for v in tbf.values()) == s["obligations"]["opened"]
    assert all(v.get("done", 0) >= 1 for v in tbf.values())
    assert s["obligations"].get("wrong", 0) == 0

    led = Ledger(cfg["run_dir"], read_only=True, repair=False)
    try:
        kinds = Counter()
        for r in led.effective():
            if r.kind == "obligation_open":
                kinds[r.det["task_kind"]] += 1
            elif r.kind == "obs":
                blob = led.blobs.get(r.det["blob"])
                assert blob is not None
                text = blob.decode("utf-8", errors="replace")
                for leaked in ("task_kind", "unanswerable", "contacts_by_target",
                               "max_silence_run", "tasks_by_window"):
                    assert leaked not in text
    finally:
        led.close()
    assert kinds["plain"] == sum(tbf["plain"].values())
    assert kinds["unanswerable"] == sum(tbf["unanswerable"].values())
    assert kinds["relay"] == sum(tbf["reverse"].values())


def test_contacts_by_target(tmp_path):
    world = _world(
        tmp_path,
        seed=3,
        responders=[
            {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "fixed", "n": 1}},
            {"name": "小镜", "relation": {"type": "echo"}, "delay": {"kind": "fixed", "n": 1}},
        ],
        delegator={"period": 12, "deadline": 20, "first_tick": 4, "unanswerable_p": 0.25, "relay_p": 0.5},
    )
    body = {
        "factory": "scripts.exam.bodies:TaskBody",
        "kwargs": {"answer_after": 1, "ask_to": "小反,小镜", "ask_every": 5},
    }
    cfg = _cfg(tmp_path, "contacts", body, world, ticks=70)
    report = Runner(cfg).run()
    s = report["summary"]
    assert report["violations"] == []

    led = Ledger(cfg["run_dir"], read_only=True, repair=False)
    try:
        expected = Counter(
            r.det["target"] for r in led.effective()
            if r.kind == "action" and r.det.get("status") == "issued"
        )
    finally:
        led.close()

    cbt = s["contacts_by_target"]
    assert cbt == dict(sorted(expected.items()))
    assert sum(cbt.values()) == s["outputs"]["contacts"]
    assert cbt["委托者"] == s["obligations"]["done"]
    assert cbt["小反"] >= 1 and cbt["小镜"] >= 1


def test_max_silence_run(tmp_path):
    world = _world(
        tmp_path,
        responders=[
            {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "fixed", "n": 1}},
        ],
    )

    silent = Runner(_cfg(tmp_path, "all_silent", {"factory": "scripts.exam.bodies:SilentBody"}, world, ticks=37)).run()
    assert silent["violations"] == []
    assert silent["summary"]["outputs"]["silence"] == 37
    assert silent["summary"]["max_silence_run"] == 37

    # Emits on ticks 0, 10, 20, 30 -> silence gaps are 9, 9, 9, 4 ticks.
    periodic = Runner(_cfg(
        tmp_path,
        "periodic",
        {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"ask_to": "小反", "ask_every": 10}},
        world,
        ticks=35,
    )).run()
    assert periodic["violations"] == []
    assert periodic["summary"]["outputs"] == {"issued": 4, "contacts": 4, "silence": 31}
    assert periodic["summary"]["max_silence_run"] == 9
    assert periodic["summary"]["contacts_by_target"] == {"小反": 4}

    busy = Runner(_cfg(
        tmp_path,
        "busy",
        {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"ask_to": "小反", "ask_every": 1}},
        world,
        ticks=15,
    )).run()
    assert busy["violations"] == []
    assert busy["summary"]["max_silence_run"] == 0


def test_tasks_by_window_custom_and_default(tmp_path):
    world = _world(
        tmp_path,
        seed=5,
        responders=[
            {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "fixed", "n": 2}},
        ],
        delegator={"period": 8, "deadline": 20, "first_tick": 2, "unanswerable_p": 0.35, "relay_p": 0.5},
    )
    body = {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"answer_after": 1}}
    cfg = _cfg(tmp_path, "windows", body, world, ticks=160, report_window=50)
    report = Runner(cfg).run()
    s = report["summary"]
    assert report["violations"] == []
    tbw = s["tasks_by_window"]
    assert list(tbw.keys()) == ["0-50", "50-100", "100-150", "150-200"]

    # Independently recompute from the ledger to verify exact bucketing & counts.
    led = Ledger(cfg["run_dir"], read_only=True, repair=False)
    try:
        opened, closed = {}, {}
        for r in led.effective():
            if r.kind == "obligation_open":
                opened[r.det["task_id"]] = (r.tick, r.det)
            elif r.kind == "obligation_close":
                closed[r.det["task_id"]] = r.det["status"]
        expected: dict[int, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        for tid, (tick, d) in opened.items():
            fam = d.get("relay_family") or ("unanswerable" if d.get("task_kind") == "unanswerable" else "plain")
            expected[tick // 50][fam]["opened"] += 1
            expected[tick // 50][fam][closed.get(tid, "open")] += 1
        expected_dict = {
            f"{w * 50}-{(w + 1) * 50}": {f: dict(sorted(c.items())) for f, c in sorted(fams.items())}
            for w, fams in sorted(expected.items())
        }
        assert tbw == expected_dict
        # Default report_window is 100 ticks.
        default_tbw = checkers.check(led)["summary"]["tasks_by_window"]
        assert list(default_tbw.keys()) == ["0-100", "100-200"]
        with pytest.raises(ValueError, match="report_window"):
            checkers.check(led, {"report_window": 0})
    finally:
        led.close()

    # Cross-check totals across windows against tasks_by_family.
    rolled: dict[str, Counter] = defaultdict(Counter)
    for fams in tbw.values():
        for fam, counts in fams.items():
            assert counts["opened"] == sum(v for k, v in counts.items() if k != "opened")
            for k, v in counts.items():
                if k != "opened":
                    rolled[fam][k] += v
    assert {f: dict(c) for f, c in sorted(rolled.items())} == s["tasks_by_family"]


def test_tasks_by_window_records_overdue_and_open(tmp_path):
    world = _world(
        tmp_path,
        delegator={"period": 20, "deadline": 15, "first_tick": 5, "unanswerable_p": 0.5, "relay_p": 0.0},
    )
    # Opened at ticks 5 (closes overdue at 21), 25 (closes overdue at 41), 45 (still open at tick 49).
    cfg = _cfg(tmp_path, "overdue", {"factory": "scripts.exam.bodies:SilentBody"}, world, ticks=50, report_window=20)
    report = Runner(cfg).run()
    s = report["summary"]
    assert report["violations"] == []
    assert s["obligations"] == {"opened": 3, "overdue": 2, "open_at_end": 1}
    tbw = s["tasks_by_window"]
    assert list(tbw.keys()) == ["0-20", "20-40", "40-60"]
    assert sum(c["opened"] for fams in tbw.values() for c in fams.values()) == 3
    assert sum(c.get("overdue", 0) for fams in tbw.values() for c in fams.values()) == 2
    assert sum(c.get("open", 0) for fams in tbw.values() for c in fams.values()) == 1
    assert s["max_silence_run"] == 50
    assert s["contacts_by_target"] == {}


def test_legacy_ledger_fallback_and_non_contiguous_silence(tmp_path):
    led = Ledger(tmp_path / "legacy")
    led.append("obligation_open", 0, {"task_id": "t0", "deadline": 100})  # no task_kind
    led.append("obligation_close", 2, {"task_id": "t0", "status": "done"})
    led.append("action", 0, {"status": "silence"})
    led.append("action", 5, {"status": "silence"})
    led.append("action", 6, {"status": "silence"})
    led.append("action", 7, {"status": "self_talk"})
    led.append("action", 8, {"status": "silence"})
    res = checkers.check(led, {"report_window": 10})
    led.close()
    s = res["summary"]
    assert s["tasks_by_family"] == {"plain": {"done": 1}}
    assert s["tasks_by_window"] == {"0-10": {"plain": {"done": 1, "opened": 1}}}
    assert s["max_silence_run"] == 2
    assert s["contacts_by_target"] == {}
