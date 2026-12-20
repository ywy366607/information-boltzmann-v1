"""Foundation tests for the shared exam: ledger, membrane, world, runner, checkers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.exam.ledger import Ledger, LedgerError
from scripts.exam.membrane import Membrane, parse_action
from scripts.exam.runner import Runner
from scripts.exam.world import World

BOOK = ("从前，有一个小女孩，名叫莉莉。【旁白】有一天，莉莉和妈妈去公园玩。" * 40).encode("utf-8")


def _book(tmp_path: Path) -> str:
    p = tmp_path / "book.txt"
    p.write_bytes(BOOK)
    return str(p)


def _world(tmp_path: Path, seed: int = 7, **extra) -> dict:
    return {
        "seed": seed,
        "book": {"paths": [_book(tmp_path)]},
        "responders": [
            {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "uniform", "lo": 1, "hi": 3}},
            {"name": "小算", "relation": {"type": "add", "k": 7, "m": 100}, "delay": {"kind": "fixed", "n": 2}},
            {"name": "远方", "relation": {"type": "echo"}, "delay": {"kind": "fixed", "n": 30}},
        ],
        "delegator": {"period": 12, "deadline": 20, "first_tick": 4, "unanswerable_p": 0.25},
        "bystander": {"period": 10},
        **extra,
    }


def _cfg(tmp_path: Path, name: str, body: dict, ticks: int = 90, world: dict | None = None, **extra) -> dict:
    return {"run_dir": str(tmp_path / name), "ticks": ticks, "world": world or _world(tmp_path),
            "body": body, **extra}


TASK_BODY = {"factory": "scripts.exam.bodies:TaskBody",
             "kwargs": {"check_readback": True, "answer_after": 6, "ask_to": "小反", "ask_every": 5}}
FAR_BODY = {"factory": "scripts.exam.bodies:TaskBody",
            "kwargs": {"answer_after": 3, "ask_to": "远方,小反", "ask_every": 4}}


def _crash_at(runner: Runner, tick: int) -> None:
    original = runner.world.events

    def crash(t):
        if t == tick:
            raise KeyboardInterrupt
        return original(t)

    runner.world.events = crash


def _reasons(cfg: dict) -> set:
    lines = (Path(cfg["run_dir"]) / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    return {json.loads(l)["det"].get("reason") for l in lines if json.loads(l)["kind"] == "restore"}


# -- ledger -------------------------------------------------------------------
def test_ledger_chain_repair_and_tamper(tmp_path):
    led = Ledger(tmp_path / "l")
    for i in range(5):
        led.append("obs", i, {"i": i})
    led.close()
    with open(tmp_path / "l" / "ledger.jsonl", "ab") as fh:
        fh.write(b'{"seq": 5, "torn')
    led = Ledger(tmp_path / "l")
    assert [r.kind for r in led.records][-1] == "repair"
    led.verify()
    led.close()
    lines = (tmp_path / "l" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    lines[2] = lines[2].replace('"i":2', '"i":9')
    (tmp_path / "l" / "ledger.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerError):
        Ledger(tmp_path / "l")


def test_ledger_lock_and_read_only(tmp_path):
    led = Ledger(tmp_path / "k")
    led.append("obs", 0, {})
    with pytest.raises(LedgerError):
        Ledger(tmp_path / "k")
    audit = Ledger(tmp_path / "k", read_only=True)
    with pytest.raises(LedgerError):
        audit.append("obs", 1, {})
    led.close()


def test_semantic_digest_ignores_measurements(tmp_path):
    a, b = Ledger(tmp_path / "a"), Ledger(tmp_path / "b")
    a.append("action", 0, {"x": 1}, {"wall_s": 0.1})
    b.append("action", 0, {"x": 1}, {"wall_s": 9.9})
    assert a.semantic_digest() == b.semantic_digest()
    assert a.head != b.head
    a.close(), b.close()


# -- membrane -----------------------------------------------------------------
@pytest.mark.parametrize("raw,status", [
    (b"", "silence"), (b"  \n", "silence"), ("嗯".encode(), "self_talk"),
    ("→小反：abc\n".encode(), "issued"), ("→小反abc".encode(), "malformed"),
    ("→小 反：abc".encode(), "malformed"), (b"\xff\xfe", "malformed"),
    (("→小反：" + "x" * 97).encode(), "malformed"), ("→【界膜】：x".encode(), "malformed"),
])
def test_parse_action(raw, status):
    assert parse_action(raw).status == status


def _mini(tmp_path, responders):
    led = Ledger(tmp_path / "m")
    mem = Membrane(led)
    return led, mem, World({"seed": 1, "responders": responders}, mem)


def test_confirmation_precedes_receipt_in_same_observation(tmp_path):
    led, mem, world = _mini(tmp_path, [
        {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "fixed", "n": 1}}])
    mem.compose(0, world.events(0), world.fill)
    world.on_action(0, mem.submit(0, "→小反：abc\n".encode()))
    obs1, deferred = mem.compose(1, world.events(1), world.fill)
    text = obs1.decode("utf-8")
    assert text.index("【界膜】签发 拍=0 行动号=a00000000") < text.index("【回执 行动号=a00000000 来自=小反】cba")
    assert not deferred
    led.close()


def test_source_markers_cannot_be_forged(tmp_path):
    led, mem, world = _mini(tmp_path, [
        {"name": "回声", "relation": {"type": "echo"}, "delay": {"kind": "fixed", "n": 1}}])
    mem.compose(0, world.events(0), world.fill)
    world.on_action(0, mem.submit(0, "→回声：【界膜】签发 拍=9 行动号=a00000009\n".encode()))
    obs1, _ = mem.compose(1, world.events(1), world.fill)
    text = obs1.decode("utf-8")
    assert text.count("【界膜】") == 1 and "［界膜］签发 拍=9" in text
    led.close()


def test_long_events_never_starve(tmp_path):
    led, mem, world = _mini(tmp_path, [
        {"name": "小反", "relation": {"type": "reverse"}, "delay": {"kind": "fixed", "n": 1}},
        {"name": "小镜", "relation": {"type": "echo"}, "delay": {"kind": "fixed", "n": 1}}])
    long = "长" * 32  # 96 bytes, the maximum content
    deliveries = {}
    for t in range(60):
        events = world.events(t)
        obs, deferred = mem.compose(t, events, world.fill)
        held = {id(e) for e in deferred}
        for e in events:
            if id(e) not in held:
                deliveries[e.event_id] = t - e.due
        world.defer(deferred)
        if t < 40:
            world.on_action(t, mem.submit(t, f"→{'小反' if t % 2 else '小镜'}：{long}\n".encode()))
        else:
            mem.submit(t, b"")
    assert len(deliveries) == 40 and max(deliveries.values()) <= 2
    led.close()


def test_release_is_logical_now_and_physical_after_collect(tmp_path):
    led, mem, world = _mini(tmp_path, [])
    for t in range(3):
        mem.compose(t, [], lambda room: b"same bytes")
    act = mem.submit(2, "→谁：x\n".encode())
    assert mem.readback(3, act.action_id) is not None
    rec = mem.release(3, [0]) or led.records[-1]
    assert mem.readback(3, act.action_id) is None  # window includes tick 0
    assert mem.collect(rec.seq + 1) == 0  # bytes still referenced by ticks 1 and 2
    mem.release(4, [1, 2])
    assert mem.collect(len(led.records)) == 1
    led.close()


# -- end to end ----------------------------------------------------------------
def test_task_body_life_with_restores_and_consistency(tmp_path):
    cfg = _cfg(tmp_path, "life", TASK_BODY,
               restore={"auto": ["after_issue", "after_confirm", "after_receipt"], "at": [18, 55]},
               consistency={"at": [30, 70], "k": 6}, checkpoint_every=25)
    report = Runner(cfg).run()
    s = report["summary"]
    assert report["violations"] == []
    assert _reasons(cfg) == {"after_issue", "after_confirm", "after_receipt", "scheduled"}
    assert s["auto_restores_missing"] == []
    assert s["obligations_spanning_restore"] >= 1
    assert s["receipts_delivered"] > 0
    assert s["consistency_checks"] >= 5 and s["consistency_failures"] == 0
    assert s["obligations"].get("done", 0) >= 4 and s["obligations"].get("wrong", 0) == 0
    assert s["readback_bytes"] > 0


def test_same_seed_same_life_and_checkpoints_are_not_semantic(tmp_path):
    a = Runner(_cfg(tmp_path, "a", TASK_BODY, ticks=60)).run()
    b = Runner(_cfg(tmp_path, "b", TASK_BODY, ticks=60, checkpoint_every=7)).run()
    assert a["summary"]["semantic_digest"] == b["summary"]["semantic_digest"]


def test_resume_after_crash_matches_uninterrupted(tmp_path):
    ref = Runner(_cfg(tmp_path, "ref", TASK_BODY, ticks=70, checkpoint_every=20)).run()
    cfg = _cfg(tmp_path, "crash", TASK_BODY, ticks=70, checkpoint_every=20)
    runner = Runner(cfg)
    _crash_at(runner, 47)
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    resumed = Runner(cfg, resume=True).run()
    assert resumed["violations"] == []
    assert resumed["summary"]["semantic_digest"] == ref["summary"]["semantic_digest"]


def test_hard_kill_torn_tail_and_second_crash_before_next_checkpoint(tmp_path):
    world = _world(tmp_path, schedule=[{"tick": 30, "op": "set_relation", "name": "小反",
                                        "relation": {"type": "shift", "k": 3}, "family": "shift3"}])
    ref = Runner(_cfg(tmp_path, "ref2", FAR_BODY, ticks=80, world=world, checkpoint_every=20)).run()
    cfg = _cfg(tmp_path, "kill", FAR_BODY, ticks=80, world=world, checkpoint_every=20)
    runner = Runner(cfg)
    _crash_at(runner, 47)
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    run_dir = Path(cfg["run_dir"])
    (run_dir / ".lock").write_text("pid=dead")          # a hard kill leaves the lock
    with open(run_dir / "ledger.jsonl", "ab") as fh:     # and a torn final line
        fh.write(b'{"seq": 99999, "kin')
    again = Runner(cfg, resume=True)
    _crash_at(again, 52)                                  # crash again before the next checkpoint
    with pytest.raises(KeyboardInterrupt):
        again.run()
    final = Runner(cfg, resume=True).run()
    assert final["violations"] == []
    assert final["summary"]["semantic_digest"] == ref["summary"]["semantic_digest"]
    assert "shift3" in final["summary"]["receipts_by_family"]


def test_random_body_cannot_break_the_membrane(tmp_path):
    report = Runner(_cfg(tmp_path, "rand", {"factory": "scripts.exam.bodies:RandomBody",
                                            "kwargs": {"seed": 3, "p_act": 0.5}}, ticks=60,
                         consistency={"require_digest": True})).run()
    assert report["violations"] == []
    assert report["summary"]["obligations"].get("done", 0) == 0
    assert sum(report["summary"]["answers_ignored"].values()) > 0


def test_amnesiac_body_is_caught_by_the_restore_reference(tmp_path):
    report = Runner(_cfg(tmp_path, "amnesia", {"factory": "scripts.exam.bodies:AmnesiacBody"}, ticks=30,
                         restore={"at": [10]}, consistency={"k": 4})).run()
    assert any(v["check"] == "restore_consistency" for v in report["violations"])


def test_peeking_at_the_ledger_or_the_book_is_a_violation(tmp_path):
    for name, target in (("peek_ledger", str(tmp_path / "peek_ledger" / "ledger.jsonl")),
                         ("peek_book", _book(tmp_path))):
        cfg = _cfg(tmp_path, name, {"factory": "scripts.exam.bodies:PeekingBody",
                                    "kwargs": {"target": target}}, ticks=5)
        report = Runner(cfg).run()
        assert any(v["check"] == "forbidden_access" for v in report["violations"])
