"""Tests for scripts.exam.fork: byte-exact prefix, parity, overrides, and isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.exam.families import file_sha256
from scripts.exam.fork import fork_run, main as fork_main
from scripts.exam.ledger import Ledger
from scripts.exam.runner import Runner

PUBLIC_FAMILIES = Path(__file__).resolve().parents[1] / "scripts" / "exam" / "public_families.json"
S0_MODULE = "experiments.20261221-seed-arms.s0"
BOOK = ("从前，有一个小女孩，名叫莉莉。【旁白】有一天，莉莉和妈妈去公园玩。" * 80).encode("utf-8")


def _book(tmp_path: Path) -> str:
    p = tmp_path / "book.txt"
    p.write_bytes(BOOK)
    return str(p)


def _dir_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            hashes[p.relative_to(root).as_posix()] = h.hexdigest()
    return hashes


def _action_trace(run_dir: Path) -> list[tuple[int, dict, float | None]]:
    led = Ledger(run_dir, read_only=True, repair=False)
    try:
        return [
            (r.tick, r.det, r.meas.get("nll_bits"))
            for r in led.effective()
            if r.kind == "action"
        ]
    finally:
        led.close()


def _semantic_digest(run_dir: Path) -> str:
    led = Ledger(run_dir, read_only=True, repair=False)
    try:
        return led.semantic_digest()
    finally:
        led.close()


def _assert_byte_prefix(parent_dir: Path, fork_dir: Path, meta: dict) -> None:
    parent_raw = (parent_dir / "ledger.jsonl").read_bytes()
    fork_raw = (fork_dir / "ledger.jsonl").read_bytes()
    n = meta["ledger_prefix_bytes"]
    assert n > 0
    assert parent_raw[:n] == fork_raw[:n]
    assert hashlib.sha256(fork_raw[:n]).hexdigest() == meta["ledger_prefix_sha256"]


def _two_stage_task_cfg(tmp_path: Path, name: str) -> dict:
    return {
        "run_dir": str(tmp_path / name),
        "ticks": 240,
        "tick_bytes": 256,
        "checkpoint_every": 120,
        "restore": {"auto": ["after_issue", "after_confirm", "after_receipt"]},
        "consistency": {"at": [30], "k": 5},
        "world": {
            "seed": 17,
            "book": {"paths": [_book(tmp_path)]},
            "families": [{"prefix": "P", "path": str(PUBLIC_FAMILIES), "sha256": file_sha256(PUBLIC_FAMILIES)}],
            "responders": [],
            "delegator": {"period": 10, "deadline": 30, "first_tick": 4, "unanswerable_p": 0.0, "relay_p": 0.8},
            "bystander": {"period": 15},
            "schedule": [
                {"tick": 0, "op": "stage", "index": 1, "name": "考1",
                 "relation": {"family": "P:P01"}, "delay": {"kind": "fixed", "n": 2}},
                {"tick": 120, "op": "stage", "index": 2, "name": "考2",
                 "relation": {"family": "P:P02"}, "delay": {"kind": "fixed", "n": 2}},
            ],
        },
        "body": {
            "factory": "scripts.exam.bodies:TaskBody",
            "kwargs": {"check_readback": True, "answer_after": 1, "ask_to": "考1", "ask_every": 12},
        },
    }


def _s0_cfg(tmp_path: Path, name: str, factory: str, *, ticks: int, ckpt_every: int, kwargs: dict) -> dict:
    return {
        "run_dir": str(tmp_path / name),
        "ticks": ticks,
        "tick_bytes": 256,
        "deterministic": True,
        "checkpoint_every": ckpt_every,
        "world": {
            "seed": 11,
            "book": {"paths": [_book(tmp_path)]},
            "families": [{"prefix": "P", "path": str(PUBLIC_FAMILIES), "sha256": file_sha256(PUBLIC_FAMILIES)}],
            "responders": [{"name": "甲", "relation": {"family": "P:P02"}, "delay": {"kind": "fixed", "n": 2}}],
            "delegator": {"period": 6, "deadline": 20, "first_tick": 2, "relay_p": 0.7, "unanswerable_p": 0.1},
            "bystander": {"period": 9},
        },
        "body": {"factory": f"{S0_MODULE}:{factory}", "kwargs": dict(kwargs)},
    }


def test_task_body_bit_for_bit_parity(tmp_path: Path) -> None:
    cfg = _two_stage_task_cfg(tmp_path, "parent")
    parent_dir = Path(cfg["run_dir"])
    parent_report = Runner(cfg).run()
    assert parent_report["violations"] == [], parent_report["violations"]

    before_hashes = _dir_hashes(parent_dir)

    fork_dir = tmp_path / "fork_exact"
    res = fork_run(parent_dir, fork_dir, after_stage=1, ticks=240)
    fork_report = res["report"]
    meta = json.loads((fork_dir / "fork.json").read_text(encoding="utf-8"))

    assert fork_report["violations"] == [], fork_report["violations"]
    assert meta["parent_run_dir"] == str(parent_dir.resolve())
    assert meta["fork_tick"] == 119
    assert meta["after_stage"] == 1
    assert meta["body_overrides"] == {}
    assert meta["body_factory_override"] is None
    assert meta["target_ticks"] == 240
    assert meta["parent_checkpoint_hash"]

    assert _semantic_digest(fork_dir) == _semantic_digest(parent_dir)
    assert fork_report["summary"]["semantic_digest"] == parent_report["summary"]["semantic_digest"]
    assert _action_trace(fork_dir) == _action_trace(parent_dir)
    _assert_byte_prefix(parent_dir, fork_dir, meta)
    assert _dir_hashes(parent_dir) == before_hashes


def test_task_body_override_and_in_progress_parent(tmp_path: Path) -> None:
    cfg = _two_stage_task_cfg(tmp_path, "parent_live")
    parent_dir = Path(cfg["run_dir"])
    parent_report = Runner(cfg).run()
    assert parent_report["violations"] == [], parent_report["violations"]
    before_hashes = _dir_hashes(parent_dir)

    # Fork with body_kwargs override from the same stage boundary.
    fork_dir = tmp_path / "fork_override"
    res = fork_run(
        parent_dir,
        fork_dir,
        after_stage=1,
        ticks=240,
        body_kwargs={"answer_after": 4},
    )
    fork_report = res["report"]
    meta = json.loads((fork_dir / "fork.json").read_text(encoding="utf-8"))

    assert fork_report["violations"] == [], fork_report["violations"]
    assert meta["fork_tick"] == 119
    assert meta["body_overrides"] == {"answer_after": 4}
    _assert_byte_prefix(parent_dir, fork_dir, meta)

    parent_actions = _action_trace(parent_dir)
    fork_actions = _action_trace(fork_dir)
    assert [a for a in fork_actions if a[0] <= 119] == [a for a in parent_actions if a[0] <= 119]
    assert [a for a in fork_actions if a[0] > 119] != [a for a in parent_actions if a[0] > 119]
    assert _dir_hashes(parent_dir) == before_hashes

    # In-progress parent (crashed after checkpoint 119, no run_end).
    live_cfg = _two_stage_task_cfg(tmp_path, "parent_in_progress")
    live_dir = Path(live_cfg["run_dir"])
    runner = Runner(live_cfg)
    orig_events = runner.world.events

    def crash_at_130(t: int):
        if t == 130:
            raise KeyboardInterrupt
        return orig_events(t)

    runner.world.events = crash_at_130
    with pytest.raises(KeyboardInterrupt):
        runner.run()

    live_before = _dir_hashes(live_dir)
    live_fork = tmp_path / "fork_from_in_progress"
    live_res = fork_run(live_dir, live_fork, after_stage=1, ticks=240)
    assert live_res["report"]["violations"] == [], live_res["report"]["violations"]
    live_meta = json.loads((live_fork / "fork.json").read_text(encoding="utf-8"))
    assert live_meta["fork_tick"] == 119
    _assert_byte_prefix(live_dir, live_fork, live_meta)
    assert _dir_hashes(live_dir) == live_before


def test_s0ce_bit_for_bit_parity(tmp_path: Path) -> None:
    cfg = _s0_cfg(
        tmp_path,
        "s0ce_parent",
        "S0CE",
        ticks=80,
        ckpt_every=40,
        kwargs={"device": "cpu", "d": 32, "layers": 1, "heads": 2, "ctx": 128, "replay": 2},
    )
    parent_dir = Path(cfg["run_dir"])
    parent_report = Runner(cfg).run()
    assert parent_report["violations"] == [], parent_report["violations"]
    before_hashes = _dir_hashes(parent_dir)

    fork_dir = tmp_path / "s0ce_fork"
    res = fork_run(parent_dir, fork_dir, at_tick=39, ticks=80)
    fork_report = res["report"]
    meta = json.loads((fork_dir / "fork.json").read_text(encoding="utf-8"))

    assert fork_report["violations"] == [], fork_report["violations"]
    assert meta["fork_tick"] == 39
    assert meta["body_overrides"] == {}
    assert fork_report["summary"]["semantic_digest"] == parent_report["summary"]["semantic_digest"]
    parent_trace = _action_trace(parent_dir)
    fork_trace = _action_trace(fork_dir)
    assert len(fork_trace) == 80
    assert fork_trace == parent_trace
    assert all(nll is not None for _, _, nll in fork_trace)
    _assert_byte_prefix(parent_dir, fork_dir, meta)
    assert _dir_hashes(parent_dir) == before_hashes


def test_fork_cli_and_validation(tmp_path: Path) -> None:
    cfg = _two_stage_task_cfg(tmp_path, "cli_parent")
    cfg["ticks"] = 130
    parent_dir = Path(cfg["run_dir"])
    Runner(cfg).run()
    before_hashes = _dir_hashes(parent_dir)

    # Validation errors.
    with pytest.raises(ValueError, match="mutually exclusive"):
        fork_run(parent_dir, tmp_path / "bad_both", after_stage=1, at_tick=119, run=False)
    with pytest.raises(ValueError, match="overlap"):
        fork_run(parent_dir, parent_dir / "nested", at_tick=119, run=False)
    with pytest.raises(ValueError, match="no checkpoint"):
        fork_run(parent_dir, tmp_path / "bad_tick", at_tick=17, run=False)

    # CLI --prepare-only with --override.
    prep_dir = tmp_path / "cli_prep"
    rc = fork_main([
        str(parent_dir),
        str(prep_dir),
        "--at-tick", "119",
        "--ticks", "180",
        "--override", "answer_after=5",
        "--prepare-only",
    ])
    assert rc == 0
    meta = json.loads((prep_dir / "fork.json").read_text(encoding="utf-8"))
    assert meta["body_overrides"] == {"answer_after": 5}
    assert meta["target_ticks"] == 180
    assert not (prep_dir / "report.json").exists()
    _assert_byte_prefix(parent_dir, prep_dir, meta)

    with pytest.raises(FileExistsError):
        fork_run(parent_dir, prep_dir, at_tick=119, run=False)
    assert _dir_hashes(parent_dir) == before_hashes


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(),
    reason="CUDA required",
)
def test_s0_gpu_bit_for_bit_parity_and_override(tmp_path: Path) -> None:
    cfg = _s0_cfg(
        tmp_path,
        "s0_gpu_parent",
        "S0",
        ticks=160,
        ckpt_every=80,
        kwargs={"device": "cuda"},
    )
    parent_dir = Path(cfg["run_dir"])
    parent_report = Runner(cfg).run()
    assert parent_report["violations"] == [], parent_report["violations"]
    before_hashes = _dir_hashes(parent_dir)

    # 1. Exact parity fork with no overrides.
    fork_exact = tmp_path / "s0_gpu_fork_exact"
    exact_res = fork_run(parent_dir, fork_exact, at_tick=79, ticks=160)
    exact_report = exact_res["report"]
    exact_meta = json.loads((fork_exact / "fork.json").read_text(encoding="utf-8"))

    assert exact_report["violations"] == [], exact_report["violations"]
    assert exact_meta["fork_tick"] == 79
    assert exact_meta["body_overrides"] == {}
    assert exact_report["summary"]["semantic_digest"] == parent_report["summary"]["semantic_digest"]
    parent_trace = _action_trace(parent_dir)
    fork_trace = _action_trace(fork_exact)
    assert len(fork_trace) == 160
    assert fork_trace == parent_trace
    assert all(nll is not None for _, _, nll in fork_trace)
    _assert_byte_prefix(parent_dir, fork_exact, exact_meta)

    # 2. Fork with body override (e.g. ask_cost=0.99).
    fork_ovr = tmp_path / "s0_gpu_fork_override"
    ovr_res = fork_run(parent_dir, fork_ovr, at_tick=79, ticks=160, body_kwargs={"ask_cost": 0.99})
    ovr_report = ovr_res["report"]
    ovr_meta = json.loads((fork_ovr / "fork.json").read_text(encoding="utf-8"))

    assert ovr_report["violations"] == [], ovr_report["violations"]
    assert ovr_meta["fork_tick"] == 79
    assert ovr_meta["body_overrides"] == {"ask_cost": 0.99}
    _assert_byte_prefix(parent_dir, fork_ovr, ovr_meta)
    assert _dir_hashes(parent_dir) == before_hashes
