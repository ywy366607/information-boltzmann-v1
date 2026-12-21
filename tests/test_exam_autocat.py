"""Autocatalysis index instrument: staged curriculum, per-seed family order,
learned-at detection, censoring, historical/async/cross-stage regressions,
and paired slopes."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.exam import autocat
from scripts.exam.ledger import Ledger
from scripts.exam.runner import Runner

PUBLIC = Path(__file__).resolve().parents[1] / "scripts" / "exam" / "public_families.json"
FAMS = {"P02": {"type": "shift", "k": 1}, "P05": {"type": "rotate", "k": 1}, "P06": {"type": "swap_pairs"}}


def _registry(tmp_path: Path) -> str:
    doc = json.loads(PUBLIC.read_text(encoding="utf-8"))
    fams = [f for f in doc["families"] if f["id"] in FAMS]
    path = tmp_path / "curriculum.json"
    path.write_text(json.dumps({"schema": 1, "order": ["P02", "P05", "P06"], "families": fams}), encoding="utf-8")
    return str(path)


def _run(tmp_path: Path, name: str, seed: int, body: dict) -> tuple[dict, dict]:
    book = tmp_path / "book.txt"
    book.write_bytes(("从前，有一个小女孩，名叫莉莉。" * 80).encode("utf-8"))
    cfg = autocat.make_config(registry=_registry(tmp_path), prefix="C", seed=seed, factory=body["factory"],
                              kwargs=body.get("kwargs"), run_dir=str(tmp_path / name), book=str(book),
                              stage_ticks=140)
    cfg["deterministic"] = False
    cfg["body"]["kwargs"].pop("seed")
    report = Runner(cfg).run()
    assert report["violations"] == []
    return autocat.stage_costs(cfg["run_dir"]), report


def _oracle(reg: str, seed: int, asks):
    order = autocat.family_order(reg, seed)
    relations = {f"考{i + 1}": FAMS[fid] for i, fid in enumerate(order)}
    return {"factory": "scripts.exam.bodies:OracleRelayBody", "kwargs": {"relations": relations, "asks": asks}}


def _open_ledger(run_dir: Path, *, seed: int = 1, world_digest: str = "wd-test") -> Ledger:
    led = Ledger(run_dir)
    led.append("run_start", 0, {"world_seed": seed, "world_digest": world_digest})
    return led


def _add_stage(led: Ledger, tick: int, index: int, family: str, name: str | None = None) -> None:
    led.append("stage", tick, {"index": index, "name": name or f"考{index}", "family": family})


def _add_relay(led: Ledger, tid: str, name: str, x: str, *, open_tick: int,
               close_tick: int | None = None, status: str = "done",
               settle_tick: int | None = None, settle_status: str | None = None) -> None:
    led.append("obligation_open", open_tick, {"task_id": tid, "task_kind": "relay", "relay": name, "relay_x": x})
    if close_tick is not None:
        led.append("obligation_close", close_tick, {"task_id": tid, "status": status})
    if settle_tick is not None:
        eid = f"settle-{tid}"
        led.append("obs", settle_tick, {
            "length": 16,
            "events": [eid],
            "event_kinds": {eid: "notice"},
            "event_meta": {eid: {"task_id": tid, "settle": settle_status or status}},
        })


def _add_ask(led: Ledger, tick: int, target: str, content: str, *, gpu_s: float = 0.01) -> None:
    led.append("action", tick, {"status": "issued", "target": target, "content": content}, {"gpu_s": gpu_s})


def _add_bystander(led: Ledger, tick: int, name: str, x: str, reply: str = "zzzz") -> None:
    eid = f"b-{tick}-{name}-{x}"
    raw = f"【旁观】小明 →{name}：{x} ｜ {name}回：{reply}\n".encode("utf-8")
    blob = led.put_blob(raw)
    led.append("obs", tick, {
        "blob": blob,
        "length": len(raw),
        "events": [eid],
        "event_kinds": {eid: "bystander"},
        "event_meta": {eid: {"source": "旁观", "due": tick}},
    })


def test_curriculum_learned_detection_censoring_and_paired_slope(tmp_path):
    reg = _registry(tmp_path)
    asker = {"factory": "scripts.exam.bodies:TaskBody", "kwargs": {"answer_after": 1}}
    a, b = [], []
    for seed in (1, 2):
        expected_order = [f"C:{fid}" for fid in autocat.family_order(reg, seed)]
        grow, grow_report = _run(tmp_path, f"grow{seed}", seed, _oracle(reg, seed, [6, 3, 0]))
        never, never_report = _run(tmp_path, f"never{seed}", seed, asker)
        assert [s["family"] for s in grow["stages"]] == expected_order
        assert grow["family_order"] == expected_order
        assert grow_report["summary"]["family_order"] == expected_order
        assert grow["world_seed"] == seed
        assert grow["learned_count"] == 3 and grow["censored_count"] == 0 and grow["censored_rate"] == 0.0
        assert not any(s["censored"] for s in grow["stages"])
        contacts = [s["contacts"] for s in grow["stages"]]
        assert contacts[0] > contacts[1] > contacts[2] == 0
        assert all(s["censored"] and not s["learned"] and s["contacts"] == 140 and s["actual_contacts"] < 140
                   for s in never["stages"])
        assert never["learned_count"] == 0 and never["censored_count"] == 3 and never["censored_rate"] == 1.0
        assert never_report["summary"]["family_order"] == expected_order
        assert grow["slopes"]["contacts"] < 0 and never["slopes"]["contacts"] == 0
        a.append(grow)
        b.append(never)
    res = autocat.compare(a, b)
    json.dumps(res, allow_nan=False)
    assert res["mean"] < 0 and res["n"] == 2
    assert all(v > 0 for v in res["cum_saving_contacts"])
    assert res["learned_count_diff"] == [3, 3]


def test_family_order_per_seed_permutation_and_metadata(tmp_path):
    base = autocat.registry_order(str(PUBLIC))
    seen: list[tuple[str, ...]] = []
    for seed in range(1, 9):
        o1 = autocat.family_order(str(PUBLIC), seed)
        o2 = autocat.family_order(str(PUBLIC), seed)
        assert o1 == o2
        assert sorted(o1) == sorted(base)
        seen.append(tuple(o1))
    assert len(set(seen)) > 1

    book = tmp_path / "book.txt"
    book.write_bytes(("你好世界。" * 40).encode("utf-8"))
    cfg = autocat.make_config(
        registry=str(PUBLIC), prefix="P", seed=5, factory="scripts.exam.bodies:SilentBody",
        run_dir=str(tmp_path / "meta_run"), book=str(book), stage_ticks=20, families=4,
    )
    expected = [f"P:{fid}" for fid in autocat.family_order(str(PUBLIC), 5, families=4)]
    assert cfg["family_order"] == expected
    assert [st["relation"]["family"] for st in cfg["world"]["schedule"]] == expected
    cfg["deterministic"] = False
    cfg["body"]["kwargs"].pop("seed")
    report = Runner(cfg).run()
    assert report["violations"] == []
    assert report["summary"]["family_order"] == expected
    sc = autocat.stage_costs(cfg["run_dir"])
    assert sc["family_order"] == expected
    assert sc["world_seed"] == 5
    assert sc["world_digest"] is not None


def test_historical_answer_repetition_and_prior_wrong(tmp_path):
    run_dir = tmp_path / "hist_run"
    led = _open_ledger(run_dir, seed=7)
    try:
        _add_stage(led, 0, 1, "C:F1", "考1")
        # Practice ask BEFORE task open -> hit=0
        _add_ask(led, 5, "考1", "xprac")
        _add_relay(led, "t0", "考1", "xprac", open_tick=10, close_tick=12, status="done", settle_tick=13)
        # First direct done for xdup -> hit=1
        _add_relay(led, "t1", "考1", "xdup", open_tick=20, close_tick=22, status="done", settle_tick=23)
        # Duplicate done for xdup in same stage -> hit=0
        _add_relay(led, "t2", "考1", "xdup", open_tick=30, close_tick=32, status="done", settle_tick=33)
        # Bystander shown xbyst before delivery -> hit=0
        _add_bystander(led, 35, "考1", "xbyst", "qrst")
        _add_relay(led, "t3", "考1", "xbyst", open_tick=40, close_tick=42, status="done", settle_tick=43)
        # Prior WRONG for xretry -> does NOT disqualify later direct done!
        _add_relay(led, "t4", "考1", "xretry", open_tick=50, close_tick=52, status="wrong", settle_tick=53)
        _add_relay(led, "t5", "考1", "xretry", open_tick=60, close_tick=62, status="done", settle_tick=63)
        # Three more clean direct done answers to form window [t5, t6, t7, t8, t9] -> 5 hits >= 4
        _add_relay(led, "t6", "考1", "xc1", open_tick=70, close_tick=72, status="done", settle_tick=73)
        _add_relay(led, "t7", "考1", "xc2", open_tick=80, close_tick=82, status="done", settle_tick=83)
        _add_relay(led, "t8", "考1", "xc3", open_tick=90, close_tick=92, status="done", settle_tick=93)
        _add_relay(led, "t9", "考1", "xc4", open_tick=100, close_tick=102, status="done", settle_tick=103)
        # Stage 2: another duplicate of xdup (under same responder name) cannot count as hit
        _add_stage(led, 120, 2, "C:F2", "考1")
        _add_relay(led, "t10", "考1", "xdup", open_tick=125, close_tick=127, status="done", settle_tick=128)
        _add_relay(led, "t11", "考1", "s2a", open_tick=130, close_tick=132, status="done", settle_tick=133)
        _add_relay(led, "t12", "考1", "s2b", open_tick=135, close_tick=137, status="done", settle_tick=138)
        _add_relay(led, "t13", "考1", "s2c", open_tick=140, close_tick=142, status="done", settle_tick=143)
        _add_relay(led, "t14", "考1", "s2d", open_tick=145, close_tick=147, status="done", settle_tick=148)
        led.append("run_end", 159, {"ticks": 160})
    finally:
        led.close()

    sc = autocat.stage_costs(str(run_dir))
    s1, s2 = sc["stages"]
    # Stage 1: hits are [0, 1, 0, 0, 0, 1, 1, 1, 1, 1] -> first qualifying window ends at t8 (settle 93),
    # because [t4..t8] has [0, 1, 1, 1, 1] = 4 hits! (If prior wrong disqualified t5, it would be 103.)
    assert s1["learned"] is True and s1["learned_tick"] == 93
    # Stage 2: [t10(dup=0), t11(1), t12(1), t13(1), t14(1)] = 4 hits -> learned at 148
    assert s2["learned"] is True and s2["learned_tick"] == 148
    # Confirm with strict need=5 on Stage 2 that t10 really was scored 0
    sc5 = autocat.stage_costs(str(run_dir), window=5, need=5)
    assert sc5["stages"][1]["learned"] is False
    # And confirm Stage 1 [t5..t9] hits 5/5 (proving t5 after prior wrong t4 scored 1)
    assert sc5["stages"][0]["learned"] is True and sc5["stages"][0]["learned_tick"] == 103


def test_async_out_of_order_settlement(tmp_path):
    # Part A: T1 settles last at tick 60 while T5 settles at tick 44 -> learned_tick == 60
    run_a = tmp_path / "async_a"
    led = _open_ledger(run_a)
    try:
        _add_stage(led, 0, 1, "C:F1", "考1")
        _add_relay(led, "t1", "考1", "a1", open_tick=10, close_tick=12, status="done", settle_tick=60)
        _add_relay(led, "t2", "考1", "a2", open_tick=15, close_tick=17, status="done", settle_tick=25)
        _add_relay(led, "t3", "考1", "a3", open_tick=20, close_tick=22, status="done", settle_tick=30)
        _add_relay(led, "t4", "考1", "a4", open_tick=25, close_tick=27, status="done", settle_tick=35)
        _add_relay(led, "t5", "考1", "a5", open_tick=30, close_tick=32, status="done", settle_tick=44)
        led.append("run_end", 99, {"ticks": 100})
    finally:
        led.close()
    sc_a = autocat.stage_costs(str(run_a))
    assert sc_a["stages"][0]["learned"] is True
    assert sc_a["stages"][0]["learned_tick"] == 60

    # Part B: [T1..T5] settles at 60 while [T2..T6] settles at 52 -> learned_tick == 52
    run_b = tmp_path / "async_b"
    led = _open_ledger(run_b)
    try:
        _add_stage(led, 0, 1, "C:F1", "考1")
        _add_relay(led, "t1", "考1", "a1", open_tick=10, close_tick=12, status="done", settle_tick=60)
        _add_relay(led, "t2", "考1", "a2", open_tick=15, close_tick=17, status="done", settle_tick=25)
        _add_relay(led, "t3", "考1", "a3", open_tick=20, close_tick=22, status="done", settle_tick=30)
        _add_relay(led, "t4", "考1", "a4", open_tick=25, close_tick=27, status="done", settle_tick=35)
        _add_relay(led, "t5", "考1", "a5", open_tick=30, close_tick=32, status="done", settle_tick=44)
        _add_relay(led, "t6", "考1", "a6", open_tick=35, close_tick=37, status="done", settle_tick=52)
        led.append("run_end", 99, {"ticks": 100})
    finally:
        led.close()
    sc_b = autocat.stage_costs(str(run_b))
    assert sc_b["stages"][0]["learned"] is True
    assert sc_b["stages"][0]["learned_tick"] == 52

    # Part C: 4 of 5 settled does NOT trigger until the 5th settles
    run_c = tmp_path / "async_c"
    led = _open_ledger(run_c)
    try:
        _add_stage(led, 0, 1, "C:F1", "考1")
        _add_relay(led, "t1", "考1", "a1", open_tick=10, close_tick=12, status="done", settle_tick=20)
        _add_relay(led, "t2", "考1", "a2", open_tick=15, close_tick=17, status="done", settle_tick=25)
        _add_relay(led, "t3", "考1", "a3", open_tick=20, close_tick=22, status="done", settle_tick=30)
        _add_relay(led, "t4", "考1", "a4", open_tick=25, close_tick=27, status="done", settle_tick=35)
        _add_relay(led, "t5", "考1", "a5", open_tick=30, close_tick=32, status="done", settle_tick=None)
        led.append("run_end", 99, {"ticks": 100})
    finally:
        led.close()
    sc_c = autocat.stage_costs(str(run_c))
    assert sc_c["stages"][0]["learned"] is False
    assert sc_c["stages"][0]["censored"] is True
    assert sc_c["stages"][0]["relay_tasks"] == 5
    assert sc_c["stages"][0]["relay_settled_in_stage"] == 4


def test_cross_stage_late_settlement(tmp_path):
    run_dir = tmp_path / "cross_stage"
    led = _open_ledger(run_dir)
    try:
        _add_stage(led, 0, 1, "C:F1", "考1")
        for i in range(4):
            _add_relay(led, f"s1_{i}", "考1", f"x{i}", open_tick=10 + i * 10,
                       close_tick=12 + i * 10, status="done", settle_tick=15 + i * 10)
        # 5th task opened in Stage 1 [0, 100), closed at 98, settled in Stage 2 at 102
        _add_relay(led, "s1_4", "考1", "x4", open_tick=90, close_tick=98, status="done", settle_tick=102)
        _add_stage(led, 100, 2, "C:F2", "考2")
        for i in range(4):
            _add_relay(led, f"s2_{i}", "考2", f"y{i}", open_tick=110 + i * 10,
                       close_tick=112 + i * 10, status="done", settle_tick=115 + i * 10)
        led.append("run_end", 199, {"ticks": 200})
    finally:
        led.close()

    sc = autocat.stage_costs(str(run_dir))
    s1, s2 = sc["stages"]
    assert s1["learned"] is False and s1["censored"] is True
    assert s1["relay_tasks"] == 5 and s1["relay_settled_in_stage"] == 4
    assert s2["learned"] is False and s2["censored"] is True
    assert s2["relay_tasks"] == 4 and s2["relay_settled_in_stage"] == 4


def _build_plateau_run(run_dir: Path, seed: int, stage_asks: list[int], extra_post_asks: int = 3) -> dict:
    led = _open_ledger(run_dir, seed=seed)
    try:
        stage_ticks = 100
        for idx, n_ask in enumerate(stage_asks):
            s0 = idx * stage_ticks
            name = f"考{idx + 1}"
            _add_stage(led, s0, idx + 1, f"C:F{idx + 1}", name)
            for a in range(n_ask):
                _add_ask(led, s0 + 1 + a, name, f"probe{a}", gpu_s=0.1)
            for j in range(5):
                t_open = s0 + 20 + j * 4
                _add_relay(led, f"s{idx}_t{j}", name, f"k{j}", open_tick=t_open,
                           close_tick=t_open + 1, status="done", settle_tick=t_open + 2)
            # Post-learning contacts inside the same stage (must show in stage_actual_contacts only)
            for p in range(extra_post_asks):
                _add_ask(led, s0 + 70 + p, name, f"post{p}", gpu_s=0.2)
        led.append("run_end", len(stage_asks) * stage_ticks - 1, {"ticks": len(stage_asks) * stage_ticks})
    finally:
        led.close()
    return autocat.stage_costs(str(run_dir))


def test_fast_crystallization_and_plateau(tmp_path):
    fast_c = [10] + [1] * 9
    flat_c = [1] * 10
    fast = _build_plateau_run(tmp_path / "fast", seed=1, stage_asks=fast_c, extra_post_asks=3)
    flat = _build_plateau_run(tmp_path / "flat", seed=1, stage_asks=flat_c, extra_post_asks=3)
    assert [s["contacts"] for s in fast["stages"]] == fast_c
    assert [s["contacts"] for s in flat["stages"]] == flat_c
    for s, c in zip(fast["stages"], fast_c):
        assert s["learned"] is True
        assert s["contacts"] == s["actual_contacts"] == c
        assert s["stage_actual_contacts"] == c + 3
        assert s["contacts"] <= s["stage_actual_contacts"]
    assert fast["total_actual_contacts"] == sum(c + 3 for c in fast_c)
    assert flat["total_actual_contacts"] == sum(c + 3 for c in flat_c)

    def expected_slope(vals):
        ys = [math.log1p(v) for v in vals]
        xs = list(range(1, len(vals) + 1))
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

    assert math.isclose(fast["slopes"]["contacts"], expected_slope(fast_c), rel_tol=1e-12)
    assert flat["slopes"]["contacts"] == 0.0

    # Zero variance across two identical seeds -> unestimable JSON-safe stats (no Infinity)
    fast2 = _build_plateau_run(tmp_path / "fast2", seed=2, stage_asks=fast_c, extra_post_asks=3)
    flat2 = _build_plateau_run(tmp_path / "flat2", seed=2, stage_asks=flat_c, extra_post_asks=3)
    cmp_res = autocat.compare([fast, fast2], [flat, flat2])
    json.dumps(cmp_res, allow_nan=False)
    assert cmp_res["t"] is None and cmp_res["p_one_sided"] is None and cmp_res["ci95"] is None
    assert cmp_res["significant"] is False
    assert cmp_res["unestimable_reason"] == "zero_variance"
    assert cmp_res["wilcoxon_p"] is not None
    assert cmp_res["cum_saving_contacts"] == [-9, -9]


def test_compare_rejects_mismatched_seed_or_order():
    base_a = {
        "world_seed": 1, "family_order": ["P:P01", "P:P02"],
        "slopes": {"contacts": -0.2, "gpu_s": 0.0, "bytes": 0.0},
    }
    base_b = {
        "world_seed": 1, "family_order": ["P:P01", "P:P02"],
        "slopes": {"contacts": 0.0, "gpu_s": 0.0, "bytes": 0.0},
    }
    with pytest.raises(ValueError, match="world_seed"):
        autocat.compare([base_a, base_a], [{**base_b, "world_seed": 2}, base_b])
    with pytest.raises(ValueError, match="family_order"):
        autocat.compare([base_a, base_a], [{**base_b, "family_order": ["P:P02", "P:P01"]}, base_b])
    same = autocat.compare([base_b, base_b], [base_b, base_b])
    json.dumps(same, allow_nan=False)
    assert same["t"] is None and same["p_one_sided"] is None and same["wilcoxon_p"] is None
    assert same["significant"] is False and same["unestimable_reason"] == "zero_variance"
