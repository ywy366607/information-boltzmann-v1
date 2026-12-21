"""Tests for the multi-seed autocatalysis batch runner (scripts/exam/batch.py)."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.exam import autocat, batch
from scripts.exam.bodies import OracleRelayBody
from scripts.exam.world import derive_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REGISTRY = REPO_ROOT / "scripts" / "exam" / "public_families.json"


class _SeededOracleBody(OracleRelayBody):
    """Test helper that maps ``考k`` to the per-seed shuffled family relation
    without reading the denied registry file from inside the body process."""

    def __init__(self, registry_ids: list[str], relations_by_id: dict[str, dict],
                 seed: int = 0, families: int = 3, asks: list | None = None, **kwargs):
        order = list(registry_ids)
        random.Random(derive_seed(int(seed), "family_order")).shuffle(order)
        relations = {f"考{i + 1}": relations_by_id[fid] for i, fid in enumerate(order[:families])}
        super().__init__(relations=relations, asks=asks, **kwargs)


def _public_registry_info() -> tuple[list[str], dict[str, dict]]:
    doc = json.loads(PUBLIC_REGISTRY.read_text(encoding="utf-8"))
    ids = [f["id"] for f in doc["families"]]
    order = doc.get("order", ids)
    rel_by_id = {f["id"]: f["relation"] for f in doc["families"]}
    return list(order), rel_by_id


def _make_book(tmp_path: Path) -> str:
    book = tmp_path / "book.txt"
    book.write_bytes(("从前，有一个小女孩，名叫莉莉。" * 80).encode("utf-8"))
    return str(book)


def _base_plan(tmp_path: Path, out_root: Path, *, gpu_budget_s: float = 3600.0,
               registry: str | None = None, stage_ticks: int = 120) -> dict:
    return {
        "registry": registry if registry is not None else str(PUBLIC_REGISTRY),
        "prefix": "P",
        "families": 3,
        "stage_ticks": stage_ticks,
        "seeds": [1, 2],
        "arms": [
            {
                "name": "grow",
                "factory": "tests.test_exam_batch:_SeededOracleBody",
                "kwargs": {
                    "registry_ids": _public_registry_info()[0],
                    "relations_by_id": _public_registry_info()[1],
                    "families": 3,
                    "asks": [4, 2, 0],
                    "answer_after": 1,
                },
            },
            {
                "name": "never",
                "factory": "scripts.exam.bodies:TaskBody",
                "kwargs": {"answer_after": 1},
            },
        ],
        "out_root": str(out_root),
        "gpu_budget_s": gpu_budget_s,
        "book": _make_book(tmp_path),
        "deterministic": False,
        "deny": [
            "D:/information-boltzmann-v1/data/exam_corpus_20261220",
            "D:/mengli-exam-sealed",
        ],
    }


def test_batch_full_run_and_resume(tmp_path: Path):
    out_root = tmp_path / "batch_out"
    plan = _base_plan(tmp_path, out_root, stage_ticks=120)
    summary = batch.run_batch(plan)

    summary_path = out_root / "summary.json"
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["budget"]["stopped"] is False
    assert loaded["budget"]["completed_runs"] == 4
    assert loaded["budget"]["planned_runs"] == 4
    assert loaded["budget"]["spent_s"] >= 0.0
    assert len(loaded["runs"]) == 4
    assert all(r["skipped"] is False and r["violations"] == 0 and r["returncode"] == 0 for r in loaded["runs"])

    # Check per-arm slope signs and pairwise comparison in plan arm order.
    assert len(loaded["slopes"]["grow"]["contacts"]) == 2
    assert len(loaded["slopes"]["never"]["contacts"]) == 2
    assert all(s < 0 for s in loaded["slopes"]["grow"]["contacts"])
    assert all(s == 0 for s in loaded["slopes"]["never"]["contacts"])

    assert len(loaded["comparisons"]) == 1
    cmp_item = loaded["comparisons"][0]
    assert cmp_item["a"] == "grow" and cmp_item["b"] == "never"
    assert cmp_item["seeds"] == [1, 2]
    assert set(cmp_item["columns"].keys()) == set(autocat.COLUMNS)
    assert cmp_item["columns"]["contacts"]["mean"] < 0
    assert summary["comparisons"][0]["columns"]["contacts"]["n"] == 2

    # Check stage_costs recorded for every run.
    for r in loaded["runs"]:
        sc = r["stage_costs"]
        expected = [f"P:{fid}" for fid in autocat.family_order(str(PUBLIC_REGISTRY), r["seed"], families=3)]
        assert len(sc["stages"]) == 3
        assert [st["family"] for st in sc["stages"]] == expected
        assert sc["family_order"] == expected
        assert set(sc["slopes"].keys()) == set(autocat.COLUMNS)

    # Simulate interruption by deleting one report.json; only that run should re-execute.
    report_paths = {
        (r["arm"], r["seed"]): Path(r["run_dir"]) / "report.json"
        for r in loaded["runs"]
    }
    target_key = ("never", 2)
    other_mtimes = {k: p.stat().st_mtime_ns for k, p in report_paths.items() if k != target_key}
    report_paths[target_key].unlink()
    time.sleep(0.05)

    resumed = batch.run_batch(plan)
    assert resumed["budget"]["stopped"] is False
    assert resumed["budget"]["completed_runs"] == 4

    by_key = {(r["arm"], r["seed"]): r for r in resumed["runs"]}
    for k, old_mtime in other_mtimes.items():
        assert by_key[k]["skipped"] is True
        assert report_paths[k].stat().st_mtime_ns == old_mtime
    assert by_key[target_key]["skipped"] is False
    assert by_key[target_key]["violations"] == 0
    assert report_paths[target_key].exists()
    assert resumed["comparisons"][0]["columns"]["contacts"]["mean"] < 0


def test_batch_tiny_budget_stops_and_records_reason(tmp_path: Path):
    # Zero budget stops before starting any run.
    out_zero = tmp_path / "batch_zero"
    plan_zero = _base_plan(tmp_path, out_zero, gpu_budget_s=0.0)
    res_zero = batch.run_batch(plan_zero)
    assert res_zero["budget"]["stopped"] is True
    assert res_zero["budget"]["completed_runs"] == 0
    assert res_zero["budget"]["stop_reason"]
    assert "0" in res_zero["budget"]["stop_reason"]
    assert res_zero["budget"]["stopped_at"]["arm"] == "grow"
    assert res_zero["budget"]["stopped_at"]["seed"] == 1
    assert (out_zero / "summary.json").exists()

    # Tiny positive budget stops after run 1 once projected spent + avg > budget.
    out_tiny = tmp_path / "batch_tiny"
    plan_tiny = _base_plan(tmp_path, out_tiny, gpu_budget_s=1e-6)
    res_tiny = batch.run_batch(plan_tiny)
    assert res_tiny["budget"]["stopped"] is True
    assert res_tiny["budget"]["completed_runs"] == 1
    assert res_tiny["budget"]["spent_s"] > 0
    assert "exceeds" in res_tiny["budget"]["stop_reason"]
    # Seed-major: the second arm of seed 1 is next, so a stopped batch keeps its pairs.
    assert res_tiny["budget"]["stopped_at"]["arm"] == "never"
    assert res_tiny["budget"]["stopped_at"]["seed"] == 1
    assert res_tiny["comparisons"][0]["skipped"]
    assert (out_tiny / "summary.json").exists()


@pytest.mark.parametrize("bad_reg", [
    "D:/mengli-exam-sealed/families.json",
    "d:\\mengli-exam-sealed\\sub\\reg.json",
    "mengli-exam-sealed/reg.json",
    "sealed/reg.json",
])
def test_batch_rejects_sealed_registry(tmp_path: Path, bad_reg: str):
    out_root = tmp_path / "should_not_exist"
    plan = _base_plan(tmp_path, out_root, registry=bad_reg)
    with pytest.raises(ValueError, match="sealed"):
        batch.run_batch(plan)
    assert not out_root.exists()


def test_batch_cli_rejects_sealed_registry(tmp_path: Path):
    out_root = tmp_path / "cli_should_not_exist"
    plan = _base_plan(tmp_path, out_root, registry="D:/mengli-exam-sealed/sealed.json")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.exam.batch", str(plan_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "sealed" in proc.stderr.lower()
    assert not out_root.exists()


def test_batch_pairwise_order_three_arms(tmp_path: Path):
    plan = {
        "registry": str(PUBLIC_REGISTRY),
        "prefix": "P",
        "families": 3,
        "stage_ticks": 120,
        "seeds": [1, 2],
        "arms": [
            {"name": "alpha", "factory": "x:A"},
            {"name": "beta", "factory": "x:B"},
            {"name": "gamma", "factory": "x:C"},
        ],
        "out_root": str(tmp_path / "three"),
        "gpu_budget_s": 100.0,
    }
    runs = []
    vals = {
        ("alpha", 1): -0.5, ("alpha", 2): -0.4,
        ("beta", 1): -0.2, ("beta", 2): -0.1,
        ("gamma", 1): 0.0, ("gamma", 2): 0.0,
    }
    for (arm, seed), sl in vals.items():
        runs.append({
            "arm": arm, "seed": seed, "run_dir": str(tmp_path / arm / f"seed{seed}"),
            "skipped": False, "returncode": 0, "cost_s": 1.0, "cost_source": "cpu_s", "violations": 0,
            "stage_costs": {"run_dir": "", "stages": [], "slopes": {"contacts": sl, "gpu_s": sl, "bytes": sl}},
        })
    summary = batch._summarize(
        plan, tmp_path / "three", runs,
        spent_s=6.0, planned_runs=6, stopped=False, stop_reason=None, stopped_at=None,
    )
    assert [(c["a"], c["b"]) for c in summary["comparisons"]] == [
        ("alpha", "beta"), ("alpha", "gamma"), ("beta", "gamma"),
    ]
    for c in summary["comparisons"]:
        assert set(c["columns"].keys()) == set(autocat.COLUMNS)
        assert c["columns"]["contacts"]["mean"] < 0
