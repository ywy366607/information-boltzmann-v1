"""Verification suite for R5: Block B Temporal Folding, Hot/Warm/Cold Residency, and Block D Metabolism."""
from __future__ import annotations

import copy
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ib_local.event_world_ledger import WorldEvent
from scripts.ib_local.hnet_chunking import HNetDynamicChunker
from scripts.ib_local.lifecore_change import (
    ensure_lifecore_change_tables,
    get_lifecore_store,
    object_net_worth,
    persist_lifecore_object,
    update_lifecore_usage,
)
from scripts.ib_local.lifecore_exec import (
    ClosureVal,
    LifecycleState,
    LifecoreObject,
    OutcomeStatus,
    Primitive,
    Value,
    eval_term,
    value_from_dict,
    value_to_dict,
)
from scripts.ib_local.lifecore_metabolism import (
    AffineModFold,
    FullCostVector,
    LinearCarrierFold,
    can_replace_realization,
    hnet_temporal_folding_summary,
    monoid_pow_fold,
    offload_cold_objects,
    rehydrate_lifecore_object,
)


def _open_sqlite_archive(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    meta = {"lifecore_schema": "4"}
    arch = SimpleNamespace(
        db=conn,
        path=db_path,
        _meta=lambda k, d=None: meta.get(k, d),
        _set_meta=lambda k, v: meta.__setitem__(k, v),
    )
    ensure_lifecore_change_tables(arch)
    return arch


def test_r5_block_b_exact_time_folding_and_dexec_primitive():
    af = AffineModFold(modulus=97, a=7, b=13)
    steps = 100
    x0 = 19
    folded, ops = af.fold(steps)
    assert ops <= 2 * int(math.floor(math.log2(steps))) + 2
    y_exact = x0
    for _ in range(steps):
        y_exact = af.eval(y_exact)
    assert folded.eval(x0) == y_exact

    af0, ops0 = af.fold(0)
    assert ops0 == 0 and af0.eval(x0) == x0

    # LinearCarrierFold exact FP64 check
    a_mat = torch.tensor([[0.85, 0.12], [-0.08, 0.90]], dtype=torch.float64)
    b_vec = torch.tensor([0.3, -0.2], dtype=torch.float64)
    lf = LinearCarrierFold(a_mat, b_vec)
    x_init = torch.tensor([1.0, -0.5], dtype=torch.float64)
    y_fold, l_ops = lf.apply(x_init, steps=40)
    assert l_ops <= 2 * int(math.floor(math.log2(40))) + 2
    y_iter = x_init.clone()
    for _ in range(40):
        y_iter = a_mat @ y_iter + b_vec
    assert torch.allclose(y_fold, y_iter, atol=1e-10, rtol=1e-10)

    # D_exec time_fold_affine primitive + AffineModFold serialization roundtrip
    af_rt = value_from_dict(value_to_dict(af))
    assert isinstance(af_rt, AffineModFold) and af_rt == af
    res = eval_term(Primitive("time_fold_affine", args=(Value(af_rt), Value({"steps": steps, "x": x0}))), {})
    assert res.status == OutcomeStatus.OK and res.outcome == y_exact


def test_r5_hnet_chunker_folding_stats_zero_extra_tensors():
    torch.manual_seed(720)
    chunker = HNetDynamicChunker(d=16, enc_layers=4, dec_layers=4, target_ratio=4.0)
    expected_keys = {
        "router_thresh",
        "calibrated",
        "calls",
        "last_boundary_rate",
        "last_compression_ratio",
        "last_ratio_loss",
        "mean_boundary_rate_ema",
        "q_proj.weight",
        "k_proj.weight",
        "residual_proj.weight",
    }
    assert set(chunker.state_dict().keys()) == expected_keys

    x = torch.randn(2, 32, 16)
    p, b, _ = chunker.route(x)
    pack = chunker.chunk(x, p, b)
    assert pack["M_max"] >= 1
    assert set(chunker.state_dict().keys()) == expected_keys

    stats = chunker._last_fold_stats
    assert stats is not None
    assert stats["seq_len"] == 32
    assert stats["raw_layer_steps"] == 32 * 32
    assert stats["saved_core_steps"] >= 0.0

    mock_engine = SimpleNamespace(model=SimpleNamespace(body=SimpleNamespace(hnet_chunker=chunker, base=SimpleNamespace(num_layers=32))))
    summary = hnet_temporal_folding_summary(mock_engine)
    assert summary["enabled"] is True
    assert summary["core_layers"] == 24
    assert summary["total_saved_core_steps"] == chunker._total_saved_core_steps


def test_r5_hot_warm_cold_offloading_preserves_truth_and_rehydrates(tmp_path):
    arch = _open_sqlite_archive(tmp_path / "causal" / "r5.sqlite")
    try:
        store = get_lifecore_store(arch)
        for i in range(1, 21):
            oid = f"disc_rel:{i}"
            cl = ClosureVal(param="x", body=Value(float(i)), obj_id=oid, version=1)
            lc = LifecycleState(support_state="supported", call_worth="callable", residency="hot")
            assert persist_lifecore_object(arch, LifecoreObject(oid, 1, cl, lc, {"i": i}), clock=10)
            update_lifecore_usage(
                arch,
                store,
                oid,
                clock=10 + i,
                post_uses=5,
                cumulative_post_gain=float(i) * 0.5,
            )

        store = get_lifecore_store(arch, force_reload=True)
        assert sum(1 for k in store.records if k.startswith("disc_rel:")) == 20

        ledger = FullCostVector()
        res = offload_cold_objects(
            arch,
            store,
            hot_caps={"disc_rel": 6},
            clock=50,
            cost_ledger=ledger,
        )
        assert len(res["demoted_warm"]) == 14
        assert sum(1 for k in store.records if k.startswith("disc_rel:")) == 6
        assert "disc_rel:20" in store.records
        assert "disc_rel:1" not in store.records

        # Reload with include_warm=False -> loads only 6 hot laws; include_warm=True loads all 20
        hot_store = get_lifecore_store(arch, force_reload=True, include_warm=False)
        assert sum(1 for k in hot_store.records if k.startswith("disc_rel:")) == 6
        full_store = get_lifecore_store(arch, force_reload=True, include_warm=True)
        assert sum(1 for k in full_store.records if k.startswith("disc_rel:")) == 20
        # Truth / support_state strictly preserved on demoted objects
        assert full_store.records["disc_rel:1"].lifecycle.support_state == "supported"
        assert full_store.records["disc_rel:1"].lifecycle.residency == "warm"

        # Stale idle warm object moves warm -> cold without altering support_state
        res_cold = offload_cold_objects(
            arch,
            hot_store,
            hot_caps={"disc_rel": 6},
            cold_stale_cycles=200,
            clock=500,
            cost_ledger=ledger,
        )
        assert res_cold["demoted_cold"] == 14
        cold_store = get_lifecore_store(arch, force_reload=True, include_warm=True)
        assert cold_store.records["disc_rel:1"].lifecycle.residency == "cold"
        assert cold_store.records["disc_rel:1"].lifecycle.support_state == "supported"

        # Rehydrate cold object back to hot and charge reopen cost
        rehyd = rehydrate_lifecore_object(arch, hot_store, "disc_rel:1", promote_hot=True, clock=501, cost_ledger=ledger)
        assert rehyd is not None and rehyd.lifecycle.residency == "hot" and rehyd.lifecycle.support_state == "supported"
        assert ledger.channels["reopen"]["rehydrations"] == 1.0
        assert ledger.channels["reopen"]["bytes_read"] > 0.0
        assert "mean_reopen_ms" in hot_store.usage_stats["disc_rel:1"]
        assert object_net_worth(hot_store, "disc_rel:1") < object_net_worth(hot_store, "disc_rel:20")
    finally:
        arch.db.close()


def test_r5_16064_readonly_hot_load_reduction():
    dbs = sorted(Path(r"E:\mengli-shared-innovation-16060-20261206\causal").glob("working_*.sqlite"))
    if not dbs:
        pytest.skip("16064 read-only snapshot not available on E:")
    conn = sqlite3.connect(dbs[0].as_uri() + "?mode=ro", uri=True)
    try:
        ro_arch = SimpleNamespace(db=conn, _meta=lambda k, d=None: "4" if k == "lifecore_schema" else d)
        hot_store = get_lifecore_store(ro_arch, force_reload=True, include_warm=False)
        full_store = get_lifecore_store(ro_arch, force_reload=True, include_warm=True)
        hot_disc = [k for k in hot_store.records if k.startswith("disc_rel:")]
        all_disc = [k for k in full_store.records if k.startswith("disc_rel:")]
        assert len(hot_disc) == 8
        assert len(all_disc) == 27
        assert len(hot_store.records) < len(full_store.records)
    finally:
        conn.close()


def test_r5_block_d_full_cost_vector_b8_b13_gates():
    old_c = FullCostVector().add_channel("execution", wall_ms=10.0, tensor_ops=100.0)
    new_hidden_c = (
        FullCostVector()
        .add_channel("execution", wall_ms=6.0, tensor_ops=60.0)
        .add_channel("migration", wall_ms=5.0)
        .add_channel("reopen", wall_ms=3.0, rehydrations=1.0)
    )
    # Serialization roundtrip via lifecore_exec value_to_dict/from_dict
    c_rt = value_from_dict(value_to_dict(new_hidden_c))
    assert isinstance(c_rt, FullCostVector) and c_rt.totals_by_axis()["wall_ms"] == pytest.approx(14.0)

    # Naive execution-only acceleration fails total wall_ms full-cost check!
    ok_full, reason_full = can_replace_realization(
        old_c, new_hidden_c, fidelity_err=0.01, eps_bound=0.05, weights={"wall_ms": 1.0}
    )
    assert not ok_full and reason_full == "not_weighted_cheaper"

    # B13: agreement between unverified realizations does not establish world truth
    cheaper_c = FullCostVector().add_channel("execution", wall_ms=3.0, tensor_ops=20.0)
    ok_b13, reason_b13 = can_replace_realization(
        old_c, cheaper_c, fidelity_err=0.0, eps_bound=0.05, world_verified=False, agreement_only=True
    )
    assert not ok_b13 and reason_b13 == "b13_agreement_not_truth"

    # B8: budget floor rejection even if Pareto cheaper than old_c
    ok_b8, reason_b8 = can_replace_realization(
        old_c, cheaper_c, fidelity_err=0.01, eps_bound=0.05, budget_bounds={"tensor_ops": 15.0}
    )
    assert not ok_b8 and reason_b8 == "b8_budget_exceeded:tensor_ops"

    # Genuine Pareto cheaper & verified realization within budget passes
    ok_pass, reason_pass = can_replace_realization(
        old_c, cheaper_c, fidelity_err=0.01, eps_bound=0.05, budget_bounds={"tensor_ops": 50.0}
    )
    assert ok_pass and reason_pass == "pareto_cheaper"


def test_r5_live_routed_body_updates_metabolism_and_keeps_param_invariant(tmp_path, monkeypatch):
    from scripts.ib_local.event_world_runtime import step as event_step
    from tests.test_shared_event_consequence import active_expression, event_participation, routed_body

    torch.set_num_threads(1)
    torch.manual_seed(721)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        param_sig_before = [(k, tuple(v.shape), v.numel()) for k, v in engine.model.state_dict().items() if torch.is_tensor(v)]

        engine.shared_contact_mode = "learn"
        engine.outcome_weight = 0.1
        engine.training_chunk_bytes = 48
        utter = engine._utter

        def choose_fixture_words():
            _, record = utter()
            words = b"calm leaf shines"
            record["probs"] = [np.full(256, 1 / 256, dtype=np.float32)] * len(words)
            engine.mode = "silence"
            return words, record

        monkeypatch.setattr(engine, "_utter", choose_fixture_words)
        event_participation(engine)["phase"] = "express"
        event_step(engine, torch.randn(8, 4))

        pending = copy.deepcopy(active_expression(engine))
        adapter.store.commit_event(
            WorldEvent(
                event_id="ev:r5_mother_reply",
                producer_id="mother",
                addressee_ids=("mengli",),
                audience_scope="direct",
                payload_bytes=b"water remembers path",
                reply_to_action_ids=(pending["action_id"],),
            )
        )
        event_participation(engine)["phase"] = "receive"
        event_step(engine, torch.randn(8, 4))

        ledger = getattr(engine, "_r5_metabolism", None)
        assert isinstance(ledger, FullCostVector)
        assert ledger.channels["interaction"]["external_bytes"] >= len(b"water remembers path")
        assert ledger.channels["interaction"]["world_dispatches"] >= 1.0

        param_sig_after = [(k, tuple(v.shape), v.numel()) for k, v in engine.model.state_dict().items() if torch.is_tensor(v)]
        assert param_sig_after == param_sig_before
    finally:
        archive.close()
