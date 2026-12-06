"""S02 verification: strict lexical scoping, Kleisli WeightedDist, persistent learners,
4-axis zombie/comp_buf hygiene, RetractionTransport incremental patch, and execution compression.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3
import time
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local.lifecore_change import (
    CONSEQUENCE_LEARNER_ID,
    META_LEARNER_ID,
    commit_lifecore_change,
    get_lifecore_store,
    run_learner_closure,
)
from scripts.ib_local.lifecore_exec import (
    Apply,
    Bind,
    BoundedLoop,
    Budget,
    ClosureVal,
    EditSpec,
    Guard,
    Lambda,
    LifecycleState,
    LifecoreStore,
    OutcomeStatus,
    Primitive,
    RetractionTransport,
    Value,
    Var,
    VersionRef,
    Weighted,
    WeightedAtom,
    WeightedDist,
    apply_edit,
    build_scoped_relation_closure,
    eval_incremental_patch,
    eval_term,
    free_vars,
    subst_term,
    value_from_dict,
    value_to_dict,
)
from scripts.ib_local.relation_discovery import (
    COMP_RANK,
    COMP_WIDTH,
    evaluate_relations,
    observe_consequence,
    predict_discovered,
    register_dexec_law,
)

SQLITE_16025 = Path(r"F:\mengli-context-compositional-15957-20261205\causal\working_7bcb1878eed744af9b26a282c832a001.sqlite")


def _open_sqlite_archive(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(db=sqlite3.connect(db_path))


def _dummy_engine(tmp_path: Path, d_lat: int = 8, width: int = 16):
    torch.manual_seed(7)
    archive = _open_sqlite_archive(tmp_path / "causal" / "disc.sqlite")
    lp0 = torch.nn.Linear(2 * d_lat, width, bias=True)
    lp1 = torch.nn.Linear(width, d_lat, bias=True)
    with torch.no_grad():
        lp0.weight.zero_()
        lp0.bias.zero_()
        for j in range(min(width, d_lat)):
            lp0.weight[j, j] = 1.0
        lp1.weight.zero_()
        lp1.bias.zero_()
    model = SimpleNamespace(
        revision=24,
        encoder=torch.nn.Linear(d_lat, d_lat, bias=False),
        long_predictor=torch.nn.Sequential(lp0, torch.nn.ReLU(), lp1),
        mother_from_boundary=lambda x: torch.zeros_like(x),
        memory=SimpleNamespace(clock=50),
        _causal_archive=archive,
    )
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(d_lat))
    engine = SimpleNamespace(model=model)
    return engine, archive


def test_lexical_closure_blocks_dynamic_leak_immutable_capture_and_capture_avoiding_subst():
    # 1. Dynamic scoping leak test: captured offset=10.0 must ignore caller offset=999.0
    offset_tensor = torch.tensor([10.0])
    maker = Lambda(
        "offset",
        Lambda("x", Primitive("add", (Var("x"), Var("offset")))),
    )
    res_make = eval_term(Apply(maker, Var("init_off")), {"init_off": offset_tensor})
    assert res_make.status == OutcomeStatus.OK
    adder = res_make.outcome
    assert isinstance(adder, ClosureVal)

    # Mutate original tensor AFTER capture -> frozen snapshot inside closure stays [10.0]
    offset_tensor.add_(500.0)
    res_apply = eval_term(Apply(Value(adder), Value(torch.tensor([3.0]))), {"offset": torch.tensor([999.0])})
    assert res_apply.status == OutcomeStatus.OK
    assert float(res_apply.outcome.item()) == pytest.approx(13.0, abs=1e-6)

    # 2. Uncaptured free variable inside closure body must yield OPEN_PREMISE, NEVER leak caller binding
    leaky_closure = ClosureVal(param="x", body=Primitive("add", (Var("x"), Var("secret"))))
    res_open = eval_term(Apply(Value(leaky_closure), Value(1.0)), {"secret": 42.0})
    assert res_open.status == OutcomeStatus.OPEN_PREMISE
    assert res_open.outcome["open_var"] == "secret"

    # 3. Capture-avoiding substitution under Lambda binder (y + z)[z := y] -> lambda y_0. (y_0 + y)
    lam = Lambda("y", Primitive("add", (Var("y"), Var("z"))))
    sub = subst_term(lam, "z", Var("y"))
    assert isinstance(sub, Lambda)
    assert sub.param != "y"
    assert free_vars(sub) == {"y"}
    out = eval_term(Apply(Apply(Value(eval_term(sub, {"y": 100}).outcome), Value(5)), Value(0))) if False else eval_term(
        Apply(sub, Value(5)), {"y": 100}
    )
    assert out.status == OutcomeStatus.OK
    assert out.outcome == 105


def test_kleisli_weighted_dist_preserves_defect_mass_and_maps_pointwise():
    # Mixture with 3 arms: 0.5 -> 2.0, 0.3 -> 4.0, 0.2 -> FAIL (Guard False, no else)
    dist_term = Weighted(
        arms=(
            Value(torch.tensor([2.0])),
            Value(torch.tensor([4.0])),
            Guard(Value(False), Value(torch.tensor([100.0])), None),
        ),
        weights_term=Value([0.5, 0.3, 0.2]),
        mode="dist",
    )
    # Nonlinear Kleisli continuation: x -> Weighted([x*x, FAIL_HALF], [0.5, 0.5], mode="dist")
    # Also contrasts f(E[X]) against E[f(X)]:
    # surviving inputs weighted expectation: (0.5*2 + 0.3*4)/0.8 = 2.75 => 2.75^2 = 7.5625
    # pointwise E[x^2]: (0.25*4 + 0.15*16)/0.4 = (1 + 2.4)/0.4 = 8.5 != 7.5625
    cont = Weighted(
        arms=(
            Primitive("mul", (Var("arm"), Var("arm"))),
            Guard(Value(False), Value(torch.tensor([999.0])), None),
        ),
        weights_term=Value([0.5, 0.5]),
        mode="dist",
    )
    kleisli = Bind(dist_term, "arm", cont)
    res = eval_term(kleisli, {})
    assert res.status == OutcomeStatus.OK
    d = res.outcome
    assert isinstance(d, WeightedDist)
    assert len(d.atoms) == 2
    assert d.atoms[0].weight == pytest.approx(0.25, abs=1e-6)
    assert float(d.atoms[0].value.item()) == pytest.approx(4.0, abs=1e-6)
    assert d.atoms[1].weight == pytest.approx(0.15, abs=1e-6)
    assert float(d.atoms[1].value.item()) == pytest.approx(16.0, abs=1e-6)
    # Defect mass = 0.2 (outer failed arm) + 0.5*0.5 + 0.3*0.5 = 0.6
    assert d.defect_mass == pytest.approx(0.6, abs=1e-6)
    assert res.failure_mass == pytest.approx(0.6, abs=1e-6)
    assert d.surviving_mass() + d.defect_mass == pytest.approx(1.0, abs=1e-6)
    assert float(d.expectation().item()) == pytest.approx(8.5, abs=1e-6)

    # Roundtrip serialization
    restored = value_from_dict(value_to_dict(d))
    assert isinstance(restored, WeightedDist)
    assert restored.defect_mass == pytest.approx(0.6, abs=1e-6)


def test_four_axis_default_comp_buf_zeroing_and_sqlite_versions(tmp_path):
    engine, archive = _dummy_engine(tmp_path, d_lat=4, width=8)
    d = 4
    s = torch.ones(1, d)
    # Parent law at comp_slot=0 outputting [1, 0, 0, 0], child depending on parent at comp_slot=2 outputting [0, 2, 0, 0]
    p_rec = {
        "id": "disc_rel:p",
        "created_clock": 1,
        "touched_clock": 1,
        "status": "active",
        "comp_slot": 0,
        "parent_ids": [],
        "mu_in": [1.0] * d,
        "u_in": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        "theta": [[0.5, 0.0], [0.0, 0.5]],
        "b_out": [1.5, 0.0],
        "v_out": [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        "max_radius_sq": 100.0,
    }
    c_rec = {
        "id": "disc_rel:c",
        "created_clock": 2,
        "touched_clock": 2,
        "status": "active",
        "comp_slot": 2,
        "parent_ids": ["disc_rel:p"],
        "mu_in": [1.0] * d,
        "u_in": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        "theta": [[0.5, 0.0], [0.0, 0.5]],
        "b_out": [0.0, 2.0],
        "v_out": [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        "max_radius_sq": 100.0,
    }
    from scripts.ib_local.relation_discovery import _save_record
    _save_record(archive, p_rec)
    _save_record(archive, c_rec)

    delta_before, psi_before, mod_w, even_w, _ = evaluate_relations(
        engine.model, [p_rec, c_rec], s, s, return_all=True
    )
    assert float(delta_before[0, 0]) > 1.0 and float(delta_before[0, 1]) > 1.0
    comp_slice = psi_before[0, mod_w + even_w : mod_w + even_w + COMP_WIDTH]
    assert float(comp_slice[0:2].norm()) > 0.0
    assert float(comp_slice[2:4].norm()) > 0.0

    # Falsify parent through lifecore_change -> persisted to SQLite + zeros child slot in comp_buf
    store = get_lifecore_store(archive)
    commit_lifecore_change(
        archive,
        store,
        EditSpec(
            target_id="disc_rel:p",
            source_version=1,
            edit_kind="update_lifecycle",
            payload={"support_state": "falsified", "status": "revoked", "legacy_status": "revoked"},
        ),
        clock=10,
    )
    delta_after, psi_after, _, _, _ = evaluate_relations(
        engine.model, [p_rec, c_rec], s, s, return_all=True
    )
    assert float(delta_after.norm()) == 0.0
    comp_after = psi_after[0, mod_w + even_w : mod_w + even_w + COMP_WIDTH]
    assert float(comp_after[0:2].norm()) == 0.0
    assert float(comp_after[2:4].norm()) == 0.0
    archive.db.close()

    # Reopen DB -> version history v1 & v2 + change_log survive SQLite round-trip
    archive2 = _open_sqlite_archive(tmp_path / "causal" / "disc.sqlite")
    v_rows = archive2.db.execute(
        "SELECT version, is_head FROM lifecore_object_versions WHERE obj_id='disc_rel:p' ORDER BY version"
    ).fetchall()
    assert v_rows == [(1, 0), (2, 1)]
    log_cnt = archive2.db.execute("SELECT COUNT(*) FROM lifecore_change_log WHERE target_id='disc_rel:p'").fetchone()[0]
    assert int(log_cnt) == 1
    archive2.db.close()

    # Also verify 16025 SQLite copy defaults to strict_legacy_revocation=False when present
    if SQLITE_16025.exists():
        copy_sqlite = tmp_path / "c16025" / SQLITE_16025.name
        copy_sqlite.parent.mkdir(parents=True)
        shutil.copy2(SQLITE_16025, copy_sqlite)
        arch_16025 = _open_sqlite_archive(copy_sqlite)
        store_16025 = get_lifecore_store(arch_16025)
        assert store_16025.records["disc_rel:8"].lifecycle.support_state == "unverified_legacy_revoked"
        assert store_16025.records["disc_rel:9"].lifecycle.support_state == "falsified"
        arch_16025.db.close()


def test_retraction_transport_incremental_patch_and_execution_compression():
    store = LifecoreStore()
    r_unrel = store.register("r_unrelated", ClosureVal("x", Primitive("add", (Var("x"), Value(1)))))
    r_parent = store.register("r_parent", ClosureVal("x", Primitive("add", (Var("x"), Value(10)))))
    r_child = store.register(
        "r_child",
        ClosureVal("x", Primitive("mul", (Var("x"), Value(2))), version_refs=(VersionRef("r_parent", 1, "tracking"),)),
    )
    r_unrel.compiled_cache["cpu"] = "keep_me"
    r_parent.compiled_cache["cpu"] = "drop_parent"
    r_child.compiled_cache["cpu"] = "drop_child"

    # Pre-edit evaluation at x=5 -> 15
    old_res = eval_term(Apply(Value(r_parent.closure), Value(5)), store=store)
    assert old_res.outcome == 15

    # Interface migration + transport patch: new input is delta (+100 via in_adapter or x'=x+2), out_patch computes dy = (x_new - x_old) + 100
    tr = RetractionTransport(
        in_adapter=Primitive("add", (Var("x_prime"), Value(100))),
        out_patch=Primitive("add", (Var("old_y"), Primitive("add", (Primitive("sub", (Var("x_new"), Var("x_old"))), Value(100))))),
        wrapper_param="x_prime",
        certified=True,
    )
    edit = EditSpec(
        target_id="r_parent",
        source_version=1,
        edit_kind="migrate_interface",
        payload={"inline_transport": True},
        transport=tr,
    )
    v2 = apply_edit(store, edit)

    # Selective invalidation touched r_parent & r_child ONLY, preserving r_unrelated cache
    assert store.last_invalidated_ids == {"r_parent", "r_child"}
    assert r_unrel.compiled_cache.get("cpu") == "keep_me"
    assert len(r_child.compiled_cache) == 0

    # Transport identity: eval(r', x') == eval_incremental_patch(old_res, edit, x_old=5, x_new=8)
    direct_new = eval_term(Apply(Value(v2.closure), Value(8)), store=store)
    patched = eval_incremental_patch(old_res, edit, x_old=5, x_new=8, store=store)
    assert direct_new.status == OutcomeStatus.OK and patched.status == OutcomeStatus.OK
    assert direct_new.outcome == patched.outcome == 118

    # Execution compression: single shared Budget decremented across nested steps & root-only wall_ms
    bgt = Budget(max_steps=100)
    t_start = time.perf_counter()
    loop_res = eval_term(
        BoundedLoop(
            step_lambda=Lambda("acc_it", Primitive("add", (Primitive("get", (Value({"a": 1}), Value("a"))), Value(1)))),
            init_term=Value(0),
            items_term=Value([1, 2, 3, 4]),
        ),
        budget=bgt,
    )
    actual_ms = (time.perf_counter() - t_start) * 1000.0
    assert loop_res.status == OutcomeStatus.OK
    assert bgt.remaining_steps == 100 - loop_res.spent.eval_steps
    assert loop_res.spent.wall_ms <= actual_ms + 5.0


def test_closed_loop_higher_order_law_growth_and_meta_learner_self_edit(tmp_path):
    engine, archive = _dummy_engine(tmp_path, d_lat=4, width=8)
    d = 4
    # Register native higher-order D_exec law WITHOUT mu_in (uses Parameterless ctx vector directly)
    shift_const = torch.tensor([2.0, 0.0, 0.0, 0.0])
    ho_closure = ClosureVal(
        param="ctx",
        body=Primitive("get", (Value({"shift": shift_const}), Value("shift"))),
        obj_id="disc_rel:ho_1",
        version=1,
    )
    register_dexec_law(archive, "disc_rel:ho_1", ho_closure, created_clock=1)

    q_good = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_bad = torch.tensor([[-1.0, 0.0, 0.0, 0.0]])
    # Good experience confirms shift_const first -> sets last_good_sa
    y_good = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    evs_good = observe_consequence(engine, q_good, q_good, y_good)
    assert evs_good == []
    assert float(predict_discovered(engine.model, archive, q_bad, q_bad)[0, 0]) == pytest.approx(2.0, abs=1e-6)

    # Counterexample reversal on native higher-order law -> persisted learner refines Guard with latent_halfspace_allow
    y_rev = torch.tensor([[-4.0, 0.0, 0.0, 0.0]])
    evs_rev = observe_consequence(engine, q_bad, q_bad, y_rev)
    assert len(evs_rev) == 1
    assert evs_rev[0]["event"] == "counterexample_split"
    assert evs_rev[0]["version"] == 2
    assert evs_rev[0]["support_state"] == "scoped"

    # Bad context is now excluded by refined Guard while good region continues firing
    assert float(predict_discovered(engine.model, archive, q_bad, q_bad).norm()) == 0.0
    assert float(predict_discovered(engine.model, archive, q_good, q_good)[0, 0]) == pytest.approx(2.0, abs=1e-6)

    # Meta-learner self-edit: L_{t+1} = L_t oplus dL_t updates consequence learner reversal_threshold 3 -> 2
    store = get_lifecore_store(archive)
    meta_edit, meta_obj = run_learner_closure(
        store,
        META_LEARNER_ID,
        {"learner_id": CONSEQUENCE_LEARNER_ID, "learner_version": 1, "observed_reversals": 2},
    )
    assert meta_edit is not None and meta_edit.target_id == CONSEQUENCE_LEARNER_ID
    new_learner = commit_lifecore_change(
        archive,
        store,
        meta_edit,
        clock=60,
        learner_id=meta_obj.obj_id,
        learner_version=meta_obj.version,
    )
    assert new_learner.version == 2
    assert new_learner.closure.captured_env["reversal_threshold"] == 2

    # Unified structural commit via executable build_scoped_relation_closure + child spawn (zero wrapper learners)
    store.register("rel_prog:7", build_scoped_relation_closure(7, (), (), (), version=1))
    s_edit = EditSpec(
        target_id="rel_prog:7",
        source_version=1,
        edit_kind="split_relation_slot",
        payload={"child_identity": 8, "axis": 2, "bound": 0.5, "sign": 1.0},
    )
    commit_lifecore_change(archive, store, s_edit, clock=61, outcome_info={"axis": 2})
    assert eval_term(Apply(Value(store.records["rel_prog:7"].closure), Value(torch.tensor([0.0, 0.0, 1.0]))), store=store).outcome is True
    assert eval_term(Apply(Value(store.records["rel_prog:8"].closure), Value(torch.tensor([0.0, 0.0, 1.0]))), store=store).outcome is False
    assert eval_term(Apply(Value(store.records["rel_prog:8"].closure), Value(torch.tensor([0.0, 0.0, 0.0]))), store=store).outcome is True
    archive.db.close()

    # Reopen archive cleanly and verify evolved learner v2, history v1, and spawned rel_prog:8 persisted
    archive_reopen = _open_sqlite_archive(tmp_path / "causal" / "disc.sqlite")
    store_reopen = get_lifecore_store(archive_reopen)
    assert store_reopen.records[CONSEQUENCE_LEARNER_ID].version == 2
    assert store_reopen.records[CONSEQUENCE_LEARNER_ID].closure.captured_env["reversal_threshold"] == 2
    assert (CONSEQUENCE_LEARNER_ID, 1) in store_reopen.history
    assert "rel_prog:8" in store_reopen.records
    assert store_reopen.records["disc_rel:ho_1"].version == 2
    assert store_reopen.records["disc_rel:ho_1"].lifecycle.support_state == "scoped"
    log_rows = archive_reopen.db.execute(
        "SELECT target_id, edit_kind, target_version FROM lifecore_change_log ORDER BY seq"
    ).fetchall()
    assert ("disc_rel:ho_1", "refine_guard", 2) in log_rows
    assert (CONSEQUENCE_LEARNER_ID, "update_env", 2) in log_rows
    assert ("rel_prog:7", "split_relation_slot", 2) in log_rows
    archive_reopen.db.close()
