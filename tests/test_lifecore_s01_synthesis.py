"""Bidirectional evolution tests for S01: subtractive 3-system replacement + generative expansion."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_relation_program import (
    Operation,
    Port,
    PortValue,
    RelationBank,
    RelationState,
    Variable,
    Call,
    execute,
)
from scripts.ib_local.generative_relations import PROGRAMS, execute_programs
from scripts.ib_local.lifecore_exec import (
    Apply,
    Bind,
    Budget,
    ClosureVal,
    EditSpec,
    Guard,
    Lambda,
    LifecoreStore,
    LifecycleState,
    OutcomeStatus,
    Pair,
    Primitive,
    PrimitiveRegistry,
    Project,
    Value,
    Var,
    VersionRef,
    Weighted,
    apply_edit,
    eval_term,
    value_from_dict,
    value_to_dict,
)
from scripts.ib_local.relation_discovery import (
    _load_records,
    compile_discovered_record_to_dexec,
    ensure_tables,
    evaluate_relations,
    predict_discovered,
    propose_unknown_binding,
    register_dexec_law,
    run_discovered_dexec_fold,
)

ROOT = Path(__file__).resolve().parents[1]
SQLITE_16025 = Path(r"F:\mengli-context-compositional-15957-20261205\causal\working_7bcb1878eed744af9b26a282c832a001.sqlite")


def _dummy_model_and_archive(tmp_path: Path, *, d_lat: int = 16, width: int = 16, lp_hidden: int | None = None):
    torch.manual_seed(7)
    hid = d_lat if lp_hidden is None else int(lp_hidden)
    encoder = nn.Linear(width, d_lat, bias=False)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(d_lat, width))
    lp = nn.Sequential(nn.Linear(2 * d_lat, hid, bias=False), nn.SiLU(), nn.Linear(hid, d_lat, bias=False))
    mfb = nn.Linear(d_lat, d_lat, bias=False)
    mem = SimpleNamespace(clock=100)
    bank = RelationBank(width, d_lat, capacity=8, evidence_budget=8, hypotheses=4, device=torch.device("cpu"), dtype=torch.float32)
    model = SimpleNamespace(encoder=encoder, long_predictor=lp, mother_from_boundary=mfb, memory=mem, causal_relations=bank)
    engine = SimpleNamespace(model=model)
    archive = object.__new__(CausalArchive)
    archive.path = tmp_path / "s01.sqlite"
    archive.engine = engine
    archive.db = sqlite3.connect(archive.path)
    archive._episode_payload_cache = {}
    archive._unknown_evidence_cache = {}
    archive._retention_cache = {}
    archive._relation_vars_cache = {}
    archive._best_relation_cache = None
    archive._hot_meta_cache = None
    archive.hot = {}
    archive.budgets = dict(episodes=256, relations=256, max_bytes=16 * 1024 * 1024)
    archive.db.executescript("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
    ensure_tables(archive)
    model._causal_archive = archive
    return model, engine, archive


def test_ast_duplicate_scanner_removed_and_string_diagram_port_keyed():
    src = (ROOT / "scripts/ib_local/relation_discovery.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    pub_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "propose_unknown_binding"
    )
    matmuls = [n for n in ast.walk(pub_node) if isinstance(n, ast.MatMult)]
    calls = [ast.unparse(n.func) for n in ast.walk(pub_node) if isinstance(n, ast.Call)]
    assert not matmuls, "propose_unknown_binding must not retain duplicate matrix-scan loop"
    assert "_compose_features" not in calls
    assert "run_discovered_dexec_fold" in calls

    # Verify Variable(identity, port) non-collision when two ports share identity='shared'
    op_a = Operation("op_a", (Port.CONDITION,), Port.ACTION)
    op_b = Operation("op_b", (Port.CONDITION, Port.ACTION), Port.DECISION)
    v_cond = Variable("shared", Port.CONDITION)
    v_act = Variable("shared", Port.ACTION)
    v_dec = Variable("out", Port.DECISION)
    c1 = Call(op_a, (v_cond,), v_act)
    c2 = Call(op_b, (v_cond, v_act), v_dec)

    bound_act = PortValue(torch.tensor([9.0]), {"bound": True})
    gens = {
        "op_a": lambda c: PortValue(c.tensor + 1.0, {"predicted": True}),
        "op_b": lambda c, a: PortValue(c.tensor + a.tensor, {}),
    }
    vals, trace = execute((c1, c2), {v_cond: PortValue(torch.tensor([2.0]), {}), v_act: bound_act}, gens)
    # preserve_prior keeps bound_act (9.0) downstream while trace preserves op_a's prediction (3.0)
    assert len(trace) == 2
    assert float(trace[0][1].tensor.item()) == 3.0
    assert float(vals[v_dec].tensor.item()) == 11.0


def test_carry_write_policies_and_weighted_consensus_vs_mixture(tmp_path):
    model, _eng, archive = _dummy_model_and_archive(tmp_path, d_lat=8, width=8)
    s = torch.zeros(1, 8)
    a = torch.zeros(1, 8)
    # Record 1 writes non-zero to comp_slot=0; Record 2 shares comp_slot=0 but is OUT of scope;
    # Record 3 inspects comp_buf[0] via mu_in offset after comp_slot=0!
    f_mod = 16  # 2 * d_lat
    f_even = 8  # d_lat
    base_len = f_mod + f_even
    d_in_r2 = base_len + 2  # reads comp_buf[:, 0:2]
    r1 = {
        "id": "disc_rel:1",
        "status": "active",
        "created_clock": 1,
        "touched_clock": 1,
        "comp_slot": 0,
        "mu_in": [0.0] * base_len,
        "u_in": [[1.0] + [0.0] for _ in range(base_len)],
        "theta": [[1.0, 0.0], [0.0, 1.0]],
        "b_out": [3.0, 0.0],
        "v_out": [[0.0, 0.0] for _ in range(8)],
        "max_radius_sq": 1e6,
        "min_cos": -1.0,
        "parent_ids": [],
    }
    r1["v_out"][0] = [1.0, 0.0]
    r2_oob = {
        "id": "disc_rel:2",
        "status": "active",
        "created_clock": 2,
        "touched_clock": 2,
        "comp_slot": 0,
        "mu_in": [99.0] * base_len,
        "u_in": [[0.0, 0.0] for _ in range(base_len)],
        "theta": [[1.0, 0.0], [0.0, 1.0]],
        "b_out": [0.0, 0.0],
        "v_out": [[0.0, 0.0] for _ in range(8)],
        "max_radius_sq": 0.01,
        "min_cos": 0.99,
        "parent_ids": [],
    }
    u_in_r3 = [[0.0, 0.0] for _ in range(d_in_r2)]
    u_in_r3[base_len] = [1.0, 0.0]  # reads comp_buf[:, 0]!
    r3_reader = {
        "id": "disc_rel:3",
        "status": "active",
        "created_clock": 3,
        "touched_clock": 3,
        "comp_slot": 2,
        "mu_in": [0.0] * d_in_r2,
        "u_in": u_in_r3,
        "theta": [[1.0, 0.0], [0.0, 1.0]],
        "b_out": [0.0, 0.0],
        "v_out": [[0.0, 0.0] for _ in range(8)],
        "max_radius_sq": 1e6,
        "min_cos": -1.0,
        "parent_ids": [],
    }
    r3_reader["v_out"][1] = [1.0, 0.0]
    recs = [r1, r2_oob, r3_reader]

    out_overwrite = run_discovered_dexec_fold(model, recs, s, a, write_policy="overwrite_zero_out_of_scope")
    out_skip = run_discovered_dexec_fold(model, recs, s, a, write_policy="skip_out_of_scope")
    # Overwrite zeroes comp_buf[:, 0] when r2_oob fails scope, so r3 sees 0.0; skip preserves 3.0!
    assert float(out_overwrite[0, 1]) == pytest.approx(0.0, abs=1e-6)
    assert float(out_skip[0, 1]) == pytest.approx(3.0, abs=1e-6)
    archive.close()

    # Verify Weighted partial failure preservation (no silent renormalization!) & mixture != consensus
    reg = PrimitiveRegistry()
    arm_ok = Value({"mean": torch.tensor([[2.0]]), "scale2": torch.tensor([[0.25]]), "value": torch.tensor(4.0)})
    arm_fail = Guard(Value(False), Value({"mean": torch.tensor([[10.0]])}), else_term=None)
    w_term = Weighted((arm_ok, arm_fail), Value([0.6, 0.4]), mode="mixture")
    res_part = eval_term(w_term, {}, primitives=reg)
    assert res_part.status == OutcomeStatus.PARTIAL_FAILURE
    assert res_part.failure_mass == pytest.approx(0.4, abs=1e-6)
    assert res_part.outcome["surviving_mass"] == pytest.approx(0.6, abs=1e-6)

    # Nonlinear continuation E[f(Z)] != f(E[Z]) between mixture and consensus
    reg.register("sq_val", lambda x: (x["mean"].square().sum(), {"slots": torch.tensor([[1.0]]), "weights": torch.tensor([[1.0]]), "support": {0}}))
    reg.register("lin_consensus", lambda arms, w: {"mean": sum(float(wi) * a["mean"] for wi, a in zip(w, arms)), "scale2": torch.tensor([[0.1]]), "df": 4.0})
    arms2 = (
        Value({"mean": torch.tensor([[2.0]]), "scale2": torch.tensor([[0.1]]), "df": 4.0}),
        Value({"mean": torch.tensor([[-2.0]]), "scale2": torch.tensor([[0.1]]), "df": 4.0}),
    )
    reg.register("wrap_mix", lambda x: {"mean": x["mean"], "scale2": x["scale2"], "value": x["mean"].square().sum()})
    mix_res = eval_term(Weighted(tuple(Primitive("wrap_mix", (a,)) for a in arms2), Value([0.5, 0.5]), mode="mixture"), {}, primitives=reg)
    cons_res = eval_term(
        Weighted(arms2, Value([0.5, 0.5]), mode="consensus", reconciler_op="lin_consensus", continuation_term=Primitive("sq_val", (Var("consensus"),))),
        {},
        primitives=reg,
    )
    assert float(mix_res.outcome["value"].item()) == pytest.approx(4.0, abs=1e-6)
    assert float(cons_res.outcome[0].item()) == pytest.approx(0.0, abs=1e-6)


def test_real_16025_20_laws_zombie_rescue_and_pinned_vs_tracking(tmp_path):
    model, _eng, archive = _dummy_model_and_archive(tmp_path, d_lat=128, width=128, lp_hidden=256)

    if SQLITE_16025.exists():
        con = sqlite3.connect(f"file:{SQLITE_16025.as_posix()}?mode=ro", uri=True)
        rows = con.execute("SELECT id, created_clock, touched_clock, status, payload FROM discovered_relations ORDER BY created_clock ASC").fetchall()
        con.close()
        assert len(rows) == 20
        real_recs = []
        for rid, cr, tc, st, raw in rows:
            p = json.loads(raw)
            p["id"] = rid
            p["created_clock"] = cr
            p["touched_clock"] = tc
            p["status"] = st
            real_recs.append(p)
    else:
        pytest.skip("16025 SQLite not mounted")

    # JSON roundtrip all 20 real 16025 discovered relations into D_exec closures
    compiled = []
    for r in real_recs:
        cl = compile_discovered_record_to_dexec(r)
        blob = json.dumps(value_to_dict(cl))
        cl_rt = value_from_dict(json.loads(blob))
        assert isinstance(cl_rt, ClosureVal)
        compiled.append((r, cl_rt))
    assert len(compiled) == 20

    # Active subset evaluates cleanly on 128-d input through D_exec
    active_recs = [r for r in real_recs if r["status"] == "active"]
    s128 = torch.randn(2, 128) * 0.25
    a128 = torch.randn(2, 128) * 0.25
    out_legacy_strict = run_discovered_dexec_fold(model, active_recs, s128, a128, strict_legacy_revocation=True)
    assert out_legacy_strict.shape == (2, 128) and bool(torch.isfinite(out_legacy_strict).all())

    # 4-axis lifecycle split + PINNED vs TRACKING version resolution on LifecoreStore:
    # Build p1 (v1), mark economic deferral (NOT falsified!) -> child with TRACKING keeps working!
    # Then genuinely falsify p1 -> TRACKING child hits FALSIFIED_PREMISE, while PINNED snapshot preserves v1!
    store = LifecoreStore()
    p_cl = ClosureVal(
        param="x",
        body=Primitive("mul", (Var("x"), Value(2.0))),
        captured_env={},
        obj_id="law:parent",
        version=1,
    )
    store.register(
        "law:parent",
        p_cl,
        lifecycle=LifecycleState(support_state="unverified_legacy_revoked", call_worth="deferred_uneconomical", residency="warm", legacy_status="revoked", reversal_count=0),
    )
    c_tracking = ClosureVal(
        param="x",
        body=Primitive("add", (Apply(Value(VersionRef("law:parent", 1, "tracking")), Var("x")), Value(1.0))),
        version_refs=(VersionRef("law:parent", 1, "tracking"),),
        obj_id="law:child_track",
        version=1,
    )
    c_pinned = ClosureVal(
        param="x",
        body=Primitive("add", (Apply(Value(VersionRef("law:parent", 1, "pinned")), Var("x")), Value(1.0))),
        version_refs=(),
        obj_id="law:action_1192_pinned",
        version=1,
    )
    # 1. Under 4-axis lifecycle (strict_legacy_revocation=False), economically demoted parent is NOT treated as falsified -> zombie child rescued!
    res_rescued = eval_term(Apply(Value(c_tracking), Var("x")), {"x": 3.0}, store=store, strict_legacy_revocation=False)
    assert res_rescued.status == OutcomeStatus.OK and float(res_rescued.outcome) == 7.0

    # 2. Parent gets genuinely falsified at v2 via EditSpec
    apply_edit(store, EditSpec("law:parent", 1, "update_lifecycle", {"support_state": "falsified", "reversal_count": 3, "legacy_status": "revoked"}))
    res_falsified = eval_term(Apply(Value(c_tracking), Var("x")), {"x": 3.0}, store=store, strict_legacy_revocation=False)
    assert res_falsified.status == OutcomeStatus.FALSIFIED_PREMISE

    # 3. Historical/in-flight PINNED reference still preserves v1 snapshot faithfully!
    res_pin = eval_term(Apply(Value(c_pinned), Var("x")), {"x": 3.0}, store=store, strict_legacy_revocation=False)
    assert res_pin.status == OutcomeStatus.OK and float(res_pin.outcome) == 7.0
    archive.close()


def test_generative_expansion_4th_higher_order_combinator_and_5th_meta_learner(tmp_path):
    model, _eng, archive = _dummy_model_and_archive(tmp_path, d_lat=8, width=8)
    s_pos = torch.zeros(1, 8)
    s_pos[0, 0] = 1.5
    s_neg = torch.zeros(1, 8)
    s_neg[0, 0] = -1.5

    # --- 4th Capability: Higher-order regime combinator accepting executable closures -> new persisted closure ---
    def _const_vec_closure(vec: list[float]):
        return ClosureVal(
            param="ctx",
            body=Primitive("get", (Var("ctx"), Value("source_enc"))),
        )

    # First-order laws: scale input by factor stored in each closure's captured_env (no fixed 6-slice template!)
    law_a = ClosureVal(
        param="ctx",
        body=Primitive("mul", (Primitive("get", (Var("ctx"), Value("source_enc"))), Value(2.0))),
    )
    law_b = ClosureVal(
        param="ctx",
        body=Primitive("mul", (Primitive("get", (Var("ctx"), Value("source_enc"))), Value(-3.0))),
    )
    law_c = ClosureVal(
        param="ctx",
        body=Primitive("mul", (Primitive("get", (Var("ctx"), Value("source_enc"))), Value(5.0))),
    )
    combinator = ClosureVal(
        param="law1",
        body=Lambda(
            "law2",
            Lambda(
                "ctx",
                Guard(
                    Primitive("tensor_gt", (Primitive("get", (Var("ctx"), Value("source_enc"))), Value(0), Value(0.0))),
                    Apply(Var("law1"), Var("ctx")),
                    Apply(Var("law2"), Var("ctx")),
                ),
            ),
        ),
    )

    synth_ab = eval_term(Apply(Apply(Value(combinator), Value(law_a)), Value(law_b)), {}).outcome
    synth_ac = eval_term(Apply(Apply(Value(combinator), Value(law_a)), Value(law_c)), {}).outcome
    assert isinstance(synth_ab, ClosureVal) and isinstance(synth_ac, ClosureVal)

    # Persist synth_ab into SQLite discovered_relations (zero comp_slot, zero u_in/v_out!), reload & predict
    register_dexec_law(archive, "dexec_rel:ho_1", synth_ab, created_clock=50)
    reloaded = _load_records(archive, active_only=True)
    assert len(reloaded) == 1 and "dexec_closure" in reloaded[0]

    pred_pos = predict_discovered(model, archive, s_pos, s_pos)
    pred_neg = predict_discovered(model, archive, s_neg, s_neg)
    assert float(pred_pos[0, 0]) == pytest.approx(3.0, abs=1e-6)   # 1.5 * 2.0
    assert float(pred_neg[0, 0]) == pytest.approx(4.5, abs=1e-6)   # -1.5 * -3.0

    # Replace argument law_b -> law_c and persist v2: negative regime output genuinely changes (-7.5 != +4.5)!
    register_dexec_law(archive, "dexec_rel:ho_1", synth_ac, created_clock=50, touched_clock=51)
    pred_neg_swapped = predict_discovered(model, archive, s_neg, s_neg)
    assert float(pred_neg_swapped[0, 0]) == pytest.approx(-7.5, abs=1e-6)

    # --- 5th Capability: First-class change-generator L:(X,E)->T(dX) & meta-edit L'=L+dL ---
    store = LifecoreStore()
    target_law = ClosureVal(
        param="x",
        body=Primitive("mul", (Var("x"), Var("gain"))),
        captured_env={"gain": 1.0},
        obj_id="law:target",
        version=1,
    )
    store.register("law:target", target_law)

    # L takes Pair(target_id_and_ver, residual_norm) and proposes an EditSpec iff residual > captured threshold
    learner_L = ClosureVal(
        param="pair_xe",
        body=Guard(
            Primitive("gt", (Project(Var("pair_xe"), 1), Var("threshold"))),
            Primitive(
                "make_edit",
                (
                    Project(Project(Var("pair_xe"), 0), 0),
                    Project(Project(Var("pair_xe"), 0), 1),
                    Value("update_env"),
                    Value({"updates": {"gain": 2.5}}),
                ),
            ),
            else_term=Value(None),
        ),
        captured_env={"threshold": 0.5},
        obj_id="learner:L",
        version=1,
    )
    store.register("learner:L", learner_L)

    # Residual 0.2 <= threshold 0.5 -> no edit emitted
    res_low = eval_term(Apply(Value(VersionRef("learner:L", 1, "tracking")), Value((("law:target", 1), 0.2))), {}, store=store)
    assert res_low.status == OutcomeStatus.OK and res_low.outcome is None

    # Meta-edit delta_L lowers L's own sensitivity threshold 0.5 -> 0.1 (L' = L + dL)!
    apply_edit(store, EditSpec("learner:L", 1, "update_env", {"updates": {"threshold": 0.1}}))

    # Now same residual 0.2 causes L' to propose EditSpec delta_X, which evolves law:target v1 -> v2!
    res_high = eval_term(Apply(Value(VersionRef("learner:L", 1, "tracking")), Value((("law:target", 1), 0.2))), {}, store=store)
    assert res_high.status == OutcomeStatus.OK and isinstance(res_high.outcome, EditSpec)
    apply_edit(store, res_high.outcome)

    res_updated_law = eval_term(Apply(Value(VersionRef("law:target", 1, "tracking")), Value(4.0)), {}, store=store)
    assert res_updated_law.status == OutcomeStatus.OK and float(res_updated_law.outcome) == pytest.approx(10.0, abs=1e-6)
    archive.close()
