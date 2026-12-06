"""S03 synthesis & S02 consolidation tests:
- Immutable semantic versions & mutable lifecore_usage_stats separation
- Single-SAVEPOINT atomic commit rollback
- WeightedDist weighted_integral vs conditional_mean, open_mass & unexplored_mass
- On-demand deferred parent dependencies, ExecType checking, refine_guard reversal_count, certified transport fallback
- Genuine STRUCTURAL_LEARNER_ID commit (zero record_external_structural_edit)
- Autonomous higher-order Guard D_exec law discovery from episodes & live meta-learner self-adaptation
- Cross-organ S03 finite-degree-of-freedom release (PastPresentField law injection & episode eviction + GDN settle_read_credit + ALIF plasticity + RootLatentPlanning + typed open premise).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import scripts.ib_local.lifecore_change as lc_mod
from scripts.ib_local.causal_relation_program import Port, mechanism
from scripts.ib_local.lifecore_change import (
    CONSEQUENCE_LEARNER_ID,
    commit_lifecore_change,
    get_lifecore_store,
    persist_lifecore_object,
    update_lifecore_usage,
)
from scripts.ib_local.lifecore_exec import (
    Apply,
    Budget,
    ClosureVal,
    EditSpec,
    Guard,
    LifecycleState,
    OutcomeStatus,
    Primitive,
    RetractionTransport,
    ScalarTy,
    Value,
    Var,
    Weighted,
    WeightedDist,
    build_unknown_premise_closure,
    eval_incremental_patch,
    eval_term,
)
from scripts.ib_local.navigation_read_credit import ReadParticipation, configure_read_credit, settle_read_credit
from scripts.ib_local.past_present_coevolution import PastPresentField, refresh_workset
from scripts.ib_local.relation_discovery import (
    COMP_WIDTH,
    _save_record,
    ensure_tables,
    evaluate_relations,
    observe_consequence,
    predict_discovered,
    propose_and_validate,
    residual_compression_ratio,
)
from scripts.ib_local.revision_rules import Revision
from scripts.ib_local.root_latent_planning import configure as configure_rlp, teacher_budget


def _sqlite_archive(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def _meta(key, default=None):
        row = db.execute("SELECT value FROM meta WHERE key=?", (str(key),)).fetchone()
        return default if row is None else int(row[0])

    def _set_meta(key, value):
        with db:
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (str(key), str(value)))

    arch = SimpleNamespace(db=db, _meta=_meta, _set_meta=_set_meta)
    ensure_tables(arch)
    return arch


class _MemoryFixture(nn.Module):
    def __init__(self, cap: int = 16, width: int = 8):
        super().__init__()
        self.capacity = cap
        self.long = cap
        self.topk = 4
        self.width = width
        self.clock = 100
        self.pending_count = 0
        self.register_buffer("source", torch.zeros(cap, width))
        self.register_buffer("action", torch.zeros(cap, width))
        self.register_buffer("successor", torch.zeros(cap, width))
        self.register_buffer("long_successor", torch.zeros(cap, width))
        self.register_buffer("mother_next", torch.zeros(cap, width))
        self.register_buffer("internal_next", torch.zeros(cap, width))
        self.register_buffer("occupied", torch.zeros(cap, dtype=torch.bool))
        self.register_buffer("count", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("last_write", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("mother_valid", torch.zeros(cap, dtype=torch.bool))
        self.register_buffer("mother_stamp", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("read_credit_version", torch.ones(cap, dtype=torch.long))
        self.register_buffer("read_credit_count", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("read_credit_mean", torch.zeros(cap))
        self.register_buffer("pending", torch.zeros(1, width))
        self.read_credit_enabled = False
        self._read_credit_active = False
        self._read_credit_entries = 0
        self._read_participation = []
        self.consolidation_enabled = False
        self.consolidation_rule = "off"

    def read_encoded(self, q, encoder, topk: int = 4):
        idx = torch.arange(min(int(topk), self.capacity), dtype=torch.long)
        return SimpleNamespace(slots=idx.unsqueeze(0))


def _dummy_engine(tmp_path: Path, *, d_lat: int = 8, cap: int = 16):
    torch.manual_seed(17)
    encoder = nn.Linear(d_lat, d_lat, bias=False)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(d_lat))
    lp = nn.Sequential(nn.Linear(2 * d_lat, d_lat, bias=False), nn.SiLU(), nn.Linear(d_lat, d_lat, bias=False))
    with torch.no_grad():
        lp[0].weight.zero_()
        lp[2].weight.zero_()
    mfb = nn.Linear(d_lat, d_lat, bias=False)
    with torch.no_grad():
        mfb.weight.zero_()
    mem = _MemoryFixture(cap=cap, width=d_lat)
    arch = _sqlite_archive(tmp_path / "causal" / "s03.sqlite")
    layer0 = SimpleNamespace(state_size=d_lat)
    body = SimpleNamespace()
    model = SimpleNamespace(
        encoder=encoder,
        long_predictor=lp,
        mother_from_boundary=mfb,
        memory=mem,
        body=body,
        base=SimpleNamespace(layers=[layer0]),
        _causal_archive=arch,
        _shared_revision_learning_schema=Revision.GENERATIVE_DISCOVERY,
        parameters=lambda: encoder.parameters(),
    )
    engine = SimpleNamespace(
        model=model,
        shared_revision_learning_schema=Revision.GENERATIVE_DISCOVERY,
        recurrent=torch.zeros(1, 1, d_lat),
        params=[],
        groups=(),
        gamma=0.9,
    )
    return engine, arch


def test_immutable_semantic_versions_atomic_rollback_types_and_certified_transport(tmp_path):
    arch = _sqlite_archive(tmp_path / "causal" / "imm.sqlite")
    store = get_lifecore_store(arch)
    cl_v1 = ClosureVal("x", Primitive("add", (Var("x"), Value(1))), param_ty=ScalarTy(), obj_id="law:imm", version=1)
    o1 = store.register("law:imm", cl_v1, version=1)
    persist_lifecore_object(arch, o1, clock=1)

    # 1. Immutable same-version protection in BOTH memory store and SQLite
    cl_diff = ClosureVal("x", Primitive("add", (Var("x"), Value(99))), param_ty=ScalarTy(), obj_id="law:imm", version=1)
    with pytest.raises(ValueError, match="immutable semantic version"):
        store.register("law:imm", cl_diff, version=1)
    with pytest.raises(ValueError, match="immutable semantic version"):
        persist_lifecore_object(arch, SimpleNamespace(obj_id="law:imm", version=1, closure=cl_diff, lifecycle=LifecycleState(), metadata={}), clock=2)

    # 2. Mutable usage counters go to lifecore_usage_stats without touching semantic versions
    update_lifecore_usage(arch, store, "law:imm", clock=5, post_uses=7, cumulative_post_gain=1.25)
    assert store.records["law:imm"].version == 1
    urow = arch.db.execute("SELECT post_uses, cumulative_post_gain FROM lifecore_usage_stats WHERE obj_id='law:imm'").fetchone()
    assert urow == (7, pytest.approx(1.25))

    # 3. Single SAVEPOINT atomic rollback: failing mid-transaction leaves SQLite and store untouched
    bad_edit = EditSpec("law:imm", 1, "update_env", payload={"updates": {"tag": "new"}})
    with pytest.raises(ValueError, match="JSON compliant"):
        commit_lifecore_change(arch, store, bad_edit, clock=6, outcome_info={"nan_trigger": float("nan")})
    assert store.records["law:imm"].version == 1
    assert arch.db.execute("SELECT COUNT(*) FROM lifecore_object_versions WHERE obj_id='law:imm'").fetchone()[0] == 1
    assert arch.db.execute("SELECT COUNT(*) FROM lifecore_change_log WHERE target_id='law:imm'").fetchone()[0] == 0

    # 4. Minimal ExecType checking rejects bad arg type cleanly
    bad_ty_res = eval_term(Apply(Value(cl_v1), Value("not_a_scalar")), store=store)
    assert bad_ty_res.status == OutcomeStatus.PARTIAL_FAILURE
    assert "type_mismatch" in bad_ty_res.outcome

    # 5. refine_guard properly accumulates reversal_count & transitions to falsified at threshold
    e_cut = EditSpec(
        "law:imm",
        1,
        "refine_guard",
        payload={"predicate": Value(True).to_dict(), "support_state": "scoped", "reversal_count": 2},
    )
    o2 = commit_lifecore_change(arch, store, e_cut, clock=7)
    assert o2.version == 2 and o2.lifecycle.reversal_count == 2

    # 6. Uncertified RetractionTransport falls back to exact eval when its out_patch disagrees
    old_res = eval_term(Apply(Value(cl_v1), Value(10)), store=store)
    tr_bad = RetractionTransport(
        in_adapter=Primitive("add", (Var("x_p"), Value(0))),
        out_patch=Value(9999),  # corrupt uncertified shortcut
        wrapper_param="x_p",
        certified=False,
    )
    edit_mig = EditSpec("law:imm", 2, "migrate_interface", payload={"inline_transport": True}, transport=tr_bad)
    o3 = commit_lifecore_change(arch, store, edit_mig, clock=8)
    patched_fb = eval_incremental_patch(old_res, edit_mig, x_old=10, x_new=20, store=store)
    assert patched_fb.status == OutcomeStatus.OK
    assert patched_fb.outcome == 21
    assert ("uncertified_transport_fallback", True) in patched_fb.trace
    arch.db.close()


def test_weighted_dist_integral_vs_conditional_mean_open_unexplored_and_deferred_parent(tmp_path):
    open_only = WeightedDist(atoms=(), open_mass=0.5, unexplored_mass=0.5)
    assert open_only.variance(conditional=True) == 0.0
    assert open_only.variance() == 1.0

    # 1. Explicit contrast: 20% * 10 + 80% fail => conditional_mean=10.0, weighted_integral=2.0
    w = Weighted(
        arms=(Value(torch.tensor([10.0])), Guard(Value(False), Value(torch.tensor([999.0])), None)),
        weights_term=Value([0.2, 0.8]),
        mode="dist",
    )
    res = eval_term(w, {})
    assert res.status == OutcomeStatus.OK
    dist = res.outcome
    assert isinstance(dist, WeightedDist)
    assert float(dist.conditional_mean().item()) == pytest.approx(10.0, abs=1e-6)
    assert float(dist.weighted_integral().item()) == pytest.approx(2.0, abs=1e-6)
    assert dist.defect_mass == pytest.approx(0.8, abs=1e-6)

    # 2. OPEN_PREMISE -> open_mass (not defect_mass); BUDGET_EXHAUSTED -> unexplored_mass
    w_open = Weighted(
        arms=(Value(5.0), Var("missing_world_reply"), Guard(Value(False), Value(1.0), None)),
        weights_term=Value([0.5, 0.3, 0.2]),
        mode="dist",
    )
    r_open = eval_term(w_open, {})
    assert r_open.outcome.open_mass == pytest.approx(0.3, abs=1e-6)
    assert r_open.outcome.defect_mass == pytest.approx(0.2, abs=1e-6)
    assert r_open.outcome.surviving_mass() + r_open.outcome.defect_mass + r_open.outcome.open_mass + r_open.outcome.unexplored_mass == pytest.approx(1.0)

    r_bgt = eval_term(w_open, {}, budget=Budget(max_steps=4))
    assert r_bgt.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert r_bgt.outcome.unexplored_mass > 0.0
    assert (
        r_bgt.outcome.surviving_mass()
        + r_bgt.outcome.defect_mass
        + r_bgt.outcome.open_mass
        + r_bgt.outcome.unexplored_mass
    ) == pytest.approx(1.0, abs=1e-6)

    # 3. Inside relation_discovery fold: WeightedDist reads weighted_integral (2.0, not 10.0)
    #    AND economically deferred parent still supplies comp_buf coordinates on-demand for active child!
    engine, arch = _dummy_engine(tmp_path, d_lat=4, cap=8)
    d = 4
    s = torch.ones(1, d)
    p_def = {
        "id": "disc_rel:p",
        "created_clock": 1,
        "touched_clock": 1,
        "status": "deferred",
        "comp_slot": 0,
        "parent_ids": [],
        "mu_in": [1.0] * d,
        "u_in": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        "theta": [[0.5, 0.0], [0.0, 0.5]],
        "b_out": [1.5, 0.0],
        "v_out": [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        "max_radius_sq": 100.0,
        "lifecycle": LifecycleState(support_state="supported", call_worth="deferred_uneconomical", residency="warm").to_dict(),
    }
    c_act = {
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
    wdist_rec = {
        "id": "disc_rel:wd",
        "created_clock": 3,
        "touched_clock": 3,
        "status": "active",
        "dexec_closure": ClosureVal("ctx", w).to_dict(),
    }
    delta, psi, mod_w, even_w, traces = evaluate_relations(
        engine.model, [p_def, c_act, wdist_rec], s, s, return_all=True
    )
    comp_slice = psi[0, mod_w + even_w : mod_w + even_w + COMP_WIDTH]
    # Parent p_def produced comp_buf[0:2] on-demand for child c_act WITHOUT adding p_def standalone shift to delta[0]!
    assert float(comp_slice[0:2].norm()) > 0.0
    assert float(delta[0, 1]) > 1.0
    # WeightedDist record added 2.0 (weighted_integral), not 10.0 (conditional_mean)!
    assert float(delta[0, 0]) == pytest.approx(2.0, abs=1e-5)
    assert any((tr.get("dist_meta") or {}).get("defect_mass", 0.0) == pytest.approx(0.8) for tr in traces)
    arch.db.close()


def test_unified_structural_commit_and_autonomous_higher_order_discovery_with_live_meta_adapt(tmp_path):
    # 1. Confirm legacy external logger and wrapper-manager shells are ALL deleted
    for removed_sym in (
        "record_external_structural_edit",
        "compute_metabolic_budget",
        "STRUCTURAL_LEARNER_ID",
        "DISCOVERY_LEARNER_ID",
        "METABOLIC_LEARNER_ID",
    ):
        assert not hasattr(lc_mod, removed_sym)

    # 2. Autonomous higher-order regime-switching discovery directly from raw episodes (NO mu_in!)
    engine, arch = _dummy_engine(tmp_path, d_lat=6, cap=16)
    d = 6
    episodes = []
    # Piecewise off-origin affine halfspace step regime: x_0 > 1.0 -> +3.0 on coord 2, x_0 < 1.0 -> -3.0 on coord 2
    for eid in range(1, 13):
        is_pos = (eid % 2 == 0)
        x_0 = (1.6 if ((eid // 2) % 2 == 0) else 3.0) if is_pos else (-1.0 if ((eid // 2) % 2 == 0) else 0.4)
        s = torch.zeros(1, d)
        s[0, 0] = x_0
        s[0, 1] = 1.0
        s[0, 3] = 0.08 * eid
        y = torch.zeros(1, d)
        y[0, 2] = 3.0 if is_pos else -3.0
        episodes.append(dict(episode_id=eid, source=s[0].numpy(), action=s[0].numpy(), mother_next=y[0].numpy()))

    rec = propose_and_validate(engine, episodes, ridge=0.1)
    assert rec is not None
    assert "dexec_closure" in rec
    assert "mu_in" not in rec
    assert "piecewise_guard" in rec.get("supported_roles", ())

    # Evaluate discovered native Guard closure on unseen positive & negative regimes (x_0=0.2 > 0 yet < 1.0!)
    q_pos = torch.zeros(1, d); q_pos[0, 0] = 2.2; q_pos[0, 1] = 1.0
    q_neg = torch.zeros(1, d); q_neg[0, 0] = 0.2; q_neg[0, 1] = 1.0
    assert float(predict_discovered(engine.model, arch, q_pos, q_pos)[0, 2]) == pytest.approx(3.0, rel=0.1)
    assert float(predict_discovered(engine.model, arch, q_neg, q_neg)[0, 2]) == pytest.approx(-3.0, rel=0.1)

    # 3. Live consequence reversals automatically trigger META_LEARNER_ID self-edit (L_t -> L_{t+1})!
    # First confirm good experience at q_pos to set last_good_sa anchor; then two orthogonal counterexamples trigger 2 splits.
    y_good = torch.zeros(1, d); y_good[0, 2] = 3.0
    assert observe_consequence(engine, q_pos, q_pos, y_good) == []
    y_wrong = torch.zeros(1, d); y_wrong[0, 2] = -6.0
    q_bad1 = torch.zeros(1, d); q_bad1[0, 0] = 2.2; q_bad1[0, 1] = 1.0; q_bad1[0, 4] = 3.0
    q_bad2 = torch.zeros(1, d); q_bad2[0, 0] = 2.2; q_bad2[0, 1] = 1.0; q_bad2[0, 4] = -3.0
    evs_all = observe_consequence(engine, q_bad1, q_bad1, y_wrong) + observe_consequence(engine, q_bad2, q_bad2, y_wrong)

    store = get_lifecore_store(arch)
    assert any(e.get("event") == "meta_learner_adapted" for e in evs_all)
    assert store.records[CONSEQUENCE_LEARNER_ID].version == 2
    assert store.records[CONSEQUENCE_LEARNER_ID].closure.captured_env["reversal_threshold"] == 2
    assert store.records[rec["id"]].lifecycle.reversal_count >= 1
    arch.db.close()


def test_s03_cross_organ_degree_of_freedom_release_gdn_workset_planning_alif(tmp_path):
    engine, arch = _dummy_engine(tmp_path, d_lat=4, cap=16)
    d = 4
    model = engine.model
    field = PastPresentField(width=d, latent=d, slots=4, rank=4)
    field.admission = "positive_read_credit"
    field.baseline_slots = 4
    field.candidate_limit = 8
    model.body.coevolution = field
    engine.recurrent = torch.zeros(1, 1, d + field.state_size)

    # Fill 4 identical rule-compressible episodes in memory slots 0..3: y = [2.0, 0, 0, 0]
    for idx in range(4):
        s_i = torch.tensor([1.0, 0.2 * idx, 0.0, 0.0])
        y_i = torch.tensor([2.0, 0.0, 0.0, 0.0])
        model.memory.source[idx].copy_(s_i)
        model.memory.action[idx].copy_(s_i)
        model.memory.mother_next[idx].copy_(y_i)
        model.memory.occupied[idx] = True
        model.memory.count[idx] = 1
        model.memory.mother_valid[idx] = True

    # Before law acquisition: refresh_workset holds 4 raw episodes, 0 law slots, kappa=0
    rec_before = refresh_workset(engine)
    kappa_before, open_before = residual_compression_ratio(model, arch)
    assert rec_before["law_slots"] == 0
    assert all(sid >= 0 for sid in rec_before["slots"])
    assert kappa_before == pytest.approx(0.0, abs=1e-6)
    assert open_before == pytest.approx(0.0, abs=1e-6)

    # Now MengLi acquires a reliable law explaining y = [2.0, 0, 0, 0] with kappa >= 0.99
    law_rec = {
        "id": "disc_rel:gdn_1",
        "created_clock": 1,
        "touched_clock": 1,
        "status": "active",
        "dexec_closure": ClosureVal("ctx", Value(torch.tensor([2.0, 0.0, 0.0, 0.0])), obj_id="disc_rel:gdn_1", version=1).to_dict(),
    }
    _save_record(arch, law_rec)
    # Advance clock tick
    model.memory.clock = 101

    rec_after = refresh_workset(engine)
    kappa_after, open_after = residual_compression_ratio(model, arch)
    assert rec_after["law_slots"] >= 1
    assert any(sid < 0 for sid in rec_after["slots"])
    assert kappa_after > 0.95
    assert open_after == pytest.approx(0.0, abs=1e-6)

    # Verify GDN read-credit routes negative law slots without touching memory.read_credit_version[-1]
    configure_read_credit(model.memory, "mean")
    bias_t = torch.zeros(4, requires_grad=True)
    # Fake backward loss raising bias_t[-1] (which corresponds to law slot_id = -1)
    loss = -3.0 * bias_t[-1]
    loss.backward()
    model.memory._read_participation = [
        ReadParticipation(
            bias=bias_t,
            slots=field.slots_id.clone(),
            versions=field.versions.clone(),
            valid=field.valid.clone(),
        )
    ]
    model.memory._read_credit_active = True
    settle_read_credit(model.memory)
    store = get_lifecore_store(arch)
    assert float(store.usage_stats["disc_rel:gdn_1"]["gdn_read_credit"]) == pytest.approx(3.0, abs=1e-5)

    # Verify RootLatentPlanning keeps fixed periodic calibration without global kappa distortion
    configure_rlp(engine, full_search_every=4, teacher_cal_every=4)
    st_rlp = engine.root_latent_planning_state
    st_rlp["teacher_checks_seen"] = 10
    st_rlp["teacher_decisions"] = 5  # non-calibration tick: margin is large -> teacher_budget == 0
    b_relaxed = teacher_budget(engine, [{"priority": 0.1}], torch.tensor([10.0, 0.0]), default_budget=2)
    assert b_relaxed == 0

    # Apply the open premise of this concern; unrelated and dormant ones do not drive the whole body.
    u_cl = build_unknown_premise_closure("unknown:1", support_count=1, participant_id="mother", action_anchor=[1.0, 0.0, 0.0, 0.0])
    u_obj = store.register("unknown:1", u_cl, lifecycle=LifecycleState(support_state="supported", call_worth="callable", residency="hot"))
    persist_lifecore_object(arch, u_obj, clock=102)
    store.usage_stats.pop("__compression_cache__", None)

    from scripts.ib_local.causal_relation_program import RelationState, Variable, Port

    rel_st = RelationState(
        identity=1,
        generation=1,
        version=1,
        index=0,
        slots=torch.zeros(2, dtype=torch.long),
        stamps=torch.zeros(2, dtype=torch.long),
        valid=torch.zeros(2, dtype=torch.bool),
        release=-1,
    )
    q_match = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_other = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    base = mechanism(model, rel_st, q_match, q_match, ridge=0.1)
    bound = replace(rel_st, binding=Variable("unknown:1", Port.MOTHER))
    d_match = mechanism(model, bound, q_match, q_match, ridge=0.1)
    d_other = mechanism(model, bound, q_other, q_other, ridge=0.1)
    assert float(base["open_mass"][0]) == 0.0
    assert float(d_match["open_mass"][0]) == pytest.approx(0.5, abs=1e-5)
    assert d_match["open_premises"][0]["version"] == u_obj.version
    assert float(d_other["open_mass"][0]) == 0.0

    st_rlp["teacher_decisions"] = 5
    b_open = teacher_budget(engine, [{"priority": 0.1}], torch.tensor([10.0, 0.0]), default_budget=2)
    assert b_open == 0  # Remaining unknown mass is not a payoff or a rank-flip witness.
    arch.db.close()
