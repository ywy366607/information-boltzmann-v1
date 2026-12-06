"""Tests for R3: 6-op D_exec rewrite palette, reusable combinators, 5-way counterexamples, and shared lineage."""
from __future__ import annotations

import json
import sys
from dataclasses import replace

import pytest
import torch

from scripts.ib_local import native_retention_feedback, navigation_read_credit, relation_discovery as rd
from scripts.ib_local.body_weight_update import step_optimizer
from scripts.ib_local.causal_archive import attach_archive
from scripts.ib_local.lifecore_change import (
    causal_lineage_scope,
    commit_lifecore_change,
    ensure_lifecore_change_tables,
    get_lifecore_store,
)
from scripts.ib_local.lifecore_exec import (
    Apply,
    ClosureVal,
    EditSpec,
    Lambda,
    OutcomeStatus,
    Pair,
    PortValTy,
    Primitive,
    Value,
    Var,
    VersionRef,
    eval_term,
)
from scripts.ib_local.native_retention_feedback import configure as configure_retention_feedback
from scripts.ib_local.navigation_read_credit import configure_read_credit


def _ctx_law(scale_vec: torch.Tensor, *, use_source: bool = False):
    if use_source:
        return ClosureVal(
            param="ctx",
            body=Primitive(
                "mul",
                (Primitive("ctx_field", (Var("ctx"), Value("source_enc"))), Value(scale_vec.detach().cpu())),
            ),
            param_ty=PortValTy(port="ctx"),
        )
    return ClosureVal(
        param="ctx",
        body=Value(scale_vec.detach().cpu()),
        param_ty=PortValTy(port="ctx"),
    )


def test_r3_six_rewrite_operators_and_reusable_combinator(tmp_path):
    from test_causal_relation_program import configured

    assert rd.REWRITE_OPERATORS == (
        "compose",
        "abstract",
        "apply",
        "refine_guard",
        "replace_subterm",
        "extend_interface",
    )

    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()
    store = get_lifecore_store(archive)

    d = int(e.model.encoder.weight.shape[0])
    v1 = torch.full((1, d), 1.0)
    v2 = torch.full((1, d), -2.0)
    v3 = torch.full((1, d), 3.0)
    v4 = torch.full((1, d), -4.0)
    rd.register_dexec_law(archive, "disc_rel:1", _ctx_law(v1), created_clock=1)
    rd.register_dexec_law(archive, "disc_rel:2", _ctx_law(v2), created_clock=1)
    rd.register_dexec_law(archive, "disc_rel:3", _ctx_law(v3), created_clock=1)
    rd.register_dexec_law(archive, "disc_rel:4", _ctx_law(v4), created_clock=1)
    store = get_lifecore_store(archive, force_reload=True)

    # Abstract reusable higher-order combinator H over first latent dim >= 0
    center = [0.0] * (2 * d)
    normal = [0.0] * (2 * d)
    normal[0] = 1.0
    comb_cl = rd.rw_abstract(center, normal, mode="guard")
    comb_obj = rd.register_combinator(archive, store, comb_cl, clock=2)
    assert comb_obj.obj_id.startswith("lifecore:comb:")
    comb_ref = VersionRef(comb_obj.obj_id, 1, "tracking")

    # Apply the SAME H to (disc_rel:1, disc_rel:2) -> disc_rel:5
    app_12 = rd.rw_apply(
        comb_ref,
        Value(VersionRef("disc_rel:1", 1, "tracking")),
        Value(VersionRef("disc_rel:2", 1, "tracking")),
    )
    rd.register_dexec_law(archive, "disc_rel:5", app_12, created_clock=3)

    # Apply the SAME H to a distinct pair (disc_rel:3, disc_rel:4) -> disc_rel:6
    app_34 = rd.rw_apply(
        comb_ref,
        Value(VersionRef("disc_rel:3", 1, "tracking")),
        Value(VersionRef("disc_rel:4", 1, "tracking")),
    )
    rd.register_dexec_law(archive, "disc_rel:6", app_34, created_clock=4)
    store = get_lifecore_store(archive, force_reload=True)

    s_pos = torch.ones(1, d)
    s_neg = -torch.ones(1, d)
    a_zero = torch.zeros(1, d)
    out5_pos = rd.evaluate_single_law(e.model, store, store.records["disc_rel:5"], s_pos, a_zero)
    out5_neg = rd.evaluate_single_law(e.model, store, store.records["disc_rel:5"], s_neg, a_zero)
    out6_pos = rd.evaluate_single_law(e.model, store, store.records["disc_rel:6"], s_pos, a_zero)
    out6_neg = rd.evaluate_single_law(e.model, store, store.records["disc_rel:6"], s_neg, a_zero)
    torch.testing.assert_close(out5_pos, v1)
    torch.testing.assert_close(out5_neg, v2)
    torch.testing.assert_close(out6_pos, v3)
    torch.testing.assert_close(out6_neg, v4)

    # Counterexample / revision editing H itself (flip branches v1 -> v2) propagates automatically to BOTH disc_rel:5 & disc_rel:6
    flipped_comb = rd.rw_abstract(center, [-x for x in normal], mode="guard")
    edit_comb = EditSpec(
        target_id=comb_obj.obj_id,
        source_version=1,
        edit_kind="replace_body",
        payload={"body": flipped_comb.body.to_dict()},
    )
    commit_lifecore_change(archive, store, edit_comb, clock=5)
    out5_pos_v2 = rd.evaluate_single_law(e.model, store, store.records["disc_rel:5"], s_pos, a_zero)
    out6_pos_v2 = rd.evaluate_single_law(e.model, store, store.records["disc_rel:6"], s_pos, a_zero)
    torch.testing.assert_close(out5_pos_v2, v2)
    torch.testing.assert_close(out6_pos_v2, v4)

    # Also verify serial rw_abstract(mode='serial') & rw_compose execution
    serial_comb = rd.rw_abstract(center, normal, mode="serial")
    f_ser = ClosureVal(param="ctx", body=Value(torch.tensor([[1.0, 2.0]])))
    g_ser = ClosureVal(
        param="pair_arg",
        body=Primitive("add", (Value(torch.tensor([[10.0, 20.0]])), Primitive("outcome_vec", (Pair(Var("pair_arg"), Value(0)),)))),
    )
    # Pair(ctx, f_out) -> extract right project index 1 in g
    from scripts.ib_local.lifecore_exec import Project
    g_ser2 = ClosureVal(
        param="pair_arg",
        body=Primitive("add", (Project(Var("pair_arg"), 1), Value(torch.tensor([[10.0, 20.0]])))),
    )
    ser_res = eval_term(Apply(Apply(Value(serial_comb), Pair(Value(f_ser), Value(g_ser2))), Value({"k": 1})), {})
    assert ser_res.status == OutcomeStatus.OK
    torch.testing.assert_close(ser_res.outcome, torch.tensor([[11.0, 22.0]]))

    comp_cl = rd.rw_compose(
        Value(VersionRef("disc_rel:1", 1, "tracking")),
        Value(VersionRef("disc_rel:3", 1, "tracking")),
    )
    comp_res = eval_term(Apply(Value(comp_cl), Value({"source_enc": s_pos})), {}, store=store)
    assert comp_res.status == OutcomeStatus.OK
    torch.testing.assert_close(comp_res.outcome, v1 + v3)
    archive.close()


def test_r3_propose_from_dexec_grammar_discovers_and_persists_combinator(tmp_path):
    from test_causal_relation_program import configured

    torch.manual_seed(42)
    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()

    # Use canonical non-interfering basis weights and context-varying disc_rel:1 / disc_rel:2
    raw_dim = e.model.encoder.weight.shape[1]
    lat_dim = e.model.encoder.weight.shape[0]
    eye_scale_a = torch.full((1, lat_dim), 2.5)
    eye_scale_b = torch.full((1, lat_dim), -2.5)
    # Set up laws as deferred so r_net sees full residual for discovery, yet callable in store.records
    from scripts.ib_local.lifecore_exec import LifecycleState
    rd.register_dexec_law(
        archive,
        None,
        _ctx_law(eye_scale_a, use_source=True),
        lifecycle=LifecycleState(support_state="supported", call_worth="deferred_uneconomical", residency="hot"),
        created_clock=1,
    )
    rd.register_dexec_law(
        archive,
        None,
        _ctx_law(eye_scale_b, use_source=True),
        lifecycle=LifecycleState(support_state="supported", call_worth="deferred_uneconomical", residency="hot"),
        created_clock=1,
    )
    store = get_lifecore_store(archive, force_reload=True)
    # Mark disc_rel:1/2 callable inside store for candidate generation, keeping metadata deferred in records if desired,
    # OR build episodes aligned to piecewise (+2.5 * s_enc vs -2.5 * s_enc) so constant/SVD cannot beat exact combinator.
    for oid in ("disc_rel:1", "disc_rel:2"):
        obj = store.records[oid]
        store.records[oid] = replace(obj, lifecycle=replace(obj.lifecycle, call_worth="callable"))

    # Build 16 episodes with clean dim-0 margin (+/-3.0) and varying dims 1..7 so flat constants fail
    episodes = []
    w_enc = e.model.encoder.weight.detach()
    b_enc = e.model.encoder.bias.detach() if e.model.encoder.bias is not None else 0.0
    for i in range(16):
        sign0 = 3.0 if (i % 2 == 0) else -3.0
        rest = 0.8 * torch.randn(lat_dim - 1)
        enc_s = torch.cat((torch.tensor([sign0]), rest)).unsqueeze(0)
        s_raw = torch.linalg.lstsq(w_enc, (enc_s - b_enc).T).solution.T
        a_raw = torch.zeros(1, raw_dim)
        with torch.no_grad():
            enc_s_chk = e.model.encoder(s_raw)
            prior = rd._body_mother_prior(e.model, enc_s_chk, e.model.encoder(a_raw))
            target_shift = (2.5 * enc_s_chk) if sign0 >= 0.0 else (-2.5 * enc_s_chk)
            target_enc = prior + target_shift
            y_raw = torch.linalg.lstsq(w_enc, (target_enc - b_enc).T).solution.T
        episodes.append(
            {
                "episode_id": 100 + i,
                "source": s_raw.squeeze(0),
                "action": a_raw.squeeze(0),
                "mother_next": y_raw.squeeze(0),
            }
        )

    assert len([k for k in store.records if k.startswith("lifecore:comb:")]) == 0
    rec = rd.propose_and_validate(e, episodes=episodes)
    assert rec is not None
    assert rec["grammar_kind"] == "higher_order_combinator"
    comb_rows = archive.db.execute(
        "SELECT obj_id FROM lifecore_object_versions WHERE is_head=1 AND obj_id LIKE 'lifecore:comb:%'"
    ).fetchall()
    assert len(comb_rows) == 1
    assert rec["combinator_id"] == comb_rows[0][0]

    # Reuse persisted combinator on a distinct law pair without re-abstracting
    comb_ref = VersionRef(rec["combinator_id"], 1, "tracking")
    v_a = torch.full((1, lat_dim), 5.0)
    v_b = torch.full((1, lat_dim), -5.0)
    r3 = rd.register_dexec_law(archive, None, _ctx_law(v_a), created_clock=2)
    r4 = rd.register_dexec_law(archive, None, _ctx_law(v_b), created_clock=2)
    reused_cl = rd.rw_apply(
        comb_ref,
        Value(VersionRef(r3["id"], 1, "tracking")),
        Value(VersionRef(r4["id"], 1, "tracking")),
    )
    store2 = get_lifecore_store(archive, force_reload=True)
    res_hi = eval_term(Apply(Value(reused_cl), Value({"source_enc": torch.tensor([[3.0] + [0.0] * (lat_dim - 1)]), "action_enc": torch.zeros(1, lat_dim)})), {}, store=store2)
    res_lo = eval_term(Apply(Value(reused_cl), Value({"source_enc": torch.tensor([[-3.0] + [0.0] * (lat_dim - 1)]), "action_enc": torch.zeros(1, lat_dim)})), {}, store=store2)
    assert res_hi.status == OutcomeStatus.OK and torch.allclose(res_hi.outcome, v_a)
    assert res_lo.status == OutcomeStatus.OK and torch.allclose(res_lo.outcome, v_b)
    archive.close()


def test_r3_extend_interface_no_fabricated_defaults(tmp_path):
    from test_causal_relation_program import configured

    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()

    base_shift = torch.tensor([[1.0, 2.0]])
    alt_shift = torch.tensor([[9.0, 9.0]])
    rd.register_dexec_law(archive, "disc_rel:1", _ctx_law(base_shift), created_clock=1)
    store = get_lifecore_store(archive, force_reload=True)

    ext_cl, transport = rd.rw_extend_interface(
        VersionRef("disc_rel:1", 1, "pinned"),
        "recipient_vec",
        center=[0.0, 0.0],
        normal=[1.0, 0.0],
        alt_term=Value(alt_shift),
        version=2,
    )
    assert transport.certified is True

    # Present extra observable selects alt_shift vs base_shift
    res_hi = eval_term(Apply(Value(ext_cl), Value({"recipient_vec": torch.tensor([[1.0, 0.0]])})), {}, store=store)
    res_lo = eval_term(Apply(Value(ext_cl), Value({"recipient_vec": torch.tensor([[-1.0, 0.0]])})), {}, store=store)
    assert res_hi.status == OutcomeStatus.OK and torch.allclose(res_hi.outcome, alt_shift)
    assert res_lo.status == OutcomeStatus.OK and torch.allclose(res_lo.outcome, base_shift)

    # Absent historical field suspends as OPEN_PREMISE — never fabricates default zero!
    res_missing = eval_term(Apply(Value(ext_cl), Value({"source_enc": torch.zeros(1, 8)})), {}, store=store)
    assert res_missing.status == OutcomeStatus.OPEN_PREMISE
    assert res_missing.continuation.waiting_var == "missing_obs:recipient_vec"
    assert res_missing.continuation.waiting_port == "obs:recipient_vec"
    archive.close()


def test_r3_five_way_counterexample_disposition(tmp_path):
    from test_causal_relation_program import configured

    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()
    rd.register_dexec_law(archive, "disc_rel:1", _ctx_law(torch.ones(1, 8)), created_clock=1)
    store = get_lifecore_store(archive, force_reload=True)

    sa_g = torch.tensor([1.0, 0.0, 0.0, 0.0])
    sa_b = torch.tensor([-1.0, 0.0, 0.0, 0.0])

    # 1. modeled_noise
    d1 = rd.classify_counterexample_disposition("disc_rel:1", 1, sa_g, sa_b, err_bad=0.1, noise_scale=0.1)
    assert d1["disposition"] == "modeled_noise" and d1["edit"] is None

    # 2. narrow_scope (sa separable, single counterexample)
    d2 = rd.classify_counterexample_disposition("disc_rel:1", 1, sa_g, sa_b, err_bad=2.0, noise_scale=0.1)
    assert d2["disposition"] == "narrow_scope" and d2["edit"].edit_kind == "narrow_scope"

    # 3. split_structure (sa separable + sufficient support + opposite shifts)
    d3 = rd.classify_counterexample_disposition(
        "disc_rel:1",
        1,
        sa_g,
        sa_b,
        err_bad=2.0,
        noise_scale=0.1,
        support_good=3,
        support_bad=3,
        shift_good=torch.tensor([1.0, 0.0]),
        shift_bad=torch.tensor([-1.0, 0.0]),
    )
    assert d3["disposition"] == "split_structure" and d3["edit"].edit_kind == "replace_body"

    # 4. extend_condition (inseparable in [s,a], separable by present extra observable -> V10 transport)
    d4 = rd.classify_counterexample_disposition(
        "disc_rel:1",
        1,
        sa_g,
        sa_g.clone(),
        err_bad=2.0,
        noise_scale=0.1,
        extra_obs_good={"recipient_id": torch.tensor([1.0, 0.0])},
        extra_obs_bad={"recipient_id": torch.tensor([-1.0, 0.0])},
        shift_bad=torch.tensor([-0.5, 0.0]),
    )
    assert d4["disposition"] == "extend_condition"
    assert d4["edit"].transport is not None and d4["edit"].transport.certified is True
    committed = commit_lifecore_change(archive, store, d4["edit"], clock=10)
    assert committed.version == 2

    # 5a. emit_open_premise when inseparable everywhere and inquiry_budget=True
    d5a = rd.classify_counterexample_disposition(
        "disc_rel:1", 2, sa_g, sa_g.clone(), err_bad=2.0, noise_scale=0.1, inquiry_budget=True,
    )
    assert d5a["disposition"] == "emit_open_premise"
    assert d5a["continuation"] is not None
    assert d5a["continuation"].waiting_port == "external:observation"
    assert d5a["continuation"].reason == OutcomeStatus.OPEN_PREMISE

    # 5b. defer when inquiry_budget=False
    d5b = rd.classify_counterexample_disposition(
        "disc_rel:1", 2, sa_g, sa_g.clone(), err_bad=2.0, noise_scale=0.1, inquiry_budget=False,
    )
    assert d5b["disposition"] == "defer" and d5b["edit"] is None and d5b["continuation"] is None
    archive.close()


def test_r3_shared_causal_lineage_preserves_independent_plasticity(tmp_path):
    from test_native_retention_feedback import body as coevolving_body

    torch.manual_seed(55)
    e = coevolving_body("apply")
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()
    rd.register_dexec_law(archive, None, _ctx_law(torch.ones(1, 8)), created_clock=1)
    store = get_lifecore_store(archive, force_reload=True)

    # Wire optimizer + read credit + retention feedback (coevolution utility already configured by coevolving_body)
    opt = torch.optim.SGD(e.model.parameters(), lr=1e-2)
    e.optimizer = opt
    object.__setattr__(e.model.memory, "_lifecore_store_ref", store)
    object.__setattr__(e.model.memory, "_lifecore_archive_ref", archive)
    configure_read_credit(e.model.memory, "mean")
    base_lr = e.optimizer.param_groups[0]["lr"]

    # Matched out-of-scope baseline credit delta check
    from scripts.ib_local.navigation_read_credit import ReadParticipation
    m = e.model.memory
    law_slot = -int(store.uid_by_obj["disc_rel:1"])
    bias0 = torch.zeros((1, 2), dtype=torch.float32, requires_grad=True)
    (bias0 * torch.tensor([[0.5, -0.3]])).sum().backward()
    m._read_participation.append(
        ReadParticipation(
            slots=torch.tensor([[law_slot, 0]], dtype=torch.long),
            versions=torch.tensor([[1, int(m.read_credit_version[0])]], dtype=torch.long),
            valid=torch.tensor([[True, True]]),
            bias=bias0,
        )
    )
    m._lifecore_law_slot_map = {law_slot: "disc_rel:1"}
    navigation_read_credit.settle_read_credit(m)
    ctrl_credit = float(store.usage_stats["disc_rel:1"]["gdn_read_credit"])

    bias = torch.zeros((1, 2), dtype=torch.float32, requires_grad=True)
    loss = (bias * torch.tensor([[0.5, -0.3]])).sum()
    loss.backward()
    m._read_participation.append(
        ReadParticipation(
            slots=torch.tensor([[law_slot, 0]], dtype=torch.long),
            versions=torch.tensor([[1, int(m.read_credit_version[0])]], dtype=torch.long),
            valid=torch.tensor([[True, True]]),
            bias=bias,
        )
    )

    with causal_lineage_scope(e, experience_id="exp:42", participating_versions=(("disc_rel:1", 1),)):
        # 1. Continuous optimizer update
        p0 = next(p for p in e.model.parameters() if p.requires_grad)
        (p0.square().sum()).backward()
        step_optimizer(e)
        assert e.optimizer.param_groups[0]["lr"] == base_lr  # independent plasticity preserved

        # 2. GDN read credit settlement
        navigation_read_credit.settle_read_credit(m)

        # 3. Retention feedback settlement
        native_retention_feedback.settle(
            e,
            {
                "retention_feedback": {
                    "mode": "apply",
                    "settled": False,
                    "observations": [{"slot": law_slot, "version": 1, "benefit": 0.25}],
                }
            },
        )

        # 4. Discrete lifecore edit commit
        edit = EditSpec(
            target_id="disc_rel:1",
            source_version=1,
            edit_kind="update_lifecycle",
            payload={"support_state": "supported", "call_worth": "callable", "residency": "hot"},
        )
        commit_lifecore_change(archive, store, edit, clock=12)

    lineage = getattr(e.model, "_causal_lineage", [])
    kinds = [item["kind"] for item in lineage]
    assert kinds == ["continuous_optimizer", "gdn_read_credit", "retention_feedback", "discrete_edit"]
    assert all(item["experience_id"] == "exp:42" for item in lineage)
    assert all(item["participating_versions"] == [("disc_rel:1", 1)] for item in lineage)
    # In-scope read credit increment matches out-of-scope control delta exactly
    assert float(store.usage_stats["disc_rel:1"]["gdn_read_credit"]) == pytest.approx(2.0 * ctrl_credit, abs=1e-6)
    assert store.usage_stats["disc_rel:1"]["last_experience_id"] == "exp:42"
    row = archive.db.execute(
        "SELECT outcome_json FROM lifecore_change_log WHERE target_id='disc_rel:1' ORDER BY seq DESC LIMIT 1"
    ).fetchone()
    assert row is not None and json.loads(row[0])["experience_id"] == "exp:42"
    archive.close()
