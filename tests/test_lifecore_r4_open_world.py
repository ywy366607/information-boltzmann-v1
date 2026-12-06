"""Verification suite for R4: V10-V13 Open Interfaces, Protocol Learning, Resumable Plans, Unified Comparison."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ib_local.event_world_ledger import EventWorldStore, ParticipantObject, WorldEvent
from scripts.ib_local.lifecore_exec import (
    Apply,
    ContinuationVal,
    OutcomeStatus,
    Value,
    WeightedDist,
    eval_term,
    resume,
    value_from_dict,
    value_to_dict,
)
from scripts.ib_local.lifecore_open_world import (
    OpenInterfaceSchema,
    OpenPortSpec,
    PlanCommitment,
    ProtocolTransitionCarrier,
    build_interface_from_world,
    can_dispatch_port,
    compare_open_candidates,
    discover_ports_from_events,
    plan_finish,
    plan_step,
    query_archive_readonly,
    query_book_port,
    reroute_or_defer_commitment,
    wrap_protocol_closure,
)
from scripts.ib_local.three_tier_gate import decide_tier, record_distillation_residual, record_local_veto
from scripts.ib_local.world_books import WorldBooks


def test_r4_v10_dynamic_port_discovery_and_membrane_auth():
    store = EventWorldStore()
    store.register_object(
        ParticipantObject(
            object_id="mother",
            label="妈妈",
            description="caregiver",
            presence="present",
            capabilities=("reply", "teach"),
        )
    )
    schema = build_interface_from_world(store)
    assert schema.port("world:mother") is not None
    assert schema.port("world:teacher") is None

    ev_new = WorldEvent(
        event_id="ev:1",
        producer_id="teacher",
        addressee_ids=("mengli",),
        audience_scope="direct",
        payload_bytes=b"hello new port",
        metadata={"offered_ops": ["teach", "read"], "discovered_ports": ["tool:lexicon"]},
    )
    schema = discover_ports_from_events(schema, [ev_new])
    assert schema.port("world:teacher") is not None
    assert "teach" in schema.port("world:teacher").capabilities
    assert schema.port("tool:lexicon") is not None

    ev_down = WorldEvent(
        event_id="ev:2",
        producer_id="mother",
        addressee_ids=("mengli",),
        audience_scope="direct",
        payload_bytes=b"",
        metadata={"http_status": 502},
    )
    schema = discover_ports_from_events(schema, [ev_down])
    assert schema.port("world:mother").presence == "away"

    ok, reason = can_dispatch_port(schema, "world:mother", "contact")
    assert not ok and reason == "port_away"

    ok_t, _ = can_dispatch_port(schema, "world:teacher", "teach", authorized_ports={"world:teacher"})
    assert ok_t

    ok_denied, reason_d = can_dispatch_port(schema, "world:teacher", "teach", authorized_ports={"world:books"})
    assert not ok_denied and reason_d == "membrane_scope_denied"

    ro_schema = schema.with_port(
        OpenPortSpec(port_id="archive:sqlite", label="Archive", kind="archive", read_only=True, boundary_side="archive")
    )
    ok_mut, reason_mut = can_dispatch_port(ro_schema, "archive:sqlite", "delete")
    assert not ok_mut and reason_mut == "read_only_violation"


def test_r4_v10_readonly_archive_and_book_ports(tmp_path, monkeypatch):
    from tests.test_shared_event_consequence import routed_body

    torch.set_num_threads(1)
    torch.manual_seed(718)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        res = query_archive_readonly(archive, "SELECT count(*) AS n FROM episodes")
        assert res["ok"] is True
        assert res["columns"] == ["n"]
        assert len(res["rows"]) == 1

        with pytest.raises(PermissionError):
            query_archive_readonly(archive, "DELETE FROM episodes")
        with pytest.raises(PermissionError):
            query_archive_readonly(archive, "SELECT 1; DROP TABLE episodes")
        with pytest.raises(PermissionError):
            query_archive_readonly(archive, "PRAGMA writable_schema=ON")

        en_path = tmp_path / "en_corpus.txt"
        zh_path = tmp_path / "zh_corpus.txt"
        en_path.write_bytes(b"calm water stone\nbright river boat\n" * 80)
        zh_path.write_bytes("静水石头\n明亮小船\n".encode("utf-8") * 120)
        books = WorldBooks(
            base=tmp_path,
            english_corpus=str(en_path),
            chinese_corpus=str(zh_path),
        )
        r_res = query_book_port(books, "read", response_bytes=64, holdout_bytes=16, source="text")
        assert r_res["ok"] is True and r_res["bytes_len"] > 0

        n_res = query_book_port(books, "navigate", query_bytes=b"river", response_bytes=64, holdout_bytes=16)
        assert n_res["ok"] is True and n_res["bytes_len"] > 0

        with pytest.raises(PermissionError):
            query_book_port(books, "overwrite", query_bytes=b"x")
    finally:
        archive.close()


def test_r4_v11_protocol_learning_unexplored_mass_and_closure_roundtrip():
    proto = ProtocolTransitionCarrier(prior_alpha=1.0)
    untried = proto.predict("idle", "world:new_sensor", "sense")
    assert isinstance(untried, WeightedDist)
    assert untried.unexplored_mass == pytest.approx(1.0)
    assert untried.defect_mass == pytest.approx(0.0)
    assert untried.surviving_mass() == pytest.approx(0.0)

    proto.observe_book_io(state="idle", op="read", query_bytes=b"leaf", response_bytes=b"calm river leaf", source="text")
    proto.observe_book_io(state="idle", op="read", query_bytes=b"stone", response_bytes=b"quiet stone", source="text")
    proto.observe(state="idle", port_id="world:books", op="read", next_state="empty", ok=False, outcome_kind="empty")

    dist = proto.predict("idle", "world:books", "read")
    assert dist.surviving_mass() > 0.0
    assert dist.defect_mass > 0.0
    assert dist.unexplored_mass > 0.0
    assert dist.surviving_mass() + dist.defect_mass + dist.unexplored_mass == pytest.approx(1.0)

    ev_502 = WorldEvent(
        event_id="ev:502",
        producer_id="mother",
        addressee_ids=("mengli",),
        audience_scope="direct",
        payload_bytes=b"",
        metadata={"http_status": 502},
    )
    proto.observe_world_event(ev_502, state="listening")
    d_502 = proto.predict("listening", "world:mother", "publish")
    assert d_502.defect_mass == pytest.approx(0.5)
    assert d_502.unexplored_mass == pytest.approx(0.5)

    closure = wrap_protocol_closure(proto, "world:books", "read")
    restored = value_from_dict(value_to_dict(closure))
    eval_res = eval_term(Apply(Value(restored), Value("idle")), {})
    assert eval_res.status == OutcomeStatus.OK
    assert isinstance(eval_res.outcome, WeightedDist)
    assert eval_res.outcome.surviving_mass() == pytest.approx(dist.surviving_mass())
    assert eval_res.outcome.defect_mass == pytest.approx(dist.defect_mass)
    assert eval_res.outcome.unexplored_mass == pytest.approx(dist.unexplored_mass)


def test_r4_v12_resumable_plan_reroute_and_defer_without_dropping_goal():
    term = plan_step(
        "reply_bytes",
        "world:mother",
        "contact",
        plan_step("book_note", "world:books", "read", plan_finish({"goal": "river", "status": "done"}), external=False),
        external=True,
    )
    res0 = eval_term(term, {})
    assert res0.status == OutcomeStatus.AWAITING_EXTERNAL
    assert isinstance(res0.continuation, ContinuationVal)

    cont_rt = value_from_dict(value_to_dict(res0.continuation))
    commit = PlanCommitment(
        goal="learn_river_word",
        continuation=cont_rt,
        preferred_port="world:mother",
        op="contact",
        fallback_ports=("world:books", "archive:sqlite"),
    )

    schema_with_book = OpenInterfaceSchema(
        ports={
            "world:mother": OpenPortSpec(port_id="world:mother", presence="away", capabilities=("contact",), read_only=False),
            "world:books": OpenPortSpec(port_id="world:books", kind="books", presence="present", capabilities=("read",), read_only=True),
        }
    )
    rerouted = reroute_or_defer_commitment(commit, schema_with_book, http_status=502)
    assert rerouted.status == "rerouted"
    assert rerouted.preferred_port == "world:books"
    assert rerouted.goal == "learn_river_word"
    assert rerouted.continuation.provenance["rerouted_from"] == "world:mother"

    schema_all_down = OpenInterfaceSchema(
        ports={
            "world:mother": OpenPortSpec(port_id="world:mother", presence="away", capabilities=("contact",), read_only=False),
            "world:books": OpenPortSpec(port_id="world:books", kind="books", presence="away", capabilities=("read",), read_only=True),
        }
    )
    deferred = reroute_or_defer_commitment(commit, schema_all_down, http_status=409)
    assert deferred.status == "deferred"
    assert deferred.goal == "learn_river_word"
    assert deferred.continuation.reason == OutcomeStatus.AWAITING_EXTERNAL
    assert deferred.continuation.provenance["goal"] == "learn_river_word"

    res1 = resume(cont_rt, b"river leaf", var_name="reply_bytes")
    assert res1.status == OutcomeStatus.OPEN_PREMISE
    res2 = resume(res1.continuation, b"book snippet", var_name="book_note")
    assert res2.status == OutcomeStatus.OK
    assert res2.outcome == {"goal": "river", "status": "done"}


def test_r4_v13_unified_candidate_comparison_drives_three_tier_gate():
    schema = OpenInterfaceSchema(
        ports={
            "body:slow_weights": OpenPortSpec(port_id="body:slow_weights", boundary_side="body", capabilities=("predict", "direct_slow")),
            "body:memory_recall": OpenPortSpec(port_id="body:memory_recall", boundary_side="body", capabilities=("recall", "memory_recall")),
            "world:books": OpenPortSpec(port_id="world:books", kind="books", boundary_side="external", capabilities=("read",), read_only=True),
            "world:forbidden": OpenPortSpec(
                port_id="world:forbidden",
                boundary_side="external",
                capabilities=("contact",),
                read_only=False,
                membrane_authorized=False,
            ),
        }
    )
    best, ranked = compare_open_candidates(
        [
            {"port_id": "world:forbidden", "op": "contact", "value_gain": 1e6, "cost": 0.0},
            {"port_id": "body:slow_weights", "op": "predict", "value_gain": 0.05, "cost": 0.01},
            {"port_id": "world:books", "op": "read", "value_gain": 0.25, "cost": 0.02, "unexplored_mass": 0.5},
        ],
        schema,
        exploration_weight=0.1,
    )
    assert best is not None and best["port_id"] == "world:books"
    forbidden_row = next(r for r in ranked if r["port_id"] == "world:forbidden")
    assert forbidden_row["feasible"] is False and forbidden_row["auth_reason"] == "membrane_unauthorized"

    engine = SimpleNamespace(shared_revision_learning_schema=15)
    st_cold = SimpleNamespace(identity=42, constraints=(), inherited=(), inheritance=None)
    st_mem = SimpleNamespace(identity=42, constraints=(1, 2, 3, 4), inherited=(), inheritance=None)

    d0 = decide_tier(engine, st_cold, torch.tensor([0.50, 0.495]), residual_rms=0.12)
    assert d0["tier"] == "external_probe" and d0["candidate_count"] == 3 and "chosen_action" in d0

    d1 = decide_tier(engine, st_mem, torch.tensor([0.50, 0.49]), residual_rms=0.04)
    assert d1["tier"] == "memory_recall" and d1["skip_external_probe"]

    record_distillation_residual(engine, 42, 0.002, verified=True)
    d2 = decide_tier(engine, st_mem, torch.tensor([0.80, 0.20]), residual_rms=0.002)
    assert d2["tier"] == "direct_slow" and d2["skip_memory"]

    record_local_veto(engine, 42, odds=-2.5)
    d3 = decide_tier(engine, st_mem, torch.tensor([0.80, 0.20]), residual_rms=0.002)
    assert d3["tier"] == "external_probe" and d3["veto_active"]

    engine._r4_authorized_ports = {"body:slow_weights", "body:memory_recall"}
    d4 = decide_tier(engine, st_mem, torch.tensor([0.80, 0.20]), residual_rms=0.002, record_stats=False)
    assert d4["tier"] != "external_probe" and d4["skip_external_probe"] is True

    engine._r4_authorized_ports = set()
    d5 = decide_tier(engine, st_mem, torch.tensor([0.80, 0.20]), residual_rms=0.002, record_stats=False)
    assert d5["chosen_action"] == "membrane_blocked_defer" and d5["skip_external_probe"] is True


def test_r4_live_routed_body_consumes_events_and_keeps_param_invariant(tmp_path, monkeypatch):
    from scripts.ib_local.event_world_runtime import step as event_step
    from tests.test_shared_event_consequence import active_expression, event_participation, routed_body

    torch.set_num_threads(1)
    torch.manual_seed(719)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    try:
        param_sig_before = [(k, tuple(v.shape), v.numel()) for k, v in engine.model.state_dict().items() if torch.is_tensor(v)]

        engine.shared_contact_mode = "learn"
        engine.outcome_weight = 0.1
        engine.training_chunk_bytes = 48
        utter = engine._utter

        def choose_fixture_words():
            _, record = utter()
            words = b"quiet river leaf"
            record["probs"] = [np.full(256, 1 / 256, dtype=np.float32)] * len(words)
            engine.mode = "silence"
            return words, record

        monkeypatch.setattr(engine, "_utter", choose_fixture_words)
        event_participation(engine)["phase"] = "express"
        event_step(engine, torch.randn(8, 4))

        pending = copy.deepcopy(active_expression(engine))
        adapter.store.commit_event(
            WorldEvent(
                event_id="ev:r4_mother_reply",
                producer_id="mother",
                addressee_ids=("mengli",),
                audience_scope="direct",
                payload_bytes=b"calm water shines",
                reply_to_action_ids=(pending["action_id"],),
            )
        )
        event_participation(engine)["phase"] = "receive"
        event_step(engine, torch.randn(8, 4))

        iface = getattr(engine, "_r4_interface", None)
        proto = getattr(engine, "_r4_protocol", None)
        assert isinstance(iface, OpenInterfaceSchema)
        assert iface.port("world:mother") is not None
        assert iface.port("archive:sqlite") is not None
        assert isinstance(proto, ProtocolTransitionCarrier)
        assert proto.summary_metadata()["total_observations"] >= 1

        param_sig_after = [(k, tuple(v.shape), v.numel()) for k, v in engine.model.state_dict().items() if torch.is_tensor(v)]
        assert param_sig_after == param_sig_before
    finally:
        archive.close()
