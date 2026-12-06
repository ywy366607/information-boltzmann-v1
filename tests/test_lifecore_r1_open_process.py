"""R1 verification: resumable ContinuationVal processes, V9 propagation, persistent causal graphs, and factual reply settlement."""
from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local.causal_relation_program import (
    Call,
    MOTHER,
    Port,
    PortValue,
    TRANSITION,
    TRANSPORT,
    VALUE,
    Variable,
    canonical_response_graph_closure,
    compose,
    execute,
    imagine,
    open_compose,
)
from scripts.ib_local.event_participation import active_expression, event_participation
from scripts.ib_local.event_world_ledger import EventWorldStore, WorldEvent, verify_external_reply_receipt
from scripts.ib_local.event_world_runtime import step as event_step
from scripts.ib_local.generative_relations import canonical_program_closures, execute_programs, initial_program_terms
from scripts.ib_local.lifecore_change import commit_lifecore_change, ensure_lifecore_change_tables, get_lifecore_store
from scripts.ib_local.lifecore_exec import (
    Apply,
    Bind,
    BoundedLoop,
    Budget,
    ClosureVal,
    ContinuationVal,
    EditSpec,
    Guard,
    Lambda,
    LifecycleState,
    LifecoreStore,
    OutcomeStatus,
    Pair,
    Primitive,
    PrimitiveRegistry,
    Project,
    RetractionTransport,
    Value,
    Var,
    VersionRef,
    Weighted,
    WeightedDist,
    eval_term,
    propagate,
    resume,
    stage_edit,
    value_from_dict,
    value_to_dict,
)
from scripts.ib_local.shared_contact import load_open_action_call


def _roundtrip_json(val):
    return value_from_dict(json.loads(json.dumps(value_to_dict(val))))


def test_body_association_validates_the_pinned_version_even_after_a_new_commit(tmp_path):
    from scripts.ib_local.gdn_process import OBJECT_ID, initial_closure, proposal, validate_archive_binding
    from scripts.ib_local.lifecore_change import persist_lifecore_object

    with sqlite3.connect(tmp_path / 'body.sqlite') as db:
        archive = SimpleNamespace(db=db)
        store = get_lifecore_store(archive)
        first = store.register(OBJECT_ID, initial_closure())
        assert persist_lifecore_object(archive, first)
        edit = proposal(first.version, 0.75)
        pending = stage_edit(store, edit)
        model = SimpleNamespace(_causal_archive=archive)
        engine = SimpleNamespace(model=model)

        def validate(closure):
            model._association_ref = VersionRef(OBJECT_ID, closure.version, 'pinned')
            validate_archive_binding(engine, {'gdn_association_binding': closure.to_dict()})

        validate(first.closure)
        with pytest.raises(ValueError, match='archived association version'):
            validate(pending.closure)
        committed = commit_lifecore_change(archive, store, edit, clock=1)
        get_lifecore_store(archive, force_reload=True)
        validate(first.closure)
        validate(committed.closure)


def test_body_association_open_evidence_closes_on_the_actual_state_without_publishing():
    import numpy as np
    from scripts.ib_local.gated_deltanet import GatedDeltaNetLayer
    from scripts.ib_local.gdn_process import OBJECT_ID, initial_closure, observe_alternatives, proposal

    torch.manual_seed(11)
    layer = GatedDeltaNetLayer(32, 2, 'decay_then_delta', 48, 4, 0.6)
    byte_values = torch.nn.Embedding(256, 32)
    state = 0.1 * torch.randn(1, layer.state_size)

    def predict(ids, state, table_logp, *, decode, endpoint):
        assert not decode and endpoint
        return layer(byte_values(ids), state)

    model = SimpleNamespace(base=SimpleNamespace(layers=[layer]),
                            body=SimpleNamespace(predict=predict), encoder=byte_values)
    world = SimpleNamespace(cursor=0, data=np.frombuffer(
        b'The first line remains available for a second reading.', dtype=np.uint8))
    engine = SimpleNamespace(model=model, world=world, recurrent=state, pending=32, device='cpu')
    store = LifecoreStore()
    baseline = store.register(OBJECT_ID, initial_closure())
    alternative = stage_edit(store, proposal(baseline.version, 0.75))

    result = observe_alternatives(engine, baseline.closure, alternative.closure)

    assert result['baseline_error'] == 0
    assert result['alternative_error'] > 0
    assert world.cursor == 0 and layer.association_gain == 1.0
    assert store.records[OBJECT_ID].version == baseline.version


def test_r1_resumable_statuses_and_hard_failures():
    # 1. OPEN_PREMISE vs AWAITING_EXTERNAL vs BUDGET_EXHAUSTED produce resumable ContinuationVals.
    r_open = eval_term(Primitive("add", (Var("missing_x"), Value(2))), {})
    assert r_open.status == OutcomeStatus.OPEN_PREMISE
    assert isinstance(r_open.continuation, ContinuationVal)
    assert r_open.continuation.waiting_var == "missing_x"

    r_ext = eval_term(Var("reply:a1", port="external:response"), {})
    assert r_ext.status == OutcomeStatus.AWAITING_EXTERNAL
    assert isinstance(r_ext.continuation, ContinuationVal)
    assert r_ext.continuation.waiting_port == "external:response"

    r_bgt_step = eval_term(Value(42), {}, budget=Budget(max_steps=0))
    assert r_bgt_step.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert isinstance(r_bgt_step.continuation, ContinuationVal)
    assert resume(r_bgt_step.continuation, budget=Budget(max_steps=8)).outcome == 42

    r_bgt_op = eval_term(Primitive("add", (Value(3), Value(4))), {}, budget=Budget(max_steps=8, max_tensor_ops=0))
    assert r_bgt_op.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert isinstance(r_bgt_op.continuation, ContinuationVal)
    assert resume(r_bgt_op.continuation, budget=Budget(max_steps=8, max_tensor_ops=4)).outcome == 7

    # 2. Hard failures do NOT produce fake continuations.
    r_fail = eval_term(Guard(Value(False), Value(1), None), {})
    assert r_fail.status == OutcomeStatus.PARTIAL_FAILURE
    assert r_fail.continuation is None

    store = LifecoreStore()
    store.register(
        "law:bad",
        ClosureVal(param="x", body=Var("x"), version=1),
        lifecycle=LifecycleState(support_state="falsified"),
        version=1,
    )
    r_fals = eval_term(Apply(Value(VersionRef("law:bad", 1, "tracking")), Value(1)), {}, store=store)
    assert r_fals.status == OutcomeStatus.FALSIFIED_PREMISE
    assert r_fals.continuation is None


def test_r1_deep_stack_continuation_roundtrip_and_budget_resume():
    # Exercises Pair, Project, Apply, Guard (scalar + batched tensor mux), Bind, Primitive,
    # Weighted(consensus), and BoundedLoop across JSON roundtrip.
    step_fn = ClosureVal(
        param="st",
        body=Primitive("add", (Project(Var("st"), 0), Project(Var("st"), 1))),
    )
    adder = Lambda("z", Primitive("add", (Var("z"), Value(10))))
    open_term = Bind(
        Pair(
            Project(Pair(Var("open_in"), Value(999)), 0),
            Apply(adder, Primitive("add", (Value(1), Var("open_in")))),
        ),
        "pair_out",
        Guard(
            Primitive("gt", (Project(Var("pair_out"), 0), Value(0))),
            Bind(
                Weighted(
                    arms=(
                        Primitive("mul", (Project(Var("pair_out"), 0), Value(2))),
                        Project(Var("pair_out"), 1),
                    ),
                    weights_term=Value([0.5, 0.5]),
                    mode="consensus",
                    reconciler_op="avg2",
                ),
                "w_val",
                BoundedLoop(
                    step_lambda=Value(step_fn),
                    init_term=Var("w_val"),
                    items_term=Value([1, 2, 3]),
                    max_steps=2,
                ),
            ),
            Value(-1),
        ),
    )
    reg = PrimitiveRegistry()
    reg.register("avg2", lambda arms, weights: sum(float(w) * float(a) for a, w in zip(arms, weights)))

    res_open = eval_term(open_term, {}, primitives=reg)
    assert res_open.status == OutcomeStatus.OPEN_PREMISE
    cont1 = _roundtrip_json(res_open.continuation)
    assert isinstance(cont1, ContinuationVal)
    assert len(cont1.frames) >= 4

    # Resuming with open_in=5 progresses through Pair -> Apply -> Guard -> Weighted -> BoundedLoop
    # until BoundedLoop hits max_steps=2 and suspends with BUDGET_EXHAUSTED.
    res_bgt = resume(cont1, 5, primitives=reg)
    assert res_bgt.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert isinstance(res_bgt.continuation, ContinuationVal)
    cont2 = _roundtrip_json(res_bgt.continuation)
    res_done = resume(cont2, primitives=reg)
    assert res_done.status == OutcomeStatus.OK
    # pair_out = (5, (1+5)+10=16), avg2([10, 16], [0.5,0.5]) = 13.0, loop + (1+2+3) = 19.0
    assert res_done.outcome == pytest.approx(19.0, abs=1e-6)

    # Verify batched tensor Guard muxing suspends and resumes identically to full eval.
    batch_guard = Guard(
        Value(torch.tensor([True, False])),
        Primitive("add", (Var("t_open"), Value(1.0))),
        Primitive("add", (Var("t_open"), Value(10.0))),
    )
    t_open_val = torch.tensor([[2.0], [2.0]])
    g_full = eval_term(batch_guard, {"t_open": t_open_val})
    g_open = eval_term(batch_guard, {})
    assert g_open.status == OutcomeStatus.OPEN_PREMISE
    g_done = resume(_roundtrip_json(g_open.continuation), t_open_val)
    assert g_done.status == OutcomeStatus.OK
    torch.testing.assert_close(g_done.outcome, torch.tensor([[3.0], [12.0]]))
    torch.testing.assert_close(g_done.outcome, g_full.outcome)


def test_r1_concurrent_nested_continuations_coexist_independently():
    proc_a = Bind(Var("reply_a", port="external:a"), "a", Primitive("add", (Var("a"), Value(100))))
    proc_b = Bind(
        Var("step1"),
        "s1",
        Bind(Var("step2"), "s2", Primitive("mul", (Var("s1"), Var("s2")))),
    )
    ra = eval_term(proc_a, {})
    rb = eval_term(proc_b, {})
    assert ra.status == OutcomeStatus.AWAITING_EXTERNAL
    assert rb.status == OutcomeStatus.OPEN_PREMISE

    # Supplying step2 out-of-order augments captured_env on proc_b without touching proc_a.
    rb_pre = resume(rb.continuation, 7, var_name="step2")
    assert rb_pre.status == OutcomeStatus.OPEN_PREMISE
    assert isinstance(rb_pre.continuation, ContinuationVal)
    assert rb_pre.continuation.waiting_var == "step1"

    # Resume proc_a independently.
    ra_done = resume(ra.continuation, 5, var_name="reply_a")
    assert ra_done.status == OutcomeStatus.OK and ra_done.outcome == 105
    # proc_b remains unaffected and resumes with step1=6 -> 6 * 7 = 42.
    rb_done = resume(rb_pre.continuation, 6, var_name="step1")
    assert rb_done.status == OutcomeStatus.OK and rb_done.outcome == 42


def test_r1_weighted_dist_kleisli_bind_preserves_pending_branches():
    dist_term = Weighted(
        arms=(
            Value(2.0),
            Bind(Var("open_arm"), "u", Primitive("add", (Var("u"), Value(1.0)))),
            Guard(Value(False), Value(99.0), None),
        ),
        weights_term=Value([0.5, 0.3, 0.2]),
        mode="dist",
    )
    outer = Bind(dist_term, "x", Primitive("mul", (Var("x"), Value(2.0))))
    res = eval_term(outer, {})
    assert res.status == OutcomeStatus.OK
    d = res.outcome
    assert isinstance(d, WeightedDist)
    assert isinstance(res.continuation, WeightedDist)
    assert len(d.atoms) == 1 and d.atoms[0].value == pytest.approx(4.0)
    assert len(d.pending_branches) == 1
    assert d.defect_mass == pytest.approx(0.2)
    assert d.open_mass == pytest.approx(0.3)

    # Roundtrip pending WeightedDist and selectively resume the open branch with u=3.0 -> x=4.0 -> 8.0.
    restored_dist = _roundtrip_json(res.continuation)
    assert isinstance(restored_dist, WeightedDist)
    resumed = resume(restored_dist, 3.0, var_name="open_arm")
    assert resumed.status == OutcomeStatus.OK
    d2 = resumed.outcome
    assert len(d2.pending_branches) == 0
    assert d2.open_mass == pytest.approx(0.0)
    assert d2.defect_mass == pytest.approx(0.2)
    assert [(round(a.value, 4), round(a.weight, 4)) for a in d2.atoms] == [(4.0, 0.5), (8.0, 0.3)]


def test_r1_propagate_dependency_isolation_and_pinned_vs_tracking():
    store = LifecoreStore()
    eval_calls = {"pure": 0}
    reg = PrimitiveRegistry()

    def _pure_count(x):
        eval_calls["pure"] += 1
        return x + 10

    reg.register("pure_count", _pure_count)
    store.register("fn:x", ClosureVal(param="x", body=Primitive("add", (Var("x"), Value(1))), version=1), version=1)

    term = Pair(
        Apply(Value(VersionRef("fn:x", 1, "pinned")), Var("a")),
        Apply(Value(VersionRef("fn:x", 1, "tracking")), Var("b")),
    )
    prior = eval_term(term, {"a": 10, "b": 20}, primitives=reg, store=store)
    assert prior.outcome == (11, 21)

    edit = EditSpec(
        target_id="fn:x",
        source_version=1,
        edit_kind="replace_body",
        payload={"body": Primitive("add", (Var("x"), Value(100))).to_dict()},
        transport=RetractionTransport(
            out_patch=Primitive("add", (Var("_old_out"), Value(99))),
            certified=True,
        ),
    )
    commit_lifecore_change(None, store, edit)
    prop = propagate(term, {"a": 10, "b": 20}, edit=edit, prior_result=prior, primitives=reg, store=store)
    assert prop.status == OutcomeStatus.OK
    assert prop.outcome == (11, 120)
    assert ("__propagate__", "reused_left") in prop.trace

    # Bind with unaffected first_term reuses first_term outcome without re-invoking pure_count.
    bind_term = Bind(Primitive("pure_count", (Var("a"),)), "f_res", Primitive("add", (Var("f_res"), Var("c"))))
    p_bind = eval_term(bind_term, {"a": 1, "c": 2}, primitives=reg, store=store)
    assert p_bind.outcome == 13 and eval_calls["pure"] == 1
    p_bind2 = propagate(bind_term, {"a": 1, "c": 2}, env_change={"c": 5}, prior_result=p_bind, primitives=reg, store=store)
    assert p_bind2.outcome == 16 and eval_calls["pure"] == 1


def test_r1_external_receipt_guard_factual_vs_hypothetical():
    store = EventWorldStore()
    aid = "action:99"
    wait_term = Bind(
        Var(f"reply:{aid}", port="external:response"),
        "_r",
        Primitive("add", (Var("_r"), Value(10))),
    )
    open_res = eval_term(
        wait_term,
        {
            "_external_wait_vars": [f"reply:{aid}"],
            "_open_provenance": {
                "action_id": aid,
                "recipients": ["mother"],
                "actor_id": "mengli",
                "issued_version": 1,
                "require_verified_receipt": True,
            },
        },
    )
    cont = open_res.continuation

    # Hypothetical branch succeeds cleanly without touching receipt store.
    hyp = resume(cont, 5, supply_mode="hypothetical")
    assert hyp.status == OutcomeStatus.OK and hyp.outcome == 15

    def verifier(prov, ctx):
        ok, _ = verify_external_reply_receipt(
            store,
            event_id=ctx["event_id"],
            action_id=prov["action_id"],
            expected_recipients=prov["recipients"],
            actor_id=prov["actor_id"],
            issued_version=prov["issued_version"],
            learner_id="open_call_resume",
            require_unused=True,
        )
        return ok

    # Rejects missing event, wrong producer, unconsumed cursor, incomplete speech, and duplicate receipt.
    assert resume(cont, 5, supply_mode="factual", receipt_verifier=verifier, receipt_context={"event_id": "missing"}).status == OutcomeStatus.PARTIAL_FAILURE

    ev_wrong = WorldEvent("ev:wrong", "book", payload_bytes=b"abc", reply_to_action_ids=(aid,))
    store.commit_event(ev_wrong)
    store.cursors[("mengli", "ev:wrong")] = 3
    assert resume(cont, 5, supply_mode="factual", receipt_verifier=verifier, receipt_context={"event_id": "ev:wrong"}).status == OutcomeStatus.PARTIAL_FAILURE

    ev_good = WorldEvent("ev:good", "mother", payload_bytes=b"hello", reply_to_action_ids=(aid,), metadata={"speech_end": "speaking"})
    store.commit_event(ev_good)
    assert resume(cont, 5, supply_mode="factual", receipt_verifier=verifier, receipt_context={"event_id": "ev:good"}).status == OutcomeStatus.PARTIAL_FAILURE
    store.cursors[("mengli", "ev:good")] = 5
    assert resume(cont, 5, supply_mode="factual", receipt_verifier=verifier, receipt_context={"event_id": "ev:good"}).status == OutcomeStatus.PARTIAL_FAILURE

    store.append_speech("ev:good", b"", "finished")
    fact_ok = resume(cont, 5, supply_mode="factual", receipt_verifier=verifier, receipt_context={"event_id": "ev:good"})
    assert fact_ok.status == OutcomeStatus.OK and fact_ok.outcome == 15
    assert store.apply_credit_once("ev:good", aid, "open_call_resume", 1) is True
    assert resume(cont, 5, supply_mode="factual", receipt_verifier=verifier, receipt_context={"event_id": "ev:good"}).status == OutcomeStatus.PARTIAL_FAILURE


def test_r1_causal_graph_closure_higher_order_and_imagine_resume(tmp_path):
    from scripts.ib_local.causal_archive import attach_archive
    from test_causal_relation_program import configured

    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()

    bank = e.model.causal_relations
    s101 = bank.state(0)
    s202 = bank.state(1)
    cl1, calls1, _, lc_store = canonical_response_graph_closure(e.model, s101)
    cl2, calls2, _, _ = canonical_response_graph_closure(e.model, s202)
    assert cl1.obj_id == cl2.obj_id == "lifecore:graph:causal_response:0:0:0"
    assert calls1 == calls2  # role-canonical port names prevent cross-identity aliasing
    assert cl1.obj_id in lc_store.records

    # Higher-order ClosureVal generator passed directly into execute()
    c_v, a_v = Variable("c", Port.CONDITION), Variable("a", Port.ACTION)
    u_v = Variable("u", Port.MOTHER)
    ho_calls = (Call(MOTHER, (c_v, a_v), u_v),)
    ho_gen = ClosureVal(
        param="args",
        body=Project(Var("args"), 0),
    )
    ho_vals, _ho_tr = execute(
        ho_calls,
        {c_v: PortValue(torch.tensor(2.0), {}), a_v: PortValue(torch.tensor(3.0), {})},
        {MOTHER.name: ho_gen},
    )
    assert torch.allclose(ho_vals[u_v].tensor, torch.tensor(2.0))

    # execute(..., allow_open=True) suspends on missing upstream variable
    condition = Variable("cond", Port.CONDITION)
    act = Variable("act", Port.ACTION)
    unknown = Variable("resp", Port.MOTHER)
    later = Variable("dec", Port.DECISION)
    calls = (
        Call(MOTHER, (condition, act), unknown),
        Call(TRANSPORT, (condition, act, unknown), later),
    )
    vals, _tr, open_c = execute(
        (Call(TRANSPORT, (condition, act, unknown), later),),
        {condition: PortValue(torch.tensor(2.0), {}), act: PortValue(torch.tensor(3.0), {})},
        {TRANSPORT.name: lambda s, a, m: PortValue(s.tensor + a.tensor + m.tensor, {})},
        allow_open=True,
    )
    assert isinstance(open_c, ContinuationVal)
    assert open_c.waiting_port == "mother"

    # canonical_program_closures persists lifecore:prog:mediated & lifecore:prog:direct
    progs = initial_program_terms(archive=archive)
    assert len(progs) == 2
    assert "lifecore:prog:mediated" in lc_store.records and "lifecore:prog:direct" in lc_store.records

    # Test open_compose + imagine via resume without mutating bank
    m = e.model.memory
    src = m.source[:2]
    acts = m.action[:2]
    snap_identity = bank.identity.clone()
    out = imagine(e.model, s101, src, acts, ridge=e.relation_ridge, reward_valid=e.reward_label_valid(wood=True))
    assert out["hypotheses"].shape[0] == 2
    assert torch.equal(bank.identity, snap_identity)

    # Edit persisted causal graph closure (replace its body) and verify v2 alters output
    row = archive.db.execute(
        "SELECT version FROM lifecore_object_versions WHERE is_head=1 AND obj_id=?",
        (cl1.obj_id,),
    ).fetchone()
    assert row is not None and int(row[0]) == cl1.version
    edit_graph = EditSpec(
        target_id=cl1.obj_id,
        source_version=int(row[0]),
        edit_kind="replace_body",
        payload={"body": Value({"edited_graph": True}).to_dict()},
    )
    commit_lifecore_change(archive, lc_store, edit_graph)
    cl1_v2, _, _, _ = canonical_response_graph_closure(e.model, s101)
    assert cl1_v2.version == cl1.version + 1
    v2_res = eval_term(Apply(Value(cl1_v2), Value({})), {}, store=lc_store)
    assert v2_res.status == OutcomeStatus.OK and v2_res.outcome == {"edited_graph": True}
    archive.close()


def test_r1_end_to_end_freeze_reload_settle_once_and_reuse(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    from tests.test_shared_event_consequence import routed_body

    torch.set_num_threads(1)
    torch.manual_seed(712)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    db_path = Path(archive.path) if hasattr(archive, "path") else next(tmp_path.rglob("*.sqlite"))
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()

    engine.shared_contact_mode = "learn"
    engine.outcome_weight = 0.1
    engine.training_chunk_bytes = 48
    utter = engine._utter

    def choose_fixture_words():
        _, record = utter()
        words = b"floating leaf"
        record["probs"] = [np.full(256, 1 / 256, dtype=np.float32)] * len(words)
        engine.mode = "silence"
        return words, record

    import numpy as np
    monkeypatch.setattr(engine, "_utter", choose_fixture_words)
    event_participation(engine)["phase"] = "express"
    event_step(engine, torch.randn(8, 4))

    pending = copy.deepcopy(active_expression(engine))
    aid = pending["action_id"]
    open_ref = pending["open_call_ref"]
    assert open_ref == f"open_call:{aid}"
    assert adapter.store.actions[aid].open_call_ref == open_ref
    row_v1 = archive.db.execute(
        "SELECT version, json_extract(lifecycle_json, '$.residency') FROM lifecore_object_versions WHERE is_head=1 AND obj_id=?",
        (open_ref,),
    ).fetchone()
    assert row_v1 == (1, "hot")

    # Flush SQLite WAL and reload from an independent cold SQLite connection.
    archive.db.commit()
    archive.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    ro_db = sqlite3.connect(db_path)
    try:
        ro_archive = SimpleNamespace(
            db=ro_db,
            _meta=lambda k, d=None: "4" if k == "lifecore_schema" else d,
        )
        reloaded_cont = load_open_action_call(
            {"action_id": aid, "open_call_ref": open_ref},
            archive=ro_archive,
        )
        assert isinstance(reloaded_cont, ContinuationVal)
        assert reloaded_cont.provenance["action_id"] == aid
    finally:
        ro_db.close()

    # Settle via real consumed reply in receive phase
    event_participation(engine)["phase"] = "receive"
    row_recv = event_step(engine, torch.randn(8, 4))
    assert not hasattr(engine, "_finite_use_commit_pending")
    assert not hasattr(engine, "_resumed_open_call_outcome")
    rev = row_recv["shared_unknown"]["revision"]
    assert rev["open_call_ref"] == open_ref
    assert rev["resumed_from_continuation"] is True
    assert rev["committed"] is True

    row_v2 = archive.db.execute(
        "SELECT version, json_extract(lifecycle_json, '$.residency') FROM lifecore_object_versions WHERE is_head=1 AND obj_id=?",
        (open_ref,),
    ).fetchone()
    assert row_v2 == (2, "warm")

    # Duplicate receipt is blocked by apply_credit_once
    reply_ev = next(ev for ev in adapter.store.events.values() if ev.reply_to_action_ids == (aid,))
    ok_again, why = verify_external_reply_receipt(
        adapter.store,
        event_id=reply_ev.event_id,
        action_id=aid,
        expected_recipients=("mother",),
        learner_id="open_call_resume",
        issued_version=1,
        require_unused=True,
    )
    assert ok_again is False and why == "duplicate_reply_receipt"
    archive.close()
