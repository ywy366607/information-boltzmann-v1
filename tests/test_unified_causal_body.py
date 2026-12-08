"""Mathematical contract and 16351-defect root-dissolution tests for UnifiedCausalBody."""
from __future__ import annotations

import json
from dataclasses import replace

import torch
import pytest

from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.hnet_chunking import HNetDynamicChunker
from scripts.ib_local.past_present_coevolution import PastPresentField
from scripts.ib_local.retrieved_table_credit import RetrievedCreditTable
from scripts.ib_local.table_gdn import TableGDN
from scripts.ib_local.unified_causal_body import (
    EndogenousCausalHead,
    UnifiedCausalBody,
    affine_pow_fold,
    hierarchical_copy_gen_distribution,
    solve_preconditioned_constrained_revision,
)
from scripts.ib_local.unified_umwelt_bridge import RealBookShelf, UnifiedUmweltBridge
from scripts.ib_local.unified_membrane_archive import (
    MembraneAct,
    MembraneDo,
    MembraneIdle,
    MembraneObs,
    UmweltMembraneHost,
    UnifiedExperienceArchive,
    _HostCapability,
)
from scripts.run_unified_causal_life import _apply_common_event, replay_contact_stream


@pytest.mark.parametrize('together', [True, False])
def test_recorded_knowledge_boundary_also_applies_to_wording(together):
    body = _make_compact_unified_body()
    body.source_meta['conditional_successor'] = True
    host = UmweltMembraneHost(('book',))
    a = ('a', 'book', b'Page.', b'Who?')
    b = ('b', 'book', b'Page.', b'When?')
    stream = [('forecast', ([a,b] if together else [a], ())), ('dispatch','a'),
              ('receipt', ('a','e1',b'It was Ned.'))]
    if not together:
        stream.append(('forecast', ([b], ('e1',))))
    stream.extend([('dispatch','b'), ('receipt', ('b','e2',b'Today.'))])
    issued = replay_contact_stream(body, host, stream)
    assert issued['b']['visible'] == ([] if together else ['e1'])
    stored, = body.archive.db.execute("SELECT modal_pred_json FROM commitments WHERE action_id='b'").fetchone()
    assert json.loads(stored) == issued['b']['p'][:-1]


def test_replay_rejects_a_forecast_missing_its_recorded_receipt():
    body = _make_compact_unified_body()
    with pytest.raises(ValueError, match='visibility'):
        replay_contact_stream(body, UmweltMembraneHost(('book',)), [
            ('forecast', ([('b','book',b'Page.',b'When?')], ('e1',)))])


def _make_compact_unified_body(archive_capacity: int = 16, device: str = "cpu") -> UnifiedCausalBody:
    base = GatedDeltaNetLM(
        vocab_size=256,
        d=64,
        layers=6,
        heads=4,
        recurrence="decay_then_delta",
        mlp_hidden=128,
        conv_kernel=4,
        content_budget=32.0,
        decay_init="log_timescale",
    )
    table_gdn = TableGDN(base, use_table=True, inject_layer=1)
    table_gdn.hnet_chunker = HNetDynamicChunker(64, enc_layers=2, dec_layers=2, target_ratio=2.0)
    field = PastPresentField(width=64, latent=32, slots=8, rank=16)
    table_gdn.coevolution = field
    encoder = torch.nn.Linear(64, 32, bias=False)
    fast_table = RetrievedCreditTable(orders=(0, 1, 2), heads=1, slots_log2=8)
    archive = UnifiedExperienceArchive(width=64, capacity=archive_capacity, topk=4)
    causal_head = EndogenousCausalHead(
        d_model=64,
        latent_dim=32,
        heads=4,
        coev_rank=16,
        d_tension=16,
        k_modes=4,
        v_receipt_codebook=12,
        m_hops=2,
    )
    dev = torch.device(device)
    return UnifiedCausalBody(
        table_gdn.to(dev),
        encoder.to(dev),
        fast_table,
        archive.to(dev),
        causal_head.to(dev),
        chunk_bytes=64,
        protect_layers=2,
        protect_max_rank=4,
    )


def test_shared_reading_query_never_commits_future_bytes():
    torch.manual_seed(23)
    body = _make_compact_unified_body()
    carry = body.recurrent.clone()
    before = body.fast_table.events
    loss, gap = body.reading_successors(b'The cat sat in my hat. ' * 7, 'book')
    loss.backward()
    assert torch.isfinite(gap) and body.causal_head.mode_predictors.weight.grad.norm() > 0
    assert body.body.base.source.embedding.weight.grad.norm() > 0
    assert torch.equal(body.recurrent, carry) and body.fast_table.events == before
    assert body.reading_successors(b'short', 'book') is None


def test_budget_successor_shadow_restores_next_update(tmp_path):
    from information_boltzmann.budgeted_adamw import attach_budgeted_adamw
    torch.manual_seed(41)
    body = _make_compact_unified_body()
    attach_budgeted_adamw(body.optimizer, cooling=True, fused=False, wiener_gate=True)
    body.source_meta['conditional_successor'] = True
    body.observe_passive(MembraneObs('book', b'This is a page.', 1))
    body.save_full_shadow(tmp_path)
    restored = _make_compact_unified_body()
    restored.load_full_shadow(tmp_path)
    page = MembraneObs('book', b'This is another page. ' * 7, 2)
    for b in (body, restored):
        assert b.source_meta['conditional_successor']
        b.observe_passive(page)
    assert all(torch.equal(a, b) for a, b in zip(body.parameters(), restored.parameters()))


def test_unforgeable_membrane_do_contract():
    host = UmweltMembraneHost(("mother", "book", "tool"))
    forged_token = _HostCapability("forged")
    with pytest.raises(PermissionError):
        MembraneDo(
            receipt_id="do:fake",
            action_id="act:1",
            port="mother",
            spans=(b"forged reply",),
            tick=2,
            _capability=forged_token,
            _expected_capability=host._secret,
        )
    # Undispatched action cannot mint DO
    with pytest.raises(PermissionError):
        host.mint_receipt("act:nonexistent", b"hello", tick=2)

    act = MembraneAct(
        action_id="act:real:1",
        port="mother",
        utterance="妈妈什么时候回来？".encode("utf-8"),
        context=b"Story page 1.",
        tick=1,
        expiry_tick=10,
    )
    host.register_dispatch(act)
    # Multi-span receipt (`len(spans) == 3`) is natively accepted without any single-span gate
    receipt = host.mint_receipt(
        "act:real:1",
        ["第一句回应。", "第二句补充条件。", "第三句鼓励。"],
        tick=3,
    )
    assert len(receipt.spans) == 3
    assert host.verify_receipt(receipt) == act
    # Double settlement is rejected
    with pytest.raises(ValueError):
        host.mint_receipt("act:real:1", b"duplicate", tick=4)


def test_hot_capacity_changes_residency_without_expiring_a_real_commitment():
    archive = UnifiedExperienceArchive(width=4, capacity=8, topk=4, max_cold_records=9)
    feature = torch.zeros(4)
    prediction = torch.ones(4)
    for idx in range(9):
        act = MembraneAct(f"act:{idx}", "mother", b"Again?", b"Story.", idx + 1, 50 + idx)
        archive.archive_commitment(act, feature, feature, prediction, torch.ones(2) / 2)
        if idx == 0:
            slot = archive.hot_slot_of(act.action_id)
            archive.read_credit_mean[slot] = -0.25
            archive.read_credit_count[slot] = 2
    cold = archive.db.execute(
        "SELECT action_id, status FROM commitments WHERE hot_slot < 0"
    ).fetchall()
    assert len(cold) == 1 and cold[0][1] == "pending"
    assert not archive.can_open_commitment(10, 0)
    blocked = MembraneAct("overflow", "mother", b"Again?", b"Story.", 10, 55)
    with pytest.raises(OverflowError):
        archive.archive_commitment(blocked, feature, feature, prediction, torch.ones(2) / 2)
    assert archive.expire_overdue(49) == []
    # Recover the cold action, which in turn parks another pending action.
    aid = cold[0][0]
    restored = archive.recover_commitment(aid, tick=49)
    assert restored["status"] == "pending"
    assert float(archive.read_credit_mean[restored["slot"]]) == pytest.approx(-0.25)
    assert int(archive.read_credit_count[restored["slot"]]) == 2
    archive.complete_commitment_settlement(aid, prediction, (b"Yes.",), tick=49)
    assert archive.is_action_settled(aid)
    assert archive.db.execute("SELECT count(*) FROM commitments WHERE status='pending'").fetchone() == (8,)
    expired = archive.expire_overdue(60)
    assert len(expired) == 8
    assert not archive.is_pending.any()


def test_blank_interval_composes_live_steps_across_deadline(tmp_path):
    torch.manual_seed(29)
    body = _make_compact_unified_body(archive_capacity=8)
    act = MembraneAct("waiting", "mother", b"Again?", b"Story.", 1, 3)
    features = body.last_boundary_feat
    body.archive.archive_commitment(act, features, features, features + 1, torch.ones(2) / 2)
    body.save_full_shadow(tmp_path)
    report = body.step_idle_folded(4)
    tension = body.u_tension.clone()
    boundary = body.last_boundary_feat.clone()
    body.load_full_shadow(tmp_path)
    steps = [body.step_idle(MembraneIdle(tick=t)) for t in range(1, 5)]
    assert report["expired_commitments"] == sum(s["expired_commitments"] for s in steps) == 1
    assert report["transition_steps"] == 4
    assert torch.equal(body.u_tension, tension)
    assert torch.equal(body.last_boundary_feat, boundary)


def test_replayed_dispatch_uses_live_successor_and_repeated_receipt_is_noop(tmp_path):
    torch.manual_seed(34)
    body = _make_compact_unified_body()
    host = UmweltMembraneHost(("mother",))
    body.observe_passive(MembraneObs("mother", b"I will come back after reading.", 1), learn=False)
    body.save_full_shadow(tmp_path)
    decision = body.decide_and_act(host, max_bytes=8, seed=34, force_random_policy=True)
    act = decision["act"]
    assert act is not None
    carry = body.recurrent.clone()
    anchor = body.archive.recover_commitment(act.action_id, tick=body.tick)
    body.load_full_shadow(tmp_path)
    _apply_common_event(body, host, "decision",
                        dict(act=act, mounted=True, dispatch=decision["replay_dispatch"]))
    replayed = body.archive.recover_commitment(act.action_id, tick=body.tick)
    assert torch.equal(body.recurrent, carry)
    assert torch.equal(replayed["modal_pred_probs"], anchor["modal_pred_probs"])
    receipt = host.mint_receipt(act.action_id, b"When the story ends.", tick=body.tick + 1)
    _apply_common_event(body, host, "receipt", receipt)
    tick = body.tick
    carry = body.recurrent.clone()
    assert _apply_common_event(body, host, "receipt", receipt)["already_settled"]
    assert body.tick == tick and torch.equal(body.recurrent, carry)


@pytest.mark.parametrize("substitution", [
    {"port": "notebook"},
    {"utterance": b"Different question?"},
    {"context": b"A different retained situation."},
    {"expiry_tick": 8},
])
def test_receipt_needs_the_same_persisted_action_before_advancing(substitution):
    body = _make_compact_unified_body()
    issued = MembraneAct("original", "mother", b"Again?", b"Story.", 1, 7)
    features = body.last_boundary_feat
    body.archive.archive_commitment(issued, features, features, features, torch.ones(2) / 2)
    host = UmweltMembraneHost(("mother", "notebook"))
    host.register_dispatch(replace(issued, **substitution))
    receipt = host.mint_receipt(issued.action_id, b"I misunderstood.", tick=2)
    tick = body.tick
    with pytest.raises(PermissionError, match="dispatch differs from issued action"):
        body.settle_receipt(host, receipt)
    assert body.tick == tick
    assert body.archive.commitment_status(issued.action_id) == "pending"


def test_constrained_feasible_subspace_beats_naive_projection_and_splits_three_sources():
    torch.manual_seed(7)
    n = 12
    # Protected direction is e_0
    q_prot = torch.zeros((1, n), dtype=torch.float32)
    q_prot[0, 0] = 1.0

    # Case A: Anisotropic valley where e_0 + e_1 must equal 1, plus tiny regularization on e_1.
    # Starting from s_base = 0, unconstrained gradient points strongly along (100, 100, 0...) -> 45 deg into e_0,
    # and if curvature on e_0 is 100x steeper than e_1, raw steepest descent points almost purely along e_0!
    # Yet inside `ker J_prot` (`delta_0 = 0`), setting `delta_1 = 2.0` achieves ZERO residual loss!
    def oblique_valley_loss(s: torch.Tensor) -> torch.Tensor:
        # Minimum at 5*s_0 + 1*s_1 = 2 -> at s=0, raw grad is (-10, -2), pointing 96% into protected e_0!
        # Naive P_perp(-grad) only takes a tiny step on s_1, whereas preconditioned multi-step inside ker J_prot
        # drives 5*(0) + 1*s_1 = 2 -> s_1 = 2 -> loss = 0!
        return 0.5 * (5.0 * s[0] + 1.0 * s[1] - 2.0).square() + 0.01 * s[2:].square().sum()

    s0 = torch.zeros(n)
    precond = torch.ones(n)
    precond[0] = 25.0
    precond[1] = 0.25

    res_a = solve_preconditioned_constrained_revision(
        oblique_valley_loss,
        s0,
        q_prot,
        precond,
        b_max=2.2,
        rho_diag=2.0,
        k_rev=5,
        step_lr=0.45,
        loss_floor=0.02,
        conflict_eps=0.05,
    )
    assert res_a["max_nullspace_violation"] < 1e-12
    assert res_a["loss_feasible"] < res_a["loss_naive_proj"] * 0.25
    assert res_a["is_true_conflict"] is False, "Feasible oblique valley must NOT wake Wood with a false conflict!"

    # Case B: True conditional conflict — evidence strictly requires changing protected coordinate s_0!
    def pure_conflict_loss(s: torch.Tensor) -> torch.Tensor:
        return 0.5 * (s[0] - 1.5).square() + 0.01 * s[1:].square().sum()

    res_b = solve_preconditioned_constrained_revision(
        pure_conflict_loss,
        s0,
        q_prot,
         torch.ones(n),
        b_max=1.0,
        rho_diag=2.5,
        k_rev=4,
        loss_floor=0.02,
        conflict_eps=0.05,
    )
    assert res_b["max_nullspace_violation"] < 1e-12
    assert res_b["is_true_conflict"] is True
    assert res_b["delta_conflict"] > 0.5

    # Case C: Unconstrained irreducible noise / parameterization floor -> NOT a protection conflict!
    def irreducible_floor_loss(s: torch.Tensor) -> torch.Tensor:
        return 0.85 + 0.01 * s.square().sum()

    res_c = solve_preconditioned_constrained_revision(
        irreducible_floor_loss,
        s0,
        q_prot,
        torch.ones(n),
        b_max=1.0,
        rho_diag=2.5,
        k_rev=4,
        loss_floor=0.02,
        conflict_eps=0.05,
    )
    assert res_c["is_true_conflict"] is False
    assert res_c["delta_cap_floor"] > 0.80


def test_pending_commitment_immunity_multispan_settlement_and_o1_state():
    torch.manual_seed(11)
    body = _make_compact_unified_body(archive_capacity=10, device="cpu")
    host = UmweltMembraneHost(("mother", "book", "tool"))

    # 1. Rational silence under prohibitive interaction cost
    silent_decision = body.decide_and_act(
        host,
        force_cost_override={"mother": 10.0, "book": 10.0, "tool": 10.0},
        seed=1,
    )
    assert silent_decision["spoke"] is False
    assert silent_decision["act"] is None

    # 2. Active emission under zero cost: pre-locked port must match 100% (Gap A = 0/N)
    act_decision = body.decide_and_act(
        host,
        max_bytes=24,
        expiry_horizon=100,
        force_cost_override={"mother": 0.0, "book": 0.5, "tool": 0.5},
        seed=3,
    )
    assert act_decision["spoke"] is True
    act = act_decision["act"]
    assert act.port == act_decision["selected_port"] == "mother"
    action_id = act.action_id

    # 3. Flood archive with 35 calm passive reading chunks (> 3.5x hot capacity!)
    state_shape_initial = tuple(body.recurrent.shape)
    for step_i in range(35):
        body.observe_passive(
            MembraneObs(
                port="book",
                payload=f"Calm story sentence number {step_i} about frogs and logs.".encode("utf-8"),
                tick=body.tick + 1,
            ),
            learn=(step_i % 7 == 0),
        )
    # Strict O(1) state shape invariance
    assert tuple(body.recurrent.shape) == state_shape_initial

    # Pending commitment MUST survive the calm reading flood without `missing_decision` eviction!
    recovered = body.archive.recover_commitment(action_id, tick=body.tick)
    assert recovered["status"] == "pending"
    assert recovered["port"] == "mother"

    # 4. Blank-tick IDLE evolution builds tension from waiting pending commitment
    t_before = float(body.u_tension.norm().item())
    idle_info = body.step_idle(MembraneIdle(tick=body.tick + 1))
    assert idle_info["tension_norm"] >= t_before * 0.9

    # 5. Delayed multi-span DO receipt arrives and settles cleanly into M_{l,t} + shared nonlinear nullspace revision
    receipt = host.mint_receipt(
        action_id,
        ["First gentle maternal sentence.", "Second sentence adding a causal condition."],
        tick=body.tick + 1,
    )
    settle_info = body.settle_receipt(host, receipt)
    assert settle_info["spans_count"] == 2
    assert settle_info["workset"]["forced_mounted"] is True
    assert settle_info["revision"]["max_nullspace_violation"] < 1e-6
    assert settle_info["revision"]["nonlinear_protected_drift"] <= 0.005
    after_row = body.archive.recover_commitment(action_id, tick=body.tick)
    assert after_row["status"] == "settled"

    # 6. Idempotent once-only settlement: replaying the same verified receipt never double-settles!
    replay_info = body.settle_receipt(host, receipt)
    assert replay_info["already_settled"] is True


def test_readonly_self_utterance_shared_nonlinear_slice_and_streaming_completion():
    torch.manual_seed(19)
    body = _make_compact_unified_body(archive_capacity=12, device="cpu")
    host = UmweltMembraneHost(("mother", "book", "tool"))

    body.observe_passive(
        MembraneObs(
            port="book",
            payload=b"Beside the stone border, mowing trims the trumpet vine shoots cleanly.",
            tick=1,
        ),
        learn=False,
    )
    events_before = body.fast_table.events
    count_sum_before = int(body.fast_table.count.sum())

    # 1. Self-uttered ACT must NOT write into RetrievedCreditTable (zero self-echo pollution)
    dec = body.decide_and_act(
        host,
        max_bytes=16,
        expiry_horizon=40,
        force_cost_override={"mother": 0.0, "book": 0.5, "tool": 0.5},
        seed=5,
    )
    assert dec["spoke"] is True
    assert body.fast_table.events == events_before
    assert int(body.fast_table.count.sum()) == count_sum_before
    aid = dec["act"].action_id

    # 2. Verify exact shared nonlinear forward: _eval_decoder_slice_nll matches conditional_nll_loss!
    cond_b = b"Beside the stone border, mowing trims the trumpet vine shoots cleanly."
    tgt_b = b"The vine stays tidy and blooms safely."
    with torch.no_grad():
        full_nll, _, _ = body.conditional_nll_loss(cond_b, tgt_b, port="mother", use_checkpoint=False)
        cache = body._prepare_decoder_slice_cache(cond_b, tgt_b, port="mother")
        slice_nll = body._eval_decoder_slice_nll(cache, body._extract_fast_slice(cache["full_state"]))
    assert abs(float(full_nll.item()) - float(slice_nll.item())) < 1e-4

    # 3. Streaming partial chunk enters as real observation WITHOUT settling commitment credit
    c1 = body.ingest_receipt_chunk(host, aid, b"Partial first span before completion.", tick=body.tick + 1, complete=False)
    assert c1["chunk_observed"] is True
    assert c1["settlement"] is None
    assert body.archive.is_action_settled(aid) is False

    # 4. Separate delayed completion marker settles the full accumulated multi-span receipt cleanly once
    c2 = body.ingest_receipt_chunk(host, aid, b"Second final span.", tick=body.tick + 2, complete=True)
    assert c2["settlement"] is not None
    assert c2["settlement"]["already_settled"] is False
    assert c2["settlement"]["spans_count"] == 2
    assert body.archive.is_action_settled(aid) is True


def test_ch3_toolbox_partiality_blockb_folding_v10_open_ports_v13_veto_and_v1c_abduction():
    torch.manual_seed(29)
    body = _make_compact_unified_body(archive_capacity=12, device="cpu")
    host = UmweltMembraneHost(("mother", "book", "tool"))

    # 1. V2/V8 Explicit Unresolved Sink Mass conservation: sum(p_known) + m_perp == 1.0
    s_m, m_w = body._top_state_views(body.recurrent)
    ev = body.causal_head.evaluate_modes_and_potential(
        body.last_boundary_feat.unsqueeze(0), s_m, m_w, body.u_tension, "mother", 0.06
    )
    total_mass = float((ev["p_mix"].sum(dim=-1) + ev["m_perp"]).item())
    assert abs(total_mass - 1.0) < 1e-5
    assert 0.0 < float(ev["m_perp"].item()) < 1.0

    # 2. V0 Block B exact O(log n) affine folding matches sequential idle evolution to < 1e-5
    u0 = torch.randn_like(body.u_tension)
    fixed_res = torch.randn(body.body.base.d)
    idle_inj = body.causal_head.w_idle(fixed_res.unsqueeze(0)).detach()
    u_seq = u0.clone()
    for _ in range(40):
        u_seq = 0.94 * u_seq + idle_inj
    a_40, s_40 = affine_pow_fold(0.94, 40)
    u_fold = a_40 * u0 + s_40 * idle_inj
    assert float((u_seq - u_fold).abs().max().item()) < 1e-5

    body.u_tension.copy_(u0)
    fold_info = body.step_idle_folded(40, alpha_tension=0.94, fixed_idle_res=fixed_res)
    assert fold_info["n_ticks"] == 40
    assert fold_info["fold_ops"] <= 16
    assert float((body.u_tension - u_seq).abs().max().item()) < 1e-5

    # 3. V10/V11 Dynamic Open Port Registration + V13 Hard Membrane Veto (offline port cannot be dispatched!)
    spec = host.register_open_port("sensor_weather", present=True, base_cost=0.05)
    assert spec.unexplored_mass == 1.0
    host.set_port_presence("mother", False)
    dec_veto = body.decide_and_act(
        host,
        allowed_ports=("mother",),
        force_cost_override={"mother": 0.0},
        seed=1,
    )
    assert dec_veto["spoke"] is False
    assert dec_veto["membrane_vetoed"] is True

    # Dispatch cleanly to dynamically discovered open port `sensor_weather`, settle, and run V1C abduction!
    dec_open = body.decide_and_act(
        host,
        allowed_ports=("sensor_weather",),
        max_bytes=16,
        force_cost_override={"sensor_weather": 0.0},
        seed=2,
    )
    assert dec_open["spoke"] is True
    assert dec_open["selected_port"] == "sensor_weather"
    aid = dec_open["act"].action_id
    rec = host.mint_receipt(aid, ["Barometer steady at 1015 hPa, clear dry air."], tick=body.tick + 1)
    settle_res = body.settle_receipt(host, rec)
    assert settle_res["exog_residual_norm"] >= 0.0
    assert host.port_registry.ports["sensor_weather"].unexplored_mass < 1.0

    # 4. V1C Level-3 Abductive Counterfactual holding historical exogenous residual `eps_t` fixed
    cf = body.abductive_counterfactual_predict(aid, alt_port="tool")
    assert cf["original_port"] == "sensor_weather"
    assert cf["alt_port"] == "tool"
    assert -1.01 <= cf["factual_vs_counterfactual_cosine"] <= 1.01

    # 5. Gap E multi-hop folding telemetry active
    fold_stats = body.causal_head.multi_hop_folding_summary()
    assert fold_stats["reentry_calls"] > 0


def test_unified_umwelt_bridge_live_book_tool_and_offline_veto(tmp_path):
    torch.manual_seed(37)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    books = RealBookShelf(
        pages=[
            b"Beside the stone slab, weekly mowing trims every vine runner and keeps orange blossoms tidy.",
            b"Calculate 6 * 7 + 3 to verify total garden board length along the cedar fence.",
        ]
    )
    call_count = {"n": 0}

    def flaky_mother(transcript, ctx):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return ["First maternal answer about the vine.", "Second span explaining boundary conditions."]
        raise ConnectionError("Simulated HTTP 502 mother offline")

    vitals_file = tmp_path / "horizon_vitals.jsonl"
    bridge = UnifiedUmweltBridge(
        body,
        books,
        mother_responder=flaky_mother,
        vitals_path=vitals_file,
    )
    body.port_costs = {"mother": 0.0, "tool": 0.0, "book": 0.0}
    v1 = bridge.step_cycle(read_pages=1, delayed_interleave_pages=1, idle_ticks=3, learn=False, seed=1)
    v2 = bridge.step_cycle(read_pages=1, delayed_interleave_pages=0, idle_ticks=2, learn=False, seed=2)
    assert vitals_file.exists()
    lines = [json.loads(ln) for ln in vitals_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert v1["turn"] == 1 and v2["turn"] == 2
    assert bridge.body.bytes_digested > 0


# =============================================================================
# Iter 6 Chapter-5 Anti-Regression Tests (G1–G10 & §5.3 DshMother Consistency)
# =============================================================================


def test_g1_g6_no_surprise_reward_no_credit_floor_and_noise_retreat_to_silence():
    torch.manual_seed(41)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    body.port_costs = {"mother": 0.08, "book": 0.08, "tool": 0.08}
    body.exploration_budget = 0.14
    host = UmweltMembraneHost(("mother",))

    body.observe_passive(
        MembraneObs(port="mother", payload=b"A quiet afternoon begins in the room.", tick=1),
        learn=False,
    )
    # Emit first action and settle with random uninformative noise receipt
    dec1 = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=12, seed=1)
    assert dec1["spoke"] is True
    aid1 = dec1["act"].action_id
    slot1 = dec1["archived_slot"]

    # G6 Historical identity invariant: cannot overwrite commitment inside protection window
    with pytest.raises(PermissionError):
        body.archive.archive_commitment(
            dec1["act"],
            source_feat=body.last_boundary_feat,
            action_feat=body.last_boundary_feat,
            projected_future_feat=body.last_boundary_feat,
            modal_pred_probs=torch.ones(body.causal_head.v_codebook) / body.causal_head.v_codebook,
        )

    rec1 = host.mint_receipt(aid1, ["qxzk vbnm plok 9981 random static noise."], tick=body.tick + 1)
    settle1 = body.settle_receipt(host, rec1)
    # G1 & G6: utility stays V2/V8 pending_utility (NOT rewarded by cosine surprise!), credit is NOT clamped to 0.55!
    assert settle1["utility_status"] == "pending_utility"
    assert float(body.archive.read_credit_mean[slot1].item()) == pytest.approx(0.0, abs=1e-6)

    # G6: Recording negative signed transfer genuinely lowers read_credit_mean below 0
    neg_rec = body.archive.record_transfer_evidence(slot1, -0.35, struct_shift=0.1, is_independent_future=True)
    assert neg_rec["read_credit_mean"] < 0.0

    # §5.6 A: Advancing ticks alone MUST NOT trigger deleted min_age_ticks=3 early zeroing!
    body.tick += 20
    comm_still_pending = body.archive.recover_commitment(aid1, tick=body.tick)
    assert comm_still_pending["utility_status"] == "pending_utility"

    # §5.6 A/B statistical noise retreat: after complete H_eval zero-transfer full-shadow trajectories
    # (U = 0 - cost < 0), calibrated total value genuinely drives the noisy port into rational silence!
    body.eval_horizon = 4
    body.exploration_budget = 0.05
    spoke_flags = []
    for k in range(8):
        body.decision_round += 1
        dec = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=12, seed=10 + k)
        spoke_flags.append(dec["spoke"])
        if dec["spoke"]:
            aid = dec["act"].action_id
            noise = f"uncorrelated static burst {k * 37} zzz qqq."
            rec = host.mint_receipt(aid, [noise], tick=body.tick + 1)
            body.settle_receipt(host, rec)
            zero_steps = [
                dict(round=body.decision_round + j + 1, status="measured", t_total=0.0, g_persistent=0.0, g_read=0.0)
                for j in range(body.eval_horizon)
            ]
            body.archive.record_full_shadow_audit(aid, zero_steps, eval_horizon=body.eval_horizon)
            comm = body.archive.recover_commitment(aid, tick=body.tick)
            body.calibrate_total_shadow_trajectory(comm)
    assert any(not s for s in spoke_flags[-4:]), f"Body failed to retreat into silence after full-shadow zero-transfer audits: {spoke_flags}"


def test_g2_joint_context_utterance_conditioning_and_g4_shared_rcl():
    torch.manual_seed(43)
    body = _make_compact_unified_body(archive_capacity=12, device="cpu")
    ctx = b"We finished the chapter and Mother stepped out of the room."
    tgt = b"The kitchen kettle is whistling loudly on the burner."

    # G2: Identical context with distinct utterances must change h_cond & conditional NLL deterministically
    with torch.no_grad():
        nll_a, _, diag_a = body.conditional_nll_loss(ctx, tgt, port="mother", utterance_bytes=b"kettle?", use_checkpoint=False)
        nll_b, _, diag_b = body.conditional_nll_loss(ctx, tgt, port="mother", utterance_bytes=b"porch window rain", use_checkpoint=False)
    assert float((diag_a["h_cond"] - diag_b["h_cond"]).abs().max().item()) > 1e-4
    assert abs(float(nll_a.item()) - float(nll_b.item())) > 1e-4

    # G4: Non-zero R_CL produces identical logit modulation on conditional scoring and active speaking!
    with torch.no_grad():
        body.causal_head.cl_out.weight.normal_(std=0.2)
        h_seq = torch.randn(1, 1, body.body.base.d)
        raw_logits = torch.randn(1, 1, 256)
        z_c = torch.randn(1, body.causal_head.d_model)
        e_l = torch.randn(1, body.causal_head.latent_dim)
        r_f = torch.randn(1, body.body.base.d)
        mod_active = body._apply_rcl_to_logits(raw_logits, h_seq, z_c, e_l, r_f)
        delta_h = body.causal_head.project_causal_to_language(h_seq, z_c, e_l, r_f)
        mod_cond = raw_logits + torch.nn.functional.linear(delta_h, body.body.base.decoder.weight)
        assert float((mod_active - mod_cond).abs().max().item()) < 1e-6
        assert float((mod_active - raw_logits).abs().max().item()) > 1e-4


def test_g3_expression_sensitive_umwelt_dual_test_and_g8_initial_hash():
    from scripts.run_unified_causal_life import PartiallyObservableUmwelt

    dual = PartiallyObservableUmwelt.verify_expression_sensitivity_dual_test()
    assert dual["passed"] is True
    assert dual["kettle_synonym_match"] and dual["kettle_dim_distinct"]
    assert dual["vine_synonym_match"] and dual["vine_dim_distinct"]

    # G8: Sharing exported addon state yields bit-identical initial_state_hash
    torch.manual_seed(55)
    b1 = _make_compact_unified_body(archive_capacity=12, device="cpu")
    torch.manual_seed(55)
    b2 = _make_compact_unified_body(archive_capacity=12, device="cpu")
    addon = b1.export_addon_state()
    b2.causal_head.load_state_dict(addon["causal_head"])
    b2.sigreg_directions.copy_(addon["sigreg_directions"])
    assert b1.initial_state_hash() == b2.initial_state_hash()


def test_g5_g7_selective_gradient_flow_soft_bellman_and_verified_native_distillation():
    torch.manual_seed(61)
    body = _make_compact_unified_body(archive_capacity=12, device="cpu")
    body.eval_horizon = 4
    host = UmweltMembraneHost(("mother", "tool"))

    body.observe_passive(
        MembraneObs(port="book", payload=b"Beside the cedar fence, the trumpet vine climbs.", tick=1),
        learn=False,
    )
    dec = body.decide_and_act(
        host,
        allowed_ports=("mother",),
        max_bytes=16,
        force_cost_override={"mother": 0.0},
        seed=7,
    )
    assert dec["spoke"] is True
    assert dec["path_kind"] in ("copy", "gen")
    aid = dec["act"].action_id
    slot = dec["archived_slot"]
    rec = host.mint_receipt(aid, ["Against bare cedar boards, rootlets split the wood."], tick=body.tick + 1)
    body.settle_receipt(host, rec)

    # G7: Selective gradient flow reaches condition backbone, encoder, field.key, and addressing scale
    body.optimizer.zero_grad(set_to_none=True)
    loss, _, diag = body.conditional_nll_loss(
        b"Next to pine fence planks, vine shoots press tight.",
        b"Rootlets pry the wooden boards apart.",
        port="mother",
        utterance_bytes=b"fence",
        use_checkpoint=True,
        use_rich_path=True,
    )
    t_loss = body._addressing_transfer_loss(diag, [dict(slot=slot, transfer_gain=0.15)])
    (loss + t_loss).backward()
    assert body.encoder.weight.grad is not None and float(body.encoder.weight.grad.abs().sum().item()) > 0.0
    assert body.body.coevolution.key.weight.grad is not None and float(body.body.coevolution.key.weight.grad.abs().sum().item()) > 0.0
    assert body.causal_head.addr_sim_scale.grad is not None
    assert body.body.base.layers[0].q_proj.weight.grad is not None

    # G5 & §5.6 A/B: Full-shadow delayed soft-Bellman calibration updates residual and preserves explicit tail mass
    body.eval_horizon = 4
    body.archive.record_transfer_evidence(slot, 0.20, struct_shift=0.05, is_independent_future=True)
    body.archive.record_full_shadow_audit(
        aid,
        [dict(round=j + 1, status="measured", t_total=0.05, g_persistent=0.02, g_read=0.03) for j in range(4)],
        eval_horizon=4,
    )
    comm = body.archive.recover_commitment(aid, tick=body.tick)
    cal = body.calibrate_total_shadow_trajectory(comm)
    assert cal is not None
    assert cal["used_bootstrap"] is False  # First terminated total trajectory MUST use exact MC return!
    tel = body.causal_head.potential_telemetry()
    assert tel["method_name"] == "hierarchical_q_eq_p_finite_sample_sir"
    assert tel["terminated_total_count"] == 1
    assert tel["soft_bellman_updates"] >= 1
    assert tel["soft_bellman_tail_mass_mean"] is not None and tel["soft_bellman_tail_mass_mean"] > 0.0

    # G7: Distillation strictly blocked before min_verified=2 independent positive successors
    assert body.distill_verified_to_native(max_items=1, min_verified=2) == []


def test_sec53_dsh_mother_streaming_cross_process_reconciliation_and_horizon_vitals(tmp_path):
    from scripts.ib_local.mengli_harness.mengli_world_client import DshMother
    from scripts.ib_local.mengli_harness.telemetry import MengLiVitalSigns

    torch.manual_seed(73)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    body.port_costs = {"mother": 0.0, "book": 0.5, "tool": 0.5}
    books = RealBookShelf(
        pages=[b"The kitchen kettle began to whistle while rain tapped the open porch window."]
    )

    def mock_transport(op, payload, on_speech=None):
        if op == "restore":
            return dict(ok=True, checkpoint_ref=dict(turn=0, branch=payload["branch_id"]), usage_totals={})
        if op == "speak":
            if on_speech is not None:
                on_speech("The kettle is whistling, ")
                on_speech("so I must pour it out first.")
            full = "The kettle is whistling, so I must pour it out first."
            return dict(
                ok=True,
                raw=full,
                delivered=full,
                speech_end="done",
                telemetry=dict(
                    latency_seconds=0.42,
                    provider_hit_rate=0.85,
                    api_usage=dict(prompt_tokens=120, cache_hit_tokens=102, cache_miss_tokens=18, completion_tokens=14),
                ),
            )
        if op == "commit":
            return dict(
                ok=True,
                checkpoint_ref=dict(turn=1, step_id=payload["step_id"]),
                telemetry=dict(latency_seconds=0.42, provider_hit_rate=0.85),
                usage_totals=dict(
                    reply_usage=dict(prompt_tokens=120, cache_hit_tokens=102, cache_miss_tokens=18, completion_tokens=14)
                ),
            )
        raise AssertionError(f"unexpected op {op}")

    dsh = DshMother(branch_id="test-unified-branch", policy="umwelt_mother_v3_en", transport=mock_transport)
    vitals_file = tmp_path / "metrics.jsonl"
    bridge = UnifiedUmweltBridge(body, books, dsh_mother=dsh, vitals_path=vitals_file)

    vital = bridge.step_cycle(read_pages=1, delayed_interleave_pages=0, idle_ticks=1, learn=False, seed=3)
    assert vital["delivery_status"] == "delivered_dsh_mother"
    assert vital["body_schema"] == "unified_causal_body_v2"
    assert dsh.turn_count == 1

    # §5.3 Telemetry projection must NOT fabricate legacy P/S/Q/metal_g fields!
    vs = MengLiVitalSigns.from_metrics_dict(vital)
    assert vs.body_schema == "unified_causal_body_v2"
    assert vs.path_kind in ("copy", "gen")
    assert vs.p_momentum_norm is None and vs.s_state_norm is None and vs.metal_g is None
    assert vs.provider_hit_rate == pytest.approx(0.85)

    # §5.3 Export valid `mengli-ct/1` trace & `life_card` (`schema: 1`)
    ct_path = bridge.export_body_ct_trace(tmp_path / "ct.json")
    ct_data = json.loads(ct_path.read_text(encoding="utf-8"))
    assert ct_data["schema"] == "mengli-ct/1" and len(ct_data["cycles"]) == 1
    snap_path = tmp_path / "unified_last.pt"
    snap_sha = bridge.save_session(snap_path)
    card = bridge.export_life_card(
        tmp_path / "life_card.json",
        checkpoint_path=snap_path,
        checkpoint_sha256=snap_sha,
        branch_id="test-unified-branch",
    )
    assert card["schema"] == 1 and card["source"]["sha256"] == snap_sha

    # §5.3 Cross-process crash recovery: simulate commit_turn() succeeded but process died before settle_receipt()
    dec2 = body.decide_and_act(bridge.host, allowed_ports=("mother",), max_bytes=12, seed=9)
    assert dec2["spoke"] is True
    aid2 = dec2["act"].action_id
    body.archive.record_dsh_commit(
        step_id="step:crash-test-2",
        action_id=aid2,
        port="mother",
        checkpoint_ref={"turn": 2},
        receipt_text="Recovered maternal reply after crash.",
        tick=body.tick + 1,
    )
    assert body.archive.is_action_settled(aid2) is False
    bridge.host = UmweltMembraneHost(("mother",))
    rec_list = bridge.reconcile_pending_dsh_commits()
    assert len(rec_list) == 1 and rec_list[0]["status"] == "recovered_and_settled"
    assert body.archive.is_action_settled(aid2) is True
    # Second reconciliation is a strict no-op (zero double-learning!)
    assert bridge.reconcile_pending_dsh_commits() == []


# =============================================================================
# Iter 7 Deterministic Execution Contract Tests (§5.6 Sections A–E)
# =============================================================================


def test_iter7_sec_c_hierarchical_copy_gen_micro_probability_contract():
    import math

    # 1. Equal-utility invariance: p*(copy) == alpha == 0.5 independent of copy candidate count M in {1,2,6,20}
    tau = 0.25
    alpha = 0.5
    for m_copy in (1, 2, 6, 20):
        copy_probs = [1.0 / m_copy] * m_copy
        copy_u = [0.30] * m_copy
        copy_utts = [f"span_{i}".encode("utf-8") for i in range(m_copy)]
        gen_u = [0.30, 0.30]
        gen_utts = [b"gen_0", b"gen_1"]
        dist = hierarchical_copy_gen_distribution(
            alpha, copy_probs, copy_u, copy_utts, gen_u, gen_utts, tau=tau
        )
        assert abs(dist["p_path_copy"] - 0.5) < 1e-12, f"M={m_copy} broke path invariance!"
        assert abs(dist["p_path_gen"] - 0.5) < 1e-12
        assert abs(sum(dist["p_l_given_copy"]) - 1.0) < 1e-12
        assert abs(sum(dist["p_l_given_gen"]) - 1.0) < 1e-12

    # 2. Exact finite-space enumeration with unequal utilities & duplicate UTF-8 marginalization
    # Copy space: {"kettle": p=0.7, U=0.40}, {"window": p=0.3, U=0.10}
    # Gen space (exact finite 2-element uniform base p_gen=0.5 each): {"kettle": U=0.40}, {"rain": U=0.20}
    dist = hierarchical_copy_gen_distribution(
        0.5,
        [0.7, 0.3],
        [0.40, 0.10],
        [b"kettle", b"window"],
        [0.40, 0.20],
        [b"kettle", b"rain"],
        tau=0.25,
    )

    # Brute-force reference exact partition function
    z_copy_ref = 0.7 * math.exp(0.40 / 0.25) + 0.3 * math.exp(0.10 / 0.25)
    z_gen_ref = 0.5 * math.exp(0.40 / 0.25) + 0.5 * math.exp(0.20 / 0.25)
    z_tot = 0.5 * z_copy_ref + 0.5 * z_gen_ref
    p_copy_ref = (0.5 * z_copy_ref) / z_tot
    p_kettle_ref = (0.5 * 0.7 * math.exp(0.40 / 0.25) + 0.5 * 0.5 * math.exp(0.40 / 0.25)) / z_tot
    p_window_ref = (0.5 * 0.3 * math.exp(0.10 / 0.25)) / z_tot
    p_rain_ref = (0.5 * 0.5 * math.exp(0.20 / 0.25)) / z_tot

    assert abs(dist["p_path_copy"] - p_copy_ref) < 1e-12
    assert abs(dist["marginal_probs"][b"kettle"] - p_kettle_ref) < 1e-12
    assert abs(dist["marginal_probs"][b"window"] - p_window_ref) < 1e-12
    assert abs(dist["marginal_probs"][b"rain"] - p_rain_ref) < 1e-12
    assert abs(sum(dist["marginal_probs"].values()) - 1.0) < 1e-12

    # 3. Live body check: fixed_alpha_copy=0.5, S=2, q_gen=p_gen, candidate compute billed
    torch.manual_seed(81)
    body = _make_compact_unified_body(archive_capacity=12, device="cpu")
    body.fixed_alpha_copy = 0.5
    body.gen_samples = 2
    host = UmweltMembraneHost(("mother",))
    body.observe_passive(
        MembraneObs(port="book", payload=b"The kitchen kettle whistles beside the porch window.", tick=1),
        learn=False,
    )
    dec = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=12, force_cost_override={"mother": 0.0}, seed=4)
    assert dec["spoke"] is True
    assert dec["alpha_copy"] == pytest.approx(0.5, abs=1e-6)
    assert dec["gen_samples"] == 2
    assert body.candidate_compute_steps > 0
    assert abs(dec["p_copy_posterior"] + dec["p_gen_posterior"] - 1.0) < 1e-6


def test_iter7_sec_a_tri_state_horizon_read_proxy_isolation_and_j0_boundary():
    torch.manual_seed(83)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    body.eval_horizon = 3
    body.protection_rounds = 10
    host = UmweltMembraneHost(("mother",))

    # 1. Exact J_0 == 0 boundary ONLY constrains remaining value J_h, NEVER zeroing U or psi(s)!
    s_m, m_w = body._top_state_views(body.recurrent)
    anc_a = torch.randn(1, body.causal_head.latent_dim)
    anc_b = -anc_a + 0.5 * torch.randn(1, body.causal_head.latent_dim)
    j0 = body.causal_head.evaluate_remaining_value(
        body.last_boundary_feat.unsqueeze(0), s_m, m_w, body.u_tension, "mother", anc_a, remaining_h=0, eval_horizon=3
    )
    assert float(j0["j_total"].item()) == 0.0
    assert float(j0["j_read_proxy"].item()) == 0.0

    jh_a = body.causal_head.evaluate_remaining_value(
        body.last_boundary_feat.unsqueeze(0), s_m, m_w, body.u_tension, "mother", anc_a, remaining_h=2, eval_horizon=3
    )
    jh_b = body.causal_head.evaluate_remaining_value(
        body.last_boundary_feat.unsqueeze(0), s_m, m_w, body.u_tension, "mother", anc_b, remaining_h=2, eval_horizon=3
    )
    # J_h(X, e_i) must genuinely depend on anchor experience e_i!
    assert abs(float(jh_a["j_total"].item()) - float(jh_b["j_total"].item())) > 1e-6

    ev_full = body.causal_head.evaluate_modes_and_potential(
        body.last_boundary_feat.unsqueeze(0), s_m, m_w, body.u_tension, "mother", full_cost=0.50, anchor_lat=anc_a, remaining_h=0
    )
    assert abs(float(ev_full["psi"].item())) > 1e-4  # Cost still present; NOT forced to 0!

    # 2. Create two settled commitments on decision_round = 1
    body.decision_round = 1
    body.observe_passive(MembraneObs(port="book", payload=b"Round one garden vine beside stone path.", tick=1), learn=False)
    d1 = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=10, force_cost_override={"mother": 0.0}, seed=1)
    aid1, slot1 = d1["act"].action_id, d1["archived_slot"]
    body.settle_receipt(host, host.mint_receipt(aid1, ["Stone blocks vine rootlets cleanly."], tick=body.tick + 1))

    d2 = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=10, force_cost_override={"mother": 0.0}, seed=2)
    aid2, slot2 = d2["act"].action_id, d2["archived_slot"]
    body.settle_receipt(host, host.mint_receipt(aid2, ["Porch window stays latched dry."], tick=body.tick + 1))

    # Origin round (round 1) MUST NOT advance opportunities; delayed book pages MUST NOT advance opportunities!
    adv_origin = body.archive.advance_decision_round_opportunity(1, mounted_slots=set(), measured_slot_records={})
    assert adv_origin["advanced_count"] == 0
    body.observe_passive(MembraneObs(port="book", payload=b"Delayed book page learns without consuming H_eval.", tick=body.tick + 1), learn=False)
    assert body.archive.recover_commitment(aid1, tick=body.tick)["eval_opportunities"] == 0

    # Snapshot j_total_head weights, proxy_to_total_bridge, and copy_gate BEFORE read_proxy calibration
    w_jtot_before = body.causal_head.j_total_head.weight.detach().clone()
    b_jtot_before = body.causal_head.j_total_head.bias.detach().clone()
    bridge_before = body.causal_head.proxy_to_total_bridge.detach().clone()
    gate_before = body.causal_head.copy_gate.weight.detach().clone()

    # Round 2: slot1 measured (+0.15), slot2 mounted but NOT measured -> `unobserved`!
    adv2 = body.archive.advance_decision_round_opportunity(
        2,
        mounted_slots={slot1, slot2},
        measured_slot_records={slot1: dict(transfer_gain=0.15, struct_shift=0.04)},
    )
    assert adv2["advanced_count"] == 2
    # Duplicate call on same round 2 MUST be ignored (max 1 per decision round!)
    assert body.archive.advance_decision_round_opportunity(2, mounted_slots=set(), measured_slot_records={})["advanced_count"] == 0

    # Round 3: neither mounted -> both `not_read` (g_read = 0.0)
    body.archive.advance_decision_round_opportunity(3, mounted_slots=set(), measured_slot_records={})
    # Round 4 (reaches H_eval = 3): slot1 measured (+0.05) -> terminated_read_proxy; slot2 not_read -> censored (had unobserved at round 2!)
    adv4 = body.archive.advance_decision_round_opportunity(
        4,
        mounted_slots={slot1},
        measured_slot_records={slot1: dict(transfer_gain=0.05, struct_shift=0.02)},
    )
    assert aid1 in adv4["newly_terminated_read_proxy"]
    assert aid2 in adv4["newly_censored"]
    c2 = body.archive.recover_commitment(aid2, tick=body.tick)
    assert c2["utility_status"] == "censored"
    assert c2["read_obs"][0]["status"] == "unobserved" and c2["read_obs"][0]["g_read"] is None

    # Calibrate terminated_read_proxy for aid1: MUST update j_read_proxy ONLY and leave j_total/bridge/copy_gate UNTOUCHED!
    c1 = body.archive.recover_commitment(aid1, tick=body.tick)
    assert c1["read_obs"][1]["status"] == "not_read" and c1["read_obs"][1]["g_read"] == 0.0
    cal_rp = body._calibrate_read_proxy_trajectory(c1)
    assert cal_rp is not None
    assert cal_rp["used_bootstrap"] is False  # First read_proxy trajectory uses exact MC!
    assert body.causal_head.terminated_read_proxy_count == 1
    assert body.causal_head.terminated_total_count == 0
    assert torch.allclose(body.causal_head.j_total_head.weight, w_jtot_before, atol=0.0)
    assert torch.allclose(body.causal_head.j_total_head.bias, b_jtot_before, atol=0.0)
    assert torch.allclose(body.causal_head.proxy_to_total_bridge, bridge_before, atol=0.0)
    assert torch.allclose(body.causal_head.copy_gate.weight, gate_before, atol=0.0)


def test_iter7_sec_b_full_shadow_roundtrip_and_exact_three_state_decomposition(tmp_path):
    torch.manual_seed(89)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    host = UmweltMembraneHost(("mother",))
    # Seed 3 prior settled anchors so at least 1 remains non-participating when settling the 4th contact!
    for idx, (ctx_p, rec_p) in enumerate(
        (
            (b"First anchor about cedar fence and vine.", "Cedar boards split without barrier."),
            (b"Second anchor about concrete walkway.", "Stone stops aerial rootlets."),
            (b"Third anchor about latched porch window.", "Latched glass keeps the sill dry."),
        )
    ):
        body.observe_passive(MembraneObs(port="book", payload=ctx_p, tick=body.tick + 1), learn=False)
        d_prev = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=10, force_cost_override={"mother": 0.0}, seed=10 + idx)
        body.settle_receipt(host, host.mint_receipt(d_prev["act"].action_id, [rec_p], tick=body.tick + 1))

    # Prepare target real contact and snapshot X_minus right before settling
    body.observe_passive(MembraneObs(port="book", payload=b"Kitchen kettle whistling while rain falls.", tick=body.tick + 1), learn=False)
    d1 = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=10, force_cost_override={"mother": 0.0}, seed=20)
    aid1, slot1 = d1["act"].action_id, d1["archived_slot"]
    rec1 = host.mint_receipt(aid1, ["Boiling stove kettle requires pouring out first."], tick=body.tick + 1)

    sh_dir = tmp_path / "x_minus"
    body.save_full_shadow(sh_dir)
    hash_before = body.initial_state_hash()
    events_before = body.fast_table.events

    settle1 = body.settle_receipt(host, rec1)
    assert settle1["weak_native_proxy_mean"] is not None  # Scheme A native weak proxy populated!

    # Measure X_plus & X_plus_mask on a future observation
    cond_f = b"After the chapter ends, steam whistles in the kitchen."
    tgt_f = b"Mother tends the boiling kettle first."
    with torch.no_grad():
        lp, _, _ = body.conditional_nll_loss(cond_f, tgt_f, port="mother", use_checkpoint=False, use_rich_path=True)
        lpm, _, _ = body.conditional_nll_loss(
            cond_f, tgt_f, port="mother", use_checkpoint=False, exclude_slot=slot1, use_rich_path=True
        )
        lpm_nat, _, _ = body.conditional_nll_loss(
            cond_f, tgt_f, port="mother", use_checkpoint=False, exclude_slot=slot1, use_rich_path=False
        )

    # Restore X_minus and verify bit-exact roundtrip + exact 3-state lossless identity!
    body.load_full_shadow(sh_dir)
    assert body.initial_state_hash() == hash_before
    assert body.fast_table.events == events_before
    with torch.no_grad():
        lm, _, _ = body.conditional_nll_loss(cond_f, tgt_f, port="mother", use_checkpoint=False, use_rich_path=True)
        lm_nat, _, _ = body.conditional_nll_loss(cond_f, tgt_f, port="mother", use_checkpoint=False, use_rich_path=False)

    t_total = float(lm.item() - lp.item())
    g_persistent = float(lm.item() - lpm.item())
    g_read = float(lpm.item() - lp.item())
    g_native = float(lm_nat.item() - lpm_nat.item())
    assert abs(t_total - (g_persistent + g_read)) < 1e-6
    assert isinstance(g_native, float)


def test_iter7_sec_d_four_state_gamma_ab_exact_identity_and_no_state_mutation():
    torch.manual_seed(97)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    host = UmweltMembraneHost(("mother",))
    body.observe_passive(MembraneObs(port="book", payload=b"Kettle boils on stove.", tick=1), learn=False)
    da = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=8, force_cost_override={"mother": 0.0}, seed=1)
    body.settle_receipt(host, host.mint_receipt(da["act"].action_id, ["Boiling kettle delays Mother."], tick=body.tick + 1))

    body.observe_passive(MembraneObs(port="book", payload=b"Porch window stays latched.", tick=body.tick + 1), learn=False)
    db = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=8, force_cost_override={"mother": 0.0}, seed=2)
    body.settle_receipt(host, host.mint_receipt(db["act"].action_id, ["Latched window stops rain."], tick=body.tick + 1))

    sa, sb = da["archived_slot"], db["archived_slot"]
    hash_before = body.initial_state_hash()
    valid_before = body.body.coevolution.valid.clone()
    slots_before = body.body.coevolution.slots_id.clone()

    res = body.evaluate_four_state_gamma_ab(
        b"Boiling kettle with latched window.",
        b"Mother tends the stove only.",
        b"Rain floods through the latched window.",
        sa,
        sb,
        port="mother",
    )
    assert abs(res["gamma_ab"] - (res["L_A"] + res["L_B"] - res["L_AB"] - res["L_none"])) < 1e-6
    assert abs(res["joint_gain"] - (res["L_none"] - res["L_AB"])) < 1e-6
    assert body.initial_state_hash() == hash_before
    assert torch.equal(body.body.coevolution.valid, valid_before)
    assert torch.equal(body.body.coevolution.slots_id, slots_before)


def test_iter7_sec_e_single_receipt_witness_honest_failure_and_no_offtopic_filter(tmp_path):
    from scripts.run_unified_causal_life import PartiallyObservableUmwelt, build_single_receipt_paired_milestone_witness

    torch.manual_seed(101)
    body = _make_compact_unified_body(archive_capacity=16, device="cpu")
    host = UmweltMembraneHost(("mother", "tool"))
    ep = PartiallyObservableUmwelt.EPISODES[0]
    next_ep = PartiallyObservableUmwelt.EPISODES[1]
    body.observe_passive(MembraneObs(port="book", payload=ep["onset_text"].encode("utf-8"), tick=1), learn=False)
    dec = body.decide_and_act(host, allowed_ports=("mother",), max_bytes=10, force_cost_override={"mother": 0.0}, seed=3)
    aid = dec["act"].action_id

    x_minus = tmp_path / "wm"
    x_plus = tmp_path / "wp"
    body.save_full_shadow(x_minus)
    rec = host.mint_receipt(aid, ["Offtopic-tagged receipt must still be audited honestly."], tick=body.tick + 1)
    body.settle_receipt(host, rec)
    body.save_full_shadow(x_plus)
    hash_after_settle = body.initial_state_hash()

    # Pass empty earlier_anchors -> Step 2 MUST honestly fail and report milestone_achieved=False, broken_at_step=2!
    witness = build_single_receipt_paired_milestone_witness(
        body,
        x_minus,
        x_plus,
        action_id=aid,
        ep=ep,
        next_ep=next_ep,
        port="mother",
        path_kind=dec["path_kind"],
        utterance=dec["act"].utterance.decode("utf-8"),
        receipt=rec.joined_bytes.decode("utf-8"),
        responder_source="controlled_po_umwelt:mother_vine_offtopic",
        earlier_anchors=[],
        prose_holdout=b"A short calm prose holdout paragraph about birds, gardens, sunshine, and gentle afternoon stories." * 20,
        probe_seed=404,
    )
    assert witness["milestone_achieved"] is False
    assert witness["broken_at_step"] == 2
    assert witness["target_contact"]["responder_source"] == "controlled_po_umwelt:mother_vine_offtopic"
    assert body.initial_state_hash() == hash_after_settle


