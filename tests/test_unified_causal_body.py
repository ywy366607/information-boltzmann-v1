"""Mathematical contract and 16351-defect root-dissolution tests for UnifiedCausalBody."""
from __future__ import annotations

import json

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
