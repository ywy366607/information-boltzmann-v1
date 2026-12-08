"""Mathematical contract and 16351-defect root-dissolution tests for UnifiedCausalBody."""
from __future__ import annotations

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
    solve_preconditioned_constrained_revision,
)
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
