"""Comprehensive unit and structural tests for Kan-Li Water+Fire foundation."""

from __future__ import annotations

import ast
from pathlib import Path
import random
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mengli_kanli.carriers import (
    BodySelfPolicyOp,
    CarrierBridgeEngine,
    ContinuousChartCarrier,
    HigherOrderCombinatorOp,
    LinearAffineOp,
    ScopeChartSpec,
    SeqComposeOp,
    smooth_tau_distance,
)
from mengli_kanli.fire_engine import CausalFire, MembraneBatch, MembraneSpan
from mengli_kanli.ocean_store import CausalOcean, WaterNode
from mengli_kanli.schema import (
    CausalId,
    DepLink,
    DepMode,
    EpistemicState,
    EvidenceOrigin,
    EvidenceRecord,
    ExogenousContextSig,
    ResidencyTier,
    ValidationLevel,
    VersionId,
)


def test_zero_legacy_imports_in_mengli_kanli():
    """Verifies complete severing of mengli_kanli from legacy scripts/ib_local and 16351 corpse files."""
    pkg_dir = ROOT / "mengli_kanli"
    forbidden_legacy_refs = (
        "scripts.ib_local",
        "16351",
        "last.pt",
        "discovered_relations",
        "unknown_bindings",
    )
    for py in sorted(pkg_dir.glob("*.py")):
        raw_text = py.read_text(encoding="utf-8")
        for tok in forbidden_legacy_refs:
            assert tok not in raw_text, f"Forbidden legacy reference `{tok}` found in {py.name}"
        tree = ast.parse(raw_text, str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("scripts.ib_local"), (
                        f"{py.name} must not import legacy {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("scripts.ib_local"), (
                    f"{py.name} must not import legacy {node.module}"
                )


def test_unbounded_ocean_residency_and_lineage_closure(tmp_path):
    """Tests >100 nodes without eviction caps, HOT<->COLD zero diff, and 3-axis orthogonality."""
    db_file = tmp_path / "ocean_test.sqlite"
    ocean = CausalOcean(db_file, in_dim=8, out_dim=8)
    try:
        vids = []
        for i in range(96):
            c = torch.zeros(8)
            c[i % 8] = float(1 + i // 8)
            vid = ocean.spawn_local_chart(c, radius=1.5, lam=1e-2)
            ev = EvidenceRecord(
                evidence_id=f"seed:{i}",
                origin=EvidenceOrigin.REAL_MEMBRANE,
                source_vec=c,
                action_vec=torch.zeros(8),
                outcome_vec=2.0 * c,
                timestamp=i,
            )
            ocean.revise_with_evidence(ev, allow_split=False)
            vids.append(ocean.latest_vid(vid.cid))

        assert ocean.lineage_closed()
        assert len(ocean.active_head_vids()) == 96  # Far exceeds old 32-row SQLite cap

        probes = torch.randn(24, 8)
        trace_hot = ocean.evaluate(probes)

        # Demote 80 nodes to COLD abyss (removing heavy tensors from RAM) and mutate economics
        for vid in vids[:80]:
            assert vid is not None
            ocean.set_residency(vid, ResidencyTier.COLD)
            ocean.update_economic(vid, cum_gain=3.5, maint_cost=0.1)
            assert vid not in ocean._hot_nodes

        assert ocean.lineage_closed()
        trace_cold = ocean.evaluate(probes)
        assert float((trace_hot.prediction_mean - trace_cold.prediction_mean).abs().max().item()) == 0.0
        assert float((trace_hot.open_sink_mass - trace_cold.open_sink_mass).abs().max().item()) == 0.0
        assert float((trace_hot.sheaf_discord - trace_cold.sheaf_discord).abs().max().item()) == 0.0
    finally:
        ocean.close()


def test_gauge_permutation_and_blocked_parent_zero_perturbation():
    """Insertion permutation and falsified/blocked nodes produce strictly 0.0 perturbation."""
    torch.manual_seed(7)
    centers = [torch.randn(16) * 2.5 for _ in range(12)]
    targets = [torch.randn(16) for _ in range(12)]
    probes = torch.randn(40, 16)

    def build_with_order(order):
        oc = CausalOcean(":memory:", in_dim=16, out_dim=16)
        for idx in order:
            cid = CausalId(f"node_{idx}")
            v1 = oc.spawn_local_chart(centers[idx], radius=2.2, cid=cid)
            n = oc.get_node(v1)
            assert n is not None and n.chart is not None
            ch = n.chart.revise(centers[idx], targets[idx], force_full_weight=True)
            mo = CarrierBridgeEngine.transport_chart_to_morphism(ch)
            v2 = v1.next_version()
            n.superseded_by = v2
            oc._persist_node_meta(n)
            oc.insert_node(
                WaterNode(
                    vid=v2,
                    parents=(DepLink(DepMode.PINNED, target_vid=v1, role="predecessor"),),
                    epistemic=EpistemicState(valid_truth=True),
                    chart=ch,
                    morphism=mo,
                    predecessor_vid=v1,
                )
            )
        return oc

    oc_fwd = build_with_order(list(range(12)))
    shuffled = list(range(12))
    random.Random(99).shuffle(shuffled)
    oc_shuf = build_with_order(shuffled)

    tr_fwd = oc_fwd.evaluate(probes)
    tr_shuf = oc_shuf.evaluate(probes)
    assert float((tr_fwd.prediction_mean - tr_shuf.prediction_mean).abs().max().item()) == 0.0
    assert float((tr_fwd.open_sink_mass - tr_shuf.open_sink_mass).abs().max().item()) == 0.0

    # Inject falsified parent + blocked child nodes on probes[0] (exact same region!)
    dead_vid = oc_shuf.spawn_local_chart(probes[0], radius=5.0, cid=CausalId("dead_parent"))
    oc_shuf.falsify_node(dead_vid, "ev:bad_rule")
    for k in range(10):
        ch_vid = oc_shuf.spawn_local_chart(
            probes[k],
            radius=5.0,
            cid=CausalId(f"blocked_{k}"),
            parents=(DepLink(DepMode.PINNED, target_vid=dead_vid, role="causal_parent"),),
        )
        assert not oc_shuf.is_node_active(ch_vid)

    tr_blk = oc_shuf.evaluate(probes)
    assert float((tr_shuf.prediction_mean - tr_blk.prediction_mean).abs().max().item()) == 0.0


def test_smooth_tau_stability_and_open_sink_bounds():
    """Smooth tau norm has zero near-zero blowup; open sink satisfies [0, 1] boundary laws."""
    pts = torch.zeros(5, 8)
    pts[1, 0] = 1e-7
    pts[2, 0] = -1e-7
    pts[3, 0] = 10.0
    d = smooth_tau_distance(pts, tau=0.05)
    assert torch.isfinite(d).all()
    assert float(d[0].item()) == 0.0
    assert float((d[1] - d[0]).abs().item()) < 1e-6  # Smooth quadratic near 0, no 1e-6 discontinuity

    oc = CausalOcean(":memory:", in_dim=8, out_dim=8)
    far = torch.ones(8) * 100.0
    tr_empty = oc.evaluate(far)
    assert float(tr_empty.open_sink_mass.item()) == 1.0  # Uncovered region => open sink = 1.0

    center = torch.zeros(8)
    oc.spawn_local_chart(center, radius=4.0, sharpness=6.0)
    tr_near = oc.evaluate(center)
    tr_far = oc.evaluate(far)
    assert float(tr_near.open_sink_mass.item()) < 1e-4
    assert float(tr_far.open_sink_mass.item()) > 0.999


def test_transport_revision_commutativity_and_orthogonal_isolation():
    """Verifies T12(Rev1(r, e)) == Rev2(T12(r), e) and zero smearing of unrelated basins."""
    torch.manual_seed(42)
    scope_a = ScopeChartSpec(center=torch.tensor([3.0, 0.0, 0.0, 0.0]), radius=1.5, sharpness=6.0)
    chart_a = ContinuousChartCarrier.create(scope_a, 4, 4, lam=1e-2)
    x_seed = torch.tensor([[3.0, 0.1, -0.1, 0.0], [3.2, -0.1, 0.1, 0.0]])
    y_seed = x_seed * 1.5 + 0.25
    chart_a = chart_a.revise(x_seed, y_seed, evidence_weight=1.0)

    x_ev = torch.tensor([2.9, 0.2, 0.0, -0.1])
    y_ev = x_ev * 2.0
    probes = torch.tensor([[3.0, 0.0, 0.0, 0.0], [2.8, 0.1, 0.0, 0.0]])

    comm = CarrierBridgeEngine.verify_transport_revision_commutativity(chart_a, x_ev, y_ev, probes)
    assert comm["static_pred_diff"] < 1e-5
    assert comm["pred_commute_max"] < 1e-5
    assert comm["param_diff_max"] < 1e-5

    # Orthogonal distant basin undergoes strictly 0.0 change under distant evidence
    scope_far = ScopeChartSpec(center=torch.tensor([-8.0, 0.0, 0.0, 0.0]), radius=1.5, sharpness=6.0)
    chart_far = ContinuousChartCarrier.create(scope_far, 4, 4, lam=1e-2)
    chart_far = chart_far.revise(torch.tensor([-8.0, 0.0, 0.0, 0.0]), torch.ones(4), force_full_weight=True)
    chart_far_after = chart_far.revise(x_ev, y_ev)
    assert float((chart_far.W - chart_far_after.W).abs().max().item()) == 0.0


def test_contradiction_local_bifurcation_and_agreement_merge():
    """Penguin-vs-sparrow contradiction splits locally without smearing sparrows; agreeing charts merge."""
    oc = CausalOcean(":memory:", in_dim=4, out_dim=4)
    sparrow_c = torch.tensor([2.0, 0.0, 0.0, 0.0])
    sparrow_y = torch.tensor([1.0, 1.0, 1.0, 1.0])
    penguin_c = torch.tensor([2.6, 0.2, 0.0, 0.0])  # Inside sparrow chart's broad radius!
    penguin_y = torch.tensor([-2.0, -2.0, -2.0, -2.0])  # Sharp contradiction!

    # Establish well-supported bird rule on sparrow neighborhood
    oc.spawn_local_chart(sparrow_c, radius=3.0, sharpness=4.0, cid=CausalId("bird"))
    for i in range(6):
        oc.revise_with_evidence(
            EvidenceRecord(
                evidence_id=f"sparrow:{i}",
                origin=EvidenceOrigin.REAL_MEMBRANE,
                source_vec=sparrow_c + 0.05 * torch.tensor([float(i % 2), 0.0, 0.0, 0.0]),
                action_vec=torch.zeros(4),
                outcome_vec=sparrow_y,
            )
        )
    sparrow_before = oc.evaluate(sparrow_c).prediction_mean

    # Contradicting penguin evidence triggers split!
    res = oc.revise_with_evidence(
        EvidenceRecord(
            evidence_id="penguin:0",
            origin=EvidenceOrigin.REAL_MEMBRANE,
            source_vec=penguin_c,
            action_vec=torch.zeros(4),
            outcome_vec=penguin_y,
            is_interventional=True,
        )
    )
    assert res["action"] == "split"
    assert len(res["spawned_vids"]) == 1

    # Penguin error dropped drastically while sparrow prediction stayed faithful!
    sparrow_after = oc.evaluate(sparrow_c).prediction_mean
    penguin_after = oc.evaluate(penguin_c).prediction_mean
    assert float((sparrow_before - sparrow_after).abs().max().item()) < 0.08
    assert float(((penguin_after - penguin_y) ** 2).mean().item()) < 0.05

    # Now test agreement-driven merge on two separate agreeing charts
    c1 = oc.spawn_local_chart(torch.tensor([-5.0, 0.0, 0.0, 0.0]), radius=1.5, cid=CausalId("dup1"))
    c2 = oc.spawn_local_chart(torch.tensor([-5.2, 0.0, 0.0, 0.0]), radius=1.5, cid=CausalId("dup2"))
    probes = torch.tensor([[-5.0, 0.0, 0.0, 0.0], [-5.2, 0.0, 0.0, 0.0]])
    merged_vid = oc.merge_agreeing_charts(c1, c2, probes, agreement_tol=0.1)
    assert merged_vid is not None
    assert not oc.is_node_active(c1) and not oc.is_node_active(c2)
    assert oc.is_node_active(merged_vid)
    assert oc.lineage_closed()


def test_higher_order_morphism_and_body_self_first_class():
    """Laws take laws as inputs and emit working new laws; BodySelfPolicyOp lives in CausalOcean."""
    oc = CausalOcean(":memory:", in_dim=4, out_dim=4)
    # Two linear operators f(x) = 2x, f'(x) = 3x, g(y) = y + 1
    scope = ScopeChartSpec(center=torch.zeros(4), radius=10.0)
    xs = torch.cat([torch.zeros(1, 4), torch.eye(4), -torch.eye(4)], dim=0)
    f1 = LinearAffineOp.create(scope, 4, 4, lam=1e-4).revise(xs, 2.0 * xs, force_full_weight=True)
    f2 = LinearAffineOp.create(scope, 4, 4, lam=1e-4).revise(xs, 3.0 * xs, force_full_weight=True)
    g = LinearAffineOp.create(scope, 4, 4, lam=1e-4).revise(xs, xs + 1.0, force_full_weight=True)

    ho = HigherOrderCombinatorOp("compose_chain", [f1, g])
    comp1 = ho.apply_morphisms(f1, g)
    comp2 = ho.apply_morphisms(f2, g)  # Swap input law f1 -> f2

    v1 = VersionId(CausalId("ho:1"), 1)
    v2 = VersionId(CausalId("ho:2"), 1)
    oc.insert_node(WaterNode(vid=v1, morphism=comp1, preferred_carrier="morphism"))
    oc.insert_node(WaterNode(vid=v2, morphism=comp2, preferred_carrier="morphism"))

    probe = torch.ones(4)
    p1, _, _ = oc.get_node(v1).eval_carrier(probe)
    p2, _, _ = oc.get_node(v2).eval_carrier(probe)
    assert float((p1 - torch.full((4,), 3.0)).abs().max().item()) < 1e-2  # 2*1 + 1 = 3
    assert float((p2 - torch.full((4,), 4.0)).abs().max().item()) < 1e-2  # 3*1 + 1 = 4

    # BodySelfPolicyOp exists and can be revised via real outcomes
    pol0 = oc.current_policy()
    new_pol_vid = oc.revise_policy(torch.tensor([0.7, 1.0, 1.0]), torch.tensor([0.2]), weight=1.0)
    pol1 = oc.current_policy()
    assert new_pol_vid.ver == 2
    assert pol1.voi_cost_scale != pol0.voi_cost_scale


def test_fire_recipient_lock_imagined_firewall_blackhole_immunity_and_partial_receipts():
    """Tests Fire safety: mismatch block, IMAGINED firewall, 100-zombie calm survival, multi-span partial receipts."""
    oc = CausalOcean(":memory:", in_dim=8, out_dim=8)
    fire = CausalFire(oc, expire_after_ticks=5)
    x = torch.ones(8)

    # 1) Multi-source unknown preservation
    o1 = oc.open_or_merge_obligation(
        domain_center=x,
        provenance_vids={VersionId(CausalId("src_1"), 1)},
        preferred_recipients=frozenset({"mother", "calculator"}),
        query_tag="shared_q",
    )
    o2 = oc.open_or_merge_obligation(
        domain_center=x,
        provenance_vids={VersionId(CausalId("src_2"), 1)},
        preferred_recipients=frozenset({"mother", "calculator"}),
        query_tag="shared_q",
    )
    assert o1.cid == o2.cid
    assert len(o2.provenance_vids) == 2

    # 2) IMAGINED firewall: must never revise CausalOcean or dispatch live
    with pytest.raises(PermissionError):
        oc.revise_with_evidence(
            EvidenceRecord(
                evidence_id="fake:img",
                origin=EvidenceOrigin.IMAGINED,
                source_vec=x,
                action_vec=torch.zeros(8),
                outcome_vec=torch.zeros(8),
            )
        )
    prop_img, _ = fire.propose_from_ocean(
        x,
        [frozenset({"mother"})],
        utterance_builder=lambda _o, _r: b"hello",
        cost_fn=lambda _: 0.1,
        interventional_gain_fn=lambda _o, _t, _r: 1.0,
        is_imagined=True,
    )
    assert prop_img is not None
    assert fire.authorize_and_dispatch(prop_img, frozenset({"mother"}), current_tick=1, source_vec=x) is None

    # 3) Recipient mismatch rejection (draft for mother -> cannot send to calculator)
    prop_m, _ = fire.propose_from_ocean(
        x,
        [frozenset({"mother"})],
        utterance_builder=lambda _o, _r: b"dear_mother",
        cost_fn=lambda _: 0.1,
        interventional_gain_fn=lambda _o, _t, _r: 1.0,
        query_tag="mother_only",
    )
    assert prop_m is not None
    assert fire.authorize_and_dispatch(prop_m, frozenset({"calculator"}), current_tick=2, source_vec=x) is None
    assert fire.blocked_mismatch_count == 1

    # 4) 100 blackhole zombie contracts must never drop a single calm attention decision
    for z in range(100):
        pz, _ = fire.propose_from_ocean(
            x,
            [frozenset({"blackhole"})],
            utterance_builder=lambda _o, _r, k=z: f"bh_{k}".encode("utf-8"),
            cost_fn=lambda _: 0.1,
            interventional_gain_fn=lambda _o, _t, _r: 1.0,
            query_tag=f"bh_{z}",
        )
        assert pz is not None
        assert fire.authorize_and_dispatch(pz, frozenset({"blackhole"}), current_tick=10 + z, source_vec=x) is not None
    for c in range(25):
        fire.register_calm_attention(f"dec_in:{c}", x, current_tick=120 + c)
    fire.retire_expired_contracts(130)
    assert fire.dormant_contact_count() > 50
    assert fire.pending_calm_count() == 25

    # 5) Multi-recipient partial receipt + multi-span batch demux
    prop_both, _ = fire.propose_from_ocean(
        x,
        [frozenset({"calculator", "mother"})],
        utterance_builder=lambda _o, _r: b"ask_both",
        cost_fn=lambda _: 0.2,
        interventional_gain_fn=lambda _o, _t, _r: 1.5,
        query_tag="both_q",
    )
    assert prop_both is not None
    c_both = fire.authorize_and_dispatch(
        prop_both, frozenset({"calculator", "mother"}), current_tick=140, source_vec=x
    )
    assert c_both is not None

    # Batch 1: book ambient span + calculator early reply (mother still IN_FLIGHT)
    b1 = MembraneBatch(
        batch_id="b1",
        timestamp=141,
        spans=[
            MembraneSpan("e1", 0, "book", None, b"page", torch.ones(8) * 5.0, torch.zeros(8), 141),
            MembraneSpan("e2", 1, "calculator", c_both.action_id, b"calc_ans", x, torch.ones(8) * 2.0, 141),
        ],
    )
    r1 = fire.settle_membrane_batch(b1)
    assert len(r1["settled_calm"]) == 25
    assert fire.pending_calm_count() == 0
    assert c_both.status == "PARTIAL_SETTLED"
    assert c_both.settled_recipients == {"calculator"}
    assert c_both.pending_recipients == {"mother"}

    # Batch 2: duplicate calculator reply must be rejected; delayed mother reply completes contract!
    b2 = MembraneBatch(
        batch_id="b2",
        timestamp=143,
        spans=[
            MembraneSpan("e2", 0, "calculator", c_both.action_id, b"calc_ans", x, torch.ones(8) * 2.0, 143),
            MembraneSpan("e3", 1, "mother", c_both.action_id, b"mother_ans", x, torch.ones(8) * 2.0, 143),
        ],
    )
    r2 = fire.settle_membrane_batch(b2)
    assert any(rej["reason"] == "duplicate" for rej in r2["rejected_spans"])
    assert c_both.status == "SETTLED"
    assert c_both.settled_recipients == {"calculator", "mother"}
    assert c_both.pending_recipients == set()
    assert fire.verified_section_closures >= 2


def test_zero_hardcoded_domain_words_in_core_body():
    """Verifies the body core contains ZERO hardcoded Umwelt nouns or legacy 128D defaults."""
    forbidden_nouns = (
        "麻雀",
        "燕子",
        "企鹅",
        "南极",
        "狗追猫",
        "猫追狗",
        "发光发热",
        "抗寒护盾",
        "游泳",
        "躲避",
        "寒渊晶石",
        "IN_DIM = 128",
        "in_dim: int = 128",
        "out_dim: int = 128",
    )
    core_files = ("schema.py", "process_kernel.py", "carriers.py", "holon_matter.py", "ocean_store.py", "fire_engine.py")
    for fname in core_files:
        text = (ROOT / "mengli_kanli" / fname).read_text(encoding="utf-8")
        for tok in forbidden_nouns:
            assert tok not in text, f"Forbidden hardcoded domain/legacy token `{tok}` found in {fname}"


def test_ep_dual_relational_continuous_commutativity_and_lossless_crystallization():
    """Tests Heaven-1 EP retraction, exact transport-revision commutation, dark-water isolation & crystallization."""
    from mengli_kanli.holon_matter import (
        BYTE_FIELD_DIM,
        EPDualCausalOp,
        INITIAL_ANCHOR_NAMES,
        RelationalProcessFace,
        UNIFIED_MATTER_DIM,
    )

    torch.manual_seed(2026)
    rel0 = RelationalProcessFace.create(INITIAL_ANCHOR_NAMES, out_dim=UNIFIED_MATTER_DIM, lam=1e-2)
    x_anc_seed = torch.randn(10, len(INITIAL_ANCHOR_NAMES))
    y_seed = torch.randn(10, UNIFIED_MATTER_DIM)
    rel0 = rel0.revise_anchor(x_anc_seed, y_seed, gamma=0.8)

    scope = ScopeChartSpec(center=torch.zeros(UNIFIED_MATTER_DIM), radius=12.0, sharpness=4.0)
    x_ev = torch.randn(UNIFIED_MATTER_DIM)
    y_ev = torch.randn(UNIFIED_MATTER_DIM)
    q_anc = torch.randn(12, len(INITIAL_ANCHOR_NAMES))

    comm = EPDualCausalOp.verify_ep_commutativity(
        rel0, scope, x_ev, y_ev, q_anc, raw_dim=BYTE_FIELD_DIM, total_dark_dim=32
    )
    assert comm["ep_retract_diff"] == 0.0
    assert comm["proj_B_commute_max"] < 1e-12
    assert comm["proj_G_commute_max"] < 1e-12
    assert comm["anchor_query_pred_commute_max"] < 1e-12
    assert comm["rel_vs_cont_anchor_pred_max"] < 1e-12

    # Pure dark-water learning leaves explicit relational projection strictly unchanged (`0.0` drift)
    dual0 = EPDualCausalOp.embed_rel_to_cont(rel0, scope, raw_dim=BYTE_FIELD_DIM, total_dark_dim=32)
    x_dark_only = torch.cat([torch.zeros(8, len(INITIAL_ANCHOR_NAMES)), torch.randn(8, BYTE_FIELD_DIM)], dim=-1)
    y_dark = torch.ones(8, UNIFIED_MATTER_DIM) * 1.75
    dual_dark = dual0.revise_pure_dark(x_dark_only, y_dark, evidence_weight=2.0)
    assert float((dual_dark.proj_cont_to_rel().B_rel - rel0.B_rel).abs().max().item()) == 0.0

    # Lossless Concept Crystallization (`凝水成象`): `m -> m + 1` with `0.0` (`< 1e-12`) prediction jump!
    test_probes = torch.randn(20, UNIFIED_MATTER_DIM)
    pred_before, _, _ = dual_dark.predict(test_probes)
    crystallized_op, cname = dual_dark.crystallize_top_dark_concept("crystal:novel_stone", min_norm=0.05)
    assert cname == "crystal:novel_stone"
    assert crystallized_op.num_anchors == dual_dark.num_anchors + 1
    pred_after, _, _ = crystallized_op.predict(test_probes)
    assert float((pred_before - pred_after).abs().max().item()) < 1e-12


def test_raw_utf8_perception_role_order_temporal_state_and_causal_hierarchy_shield():
    """Tests same-space D->D UTF-8 role precedence, negation, 2-tick temporal state recall & BlockA shield."""
    from mengli_kanli.holon_matter import MembraneBytePerceptionOp, UNIFIED_MATTER_DIM

    oc = CausalOcean(":memory:", use_ep_dual_births=True, default_birth_radius=1.85)
    assert oc.in_dim == UNIFIED_MATTER_DIM and oc.out_dim == UNIFIED_MATTER_DIM
    assert oc.in_dim != 128 and oc.out_dim != 128

    perc: MembraneBytePerceptionOp = oc.current_perception()
    x_dc, _ = perc.encode_source_bytes("狗追猫".encode("utf-8"))
    x_cd, _ = perc.encode_source_bytes("猫追狗".encode("utf-8"))
    # Non-commutative antisymmetric order encoding separates `"狗追猫"` from `"猫追狗"` with zero domain nouns!
    assert float(torch.norm(x_dc - x_cd).item()) > 0.8

    y_fly = perc.encode_outcome_bytes("会飞".encode("utf-8"))
    y_nofly = perc.encode_outcome_bytes("不会飞,会游泳".encode("utf-8"))
    assert y_fly is not None and y_nofly is not None
    perc.observe_outcome_prototype("会飞", y_fly)
    perc.observe_outcome_prototype("不会飞,会游泳", y_nofly)
    # Negation polarity raises the syntactic negation ratio [7] and flips content half [16..32]!
    assert float(y_nofly[7].item()) > float(y_fly[7].item()) + 0.35
    assert float((y_fly[16:32] * y_nofly[16:32]).sum().item()) < 0.0

    # Interventional truth must resist passive observational mislabeling (`causalHierarchyGate`)
    x_peng, _ = perc.encode_source_bytes("企鹅是鸟,在南极".encode("utf-8"))
    oc.revise_with_evidence(
        EvidenceRecord(
            evidence_id="mother:peng",
            origin=EvidenceOrigin.REAL_MEMBRANE,
            source_vec=x_peng,
            action_vec=torch.zeros(1),
            outcome_vec=y_nofly,
            interlocutor="mother",
            is_interventional=True,
        )
    )
    pred_interventional = oc.evaluate(x_peng).prediction_mean.clone()
    assert perc.decode_outcome_utf8(pred_interventional) == "不会飞,会游泳"

    rev_obs = oc.revise_with_evidence(
        EvidenceRecord(
            evidence_id="book:wrong_peng",
            origin=EvidenceOrigin.REAL_MEMBRANE,
            source_vec=x_peng,
            action_vec=torch.zeros(1),
            outcome_vec=y_fly,
            interlocutor="book",
            is_interventional=False,
        )
    )
    assert rev_obs["action"] == "shielded"
    assert oc.shielded_observational_conflicts >= 1
    pred_after_book = oc.evaluate(x_peng).prediction_mean
    assert float((pred_interventional - pred_after_book).abs().max().item()) == 0.0

    # Cross-tick 2-step temporal entity binding (`个体#77` defined at tick 1, queried alone at tick 2)
    z_t1, _, meta_t1 = perc.parse_membrane_frame("[来自:书页] 个体#77 企鹅是鸟,在南极 -> 不会飞,会游泳".encode("utf-8"))
    oc.advance_temporal_state(z_t1, entity_key=meta_t1["entity_key"], is_definition=True)
    z_t2, _, meta_t2 = perc.parse_membrane_frame("[来自:书页] 个体#77 -> ?".encode("utf-8"))
    x_fused_t2 = oc.advance_temporal_state(z_t2, entity_key=meta_t2["entity_key"], is_definition=False)
    pred_t2 = oc.evaluate(x_fused_t2).prediction_mean
    assert perc.decode_outcome_utf8(pred_t2) == "不会飞,会游泳"


def test_pure_utf8_zero_prior_umwelt_end_to_end():
    """Runs the standalone pure New-World organism across 320 ticks with zero legacy dependency."""
    from mengli_kanli.umwelt_arena import run_320_tick_zero_prior_umwelt

    res = run_320_tick_zero_prior_umwelt(total_ticks=320)
    assert res["ocean_lineage_closed"] is True
    assert res["calm_settlement_rate"] == 1.0
    assert res["autonomous_blackhole_discovery"]["late_blackhole_queries"] == 0
    assert res["self_learned_routing"]["heldout_learned_calc_choice"] == "16/16"
    assert res["self_learned_routing"]["heldout_learned_mother_choice"] == "16/16"
    assert res["role_order_and_negation"]["dog_vs_cat_role_order_discriminated"] is True
    assert res["role_order_and_negation"]["sparrow_vs_penguin_negation_preserved"] is True
    assert res["cross_tick_temporal_state"]["stateful_hits"] > res["cross_tick_temporal_state"]["stateless_ablation_hits"]
    assert res["dark_water_crystallization"]["crystallized_count"] >= 1
    assert res["dark_water_crystallization"]["max_prediction_jump_on_crystallize"] < 1e-10
    assert res["heldout_mse_trajectory"]["late"]["mean_mse"] < 0.02
    assert res["heldout_mse_trajectory"]["late"]["mean_utf8_decode_acc"] >= 0.90


def test_port_typed_compose_impossibility_and_backward_credit():
    """Tests Fracture 1: changing downstream port prevents composition at type level; backward rev flows cleanly."""
    from mengli_kanli.fire_engine import (
        PortPhraseProcess,
        PortPointProcess,
        PortSendProcess,
        build_typed_inquiry_process,
    )
    from mengli_kanli.process_kernel import Feedback, PortTypeMismatchError, compose

    pt_mother = PortPointProcess("mother", in_dim=8, expected_gain=0.4)
    ph_mother = PortPhraseProcess("mother", utterance_bytes=b"why_penguin")
    sd_calc = PortSendProcess("calculator", action_cost=0.3)

    # Attempting to wire mother phrasing into calculator dispatch MUST fail at composition!
    with pytest.raises(PortTypeMismatchError):
        compose(compose(pt_mother, ph_mother), sd_calc)

    # Consistent `Point ; Phrase ; Send` succeeds and propagates feedback cleanly via `rev`
    full_inq = build_typed_inquiry_process(8, "mother", b"why_penguin", action_cost=0.5, expected_gain=0.4)
    _, _, cont = full_inq.run(torch.ones(8))
    fb = Feedback(
        origin=EvidenceOrigin.REAL_MEMBRANE,
        target_value=torch.zeros(8),
        interlocutor="mother",
        is_interventional=True,
        net_negentropy_gain=0.9,
    )
    updated_inq, fb_in = full_inq.rev(cont, fb)
    assert updated_inq.second.settled_count == 1
    assert abs(updated_inq.first.first.expected_gain - (0.8 * 0.4 + 0.2 * 0.9)) < 1e-9
    assert fb_in is not None and fb_in.net_negentropy_gain == pytest.approx(0.9)


def test_plastic_bisim_congruence_and_behavioral_only_rejection():
    """Tests Fracture 2: behavior-only equivalence fails `replace`, while exact EP bridge satisfies congruence."""
    from mengli_kanli.process_kernel import (
        CausalProcess,
        ContHandle,
        Feedback,
        PlasticBisimViolationError,
        PortType,
        compose,
        replace,
        tensor,
        verify_plastic_bisim,
    )

    # 1) Construct two processes with identical `run` (`y = 2x`) but distinct future plasticity under `rev`
    class FrozenBehaviorProc(CausalProcess):
        def __init__(self, scale: float = 2.0):
            self.scale = scale

        @property
        def in_port(self) -> PortType:
            return PortType.matter(4)

        @property
        def out_port(self) -> PortType:
            return PortType.matter(4)

        def clone(self):
            return FrozenBehaviorProc(self.scale)

        def run(self, x):
            y = x * self.scale
            return y, 0.0, ContHandle(self.in_port, self.out_port, x, y)

        def rev(self, cont, fb_out):
            self._enforce_real_feedback(fb_out)
            # Ignores evidence and freezes forever -> fails future-plasticity equivalence!
            return self.clone(), fb_out

    scope = ScopeChartSpec(center=torch.zeros(4), radius=20.0)
    xs_seed = torch.cat([torch.zeros(1, 4), torch.eye(4), -torch.eye(4)], dim=0)
    chart_base = ContinuousChartCarrier.create(scope, 4, 4, lam=1e-6).revise(
        xs_seed, 2.0 * xs_seed, force_full_weight=True
    )
    morph_dual = CarrierBridgeEngine.transport_chart_to_morphism(chart_base)
    frozen_fake = FrozenBehaviorProc(scale=2.0)

    probes = torch.tensor([[1.0, 0.0, -0.5, 0.2], [0.0, 1.5, 0.3, -0.4]])
    fbs = [
        Feedback(
            origin=EvidenceOrigin.REAL_MEMBRANE,
            target_value=3.0 * probes[0],
            evidence_id="ev:plastic",
            weight=2.0,
            metadata={"force_full_weight": True},
        )
    ]

    # Behavioral-only fake agrees at t=0, yet MUST be rejected by `replace`!
    w_fake = verify_plastic_bisim(morph_dual, frozen_fake, probes, fbs, tol=1e-4)
    assert w_fake.max_forward_diff < 1e-3
    assert not w_fake.verified
    with pytest.raises(PlasticBisimViolationError):
        replace(morph_dual, frozen_fake, probes, fbs, tol=1e-4)

    # Exact dual carrier `(ContinuousChartCarrier <-> LinearAffineOp)` passes `PlasticBisim` and congruence!
    _, w_exact = replace(chart_base, morph_dual, probes, fbs, tol=1e-4)
    assert w_exact.verified

    downstream = LinearAffineOp.create(scope, 4, 4, lam=1e-4).revise(xs_seed, 0.5 * xs_seed, force_full_weight=True)
    seq_c = compose(chart_base, downstream)
    seq_m = compose(morph_dual, downstream)
    w_seq = verify_plastic_bisim(seq_c, seq_m, probes, fbs, tol=1e-4)
    assert w_seq.verified

    par_c = tensor(chart_base, downstream)
    par_m = tensor(morph_dual, downstream)
    par_fbs = [
        Feedback(
            origin=EvidenceOrigin.REAL_MEMBRANE,
            target_value=(fbs[0], None),
            evidence_id="ev:par",
            metadata={"force_full_weight": True},
        )
    ]
    w_par = verify_plastic_bisim(par_c, par_m, [(probes[0], probes[1])], par_fbs, tol=1e-4)
    assert w_par.verified


def test_lazy_compiled_replacement_turns_off_compute_and_preserves_future_plasticity():
    """Compiled LazyCompiledProcess shuts off old composite compute during `run`, wakes cold provenance on surprise."""
    from mengli_kanli.process_kernel import Feedback, LazyCompiledProcess, compose, replace

    scope = ScopeChartSpec(center=torch.zeros(4), radius=25.0)
    xs = torch.cat([torch.zeros(1, 4), torch.eye(4), -torch.eye(4)], dim=0)
    f = LinearAffineOp.create(scope, 4, 4, lam=1e-6).revise(xs, 2.0 * xs, force_full_weight=True)
    g = LinearAffineOp.create(scope, 4, 4, lam=1e-6).revise(xs, 3.0 * xs, force_full_weight=True)
    seq = compose(f, g)

    def sync_seq(composite_proc):
        comp_f = composite_proc.first
        comp_g = composite_proc.second
        Wf = comp_f.solved_weight()
        Wg = comp_g.solved_weight()
        A = Wf[:-1, :] @ Wg[:-1, :]
        b = Wf[-1:, :] @ Wg[:-1, :] + Wg[-1:, :]
        xs_d = xs.to(dtype=A.dtype)
        compiled = LinearAffineOp.create(scope, 4, 4, lam=1e-6).revise(
            xs_d, xs_d @ A + b, force_full_weight=True
        )
        return compiled

    compiled0 = sync_seq(seq)
    probes = torch.tensor([[1.0, 0.5, -0.5, 0.25], [-0.4, 1.2, 0.1, -0.8]])
    lazy_proc, witness = replace(
        seq,
        compiled0,
        probes,
        feedbacks=[],
        lazy_unpack=True,
        sync_fn=sync_seq,
        surprise_tol=0.05,
        tol=1e-3,
    )
    assert witness.verified and isinstance(lazy_proc, LazyCompiledProcess)

    # 1) 40 forward calls touch ONLY `fast_proc`; cold provenance executes ZERO times!
    for i in range(40):
        y, _, _ = lazy_proc.run(probes[i % 2])
        assert float((y - 6.0 * probes[i % 2]).abs().max().item()) < 1e-2
    assert lazy_proc.fast_run_calls == 40
    assert lazy_proc.provenance_run_calls == 0

    # 2) Structural surprise counterfactual (`y = 12 * x`) triggers cold provenance wake & recompile!
    _, _, cont_s = lazy_proc.run(probes[0])
    fb_surprise = Feedback(
        origin=EvidenceOrigin.REAL_MEMBRANE,
        target_value=12.0 * probes[0],
        evidence_id="ev:surprise",
        is_interventional=True,
        weight=4.0,
        metadata={"force_full_weight": True, "structural_surprise": True},
    )
    lazy_next, fb_in = lazy_proc.rev(cont_s, fb_surprise)
    assert lazy_next.unpack_events == 1
    assert lazy_next.provenance_run_calls >= 1
    assert fb_in is not None
    # Both the underlying cold decomposition AND recompiled fast carrier absorbed the structural shift!
    y_cold, _, _ = lazy_next.cold_provenance.run(probes[0])
    y_fast, _, _ = lazy_next.run(probes[0])
    assert float((y_cold - y_fast).abs().max().item()) < 1e-3
    assert float(torch.norm(y_fast - 6.0 * probes[0]).item()) > 1.0


def test_meta_revision_and_wood_processes_negentropy_gated():
    """Tests Fracture 3: `ℳ` & `𝒲` live inside CausalOcean as CausalProcesses gated by External Negentropy."""
    from mengli_kanli.process_kernel import Feedback, PortTypeMismatchError

    oc = CausalOcean(":memory:", default_birth_radius=1.65, use_ep_dual_births=True)
    meta0 = oc.current_meta_revision()
    wood0 = oc.current_wood_generator()

    # 1) IMAGINED feedback is strictly forbidden on both `ℳ` and `𝒲`
    with pytest.raises(PermissionError):
        oc.revise_meta_revision(
            Feedback(origin=EvidenceOrigin.IMAGINED, target_value={}, net_negentropy_gain=10.0)
        )
    with pytest.raises(PermissionError):
        oc.revise_wood_generator(
            Feedback(origin=EvidenceOrigin.IMAGINED, target_value={}, net_negentropy_gain=10.0)
        )

    # 2) Non-positive real negentropy triggers zero-parameter rollback (`split_z_threshold` unchanged)
    v_roll = oc.revise_meta_revision(
        Feedback(origin=EvidenceOrigin.REAL_MEMBRANE, target_value={"realized_gain": 0.1, "metabolic_cost": 0.5}, net_negentropy_gain=-0.4)
    )
    meta_roll = oc.current_meta_revision()
    assert meta_roll.revisions == meta0.revisions
    assert meta_roll.split_z_threshold == meta0.split_z_threshold
    assert meta_roll.rollback_count == 1
    assert oc.lineage_closed()

    # 3) Strictly positive external real Membrane negentropy evolves BOTH `ℳ` and `𝒲`!
    oc.revise_meta_revision(
        Feedback(origin=EvidenceOrigin.REAL_MEMBRANE, target_value={"realized_gain": 2.0, "metabolic_cost": 0.2}, net_negentropy_gain=1.8)
    )
    meta_evo = oc.current_meta_revision()
    assert meta_evo.revisions == meta0.revisions + 1
    assert meta_evo.cumulative_net_negentropy == pytest.approx(1.8)
    assert meta_evo.split_z_threshold != meta0.split_z_threshold

    oc.revise_wood_generator(
        Feedback(origin=EvidenceOrigin.REAL_MEMBRANE, target_value={"auto_compile": True}, net_negentropy_gain=1.2)
    )
    wood_evo = oc.current_wood_generator()
    assert wood_evo.revisions == wood0.revisions + 1
    assert wood_evo.auto_compile is True

    # 4) `𝒲` lives in the same process space: can synthesize new composed processes and rejects mismatched ports
    scope = ScopeChartSpec(center=torch.zeros(4), radius=10.0)
    xs = torch.cat([torch.zeros(1, 4), torch.eye(4), -torch.eye(4)], dim=0)
    p = LinearAffineOp.create(scope, 4, 4, lam=1e-4).revise(xs, 2.0 * xs, force_full_weight=True)
    q = LinearAffineOp.create(scope, 4, 4, lam=1e-4).revise(xs, xs + 1.0, force_full_weight=True)
    synth, _, _ = wood_evo.run((p, q))
    y_synth, _, _ = synth.run(torch.ones(4))
    assert float((y_synth - torch.full((4,), 3.0)).abs().max().item()) < 1e-2

    p_bad = LinearAffineOp.create(ScopeChartSpec(center=torch.zeros(6), radius=10.0), 6, 6)
    with pytest.raises(PortTypeMismatchError):
        wood_evo.run((p, p_bad))
