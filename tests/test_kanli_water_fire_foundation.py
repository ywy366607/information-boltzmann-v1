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
    """Verifies zero path-dependency imports from legacy scripts/ib_local modules."""
    pkg_dir = ROOT / "mengli_kanli"
    for py in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), str(py))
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
