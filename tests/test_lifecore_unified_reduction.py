"""Tests for the Lifecore unified theoretical reduction kernel and historical oracles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.witness.lifecore_kernel import (
    AffineMacroKernel,
    CausalTicketJournal,
    DiscreteGenKernel,
    Phase,
    Producer,
    RefutationDomain,
    Stock,
    StockEconomy,
)
from scripts.witness.lifecore_kernel.verify_oracles import (
    _byte_bits,
    _gates,
    _query_key,
    run_all,
)


def test_discrete_gen_kernel_adjoint_composition_and_four_modalities():
    # Simple 2-state branching kernel: from state 0 on action 'branch',
    # mark 0 stays at 0 with mass 0.5, mark 1 goes to 1 with mass 0.5.
    G = DiscreteGenKernel(
        num_states=2,
        transitions={
            "branch": [
                [(0, 0.5, 0), (1, 0.5, 1)],
                [(0, 1.0, 1)],
            ],
            "stay": [
                [(0, 1.0, 0)],
                [(1, 1.0, 1)],
            ],
        },
        costs={(0, "branch"): 0.2, (1, "branch"): 0.2, (0, "stay"): 0.0},
    )
    mu = {0: 0.7, 1: 0.3}
    fwd = G.forward(mu, "branch")
    f = lambda e, y: 3.0 * e + 5.0 * y + 1.0

    # Exact linear adjointness <mu G, f> = <mu, G*_0 f>
    lhs = sum(mass * f(e, y) for (e, y), mass in fwd.items())
    pull_vec = G.pullback("expect", a="branch", future_value=f, use_cost=False)
    rhs = sum(mu[x] * pull_vec[x] for x in range(2))
    assert abs(lhs - rhs) < 1e-14

    # Distinguish (P2) guarantee vs (P3) reachability for target {1} on action 'branch'
    target = {1}
    assert 0 not in G.pullback("guarantee", target_set=target, allowed_actions=["branch"])
    assert 0 in G.pullback("reach", target_set=target, allowed_actions=["branch"])
    assert 1 in G.pullback("guarantee", target_set=target, allowed_actions=["branch"])

    # Composition consistency: G_branch |> G_stay
    comp_rows = G.compose("branch", {0: (G, "stay"), 1: (G, "stay")})
    G2 = DiscreteGenKernel(2, {"seq": [comp_rows[0], comp_rows[1]]})
    fwd2 = G2.forward(mu, "seq")
    step1 = G.forward(mu, "branch")
    post0 = {y: val for (e, y), val in step1.items() if e == 0}
    step2_e0 = G.forward(post0, "stay")
    assert abs(fwd2[((0, 0), 0)] - step2_e0[(0, 0)]) < 1e-14

    # Exact finite bilinear variation
    dmu = {0: 0.1, 1: -0.05}
    dG = {0: [(0, 0.1, 0), (1, -0.1, 1)], 1: [(0, 0.2, 1)]}
    lin_mu, lin_g, cross, total = G.delta_forward(mu, dmu, "branch", dG)
    assert abs(cross[(0, 0)] - 0.1 * 0.1) < 1e-14
    assert abs(total[(0, 0)] - (lin_mu[(0, 0)] + lin_g[(0, 0)] + cross[(0, 0)])) < 1e-14


def test_affine_macro_noncomm_scalar_closure_and_exact_finite_delta():
    a, b = _gates((0.1, -0.2))
    k1 = _query_key("src", 10)
    k2 = _query_key("src", 20)
    k3 = _query_key("src", 30)

    m1_sc = AffineMacroKernel.from_gdn_step(k1, _byte_bits(0x41), a, b, compiled_scalar=True)
    m2_sc = AffineMacroKernel.from_gdn_step(k2, _byte_bits(0x42), a, b, compiled_scalar=True)
    m3_sc = AffineMacroKernel.from_gdn_step(k3, _byte_bits(0x43), a, b, compiled_scalar=True)
    macro_sc = m1_sc.compose(m2_sc).compose(m3_sc)

    m1_dn = AffineMacroKernel.from_gdn_step(k1, _byte_bits(0x41), a, b, compiled_scalar=False)
    m2_dn = AffineMacroKernel.from_gdn_step(k2, _byte_bits(0x42), a, b, compiled_scalar=False)
    m3_dn = AffineMacroKernel.from_gdn_step(k3, _byte_bits(0x43), a, b, compiled_scalar=False)
    macro_dn = m1_dn.compose(m2_dn).compose(m3_dn)

    # Confirm matrices genuinely do NOT commute
    assert np.max(np.abs(m1_sc.A @ m2_sc.A - m2_sc.A @ m1_sc.A)) > 1e-4

    # Yet scalar derivative closure is exact on non-commutative product!
    assert abs((macro_sc.lam_alpha or 0.0) - 3.0 * (1.0 - a)) < 1e-14
    assert np.max(np.abs(macro_sc.dA_alpha() - macro_dn.dA_alpha())) < 1e-14

    rng = np.random.default_rng(123)
    S = rng.normal(size=(2, 8, 8))
    J = rng.normal(size=(2, 8, 8))
    S_sc, Ja_sc, Jb_sc = macro_sc.apply(S, J, J)
    S_dn, Ja_dn, Jb_dn = macro_dn.apply(S, J, J)
    assert np.max(np.abs(S_sc - S_dn)) < 1e-14
    assert np.max(np.abs(Ja_sc - Ja_dn)) < 1e-14
    assert np.max(np.abs(Jb_sc - Jb_dn)) < 1e-14

    # Exact bilinear finite delta identity
    a2, b2 = _gates((0.4, 0.3))
    p1 = AffineMacroKernel.from_gdn_step(k1, _byte_bits(0x41), a2, b2, compiled_scalar=True)
    p2 = AffineMacroKernel.from_gdn_step(k2, _byte_bits(0x42), a2, b2, compiled_scalar=True)
    p3 = AffineMacroKernel.from_gdn_step(k3, _byte_bits(0x43), a2, b2, compiled_scalar=True)
    pert = p1.compose(p2).compose(p3)
    tangent, cross, actual = macro_sc.exact_finite_delta(S, J, pert)
    assert np.max(np.abs(actual - (tangent + cross))) < 1e-13


def test_stock_economy_and_pointwise_vs_public_quantifier():
    # Mutual exclusion under finite budget (Lean `paid_closure_not_union_closed`)
    p0 = Producer(frozenset(), Phase(4, 4), {"ok": frozenset({0})}, name="make0")
    p1 = Producer(frozenset(), Phase(4, 4), {"ok": frozenset({1})}, name="make1")
    s = Stock(frozenset(), cash=5)
    assert StockEconomy.covers_paid_1step(s, [p0, p1], Stock(frozenset({0}), 0))
    assert StockEconomy.covers_paid_1step(s, [p0, p1], Stock(frozenset({1}), 0))
    assert not StockEconomy.covers_paid_1step(s, [p0, p1], Stock(frozenset({0, 1}), 0))

    # Release vs profitability separation (Lean `regenerable_not_implies_profitable_release`)
    eval_res = StockEconomy.evaluate_release(
        stock=Stock(frozenset({"item"}), cash=20),
        item="item",
        rent_saved=1,
        regen=Producer(frozenset(), Phase(2, 5), {"ok": frozenset({"item"})}, name="regen"),
        future_demand=Stock(frozenset({"item"}), 0),
    )
    assert eval_res["safe_to_release"] and not eval_res["profitable"]
    assert eval_res["net_cash_delta"] == -4

    # Pointwise feasibility != public strategy feasibility (Lean `pointwise_feasible_not_implies_public_common`)
    universe = {False, True}
    scores = {
        False: {h: (1, 0) if h is False else (0, 0) for h in universe},
        True: {h: (1, 0) if h is True else (0, 0) for h in universe},
    }
    partitions = {
        False: {None: set(), 0: {False}, 1: {True}, 2: set()},
        True: {None: set(), 0: {False}, 1: {True}, 2: set()},
    }
    res = RefutationDomain.public_choice(scores, universe, partitions)
    assert not res["common"]


def test_verify_all_five_cross_line_oracles_and_eleven_negatives():
    report = run_all()
    assert report["all_passed"]
    assert len(report["oracles"]) == 5
    for name, payload in report["oracles"].items():
        assert payload["passed"], (name, payload)
    assert len(report["negative_suite"]) == 11
    for item in report["negative_suite"]:
        assert item["passed"], item

    pub = Path(__file__).resolve().parents[1] / "results/published/lifecore_unified_reduction_20261213.json"
    if pub.exists():
        saved = json.loads(pub.read_bytes())
        assert saved["all_passed"]
        assert len(saved["negative_suite"]) == 11
