"""Tests for R2: unified effective realizations & dual/primal causal carriers."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ib_local import causal_relation_program as crp
from scripts.ib_local import causal_use_value, joint_response, shared_contact
from scripts.ib_local.causal_archive import attach_archive
from scripts.ib_local.event_participation import event_participation
from scripts.ib_local.event_world_runtime import step as event_step
from scripts.ib_local.lifecore_carriers import (
    CalibratedPreviewCarrier,
    CarrierContract,
    CausalCarrierState,
    can_substitute,
    coord_signature,
    transport_primal_carrier,
    wrap_carrier_closure,
)
from scripts.ib_local.lifecore_change import ensure_lifecore_change_tables
from scripts.ib_local.lifecore_exec import (
    Apply,
    ClosureVal,
    OutcomeStatus,
    RetractionTransport,
    Value,
    eval_term,
    value_from_dict,
    value_to_dict,
)


def _roundtrip(val):
    return value_from_dict(json.loads(json.dumps(value_to_dict(val))))


def test_r2_carrier_contract_and_certified_transport():
    base = CarrierContract(
        coord_version="cv1",
        input_space="relation_features",
        obs_kind="mother:direct",
        horizon=1,
        requires_grad=False,
        carrier_kind="sufficient_primal",
    )
    assert can_substitute(base, base) == (True, "ok")
    assert can_substitute(base, replace(base, requires_grad=True)) == (False, "requires_grad_mismatch")
    assert can_substitute(base, replace(base, obs_kind="decision:direct")) == (False, "obs_kind_mismatch")
    assert can_substitute(base, replace(base, horizon=2)) == (False, "horizon_mismatch")
    assert can_substitute(base, replace(base, input_space="other")) == (False, "input_space_mismatch")
    assert can_substitute(base, replace(base, coord_version="cv2")) == (False, "coord_version_mismatch")

    uncert = RetractionTransport(certified=False)
    cert = RetractionTransport(certified=True)
    target = replace(base, coord_version="cv2")
    assert can_substitute(base, target, uncert) == (False, "coord_version_mismatch")
    assert can_substitute(base, target, cert) == (False, "coord_version_mismatch")
    assert can_substitute(base, replace(base, horizon=2), cert) == (False, "horizon_mismatch")

    gen = torch.Generator().manual_seed(2026)
    n, d_f, d_y, h_q = 14, 5, 4, 6
    x = torch.randn(n, d_f, generator=gen, dtype=torch.float64)
    y = torch.randn(n, d_y, generator=gen, dtype=torch.float64)
    fids = tuple(f"fid:{i}" for i in range(n))
    obs_tmpl = torch.randn(h_q, 1, d_y, generator=gen, dtype=torch.float64)

    primal = CausalCarrierState.from_evidence(x, y, fids, base, obs_template=obs_tmpl)
    assert primal.mode == "primal"

    m = torch.randn(d_f, 3, generator=gen, dtype=torch.float64)
    with pytest.raises(ValueError, match="coord_version_mismatch"):
        transport_primal_carrier(primal, target, in_matrix=m, transport=uncert)

    transported = transport_primal_carrier(primal, target, in_matrix=m, transport=cert)
    ref = CausalCarrierState.from_evidence(x @ m, y, fids, target, obs_template=obs_tmpl)

    q = torch.randn(4, 3, generator=gen, dtype=torch.float64)
    ro_t = transported.readout(q, 0.25)
    ro_r = ref.readout(q, 0.25)
    torch.testing.assert_close(ro_t["mean"], ro_r["mean"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro_t["scale2"], ro_r["scale2"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro_t["noise"], ro_r["noise"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro_t["leverage"], ro_r["leverage"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro_t["e_noise"], ro_r["e_noise"], atol=1e-10, rtol=1e-10)


def test_r2_dual_primal_exact_add_downdate_enoise_and_scatter(monkeypatch):
    gen = torch.Generator().manual_seed(777)
    d_f, d_y, h_q = 6, 4, 8
    x = torch.randn(10, d_f, generator=gen, dtype=torch.float64)
    y = torch.randn(10, d_y, generator=gen, dtype=torch.float64)
    fids = tuple(f"mother:1:fact:{i}" for i in range(10))
    obs_tmpl = torch.randn(h_q, 1, d_y, generator=gen, dtype=torch.float64)
    dirs = torch.randn(h_q, d_f, d_y, generator=gen, dtype=torch.float64)
    contract = CarrierContract(coord_version="v1", input_space="relation_features", obs_kind="mother:direct")

    dual = CausalCarrierState.from_evidence(x[:5], y[:5], fids[:5], contract, obs_template=obs_tmpl)
    assert dual.mode == "dual"
    assert "s_xx" not in dual.to_dict()

    # Promote dual -> primal across threshold n > d_f via advance()
    primal = dual.advance(add_ids=fids[5:9], add_x=x[5:9], add_y=y[5:9], obs_template=obs_tmpl)
    assert primal is not None and primal.mode == "primal"
    assert primal.n == 9
    serialized = primal.to_dict()
    assert "x" not in serialized and "y" not in serialized
    assert {"s_xx", "s_xy", "s_yy", "e_noise"}.issubset(serialized.keys())

    # Rank-1 add then rank-1 downdate
    primal_plus = primal.advance(add_ids=(fids[9],), add_x=x[9:10], add_y=y[9:10], obs_template=obs_tmpl)
    assert primal_plus is not None and primal_plus.n == 10
    primal_down = primal_plus.advance(remove_ids=(fids[3],), remove_x=x[3:4], remove_y=y[3:4], obs_template=obs_tmpl)
    assert primal_down is not None and primal_down.n == 9

    keep = [i for i in range(10) if i != 3]
    x_exact = x[keep]
    y_exact = y[keep]
    ids_exact = tuple(fids[i] for i in keep)
    q = torch.randn(3, d_f, generator=gen, dtype=torch.float64)
    ridge = 0.3

    exact_post = crp.posterior(x_exact, y_exact, q, ridge)
    exact_post["fact_identities"] = ids_exact
    exact_hyps = crp.mechanism_hypotheses(exact_post, q, dirs, obs_tmpl)
    exact_joint = joint_response.distribution(exact_post)

    # Readout in LazyCarrierDict WITHOUT allowing raw 'x' access during hypotheses / scatter / MI!
    ro = primal_down.readout(q, ridge, dtype=torch.float64, device=q.device)
    ro["fact_identities"] = primal_down.fact_ids

    class _NoXDict(dict):
        def __getitem__(self, k):
            if k in ("x", "y"):
                raise AssertionError(f"unexpected raw '{k}' materialization on primal path")
            return super().__getitem__(k)

    lazy_ro = _NoXDict(ro)
    primal_hyps = crp.mechanism_hypotheses(lazy_ro, q, dirs, obs_tmpl)
    primal_joint = joint_response.distribution(lazy_ro)

    torch.testing.assert_close(ro["mean"], exact_post["mean"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro["scale2"], exact_post["scale2"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro["noise"], exact_post["noise"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(ro["leverage"], exact_post["leverage"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(primal_hyps, exact_hyps, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(primal_joint["scale_matrix"], exact_joint["scale_matrix"], atol=1e-10, rtol=1e-10)

    c_full, mi_full = causal_use_value.information(x_exact, q[:1], q[1:], ridge)
    c_sxx, mi_sxx = causal_use_value.information(None, q[:1], q[1:], ridge, s_xx=lazy_ro["s_xx"])
    torch.testing.assert_close(c_sxx, c_full, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(mi_sxx, mi_full, atol=1e-10, rtol=1e-10)

    # Deliberately corrupted large downdate must trip PSD stability guard -> None
    bogus_x = torch.ones(1, d_f, dtype=torch.float64) * 1e4
    bogus_y = torch.ones(1, d_y, dtype=torch.float64) * 1e4
    assert primal_down.advance(remove_ids=(fids[0],), remove_x=bogus_x, remove_y=bogus_y) is None

    # Shrinking below d_f returns None to trigger compact dual rebuild
    assert primal_down.advance(
        remove_ids=ids_exact[:4],
        remove_x=x_exact[:4],
        remove_y=y_exact[:4],
    ) is None


def test_r2_carrier_dexec_closure_and_sqlite_compression(tmp_path):
    from test_causal_relation_program import configured

    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()

    gen = torch.Generator().manual_seed(91)
    x = torch.randn(10, 4, generator=gen, dtype=torch.float64)
    y = torch.randn(10, 3, generator=gen, dtype=torch.float64)
    q = torch.randn(2, 4, generator=gen, dtype=torch.float64)
    fids = tuple(f"f:{i}" for i in range(10))
    contract = CarrierContract(coord_version="cv", input_space="relation_features", obs_kind="mother:direct")
    carrier = CausalCarrierState.from_evidence(x, y, fids, contract)
    assert carrier.mode == "primal"

    cl = wrap_carrier_closure(carrier, obj_id="lifecore:carrier:rel:0:mother:0", version=1)
    rt_cl = _roundtrip(cl)
    assert isinstance(rt_cl, ClosureVal)
    res = eval_term(Apply(Value(rt_cl), Value({"query": q, "ridge": 0.2})), {})
    assert res.status == OutcomeStatus.OK
    torch.testing.assert_close(res.outcome["mean"], carrier.readout(q, 0.2)["mean"], atol=1e-10, rtol=1e-10)

    v1 = crp.persist_relation_carrier(archive, carrier, obj_id="lifecore:carrier:rel:0:mother:0")
    assert v1 == 1
    row = archive.db.execute(
        "SELECT closure_json, lifecycle_json, metadata_json FROM lifecore_object_versions WHERE is_head=1 AND obj_id=?",
        ("lifecore:carrier:rel:0:mother:0",),
    ).fetchone()
    assert row is not None
    c_payload = json.loads(row[0])
    l_payload = json.loads(row[1])
    m_payload = json.loads(row[2])
    carrier_json = c_payload["captured_env"]["_carrier"]
    assert carrier_json["mode"] == "primal"
    assert "x" not in carrier_json and "y" not in carrier_json
    assert l_payload["residency"] == "warm"
    # Scalar-only metadata: no duplicated matrices in metadata_json
    assert not any(isinstance(v, list) for v in m_payload.values())
    assert m_payload["mode"] == "primal" and m_payload["n"] == 10
    archive.close()


def test_r2_mechanism_production_incremental_bypass_and_grad_safety(tmp_path, monkeypatch):
    from test_causal_relation_program import configured

    torch.manual_seed(303)
    e = configured()
    e.model.joint_relation_update_revision = 4
    e.model.identity_preview_revision = 1
    e2 = copy.deepcopy(e)
    attach_archive(e, tmp_path / "causal1")
    attach_archive(e2, tmp_path / "causal2")

    bank = e.model.causal_relations
    bank2 = e2.model.causal_relations
    s0 = bank.state(0)
    s0_clean = bank2.state(0)
    m = e.model.memory

    sample_feat = crp.relation_features(e.model, e.model.encoder(m.source[:1]), e.model.encoder(m.action[:1]))
    d_f = int(sample_feat.shape[1])
    n_init = d_f + 4
    base_facts = []
    for i in range(n_init):
        row_idx = i % len(m.source)
        src_t = (m.source[row_idx:row_idx + 1] + 0.05 * (i + 1) * torch.randn_like(m.source[row_idx:row_idx + 1])).detach().clone()
        act_t = (m.action[row_idx:row_idx + 1] + 0.05 * (i + 1) * torch.randn_like(m.action[row_idx:row_idx + 1])).detach().clone()
        out_t = (m.mother_next[row_idx:row_idx + 1] + 0.03 * torch.randn_like(m.mother_next[row_idx:row_idx + 1])).detach().clone()
        base_facts.append(
            crp.Evidence(src_t, act_t, out_t, kind=crp.Port.MOTHER, stamp=100 + i, fact_id=f"r2:fact:{i}", observed=True)
        )
    s_many = replace(s0, constraints=tuple(base_facts), evidence_bound=True)
    s_many_clean = replace(s0_clean, constraints=tuple(copy.deepcopy(base_facts)), evidence_bound=True)

    design_batch_sizes: list[int] = []
    posterior_calls = 0
    orig_design = crp._bound_evidence_design
    orig_post = crp.posterior

    def spy_design(model, facts, kind, transport, legacy, *, transition_revision=0, return_base=False):
        design_batch_sizes.append(len(facts))
        return orig_design(model, facts, kind, transport, legacy, transition_revision=transition_revision, return_base=return_base)

    def spy_post(*args, **kwargs):
        nonlocal posterior_calls
        posterior_calls += 1
        return orig_post(*args, **kwargs)

    monkeypatch.setattr(crp, "_bound_evidence_design", spy_design)
    monkeypatch.setattr(crp, "posterior", spy_post)

    q_src = m.source[:2].detach().clone()
    q_act = m.action[:2].detach().clone()
    ridge = 0.25

    with torch.no_grad():
        d1 = crp.mechanism(e.model, s_many, q_src, q_act, kind=crp.Port.MOTHER, ridge=ridge)
        assert d1["carrier_mode"] == "primal"
        assert e.model._r2_carrier_stats["rebuilds"] == 1
        assert design_batch_sizes == [n_init]
        assert posterior_calls == 0

        # Exact cache hit skips both _bound_evidence_design and posterior
        d2 = crp.mechanism(e.model, s_many, q_src, q_act, kind=crp.Port.MOTHER, ridge=ridge)
        assert e.model._r2_carrier_stats["hits"] == 1
        assert len(design_batch_sizes) == 1
        assert posterior_calls == 0
        torch.testing.assert_close(d2["mean"], d1["mean"], atol=1e-6, rtol=1e-6)

        # Adding 1 new fact encodes ONLY 1 fact and matches fresh uncached reference
        extra_ev = crp.Evidence(
            (m.source[:1] + 0.17).detach().clone(),
            (m.action[:1] - 0.11).detach().clone(),
            (m.mother_next[:1] + 0.09).detach().clone(),
            kind=crp.Port.MOTHER,
            stamp=999,
            fact_id="r2:fact:new",
            observed=True,
        )
        s_plus = replace(s_many, constraints=s_many.constraints + (extra_ev,))
        s_plus_clean = replace(s_many_clean, constraints=s_many_clean.constraints + (copy.deepcopy(extra_ev),))

        design_batch_sizes.clear()
        d_plus = crp.mechanism(e.model, s_plus, q_src, q_act, kind=crp.Port.MOTHER, ridge=ridge)
        assert design_batch_sizes == [1]
        assert e.model._r2_carrier_stats["incremental_adds"] == 1
        assert posterior_calls == 0

        # LOO exclusion downdates without touching base full carrier or _bound_evidence_design
        design_batch_sizes.clear()
        d_loo = crp.mechanism(e.model, s_plus, q_src, q_act, kind=crp.Port.MOTHER, ridge=ridge, exclude_fact="r2:fact:0")
        assert design_batch_sizes == []
        assert e.model._r2_carrier_stats["incremental_downdates"] == 1
        assert len(next(iter(e.model._r2_carriers.values()))["carrier"].fact_ids) == n_init + 1

    # Compare against uncached primal posterior reference on clean e2 (same mechanism_evidence order)
    from scripts.ib_local.relation_evidence import mechanism_evidence as _mech_ev

    monkeypatch.setattr(crp, "_bound_evidence_design", orig_design)
    monkeypatch.setattr(crp, "posterior", orig_post)
    ref_facts = _mech_ev(e2.model, s_plus_clean, crp.Port.MOTHER)
    ex_ref, ry_ref = orig_design(e2.model, ref_facts, crp.Port.MOTHER, False, False, transition_revision=0)
    q_ref = crp.relation_features(e2.model, e2.model.encoder(q_src), e2.model.encoder(q_act))
    base_ref, _ = crp.response_prior(e2.model, e2.model.encoder(q_src), e2.model.encoder(q_act), premise=s_plus_clean.binding, effects=True)
    noise_p = e2.model.relation_basis.noise(mother=True, transport=False) if hasattr(e2.model, "relation_basis") else None
    ref_post = orig_post(ex_ref, ry_ref, q_ref, ridge, noise_prior=noise_p)
    ref_post["mean"] = base_ref + ref_post["mean"]
    ref_post["query"] = q_ref
    ref_post["fact_identities"] = tuple(crp.fact_identity(ev) for ev in ref_facts) if hasattr(crp, "fact_identity") else d_plus["fact_identities"]
    torch.testing.assert_close(d_plus["mean"], ref_post["mean"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(d_plus["scale2"], ref_post["scale2"], atol=1e-4, rtol=1e-4)
    c_r2, p_r2, _ = crp.response_hypotheses(e.model, d_plus)
    c_rf, p_rf, _ = crp.response_hypotheses(e2.model, ref_post)
    torch.testing.assert_close(c_r2, c_rf, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p_r2, p_rf, atol=1e-4, rtol=1e-4)

    # Coordinate invalidation on in-place encoder mutation
    with torch.no_grad():
        e.model.encoder.weight.add_(0.05)
        d_mut = crp.mechanism(e.model, s_plus, q_src, q_act, kind=crp.Port.MOTHER, ridge=ridge)
        assert e.model._r2_carrier_stats["coord_invalidations"] >= 1
        assert d_mut["mean"].shape == d_plus["mean"].shape

    # Gradient-enabled calls bypass carrier cleanly and backprop into encoder.weight
    posterior_calls = 0
    monkeypatch.setattr(crp, "posterior", spy_post)
    with torch.enable_grad():
        e.model.encoder.zero_grad()
        d_grad = crp.mechanism(e.model, s_plus, q_src, q_act, kind=crp.Port.MOTHER, ridge=ridge)
        assert posterior_calls == 1
        loss = d_grad["mean"].square().sum()
        loss.backward()
        assert e.model.encoder.weight.grad is not None
        assert float(e.model.encoder.weight.grad.abs().sum().item()) > 0.0

    e.model._causal_archive.close()
    e2.model._causal_archive.close()


def test_r2_shared_contact_preview_carrier_bypass_fallback_and_grad_guard(tmp_path, monkeypatch):
    from tests.test_shared_event_consequence import routed_body

    torch.set_num_threads(1)
    torch.manual_seed(715)
    engine, archive, _, adapter, _ = routed_body(tmp_path, monkeypatch)
    engine.shared_contact_mode = "learn"
    engine.outcome_weight = 0.1
    engine.training_chunk_bytes = 48

    orig_forecast = shared_contact.forecast
    forecast_calls: list[bytes] = []

    def spy_forecast(eng, receipt, recipients, words, references=(), *, responder=None):
        forecast_calls.append(bytes(words))
        return orig_forecast(eng, receipt, recipients, words, references, responder=responder)

    monkeypatch.setattr(shared_contact, "forecast", spy_forecast)

    receipt = shared_contact.context(engine, adapter.store)
    with torch.no_grad():
        # Warm with low-leverage related mother samples until calibrated
        for i in range(6):
            words_i = f"calm river leaf {i}".encode("utf-8")
            out_i = shared_contact.preview_forecast(engine, receipt, ("mother",), words_i, (), responder="mother")
            assert torch.is_tensor(out_i)

        pc = shared_contact.get_preview_carrier(engine)
        assert isinstance(pc, CalibratedPreviewCarrier)
        assert pc.calibrated_count >= 4

        # Force low-leverage calibration bound check passes and bypasses forecast() on repeated/similar queries
        calls_before_hit = len(forecast_calls)
        pred_hit = shared_contact.preview_forecast(engine, receipt, ("mother",), b"calm river leaf 2", (), responder="mother")
        assert len(forecast_calls) == calls_before_hit
        assert pc.hits >= 1
        assert not pred_hit.requires_grad

        # Also exercise issue() bypassing forecast() once calibrated
        plan = SimpleNamespace(
            actor_id="mengli",
            intended_recipients=("mother",),
            payload_bytes=b"calm river leaf 2",
            references=(),
        )
        calls_before_issue = len(forecast_calls)
        issued = shared_contact.issue(engine, adapter.store, plan)
        assert issued is not None and "mother" in issued["previews"]
        assert len(forecast_calls) == calls_before_issue

        # Spot-check triggers at hits % 8 == 0
        hits_now = pc.hits
        needed_to_spot = pc.spot_check_period - (hits_now % pc.spot_check_period)
        for j in range(max(0, needed_to_spot - 1)):
            shared_contact.preview_forecast(engine, receipt, ("mother",), b"calm river leaf 2", (), responder="mother")
        calls_pre_spot = len(forecast_calls)
        shared_contact.preview_forecast(engine, receipt, ("mother",), b"calm river leaf 2", (), responder="mother")
        assert len(forecast_calls) == calls_pre_spot + 1
        assert pc.spot_checks >= 1

        # Novel different-recipient high-leverage or untrained recipient packet preserves distinction & falls back
        calls_pre_book = len(forecast_calls)
        pc.max_leverage = 0.05  # strict bound rejects unseen responder query leverage
        book_pred = shared_contact.preview_forecast(engine, receipt, ("book",), b"unseen chapter page 999", (), responder="book")
        assert len(forecast_calls) == calls_pre_book + 1
        assert not torch.equal(pred_hit.cpu(), book_pred.cpu())

        # Weight mutation resets coord_version cleanly
        prev_ver = pc.coord_version
        engine.model.encoder.weight.add_(0.02)
        shared_contact.preview_forecast(engine, receipt, ("mother",), b"calm river leaf 2", (), responder="mother")
        assert pc.coord_version != prev_ver

    # Differentiable add_gradients ALWAYS invokes exact forecast() and produces non-zero trunk grad
    utter = engine._utter
    def choose_words():
        _, record = utter()
        words = b"calm river leaf 2"
        record["probs"] = [np.full(256, 1 / 256, dtype=np.float32)] * len(words)
        engine.mode = "silence"
        return words, record

    monkeypatch.setattr(engine, "_utter", choose_words)
    event_participation(engine)["phase"] = "express"
    event_step(engine, torch.randn(8, 4))
    calls_before_learn = len(forecast_calls)
    event_participation(engine)["phase"] = "receive"
    row = event_step(engine, torch.randn(8, 4))
    paid, = row["world"]["shared_contact_learning"]
    assert paid["trunk_grad_norm"] > 0
    assert len(forecast_calls) > calls_before_learn
    archive.close()


def test_r2_bidirectional_carrier_equivalence_all_three_carriers(tmp_path):
    from test_causal_relation_program import configured

    e = configured()
    archive = attach_archive(e, tmp_path / "causal")
    ensure_lifecore_change_tables(archive)
    archive.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lifecore_schema', '4')")
    archive.db.commit()

    base_param_count = sum(p.numel() for p in e.model.parameters())
    assert base_param_count > 0

    gen = torch.Generator().manual_seed(555)
    d_f, d_y = 4, 3
    x = torch.randn(7, d_f, generator=gen, dtype=torch.float64)
    y = torch.randn(7, d_y, generator=gen, dtype=torch.float64)
    q = torch.randn(2, d_f, generator=gen, dtype=torch.float64)
    fids = tuple(f"bi:{i}" for i in range(7))
    contract = CarrierContract(coord_version="bi1", input_space="relation_features", obs_kind="mother:direct")

    # 1. episodic_dual (n=3 <= 4) -> promote -> sufficient_primal (n=7 > 4)
    c_dual = CausalCarrierState.from_evidence(x[:3], y[:3], fids[:3], contract)
    assert c_dual.mode == "dual"
    c_primal = c_dual.advance(add_ids=fids[3:], add_x=x[3:], add_y=y[3:])
    assert c_primal is not None and c_primal.mode == "primal"

    # 2. sufficient_primal -> explicit D_exec ClosureVal persisted in SQLite & executed via eval_term
    crp.persist_relation_carrier(archive, c_primal, obj_id="lifecore:carrier:bi:0")
    cl = wrap_carrier_closure(c_primal, obj_id="lifecore:carrier:bi:0", version=1)
    dexec_out = eval_term(Apply(Value(cl), Value({"query": q, "ridge": 0.2})), {})
    assert dexec_out.status == OutcomeStatus.OK
    torch.testing.assert_close(dexec_out.outcome["mean"], c_primal.readout(q, 0.2)["mean"], atol=1e-10, rtol=1e-10)

    # 3. Shrink below d_f returns None -> rebuild compact episodic_dual preserving exact survival history
    assert c_primal.advance(remove_ids=fids[:4], remove_x=x[:4], remove_y=y[:4]) is None
    c_dual_again = CausalCarrierState.from_evidence(x[4:], y[4:], fids[4:], contract)
    assert c_dual_again.mode == "dual" and c_dual_again.fact_ids == fids[4:]

    # 4. Continuous GDN runtime carrier cache never alters nn.Module state_dict / parameter count
    assert sum(p.numel() for p in e.model.parameters()) == base_param_count
    archive.close()
