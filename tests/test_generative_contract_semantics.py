"""Mathematical/interface regression checks, not model capability experiments."""
import copy
import json
import math
import sqlite3
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local import compositional_contracts as cc
from scripts.ib_local import generative_contract_runtime as rt
from scripts.ib_local import primal_sufficient_stats as pss
from scripts.ib_local import stage2_generative_templates as st2


@pytest.fixture
def archive():
    a = SimpleNamespace(db=sqlite3.connect(':memory:'))
    rt.ensure_tables(a)
    yield a
    a.db.close()


def distribution(mu=0., df=5.):
    return dict(mean=[mu], scale2=[1.], df=df)


def snapshot(archive, metric='squared_error'):
    ref = cc.build_functional_reference(target_signature='fixed:test', target_dim=1,
        target_metric=metric, belief_snapshot_key='prior:test', coordinate_version='fixed:1',
        frozen_pre_outcome=True)
    return rt.freeze_prediction(archive, decision_id='decision:1', clock=0, reference=ref,
        candidates={'a': dict(prior=.4, version=1, density=distribution()),
                    'b': dict(prior=.6, version=1, density=distribution(5.))}, encoder={})


def test_likelihood_at_one_outcome_is_not_distribution_overlap():
    p, q = distribution(), distribution(.1)
    # Far in the tails, a pointwise likelihood ratio can be nearly one even
    # though distributions differ; a more extreme observed winner says nothing
    # about integrals either. The calculation uses densities, not this point.
    same = rt.student_overlap_upper(p, p)
    close = rt.student_overlap_upper(p, q)
    distant = rt.student_overlap_upper(p, distribution(20.))
    assert same['overlap_upper_estimate'] == 1.
    assert .99 < close['overlap_upper_estimate'] <= 1.
    assert distant['overlap_upper_estimate'] < .5
    assert distant['tails_included']
    assert not distant['interval_certified']


def test_mixture_density_normalization_and_marginal_bound():
    p = dict(mixture_components=[dict(distribution(), weight=.2), dict(distribution(), weight=.8)])
    frozen = rt.freeze_student_distribution(p)
    y = torch.tensor([1.2], dtype=torch.float64)
    assert torch.allclose(rt.student_log_density(frozen, y), rt.student_log_density(distribution(), y))
    assert rt.student_overlap_upper(frozen, distribution())['overlap_upper_estimate'] == 1.


def test_identification_handles_all_possible_truths_and_never_multiplies_contexts(archive):
    snap = snapshot(archive)
    ident = rt.prediction_identification(snap)
    assert set(ident['error_upper_by_generating_candidate']) == {'a', 'b'}
    assert ident['worst_case_error_upper'] == max(ident['error_upper_by_generating_candidate'].values())
    assert not ident['path_bound_available']
    assert ident['reference_hash'] == snap['reference_hash']


def test_reference_defaults_and_immutable_prediction(archive):
    ref = cc.build_functional_reference(target_signature='x')
    assert not ref.frozen_pre_outcome
    with pytest.raises(ValueError, match='pre-world'):
        rt.freeze_prediction(archive, decision_id='bad', clock=0, reference=ref, candidates={'a': {}}, encoder={})
    snap = snapshot(archive)
    bad = copy.deepcopy(snap)
    bad['candidates']['a']['prior'] = .9
    ref = cc.FunctionalReference(**{**snap['reference'], 'target_ports': tuple(snap['reference']['target_ports'])})
    with pytest.raises(ValueError, match='immutable'):
        rt.freeze_prediction(archive, decision_id='decision:1', clock=0, reference=ref,
                             candidates=bad['candidates'], encoder={})


def test_directional_improvement_cannot_certify_unseen_unstable_direction():
    e = torch.tensor([1., 0.], dtype=torch.float64)
    a = torch.diag(torch.tensor([2., -1.], dtype=torch.float64))
    after = e - .1 * (a @ e)
    observed = cc.compute_executed_step_certificate(e, after, a @ e, .1)
    assert observed.actual_ratio < 1.
    assert not observed.q_strictly_contractive
    global_bound = cc.compute_executed_step_certificate(e, after, a @ e, .1,
        executed_operator=a, functional_reference_hash='fref:known', reference_registered_pre_step=True)
    assert global_bound.contraction_q > 1.
    assert not global_bound.q_strictly_contractive


def test_jvp_actual_transition_keeps_affine_and_nonlinear_drift():
    e = torch.tensor([.5, 1.], dtype=torch.float64)
    def actual_update(x):
        return .7 * x + .02 * x.square() + torch.tensor([.03, -.01], dtype=x.dtype)
    lin = rt.linearize_functional_transition(actual_update, e, .1)
    cert = cc.compute_executed_step_certificate(e, lin['error_after'], lin['Ae'], .1,
        executed_operator=lin['executed_operator'], functional_reference_hash='fref:jvp',
        reference_registered_pre_step=True)
    assert cert.operator_bound_available
    assert math.isclose(cert.perturbation_d_norm_sq, float(lin['perturbation'].square().sum()), rel_tol=1e-10)


def test_noncommuting_steps_include_cross_terms_and_reject_mixed_references():
    e = torch.tensor([1., 2.], dtype=torch.float64)
    matrices = [torch.tensor([[2., 1.], [1., 3.]], dtype=torch.float64),
                torch.tensor([[3., -.2], [-.2, 1.]], dtype=torch.float64)]
    assert not torch.allclose(matrices[0] @ matrices[1], matrices[1] @ matrices[0])
    certs = []
    for i, a in enumerate(matrices):
        after = e - .1 * a @ e + .05
        certs.append(cc.compute_executed_step_certificate(e, after, a @ e, .1, clock=i,
            executed_operator=a, functional_reference_hash='same', reference_registered_pre_step=True))
        e = after
    summary = cc.compose_step_contraction_product(certs)
    assert summary['bound_applicable']
    assert float(e.square().sum()) <= summary['energy_upper_with_perturbations']
    from dataclasses import replace
    bad = cc.compose_step_contraction_product([certs[0], replace(certs[1], functional_reference_hash='different')])
    assert not bad['bound_applicable']
    assert bad['product_q'] is None


def test_nearby_codes_with_different_readouts_have_no_forced_collision(monkeypatch):
    a, b = object(), object()
    def encoded(model, facts, feature_mask=None):
        if facts[0] is a:
            return torch.tensor([[1., 0.]]), torch.tensor([[0.]]), None
        return torch.tensor([[2., 0.]]), torch.tensor([[10.]]), None
    monkeypatch.setattr(st2, '_encode_facts', encoded)
    receipt = st2.check_target_collision_floor(None, [a], [b])
    assert receipt.near_input_pair_count == 1
    assert receipt.proven_collision_floor == 0.
    assert not receipt.collision_exceeds_tol
    assert receipt.proximity_only
    # A linear readout p(x)=10*x_0-10 fits both exactly.
    assert rt.collision_floor(torch.tensor([0.]), torch.tensor([10.]), 10.) == 0.


def test_shared_evidence_rejects_duplicate_identity_and_coordinate_changes():
    x, y = torch.eye(2), torch.zeros(2, 1)
    a = pss.PrimalSufficientStats.from_design(x, y, evidence_eids=(1, 2), coord_ver='one')
    with pytest.raises(ValueError, match='overlapping'):
        pss.compute_shared_evidence_gain_certificate(a, a)
    b = pss.PrimalSufficientStats.from_design(x, y, evidence_eids=(3, 4), coord_ver='two')
    with pytest.raises(ValueError, match='coordinate|mapping'):
        pss.compute_shared_evidence_gain_certificate(a, b)


def test_cost_identity_is_idempotent_and_future_validation_can_fail(archive):
    snap = snapshot(archive)
    for cid, clk in [('one', 10), ('two', 20)]:
        kwargs = dict(cost_id=cid, operation_id='operation:1', phase='validation', clock=clk, compute_ms=1000.)
        rt.record_cost(archive, **kwargs)
        rt.record_cost(archive, **kwargs)
    assert rt.resource_summary(archive)['compute_ms'] == 2000.
    with pytest.raises(ValueError, match='immutable'):
        rt.record_cost(archive, cost_id='one', operation_id='operation:1', phase='validation', clock=10, compute_ms=2000.)
    rt.record_burden(archive, receipt_id='fit', reference_hash=snap['reference_hash'],
        start_clock=0, end_clock=10, burden_before=100., burden_after=50., cost_ids=('one',), metric='squared_error')
    rt.freeze_resource_rate(archive, reference_hash=snap['reference_hash'], cutoff_clock=10, metric='squared_error')
    rt.record_burden(archive, receipt_id='future', reference_hash=snap['reference_hash'],
        start_clock=10, end_clock=20, burden_before=50., burden_after=60., cost_ids=('two',), metric='squared_error')
    report = rt.resource_summary(archive, cutoff_clock=10)
    assert report['compute_ms'] == 2000.  # future paid costs stay in the ledger
    assert report['segments'][0]['frozen_rate'] == math.log(2.)
    assert report['segments'][0]['validation_passed'] is False
    with pytest.raises(ValueError, match='before future'):
        rt.freeze_resource_rate(archive, reference_hash=snap['reference_hash'], cutoff_clock=10, metric='squared_error')


def test_costs_without_burden_never_manufacture_an_exponential_rate(archive):
    rt.record_cost(archive, cost_id='cost', operation_id='op', phase='failed_proposal', clock=1, compute_ms=500.)
    report = rt.resource_summary(archive)
    assert report['fitted_rate_per_compute_second'] is None
    assert report['rate_status'] == 'unmeasured_no_contiguous_burden_segment'


def test_real_body_prequential_score_survives_weight_changes_and_template_promotion(tmp_path):
    from dataclasses import replace
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from scripts.ib_local.causal_relation_program import Evidence, Port
    engine, a = _v20_body(tmp_path / 'body')
    try:
        st2.configure(engine)
        seed = st2._default_seed_templates()[0]
        tmpl = replace(seed, template_id='test:prediction', metadata={})
        st2.save_template(a, tmpl, clock=1)
        d = engine.model.encoder.in_features
        src, act, y = (torch.randn(1, d) for _ in range(3))
        snap = st2.freeze_program_predictions(engine.model, a, [tmpl], src, act,
                                              decision_id='real-pre-world', clock=1)
        expected_y = rt.encode_frozen_target(a, snap['encoder'], y)
        expected = float(rt.student_log_density(snap['candidates'][tmpl.template_id]['density'], expected_y)) / expected_y.numel()
        with torch.no_grad():
            engine.model.encoder.weight.add_(5.)
        st2.save_template(a, replace(tmpl, version=2), clock=2)
        ev = Evidence(src, act, y, Port.MOTHER, True, fact_id='episode:future')
        q = st2.record_common_event_prequential_scores(engine.model, a, [replace(tmpl, version=2)],
            ev, clock=3, frozen_snapshot=snap)
        assert math.isclose(q[tmpl.template_id].value, expected, rel_tol=1e-10)
        row = a.db.execute('SELECT template_version FROM template_prequential_scores WHERE event_id=?', ('episode:future',)).fetchone()
        assert row[0] == 1  # credit follows the version that made the prediction
        assert st2.record_common_event_prequential_scores(engine.model, a, [tmpl], ev, clock=3) == {}
        # Replays use the same prediction and never add another score/outcome.
        st2.record_common_event_prequential_scores(engine.model, a, [tmpl], ev, clock=3, frozen_snapshot=snap)
        assert a.db.execute('SELECT COUNT(*) FROM generative_prediction_outcomes').fetchone()[0] == 1
    finally:
        a.close()
