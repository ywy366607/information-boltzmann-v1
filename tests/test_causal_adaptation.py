"""Current-parameter operator learning with strict real support chronology."""
import copy
from dataclasses import replace

import pytest
import torch

from test_conditional_response_learning import _ready
from scripts.ib_local.finite_use_value import (
    causal_replay_distributions, configure_revision_learning, revision_training_loss, score_state,
)
from scripts.ib_local.causal_relation_program import mechanism, Port, log_score


def prepared(path):
    engine, archive, config, state, facts = _ready(path)
    configure_revision_learning(engine, config, schema=7)
    assert len(facts) > 1
    assert len({f.stamp for f in facts}) > 1
    return engine, archive, config, state, facts


def test_causal_read_matches_original_solver_on_exact_earlier_identity_scope(tmp_path):
    engine, archive, _, state, facts = prepared(tmp_path)
    try:
        ds, counts = causal_replay_distributions(engine, state, facts)
        for q, actual, count in zip(facts, ds, counts):
            earlier = tuple(f for f in facts if f.stamp < q.stamp and f.fact_id != q.fact_id)
            scoped = replace(state, constraints=earlier, extra=(), inherited=())
            expected = mechanism(engine.model, scoped, q.source, q.action,
                                 exclude_fact=q.fact_id, ridge=engine.relation_ridge)
            assert count == len(earlier)
            for key in ('mean', 'base', 'scale2'):
                torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-6)
            assert actual['df'] == expected['df']
    finally:
        archive.close()


def test_future_raw_content_and_gradient_cannot_enter_earlier_support_read(tmp_path):
    engine, archive, _, state, facts = prepared(tmp_path)
    try:
        first, last = min(facts, key=lambda f:f.stamp), max(facts, key=lambda f:f.stamp)
        leaf = last.outcome.detach().clone().requires_grad_(True)
        changed = replace(last, source=last.source+91, action=last.action-78, outcome=leaf)
        altered = replace(state, constraints=tuple(changed if f.fact_id == last.fact_id else f for f in facts),
                          inherited=(), extra=())
        a, counts = causal_replay_distributions(engine, state, [first])
        b, other_counts = causal_replay_distributions(engine, altered, [first])
        assert counts == other_counts == [0]
        torch.testing.assert_close(a[0]['mean'], b[0]['mean'], rtol=0, atol=0)
        torch.testing.assert_close(a[0]['scale2'], b[0]['scale2'], rtol=0, atol=0)
        grad, = torch.autograd.grad(b[0]['mean'].sum()+b[0]['scale2'].sum(), [leaf], allow_unused=True)
        assert grad is None or not bool((grad != 0).any())
        # Alter the ACTUAL earlier support: it must affect the later read.
        shifted = replace(first, outcome=first.outcome+.5)
        before, _ = causal_replay_distributions(engine, state, [last])
        after, _ = causal_replay_distributions(engine, replace(state,
            constraints=tuple(shifted if f.fact_id == first.fact_id else f for f in facts),
            extra=(), inherited=()), [last])
        assert not torch.equal(before[0]['mean'], after[0]['mean'])
    finally:
        archive.close()


def test_tied_stamps_do_not_create_an_invented_order(tmp_path):
    engine, archive, _, state, facts = prepared(tmp_path)
    try:
        tied = [replace(f, stamp=9) for f in facts]
        scoped = replace(state, constraints=tuple(tied), extra=(), inherited=())
        _, counts = causal_replay_distributions(engine, scoped, tied)
        assert counts == [0]*len(tied)
    finally:
        archive.close()


def test_support_solve_has_real_meta_gradient_beyond_detached_query_gradient(tmp_path, monkeypatch):
    import scripts.ib_local.causal_relation_program as program
    engine, archive, _, state, facts = prepared(tmp_path)
    try:
        last = max(facts, key=lambda f:f.stamp)
        label = engine.model.encoder(last.outcome).detach()
        parameters = (engine.model.encoder.weight, engine.model.relation_basis.action.weight)
        original = program.posterior
        ds, counts = causal_replay_distributions(engine, state, [last])
        assert counts[0] > 0
        loss = -log_score(ds[0], label).mean()
        full = torch.autograd.grad(loss, parameters)
        def frozen_support(x, y, q, ridge, **kw):
            return original(x.detach(), y.detach(), q, ridge, **kw)
        monkeypatch.setattr(program, 'posterior', frozen_support)
        ds, _ = causal_replay_distributions(engine, state, [last])
        frozen = torch.autograd.grad(-log_score(ds[0], label).mean(), parameters)
        assert all(bool(torch.isfinite(g).all()) for g in full)
        assert any(float((a-b).norm()) > 1e-8 for a,b in zip(full, frozen))
    finally:
        archive.close()


def test_same_real_update_keeps_compression_but_uses_forward_support_learning_and_calibration(tmp_path, monkeypatch):
    from scripts.ib_local import finite_use_value as finite
    from test_joint_world_cycle import assert_same_saved_values
    engine, archive, config, state, facts = prepared(tmp_path)
    try:
        model_before = copy.deepcopy(engine.model.state_dict())
        changes = archive.db.total_changes
        monkeypatch.setattr(engine.model, 'predict_observed', lambda *a, **kw: pytest.fail('extra GDN execution'))
        source, action, target = facts[-1].source[0], facts[-1].action[0], facts[-1].outcome[0]
        loss, report = revision_training_loss(engine, source, action, target, facts)
        assert report['queries'] == len(facts)
        assert 'causal_support_counts' in report and len(report['causal_support_counts']) == len(facts)
        engine.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert engine.model.encoder.weight.grad is not None
        engine.optimizer.zero_grad(set_to_none=True)
        assert archive.db.total_changes == changes
        assert_same_saved_values(model_before, engine.model.state_dict())
        calls = []
        real = finite.causal_replay_distributions
        def counted(*a, **kw):
            calls.append(1); return real(*a, **kw)
        monkeypatch.setattr(finite, 'causal_replay_distributions', counted)
        calibrated = finite.response_calibration(engine, state, facts)
        assert calls == [1] and 0 <= calibrated['weight'] <= 1
        configure_revision_learning(engine, schema=6)
        revision_training_loss(engine, source, action, target, facts)
        assert calls == [1]
        assert config['shared_revision_learning']['adaptation']
    finally:
        archive.close()


def test_returned_base_reuses_exact_existing_shared_operator_and_dual_tangent(tmp_path):
    from scripts.ib_local.causal_relation_program import _bound_evidence_design
    from scripts.ib_local.quadratic_revision import evidence_correction
    engine, archive, _, state, facts = prepared(tmp_path)
    try:
        x, y = _bound_evidence_design(engine.model, facts, Port.MOTHER, False, False)
        xx, yy, base = _bound_evidence_design(engine.model, facts, Port.MOTHER, False, False, return_base=True)
        torch.testing.assert_close(x, xx, rtol=0, atol=0)
        torch.testing.assert_close(y, yy, rtol=0, atol=0)
        raw = engine.model.encoder(torch.cat([f.outcome for f in facts]))
        torch.testing.assert_close(raw-base, y, rtol=0, atol=0)
        # Numerical derivative check on this actual body's encoded evidence.
        x, y = x.detach().double(), y.detach().double()
        q = x[-1:].clone(); x, y = x[:-1], y[:-1]
        dx = torch.ones_like(x)/max(1,x.numel())
        ridge = float(engine.relation_ridge)
        def solve(v): return evidence_correction(v, y, q, ridge)[2]
        _, derivative = torch.autograd.functional.jvp(solve, (x,), (dx,))
        eps = 1e-5
        finite_difference = (solve(x+eps*dx)-solve(x-eps*dx))/(2*eps)
        torch.testing.assert_close(derivative, finite_difference, rtol=2e-5, atol=2e-7)
    finally:
        archive.close()
