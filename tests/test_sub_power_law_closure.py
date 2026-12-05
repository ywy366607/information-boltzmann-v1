"""Cycle 2 sub-power-law closure contracts: column-centered calibration, schema 8 revision training, and cross-unknown fresh use."""
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local import finite_use_value as finite
from scripts.ib_local.causal_relation_program import Port
from scripts.ib_local.causal_use_value import queries
from scripts.ib_local.relation_evidence import evidence_key, mechanism_evidence
from scripts.ib_local.relation_retention_use import begin_fresh, configure as configure_retention, finish_fresh
from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints
from test_open_relation_applications import body


def _collect_facts(engine, archive, steps=4):
    observed = {}
    state = None
    for i in range(steps):
        engine.autonomous_event_clock = i
        engine.step(torch.randn(8, 4))
        state = _with_constraints(archive, engine._program_question_state,
                                  _row(archive, engine._program_question_state.binding.identity))
        observed.update((f.fact_id, f) for f in queries(engine, state))
    facts = list(observed.values())[:engine.replay_batch]
    return replace(state, constraints=tuple(facts), inherited=()), facts


def test_marginal_centered_loss_is_row_and_col_offset_invariant():
    base = torch.tensor([[3.0, 0.0, 0.5], [0.2, 4.0, 0.1], [0.1, 0.3, 3.5]],
                        dtype=torch.float64, requires_grad=True)
    row_shift = torch.tensor([[19.0], [-42.0], [7.5]], dtype=torch.float64)
    col_shift = torch.tensor([[-80.0, 55.0, -12.0]], dtype=torch.float64)

    loss_base = finite.conditional_response_loss(base)
    loss_shifted = finite.conditional_response_loss(base + row_shift + col_shift)
    torch.testing.assert_close(loss_base, loss_shifted, rtol=0.0, atol=1e-13)
    loss_base.backward()
    assert bool((base.grad.diag() < 0).all())


def test_marginal_centered_calibration_neutralizes_blind_predictor_and_recovers_signal(tmp_path, monkeypatch):
    torch.manual_seed(20261201)
    engine, archive, _ = body(tmp_path, schema=8)
    try:
        state, facts = _collect_facts(engine, archive, steps=4)
        facts = [f for f in facts if f.observed and not f.encoded and f.fact_id][:4]
        assert len(facts) >= 2
        k = len(facts)

        # Blind predictor with huge marginal density bias across columns -> zero centered info.
        col_bias = torch.linspace(-40.0, 40.0, k, dtype=torch.float32)[None, :]
        monkeypatch.setattr(finite, 'conditional_response_scores',
                            lambda *a, **kw: col_bias.expand(k, k).clone())
        blind = finite.response_calibration(engine, state, facts)
        assert blind['weight'] == 0.0
        assert abs(blind['information']) < 1e-6

        # True conditional diagonal advantage (+30 nats) buried under large column bias (std ~ 27).
        # Clear preview cache entry by altering relation_ridge temporarily.
        monkeypatch.setattr(engine, 'relation_ridge', engine.relation_ridge + 1e-5)
        monkeypatch.setattr(finite, 'conditional_response_scores',
                            lambda *a, **kw: col_bias.expand(k, k) + 30.0 * torch.eye(k))
        cal = finite.response_calibration(engine, state, facts)
        assert cal['weight'] > 0.9
        assert cal['information'] > 0.9 * math.log(k)
    finally:
        archive.close()


def test_schema8_preserves_revision_training_and_selective_inheritance_hook(tmp_path):
    torch.manual_seed(20261202)
    engine, archive, config = body(tmp_path, schema=8)
    try:
        assert config['shared_revision_learning']['schema'] == 8
        assert engine.shared_revision_learning_schema == 8
        engine.replay_batch = engine.model.memory.topk
        saw_shared_revision = False
        for i in range(4):
            engine.autonomous_event_clock = i
            row = engine.step(torch.randn(8, 4))
            if row.get('shared_revision_learning') is not None:
                saw_shared_revision = True
        assert saw_shared_revision
    finally:
        archive.close()


def test_begin_fresh_includes_deduplicated_inherited_facts_without_sql_writes(tmp_path):
    torch.manual_seed(20261203)
    engine, archive, _ = body(tmp_path, schema=8)
    try:
        from scripts.ib_local.identified_event_credit import configure as configure_credit
        if getattr(engine, 'event_credit_mode', None) != 'identified':
            configure_credit(engine, 'identified')
        configure_retention(engine, 'observe', schema=2)
        base_state, facts = _collect_facts(engine, archive, steps=4)
        facts = [f for f in facts if f.observed and not f.encoded and f.fact_id]
        assert len(facts) >= 2
        direct_fact = facts[0]
        inherited_only = facts[1]
        # Construct state where direct constraints only keep facts[0] and inherited holds both
        # direct_fact (duplicate -> must be deduplicated) and inherited_only (cross-unknown parent fact).
        split_state = replace(base_state, constraints=(direct_fact,), inherited=(direct_fact, inherited_only))
        changes_before = archive.db.total_changes
        src = engine._read_source().reshape(1, -1)
        act = src + 0.05
        frozen = begin_fresh(engine, split_state, src, act)
        assert frozen is not None
        assert set(frozen['cut'].keys()) == {evidence_key(direct_fact), evidence_key(inherited_only)}
        report = finish_fresh(engine, frozen, inherited_only.outcome)
        assert report is not None
        assert evidence_key(inherited_only) in report['benefits']
        assert archive.db.total_changes == changes_before
    finally:
        archive.close()
