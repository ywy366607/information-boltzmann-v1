"""Production U, transaction timing, quadrature and complete restore checks."""
import copy
from dataclasses import replace
import gzip

import pytest
import torch

from scripts.ib_local.causal_use_value import configure, queries
from scripts.ib_local.finite_use_value import expected
from scripts.ib_local.causal_relation_program import mechanism
from scripts.ib_local.causal_use_transport import finish


def test_paid_use_matches_sql_U_and_prediction_is_permutation_invariant(tmp_path):
    from test_joint_relation_update import body
    torch.manual_seed(21)
    e, archive = body(tmp_path, revision=4)
    configure(e, 'C2')
    e.causal_use_transport_audit = True
    verified = 0
    try:
        for i in range(3):
            e.autonomous_event_clock = i
            row = e.step(torch.randn(8, 4))
            finish(e, row)  # Runner's repeated observer must be idempotent.
            assert not hasattr(e, '_deferred_causal_use_optimizer_step')
            assert not hasattr(e, '_finite_use_commit_pending')
            assert row['wood_target'][3] == float(torch.tensor(10*row['metal_g']))
            if row['use_transport']['committed']:
                gain = row['use_transport']['mean']['actual_U_gain']
                if gain is not None:
                    verified += 1
                    assert abs(row['metal_g']-gain) < 3e-6
                else:
                    assert row['metal_g'] == 0.
                assert row['use_transport']['measurement_event'] == 'finite_U_commit_before_value_fit'
                assert row['causal_use']['finite_U']['verified']
        assert verified > 0
        state = e._program_question_state
        facts = queries(e, state)
        source = e._internal_source.reshape(1, -1).expand(3, -1)
        actions = e._internal_action
        with torch.no_grad():
            d = mechanism(e.model, state, source, actions, ridge=e.relation_ridge)
            before = copy.deepcopy(e.model.state_dict())
            actual = expected(e, state, source, actions, d, facts)
            reordered = replace(state, constraints=tuple(reversed(state.constraints)))
            d2 = mechanism(e.model, reordered, source.flip(0), actions.flip(0), ridge=e.relation_ridge)
            other = expected(e, reordered, source.flip(0), actions.flip(0), d2, facts[::-1])
        torch.testing.assert_close(actual, other.flip(0), rtol=2e-5, atol=2e-6)
        from test_joint_world_cycle import assert_same_saved_values
        assert_same_saved_values(before, e.model.state_dict())
    finally:
        archive.close()


@pytest.mark.parametrize('reference_use', [False, True])
def test_finite_U_full_restore_keeps_next_action_update_and_receipt(tmp_path, reference_use):
    from test_joint_relation_update import body
    from test_joint_world_cycle import assert_same_saved_values
    from scripts.ib_local.mother_checkpoint import save
    from scripts.ib_local.navigation_checkpoint import restore
    from scripts.ib_local.causal_archive import attach_archive
    from scripts.ib_local.shared_unknown_bindings import configure_shared_unknowns
    from scripts.ib_local.joint_relation_update import configure_joint_relation_update
    e, archive = body(tmp_path/'live', revision=4)
    restored_archive = None
    try:
        from scripts.ib_local.reference_use import configure as configure_reference_use
        configure(e, 'C2'); e.autonomous_event_clock = 0
        config = dict(joint_relation_update={'schema': 1, 'implementation_revision': 4},
            shared_unknowns={'schema': 1}, causal_use_value={'schema': 1, 'arm': 'C2'},
            identity_preview_revision=1)
        if reference_use:
            configure_reference_use(e, config)
        e.step(torch.randn(8, 4))
        save(e, tmp_path/'saved', 1, config)
        with gzip.open(tmp_path/'saved/last.pt.gz', 'rb') as stream:
            state = torch.load(stream, map_location='cpu', weights_only=False)
        row = e.step(torch.randn(8, 4))
        model, optimizer = copy.deepcopy(e.model.state_dict()), copy.deepcopy(e.optimizer.state_dict())
        other, unused = body(tmp_path/'fresh', revision=4)
        unused.close(); del other.model._causal_archive
        # Production restoration loads engine fields before configuring C2.
        # Pre-configuring the fresh body here would mask lost runtime flags.
        restore(other, state)
        restored_archive = attach_archive(other, tmp_path/'restored',
            manifest=state['config']['causal_archive'], relation_capacity=archive.budgets['relations'])
        configure_shared_unknowns(other); configure_joint_relation_update(other, revision=4)
        configure(other, 'C2')
        if state['config'].get('reference_use') == 1:
            configure_reference_use(other, state['config'])
        assert getattr(other.model, 'identity_preview_revision', 0) == 1
        actual = other.step(torch.randn(8, 4))
        if reference_use:
            assert actual['causal_use']['finite_U']['reference_use'] is not None
            query = 'SELECT * FROM reference_use ORDER BY relation_id,unknown_id'
            assert restored_archive.db.execute(query).fetchall() == archive.db.execute(query).fetchall()
        for key in ('choice', 'utterance_hex', 'causal_use', 'shared_unknown', 'metal_g'):
            assert row[key] == actual[key], key
        assert_same_saved_values(model, other.model.state_dict())
        assert_same_saved_values(optimizer, other.optimizer.state_dict())
    finally:
        archive.close()
        if restored_archive is not None:
            restored_archive.close()


def test_finite_use_begin_reuses_exact_expected_across_cloned_inputs(tmp_path, monkeypatch):
    from test_joint_relation_update import body
    from scripts.ib_local import finite_use_value as fuv
    torch.manual_seed(29)
    e, archive = body(tmp_path, revision=4)
    configure(e, 'C2')
    try:
        for i in range(2):
            e.autonomous_event_clock = i
            e.step(torch.randn(8, 4))
        state = e._program_question_state
        facts = queries(e, state)
        assert facts
        source = e._internal_source.reshape(1, -1).expand(len(e._internal_action), -1).clone()
        actions = e._internal_action.clone()
        with torch.no_grad():
            d = mechanism(e.model, state, source, actions, ridge=e.relation_ridge)
            vals = fuv.expected(e, state, source, actions, d, facts)
            d['finite_expected'] = vals
        calls = [0]
        orig_expected = fuv.expected
        def counting_expected(*a, **kw):
            calls[0] += 1
            return orig_expected(*a, **kw)
        monkeypatch.setattr(fuv, 'expected', counting_expected)
        e.causal_use_pending = {}
        fuv.begin(e, dict(choice=1), d, facts)
        assert calls[0] == 0
        assert e.causal_use_pending['finite']['expected'] == float(vals[1])
        # A newly conditioned prediction has no carried utility.
        d = {k:v for k,v in d.items() if k != 'finite_expected'}
        e._internal_source = e._internal_source + 0.25
        e.causal_use_pending = {}
        fuv.begin(e, dict(choice=1), d, facts)
        assert calls[0] == 1
    finally:
        archive.close()


def test_shared_revision_trains_the_same_U_without_committing_or_new_backbone(tmp_path, monkeypatch):
    from test_joint_relation_update import body
    from scripts.ib_local.finite_use_value import configure_revision_learning, revision_training_loss
    from scripts.ib_local.shared_unknown_bindings import _with_constraints, _row
    from scripts.ib_local.relation_evidence import mechanism_evidence
    from scripts.ib_local.causal_relation_program import Port
    torch.manual_seed(230129)
    engine, archive = body(tmp_path, revision=4)
    configure(engine, 'C2')
    engine.autonomous_event_clock = 0
    try:
        row = engine.step(torch.randn(8, 4))
        state = _with_constraints(archive, engine._program_question_state,
                                  _row(archive, row['shared_unknown']['identity']))
        engine._program_question_state = state
        facts = [f for f in mechanism_evidence(engine.model, state, Port.MOTHER)
                 if f.observed and not f.encoded][:engine.replay_batch]
        assert facts
        config = {}
        configure_revision_learning(engine, config)
        assert config['shared_revision_learning']['schema'] == 1
        model_before = copy.deepcopy(engine.model.state_dict())
        changes = archive.db.total_changes
        state_before = engine._program_question_state
        # Existing recorded numerical body's response, not a teacher oracle.
        fact = facts[-1]
        incoming_source, incoming_action = fact.source[0], fact.action[0]
        target = fact.outcome[0]
        original = __import__('scripts.ib_local.causal_relation_program', fromlist=['mechanism']).mechanism
        exclusions = []
        def checked(model, candidate, source, action, **kwargs):
            exclusions.append(kwargs.get('exclude_fact'))
            return original(model, candidate, source, action, **kwargs)
        monkeypatch.setattr('scripts.ib_local.causal_relation_program.mechanism', checked)
        monkeypatch.setattr(engine.model, 'predict_observed', lambda *a, **k: pytest.fail('extra full-body pass'))
        loss, report = revision_training_loss(engine, incoming_source, incoming_action, target, facts)
        assert torch.isfinite(loss) and loss.requires_grad
        assert report['queries'] == len(facts)
        assert exclusions == [f.fact_id for f in facts]
        engine.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert engine.model.encoder.weight.grad is not None
        assert engine.model.long_predictor[0].weight.grad is not None
        assert any(p.grad is not None for p in engine.model.relation_basis.parameters())
        assert archive.db.total_changes == changes
        assert engine._program_question_state is state_before
        from test_joint_world_cycle import assert_same_saved_values
        assert_same_saved_values(engine.model.state_dict(), model_before)
    finally:
        archive.close()


def test_shared_revision_absent_response_keeps_real_replay_without_fake_innovation(tmp_path):
    from test_joint_relation_update import body
    from scripts.ib_local.finite_use_value import configure_revision_learning, revision_training_loss
    from scripts.ib_local.shared_unknown_bindings import _with_constraints, _row
    from scripts.ib_local.relation_evidence import mechanism_evidence
    from scripts.ib_local.causal_relation_program import Port
    engine, archive = body(tmp_path, revision=4)
    configure(engine, 'C2')
    engine.autonomous_event_clock = 0
    try:
        row = engine.step(torch.randn(8, 4))
        state = _with_constraints(archive, engine._program_question_state,
                                  _row(archive, row['shared_unknown']['identity']))
        engine._program_question_state = state
        facts = [f for f in mechanism_evidence(engine.model, state, Port.MOTHER)
                 if f.observed and not f.encoded][:engine.replay_batch]
        assert facts
        configure_revision_learning(engine)
        loss, report = revision_training_loss(engine, facts[0].source[0], facts[0].action[0], None, facts)
        assert torch.isfinite(loss)
        assert not report['innovation_used']
        empty, diagnostic = revision_training_loss(engine, facts[0].source[0], facts[0].action[0], None, ())
        assert float(empty) == 0 and diagnostic['queries'] == 0
    finally:
        archive.close()


def test_shared_revision_runs_inside_original_update_and_verifies_original_U(tmp_path):
    from test_joint_relation_update import body
    from scripts.ib_local.finite_use_value import configure_revision_learning
    torch.manual_seed(230130)
    engine, archive = body(tmp_path, revision=4)
    configure(engine, 'C2')
    engine.autonomous_event_clock = 0
    config = {}
    try:
        configure_revision_learning(engine, config)
        original_settlement = engine.settlement_kind
        params = [id(p) for group in engine.optimizer.param_groups for p in group['params']]
        found = False
        for i in range(3):
            engine.autonomous_event_clock = i
            row = engine.step(torch.randn(8, 4))
            assert row['causal_use']['finite_U']['verified']
            assert 'shared_revision_learning' in row
            report = row['shared_revision_learning']
            found |= report['queries'] > 0
            assert report['queries'] <= engine.replay_batch
        assert found
        assert params == [id(p) for group in engine.optimizer.param_groups for p in group['params']]
        assert engine.settlement_kind == original_settlement
    finally:
        archive.close()


def test_shared_revision_continuation_flag_is_saved_and_old_configs_keep_their_objective():
    from types import SimpleNamespace
    from scripts.ib_local.finite_use_value import configure_revision_learning
    engine = SimpleNamespace(model=SimpleNamespace(joint_relation_update_revision=4), causal_use_arm='C2')
    config = {}
    configure_revision_learning(engine, config)
    assert engine.shared_revision_learning_schema == 1
    assert config['shared_revision_learning']['schema'] == 1
    old = SimpleNamespace(model=engine.model, causal_use_arm='C2')
    assert not hasattr(old, 'shared_revision_learning_schema')
    with pytest.raises(ValueError, match='canonical'):
        configure_revision_learning(SimpleNamespace(model=engine.model, causal_use_arm='A'), {})
