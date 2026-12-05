"""Production binding/gradient/transaction contracts, not capability training."""
import copy
import gzip
import json
from dataclasses import replace

import pytest
import torch

from scripts.ib_local.causal_relation_program import Port, mechanism, real_evidence
from scripts.ib_local.causal_use_value import configure
from scripts.ib_local.finite_use_value import configure_revision_learning
from scripts.ib_local.question_evidence_chain import configure as configure_chain
from scripts.ib_local.shared_unknown_bindings import (
    _application_proposals, _payload, _row, _supports, _with_constraints,
    candidates, select, configure_shared_unknowns,
)
from test_joint_relation_update import body as make_body
from test_joint_world_cycle import assert_same_saved_values


def body(path, schema=4):
    engine, archive = make_body(path, revision=4)
    configure_chain(engine, schema=2)
    configure(engine, 'C2')
    from scripts.ib_local.identified_event_credit import configure as configure_event_identity
    configure_event_identity(engine, 'identified')
    config = dict(joint_relation_update=dict(schema=1, implementation_revision=4),
                  shared_unknowns=dict(schema=1), causal_use_value=dict(schema=1, arm='C2'),
                  question_evidence_chain=dict(schema=2), identity_preview_revision=1,
                  event_credit=dict(schema=1, mode='identified'))
    configure_revision_learning(engine, config, schema=schema)
    engine.autonomous_event_clock = 0
    return engine, archive, config


def origin(engine, archive):
    row = engine.step(torch.randn(8, 4))
    q = _row(archive, row['shared_unknown']['identity'])
    assert _supports(archive, q['identity'])
    engine._active_concern = dict(unknown_id=q['identity'])
    return q


def proposals(engine, archive, q, source):
    engine._active_concern = dict(unknown_id=q['identity'])
    return candidates(engine, engine._program_question_state, source, source,
                      source, 'unobserved', retained_packet=None)


def test_rebinding_changes_known_premises_without_fabricating_or_committing_history(tmp_path):
    engine, archive, _ = body(tmp_path)
    try:
        q = origin(engine, archive)
        source = engine._internal_source[None] + .37
        before = archive.db.total_changes
        choices = proposals(engine, archive, q, source)
        app = next(p for p in choices if p['payload'].get('application'))
        assert app['payload']['application'] == dict(origin=q['identity'], version=q['version'])
        assert app['state'].constraints == () and app['state'].inherited
        from scripts.ib_local.causal_use_value import queries
        assessed = queries(engine, app['state'])
        assert assessed and {e.fact_id for e in assessed} <= {e.fact_id for e in app['state'].inherited}
        assert app['signature'] != q.get('signature')
        torch.testing.assert_close(app['state'].binding_premises['source'], source)
        assert app['role'] == Port(q['payload']['role'])
        assert archive.db.total_changes == before
        # Issuing this application creates no observed child evidence.
        bound = select(engine, app, engine._program_question_state)
        child = _row(archive, bound.binding.identity)
        assert child['identity'] != q['identity']
        assert _supports(archive, child['identity']) == ()
        assert _row(archive, q['identity']) == q
        assert engine._shared_question_receipt['application']['origin'] == q['identity']
        assert json.loads(json.dumps(child['payload'])) == child['payload']
    finally:
        archive.close()


def test_same_boundary_has_no_new_application_and_participants_remain_distinct(tmp_path):
    engine, archive, _ = body(tmp_path)
    try:
        q = origin(engine, archive)
        item = dict(question=q, signature='existing', recalled=True)
        old = engine.model.memory.source.new_tensor(q['payload']['source']).reshape(1, -1)
        assert _application_proposals(engine, [item], old) == []
        if q['payload']['participant_id'] != 'open':
            engine._current_target_participant = 'another-person'
            assert _application_proposals(engine, [item], old+1) == []
    finally:
        archive.close()


def test_parent_is_one_current_read_only_call_and_missing_parent_clears_old_prior(tmp_path):
    engine, archive, _ = body(tmp_path)
    try:
        q = origin(engine, archive)
        source = engine._internal_source[None] + .57
        app = next(p for p in proposals(engine, archive, q, source) if p['payload'].get('application'))
        selected = select(engine, app, engine._program_question_state)
        child = _row(archive, selected.binding.identity)
        frozen = tuple(e.fact_id for e in selected.inherited)
        # A later real revision of the parent is visible on a NEW call only.
        with archive.db:
            archive.db.execute('UPDATE unknown_bindings SET version=version+1 WHERE id=?', (q['identity'],))
            archive.db.execute('DELETE FROM unknown_evidence WHERE unknown_id=?', (q['identity'],))
        archive._unknown_evidence_cache.pop(q['identity'], None)
        refreshed = _with_constraints(archive, selected, child)
        assert refreshed.binding_premises['application']['version'] == q['version']+1
        assert selected.binding_premises['application']['version'] == q['version']
        assert refreshed.inherited == ()
        assert tuple(e.fact_id for e in selected.inherited) == frozen
        with archive.db:
            archive.db.execute('DELETE FROM unknown_bindings WHERE id=?', (q['identity'],))
        assert _with_constraints(archive, selected, child).inherited == ()
        assert archive.db.execute('PRAGMA foreign_key_check').fetchall() == []
    finally:
        archive.close()


def test_parent_facts_change_prediction_and_shared_gradient_without_becoming_child_facts(tmp_path):
    engine, archive, _ = body(tmp_path)
    try:
        q = origin(engine, archive)
        source = engine._internal_source[None] + .13
        app = next(p for p in proposals(engine, archive, q, source) if p['payload'].get('application'))
        state = app['state']
        full = mechanism(engine.model, state, app['source'], app['action'])['mean']
        empty = mechanism(engine.model, replace(state, inherited=()), app['source'], app['action'])['mean']
        assert not torch.allclose(full, empty)
        g1 = torch.autograd.grad(full.square().sum(), engine.model.encoder.weight, retain_graph=True)[0]
        g0 = torch.autograd.grad(empty.square().sum(), engine.model.encoder.weight)[0]
        assert torch.isfinite(g1).all() and not torch.allclose(g1, g0)
        assert state.constraints == ()
    finally:
        archive.close()


def test_discrete_inverse_binding_uses_one_actual_candidate_not_a_mixture(tmp_path, monkeypatch):
    import scripts.ib_local.shared_unknown_bindings as module
    engine, archive, _ = body(tmp_path)
    try:
        q = origin(engine, archive)
        actual = module.infer_role
        checked = []
        def infer(model, state, **kwargs):
            result = actual(model, state, **kwargs)
            if kwargs['open_role'] in (Port.ACTION, Port.CONDITION):
                opts = kwargs['candidates']
                result['log_weights'] = torch.arange(len(opts), device=opts.device, dtype=opts.dtype).log_softmax(0)
                checked.append((kwargs['open_role'], opts[-1:].clone()))
            return result
        monkeypatch.setattr(module, 'infer_role', infer)
        choices = proposals(engine, archive, q, engine._internal_source[None]+.23)
        inverse = [p for p in choices if p['role'] in (Port.ACTION, Port.CONDITION)]
        assert inverse
        for p, (role, last) in zip(inverse, checked):
            assert p['role'] == role
            torch.testing.assert_close(p['action'] if role == Port.ACTION else p['source'], last)
            assert p['binding_alternative']['index'] == p['binding_alternative']['count']-1
    finally:
        archive.close()


@pytest.mark.parametrize('schema', [4, 5])
def test_application_is_executed_credited_committed_and_exactly_restored(tmp_path, monkeypatch, schema):
    import scripts.ib_local.finite_choice_contract as choice
    from scripts.ib_local.mother_checkpoint import save
    from scripts.ib_local.navigation_checkpoint import restore
    engine, archive, config = body(tmp_path/'live', schema=schema)
    other_archive = None
    try:
        q = origin(engine, archive)
        original_choose = choice.choose
        def choose(prob, *, stage, **kwargs):
            return len(prob)-1 if stage == 'question' else original_choose(prob, stage=stage, **kwargs)
        monkeypatch.setattr(choice, 'choose', choose)
        # The last menu entry is a new binding of the active learned relation.
        engine.autonomous_event_clock += 1
        applied = engine.step(torch.randn(8, 4))
        assert applied['shared_unknown']['application']['origin'] == q['identity']
        assert engine.internal_pending is not None
        assert engine._binding_replay_error < 1e-5
        save(engine, tmp_path/'saved', 2, config)
        with gzip.open(tmp_path/'saved/last.pt.gz', 'rb') as stream:
            stored = torch.load(stream, map_location='cpu', weights_only=False)
        engine.autonomous_event_clock += 1
        expected = engine.step(torch.randn(8, 4))
        assert expected['causal_use']['finite_U'].get('verified'), (expected['causal_use']['finite_U'], expected['shared_unknown']['revision'])
        assert expected['shared_unknown']['application']['origin'] == applied['shared_unknown']['identity']
        committed_child = applied['shared_unknown']['identity']
        assert archive.db.execute('SELECT 1 FROM unknown_evidence WHERE unknown_id=?',
                                  (committed_child,)).fetchone() is not None
        model = copy.deepcopy(engine.model.state_dict())
        optimizer = copy.deepcopy(engine.optimizer.state_dict())
        other, unused, _ = body(tmp_path/'fresh', schema=schema)
        unused.close()
        del other.model._causal_archive
        restore(other, stored)
        other_archive = __import__('scripts.ib_local.causal_archive', fromlist=['attach_archive']).attach_archive(
            other, tmp_path/'restored', manifest=stored['config']['causal_archive'],
            relation_capacity=archive.budgets['relations'])
        configure_shared_unknowns(other)
        # Same runtime alias reconstruction as the production component loader.
        configure(other, 'C2')
        other.autonomous_event_clock += 1
        actual = other.step(torch.randn(8, 4))
        for key in ('choice', 'utterance_hex', 'shared_unknown', 'causal_use', 'metal_g'):
            def diff(a, b, path=''):
                if isinstance(a, dict) and isinstance(b, dict):
                    return [d for k in a.keys() | b.keys() for d in diff(a.get(k), b.get(k), path+'.'+str(k))]
                if a != b:
                    return [(path, a, b)]
                return []
            assert actual[key] == expected[key], diff(actual[key], expected[key], key)
        assert_same_saved_values(model, other.model.state_dict())
        assert_same_saved_values(optimizer, other.optimizer.state_dict())
    finally:
        archive.close()
        if other_archive is not None:
            other_archive.close()


def test_old_schema_keeps_original_menu_and_new_contract_requires_clean_questions(tmp_path):
    engine, archive, _ = body(tmp_path, schema=3)
    try:
        q = origin(engine, archive)
        choices = proposals(engine, archive, q, engine._internal_source[None]+.3)
        assert all(not p['payload'].get('application') for p in choices)
        engine.question_chain_schema = 1
        with pytest.raises(ValueError, match='clean versioned questions'):
            configure_revision_learning(engine, schema=4)
        assert engine.shared_revision_learning_schema == 3
    finally:
        archive.close()


@pytest.mark.parametrize('role,index', [(Port.ACTION, 1), (Port.CONDITION, 2)])
def test_inverse_application_keeps_goal_separate_from_actual_counterexample(tmp_path, monkeypatch, role, index):
    import scripts.ib_local.finite_choice_contract as choice
    engine, archive, _ = body(tmp_path)
    try:
        origin(engine, archive)
        original_choose = choice.choose
        def select_role(prob, *, stage, **kwargs):
            return index if stage == 'question' else original_choose(prob, stage=stage, **kwargs)
        monkeypatch.setattr(choice, 'choose', select_role)
        engine.autonomous_event_clock += 1
        parent_row = engine.step(torch.randn(8, 4))
        parent = _row(archive, parent_row['shared_unknown']['identity'])
        assert Port(parent['payload']['role']) == role
        assert _supports(archive, parent['identity'])
        engine._active_concern = dict(unknown_id=parent['identity'])
        def select_application(prob, *, stage, **kwargs):
            return len(prob)-1 if stage == 'question' else original_choose(prob, stage=stage, **kwargs)
        monkeypatch.setattr(choice, 'choose', select_application)
        engine.autonomous_event_clock += 1
        row = engine.step(torch.randn(8, 4))
        assert row['shared_unknown']['application']['origin'] == parent['identity']
        child = _row(archive, row['shared_unknown']['identity'])
        torch.testing.assert_close(torch.tensor(child['payload']['target']),
                                   torch.tensor(parent['payload']['target']))
        observed = next(e for e in _supports(archive, child['identity']) if e.kind == Port.MOTHER)
        torch.testing.assert_close(observed.outcome.flatten(), engine._mother_boundary_target.flatten())
        assert not torch.allclose(observed.outcome.flatten(),
                                  observed.outcome.new_tensor(child['payload']['target']))
        assert _row(archive, parent['identity']) == parent
        assert row['causal_use']['finite_U']['verified']
        assert row['generative_relation']['binding_replay_error'] < 1e-5
    finally:
        archive.close()
