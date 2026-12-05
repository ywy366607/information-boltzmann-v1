"""Real-evidence numerical contracts for learned-law/known-goal composition."""
import copy
import gzip
from dataclasses import replace

import pytest
import torch

from test_open_relation_applications import body, origin
from scripts.ib_local.shared_unknown_bindings import (
    _row, _supports, _with_constraints, _goal_composition_proposals, candidates, select,
)
from scripts.ib_local.causal_relation_program import Port, is_response_port


def witnessed_pair(path, monkeypatch, schema=6):
    import scripts.ib_local.finite_choice_contract as choice
    native = choice.choose
    monkeypatch.setattr(choice, 'choose', lambda p, *, stage, **kw:
                        0 if stage == 'question' else native(p, stage=stage, **kw))
    engine, archive, config = body(path, schema=schema)
    a = origin(engine, archive)
    engine.autonomous_event_clock += 1
    row = engine.step(torch.randn(8, 4))
    b = _row(archive, row['shared_unknown']['identity'])
    assert a['identity'] != b['identity']
    goal = next(e for e in _supports(archive, b['identity']) if is_response_port(e.kind))
    state = _with_constraints(archive, engine._program_question_state, b)
    engine._program_question_state = state
    engine._active_concern = dict(unknown_id=a['identity'])
    source = engine._read_source().reshape(1, -1)
    return engine, archive, config, a, b, goal, state, source


def test_forward_law_and_different_witnessed_goal_form_concrete_inverse_without_writes(tmp_path, monkeypatch):
    engine, archive, _, a, b, goal, state, source = witnessed_pair(tmp_path, monkeypatch)
    try:
        assert a['payload']['role'] == Port.MOTHER.value
        before = archive.db.total_changes
        model_before = copy.deepcopy(engine.model.state_dict())
        monkeypatch.setattr(engine.model, 'predict_observed', lambda *a, **k: pytest.fail('extra GDN execution'))
        with torch.no_grad():
            menu = candidates(engine, state, source, source, goal.outcome, goal.fact_id, retained_packet=None)
        composed = [p for p in menu if p['payload'].get('application', {}).get('goal') == goal.fact_id]
        assert len(composed) == 1
        call = composed[0]
        assert call['role'] == Port.ACTION
        assert call['payload']['application']['origin'] == a['identity']
        assert call['payload']['anchor'] == goal.fact_id
        torch.testing.assert_close(call['target'], engine.model.encoder(goal.outcome))
        assert call['state'].constraints == ()
        parent_ids = {e.fact_id for e in _supports(archive, a['identity'])}
        assert {e.fact_id for e in call['state'].inherited} == parent_ids
        assert goal.fact_id not in parent_ids
        possibilities = torch.cat([source, *[source+e.action-e.source for e in call['state'].inherited]])
        assert any(torch.equal(call['action'], p[None]) for p in possibilities)
        assert archive.db.total_changes == before
        from test_joint_world_cycle import assert_same_saved_values
        assert_same_saved_values(model_before, engine.model.state_dict())
        # Goal B is an operand. Issuing a call creates NO evidence that B happened again.
        issued = select(engine, call, state)
        assert _supports(archive, issued.binding.identity) == ()
        saved = _row(archive, issued.binding.identity)
        assert saved['payload']['application']['goal'] == goal.fact_id
        assert goal.fact_id not in {e.fact_id for e in issued.inherited}
    finally:
        archive.close()


def test_unobserved_tampered_own_or_other_receiver_goal_cannot_create_composition(tmp_path, monkeypatch):
    engine, archive, _, a, b, goal, state, source = witnessed_pair(tmp_path, monkeypatch)
    try:
        item = dict(question=a, signature='recalled', recalled=True)
        before = archive.db.total_changes
        assert not _goal_composition_proposals(engine, [item], source, goal.outcome, 'unobserved')
        assert not _goal_composition_proposals(engine, [item], source, goal.outcome+1, goal.fact_id)
        own = next(e for e in _supports(archive, a['identity']) if is_response_port(e.kind))
        assert not _goal_composition_proposals(engine, [item], source, own.outcome, own.fact_id)
        engine._current_target_participant = 'another-person'
        assert not _goal_composition_proposals(engine, [item], source, goal.outcome, goal.fact_id)
        assert archive.db.total_changes == before
    finally:
        archive.close()


def test_schema5_menu_preserved_and_schema6_only_adds_goal_binding(tmp_path, monkeypatch):
    from scripts.ib_local.finite_use_value import configure_revision_learning
    engine, archive, config, a, b, goal, state, source = witnessed_pair(tmp_path, monkeypatch)
    try:
        with torch.no_grad():
            configure_revision_learning(engine, schema=5)
            old = candidates(engine, state, source, source, goal.outcome, goal.fact_id, retained_packet=None)
            configure_revision_learning(engine, config, schema=6)
            new = candidates(engine, state, source, source, goal.outcome, goal.fact_id, retained_packet=None)
        assert [p['signature'] for p in new[:len(old)]] == [p['signature'] for p in old]
        assert len(new) == len(old)+1 and config['shared_revision_learning']['composition']
        assert len({p['signature'] for p in new}) == len(new)
        assert new[-1]['binding_alternative']['count'] <= engine.binding_proposal_budget
    finally:
        archive.close()


@pytest.mark.parametrize('schema', [6, 7])
def test_composed_goal_remains_distinct_from_actual_outcome_and_survives_full_restore(tmp_path, monkeypatch, schema):
    import scripts.ib_local.finite_choice_contract as choice
    import scripts.ib_local.shared_unknown_bindings as module
    from scripts.ib_local.mother_checkpoint import save
    from scripts.ib_local.navigation_checkpoint import restore
    from scripts.ib_local.causal_archive import attach_archive
    from scripts.ib_local.joint_relation_update import configure_joint_relation_update
    from scripts.ib_local.causal_use_value import configure
    from test_joint_world_cycle import assert_same_saved_values
    engine, archive, config, a, b, goal, state, source = witnessed_pair(tmp_path/'live', monkeypatch, schema=schema)
    other_archive = None
    try:
        original_candidates = module.candidates
        def known_goal(e, st, s, initial, target, anchor, **kw):
            return original_candidates(e, st, s, initial, goal.outcome, goal.fact_id, **kw)
        monkeypatch.setattr(module, 'candidates', known_goal)
        original_choice = choice.choose
        monkeypatch.setattr(choice, 'choose', lambda p, *, stage, **kw:
                            len(p)-1 if stage == 'question' else original_choice(p, stage=stage, **kw))
        engine.autonomous_event_clock += 1
        row = engine.step(torch.randn(8, 4))
        uid = row['shared_unknown']['identity']
        assert row['shared_unknown']['application']['goal'] == goal.fact_id
        assert row['causal_use']['finite_U']['verified']
        observed = _supports(archive, uid)
        assert observed and goal.fact_id not in {e.fact_id for e in observed}
        assert {e.fact_id for e in observed}.isdisjoint({e.fact_id for e in _supports(archive, a['identity'])})
        torch.testing.assert_close(engine.model.memory.source.new_tensor(_row(archive, uid)['payload']['target']).reshape_as(goal.outcome), goal.outcome)
        save(engine, tmp_path/'saved', 3, config)
        with gzip.open(tmp_path/'saved/last.pt.gz', 'rb') as f:
            stored = torch.load(f, map_location='cpu', weights_only=False)
        expected = engine.step(torch.randn(8, 4))
        model_state = copy.deepcopy(engine.model.state_dict())
        optimizer_state = copy.deepcopy(engine.optimizer.state_dict())
        other, unused, _ = body(tmp_path/'fresh', schema=schema)
        unused.close(); del other.model._causal_archive
        restore(other, stored)
        other_archive = attach_archive(other, tmp_path/'restored', manifest=stored['config']['causal_archive'], relation_capacity=archive.budgets['relations'])
        module.configure_shared_unknowns(other)
        configure_joint_relation_update(other, revision=4)
        configure(other, 'C2')
        assert _row(other_archive, uid)['payload']['application']['goal'] == goal.fact_id
        # Redirect the wrapper's operand to this branch's own restored real snapshot.
        actual = other.step(torch.randn(8, 4))
        for key in ('choice', 'utterance_hex', 'causal_use', 'shared_unknown', 'metal_g'):
            assert expected[key] == actual[key], key
        assert_same_saved_values(model_state, other.model.state_dict())
        assert_same_saved_values(optimizer_state, other.optimizer.state_dict())
    finally:
        archive.close()
        if other_archive is not None: other_archive.close()
