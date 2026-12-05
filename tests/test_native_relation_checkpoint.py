"""Full native-read pending-credit persistence; numerical interface only."""
import copy
import gzip

import torch
import pytest

from scripts.ib_local.causal_archive import attach_archive
from scripts.ib_local.causal_use_value import configure
from scripts.ib_local.joint_relation_update import configure_joint_relation_update
from scripts.ib_local.mother_checkpoint import save
from scripts.ib_local.navigation_checkpoint import restore
from scripts.ib_local.shared_relation_basis import NativeRelationBasis
from scripts.ib_local.shared_unknown_bindings import configure_shared_unknowns
from test_joint_relation_update import body
from test_joint_world_cycle import assert_same_saved_values


@pytest.mark.parametrize('shared_revision,after_issue', [(0, False), (1, False), (2, False), (2, True), (3, False), (3, True), (4, False), (4, True), (5, False), (5, True), (6, False), (6, True), (7, False), (7, True)])
def test_native_read_full_restore_keeps_pending_fact_next_update_and_credit(tmp_path, monkeypatch, shared_revision, after_issue):
    import test_joint_relation_update as fixtures
    # Construct this numerical body natively: it has no history to calibrate
    # a migration from. Production schema construction is checked separately.
    monkeypatch.setattr(fixtures, 'SharedRelationBasis', NativeRelationBasis)
    engine, archive = body(tmp_path/'live', revision=4)
    restored_archive = None
    try:
        config = dict(joint_relation_update=dict(schema=1, implementation_revision=4),
                      shared_unknowns=dict(schema=1), causal_use_value=dict(schema=1, arm='C2'),
                      identity_preview_revision=1,
                      shared_relation_basis=dict(schema=2, kind='native_diagonal'))
        engine.shared_relation_basis_schema = 2
        configure(engine, 'C2')
        if shared_revision >= 4:
            from scripts.ib_local.question_evidence_chain import configure as configure_chain
            configure_chain(engine, config, schema=2)
        if shared_revision and not after_issue:
            from scripts.ib_local.finite_use_value import configure_revision_learning
            configure_revision_learning(engine, config, schema=shared_revision)
        engine.autonomous_event_clock = 0
        engine.step(torch.randn(8, 4))
        assert engine.internal_pending is not None
        if after_issue:
            from scripts.ib_local.finite_use_value import configure_revision_learning
            issued = engine.internal_pending['causal_program']['state']
            assert issued.shared_transition_revision == 0
            configure_revision_learning(engine, config, schema=shared_revision)
            assert issued.shared_transition_revision == 0
            assert engine.model.causal_relations.shared_transition_revision == 1
        save(engine, tmp_path/'saved', 1, config)
        with gzip.open(tmp_path/'saved/last.pt.gz', 'rb') as stream:
            state = torch.load(stream, map_location='cpu', weights_only=False)
        expected = engine.step(torch.randn(8, 4))
        model_state = copy.deepcopy(engine.model.state_dict())
        optimizer_state = copy.deepcopy(engine.optimizer.state_dict())

        other, unused = body(tmp_path/'fresh', revision=4)
        unused.close()
        del other.model._causal_archive
        if shared_revision >= 4:
            configure_chain(other, schema=2)
        restore(other, state)
        restored_archive = attach_archive(other, tmp_path/'restored',
            manifest=state['config']['causal_archive'], relation_capacity=archive.budgets['relations'])
        configure_shared_unknowns(other)
        configure_joint_relation_update(other, revision=4)
        configure(other, 'C2')
        if after_issue:
            assert other.internal_pending['causal_program']['state'].shared_transition_revision == 0
        if shared_revision:
            assert other.shared_revision_learning_schema == shared_revision
            assert other.model.causal_relations.shared_transition_revision == int(shared_revision >= 2)
        assert other.shared_relation_basis_schema == 2 and other.internal_pending is not None
        actual = other.step(torch.randn(8, 4))
        for key in ('choice', 'utterance_hex', 'causal_use', 'shared_unknown', 'metal_g'):
            assert expected[key] == actual[key], key
        assert_same_saved_values(model_state, other.model.state_dict())
        assert_same_saved_values(optimizer_state, other.optimizer.state_dict())
    finally:
        archive.close()
        if restored_archive is not None:
            restored_archive.close()
