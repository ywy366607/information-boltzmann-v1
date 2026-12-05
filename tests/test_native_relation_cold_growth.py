"""An enlarged support budget must retain old on-disk relation meanings."""
import json

import pytest
import torch

from scripts.ib_local.causal_archive import attach_archive
from scripts.ib_local.navigation_generative_cycle import configure_generative_cycle
from scripts.ib_local.relation_read_adoption import adopt
from test_native_relation_read import ready


def test_expanded_native_relation_warms_old_cold_program_and_rejects_oversized_payload(tmp_path):
    engine = ready()
    configure_generative_cycle(engine)
    model = engine.model
    model.memory.clock.fill_(7)
    archive = attach_archive(engine, tmp_path, relation_capacity=32)
    try:
        bank = model.causal_relations
        state = bank.bind(model, model.memory.source[:1])
        archive.sync()
        payload = json.loads(archive.db.execute(
            'SELECT payload FROM relation_program WHERE relation_id=?', (state.identity,)).fetchone()[0])
        adopt(engine, {}, dict(schema=2, kind='native_diagonal', evidence_budget=6, relation_capacity=11))
        bank.identity.zero_()
        bank.valid.zero_()
        assert archive.warm_relation(state.identity)
        index = int(torch.nonzero(bank.identity == state.identity)[0])
        assert bank.program_scores.shape[1] == 6
        torch.testing.assert_close(bank.program_scores[index, :4],
                                   bank.program_scores.new_tensor(payload['program_scores']))
        assert not bank.program_score_valid[index, 4:].any()
        assert not bank.scope_valid[index, 4:].any()
        old_scopes = bank.scope_axes.new_tensor(payload['scope_axes'])
        torch.testing.assert_close(bank.scope_axes[index, :4], old_scopes)
        archive.sync()
        expanded = json.loads(archive.db.execute(
            'SELECT payload FROM relation_program WHERE relation_id=?', (state.identity,)).fetchone()[0])
        assert len(expanded['program_scores']) == 6

        # Invalid metadata is checked before touching any physical workset row.
        malformed = dict(payload, program_scores=[[0., 0.]]*7)
        with archive.db:
            archive.db.execute('UPDATE relation_program SET payload=? WHERE relation_id=?',
                               (json.dumps(malformed), state.identity))
        before = {k:v.clone() for k,v in model.memory.named_buffers()}
        with pytest.raises(ValueError, match='declared live shape'):
            archive.warm_relation(state.identity)
        for k,v in model.memory.named_buffers():
            assert torch.equal(v, before[k]), k
    finally:
        archive.close()
