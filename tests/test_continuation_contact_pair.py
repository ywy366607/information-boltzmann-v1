from dataclasses import asdict
import copy
from pathlib import Path

from scripts.ib_local.event_world_ledger import EventReference
from scripts.run_continuation_contact_pair import plain_reference, score_cases


def test_literal_control_changes_only_the_request_part():
    ref=EventReference('event:2',0,5,b'Yes.\n'.hex(),'action:1',b'What changes?'.hex())
    actual=asdict(plain_reference(ref))
    expected=asdict(ref);expected.update(request_action_id=None,request_hex='')
    assert actual==expected
    assert plain_reference(ref).content_bytes()==b'Yes.\n'


def test_sealed_consequence_read_does_not_train_or_move_body_state(tmp_path):
    import torch
    from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body
    from test_joint_world_cycle import assert_same_saved_values
    body,archive=_v20_body(tmp_path)
    try:
        before=copy.deepcopy(body.model.state_dict());recurrent=body.recurrent.clone();history=body.table.history
        state=copy.deepcopy(body.rng.bit_generator.state)
        spec=dict(cases=[dict(line=1,context='A reader asks: ',reply='Could you explain that passage?',foil='The other person walks away.')])
        report=score_cases(body,spec)
        assert len(report['rows'])==1 and report['seconds']>=0
        assert_same_saved_values(before,body.model.state_dict())
        assert torch.equal(recurrent,body.recurrent) and history==body.table.history
        assert body.rng.bit_generator.state==state
    finally:archive.close()
