from dataclasses import replace
import json

import pytest

from scripts.ib_local.event_world_ledger import ActionRecord, EventWorldStore


def test_issue_time_forecast_stays_with_executed_destination_through_restore():
    anchor = dict(source="mother", issued_at=11, log_profiles=[[-1., -2.], [-2., -1.]])
    delivered = ActionRecord("act", "key", "mengli", "dec", (), None, 0, "speak",
                             ("mother",), "directed_private", b"Again?", "", 1, 0.,
                             contact_preview=anchor)
    world = EventWorldStore()
    assert not world.record_action(delivered)[1]
    restored = EventWorldStore()
    restored.load_state_dict(json.loads(json.dumps(world.state_dict())))
    assert restored.record_action(delivered)[1]
    with pytest.raises(ValueError, match="different action"):
        restored.record_action(replace(delivered, contact_preview={**anchor, "issued_at": 12}))
    with pytest.raises(ValueError, match="different action"):
        restored.record_action(replace(delivered, intended_recipients=("book",)))
