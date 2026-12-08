from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ib_local.causal_contact_life import CausalContactLife, prefix_history, utf8_choices
from scripts.ib_local.event_world_ledger import ActionRecord, EventWorldStore, WorldEvent
from scripts.ib_local.language_action import read_only_live_probs
from scripts.ib_local.retrieved_table_credit import RetrievedCreditTable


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


def test_preview_fast_table_has_the_same_prefix_when_split_and_never_writes():
    table = RetrievedCreditTable(orders=(1, 2, 3), heads=2, slots_log2=5)
    passage = np.frombuffer(b"The book titled Emma. The book titled Persuasion.", np.uint8)
    table.run_credit(passage)
    saved = table.history
    cue, tail = b"\nThe book", b" titled Emma"
    full = read_only_live_probs(table, list(cue + tail), advance_history=False)
    after = prefix_history(saved, cue)
    split = read_only_live_probs(table, list(tail), advance_history=False, history=after)
    assert np.array_equal(split, full[len(cue):])
    assert table.history == saved
    assert table.events == len(passage) - 1


@pytest.mark.parametrize("word", ["é", "妈", "𐐷", "😀", "퟿"])
def test_generation_keeps_utf8_complete_at_the_byte_limit(word):
    raw = word.encode("utf-8")
    assert raw[0] not in utf8_choices(b"", len(raw) - 1)
    for index, byte in enumerate(raw):
        assert byte in utf8_choices(raw[:index], len(raw) - index)
        if index:
            assert 10 not in utf8_choices(raw[:index], len(raw) - index)
    assert 10 in utf8_choices(raw, 1)


@pytest.mark.parametrize("end", ["done", "interrupted", "transport_error"])
def test_open_receipt_settles_only_after_finalization_and_stays_used_after_restore(end):
    world = EventWorldStore()
    action = ActionRecord("act", "key", "mengli", "dec", (), None, 0, "speak",
                          ("mother",), "directed_private", b"Again?", "", 1, 0.,
                          contact_preview={"source": "mother"})
    world.record_action(action)
    world.commit_event(WorldEvent("event", "mother", ("mengli",), "directed_private",
                                  payload_bytes=b"Yes.", envelope_prefix="[OBS]",
                                  reply_to_action_ids=("act",), metadata={"speech_end": "speaking"}))
    seen, settled = [], []

    def observe(raw, *, comparison=None):
        seen.append(raw)
        return None, {}

    medium = SimpleNamespace(state=torch.zeros(1), encoder=SimpleNamespace(out_features=1),
                             observe=observe)
    life = CausalContactLife(medium, world)

    def settle(act, raw, **options):
        settled.append((act.action_id, raw))
        return {"settled": True}

    life._settle = settle
    assert life.consume("event") is None
    assert seen == [b"Yes."]
    assert settled == []
    world.append_speech("event", b"", end=end)
    result = life.consume("event")
    assert bool(result) == (end == "done")
    restored = EventWorldStore()
    restored.load_state_dict(json.loads(json.dumps(world.state_dict())))
    life.world = restored
    assert life.consume("event") is None
    assert seen == [b"Yes."]
    assert settled == ([("act", b"Yes.")] if end == "done" else [])
