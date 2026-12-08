from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ib_local.causal_contact_life import (
    CausalContactLife, matched_receipt_loss, receipt_log_scores, utf8_choices,
)
from scripts.ib_local.causal_medium import CausalMedium
from scripts.ib_local.contact_episode_archive import ContactEpisode, ContactEpisodeArchive
from scripts.ib_local.event_world_ledger import ActionRecord, EventWorldStore, WorldEvent
from scripts.ib_local.language_action import prefix_history, read_only_live_probs
from scripts.ib_local.retrieved_table_credit import RetrievedCreditTable
from scripts.run_native_successor_study import reader_passages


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


def test_future_horizons_share_native_gradient_without_writing_observations():
    config = {
        "native_body": {
            "backbone": dict(vocab_size=256, d=16, layers=2, heads=2,
                             recurrence="feedback_delta", mlp_hidden=32, conv_kernel=4),
            "byte_table_layer": 0,
            "latent_dim": 8,
        },
        "past_present_coevolution": {},
    }
    medium = CausalMedium(config, slots=2, rank=2).eval()
    medium.table = RetrievedCreditTable(orders=(1, 2), heads=1, slots_log2=4)
    observed = np.frombuffer(b"The book titled Emma.", np.uint8)
    medium.table.run_credit(observed)
    history, count = medium.table.history, medium.table.events
    state = medium.body.initial_state(1)
    copy = state.clone()
    predictions = medium.future_span(b"The book", (32, 512), state=state, history=history)
    assert predictions.shape == (2, 8)
    assert not torch.allclose(predictions[0], predictions[1])
    predictions.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in medium.body.base.layers[0].parameters())
    assert torch.equal(state, copy)
    assert (medium.table.history, medium.table.events) == (history, count)


def test_successor_study_reads_lesson_not_gutenberg_paratext(tmp_path):
    path = tmp_path / "reader.txt"
    path.write_bytes(b"*** START OF THIS PROJECT GUTENBERG EBOOK ***\r\n"
                     + b"Preface " * 200 + b"\r\nLesson 1\r\n" + b"Actual lesson. " * 110
                     + b"\r\n*** END OF THIS PROJECT GUTENBERG EBOOK ***\r\n"
                     + b"License " * 200)
    rows = reader_passages(path, 2)
    assert rows[0][0].startswith(b"Lesson 1")
    assert all(b"Preface" not in span and b"License" not in span
               for context, targets in rows for span in (context, *targets))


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


def test_contact_archive_reopens_bound_evidence_and_never_reuses_an_address(tmp_path):
    path = tmp_path / "contact.sqlite"
    archive = ContactEpisodeArchive(path, "source", capacity=1)
    first = ContactEpisode("act", "event-1", "mother", b"The book fell.", b"Again?", b"It fell.")
    address = archive.remember(first, now=0)
    reopened = ContactEpisodeArchive(path, "source", capacity=1)
    assert reopened.get(address) == first
    assert reopened.remember(first, now=1) == address
    with pytest.raises(ValueError, match="payload changed"):
        reopened.remember(replace(first, receipt=b"It stayed."), now=2)
    with pytest.raises(ValueError, match="different source body"):
        ContactEpisodeArchive(path, "other", capacity=1)
    reopened.pin([address], read_until=4)
    other = replace(first, event_id="event-2", receipt=b"It stayed. " * 80)
    assert reopened.remember(other, now=3) is None
    new_address = reopened.remember(other, now=4)
    assert new_address > address
    assert reopened.get(address) is None
    assert reopened.recent(4) == (new_address,)
    assert reopened.get(new_address).receipt == other.receipt


@pytest.mark.parametrize("end", ["done", "speaking", "transport_error"])
def test_only_complete_external_receipts_enter_reusable_archive(tmp_path, end):
    archive = ContactEpisodeArchive(tmp_path / "contact.sqlite", "source")
    seen = []

    def observe(raw, *, comparison=None):
        seen.append(raw)
        return None, {}

    medium = SimpleNamespace(state=torch.zeros(1), encoder=SimpleNamespace(out_features=1),
                             observe=observe, contacts=archive, table=SimpleNamespace(events=1))
    world = EventWorldStore()
    action = ActionRecord("act", "key", "mengli", "dec", (), None, 0, "speak",
                          ("mother",), "directed_private", b"Again?", "", 1, 0.,
                          contact_preview={"source": "mother", "episode_context_hex": b"It fell.".hex()})
    world.record_action(action)
    world.commit_event(WorldEvent("event", "mother", ("mengli",), "directed_private",
                                  payload_bytes=b"Yes.", reply_to_action_ids=("act",),
                                  metadata={"speech_end": end}))
    life = CausalContactLife(medium, world)
    immediate = []

    def settle(*args, **options):
        immediate.append(options["learn"])
        return {}

    life._settle = settle
    result = life.consume("event", defer_revision=True)
    assert seen == [b"Yes."]
    if end == "done":
        assert archive.get(result["archived_episode"]).receipt == b"Yes."
        assert immediate == [False]
        assert life.consume("event") is None
        assert len(archive.recent(4)) == 1
    else:
        assert result is None
        assert not immediate
        assert not archive.recent(4)


def test_receipt_score_marginalizes_modes_before_scoring_and_compares_real_outcomes():
    modes = torch.tensor([[[.9, .1], [.1, .9]], [[.2, .8], [.2, .8]]], dtype=torch.float64)
    prior = torch.tensor([.5, .5], dtype=torch.float64).log()
    outcomes = torch.eye(2, dtype=torch.float64)
    scores = receipt_log_scores(modes.log(), prior, outcomes)
    torch.testing.assert_close(scores.exp(), torch.tensor([[.5, .5], [.2, .8]], dtype=torch.float64))
    assert matched_receipt_loss(scores) < matched_receipt_loss(scores.flip(-1))


def test_matched_learning_requires_both_real_replies_and_a_shared_issue_anchor():
    medium = SimpleNamespace(state=torch.zeros(1), encoder=SimpleNamespace(out_features=1),
                             reactivate=lambda identities: False)
    world = EventWorldStore()
    life = CausalContactLife(medium, world)
    life._reply_code = lambda raw, codes, centers: torch.tensor([.8, .2]) if raw == b"Seen." else torch.tensor([.2, .8])
    preview = dict(source="book", centers=[[0.]], codes=[[0.]], identities=[7],
                   matched_context="snapshot", log_prior=[0.], lexical_history=0, issued_at=7,
                   log_profiles=[[-0.1, -2.35]])
    for index, (port, raw) in enumerate((("book", b"Seen."), ("mother", b"I know."))):
        identity = f"act-{index}"
        world.record_action(ActionRecord(identity, identity, "mengli", identity, (), None, 0, "speak",
                            (port,), "directed_private", b"What?", "", 1, 0.,
                            contact_preview={**preview, "source": port}))
        world.commit_event(WorldEvent(f"reply-{index}", port, ("mengli",), "directed_private",
                                      payload_bytes=raw, reply_to_action_ids=(identity,)))
    actions, receipts = ("act-0", "act-1"), ("reply-0", "reply-1")
    world.consume_span("mengli", "reply-0", 64)
    with pytest.raises(ValueError, match="unconsumed_reply_payload"):
        life.revise_matched_receipts(actions, receipts)
    world.consume_span("mengli", "reply-1", 64)
    report = life.revise_matched_receipts(actions, receipts)
    assert report["anchor_expired"]
    assert report["issued"]["margin"] == pytest.approx(0.)
    world.actions["act-1"].contact_preview["matched_context"] = "other"
    with pytest.raises(ValueError, match="shared|share"):
        life.revise_matched_receipts(actions, receipts)
