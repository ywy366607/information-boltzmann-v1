"""Regression tests for the causal body transition, including native writes."""

import json
from pathlib import Path

import pytest
import torch

from scripts.ib_local.open_causal_body.body import (
    Body,
    Compile,
    Compose,
    Contact,
    InvalidTransition,
    Observation,
    Proposal,
    Recall,
    ReplaceGenerator,
    ReplyPart,
    Withdraw,
)
from scripts.ib_local.open_causal_body.generator import CALL, END, REPLY, Generator, frame


@pytest.fixture(autouse=True)
def single_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_action_payload_recipient_and_evidence_identity_are_indivisible(tmp_path: Path):
    with Body(tmp_path / "body.sqlite", ports=("mother", "book")) as body:
        proposal = Proposal(body.root, "mother", b"What was on that page?")
        transport = Contact("delivery:1", (proposal,), "outbox-witness")
        snapshot = body.integrity()
        body.preview(proposal)
        assert body.integrity() == snapshot
        action, = body.apply(transport)
        assert body.apply(transport)[0].duplicate
        current = body.integrity()
        with pytest.raises(InvalidTransition):
            body.apply(Contact("delivery:1", (Proposal(proposal.basis, "book", proposal.payload),), "outbox-witness"))
        with pytest.raises(InvalidTransition):
            body.apply(ReplyPart("observed:1", "delivery:1", "book", b"A blue butterfly."))
        assert body.integrity() == current
        reply = ReplyPart("observed:1", "delivery:1", "mother", b"A blue butterfly.")
        result, = body.apply(reply)
        assert ("call", action.edge) in body.parents(result.completed)
        assert body.materialize(result.completed) == reply.payload
        assert body.apply(reply)[0].duplicate
        with pytest.raises(InvalidTransition):
            body.apply(Observation("observed:1", "mother", reply.payload))
        with pytest.raises(InvalidTransition):
            body.apply(ReplyPart("observed:2", "delivery:1", "mother", b"A second reply."))


def test_mixed_batch_atomicity_and_partial_receipt_survives_rewrite(tmp_path: Path):
    dest = tmp_path / "body.sqlite"
    with Body(dest, ports=("mother", "book"), reserve=5) as body:
        basis = body.root
        a, = body.apply(Contact("delivery:1", (
            Proposal(basis, "mother", b"Read this with me?"),
            Proposal(basis, "book", b"Where is the previous page?"),
        ), "transport-manifest"))
        content = "Une fenêtre ouverte.".encode()
        split = content.index(b"\xc3") + 1
        late = ReplyPart("fragment:1", "delivery:1", "mother", content[split:], 1, 2)
        early = ReplyPart("fragment:0", "delivery:1", "mother", content[:split], 0, 2)
        old = body.integrity()
        with pytest.raises(InvalidTransition):
            body.apply(late, ReplyPart("fragment:bad", "delivery:1", "mother", b"x", 2, 2))
        assert body.integrity() == old
        a_fragment, passive, b = body.apply(
            late,
            Observation("text:1", "book", b"The window was open."),
            ReplyPart("book:1", "delivery:1", "book", b"See chapter two."),
        )
        assert a_fragment.completed is None
        assert body.terminal("delivery:1", "mother") is None
        assert body.materialize(b.completed) == b"See chapter two."
        original = body.generator()
        reorder = tuple(reversed(range(original.width)))
        body.apply(ReplaceGenerator(body.root, reorder, True))
        changed = body.generator()
        torch.testing.assert_close(changed.logits(), original.logits(), rtol=0, atol=2e-7)
        assert changed.reserve == 0
    with Body(dest) as body:
        before = body.generator()
        settled, = body.apply(early)
        assert body.materialize(settled.completed) == content
        assert ("call", a.edge) in body.parents(settled.completed)
        assert ("cause", settled.completed) in body.parents(body.root)
        assert not torch.equal(before.recur, body.generator().recur)
        one, two = body.apply(Compose((passive.edge, settled.completed)), Compose((passive.edge, b.completed)))
        nested, = body.apply(Compose((one.edge, two.edge)))
        assert body.materialize(nested.edge) == b"The window was open." + content + b"The window was open.See chapter two."
        compiled, = body.apply(Compile(nested.edge, byte_budget=200))
        assert body.parents(compiled.edge) == (("realizes", nested.edge),)
        assert body.materialize(compiled.edge) == body.materialize(nested.edge)
        assert body.apply(Compile(nested.edge, byte_budget=200))[0].duplicate
        before = body.integrity()
        with pytest.raises(InvalidTransition):
            body.apply(Recall(compiled.edge, byte_budget=1))
        assert body.integrity() == before
        activated, = body.apply(Recall(compiled.edge, byte_budget=200))
        assert body.parents(activated.edge) == (("source", compiled.edge),)
        assert body.integrity()["nodes"]["observe"] == 1
        assert body.integrity()["foreign_key_violations"] == 0


def test_withdrawal_leaves_a_terminal_edge_instead_of_erasing_the_call(tmp_path: Path):
    path = tmp_path / "body.sqlite"
    with Body(path, ports=("book",)) as body:
        dispatch, = body.apply(Contact("page-request", (Proposal(body.root, "book", b"More?"),), "archived"))
        closed, = body.apply(Withdraw("page-request", "book", "edition withdrawn"))
    with Body(path) as body:
        assert body.terminal("page-request", "book") == closed.completed
        assert body.parents(closed.edge) == (("call", dispatch.edge),)
        prior = body.generator()
        arrival = ReplyPart("late", "page-request", "book", b"Page")
        late, = body.apply(arrival)
        assert body.terminal("page-request", "book") == closed.completed
        assert ("after", closed.edge) in body.parents(late.completed)
        assert body.materialize(late.completed) == b"Page"
        assert torch.equal(prior.recur, body.generator().recur)
        assert body.apply(arrival)[0].duplicate
        with pytest.raises(InvalidTransition):
            body.apply(Compose((dispatch.edge,)))
        assert body.integrity()["nodes"]["dispatch"] == 1


def test_chunked_reverse_pulls_back_to_the_earliest_condition():
    prefix = frame(CALL, "mother", b"Is that where the window was?")
    prefix += [REPLY, *b"mother", 0]
    target = [*b"Yes, it was open.", END]
    body = Generator.born(6, 2, 2)
    # Slower forgetting keeps the very early byte's derivative measurable.
    body.recur.fill_diagonal_(0.95)
    cut = body.learn(prefix, target, chunk=7, rate=0.08)
    joint = body.learn(prefix, target, chunk=1024, rate=0.08)
    assert (cut.embed[CALL] - body.embed[CALL]).abs().max() > 0
    for name in ("embed", "recur", "readout", "bias", "activity"):
        torch.testing.assert_close(getattr(cut, name), getattr(joint, name), atol=2e-7, rtol=0)


def test_generator_replacement_transports_learning_and_reduces_live_state():
    body = Generator.born(8, 3, 41)
    before = body.read(list(b"She asked about a tree."))
    order = (3, 2, 1, 0, 7, 6, 5, 4)
    transported = before.reorder(order).prune_isolated()
    bytes_ = frame(REPLY, "mother", b"There are five leaves.")
    kwargs = dict(chunk=7, rate=0.07)
    a = before.assimilate(bytes_, **kwargs).reorder(order).prune_isolated()
    b = transported.assimilate(bytes_, **kwargs)
    assert b.activity.numel() == 8 and before.activity.numel() == 11
    for name in ("embed", "recur", "readout", "bias", "activity"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=2e-7, rtol=0)


def test_prepared_action_cannot_be_rebound_to_another_actor(tmp_path: Path):
    from dataclasses import replace

    with Body(tmp_path / "body.sqlite", ports=("mother", "book")) as body:
        for ix, payload in enumerate((b"It is on the table.", b"It is near the book.")):
            body.apply(Contact(str(ix), (Proposal(body.root, "mother", b"Where is it?"),), str(ix)))
            body.apply(ReplyPart(str(ix), str(ix), "mother", payload))
        native = body.process().open("mother", b"Where should I put it?", body.root)
        assert native.scope.editors[0].prefix == b"It "
        assert native.scope.editors[0].counterexample is None
        impossible = replace(native, recipient="book")
        frozen = body.integrity()
        with pytest.raises(InvalidTransition, match="prepared continuation"):
            body.apply(Contact("new", (impossible,), "attestation"))
        assert body.integrity() == frozen
        body.apply(Contact("new", (native,), "attestation"))
        with pytest.raises(InvalidTransition, match="not a destination"):
            body.apply(ReplyPart("unrelated", "new", "book", b"A calculator result."))


def test_open_request_keeps_its_revision_law_across_learning_and_lowering(tmp_path: Path):
    from unittest.mock import patch

    from scripts.ib_local.open_causal_body.body import LowerProcess
    from scripts.ib_local.open_causal_body.process import Closure

    path = tmp_path / "body.sqlite"
    with Body(path, ports=("mother",)) as body:
        body.apply(Contact("earlier", (Proposal(body.root, "mother", b"Where does it go?"),), "earlier"))
        for ix, payload in enumerate((b"It is on the table.", b"It is near the book.")):
            key = f"later:{ix}"
            body.apply(Contact(key, (Proposal(body.root, "mother", b"Where is it?"),), key))
            body.apply(ReplyPart(key, key, "mother", payload))
        assert body.process().scope("mother").editors[0].counterexample is None
        body.apply(LowerProcess(body.root))
    with patch.object(Closure, "bind_editors", side_effect=AssertionError("retired")), Body(path) as body:
        payload = b"It is here."
        returned, = body.apply(ReplyPart("old-reply", "earlier", "mother", payload))
        accepted = json.loads(body._entry(returned.completed)["info"])
        assert accepted["executor"] == "indexed"
        assert accepted["used_editor"] is None  # Rule did not exist when this action was issued.
        assert accepted["write_target_bytes"] == len(payload)
        assert body.process().scope("mother").editors[0].counterexample is None
