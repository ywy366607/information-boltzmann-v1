from contextlib import closing

import pytest
import torch

from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.contact_policy import Concern, information, tilted, valid_bytes
from scripts.ib_local.single_gdn import SingleGDN, reply_prefix
from scripts.ib_local.single_gdn_history import History
from scripts.run_single_gdn_life import legacy_expression


def make_life(history):
    torch.manual_seed(42)
    model = GatedDeltaNetLM(vocab_size=256, d=16, layers=2, heads=2,
                           recurrence="decay_then_delta", mlp_hidden=32, conv_kernel=4)
    return SingleGDN(model, history, chunk=7, lr=1e-3, source={})


def test_rematerialized_gradient_across_chunks_matches_monolithic(tmp_path):
    with closing(History(tmp_path / "history.sqlite")) as history:
        life = make_life(history)
        prefix, target = b"A past expression.", b"A real response."
        params = tuple(life.model.parameters())
        blocked = life.loss(prefix, target)
        grad_blocked = torch.autograd.grad(blocked, params)
        life.chunk = len(prefix + target)
        full = life.loss(prefix, target, rematerialize=False)
        grad_full = torch.autograd.grad(full, params)
        torch.testing.assert_close(blocked, full)
        for actual, expected in zip(grad_blocked, grad_full):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)
        life.chunk = 7
        entering_state = life.model.initial_state(1).requires_grad_()
        delayed_loss = life.loss(prefix, target, state=entering_state)
        assert torch.autograd.grad(delayed_loss, entering_state)[0].abs().sum() > 0


def test_preview_and_late_receipt_share_one_body(tmp_path):
    snapshot = tmp_path / "body.pt"
    with closing(History(tmp_path / "history.sqlite")) as history:
        life = make_life(history)
        original = life.state.clone()
        generated, first = life.preview("A shared story", "mother", "Which word?", steps=16, seed=7)
        assert len(generated) == 16 and first.shape == (256,)
        assert torch.equal(original, life.state)
        assert history.tail == 0
        sent = history.append("send:1", "sent", "mother", "Which word?", context="A shared story")
        life.learn(sent)
        life.save(snapshot)
        restored = SingleGDN.restore(snapshot, history, device="cpu", chunk=life.chunk)
        assert torch.equal(life.state, restored.state)
        unrelated = history.append("book:1", "observe", "book", "An independent sentence.")
        restored.learn(unrelated)
        params = [layer.norm.weight.clone() for layer in restored.model.layers]
        receipt = history.append("reply:1", "reply", "mother", "A butterfly.", action=sent.identity)
        restored.learn(receipt)
        assert restored.updates == 2
        assert all(not torch.equal(old, layer.norm.weight)
                   for old, layer in zip(params, restored.model.layers))
        assert history.append("reply:1", "reply", "mother", "A butterfly.", action=sent.identity) == receipt
        assert list(history.since(restored.cursor)) == []
        with pytest.raises(ValueError, match="recipient"):
            history.append("wrong:1", "reply", "book", "A butterfly.", action=sent.identity)
        with pytest.raises(ValueError, match="different fact"):
            history.append("reply:1", "reply", "mother", "A mountain.", action=sent.identity)
        with closing(History(tmp_path / "other.sqlite")) as another:
            with pytest.raises(ValueError, match="same life"):
                SingleGDN.restore(snapshot, another, device="cpu", chunk=life.chunk)


def test_legacy_envelope_does_not_become_the_childs_expression():
    wire = "[视界] service detail\n[指向] remembered words\n[梦漓] What?\n[语言] service instructions"
    assert legacy_expression(wire) == "Reference: remembered words\nSaid: What?"
    assert legacy_expression("What?") == "What?"


def test_prefix_tilt_has_local_and_competing_effects():
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    utility = torch.tensor([0.5, 0.5, -0.5, 0.0], dtype=torch.float64)
    probabilities = tilted(weights.log(), utility).exp()
    branches = torch.stack((weights[:2].sum(), weights[2:].sum()))
    mass = (weights * utility.exp()).reshape(2, 2).sum(-1)
    p_first = tilted(branches.log(), (mass / branches).log()).exp()
    p_second = tilted(weights[:2].log(), utility[:2]).exp()
    torch.testing.assert_close(p_first[0] * p_second, probabilities[:2])
    assert probabilities[:2].sum() > branches[0]
    assert probabilities[2:].sum() < branches[1]
    torch.testing.assert_close(information(torch.eye(2)), torch.tensor(2.).log())


def test_native_generated_contact_and_delayed_receipt(tmp_path):
    path = tmp_path / "history.sqlite"
    snapshot = tmp_path / "body.pt"
    concern = Concern(("The story has ended.", "The story is still going."), (b"Yes", b"No"))
    with closing(History(path)) as history:
        life = make_life(history)
        carry = life.state.clone()
        proposal = life.propose("We are reading together.", ("mother",), concern, max_bytes=4,
                                samples=2, branches=2, temperature=0.1, seed=7,
                                wait_prior=1e-6, trace=True)
        assert proposal["endpoint"] == "mother" and proposal["content"]
        assert proposal["evaluated_contacts"] >= 2 and proposal["byte_decisions"]
        assert torch.equal(carry, life.state) and history.tail == 0
        assert len(proposal["content"].encode("utf-8")) <= 4
        assert 0x80 not in valid_bytes(b"\xe0", 2)
        assert 0xA0 not in valid_bytes(b"\xed", 2)
        history.offer("contact", "mother", proposal["content"], "A real context")
        with pytest.raises(KeyError):
            history.append("early", "reply", "mother", "A reply", action="contact")
        life.save(snapshot)
    with closing(History(path)) as history:
        life = SingleGDN.restore(snapshot, history, device="cpu", chunk=7)
        with pytest.raises(ValueError, match="generated endpoint"):
            history.append("contact", "sent", "book", proposal["content"], context="A real context")
        sent = history.confirm("contact")
        assert history.confirm("contact") == sent
        assert sent.content == proposal["content"]
        life.learn(sent)
        reply = history.append("receipt", "reply", "mother", "Yes, I heard you.", action=sent.identity)
        assert life.learn(reply) > 0


def test_forecasting_neutral_contact_does_not_change_acting_draw(tmp_path, monkeypatch):
    with closing(History(tmp_path / "history.sqlite")) as history:
        life = make_life(history)
        monkeypatch.setattr(life, "reply_views",
                            lambda context, actions, concern, **kwargs:
                            torch.full((len(actions), 2, 2), 0.5))
        settings = dict(max_bytes=6, samples=3, branches=3, temperature=0.1,
                        seed=42, wait_prior=1e-6)
        prior = life.propose("A story.", ("mother",), None, **settings)
        joint = life.propose("A story.", ("mother",), Concern(("A", "B")), **settings)
        assert prior["content"] == joint["content"]


def test_shared_context_carry_reads_the_same_response_law(tmp_path):
    with closing(History(tmp_path / "history.sqlite")) as history, torch.no_grad():
        life = make_life(history)
        actions = [("mother", "What?"), ("book", "A story")]
        concern = Concern(("It happened.", "It has not happened."))
        views = life.reply_views("Reading", actions, concern)
        for i, (endpoint, expression) in enumerate(actions):
            for j, condition in enumerate(concern.alternatives):
                prefix = reply_prefix("Reading\n" + condition, endpoint, expression)
                logits, _ = life.forward(prefix)
                torch.testing.assert_close(views[i, j], logits[0, -1].softmax(-1))
