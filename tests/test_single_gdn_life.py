from contextlib import closing

import pytest
import torch

from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.single_gdn import SingleGDN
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
