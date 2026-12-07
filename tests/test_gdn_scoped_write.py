import torch

from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.gdn_scoped_write import admitted_write, write_scope


def test_same_native_edit_reaches_logits_and_carried_matrix():
    torch.manual_seed(11)
    model = GatedDeltaNetLM(vocab_size=256, d=8, layers=2, heads=2,
                           recurrence="decay_then_delta", conv_kernel=4, content_budget=4)
    ids = torch.tensor([[5, 11, 3]])
    trace = {}

    def capture(matrix, query):
        trace.update(matrix=matrix, query=query)
        return matrix

    baseline, carry, _ = model.predict_logits(ids, terminal_edit=capture)
    layer = model.layers[-1]
    delta = trace["query"].unsqueeze(-1).expand_as(trace["matrix"]) * .01
    updated, following, _ = model.predict_logits(
        ids, terminal_edit=lambda matrix, _: admitted_write(matrix, delta, layer.content_budget))

    torch.testing.assert_close(updated[:, :-1], baseline[:, :-1])
    assert not torch.equal(updated[:, -1], baseline[:, -1])
    torch.testing.assert_close(carry[:-1], following[:-1], atol=0, rtol=0)
    torch.testing.assert_close(carry[-1, :, layer.matrix_size:],
                               following[-1, :, layer.matrix_size:], atol=0, rtol=0)
    torch.testing.assert_close(following[-1, :, :layer.matrix_size],
                               carry[-1, :, :layer.matrix_size] + delta.flatten(1))


def test_locally_impossible_write_has_no_unit_response():
    query = torch.tensor([[1., 0.], [1., 1.]])
    keys = torch.tensor([[[1., 0.], [0., 1.]]])
    scope = write_scope(query, keys)
    assert scope.available.tolist() == [False, True]
    torch.testing.assert_close(torch.einsum("nhk,hk->nh", keys.double(), scope.route),
                               torch.zeros(1, 2, dtype=torch.float64))
    torch.testing.assert_close((scope.route*query).sum(-1), torch.tensor([0., 1.], dtype=torch.float64))
    assert admitted_write(torch.zeros(1, 2, 2), torch.ones(1, 2, 2), 1) is None
