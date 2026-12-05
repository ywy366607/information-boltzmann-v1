import itertools

import torch

from scripts.ib_local.finite_operation_read import OperationRead


def test_all_worlds_transfer_without_query_training():
    logits = torch.zeros(1, 1, 256)
    for effects in itertools.product(range(2), repeat=5):
        organ = OperationRead(5)
        for i, bit in enumerate(effects):
            q = organ.probe()
            assert q == b'?' + bytes([97+i]) + b'='
            assert not organ.receive(q, b'1', external=False)
            assert not organ.receive(b'old', b'1', external=True)
            assert organ.receive(q, bytes([48+bit]), external=True)
        assert organ.probe() is None
        for mask in range(32):
            indices = [i for i in range(5) if mask & (1 << i)]
            ids = torch.tensor([[63, *(97+i for i in indices), 61]])
            assert int(organ.read(ids, logits).argmax()) == 48 + sum(effects[i] for i in indices)%2
        assert organ.read(torch.tensor([[63, 122, 61]]), logits) is logits
