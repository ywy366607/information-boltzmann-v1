"""Private byte-protocol organ. A '?' followed by operation bytes and '=' asks
for the composed binary effect. Only matched external probe replies train it.
"""
import torch
from torch import nn


class OperationRead(nn.Module):
    def __init__(self, width):
        super().__init__()
        if not 1 <= width <= 26:
            raise ValueError('one lowercase byte per operation')
        self.register_buffer('effects', torch.full((width,), -1, dtype=torch.int8))
        self.register_buffer('pending', torch.tensor(-1, dtype=torch.int8))

    def probe(self):
        if int(self.pending) >= 0:
            raise RuntimeError('awaiting previous reply')
        unknown = (self.effects < 0).nonzero()
        if not len(unknown):
            return None
        i = int(unknown[0, 0])
        self.pending.fill_(i)
        return b'?' + bytes([97 + i]) + b'='

    def receive(self, request, payload, *, external):
        i = int(self.pending)
        if not external or i < 0 or request != b'?' + bytes([97+i]) + b'=':
            return False
        if payload not in (b'0', b'1'):
            raise ValueError('expected external binary response')
        self.effects[i] = payload[0] - 48
        self.pending.fill_(-1)
        return True

    def read(self, ids, logits):
        if ids.shape[0] != 1 or not 2 <= ids.shape[1] <= len(self.effects)+2:
            return logits
        prompt = ids[0].tolist()
        if prompt[0] != 63 or prompt[-1] != 61:
            return logits
        ops = [c-97 for c in prompt[1:-1]]
        if any(not 0 <= i < len(self.effects) for i in ops):
            return logits
        values = self.effects[ops].tolist() if ops else []
        if -1 in values:
            return logits
        out = logits.clone()
        out[0, -1].fill_(torch.finfo(logits.dtype).min)
        out[0, -1, 48 + sum(values)%2] = 0
        return out
