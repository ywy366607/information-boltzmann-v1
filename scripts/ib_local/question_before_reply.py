"""Finite pre-dispatch question forecasts; train only the cell saved on dispatch."""
import torch
from torch import nn


class QuestionBeforeReply(nn.Module):
    def __init__(self, cells, discount=1., initial=.5):
        super().__init__()
        self.discount = discount
        self.register_buffer('mass', torch.full((cells,), 2., dtype=torch.float64))
        self.register_buffer('mean', torch.full((cells,), initial, dtype=torch.float64))

    def forward(self, cell):
        return self.mean[cell].item()

    @torch.no_grad()
    def receive(self, cell, asked):
        # QuestionBeforeReply.step (n, m, observed y, d).
        w = self.discount * self.mass[cell]
        self.mean[cell] = (w*self.mean[cell] + float(asked))/(w+1)
        self.mass[cell] = w+1
