"""Differentiable byte process used by the open causal body.

A persisted generator consists of the recurrent term (three tensors plus
bias), its current activity, and the size of its structurally isolated
region. All typed byte streams use the same term.
"""

from dataclasses import dataclass
from io import BytesIO
from tempfile import TemporaryFile

import numpy as np
import torch
import torch.nn.functional as F

READ, CALL, REPLY, SELF, RECALL, END = range(256, 262)
VOCAB = END + 1


def frame(tag: int, port: str, payload: bytes) -> list[int]:
    return [tag, *port.encode("utf-8"), 0, *payload, END]


@dataclass(frozen=True)
class Generator:
    embed: torch.Tensor
    recur: torch.Tensor
    readout: torch.Tensor
    bias: torch.Tensor
    activity: torch.Tensor
    reserve: int
    coordinates: tuple[int, ...]

    @classmethod
    def born(cls, width: int, reserve: int, seed: int) -> "Generator":
        if width < 2 or reserve < 0:
            raise ValueError("the generator requires at least two connected coordinates")
        rng = torch.Generator().manual_seed(seed)
        embed = torch.randn(VOCAB, width, generator=rng) * 0.15
        recur = torch.randn(width, width, generator=rng) * (0.35 / width**0.5)
        readout = torch.randn(VOCAB, width, generator=rng) * (0.35 / width**0.5)
        return cls(embed, recur, readout, torch.zeros(VOCAB), torch.zeros(width + reserve), reserve, tuple(range(width)))

    @property
    def width(self) -> int:
        return self.recur.shape[0]

    def pack(self) -> bytes:
        buf = BytesIO()
        np.savez(
            buf,
            embed=self.embed.numpy(),
            recur=self.recur.numpy(),
            readout=self.readout.numpy(),
            bias=self.bias.numpy(),
            reserve=np.asarray(self.reserve, dtype=np.int64),
            coordinates=np.asarray(self.coordinates, dtype=np.int64),
        )
        return buf.getvalue()

    @classmethod
    def unpack(cls, data: bytes, activity: bytes) -> "Generator":
        with np.load(BytesIO(data), allow_pickle=False) as z:
            return cls(
                *(torch.from_numpy(z[key].copy()) for key in ("embed", "recur", "readout", "bias")),
                torch.from_numpy(np.frombuffer(activity, dtype=np.float32).copy()),
                int(z["reserve"]),
                tuple(int(x) for x in z["coordinates"]),
            )

    def integration_rates(self) -> torch.Tensor:
        """One recurrence with resolution across multiple byte distances."""
        return torch.logspace(-3.0, -0.05, self.width)[list(self.coordinates)]

    @torch.no_grad()
    def read(self, tokens: list[int]) -> "Generator":
        h = self.activity[:self.width]
        mix = self.integration_rates()
        for token in tokens:
            h = torch.lerp(h, torch.tanh(self.recur @ h + self.embed[token]), mix)
        return self._at(h)

    def _at(self, h: torch.Tensor) -> "Generator":
        return Generator(self.embed, self.recur, self.readout, self.bias,
                         torch.cat((h, self.activity[self.width:])), self.reserve, self.coordinates)

    @torch.no_grad()
    def logits(self) -> torch.Tensor:
        return self.readout @ self.activity[:self.width] + self.bias

    def learn(self, prefix: list[int], target: list[int], *, chunk: int, rate: float) -> "Generator":
        """Differentiate the selected exposure across all compute blocks.

        The forward cut states are streamed to a temporary file. The reverse
        pass reconstructs one block, pulls back its boundary derivative, and
        discards its graph. Neither the unattended history nor the discarded
        block activations are retained in working memory.
        """
        if not target:
            return self.read(prefix)
        if not prefix or chunk < 1 or rate <= 0:
            raise ValueError("learning needs a condition, positive block size and step")
        tokens = [*prefix, *target[:-1]]
        offset = len(prefix) - 1
        weights = (self.embed, self.recur, self.readout, self.bias)
        mix = self.integration_rates()
        gradients = [torch.zeros_like(w) for w in weights]
        h = self.activity[:self.width]
        with TemporaryFile() as tape:
            with torch.no_grad():
                for start in range(0, len(tokens), chunk):
                    tape.write(h.contiguous().numpy().tobytes())
                    for token in tokens[start:start + chunk]:
                        h = torch.lerp(h, torch.tanh(self.recur @ h + self.embed[token]), mix)
            tail = h
            adjoint = torch.zeros_like(h)
            state_bytes = h.numel() * h.element_size()
            for start in reversed(range(0, len(tokens), chunk)):
                stop = min(start + chunk, len(tokens))
                tape.seek((start // chunk) * state_bytes)
                h0 = torch.from_numpy(np.frombuffer(tape.read(state_bytes), dtype=np.float32).copy())
                with torch.enable_grad():
                    h = h0.requires_grad_()
                    emb, rec, out, bias = (w.detach().requires_grad_() for w in weights)
                    scored = []
                    for pos, v in enumerate(emb[tokens[start:stop]], start):
                        h = torch.lerp(h, torch.tanh(rec @ h + v), mix)
                        if pos >= offset:
                            scored.append(h)
                    outputs, upstream = (h,), (adjoint,)
                    if scored:
                        y = torch.tensor(target[max(0, start - offset):stop - offset], dtype=torch.long)
                        score = F.cross_entropy(F.linear(torch.stack(scored), out, bias), y, reduction="sum")
                        outputs += (score,)
                        upstream += (score.new_tensor(1.0 / len(target)),)
                    *dw, adjoint = torch.autograd.grad(
                        outputs, (emb, rec, out, bias, h0), upstream, allow_unused=True
                    )
                for acc, g in zip(gradients, dw, strict=True):
                    if g is not None:
                        acc.add_(g)
        with torch.no_grad():
            norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
            scale = rate / max(1.0, float(norm))
            next_weights = tuple(w - scale * g for w, g in zip(weights, gradients, strict=True))
            h = torch.lerp(tail, torch.tanh(self.recur @ tail + self.embed[target[-1]]), mix)
        return Generator(*next_weights, torch.cat((h, self.activity[self.width:])), self.reserve, self.coordinates)



    def assimilate(
        self,
        observed: list[int],
        *,
        condition: list[int] = (),
        outcome: list[int] = (),
        condition_basis: "Generator | None" = None,
        chunk: int,
        rate: float,
    ) -> "Generator":
        """Use archived evidence for writing and real arrival order for activity."""
        if condition:
            if condition_basis is None:
                raise ValueError("a returned condition must name the original generator")
            old_positions = {coordinate: i for i, coordinate in enumerate(condition_basis.coordinates)}
            start = self._at(condition_basis.activity[[old_positions[j] for j in self.coordinates]])
            learned = start.learn(list(condition), list(outcome), chunk=chunk, rate=rate)
        else:
            learned = self.learn(observed[:1], observed[1:], chunk=chunk, rate=rate)
        return learned._at(self.activity[:self.width]).read(observed)

    def reorder(self, order: tuple[int, ...]) -> "Generator":
        if sorted(order) != list(range(self.width)):
            raise ValueError("coordinate transport must be bijective on the connected region")
        i = torch.tensor(order, dtype=torch.long)
        return Generator(
            self.embed[:, i], self.recur[i][:, i], self.readout[:, i], self.bias,
            torch.cat((self.activity[i], self.activity[self.width:])), self.reserve,
            tuple(self.coordinates[j] for j in order),
        )

    def prune_isolated(self) -> "Generator":
        # The reserve has no input, output, state or learning edges to the
        # live recurrence. Its coordinates do not occur in the trainable term.
        return Generator(self.embed, self.recur, self.readout, self.bias,
                         self.activity[:self.width], 0, self.coordinates)
