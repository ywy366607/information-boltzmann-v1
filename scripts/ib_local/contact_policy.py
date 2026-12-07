"""Finite-lookahead action generation over the native byte distribution."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


END = 10


@dataclass(frozen=True)
class Concern:
    alternatives: tuple[str, ...]
    observations: tuple[bytes, ...] = ()

    def __post_init__(self):
        if len(self.alternatives) < 2 or any(not x for x in self.alternatives):
            raise ValueError("a concern needs at least two alternative conditions")
        if len(set(self.alternatives)) != len(self.alternatives):
            raise ValueError("alternative conditions must be distinct")
        for i, prefix in enumerate(self.observations):
            if not prefix or any(other.startswith(prefix) for j, other in
                                 enumerate(self.observations) if j != i):
                raise ValueError("reply observation prefixes must be nonempty and disjoint")


def information(profiles: torch.Tensor) -> torch.Tensor:
    """I(alternative; evidence | action), with a uniform prior over alternatives."""
    mixture = profiles.mean(dim=-2, keepdim=True)
    return (torch.special.xlogy(profiles, profiles)
            - torch.special.xlogy(profiles, mixture)).sum(dim=-1).mean(dim=-1).clamp_min(0)


def log_desirability(utilities: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.logsumexp(utilities / temperature, dim=-1) - math.log(utilities.shape[-1])


def tilted(log_prior: torch.Tensor, log_h: torch.Tensor) -> torch.Tensor:
    return (log_prior + log_h).log_softmax(dim=-1)


def valid_bytes(prefix: bytes, remaining: int) -> bytes:
    """Legal UTF-8 continuations within the remaining payload budget.

    Line feed is the stopping symbol. A completed prefix can also stop at the
    budget boundary. The membrane never repairs a sampled byte string.
    """
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError as error:
        tail = prefix[error.start:]
        first = tail[0]
        if len(tail) == 1 and first in (0xE0, 0xED, 0xF0, 0xF4):
            lo, hi = {0xE0: (0xA0, 0xC0), 0xED: (0x80, 0xA0),
                      0xF0: (0x90, 0xC0), 0xF4: (0x80, 0x90)}[first]
            return bytes(range(lo, hi))
        return bytes(range(0x80, 0xC0))
    legal = b""
    if remaining:
        legal = bytes(range(32 if prefix else 33, 127))
    if remaining >= 2:
        legal += bytes(range(0xC2, 0xE0))
    if remaining >= 3:
        legal += bytes(range(0xE0, 0xF0))
    if remaining >= 4:
        legal += bytes(range(0xF0, 0xF5))
    return legal + bytes([END]) if prefix else legal


def byte_prior(logits: torch.Tensor, prefixes: list[bytes], limit: int) -> torch.Tensor:
    result = torch.full_like(logits, float("-inf"), dtype=torch.float32)
    for i, prefix in enumerate(prefixes):
        legal = list(valid_bytes(prefix, limit - len(prefix)))
        result[i, legal] = logits[i, legal].float()
    return result.log_softmax(dim=-1)
