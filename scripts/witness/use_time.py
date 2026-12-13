"""A delayed read of an issued prediction. No S or J tape in the backward reader.

Model and gate semantics: V21.29-35. The reference and cost counters in
use_time_report.py are separate from this implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math

import numpy as np

H, D = 2, 8
BASE = np.array([math.log(.995 / .005) - 4, math.log(.2 / .8)])
THRESHOLD = 0.003  # historical question only
# Two symmetric single-step ranges and a wider stress pair in logit units.
SHIFTS = np.array([-.5, -.2, -.05, 0., .05, .2, .5])


def bits(y: int) -> np.ndarray:
    return ((y >> np.arange(D)) & 1).astype(float)


@lru_cache(maxsize=512)
def key(source: str, prev: int) -> np.ndarray:
    payload = json.dumps([source, prev], sort_keys=True, separators=(",", ":")).encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    k = np.random.default_rng(seed).normal(size=(H, D))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    k.flags.writeable = False
    return k


@dataclass(frozen=True)
class Packet:
    source: str
    prev: int
    data: bytes
    theta: tuple[float, float]

    def gates(self):
        a, b = 1 / (1 + np.exp(-(BASE + self.theta + np.array([4., 0.]))))
        return float(a), float(b)

    def keys(self):
        return [key(self.source, p) for p in (self.prev, *self.data[:-1])]


@dataclass(frozen=True)
class Relation:
    """Validated law for the homogeneous part and its induced higher jets."""
    coeff: tuple[int, int, int]
    polynomials: tuple[str, ...]
    ratio: str

    def rate(self, a: float, b: float) -> float:
        i, j, k = self.coeff
        return i + j * a + k * b


@lru_cache(maxsize=16)
def compile_relation(coeff: tuple[int, int, int], direction: int = 0) -> Relation:
    """Consume V21.35's certificate. Derive the jet tower and finite transport.

    Only accepts the declared affine gate model. The derivation assumes a
    change in one logit only, fixed key/value, all frozen issue versions.
    """
    import sympy as sp
    if len(coeff) != 3 or any(c not in (-1, 0, 1) for c in coeff) or direction not in (0, 1):
        raise ValueError("outside historical grammar")
    a, b, ident, kk, vk, x = sp.symbols("a b I K V x")
    gate = (a, b)[direction]
    A, B = a * (ident - b * kk), b * vk

    def deriv(f):
        return sp.diff(f, gate) * gate * (1 - gate)

    c = coeff[0] + coeff[1] * a + coeff[2] * b
    if sp.expand(deriv(A) - c * A) != 0 or deriv(B) != 0:
        raise ValueError("one-read law not certified")
    # Apply the same differentiation operator to its own certificate.
    p, dense = sp.Integer(1), A
    polys = []
    for _ in range(4):
        p, dense = sp.expand(deriv(p) + p * c), deriv(dense)
        if sp.expand(dense - p * A) != 0:
            raise ArithmeticError("nonclosing higher derivative")
        polys.append(str(p))
    moved = gate * x / (1 - gate + gate * x)
    ratio = sp.cancel(A.subs(gate, moved) / A)
    if ratio.free_symbols - {a, b, x} or sp.cancel(A.subs(gate, moved) - ratio * A) != 0:
        raise ValueError("finite change needs more than a scalar")
    if direction != 0 or sp.cancel(ratio - x / (1 - a + a * x)) != 0:
        raise ValueError("unsupported ratio")
    return Relation(coeff, tuple(polys), str(ratio))


@dataclass(frozen=True)
class Envelope:
    """Quadratic bound for the unknown prefix, three doubles per boundary."""
    mass: float = 0.
    first: float = 0.
    second: float = 0.

    def push(self, packet: Packet, law: Relation) -> Envelope:
        a, b = packet.gates()
        l = law.rate(a, b)
        v, u, w = self.mass, self.first, self.second
        for _ in packet.data:
            v, u, w = (a*a*v + b/(2-b), a*a*(u+l*v), a*a*(w+2*l*u+l*l*v))
        return Envelope(v, u, w)

    def interval(self, m, u, z, residual, centered=True):
        # m and u are in logit coordinates. One common projection per head.
        c = self.first / self.mass if centered and self.mass > 0 else 0.
        q = max(0., self.second - 2*c*self.first + c*c*self.mass)
        radius = (2/H) * np.linalg.norm(z, axis=1).sum() * np.abs(residual).sum() * math.sqrt(q)
        return float(residual @ (u + c*m)), float(radius)


def classification(mid, radius, threshold=THRESHOLD):
    # Small numerical guard for float64. This is not directed interval arithmetic.
    if abs(mid) - radius > threshold + 1e-11:
        return "large"
    if abs(mid) + radius < threshold - 1e-11:
        return "small"
    return None


def recover(history, terminal_key, logits, law, shifts=SHIFTS, *, check=None):
    """One reverse walk. Only the historical packet, output query and short
    vectors are active. 'check' is optional instrumentation, no control input.
    Returns both logit Jacobian rows, exact finite alternatives, and the
    last remaining prefix read (zero for a body with zero initial state).
    """
    z, m = terminal_key.copy(), logits.copy()
    j = np.zeros((2, D))
    # Uncertified directions carry a separate tangent of the query.
    tangent = {d: np.zeros_like(z) for d in ((1,) if law else (0, 1))}
    if law:
        weights = np.ones(len(shifts))
        finite = np.zeros((len(shifts), D))
        x = np.exp(shifts)
    else:
        finite = None
    for i in reversed(range(len(history))):
        packet = history[i]
        a, b = packet.gates()
        if law:
            ratio = x / (1-a+a*x)
            rate = law.rate(a, b)
        for y, k in zip(reversed(packet.data), reversed(packet.keys())):
            v = (2/H) * (2*bits(y)-1)
            kz = (k*z).sum(1)
            write = b*kz.sum()*v
            m -= write
            if law:
                # This scalar transport also gives all finite shifts at once.
                j[0] += rate*m
                finite += weights[:, None]*write
                weights *= ratio
            new_z = a*(z-b*kz[:, None]*k)
            for d, w in tangent.items():
                kw = (k*w).sum(1)
                j[d] += (b*kw.sum())*v
                w = a*(w-b*kw[:, None]*k)
                if d == 0:
                    w += (1-a)*new_z
                else:
                    j[d] += (1-b)*write
                    w -= (a*b*(1-b))*kz[:, None]*k
                tangent[d] = w
            z = new_z
        if check is not None:
            check(i, m, j[0], z)
    return j, finite, m


def decide(history, envelopes, terminal_key, logits, residual, law, *, centered=True):
    """Threshold decision only. Never use the interval midpoint as a gradient."""
    if len(envelopes) != len(history)+1 or envelopes[0] != Envelope():
        raise ValueError("prefix mismatch")
    z, m, u, read = terminal_key.copy(), logits.copy(), np.zeros(D), 0
    for i in reversed(range(len(history)+1)):
        mid, rad = envelopes[i].interval(m, u, z, residual, centered)
        answer = classification(mid, rad)
        if answer is not None:
            return answer, read, mid, rad
        if not i:
            # Exact ties require escalation at double precision.
            return None, read, mid, rad
        packet = history[i-1]
        a, b = packet.gates()
        rate = law.rate(a, b)
        for y, k in zip(reversed(packet.data), reversed(packet.keys())):
            kz = (k*z).sum(1)
            m -= (2/H)*b*kz.sum()*(2*bits(y)-1)
            u += rate*m
            z = a*(z-b*kz[:, None]*k)
            read += 1
    raise AssertionError("unreachable")
