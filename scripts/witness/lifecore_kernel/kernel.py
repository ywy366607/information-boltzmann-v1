"""Unified minimal executable semantic kernel for Lifecore.

Direct correspondence with `reviews/LifecoreUnifiedReduction.lean`:
- `DiscreteGenKernel`: G(x; e, y) >= 0 with forward transport, sequential
  composition, four distinct backward pullbacks (expect, guarantee, reach,
  public_quotient), and exact bilinear finite variation.
- `AffineMacroKernel`: continuous GDN-style affine transition S' = S A + B
  with tangent Jet J' = J A + S dA + dB, non-commutative scalar-derivative
  closure d(A1 A2) = (lam1 + lam2) A1 A2, and exact finite difference remainder.
- `CausalTicketJournal`: freeze-on-issue ticket provenance, idempotent once-only
  settlement, stale-gradient rejection, and causal first-affected edit cuts.
- `RefutationDomain`: shared refutation domain losing(q, a) driving both
  internal abstraction (minimum transversal + coordinate broadening into a
  standalone `CompiledContinuation`) and external active inquiry (`exposure`).
- `StockEconomy`: state-coupled resource stock & Phase(guard, debit), pull
  inversion, release vs regeneration net accounting, alternative-preserving
  catalytic cuts, provenance XOR closure, and grant-cap erasure.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from typing import Any, Callable, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# 1. Discrete Marked Partial Generative Kernel
# ---------------------------------------------------------------------------

class DiscreteGenKernel:
    """Finite-state unnormalized marked kernel G_a(x; e, y) >= 0.

    `transitions[a][x]` stores a tuple/list of `(e, mass, y)` entries with
    `mass >= 0`. Row masses need not sum to 1 (unnormalized likelihood /
    partial computation / rejection mass lives directly in row sum).
    """

    def __init__(
        self,
        num_states: int,
        transitions: dict[Any, list[list[tuple[Any, float | Fraction, int]]]],
        costs: dict[tuple[int, Any], float | Fraction] | None = None,
    ) -> None:
        self.num_states = int(num_states)
        self.transitions = transitions
        self.costs = costs or {}
        for act, rows in transitions.items():
            if len(rows) != self.num_states:
                raise ValueError(f"Action {act!r} row count {len(rows)} != {self.num_states}")
            for x, row in enumerate(rows):
                for e, m, y in row:
                    if m < 0:
                        raise ValueError(f"Negative mass {m} at action={act!r}, x={x}, e={e}, y={y}")
                    if not (0 <= y < self.num_states):
                        raise ValueError(f"Invalid target state {y}")

    def action_cost(self, x: int, a: Any) -> float | Fraction:
        return self.costs.get((x, a), 0)

    def forward(self, mu: dict[int, Any], a: Any) -> dict[tuple[Any, int], Any]:
        """Unnormalized joint transport mu'(e, y) = sum_x mu(x) G_a(x; e, y)."""
        out: dict[tuple[Any, int], Any] = {}
        rows = self.transitions[a]
        for x, wx in mu.items():
            if wx == 0:
                continue
            for e, m, y in rows[x]:
                if m == 0:
                    continue
                key = (e, y)
                out[key] = out[key] + wx * m if key in out else wx * m
        return out

    def posterior(self, mu: dict[int, Any], a: Any, mark: Any) -> dict[int, Any]:
        """Condition unnormalized joint transport on public receipt `mark`."""
        joint = self.forward(mu, a)
        slice_y = {y: val for (e, y), val in joint.items() if e == mark and val > 0}
        total = sum(slice_y.values())
        if total == 0:
            return {}
        return {y: val / total for y, val in slice_y.items()}

    def step_state(self, mu: dict[int, Any], a: Any) -> dict[int, Any]:
        """Unobserved post-state mass summing out marks: sum_e forward(mu, a)[e, y]."""
        out: dict[int, Any] = {}
        for (_e, y), val in self.forward(mu, a).items():
            out[y] = out[y] + val if y in out else val
        return out

    def compose(
        self,
        a1: Any,
        other_by_mark: dict[Any, tuple[DiscreteGenKernel, Any]],
    ) -> dict[int, list[tuple[tuple[Any, Any], Any, int]]]:
        """Receipt-conditioned sequential kernel composition G_{a1} |> B_e."""
        composed: dict[int, list[tuple[tuple[Any, Any], Any, int]]] = {}
        rows1 = self.transitions[a1]
        for x in range(self.num_states):
            acc: dict[tuple[tuple[Any, Any], int], Any] = {}
            for e1, m1, y in rows1[x]:
                if m1 == 0 or e1 not in other_by_mark:
                    continue
                k2, a2 = other_by_mark[e1]
                for e2, m2, z in k2.transitions[a2][y]:
                    if m2 == 0:
                        continue
                    key = ((e1, e2), z)
                    val = m1 * m2
                    acc[key] = acc[key] + val if key in acc else val
            composed[x] = [(ee, val, z) for (ee, z), val in acc.items()]
        return composed

    def delta_forward(
        self,
        mu: dict[int, Any],
        dmu: dict[int, Any],
        a: Any,
        dG: dict[int, list[tuple[Any, Any, int]]],
    ) -> tuple[dict[tuple[Any, int], Any], dict[tuple[Any, int], Any], dict[tuple[Any, int], Any], dict[tuple[Any, int], Any]]:
        """Exact finite bilinear variation:
        Delta(mu G) = (Delta mu) G + mu (Delta G) + (Delta mu)(Delta G).
        Returns (linear_mu, linear_G, cross_term, total).
        """
        lin_mu = self.forward(dmu, a)
        lin_g: dict[tuple[Any, int], Any] = {}
        cross: dict[tuple[Any, int], Any] = {}
        for x, wx in mu.items():
            if wx == 0:
                continue
            for e, dm, y in dG.get(x, ()):
                key = (e, y)
                lin_g[key] = lin_g.get(key, 0) + wx * dm
        for x, dwx in dmu.items():
            if dwx == 0:
                continue
            for e, dm, y in dG.get(x, ()):
                key = (e, y)
                cross[key] = cross.get(key, 0) + dwx * dm
        all_keys = set(lin_mu) | set(lin_g) | set(cross)
        total = {k: lin_mu.get(k, 0) + lin_g.get(k, 0) + cross.get(k, 0) for k in all_keys}
        return lin_mu, lin_g, cross, total

    def pullback(self, mode: str, **kwargs) -> Any:
        """Unified entry to the four strictly distinct pullback modalities."""
        if mode == "expect":
            return self._pull_expect(**kwargs)
        if mode == "guarantee":
            return self._pull_guarantee(**kwargs)
        if mode == "reach":
            return self._pull_reach(**kwargs)
        if mode == "public_quotient":
            return self.quotient_refine(**kwargs)
        raise ValueError(f"Unknown pullback mode: {mode!r}")

    def _pull_expect(
        self,
        a: Any,
        future_value: Callable[[Any, int], Any],
        use_cost: bool = True,
    ) -> list[Any]:
        """(P1) Linear expected value pullback: -c(x, a) + sum_{e,y} G(x;e,y) f(e,y)."""
        out = []
        rows = self.transitions[a]
        for x in range(self.num_states):
            base = -self.action_cost(x, a) if use_cost else 0
            acc = base
            for e, m, y in rows[x]:
                if m != 0:
                    acc = acc + m * future_value(e, y)
            out.append(acc)
        return out

    def eval_program_dual(
        self,
        program: tuple,
        leaf_value: Callable[[Any, int], Any] | None = None,
        memo: dict | None = None,
    ) -> list[Any]:
        """(P1) Dual backward pullback of a contingent program tree with
        optional shared suffix memoization.
        Tree node format:
          ("leaf", score)  or  ("act", action, {mark: subtree})
        """
        cache = {} if memo is None else memo

        def node_key(node: tuple) -> tuple:
            if node[0] == "leaf":
                return node
            _, a, children = node
            items = children.items() if isinstance(children, dict) else children
            return ("act", a, tuple(sorted((m, node_key(sub)) for m, sub in items)))

        def pull_node(node: tuple) -> tuple[Any, ...]:
            k = node_key(node)
            if k in cache:
                return cache[k]
            kind = node[0]
            if kind == "leaf":
                score = node[1]
                vec = tuple(score for _ in range(self.num_states))
            elif kind == "act":
                _, a, children = node
                items = children.items() if isinstance(children, dict) else children
                child_vecs = {m: pull_node(sub) for m, sub in items}
                res = []
                rows = self.transitions[a]
                for x in range(self.num_states):
                    acc = -self.action_cost(x, a)
                    for e, m, y in rows[x]:
                        if m == 0:
                            continue
                        if e in child_vecs:
                            acc = acc + m * child_vecs[e][y]
                        elif leaf_value is not None:
                            acc = acc + m * leaf_value(e, y)
                    res.append(acc)
                vec = tuple(res)
            else:
                raise ValueError(f"Unknown node kind: {kind!r}")
            cache[k] = vec
            return vec

        return list(pull_node(program))

    def _pull_guarantee(self, target_set: set[int], allowed_actions: Iterable[Any] | None = None) -> set[int]:
        """(P2) Universal CPre(Z): exists action a with non-empty positive support
        and EVERY positive successor y in target_set.
        """
        acts = list(self.transitions) if allowed_actions is None else list(allowed_actions)
        winning = set()
        for x in range(self.num_states):
            for a in acts:
                row = self.transitions[a][x]
                succs = [y for _e, m, y in row if m > 0]
                if succs and all(y in target_set for y in succs):
                    winning.add(x)
                    break
        return winning

    def _pull_reach(self, target_set: set[int], allowed_actions: Iterable[Any] | None = None) -> set[int]:
        """(P3) Existential Pre(Z): exists action a and SOME positive successor y in target_set."""
        acts = list(self.transitions) if allowed_actions is None else list(allowed_actions)
        reaching = set()
        for x in range(self.num_states):
            for a in acts:
                row = self.transitions[a][x]
                if any(m > 0 and y in target_set for _e, m, y in row):
                    reaching.add(x)
                    break
        return reaching

    def viability(self, safe: set[int]) -> set[int]:
        """Greatest fixed point nu Z. (safe intersect CPre(Z))."""
        z = set(safe)
        while True:
            nxt = z & self._pull_guarantee(z)
            if nxt == z:
                return z
            z = nxt

    def regeneration_kernel(
        self,
        safe: set[int],
        target: set[int],
    ) -> tuple[set[int], dict[int, int]]:
        """Buchi recurrent recovery kernel:
        nu Z. Attr_Z(target intersect Z intersect CPre(Z)) with ranking levels.
        """
        z = set(safe)
        while True:
            cpre_z = self._pull_guarantee(z)
            y = z & target & cpre_z
            ranks = {s: 0 for s in y}
            level = 0
            while True:
                more = (z - y) & self._pull_guarantee(y)
                if not more:
                    break
                level += 1
                for s in more:
                    ranks[s] = level
                y = y | more
            if y == z:
                return z, ranks
            z = y

    def quotient_refine(
        self,
        labels: list[Any],
        actions: Iterable[Any] | None = None,
    ) -> tuple[list[int], list[list[int]]]:
        """(P4) Coarsest bisimulation partition preserving state labels, legal menus,
        and joint (mark, target_class) transition masses (V21.4 / V21.9 exact quotient).
        """
        acts = list(self.transitions) if actions is None else list(actions)
        unique_labels = {lbl: idx for idx, lbl in enumerate(dict.fromkeys(labels))}
        part = [unique_labels[lbl] for lbl in labels]

        def legal_menu(x: int) -> tuple[Any, ...]:
            return tuple(a for a in acts if any(m > 0 for _e, m, _y in self.transitions[a][x]))

        while True:
            sigs = []
            for x in range(self.num_states):
                row_sigs = []
                for a in legal_menu(x):
                    grouped: dict[tuple[Any, int], Any] = {}
                    for e, m, y in self.transitions[a][x]:
                        if m == 0:
                            continue
                        key = (e, part[y])
                        grouped[key] = grouped[key] + m if key in grouped else m
                    row_sigs.append((a, tuple(sorted(grouped.items(), key=lambda kv: repr(kv[0])))))
                sigs.append((part[x], tuple(row_sigs)))
            sig_map = {sig: idx for idx, sig in enumerate(dict.fromkeys(sigs))}
            new_part = [sig_map[sig] for sig in sigs]
            if new_part == part:
                classes: dict[int, list[int]] = defaultdict(list)
                for x, c in enumerate(part):
                    classes[c].append(x)
                return part, [classes[c] for c in sorted(classes)]
            part = new_part


# ---------------------------------------------------------------------------
# 2. Continuous Affine Generative Macro & Non-Commutative Jet Closure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AffineMacroKernel:
    """Affine step / macro representation S' = S @ A + B and tangent Jet
    J' = J @ A + S @ dA + dB in a non-commutative matrix algebra.

    When `lam_alpha` is not None, dA_alpha is NOT stored as a dense matrix;
    instead it is reconstructed on demand as `lam_alpha * A` via the scalar
    derivative closure `d(A1 A2) = (lam1 + lam2) (A1 A2)`.
    """

    A: np.ndarray
    B: np.ndarray
    U_beta: np.ndarray       # dA / d_theta_beta
    V_alpha: np.ndarray      # dB / d_theta_alpha
    W_beta: np.ndarray       # dB / d_theta_beta
    lam_alpha: float | None = None
    U_alpha_dense: np.ndarray | None = None

    @classmethod
    def from_gdn_step(
        cls,
        k: np.ndarray,
        byte_bits: np.ndarray,
        a: float,
        b: float,
        compiled_scalar: bool = True,
    ) -> AffineMacroKernel:
        """Build a 1-step affine generative kernel per head shape (H, D, D)."""
        H, D = k.shape
        eye = np.broadcast_to(np.eye(D, dtype=np.float64), (H, D, D)).copy()
        K = np.einsum("hi,hj->hij", k, k)
        V = np.einsum("i,hj->hij", 2.0 * byte_bits - 1.0, k)
        A = a * (eye - b * K)
        B = b * V
        U_beta = -a * b * (1.0 - b) * K
        V_alpha = np.zeros_like(B)
        W_beta = b * (1.0 - b) * V
        if compiled_scalar:
            return cls(A=A, B=B, U_beta=U_beta, V_alpha=V_alpha, W_beta=W_beta, lam_alpha=1.0 - a)
        return cls(
            A=A,
            B=B,
            U_beta=U_beta,
            V_alpha=V_alpha,
            W_beta=W_beta,
            lam_alpha=None,
            U_alpha_dense=(1.0 - a) * A,
        )

    def dA_alpha(self) -> np.ndarray:
        if self.lam_alpha is not None:
            return self.lam_alpha * self.A
        assert self.U_alpha_dense is not None
        return self.U_alpha_dense

    def compose(self, right: AffineMacroKernel) -> AffineMacroKernel:
        """Sequential macro composition with non-commutative scalar Jet closure."""
        BC = self.B @ right.C()
        A_out = self.A @ right.A
        B_out = BC + right.B
        U_beta_out = self.U_beta @ right.A + self.A @ right.U_beta
        W_beta_out = self.W_beta @ right.A + self.B @ right.U_beta + right.W_beta
        if self.lam_alpha is not None and right.lam_alpha is not None:
            lam_out = self.lam_alpha + right.lam_alpha
            V_alpha_out = self.V_alpha @ right.A + right.lam_alpha * BC + right.V_alpha
            return AffineMacroKernel(
                A=A_out, B=B_out, U_beta=U_beta_out,
                V_alpha=V_alpha_out, W_beta=W_beta_out, lam_alpha=lam_out,
            )
        U1 = self.dA_alpha()
        U2 = right.dA_alpha()
        U_alpha_out = U1 @ right.A + self.A @ U2
        V_alpha_out = self.V_alpha @ right.A + self.B @ U2 + right.V_alpha
        return AffineMacroKernel(
            A=A_out, B=B_out, U_beta=U_beta_out,
            V_alpha=V_alpha_out, W_beta=W_beta_out,
            lam_alpha=None, U_alpha_dense=U_alpha_out,
        )

    def C(self) -> np.ndarray:
        return self.A

    def apply(self, S: np.ndarray, J_alpha: np.ndarray, J_beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply affine macro to live state S and two sensitivity tracks."""
        SA = S @ self.A
        S_next = SA + self.B
        if self.lam_alpha is not None:
            Ja_next = J_alpha @ self.A + self.lam_alpha * SA + self.V_alpha
        else:
            Ja_next = J_alpha @ self.A + S @ self.dA_alpha() + self.V_alpha
        Jb_next = J_beta @ self.A + S @ self.U_beta + self.W_beta
        return S_next, Ja_next, Jb_next

    def exact_finite_delta(
        self,
        S: np.ndarray,
        J: np.ndarray,
        perturbed: AffineMacroKernel,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Verify Delta(S' ) = tangent + cross_term where
        tangent = J @ A + S @ dA + dB and cross_term = J @ dA.
        """
        dA = perturbed.A - self.A
        dB = perturbed.B - self.B
        tangent = J @ self.A + S @ dA + dB
        cross = J @ dA
        actual_delta = ((S + J) @ perturbed.A + perturbed.B) - (S @ self.A + self.B)
        return tangent, cross, actual_delta


# ---------------------------------------------------------------------------
# 3. Causal Ticket Journal: Freeze-on-Issue & Edit-Cut Causality
# ---------------------------------------------------------------------------

@dataclass
class TicketRecord:
    ticket_id: str
    issue_seq: int
    issue_version: int
    theta_at_issue: tuple[float, float]
    frozen_logits: np.ndarray
    settled: bool = False
    settle_version: int | None = None
    receipt_bytes: bytes | None = None
    stale: bool = False
    edit_applied: bool = False


class CausalTicketJournal:
    """Single source of truth for ticket provenance, once-only settlement, and
    causal edit cuts (distinguishing issue, assimilation, edit, and first read).
    Supports out-of-order receipt arrival via sealed contiguous prefix replay
    in issue sequence order (V21.31-V21.35 contract).
    """

    def __init__(self, S_init: np.ndarray, theta_init: tuple[float, float]) -> None:
        self.S = S_init.copy()
        self.J_alpha = np.zeros_like(S_init)
        self.J_beta = np.zeros_like(S_init)
        self.theta = np.asarray(theta_init, dtype=np.float64)
        self.version = 0
        self.front = 0
        self._next_issue_seq = 0
        self._tail: dict[int, tuple[str, int, tuple[float, float], bytes, AffineMacroKernel]] = {}
        self.tickets: dict[str, TicketRecord] = {}
        self.settled_packets: list[dict[str, Any]] = []
        self.edits: list[dict[str, Any]] = []

    def issue(self, ticket_id: str, logits: np.ndarray) -> TicketRecord:
        if ticket_id in self.tickets:
            raise ValueError(f"Duplicate ticket_id {ticket_id!r}")
        seq = self._next_issue_seq
        self._next_issue_seq += 1
        rec = TicketRecord(
            ticket_id=ticket_id,
            issue_seq=seq,
            issue_version=self.version,
            theta_at_issue=(float(self.theta[0]), float(self.theta[1])),
            frozen_logits=logits.copy(),
        )
        self.tickets[ticket_id] = rec
        return rec

    def _seal_contiguous_frontier(self) -> None:
        while self.front in self._tail:
            tid, issue_ver, theta_issue, raw_bytes, macro = self._tail.pop(self.front)
            self.S, self.J_alpha, self.J_beta = macro.apply(self.S, self.J_alpha, self.J_beta)
            self.settled_packets.append(
                dict(
                    ticket_id=tid,
                    issue_version=issue_ver,
                    theta=theta_issue,
                    bytes=raw_bytes,
                    macro=macro,
                )
            )
            self.front += 1

    def settle(
        self,
        ticket_id: str,
        receipt_bytes: bytes,
        macro_fn: Callable[[tuple[float, float], bytes], AffineMacroKernel],
        grad_fn: Callable[[TicketRecord, bytes], np.ndarray] | None = None,
        lr: float = 0.2,
        clip_grad: float = 1.0,
        clip_theta: float = 2.0,
    ) -> TicketRecord:
        """Assimilate receipt using issue-time theta on the canonical sealed frontier;
        apply parameter edit ONLY when `issue_version == current_version`
        (stale tickets never corrupt the newer parameter version).
        """
        rec = self.tickets[ticket_id]
        if rec.settled:
            raise ValueError(f"Duplicate settlement attempted for {ticket_id!r}")
        macro = macro_fn(rec.theta_at_issue, receipt_bytes)
        rec.settled = True
        rec.receipt_bytes = receipt_bytes
        rec.stale = rec.issue_version != self.version
        self._tail[rec.issue_seq] = (ticket_id, rec.issue_version, rec.theta_at_issue, receipt_bytes, macro)
        self._seal_contiguous_frontier()
        if not rec.stale and grad_fn is not None:
            g = np.asarray(grad_fn(rec, receipt_bytes), dtype=np.float64)
            new_theta = np.clip(self.theta - lr * np.clip(g, -clip_grad, clip_grad), -clip_theta, clip_theta)
            self.edits.append(
                dict(
                    ticket_id=ticket_id,
                    version_before=self.version,
                    theta_before=self.theta.copy(),
                    theta_after=new_theta.copy(),
                    packet_idx_first_affected=len(self.settled_packets),
                )
            )
            self.theta = new_theta
            rec.edit_applied = True
        self.version += 1
        rec.settle_version = self.version
        return rec


# ---------------------------------------------------------------------------
# 4. Shared Refutation Domain: Internal Abstraction & Active Inquiry
# ---------------------------------------------------------------------------

@dataclass
class CompiledContinuation:
    """Standalone solver-free conditional procedure compiled from broadened
    refutation guards: `node.ask` inspects one coordinate and `node.edges` maps
    acceptable values (or `'split'` when independent of that coordinate) to children.
    """

    ask: Any = None
    edges: dict = field(default_factory=dict)
    result: Any = None

    def follow(self, reader: Callable[[Any], Any]) -> CompiledContinuation | None:
        node: CompiledContinuation | None = self
        while node is not None and node.ask is not None:
            node = node.edges.get(reader(node.ask))
        return node


class RefutationDomain:
    """One refutation domain `losing(q, a)` unifying:
    - Common public optimality: exists a such that U intersect losing(q, a) == empty.
    - Objection-minimizing external inquiry when no common optimum exists.
    - Internal read-intervention guard discovery + broadening + compilation.
    """

    def __init__(self, domain: tuple[Any, ...] = (None, 0, 1, 2)) -> None:
        self.domain = domain

    @staticmethod
    def intersect(left: dict[Any, frozenset], right: dict[Any, frozenset]) -> dict[Any, frozenset] | None:
        out = dict(left)
        for k, vals in right.items():
            shared = out.get(k, vals) & vals
            if not shared:
                return None
            out[k] = shared
        return out

    @staticmethod
    def defeats(
        scores: dict[Any, list[tuple[Any, dict[Any, frozenset]]]],
        action: Any,
        stable_tie_break: bool = True,
    ):
        """Cells where some competitor achieves strictly higher score (or ties earlier)."""
        earlier = True
        for other, rows in scores.items():
            if other == action:
                earlier = False
                continue
            for v, left in scores[action]:
                for w, right in rows:
                    if w > v or (stable_tie_break and earlier and w == v):
                        cell = RefutationDomain.intersect(left, right)
                        if cell is not None:
                            yield cell

    @staticmethod
    def least_transversal(clashes: Iterable[tuple[int, ...]]) -> tuple[int, ...]:
        """Exact minimum hitting set with deterministic tie-breaking."""
        ordered = tuple(sorted({tuple(sorted(c)) for c in clashes}, key=lambda s: (len(s), s)))

        @lru_cache(None)
        def solve(rest: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
            if not rest:
                return ()
            return min(
                (
                    tuple(sorted((i, *solve(tuple(r for r in rest if i not in r)))))
                    for i in rest[0]
                ),
                key=lambda x: (len(x), x),
            )

        return solve(ordered)

    def discover_guard(
        self,
        trace: dict[Any, Any],
        bad_cells: list[dict[Any, frozenset]],
        refute_fn: Callable[[dict[Any, Any]], bool],
    ) -> tuple[tuple[tuple[Any, Any], ...], list[tuple[int, ...]], tuple[tuple[Any, tuple[Any, ...]], ...]]:
        """Discover a minimal joint-refutation guard and broaden its safe value sets."""
        keys = tuple(trace)
        trials: dict[tuple[int, ...], dict[Any, frozenset]] = {}
        for cell in bad_cells:
            diff = tuple(i for i, k in enumerate(keys) if k in cell and trace[k] not in cell[k])
            if not diff:
                raise ValueError("Original recording already fails inside compatible domain")
            trials.setdefault(diff, cell)
        order = sorted(trials, key=lambda d: (len(d), d))
        rejected: list[tuple[int, ...]] = []
        while True:
            guard = self.least_transversal(rejected)
            nxt = next((d for d in order if set(guard).isdisjoint(d)), None)
            if nxt is None:
                break
            edited = dict(trace)
            for q, vals in trials[nxt].items():
                if q not in trace or trace[q] not in vals:
                    edited[q] = next(v for v in self.domain if v in vals)
            if not refute_fn(edited):
                raise AssertionError("Failed to replay candidate counterexample")
            rejected.append(tuple(i for i, k in enumerate(keys) if edited[k] != trace[k]))

        guard_pairs = tuple((keys[i], trace[keys[i]]) for i in guard)
        box = {k: frozenset((v,)) for k, v in guard_pairs}
        for k in box:
            for v in self.domain:
                if v in box[k]:
                    continue
                trial = {**box, k: box[k] | {v}}
                if all(self.intersect(trial, b) is None for b in bad_cells):
                    box = trial
        broadened = tuple(
            (k, (trace[k], *(v for v in self.domain if v in vals and v != trace[k])))
            for k, vals in box.items()
        )
        return guard_pairs, rejected, broadened

    def compile_rules(
        self,
        rules: list[tuple[tuple[tuple[Any, tuple[Any, ...]], ...], Any]],
        allow_split: bool = True,
    ) -> CompiledContinuation | None:
        """Compile broadened box guards into a memoized `CompiledContinuation` DAG."""
        @lru_cache(None)
        def build_at(rows: tuple) -> CompiledContinuation | None:
            if not rows:
                return None
            for guard, target in rows:
                if not guard:
                    if not all(y == target for _, y in rows):
                        raise ValueError("Conflicting targets after empty guard")
                    return CompiledContinuation(result=target)
            counts = Counter(k for guard, _ in rows for k, _ in guard)
            key = max(counts, key=counts.get)
            edges = {}
            branches = self.domain + (("split",) if allow_split else ())
            for v in branches:
                compatible = []
                for conds, target in rows:
                    g = dict(conds)
                    if key in g and v not in g.pop(key):
                        continue
                    compatible.append((tuple(g.items()), target))
                child = build_at(tuple(compatible))
                if child is not None:
                    edges[v] = child
            return CompiledContinuation(ask=key, edges=edges)

        return build_at(tuple(rules))

    @staticmethod
    def public_choice(
        action_scores_by_world: dict[Any, dict[Any, Any]],
        universe: set[Any],
        reply_partitions: dict[Any, dict[Any, set[Any]]] | None = None,
        public_replies: tuple[Any, ...] = (0, 1, 2),
    ) -> dict[str, Any]:
        """Same refutation domain applied to multi-world action choice & active inquiry:
        - `action_scores_by_world[action][h]` is comparable score tuple/float;
        - `reply_partitions[action][reply_or_None]` gives world subsets for probe a.
        Notice unknown (`None`) never gets treated as exclusionary evidence!
        """
        actions = list(action_scores_by_world)
        losing: dict[Any, set[Any]] = {}
        for a in actions:
            bad = set()
            for h in universe:
                va = action_scores_by_world[a][h]
                if any(action_scores_by_world[b][h] > va for b in actions if b != a):
                    bad.add(h)
            losing[a] = bad

        common_winners = [a for a in actions if not losing[a]]
        if common_winners:
            def rank_common(a: Any):
                worst = min(action_scores_by_world[a][h] for h in universe)
                return worst
            chosen = max(common_winners, key=rank_common)
            return dict(common=True, chosen=chosen, losing=losing)

        if reply_partitions is None:
            raise ValueError("No common optimum and no reply_partitions provided for active inquiry")

        exposure: dict[Any, tuple[int, int, dict[Any, int]]] = {}
        for a in actions:
            if a is None:
                rem = min(len(losing[b]) for b in actions)
                exposure[a] = (rem, 0, {})
                continue
            parts = reply_partitions[a]
            unknown = parts.get(None, set())
            residuals: dict[Any, int] = {}
            known_counts = [len(parts.get(e, set())) for e in public_replies]
            for e in public_replies:
                scope = unknown | parts.get(e, set())
                if scope:
                    residuals[e] = min(len(losing[b] & scope) for b in actions)
            split_score = sum(known_counts) - max(known_counts, default=0)
            exposure[a] = (max(residuals.values()), split_score, residuals)

        def rank_probe(a: Any):
            worst = min(action_scores_by_world[a][h] for h in universe)
            rem_obj, split_val, _ = exposure[a]
            # Preserve present-task guarantee worst[:2], then minimize worst-case objections.
            return (worst[:2], -rem_obj, split_val, worst[2:])

        chosen = max(actions, key=rank_probe)
        return dict(common=False, chosen=chosen, exposure=exposure, losing=losing)


# ---------------------------------------------------------------------------
# 5. State-Coupled Resource Stock, Release/Regen, Cuts & Grant Cap
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Stock:
    ways: frozenset[Any]
    cash: int

    def covers(self, demand: Stock) -> bool:
        return demand.ways <= self.ways and demand.cash <= self.cash

    def pool(self, other: Stock) -> Stock:
        return Stock(self.ways | other.ways, self.cash + other.cash)


@dataclass(frozen=True)
class Phase:
    guard: int
    debit: int

    def before(self, tail_cash: int) -> int:
        return max(self.guard, self.debit + tail_cash)


@dataclass(frozen=True)
class Producer:
    uses: frozenset[Any]
    phase: Phase
    makes: dict[Any, frozenset[Any]]
    name: str = ""

    def replies(self) -> tuple[Any, ...]:
        return tuple(self.makes)

    def advance(self, stock: Stock, reply: Any) -> Stock:
        if not (self.uses <= stock.ways and self.phase.guard <= stock.cash and self.phase.debit <= stock.cash):
            raise ValueError(f"Producer {self.name!r} precondition not satisfied at {stock}")
        return Stock(stock.ways | self.makes[reply], stock.cash - self.phase.debit)

    def pull(self, reply: Any, demand: Stock) -> Stock:
        """Exact backward requirement inversion (uses union (demand.ways - makes(e)), max(guard, debit + cash))."""
        return Stock(
            self.uses | (demand.ways - self.makes[reply]),
            self.phase.before(demand.cash),
        )


class StockEconomy:
    """Unified resource closure, safe forgetting vs net profitability,
    alternative-preserving cuts, idempotent XOR evidence closure, and grant caps.
    """

    @staticmethod
    def covers_paid_1step(stock: Stock, producers: Iterable[Producer], demand: Stock) -> bool:
        if stock.covers(demand):
            return True
        for p in producers:
            if all(stock.covers(p.pull(e, demand)) for e in p.replies()):
                return True
        return False

    @staticmethod
    def evaluate_release(
        stock: Stock,
        item: Any,
        rent_saved: int,
        regen: Producer,
        future_demand: Stock,
        keep_cost: int = 0,
    ) -> dict[str, Any]:
        """Distinguish safe/regenerable release from net economic profitability."""
        released = Stock(stock.ways - {item}, stock.cash + rent_saved)
        safe_by_regen = all(released.covers(regen.pull(e, future_demand)) for e in regen.replies())
        kept_cash_after = stock.cash - keep_cost
        regen_cash_after = released.cash - regen.phase.debit
        return dict(
            safe_to_release=safe_by_regen,
            profitable=safe_by_regen and (regen_cash_after > kept_cash_after),
            kept_cash_after=kept_cash_after,
            regen_cash_after=regen_cash_after,
            net_cash_delta=regen_cash_after - kept_cash_after,
        )

    @staticmethod
    def min_opening_cash(
        initial_ways: frozenset[Any],
        producers: list[Producer],
        target_item: Any,
        cut_names: set[str] | None = None,
    ) -> int | None:
        """Minimum opening cash needed to reach `target_item` preserving all
        un-cut alternative routes (bounded BFS over small finite item/producer sets).
        """
        if target_item in initial_ways:
            return 0
        cut = cut_names or set()
        active = [p for p in producers if p.name not in cut and len(p.replies()) == 1]

        @lru_cache(None)
        def solve(ways: frozenset[Any]) -> int | None:
            if target_item in ways:
                return 0
            best: int | None = None
            for p in active:
                reply = p.replies()[0]
                produced = p.makes[reply]
                if not (p.uses <= ways) or produced <= ways:
                    continue
                tail = solve(ways | produced)
                if tail is None:
                    continue
                need = p.phase.before(tail)
                if best is None or need < best:
                    best = need
            return best

        return solve(initial_ways)

    @staticmethod
    def provenance_xor_closure(observations: Iterable[tuple[int, int, frozenset[str]]]) -> dict[str, Any]:
        """V19.7 idempotent evidence algebra on (mask, val, source_set) with
        symmetric-difference cancellation S ^ T preventing duplicate-evidence inflation.
        """
        basis: dict[int, tuple[int, frozenset[str]]] = {}
        contradictions: list[tuple[int, frozenset[str]]] = []
        accepted_distinct = 0
        cancelled_duplicates = 0
        for mask, val, src in observations:
            m, v, s = mask, val, frozenset(src)
            if not s:
                continue
            # Idempotent reduction by exact provenance cancellation if identical observation arrives
            reduced = False
            while m:
                lsb = m & -m
                if lsb not in basis:
                    basis[lsb] = (m, v, s)  # store below
                    break
                bm, bv, bs = basis[lsb]
                m ^= bm
                v ^= bv
                s = s ^ bs
                if m == 0 and v == 0 and not s:
                    cancelled_duplicates += 1
                    reduced = True
                    break
            else:
                if v != 0:
                    contradictions.append((v, s))
                continue
            if not reduced:
                # Re-insert cleanly using proper tuple (mask, val, src)
                accepted_distinct += 1
        # Clean Gaussian basis representation
        clean_basis: dict[int, tuple[int, int, frozenset[str]]] = {}
        cancelled_duplicates = 0
        contradictions = []
        accepted_distinct = 0
        for mask, val, src in observations:
            m, v, s = mask, val, frozenset(src)
            while m:
                pivot = m & -m
                if pivot not in clean_basis:
                    clean_basis[pivot] = (m, v, s)
                    accepted_distinct += 1
                    break
                bm, bv, bs = clean_basis[pivot]
                m ^= bm
                v ^= bv
                s = s ^ bs
            else:
                if m == 0 and v == 0 and not s:
                    cancelled_duplicates += 1
                elif m == 0 and v != 0:
                    contradictions.append((v, s))
        return dict(
            rank=len(clean_basis),
            basis=clean_basis,
            accepted_distinct=accepted_distinct,
            cancelled_duplicates=cancelled_duplicates,
            contradictions=contradictions,
        )

    @staticmethod
    def grant_step(cash: int, grant: int, cap: int) -> int:
        return min(cap, cash + grant)
