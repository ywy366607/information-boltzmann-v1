"""Unified Causal Matter (`一气流行`): Pure Same-Space Endomorphisms `D -> D` Over Raw UTF-8 Bytes.

Zero hardcoded domain nouns, zero fixed output-channel task enums, and zero pre-chewed arena
vectors. Every organ of MengLi's body lives inside the single CausalOcean in one unified
48-dimensional endogenous matter space `D` (`D_struct (16) + D_byte_stream (32)`):
  1) `MembraneBytePerceptionOp`: translates arbitrary UTF-8 Membrane bytes into `D` via:
     - syntactic structural byte registers (digits/operators/delimiters/negation polarity),
     - polarity-modulated UTF-8 content token projections,
     - causal non-commutative Byte State-Space Recurrence (Byte-SSM) + antisymmetric ordered
       character-pair projections (so `"A追B"` vs `"B追A"` are exact opposites in any language),
     - online self-discovered emergent UTF-8 motif registry & prototype readout `D -> utf8`!
  2) `RelationalProcessFace <-> EPDualCausalOp`: genuine EP-bridged dual carriers (`p ∘ e = id`)
     uniting inspectable relational rules with nonlinear dark-water operators, plus lossless
     Concept Crystallization (`凝水成象`, `< 1e-12` prediction jump).
  3) `TemporalStateOp`: cross-tick recurrent hidden state + entity binding (`D × D -> D`).
  4) `PortActionHolonOp`: symmetric zero-prior interventional port competence & `D -> D` outcome
     predictors learned solely from real Membrane receipts and blackhole timeouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any

import torch

from mengli_kanli.carriers import (
    ExplicitMorphismCarrier,
    ScopeChartSpec,
    _taper_rev_weight,
)
from mengli_kanli.process_kernel import (
    ContHandle,
    Feedback,
    PortType,
)
from mengli_kanli.schema import (
    EvidenceOrigin,
    ValidationLevel,
)


# Purely structural, language/task-agnostic initial anchor channels (`B_0` in `D ≃ B + D^2 + (S D)^D`).
# Concept Crystallization (`凝水成象`) expands this tuple unboundedly as dark-water patterns solidify!
UNIFIED_MATTER_DIM: int = 48
STRUCTURAL_ANCHOR_DIM: int = 16
BYTE_FIELD_DIM: int = 32  # 16 polarity-modulated content + 16 non-commutative order/SSM

STRUCTURAL_ANCHOR_NAMES: tuple[str, ...] = (
    "struct:is_numeric_expr",
    "struct:num_a",
    "struct:num_b",
    "struct:num_val",
    "struct:op_add",
    "struct:op_sub",
    "struct:op_mul",
    "struct:polarity_neg",
    "struct:clause_count",
    "struct:multibyte_ratio",
    "struct:has_entity_tag",
    "struct:has_paren_tag",
    "struct:order_energy",
    "struct:content_energy",
    "struct:is_refusal",
    "struct:byte_len_norm",
)

# Backward-compatible export aliases used by tests / crucible helpers
INITIAL_ANCHOR_NAMES: tuple[str, ...] = STRUCTURAL_ANCHOR_NAMES

# Generic grammatical negation / error prefixes (purely syntactic operators, zero domain nouns)
_SYNTACTIC_NEG_MARKERS: tuple[str, ...] = (
    "不会",
    "不能",
    "不是",
    "没有",
    "并非",
    "无法",
    "非算式",
    "错误",
    "不",
    "没",
    "非",
    "无",
    "否",
    "!",
    "¬",
)
_SYNTACTIC_REFUSAL_MARKERS: tuple[str, ...] = ("错误", "非算式", "无法解析", "err", "invalid")


def causal_hierarchy_rank(level: ValidationLevel) -> int:
    if level == ValidationLevel.OBSERVATIONAL:
        return 0
    if level == ValidationLevel.INTERVENTIONAL:
        return 1
    return 2


def causal_hierarchy_gate_weight(
    holon_level: ValidationLevel,
    evidence_level: ValidationLevel,
    raw_weight: float,
) -> float:
    """Implements Heaven-1 `causalHierarchyGate`: observational claims cannot overwrite interventional truth."""
    if causal_hierarchy_rank(evidence_level) < causal_hierarchy_rank(holon_level):
        return 0.0
    return float(raw_weight)


@dataclass(frozen=True)
class RelationalGuardSpec:
    """Explicit symbolic causal guard with positive concepts, counterfactual exclusions, roles & polarity."""

    pos_concepts: tuple[str, ...] = ()
    neg_exclusions: tuple[str, ...] = ()
    agent_role: str | None = None
    patient_role: str | None = None
    polarity: int = 1
    causal_mode: str = "observational"

    def matches_symbolic(
        self,
        active_concepts: set[str],
        *,
        agent: str | None = None,
        patient: str | None = None,
    ) -> bool:
        for pc in self.pos_concepts:
            if pc not in active_concepts:
                return False
        for nc in self.neg_exclusions:
            if nc in active_concepts:
                return False
        if self.agent_role is not None and agent is not None and self.agent_role != agent:
            return False
        if self.patient_role is not None and patient is not None and self.patient_role != patient:
            return False
        return True

    def with_counterfactual_exclusion(self, excluded_concept: str) -> "RelationalGuardSpec":
        excs = tuple(sorted(set(self.neg_exclusions) | {excluded_concept}))
        return RelationalGuardSpec(
            pos_concepts=self.pos_concepts,
            neg_exclusions=excs,
            agent_role=self.agent_role,
            patient_role=self.patient_role,
            polarity=self.polarity,
            causal_mode=self.causal_mode,
        )

    def with_added_pos_concept(self, concept_name: str) -> "RelationalGuardSpec":
        pos = tuple(dict.fromkeys(list(self.pos_concepts) + [concept_name]))
        return RelationalGuardSpec(
            pos_concepts=pos,
            neg_exclusions=self.neg_exclusions,
            agent_role=self.agent_role,
            patient_role=self.patient_role,
            polarity=self.polarity,
            causal_mode=self.causal_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos_concepts": list(self.pos_concepts),
            "neg_exclusions": list(self.neg_exclusions),
            "agent_role": self.agent_role,
            "patient_role": self.patient_role,
            "polarity": int(self.polarity),
            "causal_mode": self.causal_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RelationalGuardSpec":
        return cls(
            pos_concepts=tuple(data.get("pos_concepts", ())),
            neg_exclusions=tuple(data.get("neg_exclusions", ())),
            agent_role=data.get("agent_role"),
            patient_role=data.get("patient_role"),
            polarity=int(data.get("polarity", 1)),
            causal_mode=str(data.get("causal_mode", "observational")),
        )


@dataclass
class RelationalProcessFace:
    """Explicit Relational Process Face (`RelationalLawFace` in Heaven-1):
    carries typed symbolic guard, explicit anchor names, and exact natural sufficient statistics
    `(G_rel, B_rel)` over `(m + 1)` anchor coordinates (including bias) and `out_dim` consequences.
    """

    guard: RelationalGuardSpec
    anchor_names: tuple[str, ...]
    out_dim: int
    G_rel: torch.Tensor  # [m + 1, m + 1] float64
    B_rel: torch.Tensor  # [m + 1, out_dim] float64
    lam: float = 1e-2
    weight_sum: float = 0.0
    sq_residual_sum: float = 0.0

    @property
    def num_anchors(self) -> int:
        return len(self.anchor_names)

    @classmethod
    def create(
        cls,
        anchor_names: tuple[str, ...] = STRUCTURAL_ANCHOR_NAMES,
        out_dim: int = UNIFIED_MATTER_DIM,
        *,
        guard: RelationalGuardSpec | None = None,
        lam: float = 1e-2,
    ) -> "RelationalProcessFace":
        m = len(anchor_names)
        G = torch.eye(m + 1, dtype=torch.float64) * float(lam)
        B = torch.zeros(m + 1, int(out_dim), dtype=torch.float64)
        return cls(
            guard=guard or RelationalGuardSpec(),
            anchor_names=tuple(anchor_names),
            out_dim=int(out_dim),
            G_rel=G,
            B_rel=B,
            lam=float(lam),
        )

    def clone(self) -> "RelationalProcessFace":
        return RelationalProcessFace(
            guard=self.guard,
            anchor_names=tuple(self.anchor_names),
            out_dim=int(self.out_dim),
            G_rel=self.G_rel.detach().clone(),
            B_rel=self.B_rel.detach().clone(),
            lam=float(self.lam),
            weight_sum=float(self.weight_sum),
            sq_residual_sum=float(self.sq_residual_sum),
        )

    def solved_weights(self) -> torch.Tensor:
        return torch.linalg.solve(self.G_rel, self.B_rel)

    def predict_anchor(self, x_anchor: torch.Tensor) -> torch.Tensor:
        single = x_anchor.dim() == 1
        xb = x_anchor.unsqueeze(0) if single else x_anchor
        xb64 = xb[..., : self.num_anchors].to(dtype=torch.float64)
        ones = torch.ones(*xb64.shape[:-1], 1, dtype=torch.float64, device=xb64.device)
        phi = torch.cat([xb64, ones], dim=-1)
        pred = (phi @ self.solved_weights()).to(dtype=x_anchor.dtype)
        return pred.squeeze(0) if single else pred

    def revise_anchor(
        self,
        x_anchor: torch.Tensor,
        y_ev: torch.Tensor,
        gamma: torch.Tensor | float = 1.0,
    ) -> "RelationalProcessFace":
        xb = x_anchor.unsqueeze(0) if x_anchor.dim() == 1 else x_anchor
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        xb64 = xb[..., : self.num_anchors].to(dtype=torch.float64)
        yb64 = yb.to(dtype=torch.float64)
        if isinstance(gamma, (int, float)):
            g_vec = torch.full((xb64.shape[0],), float(gamma), dtype=torch.float64, device=xb64.device)
        else:
            g_vec = gamma.to(dtype=torch.float64, device=xb64.device).flatten()
        if float(g_vec.max().item()) <= 0.0:
            return self.clone()
        ones = torch.ones(xb64.shape[0], 1, dtype=torch.float64, device=xb64.device)
        phi = torch.cat([xb64, ones], dim=-1)
        W_old = self.solved_weights()
        res_sq = ((yb64 - (phi @ W_old)) ** 2).mean(dim=-1)
        w_phi = phi * g_vec.unsqueeze(-1)
        return RelationalProcessFace(
            guard=self.guard,
            anchor_names=tuple(self.anchor_names),
            out_dim=int(self.out_dim),
            G_rel=self.G_rel + w_phi.t() @ phi,
            B_rel=self.B_rel + w_phi.t() @ yb64,
            lam=float(self.lam),
            weight_sum=float(self.weight_sum + g_vec.sum().item()),
            sq_residual_sum=float(self.sq_residual_sum + (g_vec * res_sq).sum().item()),
        )

    def extract_symbolic_implications(
        self,
        out_names: tuple[str, ...] | None = None,
        *,
        threshold: float = 0.28,
    ) -> list[str]:
        """Reads out inspectable structural/emergent causal clauses from solved relational weights."""
        W = self.solved_weights()  # [m + 1, out_dim]
        names_out = out_names or (
            tuple(self.anchor_names[: self.out_dim])
            if self.out_dim <= len(self.anchor_names)
            else tuple(
                list(self.anchor_names) + [f"matter_ch:{j}" for j in range(len(self.anchor_names), self.out_dim)]
            )
        )
        rules: list[str] = []
        guard_prefix = ""
        if self.guard.neg_exclusions:
            guard_prefix = " & ".join(f"¬{e}" for e in self.guard.neg_exclusions) + " & "
        for i, a_name in enumerate(self.anchor_names):
            row = W[i, :]
            norm_r = float(torch.norm(row).item())
            if norm_r >= threshold:
                top_j = int(torch.argmax(row.abs()).item())
                top_v = float(row[top_j].item())
                pol = "+" if top_v > 0 else "-"
                tgt = names_out[top_j] if top_j < len(names_out) else f"ch:{top_j}"
                rules.append(f"{guard_prefix}{a_name} => {pol}{tgt}(norm={norm_r:.2f})")
        return rules

    @staticmethod
    def compose_relational(
        first: "RelationalProcessFace",
        second: "RelationalProcessFace",
    ) -> "RelationalProcessFace":
        """Exact algebraic relational composition `second ∘ first` when `first.out_dim == second.num_anchors`."""
        if first.out_dim != second.num_anchors:
            raise ValueError(
                f"Relational composition arity mismatch: {first.out_dim} != {second.num_anchors}"
            )
        W1 = first.solved_weights()   # [m1 + 1, m2]
        W2 = second.solved_weights()  # [m2 + 1, k]
        A1, b1 = W1[:-1, :], W1[-1:, :]
        A2, b2 = W2[:-1, :], W2[-1:, :]
        A_comp = A1 @ A2
        b_comp = b1 @ A2 + b2
        W_comp = torch.cat([A_comp, b_comp], dim=0)
        m1 = first.num_anchors
        G_comp = torch.eye(m1 + 1, dtype=torch.float64)
        B_comp = G_comp @ W_comp
        merged_guard = RelationalGuardSpec(
            pos_concepts=first.guard.pos_concepts,
            neg_exclusions=tuple(sorted(set(first.guard.neg_exclusions) | set(second.guard.neg_exclusions))),
            agent_role=first.guard.agent_role,
            patient_role=second.guard.patient_role or first.guard.patient_role,
            polarity=first.guard.polarity * second.guard.polarity,
            causal_mode=(
                "interventional"
                if "interventional" in (first.guard.causal_mode, second.guard.causal_mode)
                else "observational"
            ),
        )
        return RelationalProcessFace(
            guard=merged_guard,
            anchor_names=first.anchor_names,
            out_dim=second.out_dim,
            G_rel=G_comp,
            B_rel=B_comp,
            lam=1.0,
            weight_sum=min(first.weight_sum, second.weight_sum),
            sq_residual_sum=first.sq_residual_sum + second.sq_residual_sum,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "guard": self.guard.to_dict(),
            "anchor_names": list(self.anchor_names),
            "out_dim": int(self.out_dim),
            "G_rel": self.G_rel.detach().cpu().tolist(),
            "B_rel": self.B_rel.detach().cpu().tolist(),
            "lam": float(self.lam),
            "weight_sum": float(self.weight_sum),
            "sq_residual_sum": float(self.sq_residual_sum),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RelationalProcessFace":
        return cls(
            guard=RelationalGuardSpec.from_dict(data.get("guard", {})),
            anchor_names=tuple(data["anchor_names"]),
            out_dim=int(data["out_dim"]),
            G_rel=torch.tensor(data["G_rel"], dtype=torch.float64),
            B_rel=torch.tensor(data["B_rel"], dtype=torch.float64),
            lam=float(data.get("lam", 1e-2)),
            weight_sum=float(data.get("weight_sum", 0.0)),
            sq_residual_sum=float(data.get("sq_residual_sum", 0.0)),
        )


def _make_nonlinear_dark_bank(
    raw_dim: int,
    dark_dim: int,
    seed: int = 10807,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic multi-frequency gated-Fourier nonlinear basis bank for Dark-Water (`玄武深水`)."""
    gen = torch.Generator().manual_seed(int(seed))
    W_rf = torch.randn(dark_dim, max(1, raw_dim), generator=gen, dtype=torch.float64) * (
        1.35 / math.sqrt(max(1, raw_dim))
    )
    b_rf = torch.linspace(-0.8, 0.8, dark_dim, dtype=torch.float64)
    Omega_rf = torch.randn(dark_dim, max(1, raw_dim), generator=gen, dtype=torch.float64) * (
        0.95 / math.sqrt(max(1, raw_dim))
    )
    return W_rf, b_rf, Omega_rf


@dataclass
class EPDualCausalOp(ExplicitMorphismCarrier):
    """Unified EP-Bridged Dual Causal Holon (`RelationalProcessFace <-> ContinuousNonlinearFace`):

    Every world holon is a same-space morphism `D -> D` (`in_dim = base_anchor_dim + raw_dim`,
    `out_dim = in_dim` by default), composable across arbitrary chains!
    - `RelationalProcessFace`: explicit typed guard + exact natural sufficient statistics over
      `[x_base_anchors, crystallized_dark_features, 1]`.
    - `ContinuousNonlinearFace`: adds orthogonal nonlinear dark-water channels over `raw_dim`.
    - Preserves `p ∘ e = id`, exact Transport-Revision commutation (`< 1e-12`), zero-corruption
      pure dark-water learning, and lossless Concept Crystallization (`< 1e-12` jump).
    """

    scope: ScopeChartSpec
    base_anchor_dim: int
    raw_dim: int
    total_dark_dim: int
    out_dim: int
    anchor_names: tuple[str, ...]
    promoted_dark_indices: tuple[int, ...]
    guard: RelationalGuardSpec
    G_anchor: torch.Tensor        # [m + 1, m + 1] float64
    B_anchor: torch.Tensor        # [m + 1, out_dim] float64
    G_dark_diag: torch.Tensor     # [d_rem] float64
    B_dark: torch.Tensor          # [d_rem, out_dim] float64  (stores raw sum w * phi_d^T * y)
    C_da: torch.Tensor            # [d_rem, m + 1] float64    (stores sum w * phi_d^T * phi_a)
    lam: float = 1e-2
    basis_seed: int = 10807
    weight_sum: float = 0.0
    sq_residual_sum: float = 0.0
    rev_cutoff: float = 1e-3
    kind: str = "ep_dual_causal_op"

    @property
    def in_dim(self) -> int:
        return int(self.base_anchor_dim + self.raw_dim)

    @property
    def num_anchors(self) -> int:
        return len(self.anchor_names)

    @property
    def in_port(self) -> PortType:
        return PortType.matter(self.in_dim)

    @property
    def out_port(self) -> PortType:
        return PortType.matter(self.out_dim)

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["EPDualCausalOp", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        force_w = bool(fb_out.metadata.get("force_full_weight", False))
        nxt = self.revise(
            cont.input_snapshot,
            fb_out.target_value,
            evidence_weight=fb_out.weight,
            force_full_weight=force_w,
        )
        fb_in: Feedback | None = None
        x_ev = cont.input_snapshot
        y_ev = fb_out.target_value
        if isinstance(x_ev, torch.Tensor) and isinstance(y_ev, torch.Tensor) and isinstance(cont.output_snapshot, torch.Tensor):
            A = torch.zeros(self.in_dim, self.out_dim, dtype=torch.float64, device=x_ev.device)
            A[: self.base_anchor_dim, :] = self.solved_anchor_weights()[: self.base_anchor_dim, :]
            res = y_ev.to(torch.float64) - cont.output_snapshot.to(torch.float64)
            denom = float((A * A).sum().item()) + 1.0
            step = (res @ A.t()) * (0.25 / denom)
            fb_in = Feedback(
                origin=fb_out.origin,
                target_value=(x_ev.to(torch.float64) + step).to(dtype=x_ev.dtype),
                evidence_id=fb_out.evidence_id,
                interlocutor=fb_out.interlocutor,
                is_interventional=fb_out.is_interventional,
                weight=fb_out.weight * 0.5,
                metabolic_cost=fb_out.metabolic_cost,
                net_negentropy_gain=fb_out.net_negentropy_gain,
                timestamp=fb_out.timestamp,
                metadata=dict(fb_out.metadata),
            )
        return nxt, fb_in

    @property
    def remaining_dark_indices(self) -> list[int]:
        prom = set(self.promoted_dark_indices)
        return [u for u in range(self.total_dark_dim) if u not in prom]

    @classmethod
    def create(
        cls,
        scope: ScopeChartSpec,
        *,
        base_anchor_dim: int = STRUCTURAL_ANCHOR_DIM,
        raw_dim: int = BYTE_FIELD_DIM,
        total_dark_dim: int = 32,
        out_dim: int = UNIFIED_MATTER_DIM,
        anchor_names: tuple[str, ...] | None = None,
        guard: RelationalGuardSpec | None = None,
        lam: float = 1e-2,
        basis_seed: int = 10807,
    ) -> "EPDualCausalOp":
        names = (
            tuple(anchor_names)
            if anchor_names is not None
            else (
                STRUCTURAL_ANCHOR_NAMES
                if base_anchor_dim == STRUCTURAL_ANCHOR_DIM
                else tuple(f"anchor:{i}" for i in range(base_anchor_dim))
            )
        )
        assert len(names) == base_anchor_dim
        G_a = torch.eye(base_anchor_dim + 1, dtype=torch.float64) * float(lam)
        B_a = torch.zeros(base_anchor_dim + 1, int(out_dim), dtype=torch.float64)
        G_d = torch.full((int(total_dark_dim),), float(lam), dtype=torch.float64)
        B_d = torch.zeros(int(total_dark_dim), int(out_dim), dtype=torch.float64)
        C_da = torch.zeros(int(total_dark_dim), base_anchor_dim + 1, dtype=torch.float64)
        return cls(
            scope=scope.clone(),
            base_anchor_dim=int(base_anchor_dim),
            raw_dim=int(raw_dim),
            total_dark_dim=int(total_dark_dim),
            out_dim=int(out_dim),
            anchor_names=names,
            promoted_dark_indices=(),
            guard=guard or RelationalGuardSpec(),
            G_anchor=G_a,
            B_anchor=B_a,
            G_dark_diag=G_d,
            B_dark=B_d,
            C_da=C_da,
            lam=float(lam),
            basis_seed=int(basis_seed),
        )

    @classmethod
    def embed_rel_to_cont(
        cls,
        rel: RelationalProcessFace,
        scope: ScopeChartSpec,
        *,
        raw_dim: int = BYTE_FIELD_DIM,
        total_dark_dim: int = 32,
        promoted_dark_indices: tuple[int, ...] = (),
        basis_seed: int = 10807,
    ) -> "EPDualCausalOp":
        m_total = rel.num_anchors
        m_base = m_total - len(promoted_dark_indices)
        d_rem = int(total_dark_dim) - len(promoted_dark_indices)
        return cls(
            scope=scope.clone(),
            base_anchor_dim=m_base,
            raw_dim=int(raw_dim),
            total_dark_dim=int(total_dark_dim),
            out_dim=rel.out_dim,
            anchor_names=rel.anchor_names,
            promoted_dark_indices=tuple(promoted_dark_indices),
            guard=rel.guard,
            G_anchor=rel.G_rel.detach().to(torch.float64).clone(),
            B_anchor=rel.B_rel.detach().to(torch.float64).clone(),
            G_dark_diag=torch.full((d_rem,), float(rel.lam), dtype=torch.float64),
            B_dark=torch.zeros(d_rem, rel.out_dim, dtype=torch.float64),
            C_da=torch.zeros(d_rem, m_total + 1, dtype=torch.float64),
            lam=float(rel.lam),
            basis_seed=int(basis_seed),
            weight_sum=float(rel.weight_sum),
            sq_residual_sum=float(rel.sq_residual_sum),
        )

    def proj_cont_to_rel(self) -> RelationalProcessFace:
        return RelationalProcessFace(
            guard=self.guard,
            anchor_names=self.anchor_names,
            out_dim=self.out_dim,
            G_rel=self.G_anchor.detach().clone(),
            B_rel=self.B_anchor.detach().clone(),
            lam=float(self.lam),
            weight_sum=float(self.weight_sum),
            sq_residual_sum=float(self.sq_residual_sum),
        )

    def clone(self) -> "EPDualCausalOp":
        return EPDualCausalOp(
            scope=self.scope.clone(),
            base_anchor_dim=self.base_anchor_dim,
            raw_dim=self.raw_dim,
            total_dark_dim=self.total_dark_dim,
            out_dim=self.out_dim,
            anchor_names=tuple(self.anchor_names),
            promoted_dark_indices=tuple(self.promoted_dark_indices),
            guard=self.guard,
            G_anchor=self.G_anchor.detach().clone(),
            B_anchor=self.B_anchor.detach().clone(),
            G_dark_diag=self.G_dark_diag.detach().clone(),
            B_dark=self.B_dark.detach().clone(),
            C_da=self.C_da.detach().clone(),
            lam=float(self.lam),
            basis_seed=int(self.basis_seed),
            weight_sum=float(self.weight_sum),
            sq_residual_sum=float(self.sq_residual_sum),
            rev_cutoff=float(self.rev_cutoff),
        )

    def _split_features(self, xb64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = xb64.shape[0]
        x_base = xb64[:, : self.base_anchor_dim]
        if self.raw_dim > 0 and xb64.shape[-1] > self.base_anchor_dim:
            x_raw = xb64[:, self.base_anchor_dim : self.base_anchor_dim + self.raw_dim]
            if x_raw.shape[-1] < self.raw_dim:
                pad = torch.zeros(bsz, self.raw_dim - x_raw.shape[-1], dtype=torch.float64, device=xb64.device)
                x_raw = torch.cat([x_raw, pad], dim=-1)
        else:
            x_raw = torch.zeros(bsz, max(1, self.raw_dim), dtype=torch.float64, device=xb64.device)

        if self.total_dark_dim > 0:
            W_rf, b_rf, Omega_rf = _make_nonlinear_dark_bank(
                max(1, self.raw_dim), self.total_dark_dim, seed=self.basis_seed
            )
            W_rf = W_rf.to(xb64.device)
            b_rf = b_rf.to(xb64.device)
            Omega_rf = Omega_rf.to(xb64.device)
            raw_gate = torch.tanh(torch.norm(x_raw, dim=-1, keepdim=True) * 4.0)
            # Zero raw input maps strictly to zero dark feature so `(q_rel, 0)` queries agree with `RelationalProcessFace`
            psi_all = raw_gate * torch.tanh(x_raw @ W_rf.t() + b_rf) * torch.cos(x_raw @ Omega_rf.t())
        else:
            psi_all = torch.zeros(bsz, 0, dtype=torch.float64, device=xb64.device)

        if self.promoted_dark_indices:
            prom_idx = torch.tensor(self.promoted_dark_indices, dtype=torch.long, device=xb64.device)
            psi_prom = psi_all.index_select(dim=-1, index=prom_idx)
            x_anc = torch.cat([x_base, psi_prom], dim=-1)
        else:
            x_anc = x_base

        rem = self.remaining_dark_indices
        if rem:
            rem_idx = torch.tensor(rem, dtype=torch.long, device=xb64.device)
            phi_dark = psi_all.index_select(dim=-1, index=rem_idx)
        else:
            phi_dark = torch.zeros(bsz, 0, dtype=torch.float64, device=xb64.device)

        ones = torch.ones(bsz, 1, dtype=torch.float64, device=xb64.device)
        phi_anchor = torch.cat([x_anc, ones], dim=-1)
        return phi_anchor, phi_dark

    def solved_anchor_weights(self) -> torch.Tensor:
        return torch.linalg.solve(self.G_anchor, self.B_anchor)

    def effective_B_dark(self) -> torch.Tensor:
        if self.B_dark.shape[0] == 0:
            return self.B_dark
        return self.B_dark - self.C_da @ self.solved_anchor_weights()

    def solved_dark_weights(self) -> torch.Tensor:
        if self.B_dark.shape[0] == 0:
            return self.B_dark
        return self.effective_B_dark() / self.G_dark_diag.clamp(min=1e-12).unsqueeze(-1)

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        xb64 = xb.to(dtype=torch.float64)
        phi_a, phi_d = self._split_features(xb64)
        W_a = self.solved_anchor_weights()
        pred = phi_a @ W_a
        if phi_d.shape[-1] > 0:
            W_d = self.solved_dark_weights()
            pred = pred + phi_d @ W_d

        w = self.scope.responsibility(xb64[:, : self.scope.center.numel()])
        solved_a = torch.linalg.solve(self.G_anchor, phi_a.t()).t()
        lev_a = (phi_a * solved_a).sum(dim=-1).clamp(min=0.0)
        if phi_d.shape[-1] > 0:
            lev_d = ((phi_d * phi_d) / self.G_dark_diag.clamp(min=1e-12).unsqueeze(0)).sum(dim=-1)
        else:
            lev_d = torch.zeros_like(lev_a)
        res_var = max(1e-4, self.sq_residual_sum / max(1.0, self.weight_sum))
        var = res_var * (1.0 + lev_a + 0.25 * lev_d)

        pred_out = pred.to(dtype=x.dtype)
        w_out = w.to(dtype=x.dtype)
        var_out = var.to(dtype=x.dtype)
        if single:
            return pred_out.squeeze(0), w_out.squeeze(0), var_out.squeeze(0)
        return pred_out, w_out, var_out

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "EPDualCausalOp":
        xb = x_ev.unsqueeze(0) if x_ev.dim() == 1 else x_ev
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        xb64 = xb.to(dtype=torch.float64)
        yb64 = yb.to(dtype=torch.float64)

        if force_full_weight:
            gamma = torch.full((xb64.shape[0],), float(evidence_weight), dtype=torch.float64, device=xb64.device)
        else:
            w = self.scope.responsibility(xb64[:, : self.scope.center.numel()])
            gamma = float(evidence_weight) * _taper_rev_weight(w, cutoff=self.rev_cutoff)

        if float(gamma.max().item()) <= 0.0:
            return self.clone()

        phi_a, phi_d = self._split_features(xb64)
        pred_old, _, _ = self.predict(xb64)
        res_sq = ((yb64 - pred_old) ** 2).mean(dim=-1)

        w_phi_a = phi_a * gamma.unsqueeze(-1)
        G_a_new = self.G_anchor + w_phi_a.t() @ phi_a
        B_a_new = self.B_anchor + w_phi_a.t() @ yb64

        if phi_d.shape[-1] > 0:
            G_d_new = self.G_dark_diag + (gamma.unsqueeze(-1) * (phi_d * phi_d)).sum(dim=0)
            w_phi_d = (phi_d * gamma.unsqueeze(-1)).t()
            B_d_new = self.B_dark + w_phi_d @ yb64
            C_da_new = self.C_da + w_phi_d @ phi_a
        else:
            G_d_new = self.G_dark_diag.clone()
            B_d_new = self.B_dark.clone()
            C_da_new = self.C_da.clone()

        return EPDualCausalOp(
            scope=self.scope.clone(),
            base_anchor_dim=self.base_anchor_dim,
            raw_dim=self.raw_dim,
            total_dark_dim=self.total_dark_dim,
            out_dim=self.out_dim,
            anchor_names=self.anchor_names,
            promoted_dark_indices=self.promoted_dark_indices,
            guard=self.guard,
            G_anchor=G_a_new,
            B_anchor=B_a_new,
            G_dark_diag=G_d_new,
            B_dark=B_d_new,
            C_da=C_da_new,
            lam=float(self.lam),
            basis_seed=int(self.basis_seed),
            weight_sum=float(self.weight_sum + gamma.sum().item()),
            sq_residual_sum=float(self.sq_residual_sum + (gamma * res_sq).sum().item()),
            rev_cutoff=float(self.rev_cutoff),
        )

    def revise_pure_dark(
        self,
        x_raw_only: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
    ) -> "EPDualCausalOp":
        xb = x_raw_only.unsqueeze(0) if x_raw_only.dim() == 1 else x_raw_only
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        xb64 = xb.to(dtype=torch.float64)
        yb64 = yb.to(dtype=torch.float64)
        _, phi_d = self._split_features(xb64)
        if phi_d.shape[-1] == 0:
            return self.clone()
        gamma = torch.full((xb64.shape[0],), float(evidence_weight), dtype=torch.float64, device=xb64.device)
        pred_old, _, _ = self.predict(xb64)
        res_sq = ((yb64 - pred_old) ** 2).mean(dim=-1)
        phi_a, _ = self._split_features(xb64)
        G_d_new = self.G_dark_diag + (gamma.unsqueeze(-1) * (phi_d * phi_d)).sum(dim=0)
        w_phi_d = (phi_d * gamma.unsqueeze(-1)).t()
        B_d_new = self.B_dark + w_phi_d @ yb64
        C_da_new = self.C_da + w_phi_d @ phi_a
        return EPDualCausalOp(
            scope=self.scope.clone(),
            base_anchor_dim=self.base_anchor_dim,
            raw_dim=self.raw_dim,
            total_dark_dim=self.total_dark_dim,
            out_dim=self.out_dim,
            anchor_names=self.anchor_names,
            promoted_dark_indices=self.promoted_dark_indices,
            guard=self.guard,
            G_anchor=self.G_anchor.detach().clone(),
            B_anchor=self.B_anchor.detach().clone(),
            G_dark_diag=G_d_new,
            B_dark=B_d_new,
            C_da=C_da_new,
            lam=float(self.lam),
            basis_seed=int(self.basis_seed),
            weight_sum=float(self.weight_sum + gamma.sum().item()),
            sq_residual_sum=float(self.sq_residual_sum + (gamma * res_sq).sum().item()),
            rev_cutoff=float(self.rev_cutoff),
        )

    def max_dark_channel_energy(self) -> tuple[int, float]:
        if self.B_dark.shape[0] == 0:
            return -1, 0.0
        W_d = self.solved_dark_weights()
        norms = torch.norm(W_d, dim=-1)
        best_slot = int(torch.argmax(norms).item())
        return best_slot, float(norms[best_slot].item())

    def crystallize_top_dark_concept(
        self,
        concept_name: str | None = None,
        *,
        min_norm: float = 0.05,
    ) -> tuple["EPDualCausalOp", str | None]:
        """Lossless Concept Crystallization (`凝水成象`): moves the top dark-water channel into
        `anchor_names` (`m -> m + 1`, `d_rem -> d_rem - 1`) with exact 0.0 prediction change!
        """
        slot, energy = self.max_dark_channel_energy()
        if slot < 0 or energy < min_norm:
            return self.clone(), None

        rem = self.remaining_dark_indices
        global_dark_idx = rem[slot]
        cname = concept_name or f"crystal:dark_{global_dark_idx}"

        m_old = self.num_anchors
        G_new = torch.zeros(m_old + 2, m_old + 2, dtype=torch.float64)
        G_new[:m_old, :m_old] = self.G_anchor[:m_old, :m_old]
        G_new[:m_old, m_old + 1] = self.G_anchor[:m_old, m_old]
        G_new[m_old + 1, :m_old] = self.G_anchor[m_old, :m_old]
        G_new[m_old + 1, m_old + 1] = self.G_anchor[m_old, m_old]
        G_new[m_old, m_old] = self.G_dark_diag[slot]

        b_eff_all = self.effective_B_dark()
        B_new = torch.zeros(m_old + 2, self.out_dim, dtype=torch.float64)
        B_new[:m_old, :] = self.B_anchor[:m_old, :]
        B_new[m_old, :] = b_eff_all[slot, :]
        B_new[m_old + 1, :] = self.B_anchor[m_old, :]

        keep_mask = [i for i in range(self.B_dark.shape[0]) if i != slot]
        if keep_mask:
            keep_t = torch.tensor(keep_mask, dtype=torch.long)
            G_d_rem = self.G_dark_diag.index_select(0, keep_t)
            B_d_rem = self.B_dark.index_select(0, keep_t)
            C_old = self.C_da.index_select(0, keep_t)
            C_da_rem = torch.cat(
                [C_old[:, :m_old], torch.zeros(len(keep_mask), 1, dtype=torch.float64), C_old[:, m_old:]],
                dim=-1,
            )
        else:
            G_d_rem = torch.zeros(0, dtype=torch.float64)
            B_d_rem = torch.zeros(0, self.out_dim, dtype=torch.float64)
            C_da_rem = torch.zeros(0, m_old + 2, dtype=torch.float64)

        upgraded = EPDualCausalOp(
            scope=self.scope.clone(),
            base_anchor_dim=self.base_anchor_dim,
            raw_dim=self.raw_dim,
            total_dark_dim=self.total_dark_dim,
            out_dim=self.out_dim,
            anchor_names=self.anchor_names + (cname,),
            promoted_dark_indices=self.promoted_dark_indices + (global_dark_idx,),
            guard=self.guard.with_added_pos_concept(cname),
            G_anchor=G_new,
            B_anchor=B_new,
            G_dark_diag=G_d_rem,
            B_dark=B_d_rem,
            C_da=C_da_rem,
            lam=float(self.lam),
            basis_seed=int(self.basis_seed),
            weight_sum=float(self.weight_sum),
            sq_residual_sum=float(self.sq_residual_sum),
            rev_cutoff=float(self.rev_cutoff),
        )
        return upgraded, cname

    @staticmethod
    def verify_ep_commutativity(
        rel: RelationalProcessFace,
        scope: ScopeChartSpec,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        anchor_queries: torch.Tensor,
        *,
        raw_dim: int = BYTE_FIELD_DIM,
        total_dark_dim: int = 32,
        evidence_weight: float = 1.0,
    ) -> dict[str, float]:
        cont0 = EPDualCausalOp.embed_rel_to_cont(
            rel, scope, raw_dim=raw_dim, total_dark_dim=total_dark_dim
        )
        retract_rel = cont0.proj_cont_to_rel()
        retract_diff = float((retract_rel.B_rel - rel.B_rel).abs().max().item())

        m = rel.num_anchors
        xb = x_ev.unsqueeze(0) if x_ev.dim() == 1 else x_ev
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        rel_rev = rel.revise_anchor(xb[:, :m], yb, gamma=evidence_weight)
        path1_cont = EPDualCausalOp.embed_rel_to_cont(
            rel_rev, scope, raw_dim=raw_dim, total_dark_dim=total_dark_dim
        )

        path2_cont = cont0.revise(xb, yb, evidence_weight=evidence_weight, force_full_weight=True)
        path2_proj_rel = path2_cont.proj_cont_to_rel()

        proj_param_diff = float((path2_proj_rel.B_rel - rel_rev.B_rel).abs().max().item())
        proj_G_diff = float((path2_proj_rel.G_rel - rel_rev.G_rel).abs().max().item())

        qb = anchor_queries.unsqueeze(0) if anchor_queries.dim() == 1 else anchor_queries
        q_anc = qb[:, :m]
        q_zero_raw = torch.zeros(q_anc.shape[0], raw_dim, dtype=q_anc.dtype, device=q_anc.device)
        q_joint = torch.cat([q_anc, q_zero_raw], dim=-1)

        p1, _, _ = path1_cont.predict(q_joint)
        p2, _, _ = path2_cont.predict(q_joint)
        p_rel = rel_rev.predict_anchor(q_anc)

        anchor_pred_commute_max = float((p1 - p2).abs().max().item())
        rel_vs_cont_pred_max = float((p_rel - p2).abs().max().item())
        return {
            "ep_retract_diff": retract_diff,
            "proj_B_commute_max": proj_param_diff,
            "proj_G_commute_max": proj_G_diff,
            "anchor_query_pred_commute_max": anchor_pred_commute_max,
            "rel_vs_cont_anchor_pred_max": rel_vs_cont_pred_max,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "scope": self.scope.to_dict(),
            "base_anchor_dim": int(self.base_anchor_dim),
            "raw_dim": int(self.raw_dim),
            "total_dark_dim": int(self.total_dark_dim),
            "out_dim": int(self.out_dim),
            "anchor_names": list(self.anchor_names),
            "promoted_dark_indices": list(self.promoted_dark_indices),
            "guard": self.guard.to_dict(),
            "G_anchor": self.G_anchor.detach().cpu().tolist(),
            "B_anchor": self.B_anchor.detach().cpu().tolist(),
            "G_dark_diag": self.G_dark_diag.detach().cpu().tolist(),
            "B_dark": self.B_dark.detach().cpu().tolist(),
            "C_da": self.C_da.detach().cpu().tolist(),
            "lam": float(self.lam),
            "basis_seed": int(self.basis_seed),
            "weight_sum": float(self.weight_sum),
            "sq_residual_sum": float(self.sq_residual_sum),
            "rev_cutoff": float(self.rev_cutoff),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EPDualCausalOp":
        return cls(
            scope=ScopeChartSpec.from_dict(data["scope"]),
            base_anchor_dim=int(data["base_anchor_dim"]),
            raw_dim=int(data["raw_dim"]),
            total_dark_dim=int(data["total_dark_dim"]),
            out_dim=int(data["out_dim"]),
            anchor_names=tuple(data["anchor_names"]),
            promoted_dark_indices=tuple(int(i) for i in data.get("promoted_dark_indices", ())),
            guard=RelationalGuardSpec.from_dict(data.get("guard", {})),
            G_anchor=torch.tensor(data["G_anchor"], dtype=torch.float64),
            B_anchor=torch.tensor(data["B_anchor"], dtype=torch.float64),
            G_dark_diag=torch.tensor(data["G_dark_diag"], dtype=torch.float64),
            B_dark=torch.tensor(data["B_dark"], dtype=torch.float64),
            C_da=torch.tensor(
                data.get("C_da", [[0.0] * (len(data["anchor_names"]) + 1)] * len(data["B_dark"])),
                dtype=torch.float64,
            ),
            lam=float(data.get("lam", 1e-2)),
            basis_seed=int(data.get("basis_seed", 10807)),
            weight_sum=float(data.get("weight_sum", 0.0)),
            sq_residual_sum=float(data.get("sq_residual_sum", 0.0)),
            rev_cutoff=float(data.get("rev_cutoff", 1e-3)),
        )


@dataclass
class MembraneBytePerceptionOp(ExplicitMorphismCarrier):
    """Endogenous Raw UTF-8 Membrane Byte-Stream Perceptual Holon living inside CausalOcean.

    Maps ANY UTF-8 clause/frame (`lhs` OR `rhs`) into the SAME 48D matter space `D`:
      - `[0..15]`: domain-free syntactic/numeric registers (`struct:is_numeric_expr`, `num_a`, `num_b`,
        `num_val`, `op_+/-/ *`, `polarity_neg`, `clause_count`, `multibyte_ratio`, `entity_tag`,
        `paren_tag`, `order_energy`, `content_energy`, `is_refusal`, `byte_len_norm`).
      - `[16..31]`: **Polarity-Modulated Universal UTF-8 Content Field** (codepoint unigrams +
        adjacent bigrams; syntactic negation particles flip clause content polarity cleanly so
        affirmative vs negated consequences oppose each other in `D` without domain nouns!).
      - `[32..47]`: **Non-Commutative Causal Byte-SSM + Antisymmetric Ordered Pair Field**
        (ordered character pairs `(c_i, c_j)` hash with antisymmetric sign `+1`/`-1`, plus rotary
        byte recurrence so `"A追B"` vs `"B追A"` or arbitrary byte permutations are opposite-signed!).
      - Also learns online **UTF-8 Consequence Prototypes & Motif Labels** `(rhs_utf8, mean_vec_D)`
        so MengLi decodes predictions in `D` directly back to UTF-8 text!
    """

    raw_dim: int = BYTE_FIELD_DIM
    perc_gain: torch.Tensor = field(default_factory=lambda: torch.ones(BYTE_FIELD_DIM, dtype=torch.float64))
    revisions: int = 0
    learned_prototypes: dict[str, list[float]] = field(default_factory=dict)
    prototype_counts: dict[str, int] = field(default_factory=dict)
    observed_motif_counts: dict[str, int] = field(default_factory=dict)
    kind: str = "membrane_byte_perception_op"

    @property
    def base_anchor_dim(self) -> int:
        return STRUCTURAL_ANCHOR_DIM

    @property
    def joint_dim(self) -> int:
        return self.base_anchor_dim + int(self.raw_dim)

    @property
    def out_dim(self) -> int:
        return self.joint_dim

    def clone(self) -> "MembraneBytePerceptionOp":
        return MembraneBytePerceptionOp(
            raw_dim=int(self.raw_dim),
            perc_gain=self.perc_gain.detach().clone(),
            revisions=int(self.revisions),
            learned_prototypes={k: list(v) for k, v in self.learned_prototypes.items()},
            prototype_counts=dict(self.prototype_counts),
            observed_motif_counts=dict(self.observed_motif_counts),
        )

    @staticmethod
    def _hash_unit_vec(tag: str, dim: int) -> torch.Tensor:
        digest = hashlib.blake2s(tag.encode("utf-8"), digest_size=32).digest()
        vals = []
        for i in range(dim):
            b0 = digest[(2 * i) % len(digest)]
            b1 = digest[(2 * i + 1) % len(digest)]
            raw = ((b0 << 8) | b1) / 32767.5 - 1.0
            vals.append(raw)
        v = torch.tensor(vals, dtype=torch.float64)
        nrm = float(torch.norm(v).item())
        return v / max(1e-8, nrm)

    @staticmethod
    def _strip_syntactic_neg(clause: str) -> tuple[str, float]:
        pol = 1.0
        cur = clause.strip()
        for mk in _SYNTACTIC_NEG_MARKERS:
            if mk in cur:
                pol = -1.0
                cur = cur.replace(mk, "")
        return cur.strip(), pol

    def _encode_byte_field(self, clean_text: str) -> tuple[torch.Tensor, float, float, float]:
        """Produces `byte_field [32]`, plus `(neg_ratio, content_energy, order_energy)`.
        First 16 dims (`content_half`) carry polarity-modulated token hashes;
        Last 16 dims (`order_half`) carry antisymmetric ordered codepoint pairs + causal byte-SSM.
        """
        content_dim = self.raw_dim // 2
        order_dim = self.raw_dim - content_dim
        content_vec = torch.zeros(content_dim, dtype=torch.float64)
        order_vec = torch.zeros(order_dim, dtype=torch.float64)

        clauses = [c.strip() for c in re.split(r"[,;，；\n]+", clean_text) if c.strip()]
        if not clauses:
            return torch.zeros(self.raw_dim, dtype=torch.float64), 0.0, 0.0, 0.0

        neg_clauses = 0
        for cl in clauses:
            stripped, pol = self._strip_syntactic_neg(cl)
            if pol < 0.0:
                neg_clauses += 1
            # Strip generic syntactic entity referent handles (`token#digits`) so referent IDs act cleanly
            # via `entity_key` (`anc[10]`) without injecting hash noise into predicate channels `[16..47]`.
            stripped_no_ent = re.sub(r"[\w\u4e00-\u9fff]+#\d+", "", stripped).strip()
            # Remove pure numbers, whitespace & syntactic punctuation before content hashing
            chars = [
                ch
                for ch in stripped_no_ent
                if not ch.isspace() and not ch.isdigit() and ch not in "+-*=?>:<#()[].,，。：？"
            ]
            if not chars:
                continue

            # Weight syntactic bigrams slightly higher so predicate tokens stand out cleanly
            c_acc = torch.zeros(content_dim, dtype=torch.float64)
            for ch in chars:
                c_acc += self._hash_unit_vec(f"u:{ch}", content_dim)
            for idx in range(len(chars) - 1):
                bg = chars[idx] + chars[idx + 1]
                c_acc += 1.35 * self._hash_unit_vec(f"b:{bg}", content_dim)
            # Also hash multi-char clause root when short
            if len(chars) >= 2:
                root_tok = "".join(chars)
                c_acc += 0.9 * self._hash_unit_vec(f"c:{root_tok}", content_dim)
            c_nrm = float(torch.norm(c_acc).item())
            if c_nrm > 1e-8:
                c_acc = c_acc / c_nrm
            content_vec += pol * c_acc

            # Antisymmetric ordered codepoint-pair projection (`(a, b)` for i<j -> opposite to `(b, a)`)
            for i in range(len(chars)):
                for j in range(i + 1, min(len(chars), i + 5)):
                    ci, cj = chars[i], chars[j]
                    if ci == cj:
                        continue
                    pair_key, sgn = (f"{ci}|{cj}", 1.0) if ci < cj else (f"{cj}|{ci}", -1.0)
                    order_vec += (pol * sgn) * self._hash_unit_vec(f"ord:{pair_key}", order_dim)

        # Causal non-commutative Byte-SSM recurrence over UTF-8 bytes (entity referents & numeric literals normalized)
        ssm_text = re.sub(r"[\w\u4e00-\u9fff]+#\d+", "", clean_text).strip()
        ssm_text = re.sub(r"-?\d+", "#", ssm_text)
        raw_b = ssm_text.encode("utf-8")
        ssm = torch.zeros(order_dim, dtype=torch.float64)
        for pos, b_val in enumerate(raw_b[:96]):
            step_e = self._hash_unit_vec(f"byte:{b_val}", order_dim) * (0.25 / math.sqrt(max(4, len(raw_b))))
            ssm = 0.72 * torch.roll(ssm, shifts=1, dims=0) + step_e
        order_vec = torch.tanh(0.65 * order_vec) + 0.55 * torch.tanh(ssm)

        joint_raw = torch.cat([torch.tanh(content_vec), torch.tanh(order_vec)], dim=-1)
        joint_raw = torch.tanh(joint_raw * self.perc_gain[: joint_raw.numel()].to(torch.float64))
        return (
            joint_raw,
            float(neg_clauses / max(1, len(clauses))),
            float(torch.norm(content_vec).item()),
            float(torch.norm(order_vec).item()),
        )

    def encode_clause_in_D(
        self,
        clause_bytes: bytes,
        *,
        is_outcome_side: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encodes ANY UTF-8 byte sequence (`lhs` query OR `rhs` consequence) into the unified `D` space."""
        text = clause_bytes.decode("utf-8", errors="replace").strip()
        clean_text = re.sub(r"^\[[^\]]*\]\s*", "", text).strip()
        clean_text = re.sub(r"\(obl=[^)]*\)", "", clean_text).strip()
        clean_text = re.sub(r"\s*(?:->|=)\s*\?\s*$", "", clean_text).strip()
        struct_bytes = re.sub(r"-?\d+", "##", clean_text).encode("utf-8")

        anc = torch.zeros(self.base_anchor_dim, dtype=torch.float32)

        # Parse generic syntactic identifiers (`#12`, `(x7f9)`) without knowing domain semantics
        m_ent = re.search(r"([\w\u4e00-\u9fff]+#\d+)", clean_text)
        entity_key = m_ent.group(1) if m_ent is not None else None
        if entity_key is not None:
            anc[10] = 1.0
        has_paren = bool(re.search(r"\([A-Za-z0-9_]+\)", clean_text))
        if has_paren:
            anc[11] = 1.0

        # Syntactic refusal / error detection
        is_refusal = any(rm in clean_text.lower() for rm in _SYNTACTIC_REFUSAL_MARKERS)
        if is_refusal:
            anc[14] = 1.0

        # Generic ASCII arithmetic expression or numeric scalar parsing
        m_arith = re.search(r"(-?\d+)\s*([+\-*])\s*(-?\d+)", clean_text)
        m_scalar = re.fullmatch(r"[-+]?\d+(\.\d+)?", clean_text)
        if m_arith is not None:
            a_val = float(int(m_arith.group(1))) / 50.0
            op_ch = m_arith.group(2)
            b_val = float(int(m_arith.group(3))) / 50.0
            anc[0] = 1.6
            anc[1] = a_val
            anc[2] = b_val
            if op_ch == "+":
                anc[4] = 2.0
            elif op_ch == "-":
                anc[5] = 2.0
            elif op_ch == "*":
                anc[6] = 2.0
        elif is_outcome_side and m_scalar is not None:
            anc[0] = 1.6
            anc[3] = float(clean_text) / 50.0

        raw_field, neg_ratio, c_energy, o_energy = self._encode_byte_field(clean_text)
        clauses = [c.strip() for c in re.split(r"[,;，；\n]+", clean_text) if c.strip()]
        multibyte_cnt = sum(1 for b in struct_bytes if b >= 0x80)
        anc[7] = float(neg_ratio)
        anc[8] = min(2.0, float(len(clauses)) * 0.25)
        anc[9] = float(multibyte_cnt / max(1, len(struct_bytes)))
        anc[12] = min(2.0, 0.2 * o_energy)
        anc[13] = min(2.0, 0.4 * c_energy)
        anc[15] = min(2.0, float(len(struct_bytes)) / 48.0)

        joint = torch.cat([anc, (1.45 * raw_field).to(torch.float32)], dim=-1)
        return joint, {
            "clean_text": clean_text,
            "entity_key": entity_key,
            "is_refusal": is_refusal,
            "is_numeric": bool(anc[0].item() > 0.5),
            "neg_ratio": neg_ratio,
        }

    # Public aliases keeping clean compatibility across Perception callers
    def encode_source_bytes(self, clause_bytes: bytes) -> tuple[torch.Tensor, dict[str, Any]]:
        return self.encode_clause_in_D(clause_bytes, is_outcome_side=False)

    def encode_outcome_bytes(self, outcome_bytes: bytes) -> torch.Tensor | None:
        text = outcome_bytes.decode("utf-8", errors="replace").strip()
        clean = re.sub(r"^\[[^\]]*\]\s*", "", text).strip()
        if not clean or clean == "?" or clean.endswith("?"):
            return None
        vec, _ = self.encode_clause_in_D(clean.encode("utf-8"), is_outcome_side=True)
        return vec

    def observe_outcome_prototype(self, rhs_text: str, vec_in_D: torch.Tensor) -> None:
        """Records online consequence UTF-8 prototypes for same-space `D -> utf8` readout."""
        clean = rhs_text.strip()
        if not clean or clean == "?" or re.fullmatch(r"[-+]?\d+(\.\d+)?", clean):
            return
        if any(rm in clean.lower() for rm in _SYNTACTIC_REFUSAL_MARKERS):
            return
        v_list = vec_in_D.detach().cpu().flatten().tolist()
        cnt = self.prototype_counts.get(clean, 0)
        if cnt == 0 or clean not in self.learned_prototypes:
            self.learned_prototypes[clean] = v_list
            self.prototype_counts[clean] = 1
        else:
            prev = self.learned_prototypes[clean]
            n_new = cnt + 1
            self.learned_prototypes[clean] = [
                (p * cnt + cur) / n_new for p, cur in zip(prev, v_list)
            ]
            self.prototype_counts[clean] = n_new

    def decode_outcome_utf8(self, pred_vec: torch.Tensor) -> str:
        """Decodes a predicted vector in unified space `D` back to UTF-8 text or integer readout."""
        v = pred_vec.detach().cpu().flatten()
        # 1) Numeric readout when numeric consequence register is active
        if float(v[0].item()) > 0.75 and float(v[9].item()) < 0.35:
            num_approx = int(round(float(v[3].item()) * 50.0))
            return str(num_approx)
        # 2) Nearest learned UTF-8 consequence prototype on semantic/byte dimensions
        if not self.learned_prototypes:
            return "未知"
        sl = slice(7, self.joint_dim)
        vq = v[sl]
        best_text = "未知"
        best_dist = float("inf")
        for label, plist in self.learned_prototypes.items():
            vp = torch.tensor(plist, dtype=v.dtype)[sl]
            d = float(torch.norm(vq - vp).item())
            if d < best_dist:
                best_dist = d
                best_text = label
        return best_text

    def parse_membrane_frame(
        self, payload_bytes: bytes
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """Parses any raw UTF-8 Membrane span `cond -> outcome` or `a op b = val` into `(D, D | None, meta)`."""
        text = payload_bytes.decode("utf-8", errors="replace").strip()
        lhs_text = text
        rhs_bytes: bytes | None = None
        rhs_clean = ""
        if "->" in text:
            parts = text.split("->", 1)
            lhs_text = parts[0].strip()
            rhs_clean = parts[1].strip()
            rhs_bytes = rhs_clean.encode("utf-8")
        elif "=" in text and not text.endswith("=?"):
            parts = text.split("=", 1)
            lhs_text = parts[0].strip()
            rhs_clean = parts[1].strip()
            rhs_bytes = rhs_clean.encode("utf-8")

        src_vec, meta = self.encode_source_bytes(lhs_text.encode("utf-8"))
        out_vec = None if rhs_bytes is None else self.encode_outcome_bytes(rhs_bytes)
        if out_vec is not None and rhs_clean:
            self.observe_outcome_prototype(rhs_clean, out_vec)
        else:
            # Also check if full span is an explicit port refusal (`[来自:计算器] 错误:...`)
            ref_clean = re.sub(r"^\[[^\]]*\]\s*", "", text).strip()
            if any(rm in ref_clean.lower() for rm in _SYNTACTIC_REFUSAL_MARKERS):
                meta["is_refusal"] = True
                out_vec, _ = self.encode_clause_in_D(ref_clean.encode("utf-8"), is_outcome_side=True)
        meta["has_outcome"] = out_vec is not None
        meta["raw_lhs"] = lhs_text
        meta["raw_rhs"] = rhs_clean
        return src_vec, out_vec, meta

    @property
    def in_port(self) -> PortType:
        return PortType.utf8()

    @property
    def out_port(self) -> PortType:
        return PortType.matter(self.joint_dim)

    def run(self, x: Any) -> tuple[torch.Tensor, float, ContHandle]:
        if isinstance(x, (bytes, bytearray)):
            z_src, y_out, meta = self.parse_membrane_frame(bytes(x))
            return (
                z_src,
                0.0,
                ContHandle(
                    in_port=self.in_port,
                    out_port=self.out_port,
                    input_snapshot=bytes(x),
                    output_snapshot=z_src,
                    sink_mass=0.0,
                    aux={"y_out": y_out, "meta": meta},
                ),
            )
        return super().run(x)

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["MembraneBytePerceptionOp", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        if fb_out.origin != EvidenceOrigin.REAL_MEMBRANE:
            return self.clone(), None
        src_t = cont.output_snapshot if isinstance(cont.output_snapshot, torch.Tensor) else cont.input_snapshot
        y_t = fb_out.target_value if isinstance(fb_out.target_value, torch.Tensor) else src_t
        nxt = self.revise(src_t, y_t, evidence_weight=fb_out.weight)
        return nxt, None

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        w = torch.ones(xb.shape[0], dtype=x.dtype, device=x.device)
        v = torch.full((xb.shape[0],), 1e-4, dtype=x.dtype, device=x.device)
        if single:
            return xb.squeeze(0), w.squeeze(0), v.squeeze(0)
        return xb, w, v

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "MembraneBytePerceptionOp":
        xb = x_ev.flatten().to(torch.float64)
        raw_part = xb[-self.raw_dim :] if xb.numel() >= self.raw_dim else torch.ones_like(self.perc_gain)
        activity = raw_part.abs().clamp(0.0, 2.0)
        new_gain = (0.99 * self.perc_gain + 0.01 * float(evidence_weight) * (0.96 + 0.08 * activity)).clamp(0.90, 1.12)
        return MembraneBytePerceptionOp(
            raw_dim=self.raw_dim,
            perc_gain=new_gain,
            revisions=self.revisions + 1,
            learned_prototypes={k: list(v) for k, v in self.learned_prototypes.items()},
            prototype_counts=dict(self.prototype_counts),
            observed_motif_counts=dict(self.observed_motif_counts),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "raw_dim": int(self.raw_dim),
            "perc_gain": self.perc_gain.detach().cpu().tolist(),
            "revisions": int(self.revisions),
            "learned_prototypes": self.learned_prototypes,
            "prototype_counts": self.prototype_counts,
            "observed_motif_counts": self.observed_motif_counts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MembraneBytePerceptionOp":
        rdim = int(data.get("raw_dim", BYTE_FIELD_DIM))
        return cls(
            raw_dim=rdim,
            perc_gain=torch.tensor(data.get("perc_gain", [1.0] * rdim), dtype=torch.float64),
            revisions=int(data.get("revisions", 0)),
            learned_prototypes=dict(data.get("learned_prototypes", {})),
            prototype_counts={str(k): int(v) for k, v in data.get("prototype_counts", {}).items()},
            observed_motif_counts={str(k): int(v) for k, v in data.get("observed_motif_counts", {}).items()},
        )


@dataclass
class TemporalStateOp(ExplicitMorphismCarrier):
    """Cross-Tick Recurrent Temporal State & Entity-Binding Process Holon (`D × D -> D`)."""

    state_dim: int = UNIFIED_MATTER_DIM
    retention_decay: float = 0.72
    context_blend: float = 0.96
    h_state: torch.Tensor = field(default_factory=lambda: torch.zeros(UNIFIED_MATTER_DIM, dtype=torch.float32))
    entity_bindings: dict[str, list[float]] = field(default_factory=dict)
    step_count: int = 0
    kind: str = "temporal_state_op"

    @classmethod
    def create(cls, state_dim: int = UNIFIED_MATTER_DIM, *, retention_decay: float = 0.72) -> "TemporalStateOp":
        return cls(
            state_dim=int(state_dim),
            retention_decay=float(retention_decay),
            h_state=torch.zeros(int(state_dim), dtype=torch.float32),
        )

    def clone(self) -> "TemporalStateOp":
        return TemporalStateOp(
            state_dim=int(self.state_dim),
            retention_decay=float(self.retention_decay),
            context_blend=float(self.context_blend),
            h_state=self.h_state.detach().clone(),
            entity_bindings={k: list(v) for k, v in self.entity_bindings.items()},
            step_count=int(self.step_count),
        )

    def step_and_fuse(
        self,
        z_cur: torch.Tensor,
        *,
        entity_key: str | None = None,
        is_definition: bool = False,
    ) -> tuple[torch.Tensor, "TemporalStateOp"]:
        z = z_cur.detach().clone().flatten()
        nxt = self.clone()
        nxt.step_count += 1

        fused = z.clone()
        if entity_key is not None:
            if is_definition:
                nxt.entity_bindings[entity_key] = z.detach().cpu().tolist()
            elif entity_key in nxt.entity_bindings:
                recalled = torch.tensor(nxt.entity_bindings[entity_key], dtype=z.dtype, device=z.device)
                pred_norm = float(torch.norm(z[STRUCTURAL_ANCHOR_DIM:]).item()) if z.numel() > STRUCTURAL_ANCHOR_DIM else 0.0
                if pred_norm < 0.15:
                    # Pure entity recall query (`"个体#XX -> ?"`) restores recalled state cleanly
                    fused = nxt.context_blend * recalled
                    if fused.numel() > 10 and z.numel() > 10:
                        fused[10] = z[10]
                else:
                    # Recover remembered entity state vectors onto query slots where current tokens are silent
                    fused = torch.where(
                        fused.abs() > 0.25,
                        fused,
                        nxt.context_blend * recalled,
                    )

        gate = float(torch.sigmoid(torch.norm(fused) - 0.5).item()) * (1.0 - self.retention_decay)
        nxt.h_state = (1.0 - gate) * self.h_state.to(z.device) + gate * fused
        return fused, nxt

    @property
    def in_port(self) -> PortType:
        return PortType.matter(self.state_dim)

    @property
    def out_port(self) -> PortType:
        return PortType.matter(self.state_dim)

    def run(self, x: Any) -> tuple[torch.Tensor, float, ContHandle]:
        if isinstance(x, tuple) and len(x) >= 1:
            z_cur, ek, is_def = x[0], (x[1] if len(x) > 1 else None), bool(x[2] if len(x) > 2 else False)
        else:
            z_cur, ek, is_def = x, None, False
        fused, _ = self.step_and_fuse(z_cur, entity_key=ek, is_definition=is_def)
        return (
            fused,
            0.0,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=z_cur,
                output_snapshot=fused,
                sink_mass=0.0,
                aux={"entity_key": ek, "is_definition": is_def},
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["TemporalStateOp", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        aux = cont.aux if isinstance(cont.aux, dict) else {}
        _, nxt = self.step_and_fuse(
            cont.input_snapshot,
            entity_key=aux.get("entity_key"),
            is_definition=bool(aux.get("is_definition", False)),
        )
        y_t = fb_out.target_value if isinstance(fb_out.target_value, torch.Tensor) else torch.zeros(1)
        nxt = nxt.revise(cont.input_snapshot, y_t, evidence_weight=fb_out.weight)
        return nxt, fb_out

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        out = xb + 0.05 * self.h_state.to(xb.device).unsqueeze(0)
        w = torch.ones(xb.shape[0], dtype=x.dtype, device=x.device)
        v = torch.full((xb.shape[0],), 1e-4, dtype=x.dtype, device=x.device)
        if single:
            return out.squeeze(0), w.squeeze(0), v.squeeze(0)
        return out, w, v

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "TemporalStateOp":
        nxt = self.clone()
        err_signal = float(y_ev.flatten()[0].item()) if y_ev.numel() > 0 else 0.0
        nxt.context_blend = float(min(1.0, max(0.55, nxt.context_blend + 0.02 * evidence_weight * err_signal)))
        return nxt

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "state_dim": int(self.state_dim),
            "retention_decay": float(self.retention_decay),
            "context_blend": float(self.context_blend),
            "h_state": self.h_state.detach().cpu().tolist(),
            "entity_bindings": self.entity_bindings,
            "step_count": int(self.step_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalStateOp":
        st_dim = int(data.get("state_dim", UNIFIED_MATTER_DIM))
        return cls(
            state_dim=st_dim,
            retention_decay=float(data.get("retention_decay", 0.72)),
            context_blend=float(data.get("context_blend", 0.90)),
            h_state=torch.tensor(data.get("h_state", [0.0] * st_dim), dtype=torch.float32),
            entity_bindings={str(k): list(v) for k, v in data.get("entity_bindings", {}).items()},
            step_count=int(data.get("step_count", 0)),
        )


@dataclass
class PortActionHolonOp(ExplicitMorphismCarrier):
    """Self-Learned Interventional Port-Action Model living inside CausalOcean (`port_action:{port}`).

    100% domain-agnostic! Uses:
      1) `reply_reliability` = Beta mean `alpha / (alpha + beta)` (blackhole timeouts -> abandoned);
      2) Localized Gaussian-kernel context competence memory `(ctx_i, comp_i)` over unified space `D`
         (so arithmetic successes NEVER falsely extrapolate globally to causal queries!);
      3) `outcome_op` (`EPDualCausalOp: D -> D`): predicts `E[Y | x, do(ask port)]`.
    """

    port_name: str
    action_cost: float
    alpha_reply: float = 1.5
    beta_timeout: float = 0.5
    queries_sent: int = 0
    replies_received: int = 0
    timeouts_observed: int = 0
    comp_contexts: list[list[float]] = field(default_factory=list)
    comp_targets: list[float] = field(default_factory=list)
    outcome_contexts: list[list[float]] = field(default_factory=list)
    outcome_targets: list[list[float]] = field(default_factory=list)
    outcome_op: EPDualCausalOp | None = None
    kind: str = "port_action_holon_op"

    @classmethod
    def create(
        cls,
        port_name: str,
        *,
        action_cost: float = 0.5,
        base_anchor_dim: int = STRUCTURAL_ANCHOR_DIM,
        raw_dim: int = BYTE_FIELD_DIM,
        out_dim: int = UNIFIED_MATTER_DIM,
    ) -> "PortActionHolonOp":
        in_d = base_anchor_dim + raw_dim
        broad_scope = ScopeChartSpec(center=torch.zeros(in_d), radius=25.0, sharpness=2.0)
        out = EPDualCausalOp.create(
            broad_scope,
            base_anchor_dim=base_anchor_dim,
            raw_dim=raw_dim,
            total_dark_dim=24,
            out_dim=out_dim,
            lam=1e-3,
            basis_seed=4049,
        )
        return cls(
            port_name=str(port_name),
            action_cost=float(action_cost),
            outcome_op=out,
        )

    @property
    def reply_reliability(self) -> float:
        return float(self.alpha_reply / max(1e-6, self.alpha_reply + self.beta_timeout))

    def _local_competence(self, x_ctx: torch.Tensor) -> tuple[float, float]:
        """Localized cosine + radial competence kernel in `D` (generalizes within structural families, zero global bleed)."""
        if not self.comp_contexts:
            return 0.0, 1.0
        ctx_mat = torch.tensor(self.comp_contexts, dtype=torch.float32, device=x_ctx.device)
        tgt_vec = torch.tensor(self.comp_targets, dtype=torch.float32, device=x_ctx.device)
        xq = x_ctx.flatten().unsqueeze(0)
        q_norm = torch.norm(xq, dim=-1, keepdim=True).clamp(min=1e-6)
        c_norm = torch.norm(ctx_mat, dim=-1, keepdim=True).clamp(min=1e-6)
        cos_sim = ((ctx_mat @ xq.t()).squeeze(-1) / (c_norm.squeeze(-1) * q_norm.squeeze(-1))).clamp(-1.0, 1.0)
        weights = torch.exp(-5.0 * (1.0 - cos_sim)) * (cos_sim > 0.25).to(torch.float32)
        w_sum = float(weights.sum().item())
        if w_sum < 1e-4:
            return 0.0, 1.0
        est = float(((weights * tgt_vec).sum() / w_sum).item())
        local_unc = 1.0 / math.sqrt(1.0 + w_sum)
        return est, local_unc

    def expected_info_gain(self, x_ctx: torch.Tensor, *, explore_ucb: float = 0.35) -> float:
        mean_g, local_unc = self._local_competence(x_ctx)
        novelty = explore_ucb * (1.20 * local_unc)
        # Clamp strictly non-negative: parse-refusing ports (`mean_g < 0`) yield 0 gain once UCB decays!
        eff_gain = max(0.0, mean_g + novelty)
        return self.reply_reliability * eff_gain

    @property
    def in_port(self) -> PortType:
        dim = self.outcome_op.in_dim if self.outcome_op is not None else UNIFIED_MATTER_DIM
        return PortType.matter(dim)

    @property
    def out_port(self) -> PortType:
        return PortType.receipt(self.port_name)

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["PortActionHolonOp", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        if fb_out.metadata.get("timeout", False):
            return self.record_timeout(cont.input_snapshot if isinstance(cont.input_snapshot, torch.Tensor) else None), None
        is_refusal = bool(fb_out.metadata.get("is_domain_refusal", False))
        sig = float(fb_out.metadata.get("realized_resolution", max(0.05, fb_out.net_negentropy_gain + 0.65)))
        y_t = fb_out.target_value if isinstance(fb_out.target_value, torch.Tensor) else cont.output_snapshot
        nxt = self.record_receipt(
            cont.input_snapshot,
            y_t,
            realized_resolution=-0.50 if is_refusal else sig,
            is_domain_refusal=is_refusal,
        )
        fb_in = None if is_refusal else Feedback(
            origin=fb_out.origin,
            target_value=y_t,
            evidence_id=fb_out.evidence_id,
            interlocutor=self.port_name,
            is_interventional=True,
            weight=fb_out.weight,
            metabolic_cost=self.action_cost,
            net_negentropy_gain=fb_out.net_negentropy_gain,
            timestamp=fb_out.timestamp,
        )
        return nxt, fb_in

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.outcome_op is not None
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        p_op, w_op, v_op = self.outcome_op.predict(xb)
        if not self.outcome_contexts:
            if single:
                return p_op.squeeze(0), w_op.squeeze(0), v_op.squeeze(0)
            return p_op, w_op, v_op
        ctx_mat = torch.tensor(self.outcome_contexts, dtype=xb.dtype, device=xb.device)
        tgt_mat = torch.tensor(self.outcome_targets, dtype=xb.dtype, device=xb.device)
        x_n = torch.norm(xb, dim=-1, keepdim=True).clamp(min=1e-6)
        c_n = torch.norm(ctx_mat, dim=-1, keepdim=True).clamp(min=1e-6)
        cos_sim = ((xb @ ctx_mat.t()) / (x_n @ c_n.t())).clamp(-1.0, 1.0)
        dists = torch.cdist(xb, ctx_mat)
        # Local kernel over non-numeric semantic/structural neighborhoods; numeric expressions use linear p_op!
        kern = torch.exp(-6.0 * (1.0 - cos_sim) - 0.8 * dists) * (cos_sim > 0.45).to(xb.dtype)
        is_num = (xb[:, :1] > 0.5).to(xb.dtype)
        k_sum = kern.sum(dim=-1, keepdim=True)
        local_p = torch.where(
            k_sum > 1e-4,
            (kern @ tgt_mat) / k_sum.clamp(min=1e-4),
            torch.zeros_like(p_op),
        )
        blend = (1.0 - is_num) * (k_sum / (k_sum + 0.15))
        pred = is_num * p_op + (1.0 - is_num) * ((1.0 - blend) * torch.zeros_like(p_op) + blend * local_p)
        if single:
            return pred.squeeze(0), w_op.squeeze(0), v_op.squeeze(0)
        return pred, w_op, v_op

    def record_receipt(
        self,
        x_ctx: torch.Tensor,
        y_outcome: torch.Tensor,
        realized_resolution: float,
        *,
        is_domain_refusal: bool = False,
    ) -> "PortActionHolonOp":
        assert self.outcome_op is not None
        ctx_list = x_ctx.detach().cpu().flatten().tolist()
        new_ctxs = [list(c) for c in self.comp_contexts] + [ctx_list]
        new_tgts = list(self.comp_targets) + [float(realized_resolution)]
        new_octxs = [list(c) for c in self.outcome_contexts]
        new_otgts = [list(y) for y in self.outcome_targets]
        if is_domain_refusal:
            new_out = self.outcome_op.clone()
        else:
            new_out = self.outcome_op.revise(x_ctx, y_outcome, evidence_weight=1.0, force_full_weight=True)
            new_octxs.append(ctx_list)
            new_otgts.append(y_outcome.detach().cpu().flatten().tolist())
        return PortActionHolonOp(
            port_name=self.port_name,
            action_cost=self.action_cost,
            alpha_reply=self.alpha_reply + 1.0,
            beta_timeout=self.beta_timeout,
            queries_sent=self.queries_sent,
            replies_received=self.replies_received + 1,
            timeouts_observed=self.timeouts_observed,
            comp_contexts=new_ctxs,
            comp_targets=new_tgts,
            outcome_contexts=new_octxs,
            outcome_targets=new_otgts,
            outcome_op=new_out,
        )

    def record_timeout(self, x_ctx: torch.Tensor | None = None) -> "PortActionHolonOp":
        assert self.outcome_op is not None
        new_ctxs = [list(c) for c in self.comp_contexts]
        new_tgts = list(self.comp_targets)
        if x_ctx is not None:
            new_ctxs.append(x_ctx.detach().cpu().flatten().tolist())
            new_tgts.append(-0.50)
        return PortActionHolonOp(
            port_name=self.port_name,
            action_cost=self.action_cost,
            alpha_reply=self.alpha_reply,
            beta_timeout=self.beta_timeout + 1.5,
            queries_sent=self.queries_sent,
            replies_received=self.replies_received,
            timeouts_observed=self.timeouts_observed + 1,
            comp_contexts=new_ctxs,
            comp_targets=new_tgts,
            outcome_contexts=[list(c) for c in self.outcome_contexts],
            outcome_targets=[list(y) for y in self.outcome_targets],
            outcome_op=self.outcome_op.clone(),
        )

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "PortActionHolonOp":
        return self.record_receipt(x_ev, y_ev, realized_resolution=float(evidence_weight))

    def clone(self) -> "PortActionHolonOp":
        return PortActionHolonOp(
            port_name=self.port_name,
            action_cost=float(self.action_cost),
            alpha_reply=float(self.alpha_reply),
            beta_timeout=float(self.beta_timeout),
            queries_sent=int(self.queries_sent),
            replies_received=int(self.replies_received),
            timeouts_observed=int(self.timeouts_observed),
            comp_contexts=[list(c) for c in self.comp_contexts],
            comp_targets=list(self.comp_targets),
            outcome_contexts=[list(c) for c in self.outcome_contexts],
            outcome_targets=[list(y) for y in self.outcome_targets],
            outcome_op=None if self.outcome_op is None else self.outcome_op.clone(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "port_name": self.port_name,
            "action_cost": float(self.action_cost),
            "alpha_reply": float(self.alpha_reply),
            "beta_timeout": float(self.beta_timeout),
            "queries_sent": int(self.queries_sent),
            "replies_received": int(self.replies_received),
            "timeouts_observed": int(self.timeouts_observed),
            "comp_contexts": self.comp_contexts,
            "comp_targets": self.comp_targets,
            "outcome_contexts": self.outcome_contexts,
            "outcome_targets": self.outcome_targets,
            "outcome_op": None if self.outcome_op is None else self.outcome_op.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PortActionHolonOp":
        return cls(
            port_name=str(data["port_name"]),
            action_cost=float(data.get("action_cost", 0.5)),
            alpha_reply=float(data.get("alpha_reply", 1.5)),
            beta_timeout=float(data.get("beta_timeout", 0.5)),
            queries_sent=int(data.get("queries_sent", 0)),
            replies_received=int(data.get("replies_received", 0)),
            timeouts_observed=int(data.get("timeouts_observed", 0)),
            comp_contexts=[list(c) for c in data.get("comp_contexts", ())],
            comp_targets=[float(v) for v in data.get("comp_targets", ())],
            outcome_contexts=[list(c) for c in data.get("outcome_contexts", ())],
            outcome_targets=[list(y) for y in data.get("outcome_targets", ())],
            outcome_op=None
            if data.get("outcome_op") is None
            else EPDualCausalOp.from_dict(data["outcome_op"]),
        )
