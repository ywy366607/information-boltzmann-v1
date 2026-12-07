"""Dual native causal carriers, higher-order combinators, and transport-revision bridge."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch

from mengli_kanli.process_kernel import (
    CausalProcess,
    ContHandle,
    Feedback,
    MetaRevisionProcess,
    PortType,
    WoodGeneratorProcess,
)
from mengli_kanli.schema import (
    CausalId,
    EvidenceOrigin,
    ExogenousContextSig,
    VersionId,
)


def smooth_tau_distance(delta: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """C^inf globally smooth norm sqrt(||u||^2 + tau^2) - tau (zero at u=0, no 1e-6 blowup)."""
    tau_t = torch.as_tensor(tau, dtype=delta.dtype, device=delta.device)
    sq = (delta * delta).sum(dim=-1)
    return torch.sqrt(sq + tau_t * tau_t) - tau_t


def _taper_rev_weight(w: torch.Tensor, cutoff: float = 1e-3) -> torch.Tensor:
    """Lipschitz-continuous responsibility taper giving exact 0.0 on orthogonal distant basins."""
    if cutoff <= 0.0:
        return w
    return torch.clamp((w - cutoff) / (1.0 - cutoff), min=0.0, max=1.0)


@dataclass
class ScopeChartSpec:
    """Smooth competitive local-chart domain specification with optional exclusion holes."""

    center: torch.Tensor
    radius: float = 2.0
    sharpness: float = 4.0
    tau: float = 0.05
    proj: torch.Tensor | None = None
    exclusions: list[tuple[torch.Tensor, float, float, float]] = field(default_factory=list)
    # Each exclusion: (center, radius, sharpness, tau)

    def _to_match_device_dtype(self, ref: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.device != ref.device or t.dtype != ref.dtype:
            return t.to(device=ref.device, dtype=ref.dtype)
        return t

    def smooth_distance(self, x: torch.Tensor) -> torch.Tensor:
        center = self._to_match_device_dtype(x, self.center)
        diff = x - center
        if self.proj is not None:
            proj = self._to_match_device_dtype(x, self.proj)
            diff = diff @ proj.t()
        return smooth_tau_distance(diff, tau=self.tau)

    def responsibility(self, x: torch.Tensor) -> torch.Tensor:
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        dist = self.smooth_distance(xb)
        w = torch.sigmoid(self.sharpness * (self.radius - dist))
        for exc_center, exc_radius, exc_sharp, exc_tau in self.exclusions:
            ec = self._to_match_device_dtype(xb, exc_center)
            edist = smooth_tau_distance(xb - ec, tau=exc_tau)
            we = torch.sigmoid(exc_sharp * (exc_radius - edist))
            w = w * (1.0 - we)
        return w.squeeze(0) if single else w

    def with_exclusion(
        self, exc_center: torch.Tensor, exc_radius: float, exc_sharp: float = 6.0, exc_tau: float = 0.05
    ) -> "ScopeChartSpec":
        return ScopeChartSpec(
            center=self.center.detach().clone(),
            radius=float(self.radius),
            sharpness=float(self.sharpness),
            tau=float(self.tau),
            proj=None if self.proj is None else self.proj.detach().clone(),
            exclusions=list(self.exclusions)
            + [(exc_center.detach().clone(), float(exc_radius), float(exc_sharp), float(exc_tau))],
        )

    def clone(self) -> "ScopeChartSpec":
        return ScopeChartSpec(
            center=self.center.detach().clone(),
            radius=float(self.radius),
            sharpness=float(self.sharpness),
            tau=float(self.tau),
            proj=None if self.proj is None else self.proj.detach().clone(),
            exclusions=[
                (c.detach().clone(), float(r), float(s), float(t))
                for c, r, s, t in self.exclusions
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": self.center.detach().cpu().tolist(),
            "radius": float(self.radius),
            "sharpness": float(self.sharpness),
            "tau": float(self.tau),
            "proj": None if self.proj is None else self.proj.detach().cpu().tolist(),
            "exclusions": [
                {
                    "center": c.detach().cpu().tolist(),
                    "radius": float(r),
                    "sharpness": float(s),
                    "tau": float(t),
                }
                for c, r, s, t in self.exclusions
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScopeChartSpec":
        excs = []
        for item in data.get("exclusions", ()):
            excs.append(
                (
                    torch.tensor(item["center"], dtype=torch.float32),
                    float(item["radius"]),
                    float(item["sharpness"]),
                    float(item["tau"]),
                )
            )
        proj_data = data.get("proj")
        return cls(
            center=torch.tensor(data["center"], dtype=torch.float32),
            radius=float(data["radius"]),
            sharpness=float(data["sharpness"]),
            tau=float(data["tau"]),
            proj=None if proj_data is None else torch.tensor(proj_data, dtype=torch.float32),
            exclusions=excs,
        )


@dataclass
class ContinuousChartCarrier(CausalProcess):
    """Carrier 1: smooth competitive local-manifold operator in precision-mean `(G, W)` form."""

    scope: ScopeChartSpec
    in_dim: int
    out_dim: int
    G: torch.Tensor
    W: torch.Tensor
    lam: float = 1e-2
    weight_sum: float = 0.0
    sq_residual_sum: float = 0.0
    rev_cutoff: float = 1e-3

    @classmethod
    def create(
        cls,
        scope: ScopeChartSpec,
        in_dim: int,
        out_dim: int,
        *,
        lam: float = 1e-2,
        dtype: torch.dtype = torch.float64,
    ) -> "ContinuousChartCarrier":
        aug = in_dim + 1
        G = torch.eye(aug, dtype=dtype) * lam
        W = torch.zeros(aug, out_dim, dtype=dtype)
        return cls(scope=scope.clone(), in_dim=in_dim, out_dim=out_dim, G=G, W=W, lam=lam)

    def clone(self) -> "ContinuousChartCarrier":
        return ContinuousChartCarrier(
            scope=self.scope.clone(),
            in_dim=self.in_dim,
            out_dim=self.out_dim,
            G=self.G.detach().clone(),
            W=self.W.detach().clone(),
            lam=float(self.lam),
            weight_sum=float(self.weight_sum),
            sq_residual_sum=float(self.sq_residual_sum),
            rev_cutoff=float(self.rev_cutoff),
        )

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        ones = torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
        return torch.cat([x, ones], dim=-1)

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(mean_pred, responsibility, local_variance)`."""
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        xb_w = xb.to(dtype=self.W.dtype, device=self.W.device)
        phi = self._augment(xb_w)
        pred = phi @ self.W
        w = self.scope.responsibility(xb_w)
        # Predictive variance factor sigma^2 * (1 + phi^T G^{-1} phi)
        solved = torch.linalg.solve(self.G, phi.t()).t()
        lev = (phi * solved).sum(dim=-1).clamp(min=0.0)
        res_var = max(1e-4, self.sq_residual_sum / max(1.0, self.weight_sum))
        var = res_var * (1.0 + lev)
        pred_out = pred.to(dtype=x.dtype)
        w_out = w.to(dtype=x.dtype)
        var_out = var.to(dtype=x.dtype)
        if single:
            return pred_out.squeeze(0), w_out.squeeze(0), var_out.squeeze(0)
        return pred_out, w_out, var_out

    def run(self, x: Any) -> tuple[torch.Tensor, float, ContHandle]:
        pred, w, var = self.predict(x)
        sink_mass = float((1.0 - w.clamp(0.0, 1.0)).mean().item())
        return (
            pred,
            sink_mass,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=pred,
                sink_mass=sink_mass,
                aux=var,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["ContinuousChartCarrier", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        x_ev = cont.input_snapshot
        y_ev = fb_out.target_value
        force_w = bool(fb_out.metadata.get("force_full_weight", False))
        nxt = self.revise(x_ev, y_ev, evidence_weight=fb_out.weight, force_full_weight=force_w)
        fb_in: Feedback | None = None
        if isinstance(x_ev, torch.Tensor) and isinstance(y_ev, torch.Tensor) and isinstance(cont.output_snapshot, torch.Tensor):
            A = self.W[:-1, :].to(dtype=torch.float64, device=x_ev.device)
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

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "ContinuousChartCarrier":
        """Local responsibility-gated conjugate sufficient-statistics update."""
        xb = x_ev.unsqueeze(0) if x_ev.dim() == 1 else x_ev
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        xb = xb.to(dtype=self.G.dtype, device=self.G.device)
        yb = yb.to(dtype=self.G.dtype, device=self.G.device)

        if force_full_weight:
            gamma = torch.full((xb.shape[0],), float(evidence_weight), dtype=xb.dtype, device=xb.device)
        else:
            w = self.scope.responsibility(xb)
            gamma = float(evidence_weight) * _taper_rev_weight(w, cutoff=self.rev_cutoff)

        if float(gamma.max().item()) <= 0.0:
            return self.clone()

        phi = self._augment(xb)
        B_old = self.G @ self.W
        pred_old = phi @ self.W
        res_sq = ((yb - pred_old) ** 2).mean(dim=-1)

        weighted_phi = phi * gamma.unsqueeze(-1)
        G_new = self.G + weighted_phi.t() @ phi
        B_new = B_old + weighted_phi.t() @ yb
        W_new = torch.linalg.solve(G_new.double(), B_new.double()).to(G_new.dtype)

        return ContinuousChartCarrier(
            scope=self.scope.clone(),
            in_dim=self.in_dim,
            out_dim=self.out_dim,
            G=G_new,
            W=W_new,
            lam=float(self.lam),
            weight_sum=float(self.weight_sum + gamma.sum().item()),
            sq_residual_sum=float(self.sq_residual_sum + (gamma * res_sq).sum().item()),
            rev_cutoff=float(self.rev_cutoff),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "continuous_chart",
            "scope": self.scope.to_dict(),
            "in_dim": int(self.in_dim),
            "out_dim": int(self.out_dim),
            "G": self.G.detach().cpu().tolist(),
            "W": self.W.detach().cpu().tolist(),
            "lam": float(self.lam),
            "weight_sum": float(self.weight_sum),
            "sq_residual_sum": float(self.sq_residual_sum),
            "rev_cutoff": float(self.rev_cutoff),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContinuousChartCarrier":
        return cls(
            scope=ScopeChartSpec.from_dict(data["scope"]),
            in_dim=int(data["in_dim"]),
            out_dim=int(data["out_dim"]),
            G=torch.tensor(data["G"], dtype=torch.float64),
            W=torch.tensor(data["W"], dtype=torch.float64),
            lam=float(data.get("lam", 1e-2)),
            weight_sum=float(data.get("weight_sum", 0.0)),
            sq_residual_sum=float(data.get("sq_residual_sum", 0.0)),
            rev_cutoff=float(data.get("rev_cutoff", 1e-3)),
        )


class ExplicitMorphismCarrier(CausalProcess):
    """Unified Process Morphism base (`D -> D`, `Port -> Port`) inheriting `CausalProcess`."""

    kind: str = "base"

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "ExplicitMorphismCarrier":
        raise NotImplementedError

    def run(self, x: Any) -> tuple[Any, float, ContHandle]:
        pred, w, var = self.predict(x)
        w_t = w if isinstance(w, torch.Tensor) else torch.tensor(float(w))
        sink_mass = float((1.0 - w_t.clamp(0.0, 1.0)).mean().item())
        return (
            pred,
            sink_mass,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=pred,
                sink_mass=sink_mass,
                aux=var,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["ExplicitMorphismCarrier", Feedback | None]:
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
        if (
            hasattr(self, "solved_weight")
            and isinstance(x_ev, torch.Tensor)
            and isinstance(y_ev, torch.Tensor)
            and isinstance(cont.output_snapshot, torch.Tensor)
        ):
            A = self.solved_weight()[:-1, :].to(dtype=torch.float64, device=x_ev.device)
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

    def clone(self) -> "ExplicitMorphismCarrier":
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplicitMorphismCarrier":
        kind = data["kind"]
        if kind == "linear_affine_op":
            return LinearAffineOp.from_dict(data)
        if kind == "smooth_piecewise_op":
            return SmoothGatedPiecewiseOp.from_dict(data)
        if kind == "seq_compose_op":
            return SeqComposeOp.from_dict(data)
        if kind == "higher_order_combinator_op":
            return HigherOrderCombinatorOp.from_dict(data)
        if kind == "body_self_policy_op":
            return BodySelfPolicyOp.from_dict(data)
        if kind == "meta_revision_process":
            return MetaRevisionProcess.from_dict(data)
        if kind == "wood_generator_process":
            return WoodGeneratorProcess.from_dict(data)
        if kind in (
            "ep_dual_causal_op",
            "membrane_byte_perception_op",
            "temporal_state_op",
            "port_action_holon_op",
        ):
            from mengli_kanli.holon_matter import (
                EPDualCausalOp,
                MembraneBytePerceptionOp,
                PortActionHolonOp,
                TemporalStateOp,
            )

            if kind == "ep_dual_causal_op":
                return EPDualCausalOp.from_dict(data)
            if kind == "membrane_byte_perception_op":
                return MembraneBytePerceptionOp.from_dict(data)
            if kind == "temporal_state_op":
                return TemporalStateOp.from_dict(data)
            return PortActionHolonOp.from_dict(data)
        raise ValueError(f"Unknown ExplicitMorphismCarrier kind: {kind}")


@dataclass
class LinearAffineOp(ExplicitMorphismCarrier):
    """Natural sufficient-statistics affine operator `(G, B)` dual to ContinuousChartCarrier."""

    scope: ScopeChartSpec
    in_dim: int
    out_dim: int
    G: torch.Tensor
    B: torch.Tensor
    lam: float = 1e-2
    weight_sum: float = 0.0
    sq_residual_sum: float = 0.0
    rev_cutoff: float = 1e-3
    kind: str = "linear_affine_op"

    @classmethod
    def create(
        cls,
        scope: ScopeChartSpec,
        in_dim: int,
        out_dim: int,
        *,
        lam: float = 1e-2,
        dtype: torch.dtype = torch.float64,
    ) -> "LinearAffineOp":
        aug = in_dim + 1
        return cls(
            scope=scope.clone(),
            in_dim=in_dim,
            out_dim=out_dim,
            G=torch.eye(aug, dtype=dtype) * lam,
            B=torch.zeros(aug, out_dim, dtype=dtype),
            lam=lam,
        )

    def clone(self) -> "LinearAffineOp":
        return LinearAffineOp(
            scope=self.scope.clone(),
            in_dim=self.in_dim,
            out_dim=self.out_dim,
            G=self.G.detach().clone(),
            B=self.B.detach().clone(),
            lam=float(self.lam),
            weight_sum=float(self.weight_sum),
            sq_residual_sum=float(self.sq_residual_sum),
            rev_cutoff=float(self.rev_cutoff),
        )

    def solved_weight(self) -> torch.Tensor:
        return torch.linalg.solve(self.G.double(), self.B.double()).to(self.G.dtype)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        ones = torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
        return torch.cat([x, ones], dim=-1)

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        xb_w = xb.to(dtype=self.G.dtype, device=self.G.device)
        phi = self._augment(xb_w)
        W = self.solved_weight()
        pred = phi @ W
        w = self.scope.responsibility(xb_w)
        solved = torch.linalg.solve(self.G, phi.t()).t()
        lev = (phi * solved).sum(dim=-1).clamp(min=0.0)
        res_var = max(1e-4, self.sq_residual_sum / max(1.0, self.weight_sum))
        var = res_var * (1.0 + lev)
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
    ) -> "LinearAffineOp":
        xb = x_ev.unsqueeze(0) if x_ev.dim() == 1 else x_ev
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        xb = xb.to(dtype=self.G.dtype, device=self.G.device)
        yb = yb.to(dtype=self.G.dtype, device=self.G.device)

        if force_full_weight:
            gamma = torch.full((xb.shape[0],), float(evidence_weight), dtype=xb.dtype, device=xb.device)
        else:
            w = self.scope.responsibility(xb)
            gamma = float(evidence_weight) * _taper_rev_weight(w, cutoff=self.rev_cutoff)

        if float(gamma.max().item()) <= 0.0:
            return self.clone()

        phi = self._augment(xb)
        W_old = self.solved_weight()
        pred_old = phi @ W_old
        res_sq = ((yb - pred_old) ** 2).mean(dim=-1)
        weighted_phi = phi * gamma.unsqueeze(-1)
        return LinearAffineOp(
            scope=self.scope.clone(),
            in_dim=self.in_dim,
            out_dim=self.out_dim,
            G=self.G + weighted_phi.t() @ phi,
            B=self.B + weighted_phi.t() @ yb,
            lam=float(self.lam),
            weight_sum=float(self.weight_sum + gamma.sum().item()),
            sq_residual_sum=float(self.sq_residual_sum + (gamma * res_sq).sum().item()),
            rev_cutoff=float(self.rev_cutoff),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "scope": self.scope.to_dict(),
            "in_dim": int(self.in_dim),
            "out_dim": int(self.out_dim),
            "G": self.G.detach().cpu().tolist(),
            "B": self.B.detach().cpu().tolist(),
            "lam": float(self.lam),
            "weight_sum": float(self.weight_sum),
            "sq_residual_sum": float(self.sq_residual_sum),
            "rev_cutoff": float(self.rev_cutoff),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearAffineOp":
        return cls(
            scope=ScopeChartSpec.from_dict(data["scope"]),
            in_dim=int(data["in_dim"]),
            out_dim=int(data["out_dim"]),
            G=torch.tensor(data["G"], dtype=torch.float64),
            B=torch.tensor(data["B"], dtype=torch.float64),
            lam=float(data.get("lam", 1e-2)),
            weight_sum=float(data.get("weight_sum", 0.0)),
            sq_residual_sum=float(data.get("sq_residual_sum", 0.0)),
            rev_cutoff=float(data.get("rev_cutoff", 1e-3)),
        )


@dataclass
class SmoothGatedPiecewiseOp(ExplicitMorphismCarrier):
    """Multi-branch piecewise smooth morphism resulting from contradiction-driven bifurcation."""

    branches: list[ExplicitMorphismCarrier]
    in_dim: int
    out_dim: int
    kind: str = "smooth_piecewise_op"

    def clone(self) -> "SmoothGatedPiecewiseOp":
        return SmoothGatedPiecewiseOp(
            branches=[b.clone() for b in self.branches],
            in_dim=self.in_dim,
            out_dim=self.out_dim,
        )

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        preds, weights, vars_ = [], [], []
        for branch in self.branches:
            p, w, v = branch.predict(xb)
            preds.append(p)
            weights.append(w)
            vars_.append(v)
        W_stack = torch.stack(weights, dim=0)  # [M, B]
        P_stack = torch.stack(preds, dim=0)  # [M, B, out_dim]
        V_stack = torch.stack(vars_, dim=0)  # [M, B]
        total_w = W_stack.sum(dim=0).clamp(min=1e-9)
        norm_w = W_stack / total_w.unsqueeze(0)
        mean_pred = (norm_w.unsqueeze(-1) * P_stack).sum(dim=0)
        # Noisy-OR union coverage across branches: 1 - prod(1 - w_i)
        union_w = 1.0 - torch.prod(1.0 - W_stack.clamp(0.0, 1.0), dim=0)
        # Aleatoric + epistemic mixture dispersion
        disagreement = ((P_stack - mean_pred.unsqueeze(0)) ** 2).mean(dim=-1)
        mix_var = (norm_w * (V_stack + disagreement)).sum(dim=0)
        if single:
            return mean_pred.squeeze(0), union_w.squeeze(0), mix_var.squeeze(0)
        return mean_pred, union_w, mix_var

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "SmoothGatedPiecewiseOp":
        return SmoothGatedPiecewiseOp(
            branches=[
                b.revise(x_ev, y_ev, evidence_weight=evidence_weight, force_full_weight=force_full_weight)
                for b in self.branches
            ],
            in_dim=self.in_dim,
            out_dim=self.out_dim,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "in_dim": int(self.in_dim),
            "out_dim": int(self.out_dim),
            "branches": [b.to_dict() for b in self.branches],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SmoothGatedPiecewiseOp":
        return cls(
            branches=[ExplicitMorphismCarrier.from_dict(b) for b in data["branches"]],
            in_dim=int(data["in_dim"]),
            out_dim=int(data["out_dim"]),
        )


@dataclass
class SeqComposeOp(ExplicitMorphismCarrier):
    """Context-wired sequential causal composition `second_op o_Xi first_op`."""

    first_op: ExplicitMorphismCarrier
    second_op: ExplicitMorphismCarrier
    context_sig: ExogenousContextSig = field(default_factory=ExogenousContextSig)
    kind: str = "seq_compose_op"

    def clone(self) -> "SeqComposeOp":
        return SeqComposeOp(
            first_op=self.first_op.clone(),
            second_op=self.second_op.clone(),
            context_sig=self.context_sig,
        )

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mid, w1, v1 = self.first_op.predict(x)
        out, w2, v2 = self.second_op.predict(mid)
        return out, w1 * w2, v1 + v2

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "SeqComposeOp":
        mid, _, _ = self.first_op.predict(x_ev)
        new_second = self.second_op.revise(
            mid.detach(), y_ev, evidence_weight=evidence_weight, force_full_weight=force_full_weight
        )
        return SeqComposeOp(
            first_op=self.first_op.clone(),
            second_op=new_second,
            context_sig=self.context_sig,
        )

    def run(self, x: Any) -> tuple[Any, float, ContHandle]:
        mid, s1, c1 = self.first_op.run(x)
        out, s2, c2 = self.second_op.run(mid)
        sink_joint = 1.0 - (1.0 - max(0.0, min(1.0, s1))) * (1.0 - max(0.0, min(1.0, s2)))
        return (
            out,
            float(sink_joint),
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=out,
                sink_mass=float(sink_joint),
                aux=(c1, c2),
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["SeqComposeOp", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        c1, c2 = cont.aux
        second_new, fb_mid = self.second_op.rev(c2, fb_out)
        if fb_mid is not None:
            first_new, fb_in = self.first_op.rev(c1, fb_mid)
        else:
            first_new = self.first_op.clone()
            fb_in = None
        return SeqComposeOp(first_op=first_new, second_op=second_new, context_sig=self.context_sig), fb_in

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "first_op": self.first_op.to_dict(),
            "second_op": self.second_op.to_dict(),
            "context_sig": self.context_sig.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SeqComposeOp":
        return cls(
            first_op=ExplicitMorphismCarrier.from_dict(data["first_op"]),
            second_op=ExplicitMorphismCarrier.from_dict(data["second_op"]),
            context_sig=ExogenousContextSig.from_dict(data.get("context_sig", {})),
        )


@dataclass
class HigherOrderCombinatorOp(ExplicitMorphismCarrier):
    """First-class higher-order generator `((D -> S D) -> (D -> S D))` accepting morphisms as inputs."""

    combinator_name: str
    arg_morphisms: list[ExplicitMorphismCarrier]
    residual_scale: float = 1.0
    context_sig: ExogenousContextSig = field(default_factory=ExogenousContextSig)
    kind: str = "higher_order_combinator_op"

    def clone(self) -> "HigherOrderCombinatorOp":
        return HigherOrderCombinatorOp(
            combinator_name=self.combinator_name,
            arg_morphisms=[m.clone() for m in self.arg_morphisms],
            residual_scale=float(self.residual_scale),
            context_sig=self.context_sig,
        )

    def apply_morphisms(self, *morphisms: ExplicitMorphismCarrier) -> "ExplicitMorphismCarrier":
        """Evaluates the higher-order combinator on new input morphisms to return a new executable op."""
        if len(morphisms) == 0:
            return self.clone()
        if self.combinator_name == "compose_chain":
            cur = morphisms[0].clone()
            for nxt in morphisms[1:]:
                cur = SeqComposeOp(first_op=cur, second_op=nxt.clone(), context_sig=self.context_sig)
            return cur
        if self.combinator_name == "residual_blend":
            return HigherOrderCombinatorOp(
                combinator_name="residual_blend",
                arg_morphisms=[m.clone() for m in morphisms],
                residual_scale=self.residual_scale,
                context_sig=self.context_sig,
            )
        return HigherOrderCombinatorOp(
            combinator_name=self.combinator_name,
            arg_morphisms=[m.clone() for m in morphisms],
            residual_scale=self.residual_scale,
            context_sig=self.context_sig,
        )

    def materialize(self) -> ExplicitMorphismCarrier:
        if self.combinator_name == "compose_chain" and len(self.arg_morphisms) >= 2:
            cur: ExplicitMorphismCarrier = self.arg_morphisms[0]
            for nxt in self.arg_morphisms[1:]:
                cur = SeqComposeOp(first_op=cur, second_op=nxt, context_sig=self.context_sig)
            return cur
        if len(self.arg_morphisms) == 1:
            return self.arg_morphisms[0]
        return self

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.combinator_name == "compose_chain" and len(self.arg_morphisms) >= 1:
            return self.materialize().predict(x)
        if self.combinator_name == "residual_blend" and len(self.arg_morphisms) >= 1:
            p0, w0, v0 = self.arg_morphisms[0].predict(x)
            total_p = p0
            total_w = w0
            total_v = v0
            for m in self.arg_morphisms[1:]:
                pm, wm, vm = m.predict(x)
                total_p = total_p + self.residual_scale * pm
                total_w = 1.0 - (1.0 - total_w) * (1.0 - wm)
                total_v = total_v + vm
            return total_p, total_w, total_v
        raise ValueError(f"Unsupported HigherOrderCombinatorOp configuration: {self.combinator_name}")

    def revise(
        self,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> "HigherOrderCombinatorOp":
        if self.combinator_name == "compose_chain" and len(self.arg_morphisms) >= 2:
            # Propagate intermediate state through prefix and revise last stage cleanly
            h = x_ev
            for m in self.arg_morphisms[:-1]:
                h, _, _ = m.predict(h)
            updated_last = self.arg_morphisms[-1].revise(
                h.detach(), y_ev, evidence_weight=evidence_weight, force_full_weight=force_full_weight
            )
            return HigherOrderCombinatorOp(
                combinator_name=self.combinator_name,
                arg_morphisms=[m.clone() for m in self.arg_morphisms[:-1]] + [updated_last],
                residual_scale=self.residual_scale,
                context_sig=self.context_sig,
            )
        return HigherOrderCombinatorOp(
            combinator_name=self.combinator_name,
            arg_morphisms=[
                m.revise(x_ev, y_ev, evidence_weight=evidence_weight, force_full_weight=force_full_weight)
                for m in self.arg_morphisms
            ],
            residual_scale=self.residual_scale,
            context_sig=self.context_sig,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "combinator_name": self.combinator_name,
            "arg_morphisms": [m.to_dict() for m in self.arg_morphisms],
            "residual_scale": float(self.residual_scale),
            "context_sig": self.context_sig.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HigherOrderCombinatorOp":
        return cls(
            combinator_name=str(data["combinator_name"]),
            arg_morphisms=[ExplicitMorphismCarrier.from_dict(m) for m in data["arg_morphisms"]],
            residual_scale=float(data.get("residual_scale", 1.0)),
            context_sig=ExogenousContextSig.from_dict(data.get("context_sig", {})),
        )


@dataclass
class BodySelfPolicyOp(ExplicitMorphismCarrier):
    """Body's own inquiry/split/action-gating parameters represented as a mutable first-class ocean citizen."""

    inquiry_sink_threshold: float = 0.35
    voi_cost_scale: float = 0.22
    split_z_threshold: float = 2.8
    split_min_support: float = 2.5
    default_chart_sharpness: float = 4.0
    kind: str = "body_self_policy_op"

    def clone(self) -> "BodySelfPolicyOp":
        return BodySelfPolicyOp(
            inquiry_sink_threshold=float(self.inquiry_sink_threshold),
            voi_cost_scale=float(self.voi_cost_scale),
            split_z_threshold=float(self.split_z_threshold),
            split_min_support=float(self.split_min_support),
            default_chart_sharpness=float(self.default_chart_sharpness),
        )

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates action-gating score vector `[should_inquire_logit, expected_net_voi]` from `[sink_mass, info_gain, cost]`."""
        single = x.dim() == 1
        xb = x.unsqueeze(0) if single else x
        sink = xb[..., 0]
        gain = xb[..., 1] if xb.shape[-1] > 1 else torch.zeros_like(sink)
        cost = xb[..., 2] if xb.shape[-1] > 2 else torch.zeros_like(sink)
        net_voi = gain - self.voi_cost_scale * cost + 0.1 * (sink - self.inquiry_sink_threshold)
        score = torch.sigmoid(8.0 * net_voi)
        out = torch.stack([net_voi, score], dim=-1)
        w = torch.ones_like(sink)
        v = torch.full_like(sink, 1e-4)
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
    ) -> "BodySelfPolicyOp":
        """Bounded meta-policy calibration from realized `(predicted_gain, realized_gain)` evidence."""
        xb = x_ev.unsqueeze(0) if x_ev.dim() == 1 else x_ev
        yb = y_ev.unsqueeze(0) if y_ev.dim() == 1 else y_ev
        realized_net = float(yb[..., 0].mean().item())
        predicted_net = float(xb[..., 1].mean().item()) - self.voi_cost_scale * float(
            xb[..., 2].mean().item() if xb.shape[-1] > 2 else 0.0
        )
        err = realized_net - predicted_net
        # Conservative bounded adaptation keeping survival margins intact
        new_cost_scale = min(0.85, max(0.12, self.voi_cost_scale - 0.03 * evidence_weight * err))
        new_sink_thr = min(0.85, max(0.05, self.inquiry_sink_threshold - 0.02 * evidence_weight * err))
        return BodySelfPolicyOp(
            inquiry_sink_threshold=float(new_sink_thr),
            voi_cost_scale=float(new_cost_scale),
            split_z_threshold=float(self.split_z_threshold),
            split_min_support=float(self.split_min_support),
            default_chart_sharpness=float(self.default_chart_sharpness),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["BodySelfPolicyOp", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        if fb_out.origin != EvidenceOrigin.REAL_MEMBRANE:
            return self.clone(), None
        y_val = fb_out.target_value
        if not isinstance(y_val, torch.Tensor):
            y_val = torch.tensor([float(fb_out.net_negentropy_gain)], dtype=torch.float32)
        nxt = self.revise(cont.input_snapshot, y_val, evidence_weight=fb_out.weight)
        return nxt, Feedback(
            origin=fb_out.origin,
            target_value={"policy_updated": True, "net_negentropy_gain": fb_out.net_negentropy_gain},
            evidence_id=fb_out.evidence_id,
            interlocutor=fb_out.interlocutor,
            is_interventional=True,
            net_negentropy_gain=fb_out.net_negentropy_gain,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "inquiry_sink_threshold": float(self.inquiry_sink_threshold),
            "voi_cost_scale": float(self.voi_cost_scale),
            "split_z_threshold": float(self.split_z_threshold),
            "split_min_support": float(self.split_min_support),
            "default_chart_sharpness": float(self.default_chart_sharpness),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BodySelfPolicyOp":
        return cls(
            inquiry_sink_threshold=float(data.get("inquiry_sink_threshold", 0.35)),
            voi_cost_scale=float(data.get("voi_cost_scale", 0.22)),
            split_z_threshold=float(data.get("split_z_threshold", 2.8)),
            split_min_support=float(data.get("split_min_support", 2.5)),
            default_chart_sharpness=float(data.get("default_chart_sharpness", 4.0)),
        )


class CarrierBridgeEngine:
    """Bidirectional transport T_12 / T_21 & GPT §6 commutativity witness checker."""

    @staticmethod
    def transport_chart_to_morphism(chart: ContinuousChartCarrier) -> LinearAffineOp:
        G64 = chart.G.detach().to(dtype=torch.float64).clone()
        W64 = chart.W.detach().to(dtype=torch.float64).clone()
        return LinearAffineOp(
            scope=chart.scope.clone(),
            in_dim=chart.in_dim,
            out_dim=chart.out_dim,
            G=G64,
            B=G64 @ W64,
            lam=float(chart.lam),
            weight_sum=float(chart.weight_sum),
            sq_residual_sum=float(chart.sq_residual_sum),
            rev_cutoff=float(chart.rev_cutoff),
        )

    @staticmethod
    def transport_morphism_to_chart(morph: LinearAffineOp) -> ContinuousChartCarrier:
        return ContinuousChartCarrier(
            scope=morph.scope.clone(),
            in_dim=morph.in_dim,
            out_dim=morph.out_dim,
            G=morph.G.detach().clone(),
            W=morph.solved_weight().detach().clone(),
            lam=float(morph.lam),
            weight_sum=float(morph.weight_sum),
            sq_residual_sum=float(morph.sq_residual_sum),
            rev_cutoff=float(morph.rev_cutoff),
        )

    @classmethod
    def verify_transport_revision_commutativity(
        cls,
        chart: ContinuousChartCarrier,
        x_ev: torch.Tensor,
        y_ev: torch.Tensor,
        queries: torch.Tensor,
        evidence_weight: float = 1.0,
        *,
        force_full_weight: bool = False,
    ) -> dict[str, float]:
        """Measures `d_Q(T12(Rev1(r, e)), Rev2(T12(r), e))` on declared query probes."""
        morph0 = cls.transport_chart_to_morphism(chart)

        # Static transport fidelity before revision
        p_c0, w_c0, _ = chart.predict(queries)
        p_m0, w_m0, _ = morph0.predict(queries)
        static_pred_diff = float((p_c0 - p_m0).abs().max().item())
        static_resp_diff = float((w_c0 - w_m0).abs().max().item())

        # Path 1: Revise in Chart -> Transport to Morphism
        chart_rev = chart.revise(x_ev, y_ev, evidence_weight=evidence_weight, force_full_weight=force_full_weight)
        path1_morph = cls.transport_chart_to_morphism(chart_rev)

        # Path 2: Transport to Morphism -> Revise in Morphism
        path2_morph = morph0.revise(x_ev, y_ev, evidence_weight=evidence_weight, force_full_weight=force_full_weight)

        p1, w1, v1 = path1_morph.predict(queries)
        p2, w2, v2 = path2_morph.predict(queries)

        pred_commute_max = float((p1 - p2).abs().max().item())
        pred_commute_rms = float(torch.sqrt(((p1 - p2) ** 2).mean()).item())
        resp_commute_max = float((w1 - w2).abs().max().item())
        var_commute_max = float((v1 - v2).abs().max().item())
        param_diff_max = float((path1_morph.B - path2_morph.B).abs().max().item())

        return {
            "static_pred_diff": static_pred_diff,
            "static_resp_diff": static_resp_diff,
            "pred_commute_max": pred_commute_max,
            "pred_commute_rms": pred_commute_rms,
            "resp_commute_max": resp_commute_max,
            "var_commute_max": var_commute_max,
            "param_diff_max": param_diff_max,
        }
