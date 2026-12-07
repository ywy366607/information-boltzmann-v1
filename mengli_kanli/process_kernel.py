"""Unified Irreducible Causal Matter Kernel (`一气流行 · 可塑因果过程唯一内核`).

Converges `CausalOcean` (Water), `CausalFire` (Fire), `WoodGeneratorProcess` (Wood), and
`MetaRevisionProcess` (Metal) onto ONE bidirectional coinductive primitive `CausalProcess[I, O]`:

  1. `run : x -> (y, w, cont_handle)` (forward causal execution emitting an addressed continuation);
  2. `rev : (cont_handle, fb_out) -> (next_proc, fb_in)` (backward plasticity & credit return);
  3. `compose` / `tensor` with strict `PortType` boundary enforcement (`PortTypeMismatchError`);
  4. `replace` gated by coinductive `PlasticBisim` (`≈_plast`) and `LazyCompiledProcess`
     (zero cold compute on fast forward `run`; cold-provenance wake-up on structural surprise);
  5. `MetaRevisionProcess` (`ℳ`) & `WoodGeneratorProcess` (`𝒲`) as first-class `CausalProcess`es
     strictly governed by the External Membrane Negentropy Gate (`REAL_MEMBRANE` & net > 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, Callable

import torch

from mengli_kanli.schema import (
    CausalId,
    EvidenceOrigin,
    ValidationLevel,
    VersionId,
)


class PortTypeMismatchError(TypeError):
    """Raised when attempting to sequentially compose processes with incompatible PortTypes."""


class PlasticBisimViolationError(ValueError):
    """Raised when candidate replacement violates behavioral or future-plasticity equivalence."""


@dataclass(frozen=True)
class PortType:
    """Typed causal boundary combining syntactic port identity, recipient lock, and causal rank."""

    kind: str
    dim_or_sig: int | str
    port_id: str | None = None
    causal_rank: str = ValidationLevel.OBSERVATIONAL.value
    left: "PortType | None" = None
    right: "PortType | None" = None

    @classmethod
    def matter(cls, dim: int, *, rank: str = ValidationLevel.INTERVENTIONAL.value) -> "PortType":
        return cls(kind="matter_D", dim_or_sig=int(dim), port_id=None, causal_rank=rank)

    @classmethod
    def utf8(cls) -> "PortType":
        return cls(kind="utf8_bytes", dim_or_sig="utf8", port_id=None, causal_rank=ValidationLevel.OBSERVATIONAL.value)

    @classmethod
    def need(cls, recipient: str) -> "PortType":
        return cls(kind="need", dim_or_sig=f"need:{recipient}", port_id=recipient, causal_rank=ValidationLevel.INTERVENTIONAL.value)

    @classmethod
    def utt(cls, recipient: str) -> "PortType":
        return cls(kind="utt", dim_or_sig=f"utt:{recipient}", port_id=recipient, causal_rank=ValidationLevel.INTERVENTIONAL.value)

    @classmethod
    def receipt(cls, recipient: str) -> "PortType":
        return cls(kind="receipt", dim_or_sig=f"receipt:{recipient}", port_id=recipient, causal_rank=ValidationLevel.INTERVENTIONAL.value)

    @classmethod
    def meta(cls, sig: str = "meta_rule") -> "PortType":
        return cls(kind="meta", dim_or_sig=sig, port_id=None, causal_rank=ValidationLevel.COUNTERFACTUAL.value)

    @classmethod
    def tensor(cls, left: "PortType", right: "PortType") -> "PortType":
        return cls(
            kind="tensor",
            dim_or_sig=f"({left.dim_or_sig}*{right.dim_or_sig})",
            port_id=None,
            causal_rank=left.causal_rank,
            left=left,
            right=right,
        )

    def is_compatible_with(self, other: "PortType") -> bool:
        if self.kind != other.kind or self.dim_or_sig != other.dim_or_sig:
            return False
        if self.port_id != other.port_id:
            return False
        if self.kind == "tensor":
            if self.left is None or self.right is None or other.left is None or other.right is None:
                return False
            return self.left.is_compatible_with(other.left) and self.right.is_compatible_with(other.right)
        return True

    def __str__(self) -> str:
        pid = f"@{self.port_id}" if self.port_id else ""
        return f"Port({self.kind}:{self.dim_or_sig}{pid},{self.causal_rank})"


@dataclass(frozen=True)
class ContHandle:
    """Addressed continuation emitted by forward `run` and consumed by backward `rev`."""

    in_port: PortType
    out_port: PortType
    input_snapshot: Any
    output_snapshot: Any
    sink_mass: float = 0.0
    vid: VersionId | None = None
    aux: Any = None


@dataclass(frozen=True)
class Feedback:
    """Causal feedback carried backward across `rev` (includes origin and net negentropy signal)."""

    origin: EvidenceOrigin
    target_value: Any
    evidence_id: str = "fb"
    interlocutor: str = "ambient"
    is_interventional: bool = False
    weight: float = 1.0
    metabolic_cost: float = 0.0
    net_negentropy_gain: float = 0.0
    timestamp: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlasticBisimWitness:
    """Certificate recording empirical forward + backward plastic equivalence across probes & feedbacks."""

    original_label: str
    candidate_label: str
    num_probes: int
    num_feedbacks: int
    max_forward_diff: float
    max_backward_fb_diff: float
    max_next_forward_diff: float
    tol: float
    verified: bool


def _value_diff(a: Any, b: Any) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    if isinstance(a, Feedback) and isinstance(b, Feedback):
        return _feedback_diff(a, b)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape:
            return float("inf")
        return float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item()) if a.numel() > 0 else 0.0
    if isinstance(a, tuple) and isinstance(b, tuple):
        if len(a) != len(b):
            return float("inf")
        return max((_value_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return float("inf")
        return max((_value_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return 0.0 if a == b else float("inf")


def _feedback_diff(f1: Feedback | None, f2: Feedback | None) -> float:
    if f1 is None and f2 is None:
        return 0.0
    if f1 is None or f2 is None:
        return float("inf")
    if f1.origin != f2.origin or f1.interlocutor != f2.interlocutor:
        return float("inf")
    return _value_diff(f1.target_value, f2.target_value)


class CausalProcess:
    """Single irreducible bidirectional causal-matter primitive (`run`, `rev`, `compose`, `tensor`)."""

    @property
    def in_port(self) -> PortType:
        dim = getattr(self, "in_dim", None)
        if isinstance(dim, int):
            return PortType.matter(dim)
        return PortType.meta("generic_in")

    @property
    def out_port(self) -> PortType:
        dim = getattr(self, "out_dim", None)
        if isinstance(dim, int):
            return PortType.matter(dim)
        return PortType.meta("generic_out")

    @staticmethod
    def _enforce_real_feedback(fb_out: Feedback) -> None:
        if fb_out.origin == EvidenceOrigin.IMAGINED:
            raise PermissionError("IMAGINED feedback is strictly forbidden from revising any CausalProcess")

    def run(self, x: Any) -> tuple[Any, float, ContHandle]:
        raise NotImplementedError(f"{type(self).__name__}.run must be implemented")

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["CausalProcess", Feedback | None]:
        raise NotImplementedError(f"{type(self).__name__}.rev must be implemented")

    def clone(self) -> "CausalProcess":
        raise NotImplementedError(f"{type(self).__name__}.clone must be implemented")


@dataclass
class SeqProcess(CausalProcess):
    """Port-checked sequential composition `second ∘ first` propagating `run` forward and `rev` backward."""

    first: CausalProcess
    second: CausalProcess
    kind: str = "seq_process"

    def __post_init__(self) -> None:
        if not self.first.out_port.is_compatible_with(self.second.in_port):
            raise PortTypeMismatchError(
                f"Sequential compose blocked: {self.first.out_port} != {self.second.in_port}"
            )

    @property
    def in_port(self) -> PortType:
        return self.first.in_port

    @property
    def out_port(self) -> PortType:
        return self.second.out_port

    def clone(self) -> "SeqProcess":
        return SeqProcess(first=self.first.clone(), second=self.second.clone())

    def run(self, x: Any) -> tuple[Any, float, ContHandle]:
        mid, s1, c1 = self.first.run(x)
        out, s2, c2 = self.second.run(mid)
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

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["SeqProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        c1, c2 = cont.aux
        second_new, fb_mid = self.second.rev(c2, fb_out)
        if fb_mid is not None:
            first_new, fb_in = self.first.rev(c1, fb_mid)
        else:
            first_new = self.first.clone()
            fb_in = None
        return SeqProcess(first=first_new, second=second_new), fb_in


@dataclass
class ParProcess(CausalProcess):
    """Parallel tensor composition `left ⊗ right` with zero cross-branch plasticity crosstalk."""

    left: CausalProcess
    right: CausalProcess
    kind: str = "par_process"

    @property
    def in_port(self) -> PortType:
        return PortType.tensor(self.left.in_port, self.right.in_port)

    @property
    def out_port(self) -> PortType:
        return PortType.tensor(self.left.out_port, self.right.out_port)

    def clone(self) -> "ParProcess":
        return ParProcess(left=self.left.clone(), right=self.right.clone())

    def run(self, x: Any) -> tuple[Any, float, ContHandle]:
        x_l, x_r = x
        y_l, s_l, c_l = self.left.run(x_l)
        y_r, s_r, c_r = self.right.run(x_r)
        sink_joint = 1.0 - (1.0 - max(0.0, min(1.0, s_l))) * (1.0 - max(0.0, min(1.0, s_r)))
        out = (y_l, y_r)
        return (
            out,
            float(sink_joint),
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=out,
                sink_mass=float(sink_joint),
                aux=(c_l, c_r),
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["ParProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        c_l, c_r = cont.aux
        fb_l, fb_r = fb_out.target_value
        if fb_l is not None:
            f_left = fb_l if isinstance(fb_l, Feedback) else dc_replace(fb_out, target_value=fb_l)
            left_new, fb_in_l = self.left.rev(c_l, f_left)
        else:
            left_new, fb_in_l = self.left.clone(), None
        if fb_r is not None:
            f_right = fb_r if isinstance(fb_r, Feedback) else dc_replace(fb_out, target_value=fb_r)
            right_new, fb_in_r = self.right.rev(c_r, f_right)
        else:
            right_new, fb_in_r = self.right.clone(), None
        fb_in = dc_replace(fb_out, target_value=(fb_in_l, fb_in_r))
        return ParProcess(left=left_new, right=right_new), fb_in


def compose(first: CausalProcess, second: CausalProcess) -> SeqProcess:
    """Constructs port-checked sequential composition `second ∘ first`."""
    return SeqProcess(first=first, second=second)


def tensor(left: CausalProcess, right: CausalProcess) -> ParProcess:
    """Constructs isolated parallel tensor composition `left ⊗ right`."""
    return ParProcess(left=left, right=right)


@dataclass
class LazyCompiledProcess(CausalProcess):
    """Compiled fast process with inert cold provenance (`run` hits ONLY `fast_proc`).

    Forward `run` increments `fast_run_calls` and leaves `provenance_run_calls == 0` (old decomposed
    compute is turned off). Backward `rev` uses `fast_proc.rev` while deferring small calibrations;
    upon structural surprise (or shared downstream change), wakes `cold_provenance`, replays
    deferred feedbacks through the structural decomposition, and recompiles `fast_proc`.
    """

    fast_proc: CausalProcess
    cold_provenance: CausalProcess
    sync_fn: Callable[[CausalProcess], CausalProcess] | None = None
    surprise_tol: float = 0.05
    fast_run_calls: int = 0
    provenance_run_calls: int = 0
    unpack_events: int = 0
    deferred_steps: tuple[tuple[Any, Feedback], ...] = ()
    kind: str = "lazy_compiled_process"

    @property
    def in_port(self) -> PortType:
        return self.fast_proc.in_port

    @property
    def out_port(self) -> PortType:
        return self.fast_proc.out_port

    def clone(self) -> "LazyCompiledProcess":
        return LazyCompiledProcess(
            fast_proc=self.fast_proc.clone(),
            cold_provenance=self.cold_provenance.clone(),
            sync_fn=self.sync_fn,
            surprise_tol=float(self.surprise_tol),
            fast_run_calls=int(self.fast_run_calls),
            provenance_run_calls=int(self.provenance_run_calls),
            unpack_events=int(self.unpack_events),
            deferred_steps=tuple(self.deferred_steps),
        )

    def run(self, x: Any) -> tuple[Any, float, ContHandle]:
        self.fast_run_calls += 1
        y_f, s_f, c_f = self.fast_proc.run(x)
        return (
            y_f,
            s_f,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=x,
                output_snapshot=y_f,
                sink_mass=s_f,
                aux=c_f,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["LazyCompiledProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        err = _value_diff(fb_out.target_value, cont.output_snapshot)
        structural_surprise = bool(fb_out.metadata.get("structural_surprise", False)) or (
            err > self.surprise_tol
        )
        if not structural_surprise:
            fast_next, fb_in = self.fast_proc.rev(cont.aux, fb_out)
            return (
                LazyCompiledProcess(
                    fast_proc=fast_next,
                    cold_provenance=self.cold_provenance.clone(),
                    sync_fn=self.sync_fn,
                    surprise_tol=float(self.surprise_tol),
                    fast_run_calls=self.fast_run_calls,
                    provenance_run_calls=self.provenance_run_calls,
                    unpack_events=self.unpack_events,
                    deferred_steps=self.deferred_steps + ((cont.input_snapshot, fb_out),),
                ),
                fb_in,
            )

        # Structural surprise or shared upstream/downstream mutation: wake cold provenance!
        cold_cur = self.cold_provenance.clone()
        fb_in_final: Feedback | None = None
        for step_x, step_fb in list(self.deferred_steps) + [(cont.input_snapshot, fb_out)]:
            _, _, cold_cont = cold_cur.run(step_x)
            self.provenance_run_calls += 1
            cold_cur, fb_in_final = cold_cur.rev(cold_cont, step_fb)
        if self.sync_fn is not None:
            fast_recompiled = self.sync_fn(cold_cur)
        else:
            fast_recompiled, _ = self.fast_proc.rev(cont.aux, fb_out)
        return (
            LazyCompiledProcess(
                fast_proc=fast_recompiled,
                cold_provenance=cold_cur,
                sync_fn=self.sync_fn,
                surprise_tol=float(self.surprise_tol),
                fast_run_calls=self.fast_run_calls,
                provenance_run_calls=self.provenance_run_calls,
                unpack_events=self.unpack_events + 1,
                deferred_steps=(),
            ),
            fb_in_final,
        )


def verify_plastic_bisim(
    p1: CausalProcess,
    p2: CausalProcess,
    probes: list[Any] | torch.Tensor,
    feedbacks: list[Feedback],
    *,
    tol: float = 1e-6,
) -> PlasticBisimWitness:
    """Checks coinductive plastic equivalence `p1 ≈_plast p2`: forward AND future-revision closure."""
    if not p1.in_port.is_compatible_with(p2.in_port) or not p1.out_port.is_compatible_with(p2.out_port):
        return PlasticBisimWitness(
            original_label=type(p1).__name__,
            candidate_label=type(p2).__name__,
            num_probes=0,
            num_feedbacks=len(feedbacks),
            max_forward_diff=float("inf"),
            max_backward_fb_diff=float("inf"),
            max_next_forward_diff=float("inf"),
            tol=float(tol),
            verified=False,
        )
    probe_list = list(probes) if not isinstance(probes, torch.Tensor) else [probes[i] for i in range(probes.shape[0])]
    max_fwd = 0.0
    max_fb = 0.0
    max_next = 0.0
    for x in probe_list:
        y1, _, c1 = p1.run(x)
        y2, _, c2 = p2.run(x)
        max_fwd = max(max_fwd, _value_diff(y1, y2))
        for fb in feedbacks:
            n1, fbi1 = p1.rev(c1, fb)
            n2, fbi2 = p2.rev(c2, fb)
            if fbi1 is not None and fbi2 is not None:
                max_fb = max(max_fb, _feedback_diff(fbi1, fbi2))
            for q in probe_list:
                ny1, _, _ = n1.run(q)
                ny2, _, _ = n2.run(q)
                max_next = max(max_next, _value_diff(ny1, ny2))
    verified = (max_fwd <= tol) and (max_fb <= tol) and (max_next <= tol)
    return PlasticBisimWitness(
        original_label=type(p1).__name__,
        candidate_label=type(p2).__name__,
        num_probes=len(probe_list),
        num_feedbacks=len(feedbacks),
        max_forward_diff=max_fwd,
        max_backward_fb_diff=max_fb,
        max_next_forward_diff=max_next,
        tol=float(tol),
        verified=verified,
    )


def replace(
    original: CausalProcess,
    candidate: CausalProcess,
    probes: list[Any] | torch.Tensor,
    feedbacks: list[Feedback],
    *,
    lazy_unpack: bool = False,
    sync_fn: Callable[[CausalProcess], CausalProcess] | None = None,
    surprise_tol: float = 0.05,
    tol: float = 1e-6,
) -> tuple[CausalProcess, PlasticBisimWitness]:
    """Replaces `original` with `candidate` ONLY if certified by `PlasticBisim` (`≈_plast`)."""
    witness = verify_plastic_bisim(original, candidate, probes, feedbacks, tol=tol)
    if not witness.verified:
        raise PlasticBisimViolationError(
            f"PlasticBisim rejected replacement {type(original).__name__} -> {type(candidate).__name__}: "
            f"fwd={witness.max_forward_diff:.3e}, fb={witness.max_backward_fb_diff:.3e}, "
            f"next_fwd={witness.max_next_forward_diff:.3e} (tol={tol})"
        )
    if lazy_unpack:
        return (
            LazyCompiledProcess(
                fast_proc=candidate.clone(),
                cold_provenance=original.clone(),
                sync_fn=sync_fn,
                surprise_tol=float(surprise_tol),
            ),
            witness,
        )
    return candidate.clone(), witness


@dataclass
class MetaRevisionProcess(CausalProcess):
    """Metal (`ℳ`) Meta-Revision Process living inside `CausalOcean`, gated by External Negentropy.

    Evaluates structural ocean revision rules (`causalHierarchyGate`, interventional refutation,
    local counterexample split vs birth) as a real `CausalProcess`, and evolves ONLY when
    external `REAL_MEMBRANE` feedback delivers strictly positive `net_negentropy_gain`.
    """

    split_z_threshold: float = 2.8
    split_min_support: float = 2.5
    active_err_floor: float = 0.32
    refute_dist_threshold: float = 0.25
    shield_resp_threshold: float = 0.45
    crystallize_min_norm: float = 0.08
    enable_causal_hierarchy_shield: bool = True
    enable_interventional_refutation: bool = True
    revisions: int = 0
    cumulative_net_negentropy: float = 0.0
    rollback_count: int = 0
    kind: str = "meta_revision_process"

    @property
    def in_port(self) -> PortType:
        return PortType.meta("revision_context")

    @property
    def out_port(self) -> PortType:
        return PortType.meta("revision_decision")

    def clone(self) -> "MetaRevisionProcess":
        return MetaRevisionProcess(
            split_z_threshold=float(self.split_z_threshold),
            split_min_support=float(self.split_min_support),
            active_err_floor=float(self.active_err_floor),
            refute_dist_threshold=float(self.refute_dist_threshold),
            shield_resp_threshold=float(self.shield_resp_threshold),
            crystallize_min_norm=float(self.crystallize_min_norm),
            enable_causal_hierarchy_shield=bool(self.enable_causal_hierarchy_shield),
            enable_interventional_refutation=bool(self.enable_interventional_refutation),
            revisions=int(self.revisions),
            cumulative_net_negentropy=float(self.cumulative_net_negentropy),
            rollback_count=int(self.rollback_count),
        )

    def run(self, x: Any) -> tuple[dict[str, Any], float, ContHandle]:
        """Decides structural action (`shield` | `refute` | `split` | `revise`) from node metrics dict."""
        err_rms = float(x.get("active_err_rms", 0.0))
        base_sigma = float(x.get("base_sigma", 1e-2))
        n_wsum = float(x.get("n_wsum", 0.0))
        w_val = float(x.get("w_val", 0.0))
        eff_weight = float(x.get("eff_weight", 1.0))
        dist_to_parent = float(x.get("dist_to_parent", 999.0))
        ev_is_interv = bool(x.get("ev_is_interventional", False))
        node_is_obs = bool(x.get("node_is_observational", False))

        if self.enable_causal_hierarchy_shield and eff_weight <= 0.0:
            decision = {"mode": "shield", "significant": w_val >= self.shield_resp_threshold and err_rms > 0.18}
        else:
            refute_trig = (
                self.enable_interventional_refutation
                and ev_is_interv
                and node_is_obs
                and w_val >= 0.25
                and err_rms > self.active_err_floor
            )
            contradiction = (
                w_val >= 0.25
                and (
                    refute_trig
                    or (
                        n_wsum >= self.split_min_support
                        and err_rms > max(self.active_err_floor, self.split_z_threshold * base_sigma)
                    )
                )
            )
            if contradiction and refute_trig and dist_to_parent <= self.refute_dist_threshold:
                decision = {"mode": "interventional_refutation"}
            elif contradiction:
                decision = {"mode": "split"}
            else:
                decision = {"mode": "revise"}

        return (
            decision,
            0.0,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=dict(x),
                output_snapshot=decision,
                sink_mass=0.0,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["MetaRevisionProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        net_neg = float(fb_out.net_negentropy_gain)
        if net_neg == 0.0 and isinstance(fb_out.target_value, dict):
            net_neg = float(fb_out.target_value.get("realized_gain", 0.0)) - float(
                fb_out.target_value.get("metabolic_cost", fb_out.metabolic_cost)
            )
        if fb_out.origin != EvidenceOrigin.REAL_MEMBRANE or net_neg <= 0.0:
            nxt = self.clone()
            nxt.rollback_count += 1
            return nxt, None

        # Strictly positive real Membrane negentropy: perform bounded meta-evolution!
        nxt = self.clone()
        step = min(0.15, 0.04 * net_neg)
        hint = fb_out.target_value if isinstance(fb_out.target_value, dict) else {}
        if "split_z_delta" in hint:
            nxt.split_z_threshold = min(4.5, max(1.8, nxt.split_z_threshold + float(hint["split_z_delta"]) * step))
        else:
            nxt.split_z_threshold = min(4.5, max(1.8, nxt.split_z_threshold - 0.5 * step))
        if "crystallize_delta" in hint:
            nxt.crystallize_min_norm = min(0.45, max(0.03, nxt.crystallize_min_norm + float(hint["crystallize_delta"]) * step))
        nxt.revisions += 1
        nxt.cumulative_net_negentropy += net_neg
        return nxt, Feedback(
            origin=EvidenceOrigin.REAL_MEMBRANE,
            target_value={"meta_evolved": True, "net_negentropy_gain": net_neg},
            evidence_id=fb_out.evidence_id,
            interlocutor=fb_out.interlocutor,
            is_interventional=True,
            net_negentropy_gain=net_neg,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "split_z_threshold": float(self.split_z_threshold),
            "split_min_support": float(self.split_min_support),
            "active_err_floor": float(self.active_err_floor),
            "refute_dist_threshold": float(self.refute_dist_threshold),
            "shield_resp_threshold": float(self.shield_resp_threshold),
            "crystallize_min_norm": float(self.crystallize_min_norm),
            "enable_causal_hierarchy_shield": bool(self.enable_causal_hierarchy_shield),
            "enable_interventional_refutation": bool(self.enable_interventional_refutation),
            "revisions": int(self.revisions),
            "cumulative_net_negentropy": float(self.cumulative_net_negentropy),
            "rollback_count": int(self.rollback_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetaRevisionProcess":
        return cls(
            split_z_threshold=float(data.get("split_z_threshold", 2.8)),
            split_min_support=float(data.get("split_min_support", 2.5)),
            active_err_floor=float(data.get("active_err_floor", 0.32)),
            refute_dist_threshold=float(data.get("refute_dist_threshold", 0.25)),
            shield_resp_threshold=float(data.get("shield_resp_threshold", 0.45)),
            crystallize_min_norm=float(data.get("crystallize_min_norm", 0.08)),
            enable_causal_hierarchy_shield=bool(data.get("enable_causal_hierarchy_shield", True)),
            enable_interventional_refutation=bool(data.get("enable_interventional_refutation", True)),
            revisions=int(data.get("revisions", 0)),
            cumulative_net_negentropy=float(data.get("cumulative_net_negentropy", 0.0)),
            rollback_count=int(data.get("rollback_count", 0)),
        )


@dataclass
class WoodGeneratorProcess(CausalProcess):
    """Wood (`𝒲`) Higher-Order Process Synthesizer living inside `CausalOcean`.

    Takes pairs of `CausalProcess`es `(p, q)` as inputs inside the same process category and emits
    composed (or lazy-compiled) new processes; itself adapts strictly under positive external
    Membrane net negentropy.
    """

    auto_compile: bool = False
    surprise_tol: float = 0.05
    crystallize_min_energy: float = 0.10
    generated_count: int = 0
    revisions: int = 0
    cumulative_net_negentropy: float = 0.0
    rollback_count: int = 0
    kind: str = "wood_generator_process"

    @property
    def in_port(self) -> PortType:
        return PortType.meta("process_pair")

    @property
    def out_port(self) -> PortType:
        return PortType.meta("synthesized_process")

    def clone(self) -> "WoodGeneratorProcess":
        return WoodGeneratorProcess(
            auto_compile=bool(self.auto_compile),
            surprise_tol=float(self.surprise_tol),
            crystallize_min_energy=float(self.crystallize_min_energy),
            generated_count=int(self.generated_count),
            revisions=int(self.revisions),
            cumulative_net_negentropy=float(self.cumulative_net_negentropy),
            rollback_count=int(self.rollback_count),
        )

    def run(self, x: Any) -> tuple[CausalProcess, float, ContHandle]:
        if not isinstance(x, tuple) or len(x) < 2:
            raise TypeError("WoodGeneratorProcess expects `(first_proc, second_proc)` or `(first, second, compiled, probes, fbs)`")
        first_p: CausalProcess = x[0]
        second_p: CausalProcess = x[1]
        seq = compose(first_p, second_p)
        if len(x) >= 5 and self.auto_compile:
            cand, probes, fbs = x[2], x[3], x[4]
            sync_fn = x[5] if len(x) >= 6 else None
            out_proc, _ = replace(
                seq,
                cand,
                probes,
                fbs,
                lazy_unpack=True,
                sync_fn=sync_fn,
                surprise_tol=self.surprise_tol,
            )
        else:
            out_proc = seq
        self.generated_count += 1
        return (
            out_proc,
            0.0,
            ContHandle(
                in_port=self.in_port,
                out_port=self.out_port,
                input_snapshot=(type(first_p).__name__, type(second_p).__name__),
                output_snapshot=type(out_proc).__name__,
                sink_mass=0.0,
                aux=out_proc,
            ),
        )

    def rev(self, cont: ContHandle, fb_out: Feedback) -> tuple["WoodGeneratorProcess", Feedback | None]:
        self._enforce_real_feedback(fb_out)
        net_neg = float(fb_out.net_negentropy_gain)
        if net_neg == 0.0 and isinstance(fb_out.target_value, dict):
            net_neg = float(fb_out.target_value.get("realized_gain", 0.0)) - float(
                fb_out.target_value.get("metabolic_cost", fb_out.metabolic_cost)
            )
        if fb_out.origin != EvidenceOrigin.REAL_MEMBRANE or net_neg <= 0.0:
            nxt = self.clone()
            nxt.rollback_count += 1
            return nxt, None

        nxt = self.clone()
        hint = fb_out.target_value if isinstance(fb_out.target_value, dict) else {}
        if "auto_compile" in hint:
            nxt.auto_compile = bool(hint["auto_compile"])
        nxt.surprise_tol = min(0.25, max(0.005, nxt.surprise_tol * (0.95 if net_neg > 0.2 else 1.0)))
        nxt.revisions += 1
        nxt.cumulative_net_negentropy += net_neg
        return nxt, Feedback(
            origin=EvidenceOrigin.REAL_MEMBRANE,
            target_value={"wood_evolved": True, "net_negentropy_gain": net_neg},
            evidence_id=fb_out.evidence_id,
            interlocutor=fb_out.interlocutor,
            is_interventional=True,
            net_negentropy_gain=net_neg,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "auto_compile": bool(self.auto_compile),
            "surprise_tol": float(self.surprise_tol),
            "crystallize_min_energy": float(self.crystallize_min_energy),
            "generated_count": int(self.generated_count),
            "revisions": int(self.revisions),
            "cumulative_net_negentropy": float(self.cumulative_net_negentropy),
            "rollback_count": int(self.rollback_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WoodGeneratorProcess":
        return cls(
            auto_compile=bool(data.get("auto_compile", False)),
            surprise_tol=float(data.get("surprise_tol", 0.05)),
            crystallize_min_energy=float(data.get("crystallize_min_energy", 0.10)),
            generated_count=int(data.get("generated_count", 0)),
            revisions=int(data.get("revisions", 0)),
            cumulative_net_negentropy=float(data.get("cumulative_net_negentropy", 0.0)),
            rollback_count=int(data.get("rollback_count", 0)),
        )
