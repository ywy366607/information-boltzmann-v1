"""Unified effective causal realizations and dual/primal stateful statistical carriers (R2).

Implements the causal carrier equivalence criteria O = O_bar o rho and
rho o Phi_e = Phi_bar_e o rho without central managers or new nn.Parameters:
- CarrierContract & can_substitute guard coordinate/gradient/horizon boundaries.
- CausalCarrierState adapts losslessly between compact dual evidence (n <= d_f)
  and compressed primal sufficient statistics (n > d_f: S_xx, S_xy, S_yy, E_noise)
  with rank-k add/downdate and PSD stability fallback.
- CalibratedPreviewCarrier amortizes eligible @torch.no_grad() contact previews
  with prequential calibration, leverage bounds, and periodic exact spot-checks.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from typing import Any

import torch


_SIG_CACHE: dict[tuple, str] = {}
_EYE_64: dict[tuple[int, str], torch.Tensor] = {}


def _eye64(n: int, device: torch.device | str) -> torch.Tensor:
    key = (int(n), str(device))
    mat = _EYE_64.get(key)
    if mat is None or str(mat.device) != str(device):
        mat = torch.eye(int(n), device=device, dtype=torch.float64)
        if len(_EYE_64) < 64:
            _EYE_64[key] = mat
    return mat


def _tensor_to_json(t: torch.Tensor) -> dict[str, Any]:
    td = t.detach().cpu()
    return {
        "__tensor__": True,
        "dtype": str(td.dtype).split(".")[-1],
        "shape": list(td.shape),
        "data": td.tolist(),
    }


def _tensor_from_json(raw: dict[str, Any], *, default_dtype: torch.dtype = torch.float64) -> torch.Tensor:
    dt_name = str(raw.get("dtype", "float64"))
    dt = getattr(torch, dt_name, default_dtype)
    t = torch.tensor(raw["data"], dtype=dt)
    shp = raw.get("shape")
    if shp is not None and tuple(t.shape) != tuple(int(s) for s in shp):
        t = t.reshape(*(int(s) for s in shp))
    return t


@dataclass(frozen=True)
class CarrierContract:
    """Compatibility contract required for causal realization substitution."""

    coord_version: str
    input_space: str
    obs_kind: str
    horizon: int = 1
    requires_grad: bool = False
    carrier_kind: str = "episodic_dual"

    def to_dict(self) -> dict[str, Any]:
        return {
            "__ccontract__": True,
            "coord_version": str(self.coord_version),
            "input_space": str(self.input_space),
            "obs_kind": str(self.obs_kind),
            "horizon": int(self.horizon),
            "requires_grad": bool(self.requires_grad),
            "carrier_kind": str(self.carrier_kind),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CarrierContract":
        return cls(
            coord_version=str(raw["coord_version"]),
            input_space=str(raw["input_space"]),
            obs_kind=str(raw["obs_kind"]),
            horizon=int(raw.get("horizon", 1)),
            requires_grad=bool(raw.get("requires_grad", False)),
            carrier_kind=str(raw.get("carrier_kind", "episodic_dual")),
        )


def can_substitute(
    source: CarrierContract,
    target: CarrierContract,
    transport: Any = None,
) -> tuple[bool, str]:
    """Check an already realized carrier. A certificate alone applies no adapter."""
    if target.requires_grad and not source.requires_grad:
        return False, "requires_grad_mismatch"
    mismatches: list[str] = []
    if source.obs_kind != target.obs_kind:
        mismatches.append("obs_kind_mismatch")
    if int(source.horizon) != int(target.horizon):
        mismatches.append("horizon_mismatch")
    if source.input_space != target.input_space:
        mismatches.append("input_space_mismatch")
    if source.coord_version != target.coord_version:
        mismatches.append("coord_version_mismatch")
    if mismatches:
        return False, mismatches[0]
    return True, "ok"


def coord_signature(modules_or_tensors: Any, *, extra: tuple[Any, ...] = ()) -> tuple[tuple, str]:
    """Return O(1) in-process live key + cached SHA-256 coordinate fingerprint."""
    from scripts.ib_local.preview_runtime import tensor_key

    if not isinstance(modules_or_tensors, (list, tuple)):
        items = (modules_or_tensors,)
    else:
        items = tuple(modules_or_tensors)

    tensors: list[torch.Tensor] = []
    seen_ids: set[int] = set()
    for obj in items:
        if obj is None:
            continue
        if torch.is_tensor(obj):
            if id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                tensors.append(obj)
        elif hasattr(obj, "parameters"):
            for p in obj.parameters():
                if id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    tensors.append(p)
            if hasattr(obj, "buffers"):
                for b in obj.buffers():
                    if id(b) not in seen_ids:
                        seen_ids.add(id(b))
                        tensors.append(b)

    live_key = (tuple(tensor_key(t) for t in tensors), repr(extra))
    cached = _SIG_CACHE.get(live_key)
    if cached is not None:
        return live_key, cached

    h = hashlib.sha256()
    h.update(repr(extra).encode("utf-8"))
    for t in tensors:
        td = t.detach()
        h.update(f"{tuple(td.shape)}:{td.dtype}".encode("utf-8"))
        if td.numel() > 0:
            tf = td.to(dtype=torch.float64) if (td.is_floating_point() or td.is_complex()) else td.double()
            norm_v = float(tf.norm().item()) if tf.is_floating_point() else float(tf.abs().sum().item())
            sum_v = float(tf.sum().item())
            h.update(f"{norm_v:.12g}:{sum_v:.12g}".encode("utf-8"))
    fp = h.hexdigest()[:16]
    if len(_SIG_CACHE) >= 256:
        _SIG_CACHE.clear()
    _SIG_CACHE[live_key] = fp
    return live_key, fp


@dataclass(frozen=True)
class CausalCarrierState:
    """Immutable dual/primal causal statistic carrier compatible with V10 transport & D_exec."""

    contract: CarrierContract
    mode: str  # "dual" | "primal"
    d_f: int
    d_y: int
    n: int
    fact_ids: tuple[str, ...]
    quad_hypotheses: int = 0
    x: torch.Tensor | None = None
    y: torch.Tensor | None = None
    s_xx: torch.Tensor | None = None
    s_xy: torch.Tensor | None = None
    s_yy: torch.Tensor | None = None
    e_noise: torch.Tensor | None = None

    @classmethod
    def from_evidence(
        cls,
        x: torch.Tensor,
        y: torch.Tensor,
        fact_ids: tuple[str, ...] | list[str],
        contract: CarrierContract,
        *,
        obs_template: torch.Tensor | None = None,
        force_mode: str | None = None,
    ) -> "CausalCarrierState":
        xf = x.detach().to(dtype=torch.float64)
        yf = y.detach().to(dtype=torch.float64)
        if xf.ndim != 2 or yf.ndim != 2 or len(xf) != len(yf):
            raise ValueError("CausalCarrierState requires matching 2D evidence tensors")
        fids = tuple(str(fid) for fid in fact_ids)
        if len(fids) != len(xf):
            raise ValueError("fact_ids length must match evidence rows")
        n, d_f = int(xf.shape[0]), int(xf.shape[1])
        d_y = int(yf.shape[1])
        mode = force_mode if force_mode in ("dual", "primal") else ("primal" if n > d_f and d_f > 0 else "dual")
        h_q = int(obs_template.shape[0]) if obs_template is not None else 0
        if mode == "primal":
            s_xx = xf.T @ xf
            s_xx = 0.5 * (s_xx + s_xx.T)
            s_xy = xf.T @ yf
            s_yy = yf.T @ yf
            s_yy = 0.5 * (s_yy + s_yy.T)
            e_noise = None
            if obs_template is not None and h_q > 0 and n > 0:
                from scripts.ib_local.identity_preview import observation_noise
                eps = observation_noise(fids, obs_template).to(device=xf.device, dtype=torch.float64)
                e_noise = torch.einsum("nf,hnd->hfd", xf, eps)
            elif obs_template is not None and h_q > 0:
                e_noise = torch.zeros((h_q, d_f, d_y), device=xf.device, dtype=torch.float64)
            c = replace(contract, carrier_kind="sufficient_primal")
            return cls(
                contract=c,
                mode="primal",
                d_f=d_f,
                d_y=d_y,
                n=n,
                fact_ids=fids,
                quad_hypotheses=h_q,
                s_xx=s_xx,
                s_xy=s_xy,
                s_yy=s_yy,
                e_noise=e_noise,
            )
        c = replace(contract, carrier_kind="episodic_dual")
        return cls(
            contract=c,
            mode="dual",
            d_f=d_f,
            d_y=d_y,
            n=n,
            fact_ids=fids,
            quad_hypotheses=h_q,
            x=xf,
            y=yf,
        )

    def promote_to_primal(self, *, obs_template: torch.Tensor | None = None) -> "CausalCarrierState":
        if self.mode == "primal":
            return self
        assert self.x is not None and self.y is not None
        return CausalCarrierState.from_evidence(
            self.x,
            self.y,
            self.fact_ids,
            self.contract,
            obs_template=obs_template,
            force_mode="primal",
        )

    def ensure_e_noise(
        self,
        obs_template: torch.Tensor,
        *,
        row_lookup: dict[str, torch.Tensor] | None = None,
    ) -> "CausalCarrierState":
        h_q = int(obs_template.shape[0])
        if self.mode != "primal" or (self.e_noise is not None and self.e_noise.shape[0] == h_q):
            return self
        if row_lookup is None or any(fid not in row_lookup for fid in self.fact_ids):
            return self
        from scripts.ib_local.identity_preview import observation_noise
        assert self.s_xx is not None
        dev = self.s_xx.device
        if self.n == 0:
            en = torch.zeros((h_q, self.d_f, self.d_y), device=dev, dtype=torch.float64)
        else:
            x_rows = torch.stack([row_lookup[fid].reshape(-1) for fid in self.fact_ids], dim=0).to(device=dev, dtype=torch.float64)
            eps = observation_noise(self.fact_ids, obs_template).to(device=dev, dtype=torch.float64)
            en = torch.einsum("nf,hnd->hfd", x_rows, eps)
        return replace(self, e_noise=en, quad_hypotheses=h_q)

    def advance(
        self,
        *,
        add_ids: tuple[str, ...] | list[str] = (),
        add_x: torch.Tensor | None = None,
        add_y: torch.Tensor | None = None,
        remove_ids: tuple[str, ...] | list[str] = (),
        remove_x: torch.Tensor | None = None,
        remove_y: torch.Tensor | None = None,
        ridge_check: float = 1e-4,
        obs_template: torch.Tensor | None = None,
    ) -> "CausalCarrierState | None":
        """Transition rho o Phi_e = Phi_bar_e o rho incrementally without mutating self."""
        rem_set = {str(fid) for fid in remove_ids}
        present_set = set(self.fact_ids)
        rem_present = tuple(fid for fid in self.fact_ids if fid in rem_set)

        surviving_ids = tuple(fid for fid in self.fact_ids if fid not in rem_set)
        surviving_set = set(surviving_ids)

        kept_add_indices: list[int] = []
        kept_add_ids: list[str] = []
        seen_add = set(surviving_set)
        for i, raw_fid in enumerate(add_ids):
            fid = str(raw_fid)
            if fid not in seen_add:
                seen_add.add(fid)
                kept_add_indices.append(i)
                kept_add_ids.append(fid)

        if kept_add_indices:
            if add_x is None or add_y is None or len(add_x) != len(add_ids) or len(add_y) != len(add_ids):
                return None

        if self.mode == "dual":
            assert self.x is not None and self.y is not None
            keep_idx = [i for i, fid in enumerate(self.fact_ids) if fid not in rem_set]
            base_x = self.x[keep_idx] if keep_idx else self.x[:0]
            base_y = self.y[keep_idx] if keep_idx else self.y[:0]
            if kept_add_indices:
                idx_t = torch.tensor(kept_add_indices, device=base_x.device, dtype=torch.long)
                ax = add_x.detach().to(device=base_x.device, dtype=torch.float64)[idx_t]
                ay = add_y.detach().to(device=base_y.device, dtype=torch.float64)[idx_t]
                nx = torch.cat((base_x, ax), dim=0)
                ny = torch.cat((base_y, ay), dim=0)
            else:
                nx, ny = base_x, base_y
            nids = surviving_ids + tuple(kept_add_ids)
            return CausalCarrierState.from_evidence(nx, ny, nids, self.contract, obs_template=obs_template)

        # Primal carrier rank-k update/downdate
        assert self.s_xx is not None and self.s_xy is not None and self.s_yy is not None
        new_n = len(surviving_ids) + len(kept_add_ids)
        if new_n <= self.d_f or new_n == 0:
            return None

        dev = self.s_xx.device
        s_xx = self.s_xx.clone()
        s_xy = self.s_xy.clone()
        s_yy = self.s_yy.clone()
        e_noise = None if self.e_noise is None else self.e_noise.clone()

        if rem_present:
            if remove_x is None or remove_y is None or len(remove_ids) != len(remove_x) or len(remove_ids) != len(remove_y):
                return None
            rem_lookup: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
                str(fid): (remove_x[i], remove_y[i]) for i, fid in enumerate(remove_ids)
            }
            if any(fid not in rem_lookup for fid in rem_present):
                return None
            rx = torch.stack([rem_lookup[fid][0].reshape(-1) for fid in rem_present], dim=0).detach().to(device=dev, dtype=torch.float64)
            ry = torch.stack([rem_lookup[fid][1].reshape(-1) for fid in rem_present], dim=0).detach().to(device=dev, dtype=torch.float64)
            s_xx = s_xx - rx.T @ rx
            s_xy = s_xy - rx.T @ ry
            s_yy = s_yy - ry.T @ ry
            if e_noise is not None:
                if obs_template is not None and int(obs_template.shape[0]) == int(e_noise.shape[0]):
                    from scripts.ib_local.identity_preview import observation_noise
                    eps_r = observation_noise(rem_present, obs_template).to(device=dev, dtype=torch.float64)
                    e_noise = e_noise - torch.einsum("nf,hnd->hfd", rx, eps_r)
                else:
                    e_noise = None

        if kept_add_indices:
            assert add_x is not None and add_y is not None
            idx_t = torch.tensor(kept_add_indices, device=dev, dtype=torch.long)
            ax = add_x.detach().to(device=dev, dtype=torch.float64)[idx_t]
            ay = add_y.detach().to(device=dev, dtype=torch.float64)[idx_t]
            s_xx = s_xx + ax.T @ ax
            s_xy = s_xy + ax.T @ ay
            s_yy = s_yy + ay.T @ ay
            if e_noise is not None:
                if obs_template is not None and int(obs_template.shape[0]) == int(e_noise.shape[0]):
                    from scripts.ib_local.identity_preview import observation_noise
                    eps_a = observation_noise(tuple(kept_add_ids), obs_template).to(device=dev, dtype=torch.float64)
                    e_noise = e_noise + torch.einsum("nf,hnd->hfd", ax, eps_a)
                else:
                    e_noise = None

        s_xx = 0.5 * (s_xx + s_xx.T)
        s_yy = 0.5 * (s_yy + s_yy.T)

        if rem_present:
            if not (bool(torch.isfinite(s_xx).all()) and bool(torch.isfinite(s_xy).all()) and bool(torch.isfinite(s_yy).all())):
                return None
            if e_noise is not None and not bool(torch.isfinite(e_noise).all()):
                return None
            if float(s_xx.diag().min().item()) < -1e-6 or float(s_yy.diag().min().item()) < -1e-6:
                return None
            rc = max(float(ridge_check), 1e-6)
            chol = torch.linalg.cholesky_ex(s_xx + rc * _eye64(self.d_f, dev))
            if int(chol.info.item()) != 0:
                return None
            if self.d_f <= 128:
                min_eig = float(torch.linalg.eigvalsh(s_xx)[0].item())
                tol = -1e-5 * max(1.0, float(s_xx.diag().abs().max().item()))
                if min_eig < tol:
                    return None

        return CausalCarrierState(
            contract=self.contract,
            mode="primal",
            d_f=self.d_f,
            d_y=self.d_y,
            n=new_n,
            fact_ids=surviving_ids + tuple(kept_add_ids),
            quad_hypotheses=int(e_noise.shape[0]) if e_noise is not None else self.quad_hypotheses,
            s_xx=s_xx,
            s_xy=s_xy,
            s_yy=s_yy,
            e_noise=e_noise,
        )

    def readout(
        self,
        query: torch.Tensor,
        ridge: float | torch.Tensor,
        *,
        noise_prior: torch.Tensor | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> dict[str, Any]:
        """Exact Student-t predictive readout from whichever carrier form is active."""
        ridge_scalar = getattr(ridge, "_cached_float", None) if torch.is_tensor(ridge) else ridge
        if ridge_scalar is None:
            ridge_scalar = float(ridge.detach())
        if ridge_scalar <= 0 or query.ndim != 2 or query.shape[1] != self.d_f:
            raise ValueError("positive precision and compatible 2D query required")
        out_dtype = dtype or query.dtype
        out_device = device or query.device
        if noise_prior is not None:
            if noise_prior.shape != (self.d_y,) or (
                not getattr(noise_prior, "_verified_positive", False)
                and not bool((noise_prior > 0).all())
            ):
                raise ValueError("one positive shared prior scale per observed output required")

        if self.n == 0:
            q_out = query.to(device=out_device, dtype=out_dtype)
            r_t = ridge if torch.is_tensor(ridge) else float(ridge_scalar)
            mean = q_out.new_zeros((len(q_out), self.d_y))
            leverage = (q_out.square().sum(-1) / r_t).clamp_min(0)
            alpha = 1.0
            if noise_prior is None:
                noise = torch.full((self.d_y,), 1.0 / alpha, device=out_device, dtype=out_dtype)
            else:
                noise = (noise_prior.to(device=out_device, dtype=out_dtype) / alpha)
            scale2 = (1.0 + leverage[:, None]) * noise
            return dict(
                mean=mean,
                scale2=scale2,
                noise=noise,
                leverage=leverage,
                df=2.0 * alpha,
                kernel=q_out.new_zeros((0, 0)),
                x=q_out.new_zeros((0, self.d_f)),
                y=q_out.new_zeros((0, self.d_y)),
                coefficient=q_out.new_zeros((0, self.d_y)),
                ridge=ridge,
                factor=None,
                primal_factor=None,
                s_xx=q_out.new_zeros((self.d_f, self.d_f)),
                residual_scatter=torch.zeros((self.d_y, self.d_y), device=out_device, dtype=torch.float64),
                carrier_mode=self.mode,
                carrier_n=0,
            )

        if self.mode == "dual":
            from scripts.ib_local.causal_relation_program import posterior

            assert self.x is not None and self.y is not None
            xd = self.x.to(device=out_device, dtype=out_dtype)
            yd = self.y.to(device=out_device, dtype=out_dtype)
            qd = query.to(device=out_device, dtype=out_dtype)
            res = posterior(xd, yd, qd, ridge, noise_prior=noise_prior)
            xf64 = xd.double()
            yf64 = yd.double()
            r64 = float(ridge_scalar)
            gram64 = xf64 @ xf64.T
            kernel64 = gram64 + r64 * _eye64(self.n, out_device)
            scatter64 = r64 * (yf64.T @ torch.linalg.solve(kernel64, yf64))
            scatter64 = 0.5 * (scatter64 + scatter64.T)
            res["s_xx"] = (xf64.T @ xf64).to(device=out_device, dtype=out_dtype)
            res["residual_scatter"] = scatter64
            res["carrier_mode"] = "dual"
            res["carrier_n"] = self.n
            return res

        # Primal sufficient-statistic solve (float64 internal for conditioning)
        assert self.s_xx is not None and self.s_xy is not None and self.s_yy is not None
        q64 = query.to(device=out_device, dtype=torch.float64)
        s_xx = self.s_xx.to(device=out_device, dtype=torch.float64)
        s_xy = self.s_xy.to(device=out_device, dtype=torch.float64)
        s_yy = self.s_yy.to(device=out_device, dtype=torch.float64)
        r_t = ridge.to(device=out_device, dtype=torch.float64) if torch.is_tensor(ridge) else float(ridge_scalar)

        a_mat = s_xx + r_t * _eye64(self.d_f, out_device)
        pf64 = torch.linalg.lu_factor(a_mat)
        solved = torch.linalg.lu_solve(*pf64, torch.cat((s_xy, q64.T), dim=-1))
        beta64, a_inv_q64 = solved.split((self.d_y, len(q64)), dim=-1)
        mean64 = q64 @ beta64
        leverage64 = (q64 * a_inv_q64.T).sum(-1).clamp_min(0.0)
        scatter64 = s_yy - s_xy.T @ beta64
        scatter64 = 0.5 * (scatter64 + scatter64.T)
        residual_sum64 = scatter64.diag()
        alpha = 1.0 + self.n / 2.0
        eps_val = torch.finfo(out_dtype).eps
        if noise_prior is None:
            beta_n = (1.0 + 0.5 * residual_sum64).clamp_min(eps_val)
            noise64 = (beta_n / alpha).detach()
        else:
            np64 = noise_prior.to(device=out_device, dtype=torch.float64)
            beta_n = np64 + 0.5 * residual_sum64.detach().clamp_min(0.0)
            noise64 = beta_n / alpha
        scale2_64 = (1.0 + leverage64[:, None]) * noise64

        if out_dtype == torch.float64:
            pf_out = pf64
        else:
            pf_out = torch.linalg.lu_factor(a_mat.to(dtype=out_dtype))

        out: dict[str, Any] = {
            "mean": mean64.to(dtype=out_dtype),
            "scale2": scale2_64.to(dtype=out_dtype),
            "noise": noise64.to(dtype=out_dtype),
            "leverage": leverage64.to(dtype=out_dtype),
            "df": 2.0 * alpha,
            "kernel": None,
            "ridge": ridge,
            "factor": None,
            "primal_factor": pf_out,
            "s_xx": s_xx.to(dtype=out_dtype),
            "residual_scatter": scatter64,
            "primal_beta": beta64.to(dtype=out_dtype),
            "carrier_mode": "primal",
            "carrier_n": self.n,
        }
        if self.e_noise is not None:
            out["e_noise"] = self.e_noise.to(device=out_device, dtype=out_dtype)
        return out

    def summary_metadata(self) -> dict[str, Any]:
        """Scalar-only SQLite metadata (never duplicates matrix payloads)."""
        return {
            "mode": self.mode,
            "n": int(self.n),
            "d_f": int(self.d_f),
            "d_y": int(self.d_y),
            "coord_version": self.contract.coord_version,
            "carrier_kind": self.contract.carrier_kind,
            "input_space": self.contract.input_space,
            "obs_kind": self.contract.obs_kind,
            "horizon": int(self.contract.horizon),
            "has_e_noise": self.e_noise is not None,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize dual rows or primal sufficient statistics (never raw x/y in primal)."""
        base: dict[str, Any] = {
            "__carrier__": True,
            "contract": self.contract.to_dict(),
            "mode": self.mode,
            "d_f": int(self.d_f),
            "d_y": int(self.d_y),
            "n": int(self.n),
            "fact_ids": list(self.fact_ids),
            "quad_hypotheses": int(self.quad_hypotheses),
        }
        if self.mode == "primal":
            assert self.s_xx is not None and self.s_xy is not None and self.s_yy is not None
            base["s_xx"] = _tensor_to_json(self.s_xx)
            base["s_xy"] = _tensor_to_json(self.s_xy)
            base["s_yy"] = _tensor_to_json(self.s_yy)
            base["e_noise"] = None if self.e_noise is None else _tensor_to_json(self.e_noise)
        else:
            assert self.x is not None and self.y is not None
            base["x"] = _tensor_to_json(self.x)
            base["y"] = _tensor_to_json(self.y)
        return base

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CausalCarrierState":
        mode = str(raw["mode"])
        contract = CarrierContract.from_dict(raw["contract"])
        fids = tuple(str(f) for f in raw.get("fact_ids", ()))
        q_h = int(raw.get("quad_hypotheses", 0))
        if mode == "primal":
            return cls(
                contract=contract,
                mode="primal",
                d_f=int(raw["d_f"]),
                d_y=int(raw["d_y"]),
                n=int(raw["n"]),
                fact_ids=fids,
                quad_hypotheses=q_h,
                s_xx=_tensor_from_json(raw["s_xx"]),
                s_xy=_tensor_from_json(raw["s_xy"]),
                s_yy=_tensor_from_json(raw["s_yy"]),
                e_noise=None if raw.get("e_noise") is None else _tensor_from_json(raw["e_noise"]),
            )
        return cls(
            contract=contract,
            mode="dual",
            d_f=int(raw["d_f"]),
            d_y=int(raw["d_y"]),
            n=int(raw["n"]),
            fact_ids=fids,
            quad_hypotheses=q_h,
            x=_tensor_from_json(raw["x"]),
            y=_tensor_from_json(raw["y"]),
        )


def transport_primal_carrier(
    carrier: CausalCarrierState,
    target_contract: CarrierContract,
    *,
    in_matrix: torch.Tensor,
    out_matrix: torch.Tensor | None = None,
    transport: Any,
) -> CausalCarrierState:
    """Linearly transport a primal carrier across coordinates under a certified V10 transport."""
    source = carrier.contract
    if transport is not None and getattr(transport, 'certified', False):
        # This routine actually applies the supplied matrix. It transports
        # coordinates only. Query, horizon, observation and gradient contracts
        # still have to agree independently.
        source = replace(source, coord_version=target_contract.coord_version)
    ok, reason = can_substitute(source, target_contract)
    if not ok:
        raise ValueError(f"cannot transport carrier: {reason}")
    if carrier.mode != "primal":
        raise ValueError("transport_primal_carrier requires a primal carrier")
    assert carrier.s_xx is not None and carrier.s_xy is not None and carrier.s_yy is not None

    dev = carrier.s_xx.device
    m = in_matrix.detach().to(device=dev, dtype=torch.float64)
    if m.ndim != 2 or m.shape[0] != carrier.d_f:
        raise ValueError(f"in_matrix shape mismatch: expected ({carrier.d_f}, k), got {tuple(m.shape)}")
    new_df = int(m.shape[1])

    new_s_xx = m.T @ carrier.s_xx @ m
    new_s_xx = 0.5 * (new_s_xx + new_s_xx.T)

    if out_matrix is not None:
        n_mat = out_matrix.detach().to(device=dev, dtype=torch.float64)
        if n_mat.ndim != 2 or n_mat.shape[0] != carrier.d_y:
            raise ValueError(f"out_matrix shape mismatch: expected ({carrier.d_y}, m), got {tuple(n_mat.shape)}")
        new_dy = int(n_mat.shape[1])
        new_s_xy = m.T @ carrier.s_xy @ n_mat
        new_s_yy = n_mat.T @ carrier.s_yy @ n_mat
        new_s_yy = 0.5 * (new_s_yy + new_s_yy.T)
        new_e_noise = None
    else:
        new_dy = carrier.d_y
        new_s_xy = m.T @ carrier.s_xy
        new_s_yy = carrier.s_yy.clone()
        new_e_noise = (
            torch.einsum("fi,hfd->hid", m, carrier.e_noise)
            if carrier.e_noise is not None
            else None
        )

    return CausalCarrierState(
        contract=replace(target_contract, carrier_kind="sufficient_primal"),
        mode="primal",
        d_f=new_df,
        d_y=new_dy,
        n=carrier.n,
        fact_ids=carrier.fact_ids,
        quad_hypotheses=carrier.quad_hypotheses if new_e_noise is not None else 0,
        s_xx=new_s_xx,
        s_xy=new_s_xy,
        s_yy=new_s_yy,
        e_noise=new_e_noise,
    )


def wrap_carrier_closure(
    carrier: CausalCarrierState,
    *,
    obj_id: str | None = None,
    version: int = 1,
):
    """Wrap a CausalCarrierState as an executable first-class D_exec ClosureVal."""
    from scripts.ib_local.lifecore_exec import ClosureVal, Primitive, Var

    return ClosureVal(
        param="req",
        body=Primitive("carrier_readout", (Var("_carrier"), Var("req"))),
        captured_env={"_carrier": carrier},
        obj_id=obj_id,
        version=int(version),
    )


def contact_preview_features(
    raw: bytes,
    *,
    observed: bytes,
    words: bytes,
    references: tuple[bytes, ...],
    recipients: tuple[str, ...],
    responder: str | None,
    anchors: tuple[Any, ...],
) -> torch.Tensor:
    """Deterministic 32-dim feature vector for @torch.no_grad() shared_contact previews."""
    vec = torch.zeros(32, dtype=torch.float64)
    w_all = bytes(words or b"") + b"".join(bytes(r) for r in (references or ()))
    if w_all:
        for i, b in enumerate(w_all):
            vec[b % 12] += 1.0
            if i + 1 < len(w_all):
                vec[((b * 131 + w_all[i + 1]) & 0x7FFF) % 12] += 0.5
        n_w = float(vec[:12].norm().item())
        if n_w > 0:
            vec[:12] /= n_w

    obs_tail = bytes(observed or b"")[-128:]
    if obs_tail:
        for i, b in enumerate(obs_tail):
            vec[12 + (b % 8)] += 1.0
            if i + 1 < len(obs_tail):
                vec[12 + (((b * 97 + obs_tail[i + 1]) & 0x7FFF) % 8)] += 0.5
        n_o = float(vec[12:20].norm().item())
        if n_o > 0:
            vec[12:20] /= n_o

    id_tag = f"{responder or ''}|{'+'.join(sorted(str(r) for r in (recipients or ())))}".encode("utf-8")
    digest = hashlib.sha256(id_tag).digest()
    for j in range(4):
        vec[20 + j] = (float(digest[j]) / 127.5) - 1.0

    for j, anc in enumerate((anchors or ())[:4]):
        try:
            vec[24 + j] = float(anc.detach().float().mean().item()) if torch.is_tensor(anc) else float(anc)
        except Exception:
            vec[24 + j] = 0.0

    vec[28] = math.log1p(len(w_all)) / 8.0
    vec[29] = math.log1p(len(observed or b"")) / 10.0
    vec[30] = math.log1p(len(raw or b"")) / 10.0
    vec[31] = 1.0
    return vec.unsqueeze(0)


@dataclass
class CalibratedPreviewCarrier:
    """Bounded, prequentially calibrated carrier for @torch.no_grad() contact previews."""

    spot_check_period: int = 8
    min_calibrated: int = 4
    max_rel_err: float = 0.15
    max_leverage: float = 0.5
    max_facts: int = 128
    ridge: float = 0.1
    carrier: CausalCarrierState | None = None
    coord_key: tuple | None = None
    coord_version: str = ""
    calibrated_count: int = 0
    ema_rel_err: float = 1.0
    hits: int = 0
    fallbacks: int = 0
    spot_checks: int = 0
    exact_cache: dict[str, torch.Tensor] = field(default_factory=dict)
    _ring: list[tuple[str, torch.Tensor, torch.Tensor]] = field(default_factory=list)
    _target_shape: tuple[int, ...] | None = None

    def _reset_for_coords(self, coord_key: tuple, coord_version: str) -> None:
        self.carrier = None
        self.coord_key = coord_key
        self.coord_version = coord_version
        self.calibrated_count = 0
        self.ema_rel_err = 1.0
        self.exact_cache.clear()
        self._ring.clear()

    def try_predict(
        self,
        query_feat: torch.Tensor,
        packet_sig: str,
        target_contract: CarrierContract,
        *,
        ridge: float | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor | None, str]:
        if self.carrier is None or self.carrier.n == 0:
            return None, "uninitialized"
        ok, reason = can_substitute(self.carrier.contract, target_contract)
        if not ok:
            return None, reason
        if self.calibrated_count < self.min_calibrated:
            return None, "uncalibrated"
        if self.ema_rel_err > self.max_rel_err:
            return None, "err_above_bound"

        r_val = self.ridge if ridge is None else float(ridge)
        ro = self.carrier.readout(
            query_feat.to(device="cpu", dtype=torch.float64),
            r_val,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        lev = float(ro["leverage"][0].item())
        if not math.isfinite(lev) or lev > self.max_leverage:
            return None, "leverage_above_bound"

        if (self.hits + self.spot_checks + 1) % max(1, int(self.spot_check_period)) == 0:
            return None, "spot_check"

        pred = ro["mean"].to(device=device, dtype=dtype)
        if self._target_shape is not None and tuple(pred.shape) != self._target_shape:
            pred = pred.reshape(*self._target_shape)
        if not bool(torch.isfinite(pred).all()):
            return None, "nonfinite_pred"
        self.hits += 1
        return pred, "carrier_hit"

    def observe(
        self,
        query_feat: torch.Tensor,
        target_latent: torch.Tensor,
        fact_id: str,
        coord_key: tuple,
        coord_version: str,
        *,
        ridge: float | None = None,
    ) -> None:
        if not bool(torch.isfinite(query_feat).all()) or not bool(torch.isfinite(target_latent).all()):
            return
        if coord_key != self.coord_key or coord_version != self.coord_version:
            self._reset_for_coords(coord_key, coord_version)

        qx = query_feat.detach().to(device="cpu", dtype=torch.float64).reshape(1, -1)
        if self._target_shape is None:
            self._target_shape = tuple(int(s) for s in target_latent.shape)
        ty = target_latent.detach().to(device="cpu", dtype=torch.float64).reshape(1, -1)
        r_val = self.ridge if ridge is None else float(ridge)

        if self.carrier is not None and self.carrier.n >= 1:
            ro = self.carrier.readout(qx, r_val, dtype=torch.float64, device=torch.device("cpu"))
            denom = float(ty.square().sum().item()) + 1e-6
            rel_err = float((ty - ro["mean"]).square().sum().item()) / denom
            self.calibrated_count += 1
            if self.calibrated_count == 1:
                self.ema_rel_err = rel_err
            elif self.calibrated_count <= 4:
                n_c = float(self.calibrated_count)
                self.ema_rel_err = ((n_c - 1.0) * self.ema_rel_err + rel_err) / n_c
            else:
                self.ema_rel_err = 0.7 * self.ema_rel_err + 0.3 * rel_err

        fid = str(fact_id)
        if len(self.exact_cache) >= 32:
            oldest_k = next(iter(self.exact_cache))
            self.exact_cache.pop(oldest_k, None)
        self.exact_cache[fid] = target_latent.detach().cpu().clone()

        if self.carrier is None:
            contract = CarrierContract(
                coord_version=coord_version,
                input_space="shared_contact_packet_v1",
                obs_kind="contact_latent",
                horizon=1,
                requires_grad=False,
                carrier_kind="episodic_dual",
            )
            self.carrier = CausalCarrierState.from_evidence(qx, ty, (fid,), contract)
            self._ring = [(fid, qx[0], ty[0])]
            return

        if fid in self.carrier.fact_ids:
            return

        rem_ids: tuple[str, ...] = ()
        rem_x: torch.Tensor | None = None
        rem_y: torch.Tensor | None = None
        if len(self._ring) >= self.max_facts:
            old_fid, old_x, old_y = self._ring.pop(0)
            rem_ids = (old_fid,)
            rem_x = old_x.unsqueeze(0)
            rem_y = old_y.unsqueeze(0)

        self._ring.append((fid, qx[0], ty[0]))
        nxt = self.carrier.advance(
            add_ids=(fid,),
            add_x=qx,
            add_y=ty,
            remove_ids=rem_ids,
            remove_x=rem_x,
            remove_y=rem_y,
            ridge_check=r_val,
        )
        if nxt is not None:
            self.carrier = nxt
        else:
            xs = torch.stack([item[1] for item in self._ring], dim=0)
            ys = torch.stack([item[2] for item in self._ring], dim=0)
            fids = tuple(item[0] for item in self._ring)
            self.carrier = CausalCarrierState.from_evidence(xs, ys, fids, self.carrier.contract)
