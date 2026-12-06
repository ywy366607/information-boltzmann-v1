"""R5 Body Metabolism: Block B Exact Temporal Folding, Hot/Warm/Cold Residency, and Block D Full-Cost Gates.

Connects:
- Block B (BlockB_TimeCompression.lean): exact binary-exponentiation temporal folding
  (`monoid_pow_fold`, `AffineModFold`, `LinearCarrierFold`) + live `HNetDynamicChunker` folding stats.
- Truth != Worth != Residency: `offload_cold_objects` & `rehydrate_lifecore_object` keep slow-path
  memory bounded (`hot -> warm -> cold` on `$.residency` only, never mutating `support_state`,
  `call_worth`, closures, or immutable version history).
- Block D (BlockD_RealizationAndLifeBridge.lean): non-scalarized 7-channel `FullCostVector`
  (`discovery`, `execution`, `migration`, `maintenance`, `verification`, `reopen`, `interaction`)
  with Pareto / explicit-weight replacement check `can_replace_realization` enforcing B8 & B13.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import torch

from scripts.ib_local.lifecore_change import (
    _archive_is_writable,
    canonical_lifecore,
    ensure_lifecore_change_tables,
    hydrate_lifecore_object,
    object_net_worth,
    update_lifecore_usage,
)


def _register_derived() -> None:
    try:
        from scripts.ib_local import run_navigation_residual_wood as legacy

        legacy._DERIVED.update({
            "_r5_metabolism",
        })
    except Exception:
        pass


_register_derived()

DEFAULT_HOT_CAPS: dict[str, int] = {
    "disc_rel": 16,
    "rel_prog": 96,
    "unknown": 64,
    "open_call": 32,
    "lifecore:comb": 16,
}

PROTECTED_PREFIXES: tuple[str, ...] = (
    "lifecore:learner:",
    "lifecore:graph:",
    "lifecore:prog:",
)


def _residency_bucket(obj_id: str) -> str:
    oid = str(obj_id)
    if oid.startswith("lifecore:comb:"):
        return "lifecore:comb"
    return oid.split(":", 1)[0]


def _is_protected(obj_id: str) -> bool:
    oid = str(obj_id)
    return any(oid.startswith(pref) for pref in PROTECTED_PREFIXES)


def monoid_pow_fold(
    op: Callable[[Any, Any], Any],
    identity: Any,
    generator: Any,
    steps: int,
) -> tuple[Any, int]:
    """Exact binary-exponentiation temporal fold in <= 2 * floor(log2(steps)) + 2 monoid ops."""
    n = int(steps)
    if n < 0:
        raise ValueError(f"steps must be non-negative, got {n}")
    if n == 0:
        return identity, 0
    if n == 1:
        return generator, 0
    acc = identity
    base = generator
    has_acc = False
    ops = 0
    k = n
    while k > 0:
        if k & 1:
            if not has_acc:
                acc = base
                has_acc = True
            else:
                acc = op(acc, base)
                ops += 1
        k >>= 1
        if k > 0:
            base = op(base, base)
            ops += 1
    return acc, ops


@dataclass(frozen=True)
class AffineModFold:
    """Exact modular affine step x -> (a * x + b) mod modulus folded in O(log n) steps."""

    modulus: int
    a: int
    b: int

    def __post_init__(self) -> None:
        m = int(self.modulus)
        if m <= 0:
            raise ValueError(f"modulus must be > 0, got {m}")
        object.__setattr__(self, "modulus", m)
        object.__setattr__(self, "a", int(self.a) % m)
        object.__setattr__(self, "b", int(self.b) % m)

    @classmethod
    def identity(cls, modulus: int) -> "AffineModFold":
        return cls(modulus=int(modulus), a=1, b=0)

    def eval(self, x: int) -> int:
        return (self.a * int(x) + self.b) % self.modulus

    def compose(self, other: "AffineModFold") -> "AffineModFold":
        """Returns (self o other)(x) = a1 * (a2 * x + b2) + b1 mod m."""
        if self.modulus != other.modulus:
            raise ValueError(f"modulus mismatch: {self.modulus} vs {other.modulus}")
        m = self.modulus
        return AffineModFold(
            modulus=m,
            a=(self.a * other.a) % m,
            b=(self.a * other.b + self.b) % m,
        )

    def fold(self, steps: int) -> tuple["AffineModFold", int]:
        return monoid_pow_fold(
            lambda u, v: u.compose(v),
            AffineModFold.identity(self.modulus),
            self,
            steps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "__afold__": True,
            "modulus": int(self.modulus),
            "a": int(self.a),
            "b": int(self.b),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AffineModFold":
        return cls(modulus=int(raw["modulus"]), a=int(raw["a"]), b=int(raw["b"]))


@dataclass(frozen=True)
class LinearCarrierFold:
    """Exact FP64 linear carrier step x -> A @ x + b folded in O(log n) matrix multiplications."""

    A: torch.Tensor
    b: torch.Tensor

    def __post_init__(self) -> None:
        a_t = self.A.detach().to(dtype=torch.float64)
        b_t = self.b.detach().to(dtype=torch.float64).reshape(-1)
        if a_t.ndim != 2 or a_t.shape[0] != a_t.shape[1] or a_t.shape[0] != b_t.shape[0]:
            raise ValueError(f"incompatible shapes A={tuple(a_t.shape)}, b={tuple(b_t.shape)}")
        object.__setattr__(self, "A", a_t)
        object.__setattr__(self, "b", b_t)

    def fold(self, steps: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        d = int(self.A.shape[0])
        eye = torch.eye(d, device=self.A.device, dtype=torch.float64)
        zero = torch.zeros(d, device=self.A.device, dtype=torch.float64)

        def _op(left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]):
            m1, v1 = left
            m2, v2 = right
            return (m1 @ m2, m1 @ v2 + v1)

        (m_pow, v_sum), ops = monoid_pow_fold(_op, (eye, zero), (self.A, self.b), steps)
        return m_pow, v_sum, ops

    def apply(self, x: torch.Tensor, steps: int = 1) -> tuple[torch.Tensor, int]:
        m_pow, v_sum, ops = self.fold(steps)
        xd = x.to(device=m_pow.device, dtype=torch.float64)
        if xd.ndim == 1:
            return (m_pow @ xd + v_sum).to(dtype=x.dtype), ops
        return (xd @ m_pow.T + v_sum.unsqueeze(0)).to(dtype=x.dtype), ops


def hnet_temporal_folding_summary(model_or_engine: Any) -> dict[str, Any]:
    """Read H-Net chunking compression and folding statistics without mutating parameters."""
    model = getattr(model_or_engine, "model", model_or_engine)
    body = getattr(model, "body", model)
    hnet = getattr(body, "hnet_chunker", None)
    if hnet is None:
        return {"enabled": False}
    num_layers = int(getattr(getattr(body, "base", None), "num_layers", 32))
    enc = int(getattr(hnet, "enc_layers", 4))
    dec = int(getattr(hnet, "dec_layers", 4))
    core = max(0, num_layers - enc - dec)
    br = float(hnet.last_boundary_rate.item()) if hasattr(hnet, "last_boundary_rate") else 0.0
    eff = (float(enc + dec) / float(num_layers)) + (float(core) / float(num_layers)) * br
    return {
        "enabled": not bool(getattr(hnet, "_bypass", False)),
        "calls": int(hnet.calls.item()) if hasattr(hnet, "calls") else 0,
        "enc_layers": enc,
        "dec_layers": dec,
        "core_layers": core,
        "target_ratio": float(getattr(hnet, "target_ratio", 4.0)),
        "last_boundary_rate": br,
        "last_compression_ratio": float(hnet.last_compression_ratio.item()) if hasattr(hnet, "last_compression_ratio") else 1.0,
        "mean_boundary_rate_ema": float(hnet.mean_boundary_rate_ema.item()) if hasattr(hnet, "mean_boundary_rate_ema") else br,
        "effective_step_ratio": round(eff, 6),
        "last_fold_stats": getattr(hnet, "_last_fold_stats", None),
        "total_saved_core_steps": int(getattr(hnet, "_total_saved_core_steps", 0)),
    }


def _default_channels() -> dict[str, dict[str, float]]:
    return {
        "discovery": {"eval_steps": 0.0, "wall_ms": 0.0, "bytes_read": 0.0},
        "execution": {"eval_steps": 0.0, "tensor_ops": 0.0, "wall_ms": 0.0, "saved_core_steps": 0.0, "preview_hits": 0.0},
        "migration": {"transport_ops": 0.0, "wall_ms": 0.0},
        "maintenance": {"hot_objects": 0.0, "warm_objects": 0.0, "cold_objects": 0.0, "sqlite_bytes": 0.0},
        "verification": {"spot_checks": 0.0, "wall_ms": 0.0, "falsified_checks": 0.0},
        "reopen": {"rehydrations": 0.0, "bytes_read": 0.0, "wall_ms": 0.0},
        "interaction": {"external_bytes": 0.0, "world_dispatches": 0.0, "blocked_dispatches": 0.0},
    }


@dataclass
class FullCostVector:
    """Block D non-scalarized 7-channel metabolic cost ledger keeping incompatible units separate."""

    channels: dict[str, dict[str, float]] = field(default_factory=_default_channels)

    def add_channel(self, channel: str, **deltas: float) -> "FullCostVector":
        ch = self.channels.setdefault(str(channel), {})
        for k, v in deltas.items():
            ch[str(k)] = float(ch.get(str(k), 0.0)) + float(v)
        return self

    def set_maintenance(self, **vals: float) -> "FullCostVector":
        ch = self.channels.setdefault("maintenance", {})
        for k, v in vals.items():
            ch[str(k)] = float(v)
        return self

    def totals_by_axis(self) -> dict[str, float]:
        """Sum only commensurate units across channels; never mix ms with bytes or tensor ops."""
        axes = (
            "wall_ms",
            "bytes_read",
            "eval_steps",
            "tensor_ops",
            "transport_ops",
            "external_bytes",
            "hot_objects",
            "warm_objects",
            "cold_objects",
            "rehydrations",
            "spot_checks",
            "saved_core_steps",
            "preview_hits",
        )
        out = {ax: 0.0 for ax in axes}
        for ch in self.channels.values():
            for ax in axes:
                if ax in ch:
                    out[ax] += float(ch[ax])
        return out

    def pareto_dominates(
        self,
        other: "FullCostVector",
        axes: tuple[str, ...] = ("wall_ms", "bytes_read", "eval_steps", "tensor_ops", "hot_objects"),
    ) -> bool:
        a = self.totals_by_axis()
        b = other.totals_by_axis()
        strict = False
        for ax in axes:
            va = float(a.get(ax, 0.0))
            vb = float(b.get(ax, 0.0))
            if va > vb + 1e-12:
                return False
            if va < vb - 1e-12:
                strict = True
        return strict

    def weighted_cost(self, weights: dict[str, float]) -> float:
        totals = self.totals_by_axis()
        return float(sum(float(w) * float(totals.get(str(ax), 0.0)) for ax, w in weights.items()))

    def summary(self) -> dict[str, Any]:
        return {
            "channels": {k: dict(v) for k, v in self.channels.items()},
            "totals_by_axis": self.totals_by_axis(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "__cost_vec__": True,
            "channels": {k: {sk: float(sv) for sk, sv in v.items()} for k, v in self.channels.items()},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FullCostVector":
        base = _default_channels()
        for ch_name, vals in (raw.get("channels") or {}).items():
            target = base.setdefault(str(ch_name), {})
            for k, v in (vals or {}).items():
                target[str(k)] = float(v)
        return cls(channels=base)


def can_replace_realization(
    old_cost: FullCostVector,
    new_cost: FullCostVector,
    *,
    fidelity_err: float,
    eps_bound: float,
    budget_bounds: dict[str, float] | None = None,
    world_verified: bool = True,
    agreement_only: bool = False,
    weights: dict[str, float] | None = None,
) -> tuple[bool, str]:
    """Block D gate enforcing B13 truth separation, fidelity bound, B8 budgets, and full cost."""
    if agreement_only and not world_verified:
        return False, "b13_agreement_not_truth"
    if not math.isfinite(fidelity_err) or float(fidelity_err) > float(eps_bound):
        return False, "fidelity_exceeded"
    totals = new_cost.totals_by_axis()
    if budget_bounds:
        for axis, lim in budget_bounds.items():
            if float(totals.get(str(axis), 0.0)) > float(lim):
                return False, f"b8_budget_exceeded:{axis}"
    if weights is not None:
        if new_cost.weighted_cost(weights) < old_cost.weighted_cost(weights) - 1e-12:
            return True, "weighted_cheaper"
        return False, "not_weighted_cheaper"
    if new_cost.pareto_dominates(old_cost):
        return True, "pareto_cheaper"
    return False, "not_pareto_cheaper"


def _residency_counts(archive: Any, store: Any) -> tuple[int, int, int, int]:
    if archive is not None and getattr(archive, "db", None) is not None:
        try:
            rows = archive.db.execute(
                "SELECT coalesce(json_extract(lifecycle_json, '$.residency'), 'warm'), COUNT(*) "
                "FROM lifecore_object_versions WHERE is_head=1 GROUP BY 1"
            ).fetchall()
            counts = {str(r): int(c) for r, c in rows}
            sql_bytes = 0
            p = getattr(archive, "path", None)
            if p is not None and p.exists():
                sql_bytes = int(p.stat().st_size)
            return (
                counts.get("hot", 0),
                counts.get("warm", 0),
                counts.get("cold", 0),
                sql_bytes,
            )
        except Exception:
            pass
    recs = getattr(store, "records", {}) or {}
    hot_n = sum(1 for o in recs.values() if o.lifecycle.residency == "hot")
    warm_n = sum(1 for o in recs.values() if o.lifecycle.residency == "warm")
    cold_n = sum(1 for o in recs.values() if o.lifecycle.residency == "cold")
    return hot_n, warm_n, cold_n, 0


def offload_cold_objects(
    archive: Any,
    store: Any,
    *,
    hot_caps: dict[str, int] | None = None,
    cold_stale_cycles: int = 256,
    clock: int = 0,
    cost_ledger: FullCostVector | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Demote lowest-worth excess hot objects to warm (and stale warm -> cold) preserving truth."""
    t0 = time.perf_counter()
    caps = DEFAULT_HOT_CAPS if hot_caps is None else hot_caps
    swept_ram = 0
    demoted_warm: list[str] = []
    demoted_cold = 0

    for oid in list(store.records.keys()):
        if _is_protected(oid):
            continue
        obj = store.records[oid]
        if obj.lifecycle.residency in ("warm", "cold"):
            store.records.pop(oid, None)
            swept_ram += 1

    writable = bool(persist and archive is not None and ensure_lifecore_change_tables(archive) and _archive_is_writable(archive))
    db_updates: list[tuple[str, str]] = []

    by_bucket: dict[str, list[Any]] = {}
    for oid, obj in store.records.items():
        if _is_protected(oid) or obj.lifecycle.residency != "hot":
            continue
        by_bucket.setdefault(_residency_bucket(oid), []).append(obj)

    for bucket, cap in caps.items():
        objs = by_bucket.get(bucket, [])
        if len(objs) <= int(cap):
            continue
        objs.sort(
            key=lambda o: (
                float(object_net_worth(store, o.obj_id)),
                int((store.usage_stats.get(o.obj_id) or {}).get("touched_clock", 0)),
                str(o.obj_id),
            )
        )
        n_demote = len(objs) - int(cap)
        for o in objs[:n_demote]:
            new_lc = replace(o.lifecycle, residency="warm")
            lc_json = json.dumps(new_lc.to_dict(), allow_nan=False)
            db_updates.append((lc_json, str(o.obj_id)))
            store.records.pop(o.obj_id, None)
            demoted_warm.append(str(o.obj_id))

    if writable and (db_updates or int(clock) > int(cold_stale_cycles)):
        try:
            def _apply_sql() -> int:
                for lc_json, oid in db_updates:
                    archive.db.execute(
                        "UPDATE lifecore_object_versions SET lifecycle_json=? WHERE obj_id=? AND is_head=1",
                        (lc_json, oid),
                    )
                cold_n = 0
                if int(clock) > int(cold_stale_cycles):
                    cutoff = int(clock) - int(cold_stale_cycles)
                    cur = archive.db.execute(
                        "UPDATE lifecore_object_versions "
                        "SET lifecycle_json = json_set(lifecycle_json, '$.residency', 'cold') "
                        "WHERE is_head=1 "
                        "AND json_extract(lifecycle_json, '$.residency')='warm' "
                        "AND obj_id NOT LIKE 'lifecore:learner:%' "
                        "AND obj_id NOT LIKE 'lifecore:graph:%' "
                        "AND obj_id NOT LIKE 'lifecore:prog:%' "
                        "AND obj_id IN ("
                        "  SELECT obj_id FROM lifecore_usage_stats "
                        "  WHERE touched_clock > 0 AND touched_clock < ?"
                        ")",
                        (cutoff,),
                    )
                    cold_n = int(cur.rowcount or 0)
                return cold_n

            if getattr(archive.db, "in_transaction", False):
                demoted_cold = _apply_sql()
            else:
                with archive.db:
                    demoted_cold = _apply_sql()
        except Exception:
            pass

    wall_ms = (time.perf_counter() - t0) * 1000.0
    if cost_ledger is not None:
        cost_ledger.add_channel(
            "migration",
            transport_ops=float(swept_ram + len(demoted_warm) + demoted_cold),
            wall_ms=wall_ms,
        )
        hot_n, warm_n, cold_n, sql_b = _residency_counts(archive, store)
        cost_ledger.set_maintenance(
            hot_objects=hot_n,
            warm_objects=warm_n,
            cold_objects=cold_n,
            sqlite_bytes=sql_b,
        )

    return {
        "swept_ram": int(swept_ram),
        "demoted_warm": demoted_warm,
        "demoted_cold": int(demoted_cold),
        "hot_remaining": len(store.records),
        "wall_ms": round(wall_ms, 4),
    }


def rehydrate_lifecore_object(
    archive: Any,
    store: Any,
    obj_id: str,
    *,
    promote_hot: bool = False,
    clock: int = 0,
    cost_ledger: FullCostVector | None = None,
):
    """Hydrate a warm/cold object from SQLite, optionally promoting residency='hot', billing reopen cost."""
    t0 = time.perf_counter()
    oid = str(obj_id)
    byte_len = 0
    if archive is not None and getattr(archive, "db", None) is not None:
        try:
            row = archive.db.execute(
                "SELECT length(closure_json) + length(lifecycle_json) + length(metadata_json) "
                "FROM lifecore_object_versions WHERE obj_id=? AND is_head=1",
                (oid,),
            ).fetchone()
            if row and row[0] is not None:
                byte_len = int(row[0])
        except Exception:
            byte_len = 0

    obj = hydrate_lifecore_object(archive, store, oid)
    if obj is not None and promote_hot and obj.lifecycle.residency != "hot":
        new_lc = replace(obj.lifecycle, residency="hot")
        obj = replace(obj, lifecycle=new_lc)
        store.records[oid] = obj
        if archive is not None and ensure_lifecore_change_tables(archive) and _archive_is_writable(archive):
            lc_json = json.dumps(new_lc.to_dict(), allow_nan=False)
            try:
                if getattr(archive.db, "in_transaction", False):
                    archive.db.execute(
                        "UPDATE lifecore_object_versions SET lifecycle_json=? WHERE obj_id=? AND is_head=1",
                        (lc_json, oid),
                    )
                else:
                    with archive.db:
                        archive.db.execute(
                            "UPDATE lifecore_object_versions SET lifecycle_json=? WHERE obj_id=? AND is_head=1",
                            (lc_json, oid),
                        )
            except Exception:
                pass

    wall_ms = (time.perf_counter() - t0) * 1000.0
    if obj is not None:
        if cost_ledger is not None:
            cost_ledger.add_channel("reopen", rehydrations=1.0, bytes_read=float(byte_len), wall_ms=wall_ms)
            hot_n, warm_n, cold_n, sql_b = _residency_counts(archive, store)
            cost_ledger.set_maintenance(
                hot_objects=hot_n,
                warm_objects=warm_n,
                cold_objects=cold_n,
                sqlite_bytes=sql_b,
            )
        st = dict(store.usage_stats.get(oid, {}))
        rc = int(st.get("reopen_count", 0)) + 1
        rtot = float(st.get("total_reopen_ms", 0.0)) + wall_ms
        update_lifecore_usage(
            archive if _archive_is_writable(archive) else None,
            store,
            oid,
            clock=int(clock),
            extra_updates={
                "reopen_count": rc,
                "total_reopen_ms": rtot,
                "mean_reopen_ms": rtot / float(rc),
            },
        )
    return obj


def observe_metabolism_step(
    engine: Any,
    adapter: Any = None,
    consumed_events: Any = (),
    *,
    sweep_every: int = 8,
) -> FullCostVector | None:
    """Record incremental metabolic costs & run periodic hot/warm/cold offloading on engine."""
    if engine is None:
        return None
    ledger = getattr(engine, "_r5_metabolism", None)
    if not isinstance(ledger, FullCostVector):
        ledger = FullCostVector()
        ledger._seen_hnet_saved = 0
        ledger._seen_preview_hits = 0
        ledger._seen_preview_checks = 0
        ledger._step_count = 0
        engine._r5_metabolism = ledger

    ledger._step_count = int(getattr(ledger, "_step_count", 0)) + 1
    events_list = list(consumed_events or ())
    ext_bytes = sum(len(getattr(ev, "payload_bytes", b"") or b"") for ev in events_list)
    if ext_bytes > 0 or events_list:
        ledger.add_channel("interaction", external_bytes=float(ext_bytes), world_dispatches=float(len(events_list)))

    model = getattr(engine, "model", None)
    body = getattr(model, "body", None) if model is not None else None
    hnet = getattr(body, "hnet_chunker", None) if body is not None else None
    if hnet is not None:
        cur_saved = int(getattr(hnet, "_total_saved_core_steps", 0))
        prev_saved = int(getattr(ledger, "_seen_hnet_saved", 0))
        if cur_saved > prev_saved:
            ledger.add_channel("execution", saved_core_steps=float(cur_saved - prev_saved))
            ledger._seen_hnet_saved = cur_saved

    pc = getattr(engine, "_r2_preview_carrier", None)
    if pc is not None:
        cur_hits = int(getattr(pc, "hits", 0))
        prev_hits = int(getattr(ledger, "_seen_preview_hits", 0))
        if cur_hits > prev_hits:
            ledger.add_channel("execution", preview_hits=float(cur_hits - prev_hits))
            ledger._seen_preview_hits = cur_hits
        cur_chk = int(getattr(pc, "spot_checks", 0))
        prev_chk = int(getattr(ledger, "_seen_preview_checks", 0))
        if cur_chk > prev_chk:
            ledger.add_channel("verification", spot_checks=float(cur_chk - prev_chk))
            ledger._seen_preview_checks = cur_chk

    archive = getattr(model, "_causal_archive", None) if model is not None else None
    store = getattr(archive, "_lifecore_store", None) if archive is not None else None
    if archive is not None and canonical_lifecore(archive) and store is not None:
        clock = int(getattr(getattr(getattr(adapter, "store", None), "clocks", None), "body_seq", 0) or getattr(ledger, "_step_count", 0))
        if int(ledger._step_count) % max(1, int(sweep_every)) == 0:
            offload_cold_objects(archive, store, clock=clock, cost_ledger=ledger)
        else:
            hot_n, warm_n, cold_n, sql_b = _residency_counts(archive, store)
            ledger.set_maintenance(hot_objects=hot_n, warm_objects=warm_n, cold_objects=cold_n, sqlite_bytes=sql_b)
    return ledger
