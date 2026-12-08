"""Unforgeable UTF-8 Membrane protocol and bounded commitment experience archive.

Implements the physical Membrane boundary and lightweight cross-window reactivation
archive specified in ``LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md``:

1. **Process-level unforgeable Membrane receipts (`DO`)**:
   Model-side code can emit passive observations consumption or `MembraneAct`
   proposals with a pre-locked target port `r*`, but ONLY `UmweltMembraneHost`
   possesses the private capability secret required to mint `MembraneDo` receipts
   for genuinely dispatched actions (`V13_ShadowActionContract`). Multi-span
   caregiver/tool replies are preserved natively without any `len(spans)==1` gate.

2. **Bounded Hot/Cold Commitment & Experience Reactivation Archive**:
   Stores lightweight ~4 KiB boundary feature anchors (`source`, `action`,
   `projected_future`, `realized_successor`) plus sufficient commitment context
   in a bounded SQLite cold store — NEVER dumping tens of MBs of full-layer `S_t`.
   `pending` outbound commitments are strictly isolated and immune from eviction
   by calm passive reading floods (`Gap D` root dissolution). When a delayed
   `DO(re=id, r*)` arrives across arbitrary byte distance, the archived commitment
   is reactivated into `PastPresentField` (`M_{l,t}`) so "yesterday's projected
   future" settles side-by-side with today's observed reality.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_FORGERY_ERROR = (
    "MembraneDo receipts cannot be constructed by internal model code; "
    "only UmweltMembraneHost may mint external DO receipts for dispatched ACT frames."
)


class _HostCapability:
    """Opaque unforgeable capability token owned solely by an UmweltMembraneHost."""

    __slots__ = ("host_id",)

    def __init__(self, host_id: str):
        self.host_id = host_id


@dataclass(frozen=True)
class MembraneObs:
    """Passive Umwelt observation frame `OBS(r)` crossing the UTF-8 Membrane."""

    port: str
    payload: bytes
    tick: int

    def __post_init__(self):
        if not self.port or not isinstance(self.payload, (bytes, bytearray)) or len(self.payload) == 0:
            raise ValueError("MembraneObs requires a valid port and non-empty UTF-8 byte payload")
        self.payload.decode("utf-8")


@dataclass(frozen=True)
class MembraneIdle:
    """Blank-tick endogenous evolution event `IDLE` (`x_t = empty`)."""

    tick: int


@dataclass(frozen=True)
class MembraneAct:
    """Pre-locked port outbound action frame `ACT(id, r*)`.

    Target port `port` is locked prior to byte generation (Eq. 3 -> Eq. 4);
    post-hoc recipient rerouting is structurally impossible.
    """

    action_id: str
    port: str
    utterance: bytes
    context: bytes
    tick: int
    expiry_tick: int

    def __post_init__(self):
        if not self.action_id or not self.port:
            raise ValueError("MembraneAct requires non-empty action_id and pre-locked port")
        if not isinstance(self.utterance, bytes) or len(self.utterance) == 0:
            raise ValueError("MembraneAct requires non-empty UTF-8 utterance bytes")
        self.utterance.decode("utf-8")
        self.context.decode("utf-8")
        if self.expiry_tick <= self.tick:
            raise ValueError("expiry_tick must strictly exceed emission tick")


@dataclass(frozen=True)
class MembraneDo:
    """External signed receipt `DO(re=id, r*)` (supports single or multi-span replies)."""

    receipt_id: str
    action_id: str
    port: str
    spans: tuple[bytes, ...]
    tick: int
    _capability: _HostCapability
    _expected_capability: _HostCapability

    def __post_init__(self):
        if (
            not isinstance(self._capability, _HostCapability)
            or self._capability is not self._expected_capability
        ):
            raise PermissionError(_FORGERY_ERROR)
        if not self.spans or any(not isinstance(s, bytes) or len(s) == 0 for s in self.spans):
            raise ValueError("MembraneDo requires at least one non-empty UTF-8 byte span")
        for span in self.spans:
            span.decode("utf-8")

    @property
    def joined_bytes(self) -> bytes:
        return b"\n".join(self.spans)


@dataclass
class OpenPortSpec:
    """V10/V11/V13 Dynamic Open Port descriptor & protocol transition carrier.

    Separates Membrane authorization (`present` / `authorized`, V13 hard veto)
    from learned empirical protocol statistics (`unexplored_mass`, `reliability`, V11).
    """

    port: str
    present: bool = True
    authorized: bool = True
    base_cost: float = 0.08
    attempts: int = 0
    successes: int = 0
    failures: int = 0

    @property
    def unexplored_mass(self) -> float:
        """V11 strict non-zero epistemic uncertainty radius: 1/sqrt(attempts + 1)."""
        return 1.0 / math.sqrt(float(self.attempts + 1))

    @property
    def reliability(self) -> float:
        return float(self.successes + 1) / float(self.attempts + 2)


class OpenPortRegistry:
    """V10/V11/V13 Dynamic Open Interface Schema enforcing utility-independent Membrane authorization."""

    def __init__(self, initial_ports: Iterable[str] = ("mother", "book", "tool")):
        self.ports: dict[str, OpenPortSpec] = {}
        self.version: int = 1
        for p in dict.fromkeys(initial_ports):
            self.ports[p] = OpenPortSpec(port=p, present=True, authorized=True)

    def register_port(
        self,
        port: str,
        *,
        present: bool = True,
        authorized: bool = True,
        base_cost: float = 0.08,
    ) -> OpenPortSpec:
        if not port:
            raise ValueError("port name must be non-empty")
        existing = self.ports.get(port)
        if existing is None:
            spec = OpenPortSpec(port=port, present=present, authorized=authorized, base_cost=float(base_cost))
            self.ports[port] = spec
            self.version += 1
            return spec
        existing.present = bool(present)
        existing.authorized = bool(authorized)
        existing.base_cost = float(base_cost)
        self.version += 1
        return existing

    def set_presence(self, port: str, present: bool) -> None:
        if port not in self.ports:
            self.register_port(port, present=present)
        else:
            self.ports[port].present = bool(present)
            self.version += 1

    def can_dispatch(self, port: str) -> bool:
        """V13 hard Membrane authorization check: strictly independent of utility psi."""
        spec = self.ports.get(port)
        return spec is not None and spec.present and spec.authorized

    def record_outcome(self, port: str, *, delivered: bool) -> None:
        spec = self.ports.get(port)
        if spec is None:
            spec = self.register_port(port)
        spec.attempts += 1
        if delivered:
            spec.successes += 1
        else:
            spec.failures += 1

    def active_ports(self, requested: Iterable[str] | None = None) -> tuple[str, ...]:
        cand = tuple(self.ports.keys()) if requested is None else tuple(requested)
        return tuple(p for p in cand if self.can_dispatch(p))

    def snapshot_dict(self) -> dict:
        return dict(
            version=self.version,
            ports={
                k: dict(
                    present=v.present,
                    authorized=v.authorized,
                    base_cost=v.base_cost,
                    attempts=v.attempts,
                    successes=v.successes,
                    failures=v.failures,
                    unexplored_mass=v.unexplored_mass,
                    reliability=v.reliability,
                )
                for k, v in self.ports.items()
            },
        )


class UmweltMembraneHost:
    """External Umwelt host enforcing Membrane port permissions and receipt authenticity."""

    def __init__(self, allowed_ports: Iterable[str] = ("mother", "book", "tool")):
        ports = tuple(dict.fromkeys(allowed_ports))
        if not ports or any(not p for p in ports):
            raise ValueError("at least one non-empty allowed Membrane port is required")
        self.allowed_ports: tuple[str, ...] = ports
        self.port_registry = OpenPortRegistry(ports)
        self._secret = _HostCapability(f"umwelt-host-{id(self):x}")
        self._dispatched: dict[str, MembraneAct] = {}
        self._settled: set[str] = set()
        self._stream_buffers: dict[str, list[bytes]] = {}

    def register_open_port(self, port: str, *, present: bool = True, base_cost: float = 0.08) -> OpenPortSpec:
        """Dynamically admit a newly discovered external port into the Membrane (V10)."""
        if port not in self.allowed_ports:
            self.allowed_ports = self.allowed_ports + (port,)
        return self.port_registry.register_port(port, present=present, authorized=True, base_cost=base_cost)

    def set_port_presence(self, port: str, present: bool) -> None:
        """Update live port availability (e.g., offline / HTTP 502 triggers V13 hard veto)."""
        self.port_registry.set_presence(port, present)

    def verify_receipt(self, receipt: MembraneDo) -> MembraneAct:
        if not isinstance(receipt, MembraneDo) or receipt._capability is not self._secret:
            raise PermissionError(_FORGERY_ERROR)
        origin = self._dispatched.get(receipt.action_id)
        if origin is None or origin.port != receipt.port:
            raise PermissionError("receipt does not match any dispatched action on this port")
        return origin

    def register_dispatch(self, act: MembraneAct) -> None:
        if not isinstance(act, MembraneAct):
            raise TypeError("expected MembraneAct frame")
        if not self.port_registry.can_dispatch(act.port):
            raise PermissionError(
                f"V13 Membrane veto: port {act.port!r} is offline or unauthorized in OpenPortRegistry"
            )
        if act.action_id in self._dispatched:
            raise ValueError(f"duplicate action_id {act.action_id!r}")
        self._dispatched[act.action_id] = act

    def mint_receipt(
        self,
        action_id: str,
        spans: bytes | str | Iterable[bytes | str],
        *,
        tick: int,
        receipt_id: str | None = None,
    ) -> MembraneDo:
        act = self._dispatched.get(action_id)
        if act is None:
            raise PermissionError(f"cannot mint DO receipt for undispatched action {action_id!r}")
        if action_id in self._settled:
            raise ValueError(f"action {action_id!r} was already settled once")
        if isinstance(spans, (bytes, str)):
            raw_list = [spans]
        else:
            raw_list = list(spans)
        byte_spans = tuple(s.encode("utf-8") if isinstance(s, str) else bytes(s) for s in raw_list)
        rid = receipt_id or f"do:{action_id}"
        receipt = MembraneDo(
            receipt_id=rid,
            action_id=action_id,
            port=act.port,
            spans=byte_spans,
            tick=int(tick),
            _capability=self._secret,
            _expected_capability=self._secret,
        )
        self._settled.add(action_id)
        self.port_registry.record_outcome(act.port, delivered=True)
        return receipt

    def stream_receipt_chunk(
        self,
        action_id: str,
        chunk: bytes | str,
        *,
        tick: int,
        complete: bool = False,
        receipt_id: str | None = None,
    ) -> tuple[MembraneObs | None, MembraneDo | None]:
        """Deliver streamed receipt fragment independently of its completion marker.

        Interrupted/partial chunks enter as real `MembraneObs` bytes without granting
        commitment credit; only when `complete=True` arrives does the host mint the
        unforgeable `MembraneDo` receipt covering all accumulated spans (at most once).
        """
        act = self._dispatched.get(action_id)
        if act is None:
            raise PermissionError(f"cannot stream receipt for undispatched action {action_id!r}")
        raw = chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
        obs = MembraneObs(port=act.port, payload=raw, tick=int(tick)) if raw else None
        buf = self._stream_buffers.setdefault(action_id, [])
        if raw:
            buf.append(raw)
        if not complete:
            return obs, None
        if action_id in self._settled or not buf:
            return obs, None
        spans = tuple(buf)
        del self._stream_buffers[action_id]
        receipt = self.mint_receipt(action_id, spans, tick=int(tick), receipt_id=receipt_id)
        return obs, receipt


class UnifiedExperienceArchive(nn.Module):
    """Bounded GPU hot anchor pool + bounded SQLite cold commitment archive.

    Compatible with `PastPresentField.prepare` (`_read_credit_active`,
    `read_credit_enabled`, `_read_participation`) while eliminating `comp_buf`,
    `disc_rel` rules, and mixed 64-slot eviction queues.
    """

    def __init__(
        self,
        width: int = 256,
        capacity: int = 4096,
        topk: int = 8,
        db_path: Path | None = None,
        max_cold_records: int = 32768,
        max_context_bytes: int = 768,
    ):
        super().__init__()
        if width < 1 or capacity < 8 or not 1 <= topk <= capacity:
            raise ValueError("invalid UnifiedExperienceArchive dimensions")
        self.width = int(width)
        self.capacity = int(capacity)
        self.topk = int(topk)
        self.max_cold_records = int(max_cold_records)
        self.max_context_bytes = int(max_context_bytes)

        # Lightweight ~4 KiB/slot boundary anchors: [source, action, projected_future, realized_successor]
        self.register_buffer("source", torch.zeros(capacity, width))
        self.register_buffer("action", torch.zeros(capacity, width))
        self.register_buffer("successor", torch.zeros(capacity, width))
        self.register_buffer("long_successor", torch.zeros(capacity, width))
        self.register_buffer("occupied", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer("is_pending", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer("is_causal_settled", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer("is_utility_pending", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer("birth_tick", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("last_touch", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("expiry_tick", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("protected_until", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("read_credit_mean", torch.zeros(capacity))
        self.register_buffer("read_credit_count", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("read_credit_version", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("history", torch.zeros(256, width))
        self.register_buffer("history_valid", torch.zeros(256, dtype=torch.bool))
        self.register_buffer("history_cursor", torch.zeros((), dtype=torch.long))
        self.register_buffer("clock", torch.zeros((), dtype=torch.long))

        # Read-credit hook contract expected by PastPresentField.prepare()
        self.read_credit_enabled: bool = True
        self._read_credit_active: bool = False
        self._read_participation: list = []
        self._read_credit_entries: int = 0
        self.read_credit_lr: float = 0.05

        # Commitment index: action_id -> hot slot (or -1 if parked in cold SQLite)
        self._action_to_slot: dict[str, int] = {}
        self._slot_to_action: dict[int, str] = {}

        self.db_path = Path(db_path) if db_path is not None else None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.db_path)
        else:
            self.db = sqlite3.connect(":memory:")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS commitments (
                action_id TEXT PRIMARY KEY,
                port TEXT NOT NULL,
                status TEXT NOT NULL,
                utility_status TEXT NOT NULL DEFAULT 'pending_receipt',
                credit_scope TEXT NOT NULL DEFAULT 'unobserved',
                origin_round INTEGER NOT NULL DEFAULT 0,
                protected_until_round INTEGER NOT NULL DEFAULT 48,
                eval_horizon INTEGER NOT NULL DEFAULT 12,
                eval_opportunities INTEGER NOT NULL DEFAULT 0,
                last_eval_round INTEGER NOT NULL DEFAULT -1,
                emit_tick INTEGER NOT NULL,
                expiry_tick INTEGER NOT NULL,
                protected_until_tick INTEGER NOT NULL DEFAULT 0,
                settled_tick INTEGER,
                hot_slot INTEGER NOT NULL,
                version INTEGER NOT NULL,
                path_kind TEXT NOT NULL DEFAULT 'gen',
                cost_spent REAL NOT NULL DEFAULT 0.0,
                context_bytes BLOB NOT NULL,
                utterance_bytes BLOB NOT NULL,
                modal_pred_json TEXT NOT NULL,
                anchors_blob BLOB NOT NULL,
                receipt_spans_json TEXT,
                exog_residual_blob BLOB,
                prefix_meta_json TEXT,
                read_obs_json TEXT NOT NULL DEFAULT '[]',
                total_obs_json TEXT NOT NULL DEFAULT '[]',
                weak_transfer_mean REAL,
                weak_transfer_count INTEGER NOT NULL DEFAULT 0,
                weak_native_proxy_mean REAL,
                weak_native_proxy_count INTEGER NOT NULL DEFAULT 0,
                future_transfer_sum REAL NOT NULL DEFAULT 0.0,
                future_transfer_count INTEGER NOT NULL DEFAULT 0,
                independent_verified_count INTEGER NOT NULL DEFAULT 0,
                struct_shift_mean REAL NOT NULL DEFAULT 0.0,
                shadow_audited INTEGER NOT NULL DEFAULT 0,
                distilled_native INTEGER NOT NULL DEFAULT 0,
                calibrations_done INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_commitments_status ON commitments(status, expiry_tick);
            CREATE INDEX IF NOT EXISTS idx_commitments_util ON commitments(status, utility_status, settled_tick);
            CREATE TABLE IF NOT EXISTS dsh_commits (
                step_id TEXT PRIMARY KEY,
                action_id TEXT NOT NULL,
                port TEXT NOT NULL,
                checkpoint_ref_json TEXT,
                receipt_text TEXT NOT NULL,
                committed_tick INTEGER NOT NULL,
                settled INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        # Backward-compatible schema upgrade if opening an older SQLite database
        cols = {row[1] for row in self.db.execute("PRAGMA table_info(commitments)").fetchall()}
        migrations = (
            ("exog_residual_blob", "BLOB"),
            ("read_credit_mean", "REAL NOT NULL DEFAULT 0"),
            ("read_credit_count", "INTEGER NOT NULL DEFAULT 0"),
            ("utility_status", "TEXT NOT NULL DEFAULT 'pending_receipt'"),
            ("credit_scope", "TEXT NOT NULL DEFAULT 'unobserved'"),
            ("origin_round", "INTEGER NOT NULL DEFAULT 0"),
            ("protected_until_round", "INTEGER NOT NULL DEFAULT 48"),
            ("eval_horizon", "INTEGER NOT NULL DEFAULT 12"),
            ("eval_opportunities", "INTEGER NOT NULL DEFAULT 0"),
            ("last_eval_round", "INTEGER NOT NULL DEFAULT -1"),
            ("protected_until_tick", "INTEGER NOT NULL DEFAULT 0"),
            ("path_kind", "TEXT NOT NULL DEFAULT 'gen'"),
            ("cost_spent", "REAL NOT NULL DEFAULT 0.0"),
            ("prefix_meta_json", "TEXT"),
            ("read_obs_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("total_obs_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("weak_transfer_mean", "REAL"),
            ("weak_transfer_count", "INTEGER NOT NULL DEFAULT 0"),
            ("weak_native_proxy_mean", "REAL"),
            ("weak_native_proxy_count", "INTEGER NOT NULL DEFAULT 0"),
            ("future_transfer_sum", "REAL NOT NULL DEFAULT 0.0"),
            ("future_transfer_count", "INTEGER NOT NULL DEFAULT 0"),
            ("independent_verified_count", "INTEGER NOT NULL DEFAULT 0"),
            ("struct_shift_mean", "REAL NOT NULL DEFAULT 0.0"),
            ("shadow_audited", "INTEGER NOT NULL DEFAULT 0"),
            ("distilled_native", "INTEGER NOT NULL DEFAULT 0"),
            ("calibrations_done", "INTEGER NOT NULL DEFAULT 0"),
        )
        changed = False
        for col_name, col_def in migrations:
            if col_name not in cols:
                self.db.execute(f"ALTER TABLE commitments ADD COLUMN {col_name} {col_def}")
                changed = True
        if changed:
            self.db.commit()

    def close(self) -> None:
        if self.db is not None:
            self.db.close()

    def backup_sqlite_to(self, dest_path: Path) -> Path:
        """Atomically back up SQLite archive for complete single-slot shadow snapshots (§5.6 B)."""
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            dest_path.unlink()
        dst = sqlite3.connect(dest_path)
        try:
            self.db.backup(dst)
        finally:
            dst.close()
        return dest_path

    def restore_sqlite_from(self, src_path: Path, action_to_slot: dict[str, int], slot_to_action: dict[int, str]) -> None:
        """Restore complete SQLite archive & slot index maps from a shadow snapshot."""
        src = sqlite3.connect(Path(src_path))
        try:
            src.backup(self.db)
        finally:
            src.close()
        self._action_to_slot = {str(k): int(v) for k, v in action_to_slot.items()}
        self._slot_to_action = {int(k): str(v) for k, v in slot_to_action.items()}

    @torch.no_grad()
    def seed_from_legacy_memory(self, model_sd: dict[str, torch.Tensor]) -> int:
        """Inherit occupied 4-tuple experience anchors from 16025 without discrete laws."""
        occ = model_sd.get("memory.occupied")
        if occ is None:
            return 0
        n = min(self.capacity, occ.shape[0])
        device = self.source.device
        dtype = self.source.dtype
        self.occupied[:n].copy_(occ[:n].to(device))
        for name in ("source", "action", "successor", "long_successor"):
            t = model_sd.get(f"memory.{name}")
            if t is not None:
                getattr(self, name)[:n].copy_(t[:n].to(device=device, dtype=dtype))
        for src_k, dst_k in (
            ("memory.read_credit_mean", "read_credit_mean"),
            ("memory.read_credit_count", "read_credit_count"),
            ("memory.read_credit_version", "read_credit_version"),
            ("memory.birth", "birth_tick"),
            ("memory.last_touch", "last_touch"),
        ):
            t = model_sd.get(src_k)
            if t is not None:
                getattr(self, dst_k)[:n].copy_(t[:n].to(getattr(self, dst_k).device))
        hist = model_sd.get("memory.history")
        hval = model_sd.get("memory.history_valid")
        if hist is not None and hval is not None:
            hn = min(self.history.shape[0], hist.shape[0])
            self.history[:hn].copy_(hist[:hn].to(device=device, dtype=dtype))
            self.history_valid[:hn].copy_(hval[:hn].to(device))
        return int(self.occupied.sum().item())

    @torch.no_grad()
    def record_history_feature(self, feat: torch.Tensor) -> None:
        idx = int(self.history_cursor.item()) % self.history.shape[0]
        self.history[idx].copy_(feat.detach().reshape(-1)[: self.width])
        self.history_valid[idx] = True
        self.history_cursor.add_(1)

    @torch.no_grad()
    def _allocate_slot(self, tick: int, *, for_commitment: bool) -> int:
        free = torch.nonzero(~self.occupied, as_tuple=False).flatten()
        if free.numel() > 0:
            return int(free[0].item())
        protected_now = self.is_pending | (self.protected_until > int(tick))
        evictable = torch.nonzero(~protected_now, as_tuple=False).flatten()
        if evictable.numel() == 0:
            # Fall back to non-pending slots if all occupied slots are within soft protection window
            evictable = torch.nonzero(~self.is_pending, as_tuple=False).flatten()
        if evictable.numel() == 0:
            if not for_commitment:
                return -1
            # All hot slots hold pending commitments. Park one in the
            # durable archive without changing its world status.
            evictable = torch.nonzero(self.is_pending, as_tuple=False).flatten()
        # Rank evictable slots by bounded signed transfer credit + recency
        utility = self.read_credit_mean[evictable].tanh()
        age_penalty = (tick - self.last_touch[evictable]).clamp_min(0).float() * 1e-4
        victim_pos = int(torch.argmin(utility - age_penalty).item())
        victim = int(evictable[victim_pos].item())
        old_aid = self._slot_to_action.pop(victim, None)
        if old_aid is not None:
            self._action_to_slot.pop(old_aid, None)
            self.db.execute(
                """UPDATE commitments SET hot_slot=-1, read_credit_mean=?, read_credit_count=?
                   WHERE action_id=?""",
                (float(self.read_credit_mean[victim]), int(self.read_credit_count[victim]), old_aid),
            )
            self.db.commit()
        return victim

    def _retirable_commitments(self, tick: int, decision_round: int, limit: int) -> list:
        return self.db.execute(
            """SELECT action_id FROM commitments WHERE status != 'pending'
               AND protected_until_tick <= ? AND protected_until_round <= ?
               ORDER BY emit_tick, action_id LIMIT ?""",
            (int(tick), int(decision_round), limit),
        ).fetchall()

    def can_open_commitment(self, tick: int, decision_round: int) -> bool:
        count = self.db.execute("SELECT count(*) FROM commitments").fetchone()[0]
        need = count - self.max_cold_records + 1
        return need <= 0 or len(self._retirable_commitments(tick, decision_round, need)) == need

    def hot_slot_of(self, action_id: str) -> int | None:
        slot = self._action_to_slot.get(action_id)
        return slot if slot is not None and self._slot_to_action.get(slot) == action_id else None

    @torch.no_grad()
    def commit_calm_episode(
        self,
        source_feat: torch.Tensor,
        successor_feat: torch.Tensor,
        long_feat: torch.Tensor,
        *,
        tick: int,
    ) -> int:
        """Record a calm passive reading transition; strictly barred from evicting pending commitments."""
        self.clock.fill_(max(int(self.clock.item()), int(tick)))
        self.record_history_feature(long_feat)
        slot = self._allocate_slot(tick, for_commitment=False)
        if slot < 0:
            return -1
        self.source[slot].copy_(source_feat.detach().reshape(-1))
        self.action[slot].copy_(source_feat.detach().reshape(-1))
        self.successor[slot].copy_(successor_feat.detach().reshape(-1))
        self.long_successor[slot].copy_(long_feat.detach().reshape(-1))
        self.occupied[slot] = True
        self.is_pending[slot] = False
        self.is_causal_settled[slot] = False
        self.is_utility_pending[slot] = False
        self.birth_tick[slot] = int(tick)
        self.last_touch[slot] = int(tick)
        self.expiry_tick[slot] = 0
        self.protected_until[slot] = 0
        self.read_credit_mean[slot] = 0.0
        self.read_credit_count[slot] = 0
        self.read_credit_version[slot].add_(1)
        return slot

    @torch.no_grad()
    def archive_commitment(
        self,
        act: MembraneAct,
        source_feat: torch.Tensor,
        action_feat: torch.Tensor,
        projected_future_feat: torch.Tensor,
        modal_pred_probs: torch.Tensor,
        *,
        path_kind: str = "gen",
        cost_spent: float = 0.0,
        prefix_meta: dict | None = None,
        protection_window: int = 64,
        origin_round: int = 0,
        protection_rounds: int = 48,
        eval_horizon: int = 12,
    ) -> int:
        """Seal outbound `ACT(id, r*)` commitment with immutable historical identity within 48-round protection window."""
        existing = self.db.execute(
            "SELECT protected_until_tick FROM commitments WHERE action_id=?",
            (act.action_id,),
        ).fetchone()
        if existing is not None:
            raise PermissionError(
                f"Historical identity invariant violation: cannot overwrite protected commitment {act.action_id!r}"
            )
        count = self.db.execute("SELECT count(*) FROM commitments").fetchone()[0]
        need = max(0, count - self.max_cold_records + 1)
        retired = self._retirable_commitments(act.tick, origin_round, need) if need else []
        if len(retired) < need:
            raise OverflowError("no durable capacity for a new commitment")
        if retired:
            with self.db:
                self.db.executemany("DELETE FROM commitments WHERE action_id=?", retired)
            for (aid,) in retired:
                old_slot = self.hot_slot_of(aid)
                self._action_to_slot.pop(aid, None)
                if old_slot is not None:
                    self._slot_to_action.pop(old_slot)
                    self.occupied[old_slot] = False
                    self.is_causal_settled[old_slot] = False
                    self.is_utility_pending[old_slot] = False
        self.clock.fill_(max(int(self.clock.item()), int(act.tick)))
        slot = self._allocate_slot(act.tick, for_commitment=True)
        src = source_feat.detach().reshape(-1)
        af = action_feat.detach().reshape(-1)
        pf = projected_future_feat.detach().reshape(-1)
        self.source[slot].copy_(src)
        self.action[slot].copy_(af)
        # Seal "now's projected future" into successor[slot]; long_successor awaits realized DO
        self.successor[slot].copy_(pf)
        self.long_successor[slot].copy_(pf)
        self.occupied[slot] = True
        self.is_pending[slot] = True
        self.is_causal_settled[slot] = False
        self.is_utility_pending[slot] = False
        self.birth_tick[slot] = int(act.tick)
        self.last_touch[slot] = int(act.tick)
        self.expiry_tick[slot] = int(act.expiry_tick)
        prot_until = int(act.expiry_tick) + max(1, int(protection_window))
        prot_until_round = int(origin_round) + max(1, int(protection_rounds))
        self.protected_until[slot] = prot_until
        # G6: Neutral zero credit prior to genuine cross-situation transfer (no hardcoded priority bonus)
        self.read_credit_mean[slot] = 0.0
        self.read_credit_count[slot] = 0
        self.read_credit_version[slot].add_(1)
        ver = int(self.read_credit_version[slot].item())

        self._action_to_slot[act.action_id] = slot
        self._slot_to_action[slot] = act.action_id

        ctx_trimmed = self._retained_action_context(act.context)
        anchors_np = torch.stack((src, af, pf, pf), dim=0).detach().cpu().float().numpy()
        modal_json = json.dumps(modal_pred_probs.detach().cpu().float().tolist())
        prefix_json = json.dumps(prefix_meta, ensure_ascii=False) if prefix_meta is not None else None
        with self.db:
            self.db.execute(
                """
                INSERT INTO commitments
                (action_id, port, status, utility_status, credit_scope, origin_round, protected_until_round,
                 eval_horizon, eval_opportunities, last_eval_round, emit_tick, expiry_tick, protected_until_tick,
                 settled_tick, hot_slot, version, path_kind, cost_spent, context_bytes, utterance_bytes,
                 modal_pred_json, anchors_blob, receipt_spans_json, prefix_meta_json, read_obs_json, total_obs_json)
                VALUES (?, ?, 'pending', 'pending_receipt', 'unobserved', ?, ?, ?, 0, -1, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, '[]', '[]')
                """,
                (
                    act.action_id,
                    act.port,
                    int(origin_round),
                    prot_until_round,
                    int(eval_horizon),
                    int(act.tick),
                    int(act.expiry_tick),
                    prot_until,
                    int(slot),
                    ver,
                    str(path_kind),
                    float(cost_spent),
                    sqlite3.Binary(ctx_trimmed),
                    sqlite3.Binary(act.utterance),
                    modal_json,
                    sqlite3.Binary(anchors_np.tobytes()),
                    prefix_json,
                ),
            )
        return slot

    def _anchor_residual(self, blob: bytes) -> torch.Tensor:
        anchors = np.frombuffer(blob, dtype=np.float32).reshape(4, self.width)
        return torch.as_tensor(anchors[2] - anchors[0], device=self.source.device, dtype=self.source.dtype)

    @torch.no_grad()
    def withhold_receipt_for_audit(self, action_id: str, tick: int) -> None:
        """Close the factual delivery in an audit branch without assimilating its evidence."""
        with self.db:
            changed = self.db.execute(
                """UPDATE commitments SET status='censored', utility_status='censored', settled_tick=?
                   WHERE action_id=? AND status IN ('pending','expired')""",
                (int(tick), action_id),
            ).rowcount
        if changed != 1:
            raise ValueError(f"cannot withhold receipt for {action_id!r}")
        slot = self.hot_slot_of(action_id)
        if slot is not None:
            self.is_pending[slot] = False

    @torch.no_grad()
    def expire_overdue(self, current_tick: int) -> list[dict]:
        """Transition overdue pending commitments to explicit `expired` observation facts."""
        rows = self.db.execute(
            """SELECT action_id, anchors_blob FROM commitments
               WHERE status='pending' AND expiry_tick <= ? ORDER BY expiry_tick, action_id""",
            (int(current_tick),),
        ).fetchall()
        if not rows:
            return []
        expired = []
        with self.db:
            for aid, anchors in rows:
                slot = self.hot_slot_of(aid)
                if slot is not None:
                    self.is_pending[slot] = False
                self.db.execute(
                    "UPDATE commitments SET status='expired', settled_tick=? WHERE action_id=?",
                    (int(current_tick), aid),
                )
                expired.append(dict(action_id=aid, slot=slot, unfulfilled_residual=self._anchor_residual(anchors)))
        return expired

    @torch.no_grad()
    def pending_unfulfilled_residual(self, current_tick: int) -> torch.Tensor:
        """Blank-tick (`IDLE`) expectation discrepancy from waiting pending commitments."""
        active = torch.nonzero(self.occupied & self.is_pending, as_tuple=False).flatten()
        elapsed = (int(current_tick) - self.birth_tick[active]).clamp_min(1).float()
        span = (self.expiry_tick[active] - self.birth_tick[active]).clamp_min(1).float()
        urgency = (elapsed / span).clamp(0.0, 1.5).unsqueeze(-1)
        diff = self.successor[active] - self.source[active]
        total = (urgency * diff).sum(dim=0)
        count = active.numel()
        for birth, expiry, anchors in self.db.execute(
            "SELECT emit_tick, expiry_tick, anchors_blob FROM commitments WHERE status='pending' AND hot_slot < 0"
        ):
            urgency = min(1.5, max(1, int(current_tick) - birth) / max(1, expiry - birth))
            total += urgency * self._anchor_residual(anchors)
            count += 1
        return total / max(1, count)

    def is_action_settled(self, action_id: str) -> bool:
        """Check SQLite authoritative status to guarantee idempotent once-only settlement across reloads."""
        return self.commitment_status(action_id) == "settled"

    def commitment_status(self, action_id: str) -> str | None:
        row = self.db.execute("SELECT status FROM commitments WHERE action_id=?", (action_id,)).fetchone()
        return row[0] if row else None

    def _retained_action_context(self, context: bytes) -> bytes:
        # A byte cap can land inside the first UTF-8 character of the retained tail.
        return context[-self.max_context_bytes :].decode("utf-8", errors="ignore").encode("utf-8")

    def settled_partner(self, context: bytes, port: str, utterance: bytes):
        """Latest observed single-condition change within the retained context."""
        row = self.db.execute("""
            SELECT action_id, port, utterance_bytes, receipt_spans_json, hot_slot FROM commitments
            WHERE status='settled' AND context_bytes=? AND
            ((port=? AND utterance_bytes<>?) OR (port<>? AND utterance_bytes=?))
            ORDER BY settled_tick DESC, action_id LIMIT 1
        """, (context, port, utterance, port, utterance)).fetchone()
        if row is None:
            return None
        aid, p, u, spans, slot = row
        payload = "\n".join(json.loads(spans)).encode("utf-8")
        return (aid, p, bytes(u), payload, slot) if payload else None

    def issued_action(self, action_id: str) -> tuple[MembraneAct, str]:
        """Read the durable action without mounting or advancing a commitment."""
        row = self.db.execute(
            "SELECT port, utterance_bytes, context_bytes, emit_tick, expiry_tick, status "
            "FROM commitments WHERE action_id=?",
            (action_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown commitment action_id {action_id!r}")
        port, utterance, context, tick, expiry, status = row
        return MembraneAct(action_id, port, utterance, self._retained_action_context(context), tick, expiry), status

    def verify_dispatched_action(self, dispatch: MembraneAct) -> str:
        """A receipt is evidence about the issued action only if its dispatch matches."""
        issued, status = self.issued_action(dispatch.action_id)
        if (
            dispatch.port != issued.port
            or dispatch.utterance != issued.utterance
            or dispatch.tick != issued.tick
            or dispatch.expiry_tick != issued.expiry_tick
            or self._retained_action_context(dispatch.context) != issued.context
        ):
            raise PermissionError(f"dispatch differs from issued action {issued.action_id!r}")
        return status

    def sample_protected_continuations(
        self,
        max_count: int,
        *,
        exclude_action_id: str | None = None,
    ) -> list[tuple[bytes, bytes, bytes, str]]:
        """Retrieve settled `(context_bytes, utterance_bytes, receipt_bytes, port)` tuples (G2 joint conditioning)."""
        if max_count <= 0:
            return []
        rows = self.db.execute(
            """
            SELECT action_id, port, context_bytes, utterance_bytes, receipt_spans_json
            FROM commitments
            WHERE status='settled' AND receipt_spans_json IS NOT NULL
            ORDER BY settled_tick DESC
            LIMIT ?
            """,
            (int(max_count) + 2,),
        ).fetchall()
        out: list[tuple[bytes, bytes, bytes, str]] = []
        for aid, port, ctx_b, utt_b, spans_j in rows:
            if exclude_action_id is not None and aid == exclude_action_id:
                continue
            spans = json.loads(spans_j)
            rec_b = "\n".join(spans).encode("utf-8")
            if (ctx_b or utt_b) and rec_b:
                out.append((bytes(ctx_b or b""), bytes(utt_b or b""), rec_b, str(port)))
            if len(out) >= max_count:
                break
        return out

    def sample_historical_validation_anchors(
        self,
        max_count: int = 2,
        *,
        exclude_action_ids: Iterable[str] = (),
    ) -> list[dict]:
        """Sample settled historical experiences excluded from the current update for weak check g_{i->j} (§5.2.1)."""
        if max_count <= 0:
            return []
        excl = set(exclude_action_ids)
        rows = self.db.execute(
            """
            SELECT action_id, port, context_bytes, utterance_bytes, receipt_spans_json, hot_slot
            FROM commitments
            WHERE status='settled' AND receipt_spans_json IS NOT NULL
            ORDER BY settled_tick DESC
            LIMIT ?
            """,
            (int(max_count) + len(excl) + 6,),
        ).fetchall()
        out: list[dict] = []
        for aid, port, ctx_b, utt_b, spans_j, hslot in rows:
            if aid in excl:
                continue
            spans = json.loads(spans_j)
            rec_b = "\n".join(spans).encode("utf-8")
            if (ctx_b or utt_b) and rec_b:
                out.append(
                    dict(
                        action_id=str(aid),
                        port=str(port),
                        context_bytes=bytes(ctx_b or b""),
                        utterance_bytes=bytes(utt_b or b""),
                        receipt_bytes=rec_b,
                        hot_slot=int(hslot),
                    )
                )
            if len(out) >= max_count:
                break
        return out

    @torch.no_grad()
    def advance_decision_round_opportunity(
        self,
        decision_round: int,
        *,
        mounted_slots: set[int],
        measured_slot_records: dict[int, dict],
        exclude_action_ids: Iterable[str] = (),
        tick: int | None = None,
    ) -> dict:
        """§5.6 A: Advance H_eval by at most 1 per subsequent real decision round (origin round excluded).

        Enforces strict tri-state distinction:
        - Not directly read -> `g_read = 0.0` (`status='not_read'`), `g_persistent = unobserved`;
        - Directly read without paired measurement -> `g_read = None` (`status='unobserved'`);
        - Directly read with paired measurement -> `g_read = signed_float` (`status='measured'`);
        - Reaching `H_eval` with any `unobserved` read step or hitting 48-round protection limit
          with incomplete horizon -> `utility_status='censored'` (NEVER fills 0!).
        - Reaching `H_eval` with complete read-only observations -> `utility_status='terminated_read_proxy'`
          (NEVER masquerades as full total action utility!).
        """
        excl = set(exclude_action_ids)
        rows = self.db.execute(
            """
            SELECT action_id, hot_slot, origin_round, protected_until_round, eval_horizon,
                   eval_opportunities, last_eval_round, utility_status, read_obs_json, total_obs_json
            FROM commitments
            WHERE status='settled'
              AND utility_status='pending_utility'
              AND origin_round < ?
              AND last_eval_round < ?
            ORDER BY origin_round ASC
            """,
            (int(decision_round), int(decision_round)),
        ).fetchall()
        newly_terminated_read_proxy: list[str] = []
        newly_censored: list[str] = []
        advanced_actions: list[str] = []
        with self.db:
            for (
                aid,
                hslot,
                orig_r,
                prot_r,
                horizon,
                opps,
                _last_r,
                u_stat,
                read_j,
                tot_j,
            ) in rows:
                if aid in excl:
                    continue
                read_obs = json.loads(read_j or "[]")
                tot_obs = json.loads(tot_j or "[]")
                next_opps = int(opps) + 1
                slot = int(hslot)
                if slot in measured_slot_records:
                    rec = measured_slot_records[slot]
                    read_entry = dict(
                        round=int(decision_round),
                        status="measured",
                        g_read=float(rec["transfer_gain"]),
                        dp_tv=float(rec.get("struct_shift", 0.0)),
                        dir_shift=rec.get("directional_shift"),
                    )
                elif slot in mounted_slots:
                    # Mounted/read without paired counterfactual -> explicitly `unobserved` (NEVER 0!)
                    read_entry = dict(
                        round=int(decision_round),
                        status="unobserved",
                        g_read=None,
                        dp_tv=None,
                        dir_shift=None,
                    )
                else:
                    # Confirmed not directly read on this round -> `not_read` (`g_read = 0.0`), persistent remains `unobserved`!
                    read_entry = dict(
                        round=int(decision_round),
                        status="not_read",
                        g_read=0.0,
                        dp_tv=0.0,
                        dir_shift=None,
                    )
                read_obs.append(read_entry)
                tot_obs.append(
                    dict(
                        round=int(decision_round),
                        status="unobserved",
                        t_total=None,
                        g_persistent=None,
                        g_read=read_entry["g_read"],
                    )
                )

                new_status = u_stat
                new_scope = "read_proxy" if any(x["status"] == "measured" for x in read_obs) else "unobserved"
                if next_opps >= int(horizon):
                    if any(x["status"] == "unobserved" for x in read_obs):
                        new_status = "censored"
                        newly_censored.append(str(aid))
                    else:
                        new_status = "terminated_read_proxy"
                        new_scope = "read_proxy"
                        newly_terminated_read_proxy.append(str(aid))
                    if 0 <= slot < self.capacity:
                        self.is_utility_pending[slot] = False
                elif int(decision_round) >= int(prot_r):
                    new_status = "censored"
                    newly_censored.append(str(aid))
                    if 0 <= slot < self.capacity:
                        self.is_utility_pending[slot] = False

                self.db.execute(
                    """
                    UPDATE commitments
                    SET eval_opportunities=?, last_eval_round=?, utility_status=?, credit_scope=?,
                        read_obs_json=?, total_obs_json=?
                    WHERE action_id=?
                    """,
                    (
                        next_opps,
                        int(decision_round),
                        new_status,
                        new_scope,
                        json.dumps(read_obs, ensure_ascii=False),
                        json.dumps(tot_obs, ensure_ascii=False),
                        aid,
                    ),
                )
                advanced_actions.append(str(aid))
        return dict(
            decision_round=int(decision_round),
            advanced_count=len(advanced_actions),
            newly_terminated_read_proxy=newly_terminated_read_proxy,
            newly_censored=newly_censored,
        )

    @torch.no_grad()
    def record_full_shadow_audit(
        self,
        action_id: str,
        step_records: list[dict],
        *,
        eval_horizon: int = 12,
    ) -> dict:
        """§5.6 B: Record exact 3-state shadow decomposition T_total = g_persistent + g_read."""
        complete = len(step_records) >= int(eval_horizon) and all(
            r.get("status") == "measured" and r.get("t_total") is not None for r in step_records[:eval_horizon]
        )
        new_status = "terminated_total" if complete else "censored"
        new_scope = "total_shadow" if complete else "partial_shadow"
        t_sum = sum(float(r["t_total"]) for r in step_records if r.get("t_total") is not None)
        slot = self._action_to_slot.get(action_id, -1)
        if 0 <= slot < self.capacity:
            self.is_utility_pending[slot] = False
        with self.db:
            self.db.execute(
                """
                UPDATE commitments
                SET utility_status=?, credit_scope=?, shadow_audited=1,
                    total_obs_json=?
                WHERE action_id=?
                """,
                (new_status, new_scope, json.dumps(step_records, ensure_ascii=False), action_id),
            )
        return dict(
            action_id=action_id,
            utility_status=new_status,
            credit_scope=new_scope,
            steps=len(step_records),
            cumulative_t_total=t_sum,
        )

    def record_weak_native_proxy(self, action_id: str, mean_delta: float, count: int) -> None:
        """§5.6 B (Scheme A): Store weak native proxy strictly separately from cumulative return."""
        with self.db:
            self.db.execute(
                "UPDATE commitments SET weak_native_proxy_mean=?, weak_native_proxy_count=? WHERE action_id=?",
                (float(mean_delta), int(count), action_id),
            )

    def sample_verified_distillation_candidates(
        self,
        *,
        min_verified: int = 2,
        max_count: int = 2,
    ) -> list[dict]:
        """Return settled commitments backed by >= min_verified independent positive future successors (§5.2.3)."""
        if max_count <= 0:
            return []
        rows = self.db.execute(
            """
            SELECT action_id, port, context_bytes, utterance_bytes, receipt_spans_json,
                   independent_verified_count, future_transfer_sum, future_transfer_count
            FROM commitments
            WHERE status='settled'
              AND receipt_spans_json IS NOT NULL
              AND distilled_native = 0
              AND independent_verified_count >= ?
              AND future_transfer_sum > 0.0
            ORDER BY future_transfer_sum DESC, settled_tick ASC
            LIMIT ?
            """,
            (int(min_verified), int(max_count)),
        ).fetchall()
        out = []
        for aid, port, ctx_b, utt_b, spans_j, v_cnt, f_sum, f_cnt in rows:
            spans = json.loads(spans_j)
            rec_b = "\n".join(spans).encode("utf-8")
            if (ctx_b or utt_b) and rec_b:
                out.append(
                    dict(
                        action_id=str(aid),
                        port=str(port),
                        context_bytes=bytes(ctx_b or b""),
                        utterance_bytes=bytes(utt_b or b""),
                        receipt_bytes=rec_b,
                        independent_verified_count=int(v_cnt),
                        future_transfer_mean=float(f_sum) / max(1, int(f_cnt)),
                    )
                )
        return out

    def mark_distilled(self, action_id: str) -> None:
        with self.db:
            self.db.execute("UPDATE commitments SET distilled_native=1 WHERE action_id=?", (action_id,))

    def mark_utility_calibrated(self, action_id: str, *, new_status: str | None = None) -> None:
        with self.db:
            if new_status is not None:
                self.db.execute(
                    """
                    UPDATE commitments
                    SET utility_status=?, calibrations_done = calibrations_done + 1
                    WHERE action_id=?
                    """,
                    (str(new_status), action_id),
                )
            else:
                self.db.execute(
                    "UPDATE commitments SET calibrations_done = calibrations_done + 1 WHERE action_id=?",
                    (action_id,),
                )

    def pending_utility_fraction(self) -> float:
        """Fraction of settled commitments currently in V2/V8 unresolved utility state."""
        total = self.db.execute("SELECT COUNT(*) FROM commitments WHERE status='settled'").fetchone()[0]
        if total == 0:
            return 1.0
        pend = self.db.execute(
            "SELECT COUNT(*) FROM commitments WHERE status='settled' AND utility_status='pending_utility'"
        ).fetchone()[0]
        return float(pend) / float(total)

    def record_dsh_commit(
        self,
        *,
        step_id: str,
        action_id: str,
        port: str,
        checkpoint_ref: dict | str | None,
        receipt_text: str,
        tick: int,
    ) -> None:
        """Persist committed DshMother turn idempotently prior to body settlement (§5.3)."""
        ref_json = json.dumps(checkpoint_ref, ensure_ascii=False) if checkpoint_ref is not None else None
        with self.db:
            self.db.execute(
                """
                INSERT OR IGNORE INTO dsh_commits
                (step_id, action_id, port, checkpoint_ref_json, receipt_text, committed_tick, settled)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (str(step_id), str(action_id), str(port), ref_json, str(receipt_text), int(tick)),
            )

    def mark_dsh_commit_settled(self, step_id: str) -> None:
        with self.db:
            self.db.execute("UPDATE dsh_commits SET settled=1 WHERE step_id=?", (str(step_id),))

    def unsettled_dsh_commits(self) -> list[dict]:
        rows = self.db.execute(
            """
            SELECT step_id, action_id, port, checkpoint_ref_json, receipt_text, committed_tick
            FROM dsh_commits WHERE settled=0 ORDER BY committed_tick ASC
            """
        ).fetchall()
        return [
            dict(
                step_id=str(r[0]),
                action_id=str(r[1]),
                port=str(r[2]),
                checkpoint_ref=json.loads(r[3]) if r[3] else None,
                receipt_text=str(r[4]),
                committed_tick=int(r[5]),
            )
            for r in rows
        ]

    @torch.no_grad()
    def record_transfer_evidence(
        self,
        slot: int,
        transfer_gain: float,
        *,
        struct_shift: float = 0.0,
        is_independent_future: bool = True,
        tick: int | None = None,
    ) -> dict:
        """Record calibrated signed cross-situation transfer T_{ij} without any hardcoded floor (G1/G6)."""
        if not (0 <= int(slot) < self.capacity) or not bool(self.occupied[int(slot)].item()):
            return dict(updated=False, action_id=None, slot=int(slot))
        slot = int(slot)
        t_val = float(max(-2.5, min(2.5, float(transfer_gain))))
        s_val = float(max(0.0, float(struct_shift)))
        aid = self._slot_to_action.get(slot)
        if tick is not None:
            self.last_touch[slot] = int(tick)

        if is_independent_future:
            cnt = int(self.read_credit_count[slot].item())
            lr = max(self.read_credit_lr, 1.0 / float(cnt + 2.0))
            self.read_credit_mean[slot] = (1.0 - lr) * self.read_credit_mean[slot] + lr * t_val
            self.read_credit_count[slot].add_(1)
            # §5.6 A: Recording a single read transfer does NOT prematurely terminate utility_status!
            # `utility_status` transitions ONLY via `advance_decision_round_opportunity` (H_eval) or `record_full_shadow_audit`.
            if aid is not None:
                with self.db:
                    row = self.db.execute(
                        """
                        SELECT future_transfer_sum, future_transfer_count,
                               independent_verified_count, struct_shift_mean
                        FROM commitments WHERE action_id=?
                        """,
                        (aid,),
                    ).fetchone()
                    if row is not None:
                        f_sum = float(row[0]) + t_val
                        f_cnt = int(row[1]) + 1
                        v_cnt = int(row[2]) + (1 if t_val > 1e-4 else 0)
                        s_mean = (float(row[3]) * int(row[1]) + s_val) / float(f_cnt)
                        self.db.execute(
                            """
                            UPDATE commitments
                            SET future_transfer_sum=?, future_transfer_count=?,
                                independent_verified_count=?, struct_shift_mean=?
                            WHERE action_id=?
                            """,
                            (f_sum, f_cnt, v_cnt, s_mean, aid),
                        )
        else:
            # Low-weight early historical check: stored separately, never clears V2/V8 pending_utility!
            if aid is not None:
                with self.db:
                    row = self.db.execute(
                        "SELECT weak_transfer_mean, weak_transfer_count FROM commitments WHERE action_id=?",
                        (aid,),
                    ).fetchone()
                    if row is not None:
                        w_cnt = int(row[1])
                        w_prev = 0.0 if row[0] is None else float(row[0])
                        w_new = (w_prev * w_cnt + t_val) / float(w_cnt + 1)
                        self.db.execute(
                            "UPDATE commitments SET weak_transfer_mean=?, weak_transfer_count=? WHERE action_id=?",
                            (w_new, w_cnt + 1, aid),
                        )
        return dict(
            updated=True,
            action_id=aid,
            slot=slot,
            transfer_gain=t_val,
            struct_shift=s_val,
            read_credit_mean=float(self.read_credit_mean[slot].item()),
            is_independent_future=is_independent_future,
        )

    @torch.no_grad()
    def recover_commitment(self, action_id: str, *, tick: int) -> dict:
        """Recover archived commitment anchor (even across 1M+ bytes from cold SQLite) into hot pool."""
        row = self.db.execute(
            """
            SELECT port, status, utility_status, credit_scope, origin_round, protected_until_round,
                   eval_horizon, eval_opportunities, emit_tick, expiry_tick, protected_until_tick,
                   hot_slot, version, path_kind, cost_spent,
                   context_bytes, utterance_bytes, modal_pred_json, anchors_blob,
                   prefix_meta_json, read_obs_json, total_obs_json,
                   weak_transfer_mean, weak_native_proxy_mean,
                   future_transfer_sum, future_transfer_count, independent_verified_count, shadow_audited,
                   read_credit_mean, read_credit_count
            FROM commitments WHERE action_id=?
            """,
            (action_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown commitment action_id {action_id!r}")
        (
            port,
            status,
            util_status,
            credit_scope,
            orig_r,
            prot_r,
            eval_h,
            eval_opps,
            emit_t,
            exp_t,
            prot_until,
            hot_slot,
            ver,
            path_kind,
            cost_spent,
            ctx_b,
            utt_b,
            modal_j,
            blob,
            prefix_j,
            read_obs_j,
            total_obs_j,
            weak_m,
            weak_nat_m,
            f_sum,
            f_cnt,
            v_cnt,
            sh_aud,
            saved_credit,
            saved_reads,
        ) = row
        anchors_np = np.frombuffer(blob, dtype=np.float32).reshape(4, self.width).copy()
        anchors_t = torch.from_numpy(anchors_np).to(device=self.source.device, dtype=self.source.dtype)

        slot = self._action_to_slot.get(action_id, int(hot_slot))
        if (
            slot < 0
            or slot >= self.capacity
            or not bool(self.occupied[slot].item())
            or self._slot_to_action.get(slot) != action_id
        ):
            slot = self._allocate_slot(tick, for_commitment=True)
            self.source[slot].copy_(anchors_t[0])
            self.action[slot].copy_(anchors_t[1])
            self.successor[slot].copy_(anchors_t[2])
            self.long_successor[slot].copy_(anchors_t[3])
            self.occupied[slot] = True
            self.is_pending[slot] = status == "pending"
            self.is_causal_settled[slot] = status == "settled"
            self.is_utility_pending[slot] = util_status == "pending_utility"
            self.birth_tick[slot] = int(emit_t)
            self.last_touch[slot] = int(tick)
            self.expiry_tick[slot] = int(exp_t)
            self.protected_until[slot] = int(prot_until)
            self.read_credit_mean[slot] = float(saved_credit)
            self.read_credit_count[slot] = int(saved_reads)
            self.read_credit_version[slot].add_(1)
            self._action_to_slot[action_id] = slot
            self._slot_to_action[slot] = action_id
            with self.db:
                self.db.execute("UPDATE commitments SET hot_slot=? WHERE action_id=?", (slot, action_id))
        else:
            self.last_touch[slot] = int(tick)

        return dict(
            action_id=action_id,
            port=port,
            status=status,
            utility_status=util_status,
            credit_scope=str(credit_scope),
            origin_round=int(orig_r),
            protected_until_round=int(prot_r),
            eval_horizon=int(eval_h),
            eval_opportunities=int(eval_opps),
            emit_tick=int(emit_t),
            expiry_tick=int(exp_t),
            protected_until_tick=int(prot_until),
            slot=int(slot),
            version=int(ver),
            path_kind=str(path_kind),
            cost_spent=float(cost_spent),
            context_bytes=bytes(ctx_b),
            utterance_bytes=bytes(utt_b),
            modal_pred_probs=torch.tensor(json.loads(modal_j), device=self.source.device, dtype=self.source.dtype),
            prefix_meta=json.loads(prefix_j) if prefix_j else None,
            read_obs=json.loads(read_obs_j or "[]"),
            total_obs=json.loads(total_obs_j or "[]"),
            weak_transfer_mean=None if weak_m is None else float(weak_m),
            weak_native_proxy_mean=None if weak_nat_m is None else float(weak_nat_m),
            future_transfer_sum=float(f_sum),
            future_transfer_count=int(f_cnt),
            independent_verified_count=int(v_cnt),
            shadow_audited=bool(sh_aud),
            projected_future_feat=self.successor[slot].detach().clone(),
            source_feat=self.source[slot].detach().clone(),
            action_feat=self.action[slot].detach().clone(),
        )

    @torch.no_grad()
    def complete_commitment_settlement(
        self,
        action_id: str,
        realized_feat: torch.Tensor,
        spans: tuple[bytes, ...],
        *,
        tick: int,
        exog_residual: torch.Tensor | None = None,
        weak_transfer_mean: float | None = None,
        weak_transfer_count: int = 0,
    ) -> int:
        """Finalize receipt digestion: store realized E_i, keep utility in V2/V8 pending_utility (G1/G6).

        Preserves immutable historical identity (x_i, a_i, p_hat_i, version_i) within protection window
        and strictly forbids assigning any hardcoded credit floor (no 0.55 clamp, no surprise reward).
        """
        slot = self._action_to_slot[action_id]
        rf = realized_feat.detach().reshape(-1)
        self.long_successor[slot].copy_(rf)
        self.is_pending[slot] = False
        self.is_causal_settled[slot] = True
        self.is_utility_pending[slot] = True
        self.last_touch[slot] = int(tick)
        # Do NOT overwrite historical `version`, `modal_pred_json`, or assign hardcoded `read_credit_mean`!
        self.record_history_feature(rf)

        anchors_np = (
            torch.stack(
                (self.source[slot], self.action[slot], self.successor[slot], self.long_successor[slot]),
                dim=0,
            )
            .detach()
            .cpu()
            .float()
            .numpy()
        )
        exog_blob = (
            sqlite3.Binary(exog_residual.detach().cpu().float().reshape(-1).numpy().tobytes())
            if exog_residual is not None
            else None
        )
        spans_json = json.dumps([s.decode("utf-8") for s in spans], ensure_ascii=False)
        with self.db:
            self.db.execute(
                """
                UPDATE commitments
                SET status='settled', utility_status='pending_utility', settled_tick=?, hot_slot=?,
                    anchors_blob=?, receipt_spans_json=?, exog_residual_blob=?,
                    weak_transfer_mean=?, weak_transfer_count=?
                WHERE action_id=?
                """,
                (
                    int(tick),
                    int(slot),
                    sqlite3.Binary(anchors_np.tobytes()),
                    spans_json,
                    exog_blob,
                    None if weak_transfer_mean is None else float(weak_transfer_mean),
                    int(weak_transfer_count),
                    action_id,
                ),
            )
        return slot

    def load_exogenous_residual(self, action_id: str) -> torch.Tensor | None:
        """Retrieve stored V1C Level-3 exogenous residual `eps_t = z_realized - z_expected`."""
        row = self.db.execute(
            "SELECT exog_residual_blob FROM commitments WHERE action_id=?",
            (action_id,),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        arr = np.frombuffer(row[0], dtype=np.float32).copy()
        return torch.from_numpy(arr).to(device=self.source.device, dtype=self.source.dtype)

    def oldest_cold_consolidation_candidates(self, max_count: int = 2) -> list[dict]:
        """Select oldest settled commitments due for pre-eviction slow-weight consolidation (Eq. 5 / Gap D)."""
        total_rows = self.db.execute("SELECT COUNT(*) FROM commitments WHERE status='settled'").fetchone()[0]
        if total_rows <= max(4, int(self.max_cold_records * 0.85)):
            return []
        rows = self.db.execute(
            """
            SELECT action_id, port, context_bytes, utterance_bytes, receipt_spans_json
            FROM commitments
            WHERE status='settled' AND receipt_spans_json IS NOT NULL
            ORDER BY emit_tick ASC
            LIMIT ?
            """,
            (int(max_count),),
        ).fetchall()
        out = []
        for aid, port, ctx_b, utt_b, spans_j in rows:
            spans = json.loads(spans_j)
            rec_b = "\n".join(spans).encode("utf-8")
            if (ctx_b or utt_b) and rec_b:
                out.append(
                    dict(
                        action_id=aid,
                        port=str(port),
                        context_bytes=bytes(ctx_b or b""),
                        utterance_bytes=bytes(utt_b or b""),
                        receipt_bytes=rec_b,
                    )
                )
        return out

    def begin_read_credit(self) -> None:
        self._read_participation = []
        self._read_credit_active = True
        self._read_credit_entries = 0

    @torch.no_grad()
    def settle_read_credit(self) -> dict:
        """Settle PastPresentField read participation derivatives into archive slot utility."""
        entries = self._read_participation
        self._read_participation = []
        self._read_credit_active = False
        applied = 0
        total_signal = 0.0
        for part in entries:
            grad = part.bias.grad
            if grad is None:
                continue
            # Negative gradient `-dL/dbias > 0` means increasing this slot's recall lowered loss!
            helpful = (-grad.detach()).clamp(-2.0, 2.0)
            for idx in range(len(part.slots)):
                if not bool(part.valid[idx].item()):
                    continue
                slot = int(part.slots[idx].item())
                ver = int(part.versions[idx].item())
                if 0 <= slot < self.capacity and bool(self.occupied[slot].item()):
                    if int(self.read_credit_version[slot].item()) == ver:
                        sig = float(helpful[idx].item())
                        cnt = int(self.read_credit_count[slot].item())
                        lr = max(self.read_credit_lr, 1.0 / (cnt + 2.0))
                        self.read_credit_mean[slot] = (1.0 - lr) * self.read_credit_mean[slot] + lr * sig
                        self.read_credit_count[slot].add_(1)
                        applied += 1
                        total_signal += sig
        return dict(applied_slots=applied, mean_read_credit_signal=total_signal / max(1, applied))

    @torch.no_grad()
    def mount_workset(
        self,
        field,
        recurrent: torch.Tensor,
        physical_state_size: int,
        encoder: nn.Module,
        query_feat: torch.Tensor | None,
        *,
        forced_slot: int | None = None,
        exclude_pending: bool = False,
        exclude_slot: int | None = None,
        owner=None,
    ) -> tuple[torch.Tensor, dict]:
        """Mount constant-K historical/commitment anchors into `PastPresentField` (`M_{l,t}`).

        G6: Strictly zero hardcoded settled/pending bonuses. Selection and preference bias
        are driven solely by learned addressing score `s_theta(e_i, x_j)` (shared `encoder`
        + `field.key` geometry) and calibrated signed transfer credit `read_credit_mean`.
        """
        k_slots = int(field.slots)
        elig = self.occupied.clone()
        if exclude_pending:
            elig = elig & (~self.is_pending)
        for slot in exclude_slot if isinstance(exclude_slot, tuple) else (exclude_slot,):
            if slot is not None and 0 <= slot < self.capacity:
                elig[slot] = False
        occ_indices = torch.nonzero(elig, as_tuple=False).flatten()
        device = self.source.device

        if occ_indices.numel() == 0:
            field.valid.zero_()
            field.preference.zero_()
            work_zero = torch.zeros_like(recurrent[..., physical_state_size:])
            return torch.cat((recurrent[..., :physical_state_size], work_zero), dim=-1), dict(
                valid=0,
                retained=0,
                forced_mounted=False,
                top_similarity=0.0,
                mounted_slots=[],
                mounted_action_ids=[],
                mounted_scores=[],
            )

        if query_feat is None:
            q_enc = torch.zeros((1, encoder.out_features), device=device, dtype=self.source.dtype)
        else:
            q_enc = encoder(query_feat.reshape(1, self.width))
        keys_enc = encoder(self.source[occ_indices])
        q_key = F.normalize(field.key(q_enc), dim=-1)
        k_key = F.normalize(field.key(keys_enc), dim=-1)
        sim = (q_key @ k_key.T).squeeze(0)
        pref = self.read_credit_mean[occ_indices].tanh()
        if owner is not None and hasattr(owner, "causal_head") and hasattr(owner.causal_head, "addressing_score"):
            scores = owner.causal_head.addressing_score(sim, pref)
        else:
            scores = sim + pref

        order = torch.argsort(scores, descending=True, stable=True)
        chosen_occ = occ_indices[order[:k_slots]]
        chosen_sim = sim[order[:k_slots]]
        chosen_scores = scores[order[:k_slots]]

        forced_mounted = False
        if (
            forced_slot is not None
            and 0 <= forced_slot < self.capacity
            and bool(self.occupied[forced_slot].item())
        ):
            forced_t = torch.tensor([forced_slot], device=device, dtype=chosen_occ.dtype)
            f_key = F.normalize(field.key(encoder(self.source[forced_slot : forced_slot + 1])), dim=-1)
            f_sim = (q_key @ f_key.T).reshape(1)
            f_pref = self.read_credit_mean[forced_slot : forced_slot + 1].tanh()
            f_score = (
                owner.causal_head.addressing_score(f_sim, f_pref)
                if (owner is not None and hasattr(owner, "causal_head") and hasattr(owner.causal_head, "addressing_score"))
                else (f_sim + f_pref)
            )
            keep_mask = chosen_occ != forced_slot
            rest = chosen_occ[keep_mask][: max(0, k_slots - 1)]
            rest_sim = chosen_sim[keep_mask][: max(0, k_slots - 1)]
            rest_scores = chosen_scores[keep_mask][: max(0, k_slots - 1)]
            chosen_occ = torch.cat((forced_t, rest), dim=0)
            chosen_sim = torch.cat((f_sim, rest_sim), dim=0)
            chosen_scores = torch.cat((f_score, rest_scores), dim=0)
            forced_mounted = True

        n = int(chosen_occ.numel())
        pad = max(0, k_slots - n)
        slots = torch.cat((chosen_occ, chosen_occ.new_zeros(pad)), dim=0)
        valid = torch.zeros(k_slots, device=device, dtype=torch.bool)
        valid[:n] = True
        versions = self.read_credit_version[slots]

        same = (
            (slots[:, None] == field.slots_id[None])
            & (versions[:, None] == field.versions[None])
            & field.valid[None]
            & valid[:, None]
        )
        index = same.to(torch.int64).argmax(-1)
        retained = same.any(-1)

        field.slots_id.copy_(slots)
        field.versions.copy_(versions)
        field.valid.copy_(valid)
        field.anchors.zero_()
        if n > 0:
            field.anchors[0, :n].copy_(self.source[chosen_occ])
            field.anchors[1, :n].copy_(self.action[chosen_occ])
            field.anchors[2, :n].copy_(self.successor[chosen_occ])
            field.anchors[3, :n].copy_(self.long_successor[chosen_occ])
        field.preference.zero_()
        if n > 0:
            field.preference[:n].copy_(chosen_scores)
        field._decode_projection_cache = None

        layers, batch, _ = recurrent.shape
        old_work = recurrent[..., physical_state_size:].reshape(layers, batch, k_slots, field.rank)
        carried_work = old_work[:, :, index]
        if owner is not None and n > 0:
            _, proj_values = field.project(owner)  # [k_slots, rank]
            init_work = (proj_values * valid[:, None]).unsqueeze(0).unsqueeze(0).expand_as(carried_work)
            new_work = torch.where(retained[None, None, :, None], carried_work, init_work)
        else:
            new_work = carried_work * retained[None, None, :, None]
        next_recurrent = torch.cat((recurrent[..., :physical_state_size], new_work.flatten(2)), dim=-1)

        mounted_list = slots[:n].detach().cpu().tolist()
        return next_recurrent, dict(
            valid=n,
            retained=int(retained.sum().item()),
            forced_mounted=forced_mounted,
            top_similarity=float(chosen_sim[0].item()) if n > 0 else 0.0,
            mounted_slots=mounted_list,
            mounted_action_ids=[self._slot_to_action.get(int(s)) for s in mounted_list],
            mounted_scores=[float(x) for x in chosen_scores[:n].detach().cpu().tolist()],
        )

    @torch.no_grad()
    def sample_protected_anchors(
        self,
        max_count: int,
        *,
        exclude_slot: int | None = None,
        query_feat: torch.Tensor | None = None,
        encoder: nn.Module | None = None,
    ) -> torch.Tensor:
        """Sample settled historical & neighbor causal anchors `[M, 2, width]` for VJP protection.

        When `query_feat` and `encoder` are provided, combines the closest neighbor settled
        anchors in key-space (which are genuinely susceptible to shared-cue interference!)
        with top global high-credit anchors.
        """
        eligible_mask = self.occupied & (~self.is_pending)
        if exclude_slot is not None and 0 <= exclude_slot < self.capacity:
            eligible_mask = eligible_mask.clone()
            eligible_mask[exclude_slot] = False
        idx = torch.nonzero(eligible_mask, as_tuple=False).flatten()
        if idx.numel() == 0 or max_count <= 0:
            return torch.zeros((0, 2, self.width), device=self.source.device, dtype=self.source.dtype)

        credit_scores = (
            self.read_credit_mean[idx].tanh()
            + 0.05 * self.read_credit_count[idx].float().log1p()
        )
        if query_feat is not None and encoder is not None:
            q_lat = F.normalize(encoder(query_feat.reshape(1, self.width)), dim=-1)
            k_lat = F.normalize(encoder(self.source[idx]), dim=-1)
            sim = (q_lat @ k_lat.T).squeeze(0)
            half = max(1, max_count // 2)
            near_pos = torch.argsort(sim, descending=True, stable=True)[:half]
            near_idx = idx[near_pos]
            glob_pos = torch.argsort(credit_scores, descending=True, stable=True)
            glob_idx = idx[glob_pos]
            rest_idx = glob_idx[~torch.isin(glob_idx, near_idx)][: max(0, max_count - int(near_idx.numel()))]
            top = torch.cat((near_idx, rest_idx), dim=0)
        else:
            top = idx[torch.argsort(credit_scores, descending=True, stable=True)[:max_count]]
        return torch.stack((self.source[top], self.long_successor[top]), dim=1).detach().clone()
