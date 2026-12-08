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
        """V11 strict non-zero unexplored mass: 1.0 on brand-new ports, shrinking smoothly with real attempts."""
        return 1.0 / float(self.attempts + 1)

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
        self.register_buffer("birth_tick", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("last_touch", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("expiry_tick", torch.zeros(capacity, dtype=torch.long))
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
                emit_tick INTEGER NOT NULL,
                expiry_tick INTEGER NOT NULL,
                settled_tick INTEGER,
                hot_slot INTEGER NOT NULL,
                version INTEGER NOT NULL,
                context_bytes BLOB NOT NULL,
                utterance_bytes BLOB NOT NULL,
                modal_pred_json TEXT NOT NULL,
                anchors_blob BLOB NOT NULL,
                receipt_spans_json TEXT,
                exog_residual_blob BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_commitments_status ON commitments(status, expiry_tick);
            """
        )
        # Backward-compatible schema upgrade if opening an older SQLite database
        cols = {row[1] for row in self.db.execute("PRAGMA table_info(commitments)").fetchall()}
        if "exog_residual_blob" not in cols:
            self.db.execute("ALTER TABLE commitments ADD COLUMN exog_residual_blob BLOB")
            self.db.commit()

    def close(self) -> None:
        if self.db is not None:
            self.db.close()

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
        # Never evict active `pending` commitments!
        evictable = torch.nonzero(~self.is_pending, as_tuple=False).flatten()
        if evictable.numel() == 0:
            if not for_commitment:
                return -1
            # Extreme saturation fallback: expire oldest pending commitment first
            oldest_idx = int(torch.argmin(self.birth_tick).item())
            self._mark_expired_slot(oldest_idx, tick)
            return oldest_idx
        # Rank evictable slots by bounded read-credit utility + recency
        utility = self.read_credit_mean[evictable].tanh()
        age_penalty = (tick - self.last_touch[evictable]).clamp_min(0).float() * 1e-4
        victim_pos = int(torch.argmin(utility - age_penalty).item())
        victim = int(evictable[victim_pos].item())
        old_aid = self._slot_to_action.pop(victim, None)
        if old_aid is not None:
            self._action_to_slot[old_aid] = -1
            self.db.execute("UPDATE commitments SET hot_slot=-1 WHERE action_id=?", (old_aid,))
            self.db.commit()
        return victim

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
        self.birth_tick[slot] = int(tick)
        self.last_touch[slot] = int(tick)
        self.expiry_tick[slot] = 0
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
    ) -> int:
        """Seal outbound `ACT(id, r*)` commitment + sufficient context + projected future anchor."""
        self.clock.fill_(max(int(self.clock.item()), int(act.tick)))
        slot = self._allocate_slot(act.tick, for_commitment=True)
        src = source_feat.detach().reshape(-1)
        af = action_feat.detach().reshape(-1)
        pf = projected_future_feat.detach().reshape(-1)
        self.source[slot].copy_(src)
        self.action[slot].copy_(af)
        # Seal "now's projected future" into both successor anchors until real DO arrives!
        self.successor[slot].copy_(pf)
        self.long_successor[slot].copy_(pf)
        self.occupied[slot] = True
        self.is_pending[slot] = True
        self.is_causal_settled[slot] = False
        self.birth_tick[slot] = int(act.tick)
        self.last_touch[slot] = int(act.tick)
        self.expiry_tick[slot] = int(act.expiry_tick)
        self.read_credit_mean[slot] = 0.25  # initial active commitment priority
        self.read_credit_count[slot] = 0
        self.read_credit_version[slot].add_(1)
        ver = int(self.read_credit_version[slot].item())

        self._action_to_slot[act.action_id] = slot
        self._slot_to_action[slot] = act.action_id

        ctx_trimmed = act.context[-self.max_context_bytes :]
        anchors_np = torch.stack((src, af, pf, pf), dim=0).detach().cpu().float().numpy()
        modal_json = json.dumps(modal_pred_probs.detach().cpu().float().tolist())
        with self.db:
            self.db.execute(
                """
                INSERT OR REPLACE INTO commitments
                (action_id, port, status, emit_tick, expiry_tick, settled_tick, hot_slot, version,
                 context_bytes, utterance_bytes, modal_pred_json, anchors_blob, receipt_spans_json)
                VALUES (?, ?, 'pending', ?, ?, NULL, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    act.action_id,
                    act.port,
                    int(act.tick),
                    int(act.expiry_tick),
                    int(slot),
                    ver,
                    sqlite3.Binary(ctx_trimmed),
                    sqlite3.Binary(act.utterance),
                    modal_json,
                    sqlite3.Binary(anchors_np.tobytes()),
                ),
            )
            # Enforce bounded cold archive table size (never deleting pending rows)
            total_rows = self.db.execute("SELECT COUNT(*) FROM commitments").fetchone()[0]
            if total_rows > self.max_cold_records:
                excess = total_rows - self.max_cold_records
                self.db.execute(
                    """
                    DELETE FROM commitments WHERE action_id IN (
                        SELECT action_id FROM commitments
                        WHERE status != 'pending'
                        ORDER BY emit_tick ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
        return slot

    def _mark_expired_slot(self, slot: int, tick: int) -> dict | None:
        if not bool(self.is_pending[slot].item()):
            return None
        self.is_pending[slot] = False
        aid = self._slot_to_action.get(slot)
        residual = (self.successor[slot] - self.source[slot]).detach().clone()
        if aid is not None:
            with self.db:
                self.db.execute(
                    "UPDATE commitments SET status='expired', settled_tick=? WHERE action_id=?",
                    (int(tick), aid),
                )
        return dict(action_id=aid, slot=slot, unfulfilled_residual=residual)

    @torch.no_grad()
    def expire_overdue(self, current_tick: int) -> list[dict]:
        """Transition overdue pending commitments to explicit `expired` observation facts."""
        overdue_mask = self.occupied & self.is_pending & (self.expiry_tick <= int(current_tick))
        indices = torch.nonzero(overdue_mask, as_tuple=False).flatten().tolist()
        expired = []
        for idx in indices:
            info = self._mark_expired_slot(int(idx), current_tick)
            if info is not None:
                expired.append(info)
        return expired

    @torch.no_grad()
    def pending_unfulfilled_residual(self, current_tick: int) -> torch.Tensor:
        """Blank-tick (`IDLE`) expectation discrepancy from waiting pending commitments."""
        active = torch.nonzero(self.occupied & self.is_pending, as_tuple=False).flatten()
        if active.numel() == 0:
            return torch.zeros(self.width, device=self.source.device, dtype=self.source.dtype)
        elapsed = (int(current_tick) - self.birth_tick[active]).clamp_min(1).float()
        span = (self.expiry_tick[active] - self.birth_tick[active]).clamp_min(1).float()
        urgency = (elapsed / span).clamp(0.0, 1.5).unsqueeze(-1)
        diff = self.successor[active] - self.source[active]
        return (urgency * diff).mean(dim=0)

    def is_action_settled(self, action_id: str) -> bool:
        """Check SQLite authoritative status to guarantee idempotent once-only settlement across reloads."""
        row = self.db.execute("SELECT status FROM commitments WHERE action_id=?", (action_id,)).fetchone()
        return row is not None and row[0] == "settled"

    def sample_protected_continuations(
        self,
        max_count: int,
        *,
        exclude_action_id: str | None = None,
    ) -> list[tuple[bytes, bytes, str]]:
        """Retrieve actual settled `(context_bytes, receipt_bytes, port)` pairs for exact nonlinear VJP protection."""
        if max_count <= 0:
            return []
        rows = self.db.execute(
            """
            SELECT action_id, port, context_bytes, receipt_spans_json
            FROM commitments
            WHERE status='settled' AND receipt_spans_json IS NOT NULL
            ORDER BY settled_tick DESC
            LIMIT ?
            """,
            (int(max_count) + 2,),
        ).fetchall()
        out: list[tuple[bytes, bytes, str]] = []
        for aid, port, ctx_b, spans_j in rows:
            if exclude_action_id is not None and aid == exclude_action_id:
                continue
            spans = json.loads(spans_j)
            rec_b = "\n".join(spans).encode("utf-8")
            if ctx_b and rec_b:
                out.append((bytes(ctx_b), rec_b, str(port)))
            if len(out) >= max_count:
                break
        return out

    @torch.no_grad()
    def recover_commitment(self, action_id: str, *, tick: int) -> dict:
        """Recover archived commitment anchor (even across 1M+ bytes from cold SQLite) into hot pool."""
        row = self.db.execute(
            """
            SELECT port, status, emit_tick, expiry_tick, hot_slot, version,
                   context_bytes, utterance_bytes, modal_pred_json, anchors_blob
            FROM commitments WHERE action_id=?
            """,
            (action_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown commitment action_id {action_id!r}")
        port, status, emit_t, exp_t, hot_slot, ver, ctx_b, utt_b, modal_j, blob = row
        anchors_np = np.frombuffer(blob, dtype=np.float32).reshape(4, self.width).copy()
        anchors_t = torch.from_numpy(anchors_np).to(device=self.source.device, dtype=self.source.dtype)

        slot = self._action_to_slot.get(action_id, int(hot_slot))
        if (
            slot < 0
            or slot >= self.capacity
            or not bool(self.occupied[slot].item())
            or self._slot_to_action.get(slot) != action_id
        ):
            # Swap back from cold SQLite into hot pool for co-evolution settlement!
            slot = self._allocate_slot(tick, for_commitment=True)
            self.source[slot].copy_(anchors_t[0])
            self.action[slot].copy_(anchors_t[1])
            self.successor[slot].copy_(anchors_t[2])
            self.long_successor[slot].copy_(anchors_t[3])
            self.occupied[slot] = True
            self.is_pending[slot] = status == "pending"
            self.birth_tick[slot] = int(emit_t)
            self.last_touch[slot] = int(tick)
            self.expiry_tick[slot] = int(exp_t)
            self.read_credit_version[slot] = int(ver)
            self._action_to_slot[action_id] = slot
            self._slot_to_action[slot] = action_id
        else:
            self.last_touch[slot] = int(tick)

        return dict(
            action_id=action_id,
            port=port,
            status=status,
            emit_tick=int(emit_t),
            expiry_tick=int(exp_t),
            slot=int(slot),
            version=int(self.read_credit_version[slot].item()),
            context_bytes=bytes(ctx_b),
            utterance_bytes=bytes(utt_b),
            modal_pred_probs=torch.tensor(json.loads(modal_j), device=self.source.device, dtype=self.source.dtype),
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
        credit_bonus: float,
        exog_residual: torch.Tensor | None = None,
    ) -> int:
        """Finalize settlement: store realized receipt in `long_successor[slot]` and V1C exogenous residual in SQLite."""
        slot = self._action_to_slot[action_id]
        rf = realized_feat.detach().reshape(-1)
        self.long_successor[slot].copy_(rf)
        self.is_pending[slot] = False
        self.is_causal_settled[slot] = True
        self.last_touch[slot] = int(tick)
        self.read_credit_mean[slot] = max(
            0.55, float(0.75 * self.read_credit_mean[slot].item() + 0.35 * max(0.0, float(credit_bonus)))
        )
        self.read_credit_count[slot].add_(1)
        self.read_credit_version[slot].add_(1)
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
                SET status='settled', settled_tick=?, hot_slot=?, anchors_blob=?, receipt_spans_json=?, exog_residual_blob=?
                WHERE action_id=?
                """,
                (int(tick), int(slot), sqlite3.Binary(anchors_np.tobytes()), spans_json, exog_blob, action_id),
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
            SELECT action_id, port, context_bytes, receipt_spans_json
            FROM commitments
            WHERE status='settled' AND receipt_spans_json IS NOT NULL
            ORDER BY emit_tick ASC
            LIMIT ?
            """,
            (int(max_count),),
        ).fetchall()
        out = []
        for aid, port, ctx_b, spans_j in rows:
            spans = json.loads(spans_j)
            rec_b = "\n".join(spans).encode("utf-8")
            if ctx_b and rec_b:
                out.append(dict(action_id=aid, port=str(port), context_bytes=bytes(ctx_b), receipt_bytes=rec_b))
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

        Transports retained slots in `M_{l,t}` across event boundaries strictly by
        `(slot_id, version)` identity, and initializes newly mounted slots from their
        projected 4-tuple causal anchor values with condition-resonant preference bias.
        """
        k_slots = int(field.slots)
        elig = self.occupied.clone()
        if exclude_pending:
            elig = elig & (~self.is_pending)
        if exclude_slot is not None and 0 <= exclude_slot < self.capacity:
            elig[exclude_slot] = False
        occ_indices = torch.nonzero(elig, as_tuple=False).flatten()
        device = self.source.device

        if occ_indices.numel() == 0:
            field.valid.zero_()
            field.preference.zero_()
            work_zero = torch.zeros_like(recurrent[..., physical_state_size:])
            return torch.cat((recurrent[..., :physical_state_size], work_zero), dim=-1), dict(
                valid=0, retained=0, forced_mounted=False, top_similarity=0.0
            )

        if query_feat is None:
            q_lat = torch.zeros((1, encoder.out_features), device=device, dtype=self.source.dtype)
        else:
            q_lat = F.normalize(encoder(query_feat.reshape(1, self.width)), dim=-1)
        keys_lat = F.normalize(encoder(self.source[occ_indices]), dim=-1)
        sim = (q_lat @ keys_lat.T).squeeze(0)
        pref = self.read_credit_mean[occ_indices].tanh()
        pending_bonus = self.is_pending[occ_indices].float() * 0.20
        settled_causal_bonus = self.is_causal_settled[occ_indices].float() * 0.45
        scores = 1.6 * sim + 0.30 * pref + pending_bonus + settled_causal_bonus

        order = torch.argsort(scores, descending=True, stable=True)
        chosen_occ = occ_indices[order[:k_slots]]
        chosen_sim = sim[order[:k_slots]]

        forced_mounted = False
        if (
            forced_slot is not None
            and 0 <= forced_slot < self.capacity
            and bool(self.occupied[forced_slot].item())
        ):
            forced_t = torch.tensor([forced_slot], device=device, dtype=chosen_occ.dtype)
            f_lat = F.normalize(encoder(self.source[forced_slot : forced_slot + 1]), dim=-1)
            f_sim = (q_lat @ f_lat.T).reshape(1)
            keep_mask = chosen_occ != forced_slot
            rest = chosen_occ[keep_mask][: max(0, k_slots - 1)]
            rest_sim = chosen_sim[keep_mask][: max(0, k_slots - 1)]
            chosen_occ = torch.cat((forced_t, rest), dim=0)
            chosen_sim = torch.cat((f_sim, rest_sim), dim=0)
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
            # Condition-resonant preference bias guides PastPresentField attention toward matching condition anchors
            cond_pref = 1.75 * chosen_sim + 0.35 * self.read_credit_mean[chosen_occ].tanh()
            field.preference[:n].copy_(cond_pref)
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

        return next_recurrent, dict(
            valid=n,
            retained=int(retained.sum().item()),
            forced_mounted=forced_mounted,
            top_similarity=float(chosen_sim[0].item()) if n > 0 else 0.0,
            mounted_slots=slots[:n].detach().cpu().tolist(),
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
            + 0.50 * self.is_causal_settled[idx].float()
        )
        if query_feat is not None and encoder is not None:
            q_lat = F.normalize(encoder(query_feat.reshape(1, self.width)), dim=-1)
            k_lat = F.normalize(encoder(self.source[idx]), dim=-1)
            sim = (q_lat @ k_lat.T).squeeze(0)
            half = max(1, max_count // 2)
            near_pos = torch.argsort(sim + 0.4 * self.is_causal_settled[idx].float(), descending=True, stable=True)[:half]
            near_idx = idx[near_pos]
            glob_pos = torch.argsort(credit_scores, descending=True, stable=True)
            glob_idx = idx[glob_pos]
            rest_idx = glob_idx[~torch.isin(glob_idx, near_idx)][: max(0, max_count - int(near_idx.numel()))]
            top = torch.cat((near_idx, rest_idx), dim=0)
        else:
            top = idx[torch.argsort(credit_scores, descending=True, stable=True)[:max_count]]
        return torch.stack((self.source[top], self.long_successor[top]), dim=1).detach().clone()
