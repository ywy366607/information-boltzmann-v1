"""WorldSwitches wrapper for pinned A2 worlds (R-011; F5 contracts C1, C2, C6).

Registers ``noop`` (framework test), ``d1_demo`` (D1: demonstrations of every act form the
examiner accepts; F5 C7, C11; ``d1_demo.py``) and ``roster_g1`` (generator g1 of untaught
persons; config-time, applied by ``a2_life.make_world`` before the world is built,
``roster_g1.py``). All-off runs are bit-for-bit identical to the unwrapped world: with every switch
off no D1 object exists and every call is forwarded.

The config hash covers every parameter of a switch that is on (D1 parameters, the g1 generator
spec and the accepted draw), so two lives with different D1 periods never share a hash. With
every parameterized switch off it is the G4 hash of the boolean block.

While D1 is on the wrapper withholds the old caregiver's periodic ``teaching_demo`` line
(caregiver.py ``_describe_teaching_demo``): it renders ``give`` where she must say ``lend`` and is
mostly not executable at the tick it is said (D1 design §1.3), so it would contradict D1. The
withheld lines are counted (``withheld_teaching_demo``); with D1 off nothing is withheld.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

# Known pinned worlds and their exam-tree hashes. v2 (12-25, ledger 40): opaque task ids, an
# "undeliverable" membrane notice for acts addressed to no person, lend/bring act on the named
# item, caregiver guesses read only the delivered view, old give-demos removed. 94c48ef stays
# loadable for replays of R004-R006.
KNOWN_PINS = {
    "E:/mengli-runs/a2_world_pins/94c48ef": "dc3d7d49f928027490045901acbc828a0b1e45af6d360cf9fe8cbe897a3d49cc",
    "E:/mengli-runs/a2_world_pins/v2_20261225": "3c110f84c4d2ab2208fcb0768622aee4f212a35bac0ae18e815caa60c13512f1",
    # v2.1 (12-24, R007 I7): the "not delivered" fact is the world's own reply, framed as a receipt
    "E:/mengli-runs/a2_world_pins/v2_1_20261224": "ba7484d1a6bd91445f9f6a5dd0382be712d6efece3d0757ce2191dd615e2ba48",
}
DEFAULT_PINNED_SRC = "E:/mengli-runs/a2_world_pins/v2_1_20261224"
PINNED_EXAM_TREE_SHA256 = KNOWN_PINS[DEFAULT_PINNED_SRC]

REGISTERED_SWITCHES: dict[str, bool] = {
    "noop": False,
    "d1_demo": False,
    "roster_g1": False,
}

SWITCHES_STATE_KEY = "world_switches"
_EXCLUDED_DIRS = frozenset({"__pycache__", "sealed"})


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` to deterministic compact JSON."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalize_switches(switches: dict[str, bool] | None) -> dict[str, bool]:
    """Validate switch names/types and fill defaults for unregistered-omitted known switches."""
    normalized = dict(REGISTERED_SWITCHES)
    if switches is None:
        return normalized
    if not isinstance(switches, dict):
        raise ValueError(f"switches must be a dict or None, got {type(switches).__name__}")
    unknown = sorted(k for k in switches if k not in REGISTERED_SWITCHES)
    if unknown:
        raise ValueError(f"unregistered switch(es): {unknown}")
    for k, v in switches.items():
        if not isinstance(v, bool):
            raise ValueError(f"switch {k!r} must be bool, got {type(v).__name__}")
        normalized[k] = v
    return normalized


def compute_config_hash(switches: dict[str, bool], params: dict | None = None) -> str:
    """SHA-256 of the canonical switch config; ``params`` (switch name -> its effective parameters,
    only for switches that are on) joins the hash whenever any is given."""
    if not params:
        return hashlib.sha256(canonical_json(switches).encode("utf-8")).hexdigest()
    blob = {"switches": switches, "params": {k: params[k] for k in sorted(params)}}
    return hashlib.sha256(canonical_json(blob).encode("utf-8")).hexdigest()


def strip_switches_state(st: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of serialized world state without the switch metadata field."""
    return {k: v for k, v in st.items() if k != SWITCHES_STATE_KEY}


def compute_exam_tree_hash(pinned_src: str | Path) -> tuple[str, list[str]]:
    """Compute SHA-256 over all ``.py`` files under ``<pinned_src>/scripts/exam/``.

    Files are ordered by relative POSIX path. Directories named ``__pycache__`` or
    ``sealed`` are pruned before descending so their contents are never touched.
    Each entry feeds ``f"{rel_posix}\\0{len(data)}\\0".encode("utf-8") + data``.
    """
    exam_dir = Path(pinned_src) / "scripts" / "exam"
    if not exam_dir.is_dir():
        raise ValueError(f"pinned exam directory not found: {exam_dir}")

    entries: list[tuple[str, Path]] = []
    for root, dirnames, filenames in os.walk(exam_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _EXCLUDED_DIRS)
        root_path = Path(root)
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                full = root_path / fname
                rel = full.relative_to(exam_dir).as_posix()
                entries.append((rel, full))

    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for rel, full in entries:
        data = full.read_bytes()
        digest.update(f"{rel}\0{len(data)}\0".encode("utf-8"))
        digest.update(data)
    return digest.hexdigest(), [rel for rel, _ in entries]


class WorldSwitches:
    """Transparent wrapper around ``(ledger, membrane, world)`` from ``a2_life.make_world``.

    Enforces:
    - Pinned source-tree hash verification at construction time (F5 C1).
    - Closed switch registry with canonical ``config_hash`` (F5 C2).
    - State serialization/restoration including switch config & hash (F5 C6).
    """

    def __init__(
        self,
        ledger: Any,
        membrane: Any,
        world: Any,
        *,
        pinned_src: str | Path = DEFAULT_PINNED_SRC,
        expected_hash: str | None = None,
        switches: dict[str, bool] | None = None,
        d1_params: dict | None = None,
    ) -> None:
        actual_hash, file_list = compute_exam_tree_hash(pinned_src)
        if expected_hash is None:
            expected_hash = KNOWN_PINS.get(str(pinned_src).replace("\\", "/").rstrip("/"))
        if expected_hash is None or actual_hash != expected_hash:
            raise ValueError(
                f"pinned exam tree hash mismatch: expected {expected_hash}, got {actual_hash} "
                f"(src={pinned_src}, files={len(file_list)})"
            )
        normalized = normalize_switches(switches)
        applied = (getattr(world, "cfg", None) or {}).get("roster_generator_applied")
        if normalized["roster_g1"] != (applied is not None and str(applied.get("version", "")).startswith("g1")):
            raise ValueError("roster_g1 must be applied by a2_life.make_world before the world is built")
        self._ledger = ledger
        self._membrane = membrane
        self._world = world
        self._pinned_src = Path(pinned_src)
        self._source_tree_hash = actual_hash
        self._source_files = tuple(file_list)
        self._switches = normalized
        self._d1_params = d1_params
        self._roster = applied
        self._config_hash = compute_config_hash(normalized, self._switch_params())
        self._d1 = self._make_d1() if normalized["d1_demo"] else None
        self.withheld_teaching_demo = 0  # readout (not state: off-runs must stay bit-identical)

    def _switch_params(self) -> dict:
        from .d1_demo import effective_params
        out = {}
        if self._switches["d1_demo"]:
            out["d1_demo"] = effective_params(self._d1_params)
        if self._switches["roster_g1"]:
            out["roster_g1"] = self._roster
        return out

    def _make_d1(self):
        from .d1_demo import D1Demonstrations  # imported only when the switch is on
        return D1Demonstrations(self._world, self._membrane, self._d1_params)

    @property
    def ledger(self) -> Any:
        return self._ledger

    @property
    def membrane(self) -> Any:
        return self._membrane

    @property
    def world(self) -> Any:
        return self._world

    @property
    def pinned_src(self) -> Path:
        return self._pinned_src

    @property
    def source_tree_hash(self) -> str:
        return self._source_tree_hash

    @property
    def source_files(self) -> tuple[str, ...]:
        return self._source_files

    @property
    def switches(self) -> dict[str, bool]:
        return dict(self._switches)

    @property
    def config_hash(self) -> str:
        return self._config_hash

    # -- WorldA2 public interface forwarding ---------------------------------
    def events(self, tick: int):
        if self._d1 is None:
            return self._world.events(tick)
        evs = self._world.events(tick)
        kept = [e for e in evs if e.meta.get("behavior") != "teaching_demo"]
        self.withheld_teaching_demo += len(evs) - len(kept)
        return kept + self._d1.events(tick, kept)

    def defer(self, events) -> None:
        self._world.defer(events)

    def on_delivered(self, tick: int, shown) -> None:
        self._world.on_delivered(tick, shown)  # D1 lines are caregiver help: tagged and counted there
        if self._d1 is not None:
            self._d1.on_delivered(tick, shown)

    def fill(self, room: int) -> bytes:
        return self._world.fill(room)

    def on_action(self, tick: int, act, *, referenced_text: str | None = None) -> None:
        self._world.on_action(tick, act, referenced_text=referenced_text)
        if self._d1 is not None:
            self._d1.on_action(tick, act)

    def input_digests(self) -> dict:
        return self._world.input_digests()

    def read_trace(self) -> dict[str, frozenset[str]]:
        return self._world.read_trace()

    def state(self) -> dict:
        st = dict(self._world.state())
        st[SWITCHES_STATE_KEY] = {
            "config": dict(self._switches),
            "config_hash": self._config_hash,
        }
        if self._d1 is not None:
            st[SWITCHES_STATE_KEY]["d1"] = self._d1.state()
        return st

    def load(self, st: dict) -> None:
        if not isinstance(st, dict) or SWITCHES_STATE_KEY not in st:
            raise ValueError(f"serialized state missing {SWITCHES_STATE_KEY!r} block")
        sw_block = st[SWITCHES_STATE_KEY]
        if not isinstance(sw_block, dict) or "config" not in sw_block or "config_hash" not in sw_block:
            raise ValueError(f"{SWITCHES_STATE_KEY!r} must contain 'config' and 'config_hash'")
        normalized = normalize_switches(sw_block["config"])
        if normalized["roster_g1"] != self._switches["roster_g1"]:
            raise ValueError("roster_g1 differs from the saved life: the roster is fixed at birth")
        saved_d1 = (sw_block.get("d1") or {}).get("params") if normalized["d1_demo"] else None
        params = {}
        if normalized["d1_demo"]:
            from .d1_demo import effective_params
            params["d1_demo"] = effective_params(saved_d1 if saved_d1 is not None else self._d1_params)
        if normalized["roster_g1"]:
            params["roster_g1"] = self._roster
        recomputed = compute_config_hash(normalized, params)
        if sw_block["config_hash"] != recomputed:
            raise ValueError(
                f"switch config_hash mismatch: saved {sw_block['config_hash']}, recomputed {recomputed}"
            )
        self._world.load(strip_switches_state(st))
        self._switches = normalized
        self._config_hash = recomputed
        self._d1 = None
        if normalized["d1_demo"]:
            self._d1_params = saved_d1 if saved_d1 is not None else self._d1_params
            self._d1 = self._make_d1()
            if sw_block.get("d1") is not None:
                self._d1.load(sw_block["d1"])

    def intervene(self, tick: int, switches: dict[str, bool], *, d1_params: dict | None = None) -> dict:
        """Change switches inside a fork (F5 C6): one recorded intervention with both config hashes.
        Turning D1 off also withdraws its lines still waiting in the world's deferred queue."""
        new = normalize_switches(switches)
        if new["roster_g1"] != self._switches["roster_g1"]:
            raise ValueError("roster_g1 cannot change inside a life: the roster is fixed at birth")
        old_hash, dropped = self._config_hash, []
        if self._switches["d1_demo"] and not new["d1_demo"]:
            keep = [e for e in self._world.deferred if e.meta.get("behavior") != "d1_demo"]
            dropped = [e.event_id for e in self._world.deferred if e.meta.get("behavior") == "d1_demo"]
            self._world.deferred = keep
            self._d1 = None
        elif new["d1_demo"] and not self._switches["d1_demo"]:
            self._d1_params = d1_params
            self._d1 = self._make_d1()
        self._switches = new
        self._config_hash = compute_config_hash(new, self._switch_params())
        rec = {"old": old_hash, "new": self._config_hash, "dropped": dropped}
        self._membrane.note(tick, "world_switch_intervention", **rec)
        return rec

    def __getattr__(self, name: str) -> Any:
        return getattr(self._world, name)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(dir(self._world)))
