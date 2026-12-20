"""Append-only, hash-chained fact ledger and content-addressed blob store.

The ledger is the only source of truth for what happened in an exam run.
Every other piece of exam state (pending confirmations, obligations, which
receipts were delivered) is a fold over the ledger and can be rebuilt from it.

Each record has two payloads:

* ``det`` - the semantic, deterministic content (what happened);
* ``meas`` - measurements that legitimately vary between identical runs
  (wall seconds, GPU seconds).

The hash chain covers both, so nothing can be edited after the fact.  The
*semantic digest* covers only ``seq/kind/tick/det`` of the records that belong
to the effective history, so two runs with the same seed and the same body
behaviour must produce the same semantic digest even though their timings
differ.

Raw bytes (observations, actions, receipts) live in a content-addressed blob
store; records reference them by SHA-256.  Releasing a blob deletes its bytes
and is itself recorded, after which reads return ``None``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

GENESIS = "0" * 64
LEDGER_FILE = "ledger.jsonl"
BLOB_DIR = "blobs"


class LedgerError(RuntimeError):
    """The ledger on disk is inconsistent and cannot be trusted."""


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Record:
    seq: int
    prev: str
    kind: str
    tick: int
    det: dict
    meas: dict
    hash: str

    def body(self) -> dict:
        return {"seq": self.seq, "prev": self.prev, "kind": self.kind, "tick": self.tick,
                "det": self.det, "meas": self.meas}

    @staticmethod
    def make(seq: int, prev: str, kind: str, tick: int, det: dict, meas: dict) -> "Record":
        body = {"seq": seq, "prev": prev, "kind": kind, "tick": tick, "det": det, "meas": meas}
        digest = sha256_hex(canonical(body).encode("utf-8"))
        return Record(seq, prev, kind, tick, det, meas, digest)

    @staticmethod
    def from_json(line: str) -> "Record":
        raw = json.loads(line)
        rec = Record.make(raw["seq"], raw["prev"], raw["kind"], raw["tick"], raw["det"], raw["meas"])
        if rec.hash != raw.get("hash"):
            raise LedgerError(f"record {raw.get('seq')} hash mismatch")
        return rec

    def to_json(self) -> str:
        return canonical({**self.body(), "hash": self.hash})


class BlobStore:
    """Content-addressed byte storage under ``<run>/blobs/ab/cdef...``."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        return self.root / digest[:2] / digest[2:]

    def put(self, data: bytes) -> str:
        digest = sha256_hex(data)
        path = self._path(digest)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        return digest

    def get(self, digest: str) -> bytes | None:
        path = self._path(digest)
        if not path.exists():
            return None
        data = path.read_bytes()
        if sha256_hex(data) != digest:
            raise LedgerError(f"blob {digest} corrupted")
        return data

    def delete(self, digest: str) -> bool:
        path = self._path(digest)
        if path.exists():
            path.unlink()
            return True
        return False


class Ledger:
    """Hash-chained JSONL ledger with crash repair and an effective-history view.

    ``open`` verifies the whole chain.  A torn final line (crash mid-write) is
    the only damage repaired automatically: it is cut off and a ``repair``
    record notes how many bytes were dropped.  Any other inconsistency raises.
    """

    def __init__(self, run_dir: Path, *, repair: bool = True, read_only: bool = False, takeover: bool = False):
        """``read_only`` opens for auditing: no lock, no repair, no writes.
        A writer holds ``.lock``; ``takeover`` replaces a lock left by a writer
        that is known to be dead (e.g. when resuming after a hard kill)."""
        self.run_dir = Path(run_dir)
        self.read_only = read_only
        if not read_only:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / LEDGER_FILE
        self.blobs = BlobStore(self.run_dir / BLOB_DIR)
        self.records: list[Record] = []
        self._fh = None
        self._lock = self.run_dir / ".lock"
        if read_only:
            self._load(repair=False, truncate=False)
            return
        self._acquire(takeover)
        dropped = self._load(repair)
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")
        if dropped:
            self.append("repair", self.last_tick, {"dropped_bytes": dropped})
            self.sync()

    def _acquire(self, takeover: bool) -> None:
        try:
            fd = os.open(self._lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if not takeover:
                raise LedgerError(f"{self.run_dir} is locked ({self._lock.read_text(errors='replace')}); "
                                  "resume with takeover if the previous writer is dead")
            self._lock.unlink()
            fd = os.open(self._lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()}".encode())
        os.close(fd)

    # -- loading -----------------------------------------------------------
    def _load(self, repair: bool, truncate: bool = True) -> int:
        if not self.path.exists():
            return 0
        data = self.path.read_bytes()
        good_end = 0
        prev = GENESIS
        pos = 0
        while pos < len(data):
            nl = data.find(b"\n", pos)
            if nl < 0:
                break  # torn tail without newline
            try:
                rec = Record.from_json(data[pos:nl].decode("utf-8"))
            except (json.JSONDecodeError, KeyError, TypeError, UnicodeDecodeError) as exc:
                if nl + 1 >= len(data):
                    break  # damaged final line
                raise LedgerError(f"unreadable record at byte {pos}: {exc}") from exc
            if rec.seq != len(self.records) or rec.prev != prev:
                raise LedgerError(f"chain broken at seq {rec.seq}")
            self.records.append(rec)
            prev = rec.hash
            pos = nl + 1
            good_end = pos
        dropped = len(data) - good_end
        if dropped and truncate:
            if not repair:
                raise LedgerError(f"torn tail of {dropped} bytes")
            with open(self.path, "r+b") as fh:
                fh.truncate(good_end)
        return dropped

    # -- writing -----------------------------------------------------------
    @property
    def head(self) -> str:
        return self.records[-1].hash if self.records else GENESIS

    @property
    def last_tick(self) -> int:
        return self.records[-1].tick if self.records else -1

    def append(self, kind: str, tick: int, det: dict, meas: dict | None = None) -> Record:
        if self.read_only or self._fh is None:
            raise LedgerError("ledger is not open for writing")
        rec = Record.make(len(self.records), self.head, kind, int(tick), det, meas or {})
        canonical(rec.body())  # fail before writing if not serialisable
        self._fh.write(rec.to_json() + "\n")
        self.records.append(rec)
        return rec

    def sync(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None:
            self.sync()
            self._fh.close()
            self._fh = None
            if self._lock.exists():
                self._lock.unlink()

    def put_blob(self, data: bytes) -> str:
        return self.blobs.put(bytes(data))

    # -- reading -----------------------------------------------------------
    def effective(self) -> Iterator[Record]:
        """Records of the effective history: abandoned segments are skipped.

        A ``resume`` record carries ``abandon_from`` (first abandoned seq); all
        records from that seq up to the resume record itself are excluded.
        """
        abandoned: list[tuple[int, int]] = []
        for rec in self.records:
            if rec.kind == "resume" and rec.det.get("abandon_from") is not None:
                abandoned.append((int(rec.det["abandon_from"]), rec.seq))
        for rec in self.records:
            if any(lo <= rec.seq < hi for lo, hi in abandoned):
                continue
            yield rec

    def semantic_digest(self) -> str:
        h = hashlib.sha256()
        for rec in self.effective():
            if rec.kind in _NON_SEMANTIC:
                continue
            h.update(canonical({"kind": rec.kind, "tick": rec.tick, "det": rec.det}).encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    def verify(self) -> None:
        prev = GENESIS
        for i, rec in enumerate(self.records):
            again = Record.make(rec.seq, rec.prev, rec.kind, rec.tick, rec.det, rec.meas)
            if rec.seq != i or rec.prev != prev or again.hash != rec.hash:
                raise LedgerError(f"chain broken at seq {i}")
            prev = rec.hash


# Records that describe the run's mechanics rather than what happened in the
# life: excluded from the semantic digest so that segmentation and repairs do
# not change it.
_NON_SEMANTIC = frozenset({"repair", "resume", "checkpoint", "resource", "consistency", "run_end"})
