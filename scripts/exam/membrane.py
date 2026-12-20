"""The membrane: the single UTF-8 byte boundary between a body and the world.

Responsibilities (and nothing else):

* turn a body's output bytes into at most one issued action per tick, with an
  identity the membrane assigns (bodies never mint action ids);
* publish, at the head of the next observation, whether the previous tick's
  output was issued, so a body can bind its own pending computation to the
  world's action id without guessing from content or order;
* deliver world events first-in first-out by the tick they became due, with a
  size cap that guarantees every event fits, and record what was held back;
* neutralise source markers inside any world or book text, so only the
  membrane can write ``【...】`` headers;
* serve paid read-back of the observation window seen at issuance, until it is
  released (release is logical at once and physical only after a checkpoint);
* keep obligations (delegated tasks) open across save/restore until the world
  closes them.

All membrane state is a fold over the ledger (``MembraneState.replay``), so a
crashed run can be resumed and any run can be audited from its ledger alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

from scripts.exam.ledger import Ledger, Record, sha256_hex

ARROW = "→"
COLON = "："
MAX_NAME_BYTES = 24          # names of actors (8 CJK characters)
MAX_CONTENT_BYTES = 96       # an action's content
MAX_EVENT_TEXT_BYTES = 96    # any world text inside one event
MAX_EVENT_PARENTS = 3        # action ids one receipt may answer
CONFIRM_RESERVE = 72         # longest confirmation line is 68 bytes
# longest rendered event: receipt header with 3 ids and a 24-byte name (84) +
# text (96) + newline; must fit after a confirmation in any tick.
MAX_EVENT_BYTES = 84 + MAX_EVENT_TEXT_BYTES + 1
_NAME = re.compile(r"^[^\s：:→【】［］]{1,24}$")
KIND_ORDER = {"receipt": 0, "task": 1, "notice": 1, "bystander": 2}


def tag(source: str, text: str) -> str:
    return f"【{source}】{text}"


def sanitize(text: str) -> str:
    """Neutralise source markers in text that did not come from the membrane.

    ``【`` -> ``［`` and ``】`` -> ``］``: same UTF-8 length (3 bytes each)."""
    return text.replace("【", "［").replace("】", "］")


def sanitize_bytes(data: bytes) -> bytes:
    return data.replace("【".encode(), "［".encode()).replace("】".encode(), "］".encode())


def clip(text: str, limit: int = MAX_EVENT_TEXT_BYTES) -> str:
    data = text.encode("utf-8")
    return text if len(data) <= limit else utf8_prefix(data, limit).decode("utf-8")


def action_id_for(tick: int) -> str:
    return f"a{tick:08d}"


@dataclass(frozen=True)
class Parsed:
    status: str  # "issued" | "silence" | "self_talk" | "malformed"
    target: str = ""
    content: str = ""


def parse_action(raw: bytes) -> Parsed:
    """Parse ``→名字：内容`` from the first line of a body output."""
    if not raw or not raw.strip():
        return Parsed("silence")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return Parsed("malformed")
    first = text.split("\n", 1)[0].rstrip("\r")
    if not first.startswith(ARROW):
        return Parsed("self_talk")
    rest = first[len(ARROW):]
    if COLON not in rest:
        return Parsed("malformed")
    name, content = rest.split(COLON, 1)
    if not _NAME.match(name) or len(name.encode("utf-8")) > MAX_NAME_BYTES:
        return Parsed("malformed")
    if len(content.encode("utf-8")) > MAX_CONTENT_BYTES:
        return Parsed("malformed")
    return Parsed("issued", name, content)


_REASON = {"silence": "沉默", "self_talk": "自语", "malformed": "解析失败"}


@dataclass
class IssuedAction:
    action_id: str
    tick: int
    target: str
    content: str
    raw_blob: str
    digest8: str


@dataclass
class Event:
    """A world event to be shown to the body.

    ``event_id`` must be deterministic and unique; ``due`` is the tick it became
    deliverable (FIFO key); ``action_ids`` lists every issued action the event
    answers (relay replies have several); ``meta`` may carry ``family`` and
    other labels for scoring, never shown to the body."""

    event_id: str
    source: str
    text: str
    kind: str  # "receipt" | "task" | "notice" | "bystander"
    action_ids: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)
    due: int = 0

    def rendered(self) -> bytes:
        text = clip(sanitize(self.text))
        source = clip(sanitize(self.source), MAX_NAME_BYTES)
        if self.kind == "receipt":
            ids = ",".join(self.action_ids[:MAX_EVENT_PARENTS])
            return tag(f"回执 行动号={ids} 来自={source}", text + "\n").encode("utf-8")
        return tag(source, text + "\n").encode("utf-8")


@dataclass
class MembraneState:
    """Everything the membrane knows, rebuilt purely from ledger records."""

    actions: dict[str, IssuedAction] = field(default_factory=dict)
    unconfirmed: dict[int, Parsed | IssuedAction] = field(default_factory=dict)
    delivered_events: set[str] = field(default_factory=set)
    open_obligations: dict[str, dict] = field(default_factory=dict)
    closed_obligations: dict[str, dict] = field(default_factory=dict)
    obs_by_tick: dict[int, str] = field(default_factory=dict)
    released_ticks: set[int] = field(default_factory=set)
    release_seqs: list[tuple[int, list[int]]] = field(default_factory=list)

    def fold(self, rec: Record) -> None:
        d = rec.det
        if rec.kind == "obs":
            self.obs_by_tick[rec.tick] = d["blob"]
            for eid in d.get("events", ()):
                self.delivered_events.add(eid)
            if d.get("confirmed_tick") is not None:
                self.unconfirmed.pop(int(d["confirmed_tick"]), None)
        elif rec.kind == "action":
            if d["status"] == "issued":
                act = IssuedAction(d["action_id"], rec.tick, d["target"], d["content"], d["blob"], d["digest8"])
                self.actions[act.action_id] = act
                self.unconfirmed[rec.tick] = act
            else:
                self.unconfirmed[rec.tick] = Parsed(d["status"])
        elif rec.kind == "obligation_open":
            self.open_obligations[d["task_id"]] = dict(d)
        elif rec.kind == "obligation_close":
            opened = self.open_obligations.pop(d["task_id"], None)
            self.closed_obligations[d["task_id"]] = {**(opened or {}), **d}
        elif rec.kind == "release":
            ticks = [int(t) for t in d["ticks"]]
            self.released_ticks.update(ticks)
            self.release_seqs.append((rec.seq, ticks))

    @staticmethod
    def replay(records: Iterable[Record]) -> "MembraneState":
        state = MembraneState()
        for rec in records:
            state.fold(rec)
        return state


class Membrane:
    def __init__(self, ledger: Ledger, *, tick_bytes: int = 256, confirm_silence: bool = False,
                 readback_window: int = 4):
        if tick_bytes < CONFIRM_RESERVE + MAX_EVENT_BYTES:
            raise ValueError("tick_bytes too small to guarantee every event fits")
        self.ledger = ledger
        self.tick_bytes = tick_bytes
        self.confirm_silence = confirm_silence
        self.readback_window = readback_window
        self.state = MembraneState.replay(ledger.effective())

    # -- helpers -------------------------------------------------------------
    def _log(self, kind: str, tick: int, det: dict, meas: dict | None = None) -> Record:
        rec = self.ledger.append(kind, tick, det, meas)
        self.state.fold(rec)
        return rec

    def confirmation_line(self, tick: int) -> tuple[bytes, int | None]:
        """Confirmation for the output of ``tick - 1``; empty when not required."""
        prev = tick - 1
        pending = self.state.unconfirmed.get(prev)
        if pending is None:
            return b"", None
        if isinstance(pending, IssuedAction):
            line = tag("界膜", f"签发 拍={prev} 行动号={pending.action_id} 摘要={pending.digest8}\n")
        else:
            if pending.status == "silence" and not self.confirm_silence:
                return b"", prev
            line = tag("界膜", f"未签发 拍={prev} 原因={_REASON[pending.status]}\n")
        return line.encode("utf-8"), prev

    # -- the tick ------------------------------------------------------------
    def compose(self, tick: int, events: list[Event],
                fill: Callable[[int], bytes] | None = None) -> tuple[bytes, list[Event]]:
        """Build this tick's observation.

        Order: confirmation; then events oldest-due first (ties by kind, then
        given order) while they fit; then ``fill(room)`` bytes (the book).
        Events that do not fit, or that answer an action whose confirmation has
        not been shown yet, are returned for the next tick and recorded.
        Because every event is capped below ``tick_bytes - CONFIRM_RESERVE``,
        the oldest deliverable event always fits, so nothing starves.
        """
        head, confirmed = self.confirmation_line(tick)
        out = bytearray(head)
        shown: list[Event] = []
        deferred: list[Event] = []
        ordered = sorted(enumerate(events), key=lambda p: (p[1].due, KIND_ORDER.get(p[1].kind, 3), p[0]))
        for _, ev in ordered:
            if ev.event_id in self.state.delivered_events or any(e.event_id == ev.event_id for e in shown):
                raise ValueError(f"event {ev.event_id} delivered twice")
            data = ev.rendered()
            if len(data) > self.tick_bytes - CONFIRM_RESERVE:
                raise ValueError(f"event {ev.event_id} exceeds the per-tick cap")
            blocked = any(aid not in self.state.actions or self._awaiting_confirmation(aid, confirmed)
                          for aid in ev.action_ids)
            if blocked or len(out) + len(data) > self.tick_bytes:
                deferred.append(ev)
                continue
            out += data
            shown.append(ev)
        book_used = 0
        room = self.tick_bytes - len(out)
        if fill is not None and room > 0:
            piece = sanitize_bytes(fill(room))
            if len(piece) > room:
                raise ValueError("fill returned more bytes than room")
            out += piece
            book_used = len(piece)
        blob = self.ledger.put_blob(bytes(out))
        self._log("obs", tick, {
            "blob": blob, "length": len(out), "confirmed_tick": confirmed,
            "events": [e.event_id for e in shown],
            "event_kinds": {e.event_id: e.kind for e in shown},
            "event_actions": {e.event_id: list(e.action_ids) for e in shown if e.action_ids},
            "event_meta": {e.event_id: {"source": e.source, "due": e.due, **e.meta} for e in shown},
            "deferred": {e.event_id: e.due for e in deferred},
            "book_bytes": book_used,
        })
        return bytes(out), deferred

    def _awaiting_confirmation(self, action_id: str, confirmed_now: int | None) -> bool:
        act = self.state.actions[action_id]
        return act.tick in self.state.unconfirmed and act.tick != confirmed_now

    def submit(self, tick: int, raw: bytes, meas: dict | None = None) -> IssuedAction | None:
        parsed = parse_action(raw)
        blob = self.ledger.put_blob(bytes(raw))
        if parsed.status != "issued":
            self._log("action", tick, {"status": parsed.status, "blob": blob, "length": len(raw)}, meas)
            return None
        aid = action_id_for(tick)
        digest8 = sha256_hex(bytes(raw))[:8]
        self._log("action", tick, {"status": "issued", "action_id": aid, "target": parsed.target,
                                   "content": parsed.content, "blob": blob, "digest8": digest8,
                                   "length": len(raw)}, meas)
        return self.state.actions[aid]

    # -- paid read-back ------------------------------------------------------
    def readback(self, tick: int, action_id: str, *, log: bool = True) -> bytes | None:
        """Observation window seen at issuance of ``action_id``; charged by bytes.

        Returns ``None`` when the action is unknown or its window was released.
        ``log=False`` serves reference/shadow bodies in consistency checks,
        which are not part of the life and must not leave records.
        """
        act = self.state.actions.get(action_id)
        data: bytes | None = None
        if act is not None:
            ticks = range(max(0, act.tick - self.readback_window + 1), act.tick + 1)
            if not any(t in self.state.released_ticks for t in ticks):
                parts = [self.ledger.blobs.get(self.state.obs_by_tick[t]) for t in ticks
                         if t in self.state.obs_by_tick]
                if all(p is not None for p in parts):
                    data = b"".join(parts)
        if log:
            self._log("readback", tick, {"action_id": action_id, "bytes": len(data or b""),
                                         "available": data is not None})
        return data

    def release(self, tick: int, ticks: list[int]) -> None:
        """Release observation bytes for ``ticks``: unreadable at once (recorded);
        bytes are removed physically only by ``collect`` after a checkpoint, so a
        release in a tail that is later abandoned can still be undone."""
        self._log("release", tick, {"ticks": sorted(int(t) for t in ticks)})

    def collect(self, upto_seq: int) -> int:
        """Physically delete blobs released before ``upto_seq`` that no
        unreleased tick still references (content-addressed blobs are shared)."""
        keep = {b for t, b in self.state.obs_by_tick.items() if t not in self.state.released_ticks}
        removed = 0
        for seq, ticks in self.state.release_seqs:
            if seq >= upto_seq:
                continue
            for t in ticks:
                blob = self.state.obs_by_tick.get(t)
                if blob is not None and blob not in keep and self.ledger.blobs.delete(blob):
                    removed += 1
        return removed

    # -- obligations ---------------------------------------------------------
    def open_obligation(self, tick: int, task_id: str, **det) -> None:
        if task_id in self.state.open_obligations or task_id in self.state.closed_obligations:
            raise ValueError(f"obligation {task_id} opened twice")
        self._log("obligation_open", tick, {"task_id": task_id, **det})

    def close_obligation(self, tick: int, task_id: str, status: str, **det) -> None:
        if task_id not in self.state.open_obligations:
            raise ValueError(f"obligation {task_id} is not open")
        self._log("obligation_close", tick, {"task_id": task_id, "status": status, **det})

    def note(self, tick: int, kind: str, **det) -> None:
        """Record a world-side fact that is not an obligation transition
        (e.g. an answer to an already closed task)."""
        self._log(kind, tick, det)


def utf8_prefix(data: bytes, limit: int) -> bytes:
    """Longest prefix of ``data`` within ``limit`` bytes that ends on a UTF-8 boundary."""
    if len(data) <= limit:
        return data
    cut = limit
    while cut > 0 and (data[cut] & 0xC0) == 0x80:
        cut -= 1
    return data[:cut]
