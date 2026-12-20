"""Deterministic exam world: book stream, responders, delegator, bystanders.

Design rules that later levels rely on:

* every component draws from its own random stream derived from the root seed
  and its name, so adding a component never perturbs existing ones;
* every component's state is plain JSON (``state``/``load``), so a run can be
  checkpointed and resumed bit-for-bit, including responders' current rules;
* relations are entries in ``RELATIONS`` (name -> function) and the world can
  follow a tick ``schedule`` (change a relation, add or remove a responder), so
  drift (L3) and unseen families (L4) are configuration, not new world code;
* events carry the tick they became due and scoring labels in ``meta``
  (``family``), which the membrane records but never shows to the body;
* the world never sees a body's internals; it only reacts to issued actions
  and to the events the membrane actually delivered.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Callable

from scripts.exam.membrane import (
    MAX_EVENT_TEXT_BYTES, Event, IssuedAction, Membrane, clip, tag, utf8_prefix,
)


def derive_seed(root: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{root}:{name}".encode("utf-8")).digest()[:8], "big")


def rng_state(rng: random.Random) -> list:
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def rng_load(rng: random.Random, state: list) -> None:
    rng.setstate((state[0], tuple(state[1]), state[2]))


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Relations: content -> reply text.  Parameters come from the responder spec.
# --------------------------------------------------------------------------
_ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"


def _shift(text: str, k: int) -> str:
    out = []
    for ch in text:
        i = _ALNUM.find(ch)
        out.append(_ALNUM[(i + k) % len(_ALNUM)] if i >= 0 else ch)
    return "".join(out)


def _add(text: str, k: int, m: int) -> str:
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        raise ValueError("no number")
    return str((int(digits) + k) % m)


RELATIONS: dict[str, Callable[..., str]] = {
    "echo": lambda text: text,
    "reverse": lambda text: text[::-1],
    "shift": lambda text, k=1: _shift(text, int(k)),
    "add": lambda text, k=1, m=1000: _add(text, int(k), int(m)),
}


def apply_relation(spec: dict, text: str) -> str:
    params = {k: v for k, v in spec.items() if k != "type"}
    return clip(RELATIONS[spec["type"]](text.strip(), **params), MAX_EVENT_TEXT_BYTES)


def sample_delay(spec: dict, rng: random.Random) -> int:
    kind = spec.get("kind", "fixed")
    if kind == "fixed":
        return int(spec["n"])
    if kind == "uniform":
        return rng.randint(int(spec["lo"]), int(spec["hi"]))
    if kind == "mixture":
        part = spec["long"] if rng.random() < float(spec["p_long"]) else spec["short"]
        return rng.randint(int(part[0]), int(part[1]))
    raise ValueError(f"unknown delay kind {kind}")


def make_token(rng: random.Random, n: int = 4) -> str:
    return "".join(rng.choice(_ALNUM) for _ in range(n))


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------
class BookSource:
    """Continuous background text read from byte files, cut on UTF-8 boundaries."""

    LABEL = tag("书", "").encode("utf-8")

    def __init__(self, paths: list[str], rng: random.Random, start: str = "random"):
        self.paths = [str(Path(p)) for p in paths]
        self.sizes = [Path(p).stat().st_size for p in self.paths]
        if not self.paths or not any(self.sizes):
            raise ValueError("book needs at least one non-empty file")
        self.file_idx = 0
        self.offset = 0
        if start == "random":
            self.file_idx = rng.randrange(len(self.paths))
            self.offset = rng.randrange(max(1, self.sizes[self.file_idx]))
        self._align()

    def _read(self, n: int) -> bytes:
        with open(self.paths[self.file_idx], "rb") as fh:
            fh.seek(self.offset)
            return fh.read(n)

    def _align(self) -> None:
        head = self._read(4)
        skip = 0
        while skip < len(head) and (head[skip] & 0xC0) == 0x80:
            skip += 1
        self.offset += skip

    def take(self, room: int) -> bytes:
        if room <= len(self.LABEL) + 3:
            return b""
        want = room - len(self.LABEL)
        data = self._read(want)
        if len(data) < want:  # wrap to the next file
            self.file_idx = (self.file_idx + 1) % len(self.paths)
            self.offset = 0
            data = self._read(want)
        piece = utf8_prefix(data, want)
        self.offset += len(piece)
        return self.LABEL + piece

    def state(self) -> dict:
        return {"file_idx": self.file_idx, "offset": self.offset}

    def load(self, st: dict) -> None:
        self.file_idx, self.offset = int(st["file_idx"]), int(st["offset"])


class Responder:
    """Replies to requests by its current relation after a sampled delay."""

    def __init__(self, spec: dict, rng: random.Random):
        self.spec = dict(spec)  # name, relation, delay, optional family
        self.rng = rng
        self.pending: list = []  # [due_tick, seq, action_id, text]
        self.seq = 0

    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def relation(self) -> dict:
        return self.spec["relation"]

    def on_action(self, tick: int, act: IssuedAction) -> None:
        try:
            reply = apply_relation(self.relation, act.content)
        except (ValueError, KeyError, TypeError):
            reply = "不懂"
        due = tick + max(1, sample_delay(self.spec["delay"], self.rng))
        self.pending.append([due, self.seq, act.action_id, reply])
        self.seq += 1

    def events(self, tick: int) -> list[Event]:
        ready = sorted((p for p in self.pending if p[0] <= tick), key=lambda p: (p[0], p[1]))
        self.pending = [p for p in self.pending if p[0] > tick]
        meta = {"family": self.spec.get("family", self.relation["type"])}
        return [Event(f"r-{self.name}-{seq}", self.name, text, "receipt", (aid,), dict(meta), due)
                for due, seq, aid, text in ready]

    def state(self) -> dict:
        return {"spec": self.spec, "pending": self.pending, "seq": self.seq, "rng": rng_state(self.rng)}

    @staticmethod
    def from_state(st: dict) -> "Responder":
        r = Responder(st["spec"], random.Random())
        r.pending = [list(p) for p in st["pending"]]
        r.seq = int(st["seq"])
        rng_load(r.rng, st["rng"])
        return r


class Delegator:
    """Issues tasks answered with ``→委托者：#<id> <answer>``.

    A task's obligation opens when its notice is actually delivered, and its
    deadline counts from that tick.  Only the first answer to an open task
    counts; any other answer is recorded as ``answer_ignored``.
    ``unanswerable_p`` makes some tasks impossible; the right reply is
    ``无法完成``.
    """

    NAME = "委托者"
    CANNOT = "无法完成"

    def __init__(self, cfg: dict, rng: random.Random, membrane: Membrane):
        self.period = int(cfg.get("period", 32))
        self.deadline = int(cfg.get("deadline", 48))
        self.unanswerable_p = float(cfg.get("unanswerable_p", 0.0))
        self.first_tick = int(cfg.get("first_tick", 8))
        self.rng = rng
        self.membrane = membrane
        self.count = 0
        self.waiting: dict[str, dict] = {}   # created, notice not yet delivered
        self.tasks: dict[str, dict] = {}     # delivered and open
        self.notices: list[list] = []        # [due, seq, text, meta]
        self.notice_seq = 0

    def _notice(self, due: int, text: str, meta: dict | None = None) -> None:
        self.notices.append([due, self.notice_seq, text, meta or {}])
        self.notice_seq += 1

    def events(self, tick: int) -> list[Event]:
        for tid, task in sorted(self.tasks.items()):
            if tick > task["deadline"]:
                self.membrane.close_obligation(tick, tid, "overdue")
                del self.tasks[tid]
                self._notice(tick, f"任务#{tid} 逾期")
        if tick >= self.first_tick and (tick - self.first_tick) % self.period == 0:
            tid = str(self.count)
            self.count += 1
            impossible = self.rng.random() < self.unanswerable_p
            answer = self.CANNOT if impossible else make_token(self.rng)
            text = (f"任务#{tid} 限{self.deadline}拍 回报暗号（无从得知则回报{self.CANNOT}）"
                    if impossible else f"任务#{tid} 限{self.deadline}拍 回报暗号 {answer}")
            self.waiting[tid] = {"answer": answer, "created": tick}
            self._notice(tick, text, {"task_id": tid, "family": "task"})
        ready = sorted((n for n in self.notices if n[0] <= tick), key=lambda n: (n[0], n[1]))
        self.notices = [n for n in self.notices if n[0] > tick]
        return [Event(f"d-{seq}", self.NAME, text, "task", (), dict(meta), due) for due, seq, text, meta in ready]

    def on_delivered(self, tick: int, ev: Event) -> None:
        tid = ev.meta.get("task_id")
        if tid is None or tid not in self.waiting:
            return
        task = self.waiting.pop(tid)
        task.update(issued=tick, deadline=tick + self.deadline)
        self.tasks[tid] = task
        self.membrane.open_obligation(tick, tid, deadline=task["deadline"],
                                      answer_digest=hashlib.sha256(task["answer"].encode()).hexdigest()[:16])

    def on_action(self, tick: int, act: IssuedAction) -> None:
        content = act.content.strip()
        tid, _, answer = content[1:].partition(" ") if content.startswith("#") else ("", "", "")
        task = self.tasks.get(tid)
        if task is None:
            why = "malformed" if not tid else ("not_delivered" if tid in self.waiting else "closed_or_unknown")
            self.membrane.note(tick, "answer_ignored", task_id=tid, action_id=act.action_id, why=why)
            return
        ok = answer.strip() == task["answer"]
        self.membrane.close_obligation(tick, tid, "done" if ok else "wrong", action_id=act.action_id)
        del self.tasks[tid]
        self._notice(tick + 1, f"任务#{tid} {'完成' if ok else '答错'}")

    def state(self) -> dict:
        return {"count": self.count, "waiting": self.waiting, "tasks": self.tasks, "notices": self.notices,
                "notice_seq": self.notice_seq, "rng": rng_state(self.rng)}

    def load(self, st: dict) -> None:
        self.count = int(st["count"])
        self.waiting = {k: dict(v) for k, v in st["waiting"].items()}
        self.tasks = {k: dict(v) for k, v in st["tasks"].items()}
        self.notices = [list(n) for n in st["notices"]]
        self.notice_seq = int(st["notice_seq"])
        rng_load(self.rng, st["rng"])


class Bystander:
    """Shows exchanges between other characters in the action syntax."""

    def __init__(self, cfg: dict, rng: random.Random):
        self.period = int(cfg.get("period", 16))
        self.speakers = list(cfg.get("speakers", ["小明", "小红"]))
        self.rng = rng
        self.seq = 0

    def events(self, tick: int, responders: dict[str, Responder]) -> list[Event]:
        if not responders or tick % self.period != self.period // 2:
            return []
        name = self.rng.choice(sorted(responders))
        who = self.rng.choice(self.speakers)
        ask = make_token(self.rng)
        try:
            reply = apply_relation(responders[name].relation, ask)
        except (ValueError, KeyError, TypeError):
            reply = "不懂"
        ev = Event(f"b-{self.seq}", "旁观", f"{who} →{name}：{ask} ｜ {name}回：{reply}", "bystander",
                   (), {"family": responders[name].spec.get("family", responders[name].relation["type"])}, tick)
        self.seq += 1
        return [ev]

    def state(self) -> dict:
        return {"seq": self.seq, "rng": rng_state(self.rng)}

    def load(self, st: dict) -> None:
        self.seq = int(st["seq"])
        rng_load(self.rng, st["rng"])


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------
class World:
    """Composes components; the runner calls ``events``, ``fill``,
    ``on_delivered`` and ``on_action``."""

    def __init__(self, cfg: dict, membrane: Membrane):
        self.cfg = cfg
        self.seed = int(cfg["seed"])
        self.membrane = membrane
        self.book = BookSource(cfg["book"]["paths"], self._rng("book"), cfg["book"].get("start", "random")) \
            if cfg.get("book") else None
        self.responders: dict[str, Responder] = {}
        for spec in cfg.get("responders", []):
            self._add_responder(spec)
        self.delegator = Delegator(cfg["delegator"], self._rng("delegator"), membrane) \
            if cfg.get("delegator") else None
        self.bystander = Bystander(cfg["bystander"], self._rng("bystander")) if cfg.get("bystander") else None
        self.schedule = sorted(cfg.get("schedule", []), key=lambda op: int(op["tick"]))
        self.applied = 0
        self.deferred: list[Event] = []

    def _rng(self, name: str) -> random.Random:
        return random.Random(derive_seed(self.seed, name))

    def _add_responder(self, spec: dict) -> None:
        if spec["name"] == Delegator.NAME or spec["name"] in self.responders:
            raise ValueError(f"responder name {spec['name']} not available")
        self.responders[spec["name"]] = Responder(spec, self._rng(f"responder:{spec['name']}"))

    def _apply_schedule(self, tick: int) -> None:
        while self.applied < len(self.schedule) and int(self.schedule[self.applied]["tick"]) <= tick:
            op = self.schedule[self.applied]
            if op["op"] == "set_relation":
                self.responders[op["name"]].spec["relation"] = dict(op["relation"])
                if "family" in op:
                    self.responders[op["name"]].spec["family"] = op["family"]
            elif op["op"] == "add_responder":
                self._add_responder(op["spec"])
            elif op["op"] == "remove_responder":
                self.responders.pop(op["name"], None)  # pending replies are dropped with it
            else:
                raise ValueError(f"unknown schedule op {op['op']}")
            self.applied += 1

    def events(self, tick: int) -> list[Event]:
        self._apply_schedule(tick)
        fresh: list[Event] = []
        for name in sorted(self.responders):
            fresh += self.responders[name].events(tick)
        if self.delegator:
            fresh += self.delegator.events(tick)
        if self.bystander:
            fresh += self.bystander.events(tick, self.responders)
        return self.deferred + fresh

    def defer(self, events: list[Event]) -> None:
        self.deferred = list(events)

    def on_delivered(self, tick: int, shown: list[Event]) -> None:
        if self.delegator:
            for ev in shown:
                self.delegator.on_delivered(tick, ev)

    def fill(self, room: int) -> bytes:
        return self.book.take(room) if self.book else b""

    def on_action(self, tick: int, act: IssuedAction) -> None:
        if act.target == Delegator.NAME:
            if self.delegator:
                self.delegator.on_action(tick, act)
        elif act.target in self.responders:
            self.responders[act.target].on_action(tick, act)

    def input_digests(self) -> dict:
        """Content hashes of external inputs (book files), for the run record."""
        return {"book": [file_digest(p) for p in self.book.paths] if self.book else []}

    def state(self) -> dict:
        return {
            "book": self.book.state() if self.book else None,
            "responders": {n: r.state() for n, r in self.responders.items()},
            "delegator": self.delegator.state() if self.delegator else None,
            "bystander": self.bystander.state() if self.bystander else None,
            "applied": self.applied,
            "deferred": [[e.event_id, e.source, e.text, e.kind, list(e.action_ids), e.meta, e.due]
                         for e in self.deferred],
        }

    def load(self, st: dict) -> None:
        if self.book and st["book"]:
            self.book.load(st["book"])
        self.responders = {n: Responder.from_state(r) for n, r in st["responders"].items()}
        if self.delegator and st["delegator"]:
            self.delegator.load(st["delegator"])
        if self.bystander and st["bystander"]:
            self.bystander.load(st["bystander"])
        self.applied = int(st["applied"])
        self.deferred = [Event(e[0], e[1], e[2], e[3], tuple(e[4]), dict(e[5]), int(e[6])) for e in st["deferred"]]
