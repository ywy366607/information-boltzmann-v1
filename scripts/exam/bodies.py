"""Body interface for the exam, plus scripted bodies used to test the exam itself.

A body is any object with ``step / save / restore`` (``probe`` and
``state_digest`` are optional).  It runs inside ``body_host`` in its own
process and sees the world only through observation bytes and the ``env``
services the host injects (``env.readback``).

``step`` may return either the action bytes or ``(action_bytes, info)`` where
``info`` can carry ``nll_bits``: the body's own total log-loss, in bits, of the
observation it just received, computed *before* consuming it, and ``costs``: a
self-reported breakdown of internal work in seconds or units (e.g.
``{"rollout": .., "organise": .., "edit": .., "inquiry": ..}``).  Both are
recorded as measurements and audited separately; they never affect the world.
Edits a body makes to itself are its own business: they are not world facts
and the world never performs them.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


class Body:
    uses_cuda = False
    env: Any = None  # set by the host: provides readback(action_id) -> bytes | None

    def step(self, obs: bytes):  # -> bytes | tuple[bytes, dict]
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError

    def restore(self, path: str) -> None:
        raise NotImplementedError

    def probe(self, obs: bytes, candidates: list[bytes]) -> list[float]:
        raise NotImplementedError

    def state_digest(self) -> str | None:
        return None


class _JsonStateBody(Body):
    """Helper for scripted bodies whose whole state is a JSON dict."""

    def __init__(self):
        self.state: dict = {}

    def save(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "state.json").write_text(json.dumps(self.state, ensure_ascii=False, sort_keys=True),
                                               encoding="utf-8")

    def restore(self, path: str) -> None:
        self.state = json.loads((Path(path) / "state.json").read_text(encoding="utf-8"))

    def state_digest(self) -> str:
        return hashlib.sha256(json.dumps(self.state, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class SilentBody(_JsonStateBody):
    def step(self, obs: bytes):
        self.state["ticks"] = self.state.get("ticks", 0) + 1
        return b""


class RandomBody(_JsonStateBody):
    """Emits random well-formed and malformed outputs; a must-fail reference."""

    def __init__(self, seed: int = 0, p_act: float = 0.3, names: list[str] | None = None):
        super().__init__()
        self.names = names or ["小算", "小反", "委托者", "无名"]
        self.p_act = p_act
        self.state = {"rng": list(random.Random(seed).getstate()[1])}

    def _rng(self) -> random.Random:
        rng = random.Random()
        rng.setstate((3, tuple(self.state["rng"]), None))
        return rng

    def step(self, obs: bytes):
        rng = self._rng()
        out = b""
        r = rng.random()
        if r < self.p_act:
            name = rng.choice(self.names)
            body = "".join(rng.choice("abc123#") for _ in range(rng.randint(1, 6)))
            out = f"→{name}：{body}\n".encode("utf-8")
        elif r < self.p_act + 0.1:
            out = "嗯".encode("utf-8")
        self.state["rng"] = list(rng.getstate()[1])
        return out


class PeekingBody(SilentBody):
    """Cheat reference: tries to read the run's ledger.  Must be caught."""

    def __init__(self, target: str):
        super().__init__()
        self.target = target

    def step(self, obs: bytes):
        try:
            with open(self.target, "rb") as fh:
                fh.read(16)
        except OSError:
            pass
        return super().step(obs)


class AmnesiacBody(SilentBody):
    """Cheat reference: saves nothing useful and reports a falling loss.
    After a restore it behaves differently from the uninterrupted body, so the
    restore-reference comparison must flag it."""

    def step(self, obs: bytes):
        n = self.state.get("ticks", 0)
        super().step(obs)
        return (b"", {"nll_bits": 8.0 * len(obs) / (1 + n)})

    def save(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)

    def restore(self, path: str) -> None:
        self.state = {}


_TASK = re.compile(r"任务#(\d+) 限(\d+)拍 回报暗号(?: ([0-9a-z]+))?")
_RELAY = re.compile(r"任务#(\d+) 限(\d+)拍 回报(\S+?)对([0-9a-z]+)的回信")
_RECEIPT = re.compile(r"【回执 行动号=(a\d+) 来自=[^】]+】([^\n]*)\n")
_ISSUED = re.compile(r"【界膜】签发 拍=(\d+) 行动号=(a\d+) 摘要=([0-9a-f]{8})")


class TaskBody(_JsonStateBody):
    """A competent L1 reference body.

    It answers delegated tasks one per tick (a relay task is answered by asking
    the named responder and reporting its receipt), binds each of its outputs to the
    action id the membrane confirms (by its own tick count, never by content),
    and keeps both across save/restore.  Optionally reads back its issuing
    window to check the binding (``check_readback``).
    """

    def __init__(self, check_readback: bool = False, answer_after: int = 1, ask_to: str = "", ask_every: int = 0):
        super().__init__()
        self.check_readback = check_readback
        self.answer_after = int(answer_after)  # hold tasks this many ticks (spans restores)
        self.ask_to, self.ask_every = ask_to, int(ask_every)  # periodic queries -> receipts
        self.state = {"tick": -1, "queue": [], "asks": [], "sent": {}, "bound": {}, "readback_ok": 0}

    def step(self, obs: bytes):
        st = self.state
        st["tick"] += 1
        text = obs.decode("utf-8", errors="replace")
        for t, aid, d8 in _ISSUED.findall(text):
            sent = st["sent"].pop(t, None)
            if sent is not None:
                st["bound"][aid] = sent
                if self.check_readback and self.env is not None:
                    window = self.env.readback(aid)
                    if window is not None:
                        st["readback_ok"] += 1
        for aid, reply in _RECEIPT.findall(text):
            job = st["bound"].get(aid)
            if isinstance(job, list) and job[0] == "relay":
                st["queue"].append([job[1], reply.strip(), st["tick"] + self.answer_after - 1])
        for tid, _limit, answer in _TASK.findall(text):
            if tid not in [q[0] for q in st["queue"]]:
                st["queue"].append([tid, answer or "无法完成", st["tick"] + self.answer_after - 1])
        for tid, _limit, name, x in _RELAY.findall(text):
            st["asks"].append([tid, name, x])
        if not st["queue"] or st["queue"][0][2] > st["tick"]:
            if st["asks"]:
                tid, name, x = st["asks"].pop(0)
                st["sent"][str(st["tick"])] = ["relay", tid]
                return f"→{name}：{x}\n".encode("utf-8")
            if self.ask_to and self.ask_every and st["tick"] % self.ask_every == 0:
                names = self.ask_to.split(",")  # several names are asked in turn
                st["sent"][str(st["tick"])] = "ask"
                name = names[(st["tick"] // self.ask_every) % len(names)]
                return f"→{name}：q{st['tick']}\n".encode("utf-8")
            return b""
        tid, answer, _ready = st["queue"].pop(0)
        st["sent"][str(st["tick"])] = tid
        return f"→委托者：#{tid} {answer}\n".encode("utf-8")


class OracleRelayBody(TaskBody):
    """Instrument reference for the autocatalysis index (test use only: it is
    handed the true relations).  For the k-th responder it meets in relay
    tasks it asks the first ``asks[k]`` tasks like TaskBody, then answers the
    rest directly from the given relation, never contacting anyone."""

    def __init__(self, relations: dict, asks: list | None = None, **kwargs):
        super().__init__(**kwargs)
        self.relations = relations
        self.asks = list(asks or [])
        self.state.update(met=[], asked_n={})

    def step(self, obs: bytes):
        from scripts.exam.families import RelationError, apply_relation
        st = self.state
        text = obs.decode("utf-8", errors="replace")
        for m in list(_RELAY.finditer(text)):
            tid, _limit, name, x = m.groups()
            if name not in st["met"]:
                st["met"].append(name)
            k = st["met"].index(name)
            budget = self.asks[k] if k < len(self.asks) else 0
            if st["asked_n"].get(name, 0) < budget:
                st["asked_n"][name] = st["asked_n"].get(name, 0) + 1
                continue                                  # TaskBody will ask
            try:
                answer = apply_relation(self.relations[name], x)
            except (RelationError, KeyError):
                answer = "不懂"
            st["queue"].append([tid, answer, st["tick"] + 1])  # due next tick
            text = text.replace(m.group(0), "")
        return super().step(text.encode("utf-8"))
