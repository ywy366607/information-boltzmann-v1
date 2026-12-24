"""Dry run of an act on a copy of the world state, with the world's own handler and grader.

FormSpec + ``dry_run`` (D1 design request 2; F5 C7): one object owns a clone of the current
world state and answers two questions with the world's own code, never touching the real world:

* ``act(tick, target, content)`` -> the reply the addressed person would give her now
  (``WorldA2._respond_parsed`` on a shallow copy of the real world whose ``world_state`` is the
  clone, so every attribute the handler needs exists in any tree version, pinned or patched);
* ``grade(tick, record, content)`` -> the examiner's verdict on a delivery for a one-task sandbox
  (a ``TaskManager`` built with its public constructor and an empty schedule).

The clone carries a read-recording tracker, so a caller can see which state keys an episode
depended on (``reads``). ``rule_ok`` evaluates a rule in the caregiver's view: favours (patched
trees only) are visible only for verdicts already delivered to her (``caregiver.known_settled``).

Nothing here imports the body. Imports from the pinned tree are read-only (F5 C1).
"""
from __future__ import annotations

import copy
import inspect
import json
import re
import time

from scripts.exam.a2.facts import ReadTracker, event_rng
from scripts.exam.a2.tasks import TaskManager, TaskRecord
from scripts.exam.membrane import IssuedAction

SUCCESS_REPLY = re.compile(r"^(Thanks for the |Here is the |Opened the |I saw the )")
_KEY_SPLIT = re.compile(r"[:.|]")
_KEY_STOP = frozenset({"item", "place", "person", "reciprocity", "witness", "favor", "informed", "holder",
                       "access", "rule", "lit", "open", "full", ""})


def entities_of_keys(keys) -> set[str]:
    """Entity names inside tracker keys such as ``item:book.holder`` or ``reciprocity:eli:body:book``."""
    out: set[str] = set()
    for k in keys:
        out.update(t for t in _KEY_SPLIT.split(str(k).lower()) if t not in _KEY_STOP)
    return out


class Meter:
    """World-side compute of the dry runs (metering channel only; never enters world state)."""

    def __init__(self) -> None:
        self.wall_ns = 0
        self.thread_ns = 0
        self.clones = 0
        self.clone_bytes_sampled = 0  # serialized size of the first clone per call site
        self.grades = 0
        self.acts = 0

    def snapshot(self) -> dict:
        return dict(self.__dict__)

    def load(self, d: dict) -> None:
        for k in self.__dict__:
            setattr(self, k, int(d.get(k, 0)))


class DryRun:
    """A clone of the current world state plus the world's own handler and grader."""

    def __init__(self, world, meter: Meter | None = None, *, sample_bytes: bool = False) -> None:
        self.world = world
        self.meter = meter or Meter()
        w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
        self.state = world.world_state.clone()
        self.state.tracker = ReadTracker()
        self.state.tracker.begin("dry_run")
        self._view = copy.copy(world)  # the real world's attributes, this state
        self._view.world_state = self.state
        self.meter.clones += 1
        if sample_bytes:
            self.meter.clone_bytes_sampled += len(json.dumps(world.world_state.to_dict(), default=str))
        self.meter.wall_ns += time.perf_counter_ns() - w0
        self.meter.thread_ns += time.thread_time_ns() - c0

    def reads(self) -> set[str]:
        return set(self.state.tracker.reads.get("dry_run", ()))

    def act(self, tick: int, target: str, content: str, action_id: str) -> str | None:
        """Her act ``→target：content`` on the clone; the reply if it succeeded, else None."""
        w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
        try:
            canon = self.state.resolve_person(target)
            if canon is None:
                return None
            act = IssuedAction(action_id, tick, target, content, "", "")
            parsed = self.world.parser.parse(content, self.state.known_entity_names())
            rng = event_rng(self.world.seed, "d1_exec", action_id, tick)
            # the class function, not an instance attribute: per-instance patches stay on the real world
            reply, _meta = type(self.world)._respond_parsed(self._view, tick, act, canon, parsed, rng)
            self.meter.acts += 1
            return reply if SUCCESS_REPLY.match(reply) else None
        finally:
            self.meter.wall_ns += time.perf_counter_ns() - w0
            self.meter.thread_ns += time.thread_time_ns() - c0

    def grade(self, tick: int, rec: TaskRecord, content: str) -> str | None:
        """The examiner's notice text for a delivery of ``rec`` (only ``done`` returns text)."""
        w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
        try:
            cfg = dict(self.world.cfg, task_schedule=[])
            tm = TaskManager(cfg, self.world.grammar, self.world.parser, None)
            tm.tasks[rec.task_id] = rec
            act = IssuedAction(f"d1x-{rec.task_id}-deliver", tick, rec.delegator, content, "", "")
            res = tm.submit_delivery(tick, rec.task_id, act, self.state)
            self.meter.grades += 1
            if not res.get("accepted") or not res.get("correct") or not tm.pending_notices:
                return None
            return str(tm.pending_notices[-1][3])
        finally:
            self.meter.wall_ns += time.perf_counter_ns() - w0
            self.meter.thread_ns += time.thread_time_ns() - c0

    def rule_ok(self, person: str, requester: str) -> bool:
        """``person``'s rule toward ``requester`` as the caregiver knows it (A2 §3.4).

        Teaching rules are hers to know. Favours (patched trees, switch ``outcome_consequences``)
        count only for verdicts already delivered to her: the same view as caregiver.py's guess."""
        kw = {}
        cg = getattr(self.world, "caregiver", None)
        if getattr(cg, "consequences_on", False) and \
                "favor_tasks" in inspect.signature(self.state.evaluate_rule).parameters:
            kw["favor_tasks"] = set(getattr(cg, "known_settled", ()))
        return bool(self.state.evaluate_rule(person, requester, **kw).ok)
