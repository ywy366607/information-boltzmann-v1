"""Task-first planning over a finite prior, with a paid action/observation loop."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

RESET = "<sandbox-reset>"
RESET_OBS = "<sandbox-reset-ok>"

@dataclass(frozen=True)
class Reading:
    label: str
    payload: str | None = None

@dataclass
class Outcome:
    status: str
    paid: int
    started: int
    trace: list
    reading: Reading | None = None
    node_count: int = 0

class CapReached(Exception): pass
class Finished(Exception):
    def __init__(self, reading):
        self.reading = reading

class Sandbox:
    def __init__(self, alphabet, open_session, cap, goal):
        self.alphabet = tuple(alphabet)
        self._open = open_session
        self.cap = cap
        self.goal = goal
        self.cost = 0
        self.sessions = 0
        self.step_in_session = None
        self.events = []

    def pay(self):
        if self.cost + 1 > self.cap:
            raise CapReached
        self.cost += 1

    def start(self):
        self.pay()
        self.step_in_session = self._open()
        self.sessions += 1

    def act(self, symbol):
        # Validate before opening a session or charging/invoking the host.
        if symbol != RESET and symbol not in self.alphabet:
            raise ValueError("outside the sandbox capability scope")
        if symbol == RESET:
            self.start()
            self.events.append((symbol,RESET_OBS))
            return RESET_OBS
        if self.step_in_session is None:
            raise ValueError("no active scoped session")
        self.pay()
        reply = self.step_in_session(symbol)
        self.events.append((symbol,reply.label))
        if reply.label == self.goal and reply.payload is not None:
            raise Finished(reply)
        return reply.label

class MinimaxGoal:
    def __init__(self, models, alphabet, goal):
        self.models = tuple(models)
        self.alphabet = tuple(alphabet)
        self.goal = goal
        assert all(m.alphabet == self.alphabet for m in self.models)
        self.max_remaining = 0

    def start_states(self):
        return tuple((i,m.start) for i,m in enumerate(self.models))

    @lru_cache
    def partition(self, belief, act):
        group = defaultdict(list)
        for i,q in belief:
            m = self.models[i]
            next_q, obs = (m.start,RESET_OBS) if act == RESET else m.edge[q,act]
            group[obs].append((i,next_q))
        return {obs: tuple(qs) for obs, qs in group.items()}

    @lru_cache
    def plan(self, belief, left):
        # Returns (exact finite-model worst remaining charge, first move).
        # No success from belief alone: the target must actually be read.
        if not belief or left < 1:
            return None
        best = None
        for act in (*self.alphabet,RESET):
            groups = self.partition(belief,act)
            if len(groups) == 1 and groups.get(next(iter(groups))) == belief and self.goal not in groups:
                continue
            limits = [0]
            for obs,b2 in groups.items():
                if obs == self.goal:
                    continue
                tail = self.plan(b2,left-1)
                if tail is None:
                    break
                limits.append(tail[0])
            else:
                candidate = (1+max(limits),act)
                if best is None or candidate < best:
                    best = candidate
        return best

    def run(self, sandbox, horizon):
        if sandbox.goal != self.goal:
            raise ValueError("unmatched goal")
        b = self.start_states()
        nodes_before = self.plan.cache_info().misses
        def result(status, reading=None):
            return Outcome(status,sandbox.cost,sandbox.sessions,sandbox.events.copy(),reading,
                           self.plan.cache_info().misses-nodes_before)
        # Charge the opening session only if a contingent plan exists.
        initial = next((x for n in range(1,min(horizon,sandbox.cap-1)+1) if (x := self.plan(b,n)) is not None),None)
        if initial is None:
            return result("defer:no-certified-plan")
        sandbox.start()
        remaining = initial[0]
        while True:
            choice = self.plan(b,min(remaining,sandbox.cap-sandbox.cost))
            if choice is None:
                return result("defer:budget-or-stalled")
            bound, act = choice
            remaining = bound - 1
            try:
                obs = sandbox.act(act)
            except CapReached:
                return result("defer:budget")
            except Finished as complete:
                return result("success",complete.reading)
            # An observed goal label without its actual payload is not success.
            if obs == self.goal:
                return result("defer:missing-goal-payload")
            b = self.partition(b,act).get(obs,())
            if not b:
                return result("defer:model-mismatch")

@dataclass(frozen=True)
class CompiledPolicy:
    start: int
    nodes: tuple
    goal: str
    bound: int

    def run(self, sandbox):
        if sandbox.goal != self.goal:
            raise ValueError("unmatched goal")
        def done(status, reading=None):
            return Outcome(status,sandbox.cost,sandbox.sessions,sandbox.events.copy(),reading)
        if sandbox.cap-sandbox.cost < 1+self.bound:
            return done("defer:no-certified-plan")
        sandbox.start()
        i=self.start
        while True:
            action, dest=self.nodes[i]
            try:
                obs=sandbox.act(action)
            except Finished as e:
                return done("success",e.reading)
            except CapReached:
                return done("defer:budget")
            if obs == self.goal:
                return done("defer:missing-goal-payload")
            if obs not in dest:
                return done("defer:model-mismatch")
            i=dest[obs]

def compile_policy(planner, cap):
    root = planner.start_states()
    start = next((p for n in range(1,cap+1) if (p := planner.plan(root,n)) is not None),None)
    if start is None:
        return None
    index,nodes={},[]
    def emit(belief, left):
        if (belief,left) in index:
            return index[belief,left]
        bound,action=planner.plan(belief,left)
        i=len(nodes)
        index[belief,left]=i
        nodes.append(None)
        dest={}
        for obs,b2 in planner.partition(belief,action).items():
            if obs != planner.goal:
                dest[obs]=emit(b2,bound-1)
        nodes[i]=(action,dest)
        return i
    j=emit(root,start[0])
    return CompiledPolicy(j,tuple(nodes),planner.goal,start[0])
