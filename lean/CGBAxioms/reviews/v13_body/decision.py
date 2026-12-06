"""Exact finite task decisions. The simulator is not an external executor."""
from dataclasses import dataclass, replace
from functools import lru_cache
from fractions import Fraction

TOOLS=("catalogue","read:A","read:B")
ACTIONS=("answer:A","answer:B","defer",*TOOLS,"ask")
OBS={
 "catalogue":("hint:A","hint:B","no-hint"),
 "read:A":("doc:A","missing"),
 "read:B":("doc:B","missing"),
 "ask":("intent:A","intent:B","declined"),
}
RECEIPTS=("doc:A","doc:B")

@dataclass(frozen=True)
class World:
    target: str
    catalog: bool
    readable_a: bool
    readable_b: bool
    responds: bool
    weight: int

    def predict(self,a):
        if a=="catalogue":
            return f"hint:{self.target}" if self.catalog else "no-hint"
        if a=="ask":
            return f"intent:{self.target}" if self.responds else "declined"
        if a=="read:A":
            return "doc:A" if self.readable_a else "missing"
        if a=="read:B":
            return "doc:B" if self.readable_b else "missing"
        raise ValueError("not an information action")

@dataclass(frozen=True)
class State:
    belief: tuple[int,...]
    remaining: tuple[str,...]
    seen: tuple[str,...]

class Problem:
    def __init__(self, worlds, prices, defer_penalty, allowed):
        self.worlds=tuple(worlds)
        self.prices=dict(prices)
        self.defer_penalty=defer_penalty
        self.allowed=tuple(a for a in (*TOOLS,"ask") if a in allowed)
        assert len(self.worlds)>0 and all(w.weight>0 for w in worlds)
        assert all(self.prices[a]>0 for a in self.allowed)
        self.initial=State(tuple(range(len(worlds))), self.allowed, ())

    def proved_answer(self,state):
        targets={self.worlds[i].target for i in state.belief}
        if len(targets)==1:
            t=next(iter(targets))
            if f"doc:{t}" in state.seen:
                return f"answer:{t}"
        return None

    def evidence(self,state,a,obs):
        if a not in state.remaining or obs not in OBS[a]:
            return None
        b=tuple(i for i in state.belief if self.worlds[i].predict(a)==obs)
        if not b:
            return None
        seen=state.seen
        if obs in RECEIPTS:
            seen=tuple(sorted(set((*seen,obs))))
        return State(b,tuple(x for x in state.remaining if x!=a),seen)

    def groups(self,state,a):
        return tuple(x for x in OBS[a] if self.evidence(state,a,x) is not None)

    def mass(self,state):
        return sum(self.worlds[i].weight for i in state.belief)

    @lru_cache
    def decide(self,state):
        proof=self.proved_answer(state)
        if proof:
            return Fraction(0),proof
        best=(Fraction(self.defer_penalty),"defer")
        for a in state.remaining:
            score=Fraction(self.prices[a])
            for obs in self.groups(state,a):
                ch=self.evidence(state,a,obs)
                score += Fraction(self.mass(ch),self.mass(state))*self.decide(ch)[0]
            # Prefer not interrupting or executing on an exact tie.
            if score<best[0]:
                best=(score,a)
        return best

    def all_consistent_states(self):
        seen=set()
        def go(s):
            if s not in seen:
                seen.add(s)
                for a in s.remaining:
                    for o in self.groups(s,a):
                        go(self.evidence(s,a,o))
        go(self.initial)
        return seen

def pick(problem,mode,state):
    if mode=="ask-first" and "ask" in state.remaining:
        # Strong ask-first baseline also stops if an answer is already proved.
        return problem.proved_answer(state) or "ask"
    return problem.decide(state)[1]

def run(problem, actual, docs, mode, proposer=None):
    s=problem.initial
    receipts={}
    trace=[]
    cost=0
    while True:
        action=proposer(s) if proposer else pick(problem,mode,s)
        if action=="defer":
            return dict(outcome="defer",cost=cost+problem.defer_penalty,interaction=cost,trace=trace)
        if action.startswith("answer:"):
            doc=action.split(":")[1]
            if problem.proved_answer(s)!=action or doc not in receipts or doc!=actual.target:
                raise AssertionError("prediction masqueraded as verified answer")
            if receipts[doc]!=docs[doc]:
                raise AssertionError("incorrect document payload")
            return dict(outcome="solved",cost=cost,interaction=cost,trace=trace)
        assert action in s.remaining
        cost+=problem.prices[action]
        option=actual.predict(action)
        if option in RECEIPTS:
            doc=option.split(":")[1]
            receipts[doc]=docs[doc]
        trace.append((action,option))
        s=problem.evidence(s,action,option)
        if s is None:
            return dict(outcome="defer:different-model",cost=cost+problem.defer_penalty,interaction=cost,trace=trace)

class WeightPolicy:
    """Train-free exact finite compilation to a two-layer integer network.

    First layer: a threshold unit for a discrete state signature in bits;
    second layer: route that signature's activation to its proposal class.
    All-zero or ambiguous logits mean defer rather than an arbitrary argmax.
    """
    def __init__(self, problem):
        self.n_worlds=len(problem.worlds)
        states=sorted(problem.all_consistent_states(),key=lambda s:(s.belief,s.remaining,s.seen))
        table=[]
        for s in states:
            bits=self.encode(s)
            # Dot product - ones is minus Hamming distance.
            first=tuple(1 if b else -1 for b in bits)
            bias=-sum(bits)
            output=ACTIONS.index(problem.decide(s)[1])
            table.append((first,bias,output))
        assert len({row[0] for row in table})==len(table)
        self.layers=tuple(table)

    def encode(self,s):
        return tuple(int(x in s.belief) for x in range(self.n_worlds)) + tuple(
             int(a in s.remaining) for a in (*TOOLS,"ask")) + tuple(
             int(o in s.seen) for o in RECEIPTS)

    def call_bits(self,bits):
        if len(bits)!=self.n_worlds+6 or any(b not in (0,1) for b in bits):
            return "defer"
        logits=[0]*len(ACTIONS)
        for first,bias,output in self.layers:
            if bias+sum(w*b for w,b in zip(first,bits))>=0:
                logits[output]+=1
        return ACTIONS[logits.index(1)] if sum(logits)==1 else "defer"

    def __call__(self,s):
        if any(type(x) is not int or not 0<=x<self.n_worlds for x in s.belief):
            return "defer"
        if len(set(s.remaining))!=len(s.remaining) or any(a not in (*TOOLS,"ask") for a in s.remaining):
            return "defer"
        if len(set(s.seen))!=len(s.seen) or any(o not in RECEIPTS for o in s.seen):
            return "defer"
        return self.call_bits(self.encode(s))
