"""B, public preflight only. Expires 2026-12-24. No registry or course input."""
from importlib import import_module
from itertools import product
import json

seed = import_module("experiments.20261221-seed-arms.s1")
practice = import_module("experiments.20261221-seed-arms.information_trial")
ABC = practice._ALNUM
Q = len(ABC)


def apply(g, x):
    a, b, c, d = g
    return "".join(ABC[(c + d*ABC.index(x[(a+b*j) % len(x)])) % Q] for j in range(len(x)))


def compose(g, h):
    a, b, c, d = g
    e, f, i, j = h
    return a+b*e, b*f, (i+j*c) % Q, j*d % Q


def effect(g):
    a, b, c, d = g
    return tuple((a % n, b % n) for n in (4,5,6)), c, d


class Coordinate(seed.Inquiry):
    """Rebuild certificates from actual receipts; no second persistent evidence store."""
    def __init__(self, formation):
        super().__init__(formation)
        self.contract = seed.key("coordinate.", formation)
        self.facts = {}
        self.laws = {}
        self.cursor = 0

    def _settle(self, target, event, proposal):
        # The native receipt already holds the proposal; revalidate in _refresh.
        self.audit["proposal_checked"] += 1

    def _match(self, g, facts):
        for x, y, ok in facts:
            self.audit["tests"] += 1
            if (apply(g,x)==y) != ok:
                return False
        return True

    def _fit(self, facts):
        positive = {x:y for x,y,ok in facts if ok}
        if not positive or any(len(x)!=len(y) or not set(y)<=set(ABC) for x,y in positive.items()):
            return {}
        x,y = next(iter(positive.items()))
        out = {}
        # Solve the constant coefficient from the first observed coordinate.
        for a,b in product(range(-3,4), repeat=2):
            i = ABC.index(x[a%len(x)])
            for d in range(Q):
                c = (ABC.index(y[0])-d*i) % Q
                g = a,b,c,d
                self.audit["fits"] += 1
                if self._match(g,facts):
                    out.setdefault(effect(g),g)
        return out

    def _refresh(self):
        changed = {}
        for rid,port,data in self.s.db.execute(
                "SELECT rowid,port,result FROM receipts WHERE rowid>? ORDER BY rowid",(self.cursor,)):
            self.cursor = rid
            v = json.loads(data)["value"]
            if port.startswith("p."):
                x,y,ok = v["input"],v["answer"],True
            else:
                claim = v["assertion"]
                port = claim.get("source")
                if not port or v["verdict"] is None:
                    continue
                x,y,ok = claim["x"],claim["submitted"],v["verdict"]
            if len(x) in (4,5,6) and set(x)<=set(ABC):
                self.facts.setdefault(port,[]).append((x,y,ok))
                changed[port] = True
        for port in changed:
            facts = self.facts[port]
            if port in self.laws:
                self.laws[port] = {k:g for k,g in self.laws[port].items() if self._match(g,facts)}
            else:
                self.laws[port] = self._fit(facts)
        self.audit["resident_laws"] += sum(map(len,self.laws.values()))

    def _prior(self, target, facts):
        if self.formation=="cut":
            return {}
        prior = {}
        for p, laws in self.laws.items():
            if p!=target and len(laws)==1 and len({x for x,_,ok in self.facts[p] if ok})>=2:
                prior.setdefault(next(iter(laws)),(p,next(iter(laws.values()))))
        paths = {}
        for length in (1,2):
            for route in product(prior.values(),repeat=length):
                self.audit["words"] += 1
                g = route[0][1] if length==1 else compose(route[0][1],route[1][1])
                if self._match(g,facts):
                    paths.setdefault(effect(g),(g,tuple(p for p,_ in route)))
        return paths

    def infer(self, port, query, *, panel=()):
        self._refresh()
        p = seed.key("p.",port)
        facts = self.facts.get(p,[])
        seen = {x for x,_,ok in facts if ok}
        uses = panel or (query,)
        if not seen or any(len(x) not in (4,5,6) or not set(x)<=set(ABC) for x in uses):
            return dict(status="unsupported")
        ready = len(seen)>=2
        choices = {}
        if not ready:
            choices = self._prior(p,facts)
        if not choices and (ready or panel):
            choices = {k:(g,(p,)) for k,g in self.laws[p].items()}
        answers = {}
        for g,route in choices.values():
            self.audit["reads"] += len(uses)
            answers.setdefault(tuple(apply(g,x) for x in uses),route)
        if panel:
            return dict(status="forecast",effects=tuple(answers),ready=ready or
                        any(r!=(p,) for r in answers.values()),fresh=tuple(x not in seen for x in uses))
        if query in seen or len(answers)!=1:
            return dict(status="unknown",alternatives=[a[0] for a in answers])
        (answer,),route = next(iter(answers.items()))
        if not ready:
            self.audit["transfer_"+str(len(route))] += 1
        return dict(status="candidate",answer=answer,path=route)


class B(seed.S1):
    def __init__(self, formation, seed, device="cuda"):
        self.base = practice.JointPractice(seed=seed,device=device)
        self.uses_cuda = self.base.uses_cuda
        self.inquiry = Coordinate(formation)
        self.env = None

    def restore(self,path):
        super().restore(path)
        self.inquiry.cursor = 0
        self.inquiry.facts.clear()
        self.inquiry.laws.clear()
