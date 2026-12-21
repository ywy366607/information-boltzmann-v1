"""Public level 2. Expires 2026-12-24. Receipts and verdicts only."""
from collections import deque
from importlib import import_module
import json
from .material import History,Problem,ABC,WIDTHS,route

seed = import_module("experiments.20261221-seed-arms.s1")
practice = import_module("experiments.20261221-seed-arms.information_trial")


class Online(seed.Inquiry):
    def __init__(self,formation):
        super().__init__(formation)
        self.contract = seed.key("bijection",formation)
        self.reset()

    def reset(self):
        self.cursor = 0
        self.objects = {}
        self.windows = {}
        self.solved = set()

    def _settle(self,target,event,proposal):
        # Update only from bound receipt rows, including after a restore.
        self.audit["checked_proposals"] += 1

    def _refresh(self):
        for rid,p,data in self.s.db.execute(
                "SELECT rowid,port,result FROM receipts WHERE rowid>? ORDER BY rowid",(self.cursor,)):
            self.cursor = rid
            v = json.loads(data)["value"]
            ok = True
            if p.startswith("p."):
                x,y = v["input"],v["answer"]
            else:
                a = v["assertion"]
                p = a.get("source")
                if not p or v["verdict"] is None:
                    continue
                x,y,ok = a["x"],a["submitted"],v["verdict"]
            if len(x) not in WIDTHS or not set(x)<=set(ABC):
                continue
            if p not in self.objects:
                h = History(3,self.formation=="full")
                h.work = self.audit
                self.objects[p] = Problem(h)
                self.windows[p] = deque(maxlen=5)
            obj = self.objects[p]
            if "assertion" in v:
                w = self.windows[p]
                w.append(bool(ok and a.get("route") and x not in obj.facts))
                if len(w)==5 and sum(w)>=4:
                    self.solved.add(p)
            if ok:
                obj.update(x,y)
            else:
                obj.reject(x,y)
        self.audit["resident"] += sum(len(o.h) for o in self.objects.values())

    def observe(self,obs):
        updates = super().observe(obs)
        if updates:
            self._refresh()
        return updates

    def infer(self,port,query,*,panel=()):
        self._refresh()
        target = seed.key("p.",port)
        obj = self.objects.get(target)
        if not obj or not obj.h or len(query) not in WIDTHS or not set(query)<=set(ABC):
            return dict(status="unsupported")
        sources = {}
        hist = obj.past
        hist.count.clear()
        hist.total = hist.outside = 0
        for p,o in self.objects.items():
            if p==target:
                break
            hist.total += 1
            hist.outside += int(not o.h)
            if p in self.solved and len(o.h)==1:
                m = o.h[0][1]
                if "?" not in m:
                    self.audit["certified"] += 1
                    if hist.warm:
                        sources.setdefault(m,p)
                        hist.count[("values",m)] += 1
        if panel:
            # Project only resolved effects into the finite practice panel.
            effects = set()
            ready = True
            for x in panel:
                if obj.quote(x)[0] is None:
                    ready = False
            for kernel,m in obj.h:
                row = tuple("".join(m[ABC.index(a)] for a in route(kernel,x)) for x in panel)
                if "?" in "".join(row):
                    return dict(status="unsupported")
                effects.add(row)
            return dict(status="forecast",effects=tuple(sorted(effects)),ready=ready,
                        fresh=tuple(x not in obj.facts for x in panel))
        before = obj.uses
        answer,risk = obj.quote(query)
        self.audit["risk_sum"] += risk
        self.audit["quotes"] += 1
        if answer is None:
            return dict(status="unknown")
        donors = set()
        if obj.uses>before:
            for kernel,m in obj.h:
                z = route(kernel,query)
                if not any(m[ABC.index(a)]=="?" for a in z):
                    continue
                for full,p in sources.items():
                    if (all(a=="?" or a==b for a,b in zip(m,full))
                            and not obj.excluded(kernel,full)
                            and "".join(full[ABC.index(a)] for a in z)==answer):
                        donors.add(p)
        self.audit["reused"] += int(bool(donors))
        return dict(status="candidate",answer=answer,path=tuple(sorted(donors)) or (target,))


class BoundPractice(practice.JointPractice):
    def hit_rate(self,name):
        # S0 cannot override the abstention of the joint answer quote.
        return 0.


class Correspondence(seed.S1):
    def __init__(self,formation,seed,device="cuda"):
        self.base = BoundPractice(seed=seed,device=device)
        self.uses_cuda = self.base.uses_cuda
        self.inquiry = Online(formation)
        self.env = None

    def restore(self,path):
        super().restore(path)
        self.inquiry.reset()
        self.inquiry._refresh()
