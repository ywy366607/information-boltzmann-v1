"""Stage I only. Expires 2026-12-24. No world imports or access to registry."""
from collections import Counter
from itertools import product
from functools import lru_cache

ABC = "abcdefghijklmnopqrstuvwxyz0123456789"
Q = len(ABC)
WIDTHS = (4,5,6)


def route(p,x):
    if p[0]=="gather":
        _,a,b = p
        return "".join(x[(a+b*i)%len(x)] for i in range(len(x)))
    _,key,sign,start,n = p
    r = list(enumerate(x))
    for t in range(n or len(x)):
        for i in range((t+start)%2,len(x)-1,2):
            u,v = r[i],r[i+1]
            if (u[key]>v[key] if sign==1 else u[key]<v[key]):
                r[i],r[i+1] = v,u
    return "".join(v for _,v in r)


@lru_cache(None)
def kernels():
    pool = [("gather",a,b) for a,b in product(range(-3,4),repeat=2)]
    pool += [("compare",*args) for args in product((0,1),(1,-1),(0,1),(1,2,3,4,0))]
    unique = {}
    for p in pool:
        # Binary truth table identifies all selectors built of projections/min/max.
        signature = tuple(route(p,"".join(x)) for n in WIDTHS for x in product("ab",repeat=n))
        unique.setdefault(signature,p)
    return tuple(unique.values())


def affine(c,d):
    return "".join(ABC[(c+d*i)%Q] for i in range(Q))


def forecast(outside,total,k,success):
    p = (1+outside)/(2+total)
    escape = p/(p+(1-p)*(1+k))
    return 1-(1-escape)*success


class History:
    def __init__(self,kind,warm):
        self.kind,self.warm = kind,warm
        self.total = self.outside = 0
        self.count = Counter()
        self.lib = {}
        self.work = Counter()

    def finish(self,problem,learned):
        self.outside += int(not problem.h)
        self.total += 1
        if self.warm and learned and len(problem.h)==1:
            p,m = problem.h[0]
            if self.kind==3 and "?" in m:
                return
            for piece in (p,("values",m)):
                self.work["index"] += 1
                self.count[piece] += 1
                if self.kind==2:
                    # Typed closed subtree, charged in syntax nodes. Inline
                    # gather/input/a/b or affine/input/c/d, versus a one-node call.
                    size = 4 if piece[0]=="values" else len(piece)+1
                    self.work["scan_nodes"] += size
                    if piece not in self.lib and self.count[piece]*(size-1)>size+1:
                        self.lib[piece] = len(self.lib)
                        self.work["publication_nodes"] += size+1
        self.work["resident_stage_sum"] += len(self.lib if self.kind==2 else self.count)

    def call(self,macro,x):
        self.work["calls"] += 1
        piece = self.methods[macro]
        if piece[0]=="values":
            return "".join(piece[1][ABC.index(a)] for a in x)
        return route(piece,x)


class Problem:
    def __init__(self,history):
        self.past = history
        history.methods = tuple(history.lib)
        self.work = history.work
        self.h = [(p,"?"*Q) for p in kernels()]
        self.facts = {}
        self.neg = set()
        self.uses = 0
        self.opportunities = 0

    def update(self,x,y):
        if x in self.facts and self.facts[x]==y:
            return
        self.facts[x]=y
        nxt = []
        if len(y)==len(x) and set(y)<=set(ABC):
            for p,m in self.h:
                self.work["check"] += 1
                z = route(p,x)
                if self.past.kind==3:
                    out = list(m)
                    for a,b in zip(z,y):
                        i = ABC.index(a)
                        if out[i]==b:
                            continue
                        if out[i]!="?" or b in out:
                            break
                        out[i]=b
                    else:
                        if out.count("?")==1:
                            out[out.index("?")]=next(c for c in ABC if c not in out)
                        nxt.append((p,"".join(out)))
                elif "?" in m:
                    for d in range(Q):
                        self.work["solve"] += 1
                        cand = affine((ABC.index(y[0])-d*ABC.index(z[0]))%Q,d)
                        if all(cand[ABC.index(a)]==b for a,b in zip(z,y)):
                            nxt.append((p,cand))
                elif all(m[ABC.index(a)]==b for a,b in zip(z,y)):
                    nxt.append((p,m))
        self.h = [h for h in nxt if not self.excluded(*h)]

    def excluded(self,p,m):
        return any(all(m[ABC.index(a)]==b for a,b in zip(route(p,x),y)) for x,y in self.neg)

    def reject(self,x,y):
        self.neg.add((x,y))
        self.h = [(p,m) for p,m in self.h if not self.excluded(p,m)]

    def quote(self,x):
        h = self.past
        if not self.facts or not self.h:
            return None,1.
        votes = Counter()
        total = 0
        used = possible = False
        for p,m in self.h:
            self.work["predict"] += 1
            value = ("values",m)
            memory = (h.lib if h.kind==2 else h.count) if h.warm and h.kind!=3 else ()
            shared = [part for part in (p,value) if part in memory]
            possible |= bool(shared)
            use = h.warm and bool(shared)
            if use and h.kind==2 and p in h.lib:
                z = h.call(h.lib[p],x)
            else:
                z = route(p,x)
            answer = h.call(h.lib[value],z) if use and h.kind==2 and value in h.lib else "".join(m[ABC.index(a)] for a in z)
            if h.kind==3 and "?" in answer:
                fills = set()
                for piece in (h.count if h.warm else ()):
                    if piece[0]!="values":
                        continue
                    if h.warm:
                        self.work["extension_tests"] += 1
                    if (all(a=="?" or a==b for a,b in zip(m,piece[1]))
                            and not self.excluded(p,piece[1])):
                        fills.add("".join(piece[1][ABC.index(a)] for a in z))
                possible |= bool(fills)
                # Prior contributes only when it can supply new coordinates.
                if h.warm and len(fills)==1:
                    votes[next(iter(fills))] += 1
                    used = True
                total += 1
                continue
            used |= use
            weight = 1+len(shared) if use and h.kind!=3 else 1
            votes[answer] += weight
            total += weight
        self.opportunities += int(possible)
        self.uses += int(used)
        if not votes:
            return None,1.
        best = max(votes,key=votes.get)
        risk = forecast(h.outside,h.total,len(self.facts),votes[best]/total)
        return (best if risk<=.25 else None),risk
