"""Grow reusable public programs from V21.27 actions and conditional future values."""
from collections import Counter, deque
from functools import lru_cache
import json
from pathlib import Path
import sys

from ..use_time_report import module
from .means_graph import archive


def dot(v,w):
    return sum(a*b for a,b in zip(v,w,strict=True))


def frontier(candidates):
    # All four target masses are strictly positive. Equal vectors keep first witness.
    kept = {}
    for v,program in candidates:
        if any(all(a>=b for a,b in zip(u,v)) for u in kept):
            continue
        for u in list(kept):
            if all(a>=b for a,b in zip(v,u)):
                del kept[u]
        kept[v] = program
    return tuple(kept.items())


def winner(domain,weights):
    return max(domain,key=lambda item:dot(item[0],weights))


class Grow:
    def __init__(self,C,world):
        self.C = C
        self.base = C.Planner(world,'joint')
        self.targets = C.S.TARGETS
        self.width = len(C.S.CUES)
        self.compile = lru_cache(None)(self.compile)
        self.tail = lru_cache(None)(self.tail)
        self.programs = {}

    def __getattr__(self,name):
        return getattr(self.base,name)

    def tail(self,cash,pool,org):
        # Original continuation discount 9/10, uniform public cue conditional on goal.
        return tuple(9*sum(self.base.entry(cash,pool,org,m,c,1)[0] for c in self.C.S.CUES)
                     for m in self.targets)

    def compile(self,s,g,r,pool,org,k):
        scale = 10*self.width
        def candidates():
            for action,cash,reward,_,_ in self.finishes(s,g,r,pool,org):
                yield tuple(scale*reward+x for x in self.tail(cash,*action[1:])), (action,)
            for action,ss,rr,pp,oo,fee in self.options(s,g,r,pool,org,k):
                for v,rest in self.compile(ss,g,rr,pp,oo,k-1):
                    yield tuple(x-scale*fee for x in v), (action,)+rest
        return frontier(candidates())

    def select(self,context,w):
        # A retained public script survives exactly while no rival beats it.
        # Earlier tied rivals have priority, as in the archived scalar DP.
        old = self.active.get(context)
        if old is not None:
            v,script,tests = old
            if all(dot(gap,w)>=threshold for gap,threshold in tests):
                self.hits += 1
                return v,script,len(tests)+1
        options = self.compile(*context)
        v,script = winner(options,w)
        index = options.index((v,script))
        tests = tuple((tuple(a-b for a,b in zip(v,u)),int(i<index))
                      for i,(u,_) in enumerate(options) if i!=index)
        self.active[context] = v,self.programs.setdefault(script,script),tests
        return v,script,len(options)

    def reset(self, omit=None, uniform=False, erase=False):
        self.history = deque(maxlen=8)
        self.omit, self.uniform, self.erase = omit,uniform,erase
        self.rest = ()
        self.log = []
        self.active = {}
        self.hits = 0
        self.programs.clear()
        self.compile.cache_clear()
        self.tail.cache_clear()

    def solve(self,s,g,r,pool,org,k,d):
        # The original runner settles the real read and checks the actual certificate.
        if k==self.C.LIMIT:
            assert not self.rest
            t = len(self.log)
            w = tuple(1+(0 if self.uniform else self.history.count(m)+int(g==m)) for m in self.targets)
            if self.omit==t:
                w = tuple(1+self.history.count(m) for m in self.targets)
            self.history.append(g)
            context = (s,g,r,pool,org,k)
            v,program,size = self.select(context,w)
            self.rest = program
            self.log.append((context,w,v,program,size))
        elif self.erase:
            # Reconstruct from the current public state, not the discarded prefix.
            self.compile.cache_clear()
            self.programs.clear()
            self.rest = winner(self.compile(s,g,r,pool,org,k),self.log[-1][1])[1]
        action,self.rest = self.rest[0],self.rest[1:]
        return None,action


def direct(p,context,w):
    # Scalar Bellman reference. Never used by the acting body.
    @lru_cache(None)
    def solve(s,g,r,pool,org,k):
        best = None
        for a,cash,reward,_,_ in p.finishes(s,g,r,pool,org):
            score = 10*p.width*sum(w)*reward+dot(p.tail(cash,*a[1:]),w)
            if best is None or score>best[0]:
                best = score,(a,)
        for a,ss,rr,pp,oo,fee in p.options(s,g,r,pool,org,k):
            value,rest = solve(ss,g,rr,pp,oo,k-1)
            score = value-10*p.width*sum(w)*fee
            if score>best[0]:
                best = score,(a,)+rest
        return best
    result = solve(*context)
    solve.cache_clear()
    return result


def trial(C,world,seeds):
    p = Grow(C,world)
    sums = {arm:Counter() for arm in ('uniform','living')}
    counts = Counter()
    examples = {}
    for seed in seeds:
        def play(**opts):
            p.reset(**opts)
            return C.run(p,world,'joint',seed)
        old = C.run(p.base,world,'joint',seed)
        assert play(uniform=True)==old
        sums['uniform'].update(C.stats(old))
        living = play()
        sums['living'].update(C.stats(living))
        log = p.log
        counts['reuse_total'] += p.hits
        counts['programs'] += len(p.programs)
        counts['decisions'] += len(log)
        counts['compiled_states'] += p.compile.cache_info().currsize
        previous = {}
        for t,(context,w,v,program,size) in enumerate(log):
            assert direct(p,context,w)==(dot(v,w),program)
            counts['frontier_sizes_total'] += size
            counts['multi'] += int(size>1)
            if context in previous:
                j = previous[context]
                _,u,old_v,old_program,_ = log[j]
                if u!=w:
                    kind = 'reuse' if old_program==program else 'switch'
                    counts[kind] += 1
                    if kind not in examples:
                        examples[kind] = dict(seed=seed,times=[j,t],context=context,weights=[u,w],
                                              vectors=[old_v,v],programs=[old_program,program])
            previous[context] = t
        if world=='switch' and seed==27200:
            t = examples['switch']['times'][1]
            options = p.compile(*log[t][0])
            u,w = examples['switch']['weights']
            left,right = examples['switch']['vectors']
            gap = tuple(x-y for x,y in zip(left,right))
            a,b = dot(gap,u),-dot(gap,w)
            cross = tuple(b*x+a*y for x,y in zip(u,w))
            assert a>0 and b>0 and dot(left,cross)==dot(right,cross)==max(dot(v,cross) for v,_ in options)
            cut = play(omit=t)
            assert cut['rows'][:t]==living['rows'][:t]
            examples['boundary'] = dict(numerator=a,denominator=a+b,values=[v for v,_ in options],
                actual=living['rows'][t-1:t+3],without_read=cut['rows'][t-1:t+3],
                actual_stats=C.stats(living),cut_stats=C.stats(cut))
        # Omit one public goal only from the forecast; retain its task and real reads.
        for t,(context,w,v,program,_) in enumerate(log):
            less = tuple(x-int(m==context[1]) for x,m in zip(w,p.targets))
            alt,other = winner(p.compile(*context),less)
            if other==program or dot(v,w)==dot(alt,w):
                continue
            counts['strict_changes'] += 1
            if 'cut' not in examples:
                cut = play(omit=t)
                assert cut['rows'][:t]==living['rows'][:t] and cut['rows'][t]!=living['rows'][t]
                examples['cut'] = dict(seed=seed,t=t,context=context,weights=[less,w],vectors=[alt,v],
                    actual=living['rows'][t:t+3],without_read=cut['rows'][t:t+3],
                    actual_stats=C.stats(living),cut_stats=C.stats(cut))
        if seed==seeds[0]:
            assert play(erase=True)==living
            counts['erased_flow_tasks'] = len(log)
    p.base.solve.cache_clear()
    return dict(world=world,seeds=list(seeds),stats=sums,counts=counts,examples=examples)


def study():
    with archive(module) as mod:
        return [trial(mod.C,world,range(27200,27208)) for world in ('rich','scarce','switch','uniform')]


if __name__=='__main__':
    result = study()
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        json.dump(result,out,indent=2)
    for row in result:
        print(row['world'],row['counts'],row['stats'])
