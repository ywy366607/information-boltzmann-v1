"""Public receipts constrain a shared decision diagram, not columns of explanations."""
from functools import lru_cache
from itertools import permutations


class Diagram:
    # Each layer labels one occurrence. Edges point to compatible older histories.
    # 0 = impossible, 1 = empty history. Identical continuations share one node.
    def __init__(self):
        self.nodes = [(),()]
        self.count = [0,1]
        self.index = {}
        self.combine = lru_cache(None)(self.combine)
        self.restrict = lru_cache(None)(self.restrict)

    def node(self,edges):
        key = tuple(sorted((z,x) for z,x in edges if x))
        if not key:
            return 0
        if key not in self.index:
            self.index[key] = len(self.nodes)
            self.nodes.append(key)
            self.count.append(sum(self.count[x] for _,x in key))
        return self.index[key]

    def combine(self,a,b,op):
        if a==b:
            return 0 if op=='-' else a
        if not a or not b:
            return (a or b) if op=='|' else a if op=='-' else 0
        left,right = dict(self.nodes[a]),dict(self.nodes[b])
        return self.node((z,self.combine(left.get(z,0),right.get(z,0),op))
                         for z in left.keys()|right.keys())

    def restrict(self,root,age,label):
        if not age:
            return self.node((z,x) for z,x in self.nodes[root] if z==label)
        return self.node((z,self.restrict(x,age-1,label)) for z,x in self.nodes[root])


class LocalRelations:
    def __init__(self,initial):
        self.events = [(-i-1,s,()) for i,s in enumerate(initial)]
        self.limit = len(initial)
        self.reopens = self.reused = 0
        self.views = {}
        self.rebuild()

    def rebuild(self):
        self.diagram = Diagram()
        self.buckets = {(0,0,0):1}
        self.prefix = []
        self.root = 1
        return all(self.extend(event) for event in self.events)

    @property
    def width(self):
        return self.diagram.count[self.root]

    def values(self,h):
        if h not in self.memo:
            age,slot = self.positions[h]
            self.memo[h] = {z:m for z in range(slot,3*self.limit,3)
                            if (m:=self.diagram.restrict(self.root,age,z))}
        return self.memo[h]

    def outputs(self,x,y):
        join = self.diagram.combine
        def same(query,h):
            result = 0
            for z,m in self.values(h).items():
                result = join(result,join(query.get(z,0),m,'&'),'|')
            return result
        result = {}
        for h,_,pair in self.prefix:
            if not pair:
                continue
            left = same(x,pair[0])
            if not left:
                continue
            support = join(left,same(y,pair[1]),'&')
            if support:
                for z,m in self.values(h).items():
                    if (part:=join(support,m,'&')):
                        result[z] = join(result.get(z,0),part,'|')
        return result

    def extend(self,event):
        h,slot,parents = event
        d = self.diagram
        forced = self.outputs(*(self.values(i) for i in parents)) if parents else {}
        free = self.root
        for m in forced.values():
            free = d.combine(free,m,'-')
        next_buckets = {}
        for sizes,history in self.buckets.items():
            n = sizes[slot]
            for i in range(n+int(sum(sizes)<self.limit)):
                z = slot+3*i
                part = d.combine(history,d.combine(free,forced.get(z,0),'|'),'&')
                if part:
                    key = tuple(k+int(j==slot and i==n) for j,k in enumerate(sizes))
                    child = d.node([(z,part)])
                    next_buckets[key] = d.combine(next_buckets.get(key,0),child,'|')
        if not next_buckets:
            return False
        self.buckets = next_buckets
        self.root = 0
        for m in self.buckets.values():
            self.root = d.combine(self.root,m,'|')
        self.prefix.append(event)
        self.positions = {i:(age,s) for age,(i,s,_) in enumerate(reversed(self.prefix))}
        self.memo = {}
        return True

    def observe(self,t,slot,parents):
        self.views.clear()
        self.events.append((t,slot,parents))
        if not self.extend(self.events[-1]):
            self.reopens += 1
            while self.limit<len(self.events):
                self.limit += 1
                if self.rebuild():
                    return
            raise ValueError('incompatible receipts')

    def representative(self,node,handles):
        labels,rules = {},{}
        mass = self.diagram.count[node]
        for h,_,_ in reversed(self.prefix):
            labels[h],node = self.diagram.nodes[node][0]
        for h,_,pair in self.prefix:
            if pair:
                rules[tuple(labels[i] for i in pair)] = labels[h]
        return {h:labels[h] for h in handles},rules,mass

    def groups(self,handles,planning):
        key = handles,planning
        if key in self.views:
            self.reused += 1
            return self.views[key]
        join = self.diagram.combine
        live = [self.values(h) for h in handles]
        queries = [self.outputs(a,b) for a,b in permutations(live,2)]
        if planning:
            for result in queries[:]:
                if result:
                    for other in live:
                        queries.extend((self.outputs(result,other),self.outputs(other,result)))
        groups = [self.root]
        for row in queries:
            for slot in range(3):
                yes = 0
                for z,m in row.items():
                    if z%3==slot:
                        yes = join(yes,m,'|')
                if yes and yes!=self.root:
                    groups = [v for m in groups for op in ('&','-') if (v:=join(m,yes,op))]
        self.views[key] = tuple(self.representative(m,handles) for m in groups)
        return self.views[key]
