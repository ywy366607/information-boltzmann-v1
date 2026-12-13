"""Share forward execution on the facts read by the next public decision."""
from collections import Counter
from itertools import permutations


class Trails:
    def __init__(self,initial):
        self.events = [(-i-1,s,()) for i,s in enumerate(initial)]
        self.limit = len(initial)
        self.reopens = 0
        self.views = {}
        self.reused = 0
        self.reset()
        for event in self.events:
            self.extend(*event)

    def reset(self):
        self.width = 1
        self.labels = {}
        self.rules = {}
        self.sizes = {(0,0,0):1}

    def outputs(self,x,y):
        out = {}
        for a,ma in x.items():
            for b,mb in y.items():
                for z,mask in self.rules.get((a,b),{}).items():
                    support = ma & mb & mask
                    if support:
                        out[z] = out.get(z,0) | support
        return out

    def extend(self,h,slot,parents):
        pair = tuple(self.labels[i] for i in parents)
        forced = self.outputs(*pair) if pair else {}
        unknown = ((1<<self.width)-1) ^ sum(forced.values())
        sizes = Counter()
        choices = Counter()
        for counts,mask in self.sizes.items():
            n = counts[slot]
            for i in range(n+int(sum(counts)<self.limit)):
                z = 3*i+slot
                possible = mask & (unknown|forced.get(z,0))
                if possible:
                    choices[z] |= possible
        if not choices:
            return False
        # One destination column per compatible (prior column, public result class).
        blocks = []
        width = 0
        for z,mask in choices.items():
            blocks.append((z,mask,width))
            width += mask.bit_count()
        cache = {}
        def pack(mask,allowed,offset):
            key = mask & allowed,allowed
            if key not in cache:
                value = 0
                left = key[0]
                while left:
                    bit = left & -left
                    value |= 1 << ((bit-1)&allowed).bit_count()
                    left -= bit
                cache[key] = value
            return cache[key]<<offset
        def carry(row):
            return {a:v for a,m in row.items() if (v:=sum(pack(m,b,k) for _,b,k in blocks))}
        for counts,mask in self.sizes.items():
            for z,b,k in blocks:
                mass = pack(mask,b,k)
                if mass:
                    updated = list(counts)
                    updated[slot] = max(updated[slot],z//3+1)
                    sizes[tuple(updated)] |= mass
        self.sizes,self.width = sizes,width
        self.labels = {i:carry(row) for i,row in self.labels.items()}
        self.rules = {key:r for key,row in self.rules.items() if (r:=carry(row))}
        self.labels[h] = {z:((1<<b.bit_count())-1)<<k for z,b,k in blocks}
        if parents:
            x,y = (self.labels[i] for i in parents)
            for a,ma in x.items():
                for b,mb in y.items():
                    for z,mz in self.labels[h].items():
                        if (m:=ma & mb & mz):
                            row = self.rules.setdefault((a,b),{})
                            row[z] = row.get(z,0)|m
        return True

    def observe(self,t,slot,parents):
        self.views.clear()
        self.events.append((t,slot,parents))
        if self.extend(t,slot,parents):
            return
        self.reopens += 1
        while self.limit<len(self.events):
            self.limit += 1
            self.reset()
            if all(self.extend(*e) for e in self.events):
                return
        raise ValueError('incompatible ordered receipts')

    def groups(self,handles,planning):
        key = handles,planning
        if key not in self.views:
            self.views[key] = tuple(self.project(handles,planning))
        else:
            self.reused += 1
        return self.views[key]

    def project(self,handles,planning):
        # The next choice reads applications of live pairs. Its repair appraisal
        # can additionally read a result paired with one remaining instance.
        live = [self.labels[h] for h in handles]
        queries = [self.outputs(a,b) for a,b in permutations(live,2)]
        if planning:
            for result in queries[:]:
                for other in live:
                    queries.extend((self.outputs(result,other),self.outputs(other,result)))
        groups = [(1<<self.width)-1]
        for query in queries:
            for slot in range(3):
                yes = sum(v for k,v in query.items() if k%3==slot)
                if yes:
                    groups = [v for m in groups for v in (m&yes,m&~yes) if v]
        for support in groups:
            bit = support & -support
            labels = {h:next(z for z,m in self.labels[h].items() if m&bit) for h in handles}
            rules = {k:z for k,row in self.rules.items() for z,m in row.items() if m&bit}
            yield labels,rules,support.bit_count()
