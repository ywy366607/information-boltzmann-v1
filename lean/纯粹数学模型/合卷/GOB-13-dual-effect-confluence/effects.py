"""Shared backward effects, exact for fixed finite marked policy trees.
Cache is disposable execution data, never a likelihood or historical obligation.
All keys use immutable node identity, including version-specific scratch nodes.
"""
from compact_plan import *
from collections import OrderedDict

class EffectCache:
    def __init__(self,cap=64,admission='lru'):
        assert cap>=0 and admission in ('lru','second')
        self.cap=cap;self.admission=admission;self.data=OrderedDict();self.ghost=OrderedDict()
        self.hit=self.miss=self.admit=self.evict=self.prune=self.peak=self.peak_bytes=self.rent_steps=0
        self.builds=self.dots=0
    def start(self,models):
        active={n for g in models for n in g.nodes}
        for store in (self.data,self.ghost):
            for k in tuple(store):
                if any(n not in active for n in k[1] if n is not None):
                    del store[k];self.prune+=1
    def get(self,key,fn,st):
        if key in self.data:
            self.hit+=1;self.data.move_to_end(key);return self.data[key]
        self.miss+=1;self.builds+=1;st.work+=1
        v=np.asarray(fn(),dtype=float);v.flags.writeable=False
        if not self.cap:return v
        if self.admission=='second' and key not in self.ghost:
            self.ghost[key]=None
            if len(self.ghost)>self.cap:self.ghost.popitem(last=False)
            return v
        self.ghost.pop(key,None)
        if len(self.data)>=self.cap:self.data.popitem(last=False);self.evict+=1
        self.data[key]=v;self.admit+=1
        self.peak=max(self.peak,len(self.data));self.peak_bytes=max(self.peak_bytes,sum(x.nbytes for x in self.data.values()))
        assert len(self.data)<=self.cap and len(self.ghost)<=self.cap
        return v
    def leaf(self,n,target,a,st):
        return self.get(('leaf',(n,),target,a),lambda:REWARD*n.L[target].sum(axis=1)-COST[a],st)
    def branch(self,n,e,l,target,a,st):
        return self.get(('branch',(n,l),e,target,a),lambda:n.L[e]@self.leaf(l,target,a,st),st)
    def dot(self,x,v,st):
        self.dots+=1;st.work+=1/len(x);return float(x@v)
    def finish(self):self.rent_steps+=len(self.data)
    def stats(self):return {k:getattr(self,k) for k in ('cap','admission','hit','miss','admit','evict','prune','peak','peak_bytes','rent_steps','builds','dots')}

def contribution(b,models,target,menu,st,cache):
    n=len(models[0].nodes);nodes=[g.nodes for g in models];mass=float(b.sum());direct=np.zeros(n);branch=np.zeros((len(menu),2,n))
    for a in range(n):
        for k,x in aggregate(b,[v[a] for v in nodes],st).items():
            direct[a]+=cache.dot(x,cache.leaf(k,target,a,st),st)
    for j,p in enumerate(menu):
        for a in range(n):
            for (k,l),x in aggregate(b,[(v[p],v[a]) for v in nodes],st).items():
                st.pairs+=1
                for e in (0,1):branch[j,e,a]+=cache.dot(x,cache.branch(k,e,l,target,a,st),st)
    return np.concatenate([direct,*[(v[0,:,None]+v[1,None,:]-COST[p]*mass).ravel() for p,v in zip(menu,branch)]])

# A policy is ('goal',action,target) or ('probe',action,child0,child1).
# No hidden-model-specific optimizing inside the tree: the same public policy
# is evaluated for every model, then mixed with the joint belief.
def signature(nodes,t):
    if t[0]=='goal':return (nodes[t[1]],)
    return (nodes[t[1]],)+signature(nodes,t[2])+signature(nodes,t[3])

def effect_tree(nodes,tree,cache,st):
    if tree[0]=='goal':_,a,y=tree;return cache.leaf(nodes[a],y,a,st)
    tag,a,c0,c1=tree;assert tag=='probe'
    children=(c0,c1)
    # Key uses only the node identities actually visited, ordered by program.
    def calculate():
        # count two matrix-vector products for the two marks, not just one
        st.work+=1;cache.builds+=1
        return sum(nodes[a].L[e]@effect_tree(nodes,c,cache,st) for e,c in enumerate(children))-COST[a]
    return cache.get(('tree',signature(nodes,tree),tree),calculate,st)

def tree_value(b,models,tree,cache):
    st=Stats();total=0.
    groups={}
    for x,g in zip(b,models):
        k=signature(g.nodes,tree)
        if k in groups:groups[k][0][:]+=x;st.additions+=len(x)
        else:groups[k]=(x.copy(),g.nodes)
    for x,nodes in groups.values():total+=cache.dot(x,effect_tree(nodes,tree,cache,st),st)
    return total,st.work
