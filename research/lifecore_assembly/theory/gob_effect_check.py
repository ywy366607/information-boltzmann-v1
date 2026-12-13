"""Actual GOB-13 archive: replace effect contraction, compare same 2424 public trees.
The model birth and original tree enumeration are inherited inputs, not learned here.
Separate process prevents historical modules named algebra from colliding.
"""
import sys,json
from pathlib import Path
from functools import lru_cache
from material import Map
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'oracle'/'gob13'))
from tree_witness import ReopenBody,load,np,norm,EffectCache,tree_value,trees,forward,REWARD,COST
rng=np.random.default_rng(741);count=0;max_old=max_forward=max_row=0.;out=[]
for seed in (11,22,33):
    g=ReopenBody(load(seed),'linked');g.birth_closure();ports=(2,3);Q=np.array([x.Q for x in g.models]);models=g.models
    X=tuple(np.ndindex(g.b.shape));maps={}
    for a in ports:
        rows={x:{(e,(x[0],j)):float(Q[x[0],a,e,x[1],j]) for e in (0,1) for j in range(g.r) if Q[x[0],a,e,x[1],j]!=0} for x in X}
        max_row=max(max_row,max(abs(sum(r.values())-1) for r in rows.values()))
        assert all(p>=0 for r in rows.values() for p in r.values())
        maps[a]=Map(X,{y for r in rows.values() for y in r},rows)
    @lru_cache(None)
    def effect(t):
        a=t[1];m=maps[a]
        if t[0]=='goal':f={y:REWARD*int(y[0]==t[2])-COST[a] for y in m.dst}
        else:
            children=[effect(c) for c in t[2:]]
            f={y:children[y[0]].get(y[1],0)-COST[a] for y in m.dst}
        return m.pull(f)
    for i in range(4):
        b=norm(rng.random(g.b.shape));target=i%2;c=EffectCache(64,'second');c.start(models);ts=trees(ports,target,2);vals=[];refs=[]
        for t in ts:
            f=effect(t);v=sum(float(b[x])*f.get(x,0) for x in X);ref,_=tree_value(b,models,t,c);truth=forward(b,Q,t)
            max_old=max(max_old,abs(v-ref));max_forward=max(max_forward,abs(v-truth));vals.append(v);refs.append(ref);count+=1
        assert abs(max(vals)-max(refs))<1e-10
        out.append(dict(seed=seed,prior=i,programs=len(ts),best=max(vals)))
assert count==2424 and max(max_old,max_forward)<1e-10
r=dict(programs=count,priors=len(out),max_old=max_old,max_forward=max_forward,max_row_normalization_error=max_row,rows=out)
(HERE/'gob_effect_results.json').write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k!='rows'})
