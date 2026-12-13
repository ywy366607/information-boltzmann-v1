"""Exhaust all public binary conditional trees, at most two probes.
Independent forward DP on joint mass. Two available ports deliberately differ by model.
"""
from effects import *
import json
from types import SimpleNamespace

def trees(ports,y,depth):
    leaves=[('goal',a,y) for a in ports]
    if not depth:return leaves
    prev=trees(ports,y,depth-1)
    return leaves+[('probe',a,c,d) for a in ports for c in prev for d in prev]

def forward(b,Q,t):
    a=t[1];m=b.sum()
    if t[0]=='goal':return REWARD*np.einsum('ix,ixj->',b,Q[:,a,t[2]])-COST[a]*m
    return -COST[a]*m+sum(forward(np.einsum('ix,ixj->ij',b,Q[:,a,e]),Q,t[e+2]) for e in (0,1))

def optimal(b,Q,ports,y,depth):
    m=b.sum();v=max(REWARD*np.einsum('ix,ixj->',b,Q[:,a,y])-COST[a]*m for a in ports)
    if depth:
        v=max(v,max(-COST[a]*m+sum(optimal(np.einsum('ix,ixj->ij',b,Q[:,a,e]),Q,ports,y,depth-1) for e in (0,1)) for a in ports))
    return float(v)

def run():
    rng=np.random.default_rng(741);rows=[];err=0.;opt_err=0.;upper_gap=0.;max_gap=0.
    for seed in (11,22,33):
        g=ReopenBody(load(seed),'linked');g.birth_closure();ports=(2,3);Q=np.array([x.Q for x in g.models]);models=g.models
        for i in range(4):
            b=norm(rng.random(g.b.shape));target=i%2;c=EffectCache(64,'second');c.start(models);ts=trees(ports,target,2);vals=[];w=0.;
            for t in ts:
                v,work=tree_value(b,models,t,c);ref=forward(b,Q,t);err=max(err,abs(v-ref));assert abs(v-ref)<1e-10;vals.append(v);w+=work
            best=max(vals);o=optimal(b,Q,ports,target,2);opt_err=max(opt_err,abs(best-o));assert abs(best-o)<1e-10
            clair=sum(optimal(x[None],q[None],ports,target,2) for x,q in zip(b,Q));gap=clair-best;assert gap>=-1e-10;upper_gap+=gap;max_gap=max(max_gap,gap)
            rows.append(dict(seed=seed,i=i,programs=len(ts),best=best,oracle_hidden=clair,gap=gap,work=w,cache=c.stats()))
    r=dict(rows=rows,programs=sum(x['programs'] for x in rows),max_value_error=err,max_opt_error=opt_err,mean_illegal_clairvoyance_gap=upper_gap/len(rows),max_illegal_clairvoyance_gap=max_gap);(HERE/'tree_witness.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'})
if __name__=='__main__':run()
