from pathlib import Path
import sys,os,json,itertools,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'oracle'));os.environ['MENGLI_ROOT']=str(HERE/'oracle_root')
import contract as old, worlds, value, recovery, measure
from material import Map,Kernel,Graph,guards,recovery_family,dual_affine,F

def compare(rows,labels,H=4):
    G=Graph(rows);q=G.refine(labels);oq,_=old.refine(rows,labels);assert q==oq
    S={i for i,x in enumerate(labels) if x[0]};T={i for i,x in enumerate(labels) if x[1]}
    K=G.safety(S);assert K==old.safety(rows,S)
    R,rank,policy=G.recurrent(K,T);oR,orank,_,_=old.recurrent(rows,K,T);assert (R,rank)==(oR,orank)
    for i,a in policy.items():assert all(j in R and (rank[i]==0 or rank[j]<rank[i]) for m,p,j in rows[i][a])
    v,Q,P=G.dp(H,domain=K);ov,oQ,_=old.dp(rows,H,domain=K);assert v==ov and Q==oQ
    return dict(states=len(rows),quotient=len(set(q)),safe=len(K),recurrent=len(R),value_checks=sum(map(len,v))+sum(sum(map(len,r.values())) for r in Q[1:]))

def exhaustive():
    choices=[None]+list(itertools.product(range(2),repeat=2));n=checks=0
    for vs in itertools.product(choices,repeat=4):
        rows=tuple({a:(((0,r,0),F(1),j),) for a,z in enumerate(vs[2*i:2*i+2]) if z is not None for j,r in [z]} for i in range(2))
        G=Graph(rows)
        for Z in (set(),{0},{1},{0,1}):assert G.pre(Z)==old.pre(rows,Z)
        for lab in itertools.product(itertools.product((False,True),repeat=2),repeat=2):
            z=compare(rows,lab,3);n+=1;checks+=z['value_checks']
    assert n==10000
    return dict(contracts=n,value_checks=checks)

def real_graphs():
    results={}
    for name in worlds.NAMES:
        rows=worlds.world(name);results['V21.0 '+name]=compare(rows,[(True,True)]*len(rows))
    for name,args in [('slow-general',(2,True,True,1)),('fast-general',(0,True,True,1)),('fast-special',(0,False,True,1)),('slow-special',(3,False,True,1)),('no-sync',(2,False,False,1)),('famine',(2,True,True,0))]:
        B,rows,T=value.World(*args).graph();results['V21.5 '+name]=compare(rows,[(True,i in T) for i in range(len(rows))])
    return results

def cover_check():
    out={};n=0;replays=0
    for w in ('branch','fragile','renew','noisy','unknown','opaque'):
        X=[x for x,_ in recovery.initial(w)];o=recovery.Solver(w,'full',reserve=1);rows=[];first={}
        for budget in range(5):
            maximal=recovery_family(recovery,w,budget,4);covered=0
            def replay(x,tree,b,h):
                if isinstance(tree,int):
                    assert x!=4 and recovery.target(x,'full')==tree
                    return
                a,children=tree;children=dict(children)
                assert h and b>=recovery.C[a]
                es=recovery.kernel(w,x,a);assert es
                for mark,p,y in es:
                    if p:
                        assert y!=4 and mark in children
                        replay(y,children[mark],b-recovery.C[a],h-1)
            for U,tree in maximal.items():
                for x in U:replay(x,tree,budget,4);replays+=1
            for mask in range(1,1<<len(X)):
                U=frozenset(x for i,x in enumerate(X) if mask>>i&1);b=tuple((x,F(1,len(U))) for x in sorted(U))
                valid=any(U<=V for V in maximal)
                if valid:first.setdefault(U,budget);covered+=1
                fee,_=o.robust(b,budget+1,4)
                assert fee==(first[U] if valid else None),(w,U,budget,fee)
                n+=1
            rows.append(dict(budget=budget,covered=covered,maximal=len(maximal)))
        out[w]=rows
    assert n==2850
    return dict(checks=n,compiled_program_replays=replays,worlds=out)

def marked_composition():
    # Real original V21.2 kernels, all two-action public branching choices.
    checks=observations=0
    for w in ('branch','fragile','renew','noisy','unknown','opaque'):
        X=tuple(x for x,_ in recovery.initial(w))+(4,)
        ks={}
        for a in recovery.A:
            rows={x:{(m,y):p for m,p,y in recovery.kernel(w,x,a) if p} for x in X}
            ks[a]=Kernel(X,{y for r in rows.values() for y in r},rows)
        for a,b,c in itertools.product(recovery.A,repeat=3):
            M=ks[a].bind({0:ks[b],1:ks[c]})
            row=measure.bind_rows(lambda x:recovery.kernel(w,x,a),lambda e:lambda x:recovery.kernel(w,x,b if e==0 else c))
            for x in X:
                assert M.rows[x]=={(m,y):p for m,p,y in row(x) if p};checks+=1
        for a,k in ks.items():
            # Check all nonempty legal uniform supports, not only singleton rows.
            V=sorted(k.enabled-{4})
            for mask in range(1,1<<len(V)):
                B={x:F(1,mask.bit_count()) for i,x in enumerate(V) if mask>>i&1}
                for m,z,b in measure.branches(tuple(sorted(B.items())),lambda x:recovery.kernel(w,x,a)):
                    zz,bb=k.observe(B,m);assert zz==z and bb==dict(b);observations+=1
    return dict(conditional_rows=checks,posterior_branches=observations)

def paid_production():
    # Actual inherited Astra Step.pull source; compare forward generated stock
    # with backward requirements using the same positive kernel wp.
    from astra.requirements import Stock,Phase
    from astra.production import Step
    X=tuple(itertools.product(range(8),range(7)));checks=0
    for uses,makes,g,d in itertools.product(range(4),range(4),range(4),range(4)):
        # Restrict to lawful Phase: guard covers debit (or tail does).
        step=Step('produce',uses,Phase(g,d),makes,lambda:None)
        rows={x:{('done',(x[0]|makes,x[1]-d)):F(1)} if x[0]&uses==uses and x[1]>=max(g,d) else {} for x in X}
        K=Kernel(X,{y for row in rows.values() for y in row},rows)
        for mask,cash in itertools.product(range(8),range(7)):
            T=Stock(mask,cash);req=step.pull(T)
            good={(e,y) for e,y in K.dst if Stock(*y).covers(T)}
            wp=K.wp(good)
            assert wp=={x for x in X if Stock(*x).covers(req)}
            checks+=len(X)
    return dict(stock_goal_pairs=checks,production_kernels=256)

def gob_joint_guard():
    # Extracted actual 14 rules from da3772a1, rich/tail key (7,5).
    # We trust the published guard certification; do NOT re-run original prices.
    data=json.loads((HERE/'gob_guard_extract.json').read_text());rules=data['rules']
    X=tuple(itertools.product((None,0,1,2),repeat=6));result={};covered=0
    for x in X:
        out={y for g,y in rules if all(x[i] in vs for i,vs in g)}
        assert len(out)<=1,('conflicting certified guards',x,out)
        result[x]=next(iter(out)) if out else 'unformed';covered+=bool(out)
    q=Map.projection(X,result.__getitem__)
    K=Kernel(q.src,q.dst,q.rows)
    u=(2,None,None,None,None,None);v=(None,None,None,None,2,None);bad=(None,)*6
    assert {u,v}<=K.wp({5}) and bad not in K.wp({5})
    assert not any(y==5 and all(u[i] in vs and v[i] in vs for i,vs in g) for g,y in rules)
    box=set(itertools.product(*(set((a,b)) for a,b in zip(u,v))))
    assert bad in box and not box<=K.wp({5})
    return dict(rules=len(rules),possible_read_assignments=len(X),covered_by_archived_rules=covered,
                conflicts=0,common_support=[u,v],shared_score=data['results'][5],
                mixed_assignment=bad,mixed_score=data['results'][6],single_guard_covers=False,
                independent_marginal_box_certified=False,scope='archived rule coverage only, not reachable-world claim')

def native_jet():
    import torch, jet, native_v200 as nv
    torch.set_num_threads(1);torch.manual_seed(202)
    max_s=max_j=max_macro=max_fd=0.;count=0
    for run in range(8):
        S=torch.randn(1,nv.H,nv.D,nv.D,dtype=torch.float64)*.1
        J=torch.zeros_like(S).unsqueeze(-3);basis=torch.linalg.qr(torch.randn(jet.R,1,dtype=S.dtype)).Q
        rows=[torch.randn(1,nv.P,dtype=S.dtype)*.5 for _ in range(12)];n=nv.D+1
        initial=S.clone();x={(h,i):{**{j:float(S[0,h,i,j]) for j in range(nv.D)},nv.D:1.} for h in range(nv.H) for i in range(nv.D)}
        macro={};combined=None
        for raw in rows:
            z=jet.local_jet(raw,basis);A,B,dA,dB=z;S,J=jet.apply_jet(S,J,z);combined=z if combined is None else jet.compose_jet(combined,z)
            for h in range(nv.H):
                for i in range(nv.D):
                    m=dual_affine(A[0,h].numpy(),B[0,h,i].numpy(),dA[0,h,0].numpy(),dB[0,h,0,i].numpy())
                    x[h,i]=m.push(x[h,i]);macro[h,i]=macro[h,i].then(m) if (h,i) in macro else m
                    max_s=max(max_s,max(abs(x[h,i].get(j,0)-float(S[0,h,i,j])) for j in range(nv.D)))
                    max_j=max(max_j,max(abs(x[h,i].get(n+j,0)-float(J[0,h,0,i,j])) for j in range(nv.D)));count+=1
        fs,fj=jet.apply_jet(initial,torch.zeros_like(initial).unsqueeze(-3),combined)
        for h,i in macro:
            v=macro[h,i].push({**{j:float(initial[0,h,i,j]) for j in range(nv.D)},nv.D:1.})
            max_macro=max(max_macro,max(abs(v.get(j,0)-float(fs[0,h,i,j])) for j in range(nv.D)),max(abs(v.get(n+j,0)-float(fj[0,h,0,i,j])) for j in range(nv.D)))
        eps=1e-5;direction=basis[:,0].repeat(nv.H);sp=initial.clone();sm=initial.clone()
        for raw in rows:sp=nv.transition(sp,raw+eps*direction);sm=nv.transition(sm,raw-eps*direction)
        max_fd=max(max_fd,float(((sp-sm)/(2*eps)-J[:,:,0]).abs().max()))
    assert max(max_s,max_j,max_macro)<2e-12 and max_fd<1e-7
    return dict(paths=8,steps=96,row_checks=count,max_state=max_s,max_tangent=max_j,max_macro=max_macro,max_fd=max_fd)

def crosscuts():
    U=list(itertools.product((0,1),repeat=3));reads={x:x for x in U}
    ok={x:not(x[0] or (x[1] and x[2])) for x in U};g=guards(reads,ok,(0,0,0));assert g==[(0,1),(0,2)]
    diagonal=Kernel([0],[(0,0),(1,1)],{0:{(0,0):F(1,2),(1,1):F(1,2)}})
    anti=Kernel([0],[(0,1),(1,0)],{0:{(0,1):F(1,2),(1,0):F(1,2)}})
    for i in (0,1):assert diagonal.then(Map.projection(diagonal.dst,lambda x:x[i])).rows==anti.then(Map.projection(anti.dst,lambda x:x[i])).rows
    assert diagonal.wp({(0,0),(1,1)})=={0} and anti.wp({(0,0),(1,1)})==set()
    try:diagonal.observe({0:F(1)},2);raise AssertionError('impossible accepted')
    except ValueError:pass
    tiny=F(1,10**6);r=({'a':(((0,1,0),1-tiny,0),((1,0,0),tiny,1))},{'a':(((1,0,0),F(1),1),)})
    assert Graph(r).safety({0})==set()
    X=(0,1);A=Map(X,X,{0:{0:F(2),1:F(3)},1:{1:F(1)}});B=Map(X,X,{0:{0:F(1)},1:{0:F(2),1:F(1)}})
    Ap=Map(X,X,{0:{0:F(3),1:F(2)},1:{1:F(2)}});Bp=Map(X,X,{0:{0:F(2)},1:{0:F(3),1:F(1)}})
    d=Ap.then(Bp).minus(A.then(B));l=Ap.minus(A).then(B);r=Ap.then(Bp.minus(B));assert all(d.rows[x].get(y,0)==l.rows[x].get(y,0)+r.rows[x].get(y,0) for x in X for y in X)
    v={0:F(2),1:F(3)};f={0:F(7),1:F(-2)};assert sum(w*f[y] for y,w in A.push(v).items())==sum(w*A.pull(f).get(x,0) for x,w in v.items())
    works=[{'a','b'},{'b','c'},{'a','c'}];assert all(set.intersection(*[works[i] for i in p]) for p in itertools.combinations(range(3),2));assert not set.intersection(*works)
    return dict(minimum_joint_guards=g,positive_support_marginal_counterexample=True,impossible_mark_rejected=True,tiny_TV_safety_counterexample=True,exact_finite_difference=True,dual_pairing=True,pairwise_not_joint=True)

if __name__=='__main__':
    output={}
    for name,fn in [('archived_graphs',real_graphs),('archived_common_cover',cover_check),('marked_composition',marked_composition),('paid_production',paid_production),('gob_joint_guard',gob_joint_guard),('native_jet',native_jet),('counterexamples',crosscuts),('exhaustive_small',exhaustive)]:
        t=time.perf_counter();output[name]=fn();print(name,output[name], 'seconds',round(time.perf_counter()-t,3),flush=True)
    (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n')
