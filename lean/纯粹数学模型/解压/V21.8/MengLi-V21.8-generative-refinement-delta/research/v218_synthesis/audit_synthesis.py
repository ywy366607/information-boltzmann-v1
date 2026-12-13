"""Independent physical replay, support geometry, old exact DP and recurrent bridge."""
from synthesis import *
from relation import solve,safety_kernel
from value import recurrent
from statistics import mean
from hashlib import sha256
from itertools import product
import zipfile

def physical_audit(flow):
    world=flow['world'];mode=flow['mode'];build,read,upkeep,grant,composable=WORLDS[world];pool={};r=4;counter=0;ticket=0;goals=[];rng=random.Random(flow['seed']);checks=0;stale=0;reused=0;born={};births=0
    for t,row in enumerate(flow['rows']):
        f=rng.randrange(8);cue=rng.choice(CUES);u=rng.random();hot=7 if world!='switch' or (t//24)%2==0 else 3
        g=TARGETS[min(3,int(u*4))] if world=='uniform' else hot if u<.78 else TARGETS[min(3,int((u-.78)/.22*4))]
        assert (t,f,cue,g)==(row['t'],row['f'],row['cue'],row['g']);assert list(sorted(pool))==row['entry'];assert row['counts']==[1+goals[-12:].count(m) for m in TARGETS];goals.append(g);r=min(CAP,r+grant);assert r==row['opening']
        possible=set(range(8));masks={0};ops=0
        for j,e in enumerate(row['events']):
            kind=e[0];before=possible.copy()
            if kind=='cue':
                _,i,v,m,y=e;assert j==0 and m==cue and i==ticket+1 and v==t;ticket=i;assert y==parity(f&m);possible={x for x in possible if parity(x&m)==y};masks|={x^m for x in list(masks)}
            elif kind=='read':
                _,i,v,m,y,c,rr,pid,_=e;assert i==ticket+1 and v==t;ticket=i;assert m in P or m in pool;assert pid==(0 if m in P else pool[m][0]);physical=m if m in P else pool[m][1];assert y==parity(f&physical);assert c==(3 if m in P else read);r-=c;assert r==rr;possible={x for x in possible if parity(x&physical)==y};masks|={x^physical for x in list(masks)};ops+=1
                if pid and born[pid]<t:reused+=1
            elif kind=='build':
                _,m,a,b,pid,parents,c,rr,_=e;assert composable and mode!='primitive' and len(pool)<2 and a!=b and m not in P and m not in pool;assert pid==counter+1;counter=pid
                pa=(0,a) if a in P else pool[a];pb=(0,b) if b in P else pool[b];assert parents==[pa[0],pb[0]] and m==pa[1]^pb[1];pool[m]=(pid,pa[1]^pb[1]);born[pid]=t;births+=1;r-=build;assert c==build and r==rr;ops+=1
            elif kind=='drop':
                _,m,pid,rr,_=e;assert pool.pop(m)[0]==pid and r==rr;ops+=1
            else:
                _,keep,cert,fee,rr,_=e;assert kind=='finish' and j==len(row['events'])-1;expected={parity(x&g) for x in possible};assert cert==(next(iter(expected)) if len(expected)==1 else None);assert (cert is not None)==(g in masks);assert cert is None or cert==parity(f&g);assert set(keep)<=pool.keys();assert not keep or mode in ('persistent','myopic');assert fee==len(keep)*upkeep;r=min(CAP,r+int(cert is not None)-fee);assert r==rr==row['wallet'];pool={m:pool[m] for m in keep};assert sorted(pool)==row['pool']
            assert f in possible and r>=RES and ops<=LIMIT
            if kind in ('build','drop','finish'):assert before==possible
            checks+=1
        assert row['events'][-1][0]=='finish';assert not cue or row['events'][0][0]=='cue'
    return checks,reused,births,ticket

# Full within-task reachability computed from actual masks, not planner cache or score.
def old_graph_check(world,mode):
    p=Planner(world,mode);poolset=[q for n in range(3) for q in combinations(M,n)] if p.allow else [()]
    # Independent edge generator; rank represented as frozenset of span masks.
    @lru_cache(None)
    def moves(knowns,r,pool,k):
        if not k:return ()
        out=[];have=P+pool
        for m in have:
            fee=3 if m in P else p.read
            if m not in knowns and r-fee>=RES:out.append((frozenset(knowns|{v^m for v in knowns}),r-fee,pool,k-1,fee))
        if p.allow and len(pool)<2 and r-p.build>=RES:
            for m in sorted({a^b for a in have for b in have if a!=b}-set(have)):
                out.append((knowns,r-p.build,tuple(sorted(pool+(m,))),k-1,p.build))
        for m in pool:out.append((knowns,r,tuple(v for v in pool if v!=m),k-1,0))
        return tuple(out)
    def end(knowns,g,r,pool,cert_only):
        ok=g in knowns
        if cert_only and not ok:return ()
        return tuple((min(CAP,r+int(ok)-len(keep)*p.upkeep),keep,REWARD*int(ok)-len(keep)*p.upkeep) for keep in subsets(pool) if (p.keep or not keep) and r+int(ok)-len(keep)*p.upkeep>=RES)
    @lru_cache(None)
    def best(knowns,g,r,pool,k):
        return max([v for rr,keep,v in end(knowns,g,r,pool,False)]+[best(a,g,b,c,d)-fee for a,b,c,d,fee in moves(knowns,r,pool,k)])
    @lru_cache(None)
    def destinations(knowns,g,r,pool,k):
        out={(rr,keep) for rr,keep,v in end(knowns,g,r,pool,True)}
        for a,b,c,d,fee in moves(knowns,r,pool,k):out.update(destinations(a,g,b,c,d))
        return frozenset(out)
    entries=list(product(range(RES,CAP+1),poolset));tasks=[(r,pool,g,c) for r,pool in entries for g in TARGETS for c in CUES];nodes=[('entry',*v) for v in entries]+[('task',*v) for v in tasks];ix={z:i for i,z in enumerate(nodes)};graph={};checks=0
    for r,pool in entries:
        graph[ix['entry',r,pool]]={'draw':{ix['task',r,pool,g,c] for g in TARGETS for c in CUES}}
    for r,pool,g,c in tasks:
        r0=min(CAP,r+p.grant);s=frozenset({0,c});mask=sum(1<<x for x in s);v=best(s,g,r0,pool,LIMIT);assert v==p.solve(mask,g,r0,pool,LIMIT,1)[0];checks+=1
        ds=destinations(s,g,r0,pool,LIMIT);graph[ix['task',r,pool,g,c]]={str(j):{ix['entry',*z]} for j,z in enumerate(sorted(ds))}
    target={ix['entry',*e] for e in entries};K,_,_=safety_kernel(range(len(nodes)),graph,set(range(len(nodes))));R,rank,_=recurrent(graph,K,target);assert R==K
    # Independent direct round viability, quantifier order: every task/cue, exists finish in K.
    S=set(entries)
    while True:
        new={z for z in S if all(destinations(frozenset({0,c}),g,min(CAP,z[0]+p.grant),z[1],LIMIT)&S for g in TARGETS for c in CUES)}
        if new==S:break
        S=new
    assert {nodes[i][1:] for i in R&target}==S
    return dict(world=world,mode=mode,checks=checks,entry=len(entries),viable=len(S),initial=(4,()) in S,graph=len(nodes))

def dp_bridge():
    # Separate exact graph over full posterior and public body state: one task, real marked branches.
    p=Planner('rich','persistent');nodes=[];ix={};rows=[]
    def intern(z):
        if z in ix:return ix[z]
        i=len(nodes);ix[z]=i;nodes.append(z);rows.append(None);return i
    roots=[]
    for g,c in product(TARGETS,CUES):
        b=prior() if not c else receipt(prior(),c,0)
        roots.append((intern((b,g,6,(),3)),g,c))
    sink=intern(None);j=0;branch_checks=0
    while j<len(nodes):
        z=nodes[j];row={}
        if z is None:row['wait']=(((0,0),F(1),sink),)
        else:
            b,g,r,pool,k=z;ss=sum(1<<m for m in range(8) if certificate(b,lambda x:parity(x&m)) is not None)
            for a,rr,reward,fee,ok in p.finishes(ss,g,r,pool):row[a]=(((0,reward),F(1),sink),)
            for a,s2,rr,pp,cost in p.options(ss,r,pool,k):
                es=branches(b,readrow(a[1]) if a[0]=='read' else buildrow());row[a]=tuple(((m,-cost),prob,intern((bb,g,rr,pp,k-1))) for m,prob,bb in es);branch_checks+=len(es)
        rows[j]=row;j+=1
    V,Q=solve(rows,4,F(1));checks=0
    for i,z in enumerate(nodes):
        if z is None:continue
        b,g,r,pool,k=z;ss=sum(1<<m for m in range(8) if certificate(b,lambda x:parity(x&m)) is not None);assert V[k+1][i]==p.solve(ss,g,r,pool,k,1)[0];checks+=1
    return dict(nodes=len(nodes),exact_value_checks=checks,marked_branches=branch_checks)

def geometry():
    spans={frozenset({0})}
    for _ in range(3):spans|={frozenset(s|{x^m for x in s}) for s in spans for m in range(8)}
    n=0;stale=0
    for s,g,available in product(spans,range(8),range(1<<3)):
        rows=tuple(m for i,m in enumerate(P) if available>>i&1);closure=set(s)
        for m in rows:closure|={v^m for v in list(closure)}
        # annihilator test, independent exhaustive hidden worlds.
        fibers={x for x in range(8) if all(parity(x&m)==0 for m in (*s,*rows))}
        assert (g in closure)==all(parity(x&g)==0 for x in fibers);n+=1
    for s,g,m in product(spans,range(8),range(8)):
        if g!=m and (g^m) in s:
            for f in range(8):stale+=parity(f&g)!=parity(f&m)
    return dict(subspaces=len(spans),closure_checks=n,stale_residual_counterexamples=stale)

if __name__=='__main__':
    allstats=[];checks=0;reuse=0;birth=0;tickets=0;repeat=0
    for w in WORLDS:
        fs=json.load(gzip.open(HERE/(w+'.json.gz')))
        for f in fs:
            c,u,b,t=physical_audit(f);checks+=c;reuse+=u;birth+=b;tickets+=t;allstats.append(stats(f))
            if f['seed']==21800:
                assert json.loads(json.dumps(run(w,f['mode'],f['seed'],f['T'])))==f;repeat+=1
        print(w,'replay ok',flush=True)
    gr=[]
    for w in WORLDS:
        for m in ('primitive','ephemeral','persistent'):
            z=old_graph_check(w,m);gr.append(z);print(z,flush=True)
    bridge=dp_bridge();geom=geometry();print(bridge,geom,flush=True)
    result=dict(flows=len(allstats),tasks=sum(s['T'] for s in allstats),events=checks,tickets=tickets,actual_births=birth,cross_epoch_reads=reuse,rerun=repeat,graph=gr,bridge=bridge,geometry=geom)
    (HERE/'audit.json').write_text(json.dumps(result,indent=2));summary={w:{m:{k:mean(s[k] for s in allstats if s['world']==w and s['mode']==m) for k in ('success','fee','net','read','birth','recursive','macro_reads','carry')} for m in MODES} for w in WORLDS};(HERE/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(result),flush=True)
