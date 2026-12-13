"""Executable finite confluence on acquired V21.31 receipts. No new world.
Positive program selectors, signed affine operators and real-label effects
share the prior contraction. All edits in this audit are internal variants.
"""
from dataclasses import dataclass
from collections import Counter, OrderedDict
from itertools import product
import hashlib,json,gzip,zipfile,argparse,time
from pathlib import Path
import numpy as np
import temporal as T
from material import Kernel, guards
from astra_guard import discover

@dataclass(frozen=True,eq=False)
class Program:
    word: tuple
    matrix: np.ndarray
    def run(self,x):return T.apply(x,self.matrix)

class Arena:
    def __init__(self,r=0,capacity=128):
        self.r=r;self.capacity=capacity;self.cache=OrderedDict();self.stats=Counter();self.identity=Program((),T.ident(T.N*(1+r)));self.peak=0
    def get(self,key,build):
        if key in self.cache:
            self.cache.move_to_end(key);self.stats['hits']+=1;return self.cache[key]
        p=build();self.stats['births']+=1;p.matrix.flags.writeable=False
        if self.capacity:
            self.cache[key]=p
            while len(self.cache)>self.capacity:self.cache.popitem(last=False);self.stats['evictions']+=1
            self.peak=max(self.peak,sum(x.matrix.nbytes for x in self.cache.values()))
        return p
    def atom_key(self,row,theta):
        q=row['request'];e=row['reply'];theta=np.asarray(theta,dtype='<f8');key=('atom',row['ticket'],json.dumps(q,sort_keys=True),e['data'],theta.tobytes(),self.r)
        return key
    def atom(self,row,theta):
        key=self.atom_key(row,theta)
        def birth():
            self.stats['packet_builds']+=1;self.stats['byte_products']+=len(T.data(row))
            Q=np.eye(2)[:,[0]] if self.r==1 else np.eye(2) if self.r==2 else np.zeros((2,0))
            return Program((key,),T.packet(row,Q,theta))
        return self.get(key,birth)
    def then(self,p,q):
        if not p.word:return q
        if not q.word:return p
        word=p.word+q.word
        def birth():
            self.stats['compositions']+=1;self.stats['parent_depth2']+=len(p.word)>1 or len(q.word)>1
            return Program(word,T.dense_contract(p.matrix,q.matrix))
        return self.get(('path',word),birth)
    def build(self,rows,theta):
        word=tuple(self.atom_key(row,th) for row,th in zip(rows,theta,strict=True))
        p=self.identity;start=0
        for n in range(len(word),1,-1):
            key=('path',word[:n]);self.stats['prefix_checks']+=1
            if key in self.cache:
                self.cache.move_to_end(key);p=self.cache[key];start=n;self.stats['prefix_hits']+=1;self.stats['prefix_skipped_packets']+=n;break
        for row,th in zip(rows[start:],theta[start:],strict=True):p=self.then(p,self.atom(row,th))
        return p

def theta_for(row,edits,mask):
    th=np.asarray(json.loads(row['frozen']['theta']),dtype=float)
    for bit,(v,delta) in zip(mask,edits,strict=True):
        if bit and T.issued(row)>=v:th=th-delta
    return th

def domain(rows,edits,arena):
    masks=list(product((0,1),repeat=len(edits)));programs={};words={};paths={};invalid=[]
    for m in masks:
        th=[theta_for(row,edits,m) for row in rows]
        if any(np.max(abs(x))>2+1e-12 for x in th):invalid.append(m);continue
        word=tuple(arena.atom_key(row,x) for row,x in zip(rows,th,strict=True));j=words.setdefault(word,len(words));programs[j]=(word,th);paths[m]=j
    K=Kernel(masks,programs,{m:{paths[m]:1} if m in paths else {} for m in masks})
    return K,programs,paths,invalid

def certificates(K,paths):
    # Prior common WP gives exact bad sets. Astra's minimum transversal is
    # the same problem: select the fewest observed coordinates hitting all bad.
    rules=[];stats=Counter();reads={m:m for m in K.src}
    for m,j in paths.items():
        good=K.wp({j});ok={x:x in good for x in K.src};minima=guards(reads,ok,m)
        bad=[{i:{v} for i,v in enumerate(x)} for x in K.src if not ok[x]]
        g,witness=discover(dict(enumerate(m)),bad,lambda x:tuple(x[i] for i in range(len(m))) not in good)
        assert tuple(i for i,v in g) in minima
        stats['refutations']+=len(witness);stats['joint_refutations']+=sum(len(w)>1 for w in witness);rules.append((g,j))
        stats['guards']+=1;stats['full_conditions']+=len(m);stats['retained_conditions']+=len(g)
        # Necessary literals have concrete joint counterexamples, not scores.
        for i,v in g:
            assert any(x not in good and all(x[k]==w for k,w in g if k!=i) for x in K.src)
    for m in K.src:
        found={j for g,j in rules if all(m[i]==v for i,v in g)}
        assert found==({paths[m]} if m in paths else set()),(m,found)
    return rules,stats

def cold_reference(rows,edits,mask):
    S=np.zeros((T.H,T.D,T.D));byte_count=0
    for row in rows:
        q=row['request'];prev=q['prev'];a,be=T.sigmoid(T.BASE+theta_for(row,edits,mask))
        for b in T.data(row):
            k=T.key(q['source'],prev);v=2*T.bits(b)-1;s=a*S
            S=s+be*(v[None,:]-np.einsum('hij,hj->hi',s,k))[:,:,None]*k[:,None,:];prev=b;byte_count+=1
    return S,byte_count

def use_flow(name,trace,capacity=128,selection="exposed"):
    by={T.num(r):r for r in trace['rows']};history={0:()};edits={0:()};known=[];changes=[]
    for t,r in enumerate(trace['rows'],1):
        assert r['event']['version']==t;known.append(T.num(r));history[t]=tuple(sorted(known));c=r['credit']
        if c['reason']=='edit':changes.append((t,np.asarray(json.loads(c['theta_after']))-np.asarray(json.loads(c['theta_before']))))
        edits[t]=tuple(changes)
    arena=Arena(capacity=capacity);stats=Counter();err=0.;observations=[];t0=time.perf_counter()
    for j,r in sorted(by.items()):
        if not T.data(r):continue
        cut=T.issued(r);rows=[by[k] for k in history[cut]];assert all(x['event']['version']<=cut for x in rows)
        chosen=edits[cut][-2:] if selection=="recent" else tuple(e for e in edits[cut] if any(T.issued(x)>=e[0] and T.data(x) for x in rows))[-2:];K,recipes,paths,invalid=domain(rows,chosen,arena);rules,st=certificates(K,paths);programs={};stats.update(st);stats['queries']+=1;stats['invalid_variants']+=len(invalid);stats['programs_selected']+=len(recipes);stats['variants']+=len(paths)
        losses={};frozen=np.asarray(r['prediction']);q=r['request'];b=T.data(r)[0]
        for m in paths:
            ids={p for g,p in rules if all(m[i]==v for i,v in g)};assert len(ids)==1
            pid=ids.pop()
            if pid not in programs:
                word,th=recipes[pid];programs[pid]=arena.build(rows,th);assert programs[pid].word==word
            else:stats['guard_reuse']+=1
            p=programs[pid];S=T.state(p.run(T.zero(0)));ref,nb=cold_reference(rows,chosen,m)
            stats['cold_byte_steps']+=nb;stats['cold_packets']+=len(rows);err=max(err,float(np.max(abs(S-ref))));assert err<3e-11
            z=T.logit(S,q);losses[m]=T.loss(z,b)
            if not any(m):assert np.max(abs(T.sigmoid(z)-frozen))<3e-11
        base=(0,)*len(chosen);assert base in losses
        if len(chosen)==2 and len(losses)==4:
            a=losses[1,0]-losses[0,0];b=losses[0,1]-losses[0,0];joint=losses[1,1]-losses[0,0];interaction=joint-a-b
            stats['joint_evaluations']+=1;stats['nonadditive']+=abs(interaction)>1e-12
            observations.append(dict(ticket=j,issue_version=cut,edits=[v for v,d in chosen],losses={''.join(map(str,m)):v for m,v in losses.items()},joint=joint,marginal_sum=a+b,interaction=interaction,guards=[[list(g),k] for g,k in rules],programs=len(programs)))
        for i,(v,d) in enumerate(chosen):
            m=tuple(int(i==k) for k in range(len(chosen)));exposed=any(T.issued(x)>=v and T.data(x) for x in rows)
            if m in losses and not exposed:assert paths[m]==paths[base] and abs(losses[m]-losses[base])<1e-12;stats['unexposed_reused']+=1
    stats.update(arena.stats);return dict(stats=dict(stats),peak_matrix_bytes=arena.peak,max_state_error=err,observations=observations,seconds=time.perf_counter()-t0)

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--capacity',type=int,default=128);p.add_argument('--selection',choices=('recent','exposed'),default='exposed');args=p.parse_args();out={};total=Counter()
    with zipfile.ZipFile(args.archive) as z:
        for n in z.namelist():
            if not n.endswith('_merged.json.gz'):continue
            tr=json.loads(gzip.decompress(z.read(n)));r=use_flow(Path(n).name,tr,args.capacity,args.selection);out[Path(n).name]=r;total.update(r['stats']);print(Path(n).name,r['stats'],flush=True)
    result=dict(archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),capacity=args.capacity,selection=args.selection,flows=out,totals=dict(total),max_state_error=max(r['max_state_error'] for r in out.values()),peak_matrix_bytes=max(r['peak_matrix_bytes'] for r in out.values()))
    args.output.write_text(json.dumps(result,indent=2));print('TOTAL',result['totals'],flush=True)
if __name__=='__main__':main()
