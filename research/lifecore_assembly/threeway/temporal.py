"""Finite refinement of the assembly's contraction on typed, versioned paths.
Offline replay ONLY: acquired receipts, frozen factual action and edit schedules.
The deletion contrast holds later realized increments fixed (not a reoptimized policy).
No evidence is issued here; structural exposure and numerical benefit are distinct.
"""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import argparse, gzip, hashlib, json, math, zipfile
import numpy as np
from material import Map, dual_affine
H,D=2,8
N=D+1
BASE=np.array([math.log(.995/.005),math.log(.2/.8)])

def dense_contract(x,a):
    # Dense batched representation of material.contract; no new dynamics.
    return np.matmul(x,a)

@lru_cache(maxsize=8192)
def key(source,prev):
    seed=int.from_bytes(hashlib.sha256(json.dumps([source,prev],sort_keys=True,separators=(',',':')).encode()).digest()[:8],'little')
    k=np.random.default_rng(seed).normal(size=(H,D));return k/np.linalg.norm(k,axis=-1,keepdims=True)

def bits(b):return np.array([(b>>i)&1 for i in range(D)],dtype=float)
def sigmoid(z):return 1/(1+np.exp(-z))
def logit(S,q):return 2*np.einsum('hij,hj->hi',S,key(q['source'],q['prev'])).mean(0)
def loss(z,b):return float(np.sum(np.logaddexp(0,z)-bits(b)*z))
def zero(r):
    v=np.zeros((H,D,N*(1+r)));v[:,:,D]=1;return v

def op(source,prev,b,theta,Q):
    """Same affine row and all tangent directions as a block lift."""
    k=key(source,prev); v=2*bits(b)-1
    a,be=sigmoid(BASE+theta);kk=k[:,:,None]*k[:,None,:];vk=v[None,:,None]*k[:,None,:]
    A=a*(np.eye(D)-be*kk);B=be*vk
    T=np.zeros((H,D,N,N));T[:,:,:D,:D]=A[:,None];T[:,:,D,:D]=B;T[:,:,D,D]=1
    r=Q.shape[1];L=np.zeros((H,D,N*(r+1),N*(r+1)))
    for j in range(r+1):L[:,:,j*N:(j+1)*N,j*N:(j+1)*N]=T
    for j in range(r):
        da=a*(1-a)*Q[0,j];db=be*(1-be)*Q[1,j]
        L[:,:,:D,(j+1)*N:(j+1)*N+D]=((np.eye(D)-be*kk)*da-a*kk*db)[:,None]
        L[:,:,D,(j+1)*N:(j+1)*N+D]=vk*db
    return L

def packet(row,Q,theta=None):
    q=row['request'];prev=q['prev'];theta=np.array(json.loads(row['frozen']['theta'])) if theta is None else theta
    n=N*(1+Q.shape[1]);M=np.broadcast_to(np.eye(n),(H,D,n,n)).copy()
    for b in bytes.fromhex(row['reply']['data']):
        M=dense_contract(M,op(q['source'],prev,b,theta,Q));prev=b
    return M

def apply(v,M):return dense_contract(v[:,:,None,:],M)[:,:,0,:]
def state(v):return v[:,:,:D]
def jet(v,r):return np.stack([v[:,:,(j+1)*N:(j+1)*N+D] for j in range(r)],axis=1) if r else np.zeros((H,0,D,D))
def replay(known,maps,r):
    v=zero(r)
    for i in known:v=apply(v,maps[i])
    return v

def sparse(M):
    n=M.shape[-1];return Map(range(n),range(n),{i:{j:float(M[i,j]) for j in range(n) if M[i,j]} for i in range(n)})

def ident(n):return np.broadcast_to(np.eye(n),(H,D,n,n)).copy()
def num(row):return int(row['ticket'].rsplit(':',1)[1])
def issued(row):return row['request']['version']
def data(row):return bytes.fromhex(row['reply']['data'])

def check_flow(name,trace):
    rows=trace['rows'];by={num(x):x for x in rows};order=sorted(by);r=np.asarray(rows[0]['actual']['J']).shape[1];Q=np.eye(2) if r==2 else np.eye(2)[:,[1]] if r==1 else np.zeros((2,0))
    stats=Counter();err=Counter();edits=[];observations=[]
    def close(label,x,y,tol=3e-11):
        e=float(np.max(np.abs(np.asarray(x)-np.asarray(y)),initial=0));err[label]=max(err[label],e)
        assert e<tol,(name,label,e)
    maps={i:packet(by[i],Q) for i in order};plain={i:maps[i][:,:,:N,:N].copy() for i in order}
    known=[];snapshots={0:zero(r)};history={0:()};theta=np.zeros(2);versions={0:theta.copy()};last_order=0
    for t,row in enumerate(rows,1):
        i=num(row);q=row['request'];f=row['frozen'];c=row['credit'];e=row['reply'];b=data(row)
        assert row['event']['version']==t and c['source_version']==issued(row) and c['settle_version']==t and i not in known
        assert e['id']==row['ticket'] and e['request_hash']==hashlib.sha256(json.dumps(q,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        close('frozen_version',json.loads(f['theta']),versions[issued(row)])
        v=snapshots[issued(row)];p=sigmoid(logit(state(v),q));close('frozen_prediction',p,row['prediction'])
        dl=2*np.einsum('hrij,hj->ri',jet(v,r),key(q['source'],q['prev']))/H
        close('frozen_jet',np.asarray(json.loads(f['dlogit'])).reshape(r,D),dl)
        close('theta_before',theta,json.loads(c['theta_before']))
        if b:
            close('frozen_loss',loss(logit(state(v),q),b[0]),row['event']['loss'])
            grad=Q@(dl@(p-bits(b[0])));close('gradient',grad,json.loads(c['grad']))
            if c['reason']=='edit':
                candidate=np.clip(theta-.2*np.clip(grad,-1,1),-2,2);delta=candidate-theta
                assert issued(row)==t-1 and np.any(delta) and c['edit_fee']==1
                edits.append((t,i,delta.copy()));theta=candidate
        close('theta_after',theta,json.loads(c['theta_after']));versions[t]=theta.copy()
        # Insert a newly committed immutable map into its issue position.
        # Finite change is exact, not a retrospective re-issue or evidence update.
        prior=[j for j in known if j<i];later=[j for j in known if j>i]
        before=replay(prior,maps,r);after=apply(before,maps[i]);suffix=ident(N*(r+1))
        for j in later:suffix=dense_contract(suffix,maps[j])
        known=sorted(known+[i]);new=replay(known,maps,r)
        close('insertion_delta',new-snapshots[t-1],apply(after-before,suffix))
        close('state',state(new),row['actual']['S']);close('jet',jet(new,r),np.asarray(row['actual']['J']).reshape(H,r,D,D));snapshots[t]=new;history[t]=tuple(known)
        # Check dense contraction against the original sparse primitive on a real row.
        M=maps[i][0,0];a=before[0,0];sm=sparse(M);z=sm.push({j:float(x) for j,x in enumerate(a) if x})
        close('shared_contract',apply(before,maps[i])[0,0],[z.get(j,0) for j in range(len(a))]);stats['sparse_dense_checks']+=1
        stats['receipts']+=1;stats['bytes']+=len(b);stats['late']+=bool(later)
    # The frozen version schedule is audited above. Only now compare a cut edit.
    for v,i,delta in edits:
        stats['edits']+=1
        # A potential observation depends on the edit only if an affected *write*
        # had settled before its issue cut. Pending writes do not count.
        candidates=[j for j in order if data(by[j]) and issued(by[j])>=v]
        exposed=[j for j in candidates if any(issued(by[k])>=v and data(by[k]) for k in history[issued(by[j])])]
        if not exposed:stats['right_censored']+=1;continue
        j=exposed[0];cut=issued(by[j]);target=by[j];ks=history[cut];affected=[k for k in ks if issued(by[k])>=v and data(by[k])]
        # Actual schedule keeps all later realized parameter increments fixed.
        # This is a controlled direct effect under frozen future increments,
        # not a full do-policy intervention. Flag any out-of-bound counterfactual.
        alt_theta={k:np.array(json.loads(by[k]['frozen']['theta']))-delta for k in affected}
        if any(np.max(abs(t))>2+1e-12 for t in alt_theta.values()):stats['out_of_bound']+=1;continue
        alt=dict(plain);alt.update({k:packet(by[k],np.zeros((2,0)),t) for k,t in alt_theta.items()})
        fstate=replay(ks,plain,0);astate=replay(ks,alt,0);close('factual_cut',state(fstate),state(snapshots[cut]))
        # Exact telescoping, replacing maps along factual prefixes and alternative
        # suffixes. Apply the nonlinearity only after both full terminal readouts.
        x=zero(0);terms=[];term_values=[];b0=data(target)[0];q=target['request']
        for pos,k in enumerate(ks):
            if k in affected:
                suff=ident(N)
                for l in ks[pos+1:]:suff=dense_contract(suff,alt[l])
                local=apply(x,plain[k]-alt[k]);terms.append(apply(local,suff))
                # V2 nonlinear read difference with a common alternative suffix.
                term_values.append(loss(logit(state(apply(apply(x,alt[k]),suff)),q),b0)-loss(logit(state(apply(apply(x,plain[k]),suff)),q),b0))
            x=apply(x,plain[k])
        close('finite_change',fstate-astate,sum(terms));gain=loss(logit(state(astate),q),b0)-loss(logit(state(fstate),q),b0);close('nonlinear_pullback',gain,sum(term_values))
        gap=float(np.max(abs(logit(state(astate),q)-logit(state(fstate),q))))
        stats['first_exposure']+=1;stats['numerically_distinct']+=gap>1e-12;stats['positive']+=gain>1e-12;stats['negative']+=gain<-1e-12;stats['zero']+=abs(gain)<=1e-12
        immediate=next((k for k in candidates),None);stats['naive_next_issue_not_exposed']+=immediate!=j
        observations.append(dict(edit_version=v,edit_ticket=i,first_later_issue=immediate,first_exposed_issue=j,issue_version=cut,affected_packets=affected,gain=gain,logit_gap=gap,delta=delta.tolist()))
    stats['gain_sum']=sum(a['gain'] for a in observations);stats['gain_mean']=stats['gain_sum']/max(1,len(observations));stats['errors']=dict(err)
    return dict(stats=stats,observations=observations)

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out={};total=Counter();errors=Counter()
    with zipfile.ZipFile(a.archive) as z:
        for n in z.namelist():
            if not n.endswith('.json.gz'):continue
            name=Path(n).name;trace=json.loads(gzip.decompress(z.read(n)));s=check_flow(name,trace);out[name]=s
            total.update({k:v for k,v in s['stats'].items() if k not in ('gain_mean','errors')});errors.update({k:0 for k in s['stats']['errors']})
            for k,v in s['stats']['errors'].items():errors[k]=max(errors[k],v)
            print(name,dict(s['stats']),flush=True)
    report=dict(source_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),flows=out,totals=total,errors=errors)
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False));print('TOTAL',dict(total),'ERRORS',dict(errors),flush=True)
if __name__=='__main__':main()
