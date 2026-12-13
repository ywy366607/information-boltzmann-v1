"""Replace only the algebra inside an untouched historical SQLite executor.
All original port, issue/commit, admission, packing and wallet semantics remain.
Dense homogeneous blocks are reference computation, NOT a physical optimization.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from temporal import H,D,N,op,ident,dense_contract,apply,zero,state,jet,check_flow
HERE=Path(__file__).resolve().parent
ROOT=HERE/'oracle/research'
sys.path.insert(0,str(ROOT/'v2131_causal_continuation'))
import causal as C
import audit_causal as A

def block(j):
    a,b,da,db=[v.detach().numpy()[0] for v in j];r=da.shape[1];T=np.zeros((H,D,N,N));T[:,:,:D,:D]=a[:,None];T[:,:,D,:D]=b;T[:,:,D,D]=1
    L=np.zeros((H,D,N*(r+1),N*(r+1)))
    for i in range(r+1):L[:,:,i*N:(i+1)*N,i*N:(i+1)*N]=T
    for i in range(r):
        L[:,:,:D,(i+1)*N:(i+1)*N+D]=da[:,i,None];L[:,:,D,(i+1)*N:(i+1)*N+D]=db[:,i]
    return L

def packed(L):
    r=L.shape[-1]//N-1
    a=L[:,0,:D,:D].copy();b=L[:,:,D,:D].copy()
    da=np.stack([L[:,0,:D,(i+1)*N:(i+1)*N+D] for i in range(r)],axis=1) if r else np.zeros((H,0,D,D))
    db=np.stack([L[:,:,D,(i+1)*N:(i+1)*N+D] for i in range(r)],axis=1) if r else np.zeros((H,0,D,D))
    return tuple(torch.from_numpy(x[None].copy()) for x in (a,b,da,db))

def compose_jet(f,g):return packed(dense_contract(block(f),block(g)))
def apply_jet(S,J,macro):
    r=J.shape[1];x=zero(r);x[:,:,:D]=S
    for i in range(r):x[:,:,(i+1)*N:(i+1)*N+D]=J[:,i]
    v=apply(x,block(macro));return state(v),jet(v,r)
def compile_packet(source,prev,data,theta,Q):
    M=ident(N*(1+Q.shape[1]))
    for b in data:M=dense_contract(M,op(source,prev,b,theta,Q));prev=b
    return packed(M),2*len(data) # historical proxy work convention, NOT measured dense FLOPs

def compare(x,y):
    assert x['ledger']==y['ledger'];assert len(x['rows'])==len(y['rows']);err={}
    def close(k,a,b):
        a=np.asarray(a);b=np.asarray(b);e=float(np.max(abs(a-b),initial=0));err[k]=max(err.get(k,0),e);assert e<3e-11,(k,e)
    for a,b in zip(x['rows'],y['rows']):
        for k in ('request','reply','ticket','refine'):assert a[k]==b[k],k
        for k in ('reason','source_version','settle_version','edit_fee','origin'):assert a['credit'][k]==b['credit'][k]
        for k in ('theta_before','theta_after','grad'):
            u,v=a['credit'][k],b['credit'][k]
            if u is None:assert v is None
            else:close(k,json.loads(u),json.loads(v))
        for k in ('S','J'):close(k,a['actual'][k],b['actual'][k])
        close('pred',a['prediction'],b['prediction'])
    return err

def main():
    torch.set_num_threads(1);saved=C.compile_packet,C.compose_jet,C.apply;out={}
    for schedule,mode,compact in [('reverse','full',True),('longlag','full',True),('lag','rank1',False),('sequential','fixed',True)]:
        C.compile_packet,C.compose_jet,C.apply=saved
        a,x=A.run(mode,schedule,root=ROOT,compact=compact)
        C.compile_packet,C.compose_jet,C.apply=compile_packet,compose_jet,apply_jet
        b,y=A.run(mode,schedule,root=ROOT,compact=compact)
        key=f'{schedule}_{mode}_{compact}';err=compare(x,y);check=check_flow(key,y)
        out[key]=dict(original=a,refinement=b,paired_errors=err,temporal=check)
        print(key,err, 'events',b['audit']['events'], 'reopens',b['reopens'],flush=True)
    (HERE/'live_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
