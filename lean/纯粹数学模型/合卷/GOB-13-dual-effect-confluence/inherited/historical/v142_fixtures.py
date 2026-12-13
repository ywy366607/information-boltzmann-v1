"""Provisional integer fixtures. NOT produced by Lean. Independent pure Python
integer arithmetic (including an explicit product rule) for numerical smoke tests.
Fresh Lean-generated JSON is mandatory for cross-language acceptance.
"""
import json
from pathlib import Path

def var(s,i): return {'op':'var','shape':list(s),'args':[],'index':i}
def lit(s,k): return {'op':'lit','shape':list(s),'args':[],'value':k}
def bin(op,s,x,y): return {'op':op,'shape':list(s),'args':[x,y]}
def loop(s,n,x,y): return {'op':'loop','shape':list(s),'args':[x,y],'count':n}
def recurrence(n):
    s=(2,2); q=bin('add',s,bin('mm',s,var(s,2),var(s,0)),var(s,3))
    return loop(s,n,var(s,0),bin('had',s,q,q))

def add(x,y): return [[a+b for a,b in zip(r,s)] for r,s in zip(x,y)]
def scale(h,x): return [[h*a for a in r] for r in x]
def had(x,y): return [[a*b for a,b in zip(r,s)] for r,s in zip(x,y)]
def mm(x,y): return [[sum(a*b for a,b in zip(r,c)) for c in zip(*y)] for r in x]
def pair(op,x,y,h):
    a,da=x;b,db=y
    if op=='add': return add(a,b),add(da,db)
    f={'had':had,'mm':mm}[op]
    return f(a,b),add(add(f(a,db),f(da,b)),scale(h,f(da,db)))

def rec_oracle(n,env,ds,h):
    s,a,b=zip(env,ds)
    for _ in range(n):
        z=pair('add',pair('mm',a,s,h),b,h);s=pair('had',z,z,h)
    return s

GATED_CTX=[(2,3),(2,3),(3,1),(1,3),(2,1),(2,1)]
def gated():
    s=(2,3);c=(2,1)
    decay=bin('had',s,var(s,1),var(s,0))
    err=bin('add',c,var(c,4),bin('had',c,lit(c,-1),bin('mm',c,decay,var((3,1),2))))
    return bin('add',s,decay,bin('mm',s,bin('had',c,var(c,5),err),var((1,3),3)))

def gated_oracle(env,ds,h):
    s,a,k,kt,v,b=zip(env,ds)
    decay=pair('had',a,s,h)
    neg=([[-1],[-1]],[[0],[0]])
    err=pair('add',v,pair('had',neg,pair('mm',decay,k,h),h),h)
    return pair('add',decay,pair('mm',pair('had',b,err,h),kt,h),h)

def make():
    env=[[[1,0],[0,1]],[[1,1],[0,1]],[[0,1],[1,0]]];ds=[[[0,1],[0,0]],[[0,0],[1,0]],[[1,0],[0,0]]]
    re=[[[0,1,2],[1,2,3]],[[0,-1],[1,0],[2,1]]];rd=[[[1,0,0],[0,1,0]],[[-1,0],[0,-1],[0,0]]]
    cases=[]
    for name,n,h in [('rect-finite',None,1),('rect-tangent',None,0),('rec-finite',2,1),('rec-tangent',2,0),('rec-deformation',2,-2),('rec-zero',0,1)]:
        if n is None:
            x,d=pair('mm',*list(zip(re,rd)),h);t=bin('mm',(2,2),var((2,3),0),var((3,2),1));ctx=[[2,3],[3,2]];e,dd=re,rd
        else:
            x,d=rec_oracle(n,env,ds,h);t=recurrence(n);ctx=[[2,2]]*3;e,dd=env,ds
        cases.append(dict(name=name,term=t,context=ctx,env=e,directions=dd,h=h,old=x,delta=d,endpoint=add(x,scale(h,d))))
    ge=[[[0,1,2],[1,2,3]],[[1,1,1],[1,1,1]],[[-1],[0],[1]],[[-1,0,1]],[[1],[2]],[[1],[1]]]
    gd=[[[1,0,0],[0,1,0]],[[1,1,1],[1,1,1]],[[0],[1],[0]],[[0,1,0]],[[-1],[-1]],[[-1],[-1]]]
    for name,h in [('gated-finite',1),('gated-tangent',0)]:
        x,d=gated_oracle(ge,gd,h)
        cases.append(dict(name=name,term=gated(),context=[list(s) for s in GATED_CTX],env=ge,directions=gd,h=h,old=x,delta=d,endpoint=add(x,scale(h,d))))
    edits=[]
    old=rec_oracle(2,env,ds,1)[0]
    for name,edit,n in [('keep',{'op':'keep'},2),('replace-same',{'op':'replace','term':recurrence(2)},2),('resize',{'op':'resize','count':1},1)]:
        x,d=rec_oracle(n,env,ds,1);new=add(x,d)
        edits.append(dict(name=name,term=recurrence(2),edit=edit,target=recurrence(n),context=[[2,2]]*3,env=env,directions=ds,old=old,new=new,delta=add(new,scale(-1,old))))
    return dict(schema='cgb-v142-tensor-1',origin='manual-python-integer-oracle',cases=cases,edits=edits)

if __name__=='__main__': Path(__file__).with_name('provisional.json').write_text(json.dumps(make(),indent=2)+'\n')
