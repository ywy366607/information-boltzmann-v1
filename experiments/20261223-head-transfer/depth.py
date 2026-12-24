"""Frozen-D depth vs reuse, CPU only, expires after core review."""
import json
import sys
from pathlib import Path
from time import process_time
from recursive import F, H, start, step_block, torch


def trial(row):
    n = 64
    w = torch.tensor(row['novel']['params'])
    g = torch.Generator().manual_seed(91000+row['seed'])
    high = torch.randperm(n,generator=g)<n//2
    rho = torch.where(high,.9,.05)[:,None,None,None]

    def ask(t):
        return F.normalize(torch.randn(t,n,H,1,H,generator=g),dim=-1)

    def learn(s,x,y):
        return step_block('D',w,s,(x,y,y,torch.ones_like(y[...,:1]),None,None),'off')[0]

    def example():
        basis,upper = torch.linalg.qr(torch.randn(3,n,1,H,H,generator=g))
        u,v,r = basis*upper.diagonal(dim1=-2,dim2=-1).sign().unsqueeze(-2)
        x,z,teach,local,test = [ask(t) for t in (8,8,8,8,24)]
        a,b = learn(start(n),x,x@u),learn(start(n),z,z@v)
        old = u@v
        new = rho*old + (1-rho.square()).sqrt()*r
        return a,b,old,new,teach,local,test

    def error(y,target):
        return (y-target).square().mean((0,2,3,4))

    # Only a scalar writing gain persists across independent problems.
    logit = torch.zeros(n,requires_grad=True)
    pooled = torch.zeros(n,requires_grad=True)
    for _ in range(16):
        a,b,_,new,x,q,t = example()
        memory = learn(start(n),x,x@a@b)
        teaching = q@memory
        for p in (logit,pooled):
            child = learn(start(n),q,teaching*p.sigmoid()[None,:,None,None,None])
            child = learn(child,x[:2],x[:2]@new)
            loss = error(t@child,t@new).sum()
            grad, = torch.autograd.grad(loss,p)
            with torch.no_grad():
                p -= 8*(grad.mean() if p is pooled else grad)

    with torch.no_grad():
        a,b,old,new,x,q,t = example()
        demo,back = ask(8),ask(8)
        results = {}
        for mode in ('A','B','C','D','E','pool','shuffle'):
            gain = {'E':logit.sigmoid(),'pool':pooled.sigmoid(),
                    'shuffle':logit.sigmoid().roll(1)}.get(mode,torch.ones(n))
            def expand(k):
                first = k@a
                second = (k if mode=='A' else first)@b
                return (first+second)*.5 if mode=='A' else second
            now = error(expand(t),t@old)
            memory = learn(start(n),x,expand(x))*float(mode not in ('A','B'))
            stored = error(t@memory,t@old)
            # Only the old -> new write is removed in C. The old read stays available.
            init = learn(start(n),demo,(demo@memory)*gain[None,:,None,None,None])
            child = init*float(mode not in ('A','B','C'))
            zero = error(t@child,t@new)
            child = learn(child,q[:2],q[:2]@new)
            two = error(t@child,t@new)
            read = error((t@child + t@memory)*.5,t@new)
            child = learn(child,q[2:],q[2:]@new)
            eight = error(t@child,t@new)
            revised = learn(memory,back,back@child)
            returned = error(t@revised,t@old)
            metrics = dict(now=now,stored=stored,zero=zero,two=two,read=read,eight=eight,
                           returned=returned,gain=gain)
            results[mode] = {k:[v.mean().item(),v[high].mean().item(),v[~high].mean().item()]
                             for k,v in metrics.items()}
        return results


if __name__=='__main__':
    root = Path(sys.argv[1])
    begin = process_time()
    rows = [trial(row) for row in json.loads((root/'recursive.json').read_text())['D']]
    with (root/'depth.json').open('x') as f:
        json.dump(rows,f)
    for mode in rows[0]:
        print(mode,{k:[round(x,5) for x in torch.tensor([r[mode][k] for r in rows]).mean(0).tolist()]
                    for k in rows[0][mode]})
    print('CPU seconds',process_time()-begin)
