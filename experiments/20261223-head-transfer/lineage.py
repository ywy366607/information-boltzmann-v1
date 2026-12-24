"""Frozen D, multigeneration teaching; CPU diagnostic until core review."""
import json
import sys
from pathlib import Path
from time import process_time
from recursive import F, torch, start, step_block, H


@torch.no_grad()
def trial(row, router=None):
    g = torch.Generator().manual_seed(row['seed']+71000)
    n = 128
    w = torch.tensor(row['novel']['params'])
    truth = torch.randn(n,1,H,H,generator=g)*.5

    def ask(t):
        return F.normalize(torch.randn(t,n,H,1,H,generator=g),dim=-1)

    def learn(s,x,y):
        return step_block('D',w,s,(x,y,y,torch.ones_like(y[...,:1]),None,None),'off')[0]

    test = ask(32)
    def error(s):
        return ((test @ (s-truth))**2).mean().item()

    def teach(parent,queries,mode,evidence):
        x = queries.transpose(0,1).reshape(n,-1,H)
        answers = x[:,None] @ parent
        if mode in ('learned','shuffled','constant'):
            return router(parent,queries,evidence,evidence@truth,mode)
        if mode in ('uniform','synthetic'):
            out = answers.mean(1)
        else:
            q = evidence.transpose(0,1).reshape(n,-1,H)
            residual = ((q[:,None] @ (parent-truth))**2).mean(-1)
            stable = residual.mean(-1,keepdim=True)
            weights = (x @ q.mT).square()
            weights = weights/weights.sum(-1,keepdim=True)
            conditional = (residual-stable) @ weights.mT
            score = {'stable':stable,'context':conditional,'both':stable+conditional}[mode]
            out = (answers*(-10*score).softmax(1).unsqueeze(-1)).sum(1)
        return out.reshape(n,len(queries),H,1,H).transpose(0,1)

    x = ask(8)
    root = learn(start(n),x,x@truth)
    pairs = [(ask(8),ask(2)) for _ in range(3)]
    back = ask(8)
    direct = root
    for _,q in pairs:
        direct = learn(direct,q,q@truth)
    results = dict(root=error(root),direct=error(direct))
    modes = ('real','synthetic','uniform','stable','context','both','cut')
    evidence = [ask(2) if router is not None else q for _,q in pairs]
    for mode in modes if router is None else ('both','uniform','learned','shuffled','constant','no_root'):
        s = start(n) if mode in ('cut','no_root') else root
        curve = []
        for (queries,q),support in zip(pairs,evidence):
            child = start(n)
            if mode!='real':
                method = {'cut':'both','no_root':'learned'}.get(mode,mode)
                child = learn(child,queries,teach(s,queries,method,support))
            if mode!='synthetic':
                child = learn(child,q,q@truth)
            s = child
            curve.append(error(s))
        # No new evidence for the return, same decoder in every arm.
        curve.append(error(learn(root,back,teach(s,back,'uniform',None))))
        if mode in ('learned','no_root'):
            results[mode+'_return'] = error(learn(root,back,teach(s,back,'learned',evidence[-1])))
            if mode=='learned':
                results['self_return'] = error(learn(root,back,teach(root,back,'learned',evidence[-1])))
        results[mode] = curve
    return results


if __name__=='__main__':
    t = process_time()
    root = Path(sys.argv[1])
    data = [trial(row) for row in json.loads((root/'recursive.json').read_text())['D']]
    with (root/'lineage.json').open('x') as f:
        json.dump(data,f)
    for key in data[0]:
        print(key,torch.tensor([r[key] for r in data]).mean(0).tolist())
    print('CPU',process_time()-t)
