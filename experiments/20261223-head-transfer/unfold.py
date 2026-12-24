"""Frozen-head unfolding against independent queries; expires at core review."""
from reciprocal import trial, torch, F, H, step_block, start, Path, json, sys, process_time


def probe(w,b,target,g):
    n = len(b)
    def queries(count):
        return F.normalize(torch.randn(n,count,H,generator=g),dim=-1)
    val,test = queries(2),queries(32)

    def teach(s,x,y):
        k,v = [t.transpose(0,1)[:,:,None,None,:].expand(-1,-1,H,1,-1) for t in (x,y)]
        return step_block('D',w,s,(k,v,v,torch.ones_like(v[...,:1]),None,None),'off')[0]

    def loss(q,s):
        return (q@(s[:,0]-target)).square().mean((1,2))

    empty = start(n)
    out = dict(empty=loss(test,empty).mean().item(),real=loss(test,teach(empty,val,val@target)).mean().item())
    draws = [queries(8) for _ in range(4)]
    for mode in ('fresh','recursive'):
        scores, held, corrected = [],[],[]
        for x in draws:
            if mode=='recursive':
                trail = [x[:,:1]]
                for _ in range(7):
                    trail.append(F.normalize(trail[-1]@b,dim=-1))
                x = torch.cat(trail,1)
            s = teach(empty,x,x@b)
            scores.append(loss(val,s))
            held.append(loss(test,s))
            corrected.append(loss(test,teach(s,val,val@target)))
        pick = torch.stack(scores).argmin(0)
        out[mode] = torch.stack(held).mean().item()
        out[mode+'_select'] = torch.stack(held)[pick,torch.arange(n)].mean().item()
        out[mode+'_correct'] = torch.stack(corrected).mean().item()
    return out


if __name__=='__main__':
    t = process_time()
    root = Path(sys.argv[1])
    rows = json.loads((root/'recursive.json').read_text())['D']
    results = {}
    for shared in (True,False):
        runs = [trial(r,shared,probe) for r in rows]
        results[str(shared)] = runs
        for key in runs[0]:
            v = torch.tensor([r[key] for r in runs])
            print(shared,key,'min/median/mean/max',torch.quantile(v,.0).item(),torch.quantile(v,.5).item(),v.mean().item(),v.max().item())
    with (root/'unfold.json').open('x') as f:
        json.dump(results,f)
    print('CPU',process_time()-t)
