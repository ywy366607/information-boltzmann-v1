"""Frozen D, directed write cuts. CPU only; expires after core review."""
import json
import sys
from time import process_time
from pathlib import Path
from recursive import torch, F, H, start, step_block


@torch.no_grad()
def trial(row, shared, unfold=None):
    n = 128
    w = torch.tensor(row['novel']['params'])
    g = torch.Generator().manual_seed(51000+row['seed'])
    basis = torch.linalg.qr(torch.randn(n,H,H,generator=g)).Q
    values = .5*torch.randn(n,H,H,H,generator=g)
    if shared:
        values[:,1:,:3] = values[:,:1,:3].clone()
    maps = basis[:,None].mT @ values
    xs = F.normalize(torch.randn(24,n,H,1,H,generator=g),dim=-1)
    ys = xs @ maps

    def run(s, sender, targets, t, steps):
        x,y = xs[t:t+steps],ys[t:t+steps]
        mask = torch.zeros_like(y[...,:1])
        mask[:,:,sender] = 1
        links = torch.zeros(H,H)
        for h in targets:
            links[h,sender] = 1
        return step_block('D',w,s,(x,y,y*mask,mask,None,None),edge_mask=links)[0]

    def error(s,h):
        return (basis @ s[:,h]-values[:,h]).square().mean(-1)

    if unfold is not None:
        b = run(run(start(n),0,[1],0,8),1,[],8,8)[:,1]
        return unfold(w, b, maps[:,0], g)

    result = {}
    for forward in (0,1):
        s = run(start(n),0,[1] if forward else [],0,8)
        result[f'B{forward}'] = error(s,1).mean().item()
        for label in ('keep','erase'):
            branch = s.clone()
            if label=='erase':
                branch[:,0] = 0
            for back in (0,1):
                end = run(branch,1,[0] if back else [],8,8)
                result[f'{label}{forward}{back}'] = error(end,0).mean().item()
    for sources in ('none','A','B','AB'):
        s = run(start(n),0,[1,2] if 'A' in sources else [1],0,8)
        s = run(s,1,[0,2] if 'B' in sources else [0],8,8)
        errors = [error(s,2)]
        for t in range(16,24):
            s = run(s,2,[],t,1)
            errors.append(error(s,2))
        e = torch.stack(errors)
        costs = torch.where(e.mean(-1)<=.1,torch.arange(9)[:,None],9).amin(0)
        result[sources] = dict(curve=e.mean((1,2)).tolist(), private=e[:,:,3].mean(1).tolist(),
                               shared=e[:,:,:3].mean((1,2)).tolist(), cost=costs.float().mean().item())
    return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    rows = json.loads((root/'recursive.json').read_text())['D']
    t = process_time()
    out = {}
    for label in ('shared','independent'):
        runs = [trial(r,label=='shared') for r in rows]
        out[label] = runs
        for k,v in runs[0].items():
            if isinstance(v,dict):
                print(label,k,{m:torch.tensor([r[k][m] for r in runs]).mean(0).tolist() for m in v})
            else:
                a = torch.tensor([r[k] for r in runs])
                print(label,k,'min median mean max',torch.quantile(a,torch.tensor([0.,.5,1.])).tolist(),a.mean().item())
    with (root/'reciprocal.json').open('x') as f:
        json.dump(out,f)
    print('CPU',process_time()-t)
