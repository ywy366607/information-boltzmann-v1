"""Implicit address learning via future use. CPU diagnostic until core review."""
from pathlib import Path
from recursive import torch, F, H, start, step_block, sys, json, process_time


def rotation(*shape):
    q,r = torch.linalg.qr(torch.randn(*shape,H,H))
    return q*r.diagonal(dim1=-2,dim2=-1).sign().unsqueeze(-2)


def sample(n, coords=None):
    # Independent random key coordinates for every history and head.
    if coords is None:
        coords = rotation(n,H)
    x = F.normalize(torch.randn(13,n,H,1,H),dim=-1)
    pick = torch.randint(H,(13,n,H))
    selected = F.one_hot(pick,H).bool().unsqueeze(-1)
    keys = torch.where(selected, x@coords, F.normalize(torch.randn(13,n,H,H,H),dim=-1))
    values = torch.randn(12,n,H,H,H)
    outcomes = (values*selected[:-1]).sum(-2,keepdim=True) + .15*torch.randn_like(x[:-1])
    maps = rotation(n,H,H)*.7
    truth = (maps*selected[-1].unsqueeze(-1)).sum(2)
    return x,keys,values,outcomes,maps,truth,pick[-1],rotation(n,H).permute(2,0,1,3).unsqueeze(-2),F.normalize(torch.randn(16,n,H,1,H),dim=-1)


def probe(w,params,data,mode='learn',history=12):
    x,keys,values,outcomes,maps,truth,index,demos,test = data
    n = len(index)
    encode,decode = params
    def store(k,v):
        return step_block('D',w,start(n),(k,v,v,torch.ones_like(v[...,:1]),None,None),'off')[0]
    attention = (F.normalize(outcomes,dim=-1)@encode@F.normalize(values,dim=-1).mT).softmax(-1)
    support = attention@keys[:-1]
    s = store(x[:history],support[:history])
    if mode=='address':
        return s
    if mode=='detach':
        s = s.detach()
    if mode=='shuffle':
        s = s.roll(1,0)
    if mode=='cut':
        s = s*0
    q = F.normalize(x[-1]@s,dim=-1)
    options = keys[-1]
    if mode=='switch':
        options = options @ rotation(n,H)
    weights = (q@decode@options.mT).softmax(-1).squeeze(-2)
    if mode=='oracle':
        weights = F.one_hot(index,H).float()
    chosen = (weights[...,None,None]*maps).sum(2)
    child = store(demos,demos@chosen)
    loss = (test@child-test@truth).square().mean()
    return loss,(weights.argmax(-1)==index).float().mean()


def trial(row, export=False):
    w = torch.tensor(row['novel']['params'])
    output = {}
    for mode in ('learn','detach'):
        torch.manual_seed(740000+row['seed'])
        params = torch.nn.Parameter(.1*torch.randn(2,H,H))
        opt = torch.optim.Adam([params],lr=.12)
        for _ in range(144):
            loss,_ = probe(w,params,sample(24),mode)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if export:
            return params.detach()
        with torch.no_grad():
            data = sample(192)
            for arm in (('learn','cut','shuffle','switch','oracle') if mode=='learn' else ('detach',)):
                output[arm] = [v.item() for v in probe(w,params,data,arm)]
            if mode=='learn':
                for length in (1,4,8):
                    output[str(length)] = [v.item() for v in probe(w,params,data,history=length)]
    return output


if __name__=='__main__':
    root = Path(sys.argv[1])
    ds = json.loads((root/'recursive.json').read_text())['D']
    torch.manual_seed(91)
    data = sample(64)
    for mode in ('cut','oracle'):
        print('dev',mode,probe(torch.tensor(ds[0]['novel']['params']),torch.eye(H).repeat(2,1,1),data,mode),flush=True)
    if len(sys.argv)>2:
        t = process_time()
        rows = [trial(row) for row in ds]
        with (root/'discover.json').open('x') as f:
            json.dump(rows,f)
        for arm in rows[0]:
            print(arm,torch.tensor([r[arm] for r in rows]).mean(0).tolist(),sum(r['learn'][0]<r[arm][0] for r in rows))
        print('CPU',process_time()-t)
