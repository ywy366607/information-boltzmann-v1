"""A–F CPU operator study, expires at core review. No body or archive."""
import json
import sys
from time import process_time
import torch
from future import H, F, identity, start, admit_association_content


# Per-stream permutation is hidden. Two rules share observations, not query vectors.
def stream(seed, n, cycles, novel=False):
    g = torch.Generator().manual_seed(seed)
    for _ in range(cycles):
        a,b,c,d = torch.linalg.qr(torch.randn(4,n,H,H,generator=g)).Q
        order = torch.rand(n,H,generator=g).argsort(1)
        for ids in ([0,0,1,1],[0,2,1,2],[0,0,1,1],[3,3,1,1],[0,1,2,3],[2,2,2,2]):
            index = torch.tensor(ids)[order]
            pair = (index[:,:,None]==index[:,None]).float()-identity
            x = F.normalize(torch.randn(16,n,H,1,H,generator=g),dim=-1)
            u,v = x @ a[:,None], x @ b[:,None]
            combo = (1.4*u).tanh() @ b[:,None] if novel else (u+v)*.707
            if novel:
                combo = (1.3*combo).tanh() @ c[:,None]
            bank = torch.stack((u,v,combo,-u),dim=-1)
            y = bank.gather(-1,index[None,:,:,None,None,None].expand(*x.shape,1)).squeeze(-1)
            mask = (torch.rand(16,n,H,1,1,generator=g)<.5).float()
            noise = torch.rand(16,n,H,1,1,generator=g)<.04
            yield x, y, torch.where(noise,-y,y)*mask, mask, pair, order


def step_block(mode, w, s, data, control='', edge_mask=None):
    xs, target, ys, masks, pair, order = data
    local, live, losses = [], [], []
    for x,y,mask,truth in zip(xs,ys,masks,target):
        flat = s.flatten(2)
        z = F.normalize(flat,dim=-1)
        score = w[0]*(z @ z.mT)+w[1]
        if mode in 'DEF':
            # One probe per receiver. Compare all heads on the same direction.
            base = s if mode!='D' else torch.diag(torch.tensor([1.,.75,.5,.25])).expand_as(s)
            change = w[6].tanh()*(x @ base @ base.mT)

            def compare(direction):
                resp = F.normalize(direction @ s[:,None],dim=-1)
                self_resp = F.normalize(direction.squeeze(2) @ s,dim=-1)
                return (resp.squeeze(-2)*self_resp).sum(-1)

            probe = x.unsqueeze(2)
            score = score + w[7]*compare(probe+change.unsqueeze(2))
            if mode=='F':
                detached = w[7]*compare(probe+change.detach().unsqueeze(2))
                write_score = w[0]*(z @ z.mT)+w[1]+detached
        edges = score.sigmoid()*(1-identity)
        if mode=='A' or control=='off':
            edges = torch.zeros_like(edges)
        elif mode=='O':
            edges = pair / pair.sum(-1,keepdim=True).clamp_min(1)
        read = x @ s
        mix = ((flat + edges @ flat)/(1+edges.sum(-1,keepdim=True))).view_as(s)
        out = x @ mix
        local.append((read.detach()-truth).square().mean((-1,-2)))
        live.append((out.detach()-truth).square().mean())
        losses.append(((out-y).square()*mask).mean())
        alpha,beta = .96,.75
        if mode in 'DEF':
            err = (read-y).square().mean((-1,-2),keepdim=True)*mask
            alpha = (3.178054+w[2]+w[3]*err).sigmoid()
            beta = (1.098612+w[4]+w[5]*err).sigmoid()
        delta = beta*mask*(x.mT @ (y-alpha*read))
        proposal = alpha*s + delta
        if mode not in 'AB' and control!='off':
            links = write_score.sigmoid()*(1-identity) if mode=='F' else edges
            if edge_mask is not None:
                links = links * edge_mask
            msg = (links @ delta.flatten(2)).view_as(s)
            proposal = proposal + (msg.roll(1,0) if control=='shuffle' else msg)
        s = admit_association_content(proposal,2.)
    return s, torch.stack(losses).mean(), torch.stack(local), torch.stack(live)


def initial():
    return torch.tensor([2.,-2.,0.,0.,0.,0.,.4,.4],requires_grad=True)


def fit(mode, seed):
    w = initial()
    if mode in 'AO':
        return w.detach()
    s = start(24)
    m = v = 0.
    for i,data in enumerate(stream(seed,24,8),1):
        s,loss,_,_ = step_block(mode,w,s.detach(),data)
        grad, = torch.autograd.grad(loss,w)
        m,v = .9*m+.1*grad,.999*v+.001*grad.square()
        with torch.no_grad():
            w -= .07*(m/(1-.9**i))/((v/(1-.999**i)).sqrt()+1e-8)
    return w.detach()


@torch.no_grad()
def evaluate(mode,w,seed,novel):
    s = start(64)
    result = dict(local=[],live=[],tail=[],params=w.tolist())
    for j,data in enumerate(stream(seed+20000,64,1,novel)):
        x,y,obs,mask,_,order = data
        if j==5:
            # Head 0 receives no local correction. After 8 steps close all edges.
            for erase in (False,True):
                for control in ('','off','shuffle'):
                    fork = s.clone()
                    if erase:
                        fork[:,0] = 0.
                    masked = obs.clone(),mask.clone()
                    for t in masked:
                        t[:,:,0] = 0.
                    fdata = (x,y,*masked,*data[4:])
                    for lo,hi in ((0,8),(8,16)):
                        chunk = tuple(t[lo:hi] for t in fdata[:4])+data[4:]
                        fork,_,err,_ = step_block(mode,w,fork,chunk,control if not lo else 'off')
                    result[('erase_' if erase else 'keep_')+(control or 'on')] = err[:,:,0].mean().item()
        s,_,err,live = step_block(mode,w,s,data)
        result['local'].append(err.mean().item())
        result['live'].append(live.mean().item())
        result['tail'].append(err[-4:].mean().item())
        if j==3:
            result['flip'] = err[-4:,order<2].mean().item()
            result['other'] = err[-4:,order>=2].mean().item()
    return result


def calibrate():
    data = next(stream(91,24,1))
    w = initial()
    e,f = [step_block(m,w,start(24),data) for m in 'EF']
    assert all(torch.equal(a,b) for a,b in zip(e,f))
    g,h = (torch.autograd.grad(row[1],w)[0] for row in (e,f))
    print('E/F identical; projection gradients',g[6].item(),h[6].item())
    assert g[6]!=h[6] and h[6]!=0
    for m in 'AO':
        r = evaluate(m,w,91,True)
        print(m,sum(r['local'])/6,r['erase_on'],r['erase_off'])


if __name__=='__main__':
    calibrate()
    if len(sys.argv)>1:
        results = {}
        for mode in 'ABCDEFO':
            rows = []
            for seed in range(71,77):
                t = process_time()
                w = fit(mode,seed)
                row = dict(seed=seed,train=process_time()-t,seen=evaluate(mode,w,seed,False))
                t = process_time()
                row['novel'] = evaluate(mode,w,seed,True)
                row['test'] = process_time()-t
                rows.append(row)
            results[mode] = rows
            scores = torch.tensor([r['novel']['local'] for r in rows])
            print(mode, scores.mean().item(),scores.mean(0).tolist(),flush=True)
        with open(sys.argv[1],'x') as f:
            json.dump(results,f,allow_nan=False)
