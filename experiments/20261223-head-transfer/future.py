"""CPU probe of support gradients (#61), expires after core review."""
import json
import sys
from time import process_time
import torch
import torch.nn.functional as F

sys.path.insert(0, 'E:/mengli-runs/oldbody_inventory_20261224/src_c6acc16b')
from scripts.ib_local.gated_deltanet import admit_association_content

torch.set_num_threads(1)
H = 4
identity = torch.eye(H)


def flow(g, batch, cycles):
    def rand(*size):
        return torch.randn(*size, generator=g)
    for _ in range(cycles):
        a, b, c, d = (rand(batch, 1, H, H)*.5 for _ in range(4))
        order = rand(batch, H).argsort(1)
        for phase, maps in enumerate(((a,a,b,b), (a,b,a,b), (a,a,b,b),
                                      (a,b,(a+b)*.707,(a+b)*.707), (a,b,c,d), (c,c,d,d))):
            rule = torch.cat(maps, 1)[torch.arange(batch)[:,None],order]
            pair = (rule.flatten(2)[:,:,None] == rule.flatten(2)[:,None]).all(-1).float()-identity
            x = F.normalize(rand(16,batch,H,1,H), dim=-1)
            y = x @ rule
            mask = torch.rand(16,batch,H,1,1,generator=g) < .5
            noisy = torch.rand(16,batch,H,1,1,generator=g) < .04
            yield phase, pair, x, y, torch.where(noisy,-y,y)*mask, mask.float()


def block(mode, w, state, data, control=None):
    phase, pair, xs, truth, ys, masks = data
    losses, local, live = [], [], []
    for t,(x,y,mask) in enumerate(zip(xs,ys,masks)):
        flat = state.flatten(2)
        norm = F.normalize(flat,dim=-1)
        score = norm @ norm.mT
        edges = (w[0]*score + w[1]).sigmoid()*(1-identity)
        if mode == 'A':
            edges = torch.zeros_like(edges)
        if mode == 'O':
            edges = pair
        if control == 'off':
            edges = torch.zeros_like(edges)
        predicted = x @ state
        mixed = ((flat + edges @ flat)/(1+edges.sum(-1,keepdim=True))).view_as(state)
        out = x @ mixed
        local.append((predicted.detach()-truth[t]).square().mean())
        live.append((out.detach()-truth[t]).square().mean())
        losses.append(((out-y).square()*mask).mean())
        alpha, beta = .96, .75
        if mode in ('C','D','E'):
            err = (predicted-y).square().mean((-2,-1),keepdim=True)
            alpha = (3.178054+w[2]+w[3]*err*mask).sigmoid()
            beta = (1.098612+w[4]+w[5]*err).sigmoid()
        delta = beta*mask*(x.mT @ (y-alpha*predicted))
        proposal = alpha*state + delta
        if mode in ('D','E','O'):
            msg = (edges @ delta.flatten(2)).view_as(state)
            if control == 'shuffle':
                msg = msg.roll(1,0)
            proposal = proposal + (msg.detach() if mode=='E' else msg)
        state = admit_association_content(proposal, 2.)
    return state, torch.stack(losses).mean(), torch.stack(local), torch.stack(live)


def start(batch):
    return torch.zeros(batch,H,H,H)


def initial():
    return torch.tensor([2.,-2.,0.,0.,0.,0.],requires_grad=True)


def train(mode, seed):
    w = initial()
    if mode in ('A','O'):
        return w.detach()
    state = start(24)
    m = v = 0.
    for i,data in enumerate(flow(torch.Generator().manual_seed(seed),24,10),1):
        state,loss,_,_ = block(mode,w,state.detach(),data)
        grad, = torch.autograd.grad(loss,w)
        m, v = .9*m+.1*grad, .999*v+.001*grad.square()
        with torch.no_grad():
            w -= .07*(m/(1-.9**i))/((v/(1-.999**i)).sqrt()+1e-8)
    return w.detach()


@torch.no_grad()
def test(mode,w,seed):
    state = start(64)
    scores = []
    for data in flow(torch.Generator().manual_seed(seed+10000),64,1):
        if data[0] == 5:
            off = block(mode,w,state,data,'off')[2]
            shuffle = block(mode,w,state,data,'shuffle')[2]
        state,_,local,live = block(mode,w,state,data)
        scores.append([local.mean().item(),live.mean().item(),local[-4:].mean().item()])
    return dict(scores=scores, off=off.mean().item(), shuffle=shuffle.mean().item(), params=w.tolist())


def calibrate():
    data = next(flow(torch.Generator().manual_seed(91),24,1))
    w = initial()
    d,e = [block(mode,w,start(24),data) for mode in 'DE']
    assert all(torch.equal(x,y) for x,y in zip(d,e))
    gd,ge = [torch.autograd.grad(row[1],w)[0] for row in (d,e)]
    print('D/E forward identical; read grad E',ge[:2].norm().item(),'gradient difference',(gd-ge).norm().item())
    assert ge[:2].norm()>0 and (gd-ge).norm()>0
    for mode in 'AO':
        print(mode, test(mode,initial(),91)['scores'][0])


if __name__ == '__main__':
    calibrate()
    if len(sys.argv)>1:
        results = {}
        for mode in 'ABCDEO':
            t = process_time()
            rows = [test(mode,train(mode,seed),seed) for seed in range(61,67)]
            scores = torch.tensor([r['scores'] for r in rows])
            results[mode] = dict(rows=rows,cpu_s=process_time()-t)
            print(mode,results[mode]['cpu_s'],scores.mean((0,1)).tolist(),scores[:,:,0].mean(0).tolist(),flush=True)
        with open(sys.argv[1],'x') as f:
            json.dump(results,f,allow_nan=False)
