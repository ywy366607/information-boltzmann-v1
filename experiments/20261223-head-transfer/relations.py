"""Per-relation history probe; CPU only until core review."""
from recursive import torch, F, H, step_block, start, process_time, sys, json
from pathlib import Path
from torch import nn


def episode(w, net, batch, testing=False, setting=None):
    steps = 24 if testing else 12
    n = batch*steps
    if testing:
        role = torch.rand(batch,H).argsort(1)
        flipped = (torch.arange(steps)[:,None,None]//8 == 1) & (role>=2)
        high = (role%2==0) ^ flipped
    else:
        switches = torch.rand(steps,batch,H)<.10
        switches[0] = torch.rand(batch,H)<.5
        high = switches.cumsum(0)%2==1
    rho = torch.where(high,.95,.0).reshape(n,H,1,1)
    old,noise = torch.randn(2,n,H,H,H)*.5
    new = rho*old+(1-rho**2).sqrt()*noise

    def ask(t):
        return F.normalize(torch.randn(t,n,H,1,H),dim=-1)

    def learn(s,x,y):
        return step_block('D',w,s,(x,y,y,torch.ones_like(y[...,:1]),None,None),'off')[0]

    x,q,demo,back,test = map(ask,(8,2,8,8,8))
    if setting:
        basis = torch.linalg.qr(torch.randn(n,H,H,H)).Q
        x = basis[:,:,[0,1,2,2]].permute(2,0,1,3).unsqueeze(-2)
        q = basis[:,:,[0,1,3,3]].permute(2,0,1,3).unsqueeze(-2)
        difficulty = {'easy':0.,'mixed':1.}.get(setting,setting)
        if difficulty < 1:
            rho = 1-difficulty*(1-rho)
            new = rho*old+(1-rho**2).sqrt()*noise
        noise_sd = .04*difficulty
        mem = learn(start(n),x,x@old + noise_sd*torch.randn_like(x))
        expected,actual = q@mem,q@new + noise_sd*torch.randn_like(q)
    else:
        mem = learn(start(n),x,x@old)
        expected,actual = q@mem,q@new
    features = torch.cat((expected.square(),actual.square(),expected*actual),-1).mean((0,3))
    hist,_ = net[0](features.reshape(steps,batch*H,-1))
    # Shift before both decisions: current relationship evidence is only available next time.
    gates = net[1](torch.cat((torch.zeros_like(hist[:1]),hist[:-1]))).sigmoid().view(steps,batch,H,2)

    def evaluate(g):
        forward,reverse = g.view(n,H,1,1,2).unbind(-1)
        child = learn(start(n),demo,(demo@mem)*forward)
        child = learn(child,q,actual)
        updated = learn(mem,back,back@child)
        revised = mem+reverse*(updated-mem)
        def error(diff):
            return (test@diff).square().mean((0,3,4)).view(steps,batch,H)
        if testing and setting:
            return [error(child-new).mean().item(),error(revised-old).mean().item(),
                    *[(basis@diff).square().mean((0,1,3)).tolist() for diff in (child-new,revised-old)]]
        return error(child-new),error(revised-old)

    if not testing:
        a,b = evaluate(gates)
        return (a+b).mean()
    if setting:
        return {name:evaluate(gates*torch.tensor(mask)) for name,mask in
                [('none',[0,0]),('forward',[1,0]),('back',[0,1]),('both',[1,1])]} | {
                    'open':evaluate(torch.ones_like(gates)), 'gain':gates.mean((0,1,2)).tolist()}
    arms = dict(learn=gates, off=torch.zeros_like(gates), on=torch.ones_like(gates),
                pool=gates.mean(2,keepdim=True).expand_as(gates).contiguous(),
                shuffle=gates.roll(1,2), frozen=torch.cat((gates[:8],gates[8:9].expand(16,-1,-1,-1))))
    scores = {}
    for name,g in arms.items():
        a,b = evaluate(g)
        scores[name] = [a.mean().item(),b.mean().item(),a[high].mean().item(),a[~high].mean().item(),
                        b[high].mean().item(),b[~high].mean().item()]
    scores['gates'] = torch.stack([gates[:,role==j].mean(1) for j in range(H)]).tolist()
    return scores


def trial(row):
    torch.manual_seed(row['seed']+92300)
    w = torch.tensor(row['novel']['params'])
    net = nn.ModuleList([nn.GRU(12,8),nn.Linear(8,2)])
    opt = torch.optim.Adam(net.parameters(),lr=.035)
    for _ in range(72):
        loss = episode(w,net,6)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        result = episode(w,net,48,True)
        result['parameters'] = nn.utils.parameters_to_vector(net.parameters()).tolist()
        return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    t = process_time()
    rows = [trial(r) for r in json.loads((root/'recursive.json').read_text())['D']]
    with (root/'relations.json').open('x') as f:
        json.dump(rows,f)
    for key in ('learn','off','on','pool','shuffle','frozen'):
        print(key,torch.tensor([r[key] for r in rows]).mean(0).tolist())
    print(torch.tensor([r['gates'] for r in rows]).mean(0)[:,[0,7,8,10,15,16,18,23]])
    print('CPU',process_time()-t)
