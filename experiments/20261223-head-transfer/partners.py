"""CPU partner transfer probe. Expires at core review."""
from relations import torch, nn, F, start, step_block, H, Path, sys, json, process_time


@torch.no_grad()
def trial(d, gate, rho, window=False):
    n = 96
    w = torch.tensor(d['novel']['params'])
    net = nn.ModuleList([nn.GRU(12,8),nn.Linear(8,2)])
    nn.utils.vector_to_parameters(torch.tensor(gate['parameters']),net.parameters())
    torch.manual_seed(31200+d['seed'])
    a,other = torch.randn(2,n,H,H,H)*.5
    b = rho*a+(1-rho*rho)**.5*other
    basis = torch.linalg.qr(torch.randn(n,H,H,H)).Q

    def ask(k):
        return F.normalize(torch.randn(k,n,H,1,H),dim=-1)

    def learn(s,x,y):
        return step_block('D',w,s,(x,y,y,torch.ones_like(y[...,:1]),None,None),'off')[0]

    def teach(receiver,sender,x,strength):
        return receiver+strength*(learn(receiver,x,x@sender)-receiver)

    def local(ids):
        return basis[:,:,ids].permute(2,0,1,3).unsqueeze(-2)

    def error(s,truth):
        return ((test@(s-truth))**2).mean().item()

    x,y = local([0,1,2]),local([0,1,3])
    init_a,init_b = learn(start(n),x,x@a),learn(start(n),y,y@b)
    test,swap = ask(32),ask(4)
    events = [(ask(4),ask(1),ask(1)) for _ in range(12)]
    if window:
        from time import perf_counter
        rows = {}
        for name in ('none','every','first','aligned','wrong','outward'):
            sa,sb = init_a,init_b
            h = torch.zeros(1,n*H,8)
            curve,elapsed = [],0.
            for t,(prompts,qa,qb) in enumerate(events):
                tick = perf_counter()
                if name=='every' or (not t and name!='none'):
                    f,r = net[1](h[0]).sigmoid().view(n,H,1,1,2).unbind(-1)
                    if name in ('aligned','wrong','outward'):
                        ab,ba = (x[-1:],y[-1:]) if name!='wrong' else (y[-1:],x[-1:])
                    else:
                        ix = ((prompts@sa)-(prompts@sb)).square().mean(-1,keepdim=True).argmax(0,keepdim=True)
                        ab = ba = prompts.gather(0,ix.expand(-1,-1,-1,-1,H))
                    sa,sb = teach(sa,sb,ba,r*(name!='outward')),teach(sb,sa,ab,f)
                elapsed += perf_counter()-tick
                before = [error(sa,a),error(sb,b)]
                tick = perf_counter()
                if name=='every':
                    expected,actual = qb@sa,qb@b
                    feat = torch.cat((expected.square(),actual.square(),expected*actual),-1).mean((0,3))
                    _,h = net[0](feat.reshape(1,n*H,12),h)
                sa,sb = learn(sa,qa,qa@a),learn(sb,qb,qb@b)
                elapsed += perf_counter()-tick
                curve.append(before+[error(sa,a),error(sb,b),elapsed])
            rows[name] = curve
        return rows
    arms,ends = {},{}
    for name,adapt,forward,back in [('alone',0,0,0),('fixed',0,0,1),('responsive',1,0,1),
                                    ('mutual_fixed',0,1,1),('mutual',1,1,1),('outward',1,1,0)]:
        sa,sb = init_a,init_b
        h = torch.zeros(1,n*H,8)
        for prompts,qa,qb in events:
            f,r = net[1](h[0]).sigmoid().view(n,H,1,1,2).unbind(-1)
            # The world can compare public predictions, not latent maps or test answers.
            diff = ((prompts@sa)-(prompts@sb)).square().mean(-1,keepdim=True)
            ix = diff.argmax(0,keepdim=True)*adapt
            q = prompts.gather(0,ix.expand(-1,-1,-1,-1,H))
            sa,sb = teach(sa,sb,q,r*back),teach(sb,sa,q,f*forward)
            expected,actual = qb@sa,qb@b
            feat = torch.cat((expected.square(),actual.square(),expected*actual),-1).mean((0,3))
            _,h = net[0](feat.reshape(1,n*H,12),h)
            sa,sb = learn(sa,qa,qa@a),learn(sb,qb,actual)
        ends[name] = sa,sb
        arms[name] = [error(sa,a),error(sb,b)]
    # Transfer only via common public examples; new recipients never shaped the teacher.
    for name,(sa,sb) in ends.items():
        arms[name] += [error(teach(init_a,sb,swap,1.),a),error(teach(init_b,sa,swap,1.),b)]
    return arms


if __name__=='__main__':
    root = Path(sys.argv[1])
    t = process_time()
    ds = json.loads((root/'recursive.json').read_text())['D']
    gates = json.loads((root/'relations.json').read_text())
    data = {}
    for rho in (1.,.95):
        rows = [trial(d,g,rho) for d,g in zip(ds,gates)]
        data[str(rho)] = rows
        for name in rows[0]:
            print(rho,name,torch.tensor([row[name] for row in rows]).mean(0).tolist())
    with (root/'partners.json').open('x') as f:
        json.dump(data,f)
    print('CPU seconds',process_time()-t)
