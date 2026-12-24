"""Learn source weights through downstream prediction. CPU probe until core review."""
from lineage import torch, F, H, start, step_block, trial, process_time, Path, json, sys
from torch import nn


class Blend(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(2,16),nn.SiLU(),nn.Linear(16,1,bias=False))

    def forward(self,parent,queries,support,observed,mode='learned'):
        n = len(parent)
        x,q,y = [t.transpose(0,1).reshape(n,-1,H) for t in (queries,support,observed)]
        err = (q[:,None]@parent-y[:,None]).square().mean(-1)
        similarity = (x@q.mT).square()
        inputs = torch.stack(torch.broadcast_tensors(err[:,:,None],similarity[:,None]),-1)
        weight = self.score(inputs).squeeze(-1).mean(-1).softmax(1)
        if mode=='constant':
            weight = weight.mean(-1,keepdim=True)
        if mode=='shuffled':
            weight = weight.roll(1,2)
        out = (weight[...,None]*(x[:,None]@parent)).sum(1)
        return out.reshape(n,len(queries),H,1,H).transpose(0,1)


def fit(row):
    torch.manual_seed(83000+row['seed'])
    net = Blend()
    n = 24
    w = torch.tensor(row['novel']['params'])
    def ask(t):
        return F.normalize(torch.randn(t,n,H,1,H),dim=-1)
    def learn(s,x,y):
        return step_block('D',w,s,(x,y,y,torch.ones_like(y[...,:1]),None,None),'off')[0]
    opt = torch.optim.Adam(net.parameters(),lr=.08)
    for _ in range(96):
        truth = torch.randn(n,1,H,H)*.5
        x,queries,q,fix,test = map(ask,(8,8,2,2,8))
        teacher = learn(start(n),x,x@truth)
        demo = net(teacher,queries,q,q@truth)
        child = learn(start(n),queries,demo)
        child = learn(child,fix,fix@truth)
        loss = (test@(child-truth)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


if __name__=='__main__':
    root = Path(sys.argv[1])
    t = process_time()
    data = []
    for row in json.loads((root/'recursive.json').read_text())['D']:
        net = fit(row)
        result = trial(row,net)
        result['params'] = torch.nn.utils.parameters_to_vector(net.parameters()).detach().tolist()
        data.append(result)
    with (root/'learn_teach.json').open('x') as f:
        json.dump(data,f)
    for k in ('both','uniform','learned','constant','shuffled','no_root'):
        a = torch.tensor([r[k] for r in data])
        print(k,a.mean(0).tolist(), 'learned wins',sum(r['learned'][2]<r[k][2] for r in data))
    print('CPU',process_time()-t)
