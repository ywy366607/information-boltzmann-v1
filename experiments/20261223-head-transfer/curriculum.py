"""Paired curriculum diagnostic, CPU only until core review."""
from relations import episode, torch, nn, Path, sys, json, process_time


def trial(row,arm):
    seed = row['seed']
    torch.manual_seed(18100+seed)
    w = torch.tensor(row['novel']['params'])
    net = nn.ModuleList([nn.GRU(12,8),nn.Linear(8,2)])
    opt = torch.optim.Adam(net.parameters(),lr=.035)
    order = list(range(72))
    if arm=='shuffle':
        order[:60] = torch.randperm(60).tolist()
    for i in order:
        torch.manual_seed(100000+100*seed+i)
        level = ['easy',.2,.4,.6,.8,'mixed'][i//12]
        loss = episode(w,net,6,setting=arm if arm in ('easy','mixed') else level)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.manual_seed(19100+seed)
    with torch.no_grad():
        return {s:episode(w,net,24,True,s) for s in ('easy','mixed')}


if __name__=='__main__':
    root = Path(sys.argv[1])
    t = process_time()
    rows = json.loads((root/'recursive.json').read_text())['D']
    data = {}
    for arm in ('easy','mixed','gradual','shuffle'):
        data[arm] = [trial(row,arm) for row in rows]
        for s in ('easy','mixed'):
            print(arm,s,{k:torch.tensor([r[s][k][:2] for r in data[arm]]).mean(0).tolist()
                         for k in ('none','back','both','gain')},flush=True)
    with (root/'curriculum.json').open('x') as f:
        json.dump(data,f)
    print('CPU seconds',process_time()-t)
