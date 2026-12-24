"""Complementary evidence probe. CPU only until core review."""
from relations import episode, torch, nn, Path, sys, json, process_time


def trial(row, previous, dev=False):
    seed = 91 if dev else row['seed']
    torch.manual_seed(18100+seed)
    w = torch.tensor(row['novel']['params'])
    net = nn.ModuleList([nn.GRU(12,8),nn.Linear(8,2)])
    if dev:
        with torch.no_grad():
            return episode(w,net,16,True,'easy')
    opt = torch.optim.Adam(net.parameters(),lr=.035)
    for i in range(72):
        loss = episode(w,net,6,setting='easy' if i<24 else 'mixed')
        opt.zero_grad()
        loss.backward()
        opt.step()
    result = {}
    with torch.no_grad():
        for label in ('trained','old'):
            if label=='old':
                nn.utils.vector_to_parameters(torch.tensor(previous['parameters']),net.parameters())
            torch.manual_seed(19100+seed)
            for stage in ('easy','mixed'):
                result[label+'_'+stage] = episode(w,net,24,True,stage)
    return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    t = process_time()
    weights = json.loads((root/'recursive.json').read_text())['D']
    old = json.loads((root/'relations.json').read_text())
    dev = trial(weights[0],old[0],True)
    print('calibration',dev['none'][:2],dev['open'][:2],flush=True)
    if len(sys.argv)>2:
        rows = [trial(r,p) for r,p in zip(weights,old)]
        with (root/'complement.json').open('x') as f:
            json.dump(rows,f)
        for key in rows[0]:
            print(key,{a:torch.tensor([r[key][a][:2] for r in rows]).mean(0).tolist() for a in rows[0][key]})
        print('CPU',process_time()-t)
