"""Frozen learned lookup in the eight-leaf probe. CPU only until review."""
import json
import sys
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from discover import torch, sample, probe, trial, rotation
from hierarchy import root, rotations, write


@torch.no_grad()
def measure(seed,w,params,arm):
    cpu,t = process_time(),perf_counter()
    torch.manual_seed(seed+41000)
    rng = np.random.default_rng(seed+42000)
    coords = rotation(12,4)
    history = sample(12,coords)
    setup = perf_counter()
    if arm in ('learn','shuffle'):
        s = probe(w,params,history,'address').numpy().reshape(-1,4,4)
        if arm=='shuffle':
            s = np.roll(s,1,0)
        decode = params[1].numpy()
    setup = perf_counter()-setup
    correct = kept = passed = taught = 0
    errors = []
    late = 0.
    for i,rot in enumerate(coords.numpy().reshape(-1,4,4)):
        pool = .6*rotations(rng,(8,))
        codes = rng.normal(size=(8,4))
        codes /= np.linalg.norm(codes,axis=-1,keepdims=True)
        permanent = codes.copy()
        bank,keys,ids = [],[],[]
        for k in range(8):
            tick = perf_counter()
            maps = np.concatenate((pool[:k+1],.6*rotations(rng,(7-k,))))
            codes[:k+1] = permanent[:k+1]
            codes[k+1:] = rotations(rng,(7-k,))[:,0]
            order = rng.permutation(8)
            examples = rotations(rng,(8,))
            check = rotations(rng,(8,))
            states = []
            for j in order:
                candidate = None
                if arm=='oracle' and j<k:
                    candidate = bank[ids.index(j)]
                elif arm in ('learn','shuffle') and bank:
                    idx = int(np.argmax(np.asarray(keys) @ (codes[j]@s[i]@decode)))
                    correct += int(j<k and ids[idx]==j)
                    candidate = bank[idx]
                if candidate is not None and np.mean((check[j]@(candidate-maps[j]))**2)<=.02:
                    state = candidate
                    kept += 1
                else:
                    state = np.zeros((4,4))
                    for x in examples[j]:
                        state = write(state,x[None],x[None]@maps[j],2.)
                    taught += 1
                states.append(state)
            if arm!='cold':
                # Store every item, not just those the world will repeat.
                bank,keys,ids = states,codes[order]@rot,list(order)
            test = rng.normal(size=(8,32,4))
            test /= np.linalg.norm(test,axis=-1,keepdims=True)
            pred,truth = test@np.stack(states),test@maps[order]
            leaf = ((pred-truth)**2).mean((1,2))
            top = ((root(pred)-root(truth))**2).mean()
            passed += int(max(leaf.max(),top)<=.02)
            errors.append([leaf.mean(),top])
            if k>=4:
                late += perf_counter()-tick
    return dict(wall=perf_counter()-t,cpu=process_time()-cpu,setup=setup,late=late,
                hit=correct/(48*28),kept=kept,passed=passed,example_bytes=taught*256,
                errors=np.mean(errors,axis=0).tolist())


if __name__=='__main__':
    path = Path(sys.argv[1])
    rows = []
    for i,row in enumerate(json.loads((path/'recursive.json').read_text())['D']):
        t = process_time()
        params = trial(row,export=True)
        r = dict(train=process_time()-t,params=params.tolist())
        modes = ['cold','learn','shuffle','oracle']
        for mode in modes[i%4:]+modes[:i%4]:
            r[mode] = measure(row['seed'],torch.tensor(row['novel']['params']),params,mode)
        rows.append(r)
    with (path/'address_cost.json').open('x') as f:
        json.dump(rows,f)
    for m in modes:
        print(m,{k:np.mean([r[m][k] for r in rows],axis=0).tolist() for k in rows[0][m]})
    print('train CPU',sum(r['train'] for r in rows))
