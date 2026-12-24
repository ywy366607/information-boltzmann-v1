"""Timed eight-leaf GDN reuse probe. CPU only, expires after review."""
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns, process_time_ns
import json
import sys
import numpy as np
from plastic import rotations, write


def root(y):
    while len(y)>1:
        y = np.tanh(.65*y[::2]+.55*y[1::2])
    return y[0]


def run(seed, arm, seconds):
    cpu,begin = process_time_ns(),perf_counter_ns()
    deadline = begin + seconds*1e9
    rng = np.random.default_rng(seed)
    rows = []
    while perf_counter_ns()<deadline:
        k = len(rows)%8
        tick = perf_counter_ns()
        if not k:
            bank = {}
            pool = .6*rotations(rng,(8,))
        shared = min(3,k) if arm=='flat' else k
        # At each step one new leaf will recur. The other fresh leaves are transient.
        maps = np.concatenate((pool[:shared],pool[k:k+1],.6*rotations(rng,(7-shared,))))
        order = rng.permutation(8)
        examples = rotations(rng,(8,))
        read = 0
        states = []
        for j in range(8):
            old = j<shared and arm!='cold' and (arm!='cut' or j<3)
            if old:
                s = bank[j]
                read += 1
            else:
                s = np.zeros((4,4))
                for x in examples[j]:
                    s = write(s,x[None],x[None]@maps[j],2.)
            states.append(s)
        bank[k] = states[shared]
        test = rng.normal(size=(8,32,4))
        test /= np.linalg.norm(test,axis=-1,keepdims=True)
        pred,truth = test@np.stack(states),test@maps
        leaf = ((pred-truth)**2).mean((1,2))
        top = ((root(pred[order])-root(truth[order]))**2).mean()
        passed = int(max(leaf.max(),top)<=.02)
        now = perf_counter_ns()
        if now>deadline:
            break
        rows.append([int((now-tick)/1000),read,passed,float(top),float(leaf[shared]),float(leaf.mean())])
    return dict(rows=rows,cpu_ms=(process_time_ns()-cpu)/1e6,wall_ms=(perf_counter_ns()-begin)/1e6)


if __name__=='__main__':
    for arm in ('cold','keep'):
        dev = run(91,arm,.08)['rows']
        print(arm,'dev passed',sum(r[2] for r in dev),len(dev))
    if len(sys.argv)>1:
        orders = list(permutations(('cold','cut','keep')))
        out = []
        for i,order in enumerate(orders):
            arms = list(order)
            arms.insert(i%4,'flat')
            out.append({a:run(141+i,a,.5) for a in arms})
        with Path(sys.argv[1]).open('x') as f:
            json.dump(out,f,separators=(',',':'))
        for a in arms:
            data = [r[a] for r in out]
            print(a,'passed',[sum(t[2] for t in r['rows']) for r in data], 'done',[len(r['rows']) for r in data],
                  'cpu',np.mean([r['cpu_ms'] for r in data]))
            x = np.array([r['rows'][:128] for r in data]).reshape(6,16,8,6)
            print('common 128 ms',x[...,0].sum((1,2))/1000,'bytes',((8-x[...,1])*256).sum((1,2)),
                  'mean by family',x[...,0].mean((0,1)), 'root/fresh/leaf',x[...,3:].mean((0,1,2)))
