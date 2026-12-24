"""CPU cost calibration on the existing bounded GDN operator; expires at review."""
import json
import sys
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from plastic import rotations, write, mse


def run(seed, mode, width=4):
    rng = np.random.default_rng(seed)
    maps = .75*rotations(rng,(51,))
    queries = rotations(rng,(48,4))
    examples = rotations(rng,(51,4))
    state = np.zeros((width,4,4))
    rows = []
    for t in range(48):
        begin = perf_counter_ns()
        state = np.roll(state,-1,axis=0)
        state[-1] = 0
        if mode=='cold':
            state.fill(0)
        elif mode=='wrong':
            state[:-1] = np.roll(state[:-1],1,axis=0)
        elif mode=='loss':
            state *= .6
        passes = []
        for j,s in enumerate(state):
            idx = t+j
            q = queries[t,j]
            for k in range(5):
                if mse(q@s,q@maps[idx]) <= .02:
                    break
                if k==4:
                    raise ValueError('quality not reached')
                for x in examples[idx,k]:
                    s = write(s,x[None],x[None]@maps[idx],2.)
            state[j] = s
            passes.append(k)
        rows.append([(perf_counter_ns()-begin)*1e-6,passes])
    return rows


def trial(seed):
    cold = {w:run(seed,'cold',w) for w in (1,2,4)}
    budget = sum(r[0] for r in cold[4][:12])
    arms = {'cold':cold[4], **{m:run(seed,m) for m in ('keep','wrong','loss')}}
    # Discard positive time savings at each boundary, keep all overruns.
    arms['no_carry'] = [[max(c[0],r[0]),r[1]] for c,r in zip(cold[4],arms['keep'])]
    print(seed,'cold ms',*[round(np.median([r[0] for r in cold[w]]),3) for w in cold])
    for mode,rows in arms.items():
        count = sum(np.cumsum([r[0] for r in rows])<=budget+1e-9)
        print(mode,count,'rounds, later reused',sum(r[1][-2]==0 for r in rows[1:count]),
              'new passes',sum(r[1][-1] for r in rows))
    return dict(budget_ms=budget,arms=arms)


if __name__=='__main__':
    trial(91)
    if len(sys.argv)>1:
        results = [trial(seed) for seed in range(111,117)]
        with Path(sys.argv[1]).open('x') as f:
            json.dump(results,f)
