"""Live wall-clock calibration; expires after core review."""
from time import perf_counter_ns, process_time_ns
from pathlib import Path
from itertools import permutations
import json
import sys
import numpy as np
from plastic import write, rotations, mse


def run(seed, mode, seconds):
    cpu, begin = process_time_ns(), perf_counter_ns()
    deadline = begin + int(seconds*1e9)
    rng = np.random.default_rng(seed)
    keys = rotations(rng, ())
    values = .3*rng.normal(size=(4,4))
    s = np.zeros_like(keys)
    done = passed = writes = checks = 0
    total = new_error = 0.
    prefix = None
    while perf_counter_ns() < deadline:
        j = done % 4
        v = rng.normal(size=4)
        values[j] = .6*v/np.linalg.norm(v)
        # Same public first example and independent test directions in all arms.
        check, test = rotations(rng,(2,))
        target = keys.T @ values
        if mode=='cold' or (mode=='alternate' and done%2==0):
            s.fill(0.)
        for i in range(16):
            idx = (j+i)%4
            s = write(s,keys[idx:idx+1],values[idx:idx+1],2.)
            writes += 1
            checks += 1
            if mse(check@s,check@target) <= .02:
                break
        score = mse(test@s,test@target)
        fresh = mse(keys[j]@s,values[j])
        elapsed = perf_counter_ns()-begin
        if begin+elapsed > deadline:
            break
        done += 1
        passed += int(score<=.02)
        total += score
        new_error += fresh
        if done==256:
            prefix = [elapsed/1e6, (process_time_ns()-cpu)/1e6, writes, total/done, new_error/done]
    return dict(done=done,passed=passed,wall_ms=(perf_counter_ns()-begin)/1e6,
                cpu_ms=(process_time_ns()-cpu)/1e6,writes=writes,checks=checks,
                example_bytes=writes*2*keys[0].nbytes,state_bytes=s.nbytes,
                test=total/done,new_row=new_error/done,prefix=prefix)


if __name__=='__main__':
    arms = ('cold','alternate','keep')
    for arm in arms:
        print('dev',arm,run(91,arm,.1),flush=True)
    if len(sys.argv)>1:
        rows = [{a:run(seed,a,.5) for a in order} for seed,order in enumerate(permutations(arms),121)]
        with Path(sys.argv[1]).open('x') as f:
            json.dump(rows,f)
        for a in arms:
            print(a, [r[a]['passed'] for r in rows], {k:np.mean([r[a][k] for r in rows],axis=0).tolist() for k in rows[0][a]})
