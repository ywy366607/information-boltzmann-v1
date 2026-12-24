"""CPU state diagnostic. Expires at core review. No archive or body."""
import json
import sys
from time import process_time
import numpy as np
from plastic import ALPHA, BETA, admit, rotations, tr
from projection import unit


def soft(x):
    p = np.exp(x-x.max(-1, keepdims=True))
    return p/p.sum(-1, keepdims=True)


def trial(seed, mode, blind=False):
    rng = np.random.default_rng(seed)
    n, d = 24, 4
    i = np.arange(n)
    rules = rotations(rng, (n, 3))
    cues = rotations(rng, (n,))
    w = rng.normal(size=(n,d,d))*.45
    s = np.zeros((n,d,d,d))

    def event(label):
        x = unit(rng.normal(size=(n,1,d)))
        y = x @ rules[i,label]
        c = unit((0 if blind else cues[i,label]) + .13*rng.normal(size=(n,d)))
        p = soft((c[:,None] @ w)[:,0])
        if mode == 'uniform':
            p.fill(.25)
        if mode == 'oracle':
            p = np.broadcast_to(np.eye(d)[label], (n,d))
        if mode == 'single':
            p = unit(p)
        h = (x[:,None] @ s)[:,:,0]
        return x, y, c, p, h

    def update(label, compete):
        nonlocal s, w
        x,y,c,p,h = event(label)
        pred = p[:,None] @ h
        if mode in ('learn','exchange','cut'):
            # Descent on half squared error through the pre-feedback read.
            grad = p*((h-pred)*(pred-y)).sum(-1)
            w -= 1.5*c[:,:,None]*grad[:,None]
        if mode == 'single':
            k = (p[:,:,None]*x).reshape(n,1,16)
            prior = ALPHA*s.reshape(n,16,d)
            s = admit(prior+BETA*tr(k)@(y-k@prior),2.).reshape(n,d,d,d)
        else:
            # Adapt contact's finite write allocation, without an extra share state.
            if compete:
                p = soft(np.log(p)-4*((h-y)**2).sum(-1))
            delta = tr(x)[:,None] @ (y-ALPHA*h)[:,:,None]
            s = admit(ALPHA*s+BETA*p[:,:,None,None]*delta,2.)
        return float(np.mean((pred-y)**2))

    def probe():
        errors, cuts = [], []
        for label in range(3):
            draws = [event(label) for _ in range(12)]
            y,c,p,h = (np.stack(v) for v in list(zip(*draws))[1:])
            parts = p[...,None]*h
            error = parts.sum(-2,keepdims=True)-y
            errors.append((error**2).mean((0,2,3)))
            cuts.append(((error-parts)**2-error**2).mean((0,3)))
        return np.stack(errors,1), np.stack(cuts,1)

    losses = [update(rng.integers(3,size=n),mode in ('exchange','cut')) for _ in range(192)]
    _, rank = probe()
    chosen = rank.argmax(-1)
    before, cuts = probe()
    influence = np.take_along_axis(cuts,chosen[:,None,:],axis=2)
    own = influence.diagonal(axis1=1,axis2=2).mean()
    other = (influence.sum()/n-3*own)/6
    distinct = np.mean([len(set(row)) for row in chosen])
    rules[:,0] *= -1
    revision = [update(0,mode=='exchange') for _ in range(12)]
    after,_ = probe()
    return dict(early=np.mean(losses[:24]),late=np.mean(losses[-24:]),before=before.mean(),
                own=own,other=other,distinct=distinct,revision=np.mean(revision),new=after[:,0].mean(),
                damage=(after[:,1:]-before[:,1:]).mean(),untouched=after[:,1:].mean())


if __name__ == '__main__':
    start = process_time()
    out = {}
    for arm in ('single','uniform','fixed','learn','exchange','cut','oracle','blind_learn','blind_exchange'):
        rows = [trial(int(seed),arm.removeprefix('blind_'),arm.startswith('blind_')) for seed in sys.argv[2:]]
        out[arm] = rows
        print(arm, {k: round(float(np.mean([r[k] for r in rows])),5) for k in rows[0]})
    if sys.argv[1] != '-':
        with open(sys.argv[1],'x') as f:
            json.dump(out,f,allow_nan=False)
    print('CPU seconds',process_time()-start)
