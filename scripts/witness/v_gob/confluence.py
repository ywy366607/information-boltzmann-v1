"""Spend released probe reserves before refill, on a comparison AND its reader."""
from dataclasses import dataclass
import json
import numpy as np

from .credit_reader import carrier, Plate, UNIT, BOUND, PROBE, RES
from .production import Organization, Step, derive
from .requirements import Phase, Stock
from .means_history import HIT, MISS
from ..use_time_report import module, read_trace


@dataclass(frozen=True)
class Route:
    rank: bool = True
    produce: bool = True
    use: bool = True
    release: bool = True
    reuse: bool = True
    renew: bool = True
    recall: bool = False


def compile_cycle():
    # All routes include the two last commit factors and a protected parameter step.
    # At most 7+2 factor calls after selection. The comparison repeats the prefix
    # after 0,2,4 intervening calls. Certify hits per key, not by hindsight.
    routes = {}
    for depth in (1,2,3):
        prefix = ('f','f','x','f','y','f','z')
        access = prefix + ('f','a','a','b')[:2*(depth-1)] + prefix
        start = len(access)-len(prefix)
        hits = sum(access[i] in access[i-7:i] for i in range(start,len(access)))
        # Production receives already issued scores, old state and the settled target.
        steps = [Step('evaluate',1,Phase(UNIT+7*MISS, UNIT+7*MISS),4,lambda x:x()),
                 Step('project',4,Phase(UNIT,UNIT),8,lambda settle:settle())]
        if hits:
            price = UNIT+hits*HIT+(7-hits)*MISS
            steps.append(Step('reuse',1|2,Phase(price,price),4,lambda fn,_:fn()))
        routes[depth] = Organization(tuple(derive(Stock(8,RES+UNIT+2*BOUND),steps)),
                                     lambda observed, depth=depth: observed==depth)
    return routes


def simulate(live, b, meta, route, routes, omit_signal=(), omit_purchase=(), omit_call=(), niche=None):
    A = b.A
    body = b.Body('credit2' if route.use else 'norm2')
    wallet = live.Wallet(meta['grant'],meta['cap'])
    meter = live.Meter(wallet)
    b.factor_jet = meter.jet
    port = Plate.Port()
    stage = body.stage2
    def project(old,p,l,dl,hazard=False,refresh=False):
        stage(old,p,l,dl,hazard,activate)
    body.stage2 = project
    memory = {}
    refill = meta.get('refill')
    funding = meta.get('funding')
    prev, rights = 0, 1 | (2 if route.reuse else 0)
    for row in A.schedule(meta['seed'],meta['variant']):
        t,x,y,g = (row[k] for k in ('t','x','y','g'))
        if refill is not None:
            wallet.grant = refill(t)
        opening = wallet.open()
        meter.set_mode('shared')
        old, theta = body.p.copy(), body.theta.copy()
        activate = False
        body.start(t,x,y,g)
        mass,scores,ds = body.read()
        c = A.select(mass,scores)
        wallet.pay('plan',(2+int(prev!=c))*UNIT,selected=c)
        prev = c
        # With a unique target and equal probe prices, exchanging an inverted
        # adjacent pair saves PROBE*(p_high-p_low) in expected search cost.
        order = A.V.order(scores if route.rank or c else np.ones(3)/3,row['tie'])
        native_order = order
        used = None
        if niche is not None:
            order = niche.preview(g,x,order)
        elif route.recall and c and g in memory:
            used, ox, oy, winner = memory.pop(g)
            feature = A.ftrs(ox,oy,c)[winner]
            proposal = A.W[A.ftrs(x,y,c).index(feature)]
            if t not in omit_call:
                order = (proposal,) + tuple(w for w in order if w != proposal)
        port.ids = {w:100+3*t+j for j,w in enumerate(A.W)}
        port.open(row['actual'],0,t)
        pending, body.last = body.last, None
        effect = None
        method = None
        for depth,w in enumerate(order,1):
            assert wallet.can(PROBE,2*BOUND+UNIT)
            wallet.pay('probe',PROBE,object=w)
            req = body.issue(w,port.ids)
            reply = port.execute(req)
            i = A.W.index(w)
            if Plate.decode(reply,req)[2]==g and pending is not None and route.produce:
                # Under the cut the unneeded probes' allowance remains locked until refill.
                locked = 0 if route.release else (3-depth)*PROBE
                stock = Stock(rights,wallet.r-locked)
                _, plan = routes[depth].admit(depth,stock)
                if funding is not None:
                    funding(t,opening,stock,plan,depth)
                if route.recall:
                    if stock.cash >= RES+3*UNIT+2*BOUND and t not in omit_purchase:
                        wallet.pay('bind_and_recall',2*UNIT)
                        method = 'bind'
                        if t not in omit_signal:
                            memory[g] = (t,x,y,i)
                    plan = None
                if plan is not None and t not in omit_purchase:
                    origin,previous,delta = pending
                    def evaluate():
                        wallet.pay('shadow',UNIT,origin=origin)
                        _,alt = b.entry(old,x,y,g,previous)
                        gain = float(np.log(scores[i])-np.log(alt[i]))
                        def settle():
                            d = delta/max(np.linalg.norm(delta),1e-12)
                            past = body.credit if route.renew else 0.
                            signal = 0. if t in omit_signal else np.clip(gain,-1,1)
                            body.credit = .95*past+.05*signal*np.outer(d,d)
                            wallet.pay('refresh',UNIT)
                            return gain
                        return settle
                    before = wallet.r
                    products, trace = plan.run(stock,{1:evaluate,2:True})
                    method = trace[0][0]
                    effect = products[8]
                    assert before-wallet.r <= plan.entry.cash-RES-UNIT-2*BOUND
                    activate = True
            body.commit(req,reply)
            if body.finished:
                break
        assert body.finished
        _,grad = b.objective(scores,ds,i)
        wallet.pay('update',UNIT)
        body.theta = np.clip(theta-b.LR*np.clip(grad,-1,1),b.BASE-2,b.BASE+2)
        if np.linalg.norm(body.theta-theta)>1e-12:
            body.last = (t,theta.copy(),body.theta-theta)
        decision = niche.settle(wallet,t,g,x,w,native_order,depth) if niche is not None else {}
        yield dict(t=t,phase=row['phase'],order=list(order[:depth]),depth=depth,**decision,
                   loss=-float(np.log(scores[i])),cost=opening-wallet.r,cash=wallet.r,
                   **({'used':used,'native_depth':native_order.index(w)+1} if route.recall else {}),
                   method=method,effect=effect,origin=None if pending is None else pending[0],
                   scores=scores.tolist(),theta=body.theta.tolist(),basis=b.U.digest(body.Q))


ARMS = dict(direct=Route(produce=False), locked=Route(release=False),
            no_lemma=Route(reuse=False), norm=Route(use=False),
            no_memory=Route(renew=False), threshold=Route(rank=False), joint=Route())


def study():
    live,b = carrier()
    routes = compile_cycle()
    results = []
    streams = [(m['seed'],m['variant'],'archive') for m,_ in
               read_trace(module('V21.28')/'credit_21_cap22.json.gz')]
    streams += [(seed,'holdout','fresh') for seed in range(21260,21266)]
    for seed,variant,kind in streams:
        meta = dict(seed=seed,variant=variant,cap=22,grant=21)
        runs = {name:list(simulate(live,b,meta,arm,routes)) for name,arm in ARMS.items()}
        runs['plain'] = list(simulate(live,b,meta,Route(rank=False,produce=False),routes))
        result = dict(seed=seed,kind=kind,tasks=len(runs['joint']),arms={},cuts={})
        for name,rows in runs.items():
            result['arms'][name] = dict(loss=sum(r['loss'] for r in rows),
                bill=sum(r['cost'] for r in rows),probes=sum(r['depth'] for r in rows),
                cycles=sum(r['method'] is not None for r in rows),mincash=min(r['cash'] for r in rows))
            if name=='joint':
                continue
            pairs = list(zip(runs['joint'],rows,strict=True))
            def different(k,u,v):
                if k in ('scores','theta'):
                    return np.max(abs(np.subtract(u[k],v[k])))>1e-11
                return u[k]!=v[k]
            changed = {k:[u['t'] for u,v in pairs if different(k,u,v)]
                       for k in ['basis','theta','scores','order','depth']}
            result['cuts'][name] = dict(count={k:len(ts) for k,ts in changed.items()},
                first={k:ts[:1] for k,ts in changed.items()},
                actions=[dict(joint=u,other=v) for u,v in pairs if u['order']!=v['order']][:1])
        results.append(result)
    return results


def joint_cuts():
    live,b = carrier()
    routes = compile_cycle()
    for seed in [0,1,2,100,101,102,*range(21260,21266)]:
        meta = dict(seed=seed,variant='main' if seed<100 else 'holdout',cap=22,grant=21)
        ref = list(simulate(live,b,meta,Route(),routes))
        norm = list(simulate(live,b,meta,Route(use=False),routes))
        gained = [s['t'] for s,n in zip(ref,norm) if s['method'] and not n['method']]
        lost = [n['t'] for s,n in zip(ref,norm) if n['method'] and not s['method']]
        branch = list(simulate(live,b,meta,Route(),routes,gained)) if gained else ref
        yield dict(seed=seed,gained=gained,lost=lost,
                   actions=sum(u['order']!=v['order'] for u,v in zip(ref,branch)),
                   scores=sum(int(np.max(abs(np.subtract(u['scores'],v['scores'])))>1e-11)
                              for u,v in zip(ref,branch)))


if __name__=='__main__':
    print(json.dumps(study(),allow_nan=False,indent=2))
