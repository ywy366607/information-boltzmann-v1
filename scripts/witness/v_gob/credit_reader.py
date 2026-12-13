"""V21.28 credit arm on a reconstructed V21.11 finite plate port."""
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from types import SimpleNamespace
import hashlib
import json
import struct
import numpy as np

from ..use_time_report import ARCHIVE, module, read_trace
from .requirements import Phase, sequence
from .means_history import BOUND, MISS, HIT, RES, UNIT, PROBE


class Plate:
    BASES = [p for p in permutations(range(1,8),3) if p[0]^p[1] != p[2]]

    @staticmethod
    def packet(seq, epoch, action, ids):
        return struct.pack('>IHBHI', seq, epoch, 2, ids[action[1]], 0)

    @staticmethod
    def decode(reply, req):
        assert reply[:-1] == req[:7]+b'\0\0\1'
        return None, True, reply[-1]

    class Port:
        def open(self, actual, _, epoch):
            self.answers = dict(zip(self.ids.values(), actual))
            self.epoch = epoch

        def execute(self, req, *_):
            _, epoch, kind, idx, _ = struct.unpack('>IHBHI', req)
            assert epoch == self.epoch and kind == 2
            return req[:7]+bytes((0,0,1,self.answers.pop(idx)))


def source(v, name):
    path, = ARCHIVE.glob(f'V21.*/*/research/v21{v}*/{name}.py')
    return path.read_text('utf8')


def part(v, name, start, stop, **env):
    # Load original numerical definitions in private namespaces, without importing
    # the missing earlier body's neural stack or running the experiment entrypoints.
    text = source(v, name)
    ns = SimpleNamespace(**env)
    vars(ns).update(np=np, Counter=Counter, OrderedDict=OrderedDict, hashlib=hashlib,
                    dataclass=dataclass, lru_cache=lru_cache)
    exec(compile(text[text.index(start):text.index(stop, text.index(start))], name, 'exec',
                 dont_inherit=True), vars(ns))
    return ns


def carrier():
    W = (1,2,4)
    D = part(17,'discovery','def features','def schedule')
    V = part(16,'generation','def order','def rank_loss_grad',PRIMITIVES=W)
    A = part(18,'adapt','N=len(B)','def run',D=D,V=V,O=Plate,B=np.array(Plate.BASES),W=W)
    U = part(20,'assembly','def normalized','def run',A=A,O=Plate)
    S = part(21,'semantic_assembly','A=U.A','def task_operator',U=U)
    C = part(22,'change','U,A=S.U','def run',S=S)
    P = part(23,'spectral_assembly','S,U,A=C.S','def run',C=C)
    b = part(24,'credit_assembly','C,S,U,A=P.C','def run',P=P)
    shared = part(25,'catalytic','N=C.N','def run',C=b)
    live = part(28,'live','UNIT=1000','class Lease',A=A,Compiler=shared.Compiler)
    return live,b


def synthesize(tags, available, tail, known=None, shadow=False):
    """Regress a cash gap through the original factor/probe schedule.
    Reuse proved equality intervals, then derive only as many as needed.
    """
    known = set(known or ())
    last, repeated = {}, {}
    for i, tag in enumerate(tags):
        if tag in last:
            distance = i-last[tag]+1
            if 4*distance <= 32:
                repeated[i] = distance
        last[tag] = i

    def price():
        phases = [Phase(UNIT,UNIT)] if shadow else []
        start = len(PREFIX) if shadow else 0
        boundary = start+len(PREFIX)
        for i in range(start,len(tags)):
            if i==boundary and not shadow:
                phases.append(Phase(3000,3000))
            if i>=boundary and (i-boundary)%2==0:
                phases.append(Phase(PROBE+2*BOUND,PROBE))
            phases.append(Phase(BOUND,HIT if repeated.get(i) in known else MISS))
        p = sequence(phases)
        return max(p.guard, p.debit+tail)

    old = price()
    for interval in sorted(set(repeated.values())):
        if price() <= available:
            break
        known.add(interval)
    return old, price(), known


PREFIX = ('f','f','e0','f','e1','f','e2')
COMMITS = ('f','a','a','b','b','c')


def run(live,b,meta,admit=None,read_credit=True,extra=False,cut_extra=False,settle=False):
    A = b.A
    body = b.Body('credit2' if read_credit else 'norm2')
    wallet = live.Wallet(meta['grant'],meta['cap'])
    meter = live.Meter(wallet)
    b.factor_jet = meter.jet
    port = Plate.Port()
    prev = 0
    if settle:
        stage = body.stage2
        def on_commit(old,p,l,dl,hazard=False,refresh=False):
            nonlocal paid
            if final and t%4==0 and wallet.can(UNIT,UNIT):
                wallet.pay('refresh',UNIT)
                paid = True
            stage(old,p,l,dl,hazard,paid)
        body.stage2 = on_commit
    for r in A.schedule(meta['seed'],meta['variant']):
        t,x,y,g = (r[key] for key in ('t','x','y','g'))
        opening = wallet.open()
        meter.set_mode('shared')
        old, theta = body.p.copy(), body.theta.copy()
        paid = final = False
        refresh = not settle and t%4==0 and wallet.can(UNIT, 20600 if admit is None else admit)
        if refresh:
            wallet.pay('refresh',UNIT)
        body.start(t,x,y,g,refresh)
        mass,scores,ds = body.read()
        c = A.select(mass,scores)
        wallet.pay('plan',(2+int(prev!=c))*UNIT,selected=c)
        prev = c
        alt, added = None, False
        if body.last is not None:
            origin,previous,delta = body.last
            body.last = None
            old_ok = wallet.can(UNIT+7*BOUND,3*PROBE+6*BOUND)
            added = bool(extra and not old_ok and wallet.can(extra))
            if old_ok or added:
                wallet.pay('shadow',UNIT,origin=origin)
                _,alt = b.entry(old,x,y,g,previous)
            else:
                wallet.pay('expire',0,origin=origin)
        order = A.V.order(scores if c else np.ones(3)/3,r['tie'])
        port.ids = {w:100+3*t+i for i,w in enumerate(A.W)}
        port.open(r['actual'],0,t)
        events = []
        for w in order:
            assert wallet.can(PROBE,2*BOUND)
            wallet.pay('probe',PROBE,object=w)
            req = body.issue(w,port.ids)
            reply = port.execute(req)
            final = Plate.decode(reply,req)[2] == g
            value = body.commit(req,reply)
            refresh = refresh or paid
            events.append([w,req.hex(),reply.hex(),value])
            if body.finished:
                break
        assert body.finished
        i = A.W.index(w)
        if alt is not None and not (added and cut_extra):
            effect = float(np.log(scores[i])-np.log(alt[i]))
            d = delta/max(np.linalg.norm(delta),1e-12)
            body.credit = .95*body.credit+.05*np.clip(effect,-1,1)*np.outer(d,d)
        update = wallet.can(UNIT)
        assert not added or update
        if update:
            _,grad = b.objective(scores,ds,i)
            wallet.pay('update',UNIT)
            body.theta = np.clip(theta-b.LR*np.clip(grad,-1,1),b.BASE-2,b.BASE+2)
            if np.linalg.norm(body.theta-theta)>1e-12:
                body.last = (t,theta.copy(),body.theta-theta)
        yield dict(t=t,phase=r['phase'],opening=opening,wallet=wallet.r,ledger=wallet.log,
                   events=events,after=body.theta.tolist(),scores=scores.tolist(),c=c,
                   added=added,refresh=refresh,shadow=alt is not None,update=update,credit=body.credit.tolist(),
                   state=b.U.digest(body.p),trace=b.U.digest(body.L),basis=b.U.digest(body.Q),
                   loss=-float(np.log(scores[i])))
