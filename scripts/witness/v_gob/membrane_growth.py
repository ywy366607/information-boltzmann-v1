"""After temporary access ends, can existing work pay to recreate the link?"""
import json
from pathlib import Path
import sys

from .placement import RETURN, Sites, archive, module


def usage(flow,start):
    uses = [r for r in flow['trace'][start:] if any(site==0 for site,_,_ in r['receipts'])]
    return dict(issued=[r['t'] for r in uses],reuse=[r['t'] for r in uses if RETURN in r['held']],
                cert=flow['stats']['cert'],cost=flow['stats']['cost'])


def study():
    cold,windows = [],[]
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            grow = Sites(C,world,(0,1,2),grow=True)
            service = Sites(C,world)
            temporary = Sites(C,world,grow=True)
            closed = Sites(C,world,one_way=True)
            for seed in range(27200,27216 if world=='expensive' else 27208):
                source = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                cold.append(dict(world=world,seed=seed,**usage(grow.play(source),0)))
                if world!='expensive':
                    continue
                for t in range(1,47):
                    live = service.play(source,change=(t,grow))
                    no_store = service.play(source,change=(t,temporary))
                    stopped = service.play(source,change=(t,closed))
                    windows.append(dict(seed=seed,start=t,live=usage(live,t),
                                        disposable=usage(no_store,t),closed=usage(stopped,t)))
                    if seed==27200 and t==7:
                        witness = dict(live=live,disposable=no_store,closed=stopped)
                        for idx,gate in enumerate(live['trace'][t]['held']):
                            witness[f'without_gate_{idx}'] = service.play(source,change=(t,grow),remove=(t,gate))
                        witness['without_port'] = service.play(source,change=(t,grow),remove=(t+1,RETURN))
            C.Planner.solve.cache_clear()
    return dict(cold=cold,windows=windows,witness=witness)


if __name__=='__main__':
    data = study()
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        json.dump(data,out,separators=(',',':'))
