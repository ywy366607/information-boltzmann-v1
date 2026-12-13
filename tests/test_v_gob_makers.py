from itertools import combinations

from scripts.witness.v_gob.makers import Workshop, run, seeds, site
from scripts.witness.v_gob.placement import Sites, archive, module


def test_any_pair_but_no_single_method_can_bootstrap():
    for a,b in combinations(seeds(),2):
        assert {site(a),site(b),site(a.combine(b,0))}=={0,1,2}
    with archive(module) as m:
        p = Sites(m.C,'rich',(0,1,2),grow=True)
        for initial in ((),*((s,) for s in seeds())):
            w = Workshop(p,initial,{})
            w.select(0,7,2,11,frozenset())
            assert w.log[0]['made'] is None


def test_cut_only_production_of_first_child():
    with archive(module) as m:
        C = m.C
        p = Sites(C,'rich',(0,1,2),grow=True)
        rows = C.run(C.Planner('rich','cold'),'rich','cold',27200)['rows']
        losses = {t:(2+t//6)%3 for t in range(6,48,6)}
        live,cut = (run(p,rows,seeds()[:2],losses,cut=t) for t in (None,0))
        assert live['trace'][:6]==cut['trace'][:6]
        assert live['births'][19]['parents']==(6,12)
        assert live['stats']['cert']==48 and cut['stats']['cert']==12
        C.Planner.solve.cache_clear()
