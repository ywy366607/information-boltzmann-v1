from scripts.witness.v_gob.discovered_makers import Sites, archive, module, play


def test_unseen_pair_becomes_the_next_parent():
    with archive(module) as m:
        C = m.C
        p = Sites(C,'expensive',(0,1,2),grow=True)
        rows = C.run(C.Planner('expensive','cold'),'expensive','cold',27203)['rows']
        args = p,rows,27203,'dihedral',2,'infer'
        live = play(*args)
        made = live['log'][12]['made']
        assert made['new'] and made['pred'][0]==made['code']==4
        assert max(made['pred'][1])<12 and 12 in live['log'][13]['made']['parents']
        cut = play(*args,cut=12)
        omit = play(*args,omit=(12,made['pair']))
        assert live['trace'][:13]==cut['trace'][:13]
        assert [r['stats']['cert'] for r in (live,cut,omit)]==[6,3,3]
        C.Planner.solve.cache_clear()
