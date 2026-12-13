from scripts.witness.v_gob.purpose import Sites, Uses, action, archive, module, play


def test_product_and_recipe_are_distinct():
    with archive(module) as m:
        C = m.C
        u = Uses(Sites(C,'uniform',(0,1,2),grow=True))
        rows = C.run(C.Planner('uniform','cold'),'uniform','cold',27204)['rows']
        args = u,rows,27204,'dihedral',2,'infer'
        live,cut = play(*args),play(*args,omit=0)
        assert live['trace'][:3]==cut['trace'][:3]
        assert live['log'][0]==cut['log'][0]
        assert action(live,3)[0]==(1,0) and action(cut,3)[0]==(0,1)
        C.Planner.solve.cache_clear()
