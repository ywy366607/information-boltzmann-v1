from scripts.witness.v_gob.placement import Sites, archive, module


def test_access_changes_placement_and_the_effect_of_loss():
    with archive(module) as m:
        C = m.C
        source = C.run(C.Planner('expensive','cold'),'expensive','cold',27203)['rows']
        one, both = Sites(C,'expensive',one_way=True), Sites(C,'expensive')
        a = one.play(source)['trace']
        b = one.play(source,change=(15,both))['trace']
        assert a[:15]==b[:15]
        assert (1,2,5) in a[15]['keep'] and (0,2,5) in b[15]['keep']
        assert a[15]['answer']==b[15]['answer']==1
        cut = one.play(source,remove=(16,(1,2,5)))['trace']
        assert a[:16]==cut[:16] and a[16]['answer']==cut[16]['answer']==0
        assert a[17]['answer']==0 and cut[17]['answer'] is None
        C.Planner.solve.cache_clear()
