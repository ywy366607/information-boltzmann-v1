from scripts.witness.v_gob.placement import RETURN, Sites, archive, module


def test_tools_make_paid_access_possible_and_link_loss_changes_the_next_task():
    with archive(module) as m:
        C = m.C
        source = C.run(C.Planner('expensive','cold'),'expensive','cold',27200)['rows']
        service = Sites(C,'expensive')
        paid = Sites(C,'expensive',(0,1,2),grow=True)
        live = service.play(source,change=(7,paid))['trace']
        assert RETURN not in live[7]['held'] and RETURN in live[7]['keep']
        assert [r['cost'] for r in live[7:11]] == [14,10,10,8]
        for gate in live[7]['held']:
            cut = service.play(source,change=(7,paid),remove=(7,gate))['trace']
            assert cut[:7]==live[:7] and RETURN not in cut[7]['keep']
        lost = service.play(source,change=(7,paid),remove=(8,RETURN))['trace']
        assert lost[:8]==live[:8] and lost[8]['answer'] is None and live[8]['answer']==1
        C.Planner.solve.cache_clear()
