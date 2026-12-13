from scripts.witness.v_gob.autonomy import Boundary, RETURN, Sites, archive, experiment, module, supplements


def test_an_intact_link_can_hide_a_missing_generation_right():
    with archive(module) as m:
        graph = Boundary(Sites(m.C,'rich',(0,1,2),grow=True))
        base,loss = (graph.solve(8,shock) for shock in (False,True))
        port = graph.index[frozenset([RETURN])]
        assert base[port,1]==1 and loss[port,1]>m.C.CAP
        assert supplements([i for i,v in enumerate(loss[port]) if v<=4],1)==[2,4]
        flows = experiment(graph,base)
        assert [flows[k]['stats']['cert'] for k in ('intact','without_right','with_right')]==[48,11,48]
        m.C.Planner.solve.cache_clear()
