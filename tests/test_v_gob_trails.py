from scripts.witness.v_gob.trail_study import archive, module, Uses, Sites, compare


def test_shared_readout_preserves_next_revision():
    with archive(module) as m:
        C = m.C
        rows = C.run(C.Planner('uniform','cold'),'uniform','cold',27210)['rows']
        result = compare(Uses(Sites(C,'uniform',(0,1,2),grow=True)),rows,27210,'dihedral',2)
        assert result['steps'][39:41]==[(12,7,479,49),(479,166,140,12)]
        C.Planner.solve.cache_clear()
