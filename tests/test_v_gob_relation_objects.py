from scripts.witness.v_gob.relation_objects import Sites, Uses, archive, module, play


def four_class_fits(events):
    # Three observed mounts: any fourth class splits exactly one of them.
    for mount in range(3):
        ids = [h for h,s,_ in events if s==mount][1:]
        for mask in range(1,1<<len(ids)):
            different = {h for j,h in enumerate(ids) if mask>>j&1}
            labels = {h:(s,h in different) for h,s,_ in events}
            rules = {}
            if all(rules.setdefault(tuple(labels[x] for x in pair),labels[h])==labels[h]
                   for h,_,pair in events if pair):
                yield different


def test_actual_application_disambiguates_the_split():
    with archive(module) as m:
        C = m.C
        uses = Uses(Sites(C,'rich',(0,1,2),grow=True))
        rows = C.run(C.Planner('rich','cold'),'rich','cold',27201)['rows']
        args = uses,rows,27201,'dihedral',0
        live,base = (play(*args,mode) for mode in ('learn','mount'))
        assert live['trace'][:19]==base['trace'][:19]
        events = [(-1,1,()),(-2,2,())]
        for row in live['log'][:20]:
            if row['made']:
                events.append((row['t'],row['made']['mount'],row['made']['parents']))
        assert len(list(four_class_fits(events[:-1])))==3
        assert list(four_class_fits(events))==[{13}]
        assert live['stats']['cert']==48 and base['stats']['cert']==24
        C.Planner.solve.cache_clear()
