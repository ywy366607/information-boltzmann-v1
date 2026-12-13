from scripts.witness.v_gob.living_domains import Grow, archive, direct, dot, frontier, module, winner


def test_equal_effects_keep_original_tie_order():
    plans = frontier([((2,1),'a'), ((1,1),'b'), ((2,1),'c'), ((1,2),'d')])
    assert winner(plans,(1,1))[1]=='a'
    assert winner(plans,(1,2))[1]=='d'


def test_switch_preserves_exact_crossing_and_regenerates_after_loss():
    with archive(module) as m:
        p = Grow(m.C,'switch')
        p.reset()
        context = (3,3,15,(7,),0,5)
        for w in [(3,1,2,7),(4,1,1,7),(32,9,13,63)]:
            v,program,_ = p.select(context,w)
            assert (dot(v,w),program)==direct(p,context,w)
        assert program[0]==('read',2)
        p.reset()
        assert p.select(context,w)[1]==program
        p.base.solve.cache_clear()
