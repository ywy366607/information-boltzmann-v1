from raf import Reaction, closure, learning_network, max_raf, outdegree

F = frozenset


def test_needs_internal_catalyst():
    # a catalyses b, b catalyses a: a 2-cycle from food is a RAF
    cat = {'a': [F(['b'])], 'b': [F(['a'])]}
    assert {r.rid for r in max_raf(learning_network(cat), {'experience'})} == {'form:a', 'form:b'}


def test_chain_without_cycle_is_not_raf():
    # a catalyses b, nothing catalyses a: dropping a removes b's catalyst too
    cat = {'a': [], 'b': [F(['a'])]}
    assert max_raf(learning_network(cat), {'experience'}) == []


def test_world_support_makes_chain_raf_and_is_reported_separately():
    cat = {'a': [], 'b': [F(['a'])]}
    net = learning_network(cat, food_items=('experience', 'scaffold'), world_catalysts={'a': [['scaffold']]})
    assert len(max_raf(net, {'experience', 'scaffold'})) == 2
    assert max_raf(learning_network(cat), {'experience'}) == []


def test_and_catalysis_needs_both():
    cat = {'a': [F(['b'])], 'b': [F(['a'])], 'c': [F(['a', 'z'])]}
    ids = {r.rid for r in max_raf(learning_network(cat), {'experience'})}
    assert ids == {'form:a', 'form:b'}


def test_reactants_must_be_generated():
    r1 = Reaction('r1', F(['x']), F(['y']), (F(['y']),))       # x is not food
    r2 = Reaction('r2', F(['f']), F(['z']), (F(['z']),))
    assert [r.rid for r in max_raf([r1, r2], {'f'})] == ['r2']
    assert closure({'f'}, [r1, r2]) == {'f', 'z'}


def test_outdegree():
    cat = {'a': [F(['b'])], 'b': [F(['a'])], 'c': [F(['a'])]}
    assert abs(outdegree(cat) - 1.0) < 1e-12


def test_self_catalysis_is_not_a_raf():
    cat = {'a': [F(['a'])], 'b': [F(['a', 'b'])]}
    assert max_raf(learning_network(cat), {'experience'}) == []
