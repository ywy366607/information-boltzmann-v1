from fractions import Fraction as F

import pytest

from scripts.witness.lifecore_kernel.future_use import NativeAction as Action, NativeCut, solve_renewal_cut
from scripts.witness.lifecore_kernel.joint_public_oracle import native_menu_oracle
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter
from scripts.witness.v_gob.production import Step
from scripts.witness.v_gob.requirements import Phase, Stock


def cost(n, guard=0, uses=0, makes=0):
    return Step('work', uses, Phase(max(n, guard), n), makes, None)


def solve(actions, wallet=4096, reserve=1934):
    cut = NativeCut(actions, Stock(0, wallet), Stock(0, reserve))
    result = solve_renewal_cut(cut, meter=ComputeMeter(512))
    assert result['values'] == native_menu_oracle(cut)
    return result


def test_fixed_word_reduction_and_expanded_checkpoint_menu():
    from scripts.witness.lifecore_kernel.checkpoint_material import (
        CheckpointContinuation, joint_continuation_projection, reachable_projection,
    )
    def build(n, guard):
        return Step('post-build', 0, Phase(guard, n), 0, None)
    keep, new = build(2500, 5304), build(1499, 3264)
    plan = CheckpointContinuation(20, 89, ((1, (('query',keep),), (('query',new),)),))
    publish, tail = cost(84), Stock(0,1934)
    old, _ = joint_continuation_projection(plan,tail,publish,ComputeMeter(128),32)
    fixed, _ = reachable_projection(plan,{},publish,Stock(0,6000),tail,ComputeMeter(128))
    assert fixed == old == 917
    delta, meta = reachable_projection(plan,{'query':(cost(884),cost(544))},publish,
                                       Stock(0,4096),tail,ComputeMeter(128))
    assert delta == 256 and meta['action'] == 'publish'


def test_fixed_menu():
    assert solve((Action('cold', (cost(884),)), Action('warm', (cost(544),))))['values'] == {'cold': -884, 'warm': -544}


@pytest.mark.parametrize('benefit,stock,winner', [(0,4096,'single'), (956,4096,'joint'), (956,3432,'single')])
def test_changed_reach(benefit, stock, winner):
    actions = (Action('single', (cost(544),)), Action('cold_joint', (cost(2500,5304),)),
               Action('joint', (cost(1499,3264,makes=1),), replies=(
                   (1, (Action('skip'), Action('use', (cost(0,uses=1),), 2*benefit))),
                   (1, (Action('skip'),)),)))
    result = solve(actions, stock)
    assert result['action'] == winner
    assert 'cold_joint' not in result['values']


def test_wallet_competition_and_mandatory_replies():
    visit = (Action('fallback', (cost(10),)), Action('compete', (cost(1000),), 3000))
    menu = (Action('single', (cost(544),), replies=((1,visit),)),
            Action('joint', (cost(1499,3264),), 1000, ((1,visit),)),
            Action('unsupported', replies=((1,visit),(1,(Action('impossible',(cost(1,uses=4),)),)))))
    assert solve(menu)['values'] == {'single':1456,'joint':-509}
    assert solve((Action('mixed', replies=((F(1,3),visit),(F(2,3),(Action('cost',(cost(5),)),)))),))['values']['mixed'] == F(1990,3)


def test_common_settled_edit_evidence_uses_unique_origins_and_latest_binding():
    from scripts.witness.lifecore_kernel.future_use import settled_edit_distribution
    cell = ('history', 'utf8', 'd0_pos')
    rows = [(41, F(1,10), F(2,10)), (41, F(-9), F(-9)),
            (37, F(-3,10), F(-4,10))]
    dist, count = settled_edit_distribution(rows, cell, 'contract')
    assert count == 2
    assert dist == ((F(1,2), (F(-3,10), F(-4,10)), 1),
                    (F(1,2), (F(1,10), F(2,10)), 1))
    assert sum(m * scores[1] for m,scores,_ in dist) == F(-1,10)
    assert settled_edit_distribution([], cell, 'contract') == ((), 0)


def test_paid_terminal_endpoint_binding_matches_cold_and_rejects_changed_contract():
    from scripts.witness.lifecore_kernel.metered_material import (
        certify_public_tree_metered, rebind_terminal_edit_certificate,
    )
    def menu(r0, r1, floor=20, fee=4):
        def at(b):
            rows = [('en', F(b,1000), r0), ('zh', F(1000-b,1000), r1)]
            return {'apply': [[s,p,r,floor+fee,fee,None] for s,p,r in rows if p],
                    'skip': [[s,p,F(0),floor,0,None] for s,p,r in rows if p]}
        return at
    m = menu(F(-1,10), F(-2,10))
    old = certify_public_tree_metered(m, ('apply','skip'), 500,20,'ev:4:4',
                                       'old', ComputeMeter(100), extra_anchor=True)
    assert old['action'] == 'skip'
    cold_meter, reuse_meter = ComputeMeter(100), ComputeMeter(100)
    cold = certify_public_tree_metered(m, ('apply','skip'), 500,20,'ev:5:5',
                                        'new', cold_meter, extra_anchor=True)
    reused = rebind_terminal_edit_certificate(old,m,500,20,'ev:5:5','new',
                                               reuse_meter,extra_anchor=True)
    assert reused == cold and reused['evidence_version'] != old['evidence_version']
    assert 0 < reuse_meter.spent < cold_meter.spent
    for changed,b,floor in ((menu(F(1),F(-2,10)),500,20),
                            (menu(F(-1,10),F(-2,10),fee=5),500,20),
                            (menu(F(-1,10),F(-2,10),floor=19),500,19),
                            (m,750,20), (m,0,20)):
        assert rebind_terminal_edit_certificate(old,changed,b,floor,'ev:5:5','new',
                                                ComputeMeter(100),extra_anchor=True) is None


def test_native_acyclic_fold_is_exact_projection_of_layered_visit():
    import random
    rng = random.Random(714)
    def menu(depth):
        actions = []
        for i in range(rng.randint(1,3)):
            steps = tuple(cost(rng.randint(0,8), guard=rng.randint(0,12),
                               uses=rng.randrange(4), makes=rng.randrange(4))
                          for _ in range(rng.randrange(3)))
            replies = tuple((rng.randint(1,3),menu(depth-1))
                            for _ in range(rng.randint(1,2))) if depth and rng.randrange(2) else ()
            actions.append(Action(str(i),steps,F(rng.randint(-20,20),3),replies))
        return tuple(actions)
    count = strict = old_total = new_total = 0
    for i in range(256):
        cut = NativeCut(menu(i%4),Stock(rng.randrange(4),rng.randint(0,45)),
                        Stock(rng.randrange(4),rng.randrange(9)))
        old, new = ComputeMeter(100000), ComputeMeter(100000)
        a = solve_renewal_cut(cut,meter=old,allow_fold=False)
        b = solve_renewal_cut(cut,meter=new)
        assert a == b
        assert a['values'] == native_menu_oracle(cut)
        assert new.spent <= old.spent
        strict += new.spent < old.spent
        old_total += old.spent
        new_total += new.spent
        count += 1
    assert strict > 0
    print(dict(native_fold_cases=count, strict=strict, old_work=old_total, new_work=new_total))


@pytest.mark.parametrize('paired,fee,available,expected', [
    (False, 20, 500, None),  # proof alone is dearer for the same mark
    (True, 20, 500, 38),    # paired alternative is not eliminated on price
    (True, 20, 77, None),   # one unit short of proof+comparison+reuse+tail
    (True, 20, 78, 38),     # exact shared resource boundary
    (False, 60, 118, 78),   # cold single may cost less; bind its real quote
])
def test_resident_refinement_reserves_real_fallback(paired, fee, available, expected):
    from scripts.witness.lifecore_kernel.unified_body import resident_refinement_tail
    tail = Stock(0, 10)
    reuse = cost(fee, uses=1, makes=1)
    proof = cost(40)
    stock = Stock(1, available)
    protected = resident_refinement_tail(stock, tail, proof, reuse, paired_possible=paired, proof_lower=40)
    if expected is None:
        assert protected is None
    else:
        assert protected == Stock(1, expected)
        assert stock.covers(proof.pull(protected))
        assert Stock(1, available-40-8).covers(reuse.pull(tail))
        assert resident_refinement_tail(Stock(0, available), tail, proof, reuse,
                                        paired_possible=paired, proof_lower=40) is None


def test_bound_resident_and_single_and_joint_compete_with_actual_resources():
    reuse = Action('reuse', (cost(20, uses=1, makes=1),))
    single = Action('single', (cost(30),))
    joint = Action('joint', (cost(45),), F(40))
    tail = Stock(0, 10)
    for stock, winner in ((Stock(1, 54), 'reuse'), (Stock(1, 55), 'joint'),
                          (Stock(0, 40), 'single')):
        cut = NativeCut((reuse, single, joint), stock, tail)
        result = solve_renewal_cut(cut, meter=ComputeMeter(512))
        assert result['values'] == native_menu_oracle(cut)
        assert result['action'] == winner


def test_resident_dominance_does_not_confuse_escrow_with_physical_lower_bound():
    from scripts.witness.lifecore_kernel.unified_body import resident_refinement_tail
    proof, reuse, tail = cost(80), cost(60, uses=1, makes=1), Stock(0, 10)
    assert resident_refinement_tail(Stock(1, 200), tail, proof, reuse,
                                    paired_possible=False, proof_lower=40) == Stock(1, 78)
    assert resident_refinement_tail(Stock(1, 200), tail, proof, reuse,
                                    paired_possible=False, proof_lower=60) is None
    with pytest.raises(ValueError):
        resident_refinement_tail(Stock(1, 200), tail, proof, reuse,
                                 paired_possible=False, proof_lower=81)


@pytest.mark.parametrize("belief", [0, 250, 500, 750, 1000])
@pytest.mark.parametrize("gains", [(F(0), F(0)), (F(1,16), F(1,8)),
                                  (F(1,16), F(-1,16)), (F(1,32), F(1,32))])
def test_conditional_policy_certificate_is_native_net_value_projection(belief, gains):
    from scripts.witness.lifecore_kernel.unified_body import net_edit_policy_gain, edit_policy_menu
    from scripts.witness.lifecore_kernel.generative_closure import solve_public_menu, pull_tree
    from scripts.witness.lifecore_kernel.metered_material import certify_public_tree_metered
    fee, floor = 8, 20
    net = tuple(net_edit_policy_gain(x, fee) for x in gains)
    menu = lambda b: edit_policy_menu(('en', 'zh'), net, b, floor, fee)
    weight = F(belief, 1000)
    gross = weight*gains[0] + (1-weight)*gains[1]
    actions = (Action('apply', (cost(fee, guard=floor+fee),), 256*gross), Action('skip'))
    cut = NativeCut(actions, Stock(0, floor+fee), Stock(0, floor))
    native = solve_renewal_cut(cut, meter=ComputeMeter(512))
    tree, value = solve_public_menu(menu(belief), ('apply','skip'))
    cert = certify_public_tree_metered(menu, ('apply','skip'), belief, floor,
                                       'ev:1:1', 'net', ComputeMeter(100))
    assert native['values'] == native_menu_oracle(cut)
    assert native['values']['apply'] == 256*(gross-F(fee,256))
    assert native['action'] == tree[0] == cert['action']
    assert native['values'][native['action']] == 256*value
    assert cert['need'] == pull_tree(tree, floor)
    assert cert['need'] == floor + (fee if tree[0]=='apply' else 0)
    # A future conditional proof cannot spend the present wallet. The
    # common reachability check still excludes an unfunded actual edit.
    poor = NativeCut(actions, Stock(0, floor+fee-1), Stock(0, floor))
    actual = solve_renewal_cut(poor, meter=ComputeMeter(512))
    assert actual['action'] == 'skip' and 'apply' not in actual['values']


def test_expected_contraction_preserves_mandatory_negative_successors():
    from scripts.witness.lifecore_kernel.continuation import contract_expected
    from scripts.witness.lifecore_kernel.generative_closure import eval_tree
    child = ['forced', [['loss','1','-12',0,0,None]]]
    tree = ['parent', [['loss','1/3','2',0,0,child], ['win','2/3','5',0,0,None]]]
    assert eval_tree(tree) == F(0)
    assert contract_expected(F(2), ((F(1,3),-12),(F(2,3),3)), lambda x:x) == F(0)


def test_domain_proof_quote_is_exact_mask_binding_cost():
    from itertools import product
    from scripts.witness.lifecore_kernel.unified_body import domain_proof_quote
    for edits in ((), (2,), (2, 5), (5, 2, 7), (2, 2)):
        for issues in ((), (0,), (1, 2, 3, 5, 6, 7, 9), (9, 0, 2, 2)):
            masks = list(product((0,1), repeat=len(edits)))
            seen = set()
            shared = cold = 32
            for mask in masks:
                shared += 16
                cold += 16
                for j, issued in enumerate(issues):
                    key = (j, tuple(bit if issued >= v else 0 for bit,v in zip(mask,edits)))
                    shared += 1 if key in seen else 2
                    cold += 2
                    seen.add(key)
            assert domain_proof_quote(iter(issues), iter(edits), share_rows=True) == shared
            assert domain_proof_quote(iter(issues), iter(edits), share_rows=False) == cold
            assert shared <= cold


@pytest.mark.parametrize("quota", [0, 1, 2, 4, 8, 16, 32, 64])
def test_paid_singleton_survives_optional_guard_condensation(quota):
    from itertools import product
    from scripts.witness.lifecore_kernel.unified_body import complete_policy_units, edit_policy_menu
    from scripts.witness.lifecore_kernel.metered_material import certify_public_tree_metered
    from scripts.witness.lifecore_kernel.generative_closure import solve_public_menu
    from scripts.witness.lifecore_kernel.strict_budget_partition import BudgetExhausted
    universe = set(product(range(2),range(3),range(2)))
    cells = {(0,1,0), (0,1,1)}
    admitted = {(1,1,0)}
    unknown = universe - cells - admitted
    refuted, fresh = {}, {}
    # Bind every completed product before buying wider guard discovery.
    initial = ComputeMeter(100)
    for c in sorted(cells):
        menu = lambda b: edit_policy_menu(('en','zh'), (F(-1,8),F(-1,8)), b, 20, 4)
        cert = certify_public_tree_metered(menu, ('apply','skip'), 500,20,'ev:5:5',str(c),initial)
        initial.spend(1,'policy_singleton_product')
        refuted[c] = dict(cert=cert,menu_fn=menu)
        fresh[c] = (cert,menu,20,'ev:5:5')
    m = ComputeMeter(quota)
    units, clashes, partial = complete_policy_units(
        refuted, admitted, unknown, 500,20,'ev:5:5',m, [],fresh,allow_partial=True)
    covered = set()
    for guard, rep, cert in units:
        domain = {c for c in universe if all(c[i]==v for i,v in guard)}
        assert domain <= cells
        covered |= domain
        assert cert['evidence_version']=='ev:5:5'
        for c in domain:
            for b in range(cert['lo'],cert['hi']+1):
                assert solve_public_menu(refuted[c]['menu_fn'](b),('apply','skip'))[0][0]=='skip'
        if partial:
            assert len(guard)==3 and domain=={rep}
    assert covered==cells
    assert m.spent<=quota
    if quota==0:
        assert partial and not clashes
        with pytest.raises(BudgetExhausted):
            complete_policy_units(refuted,admitted,unknown,500,20,'ev:5:5',
                                  ComputeMeter(0),[],fresh)
    partial_units, clashes, partial = complete_policy_units(
        refuted,admitted,unknown,500,20,'ev:5:5',ComputeMeter(0),[],fresh,partial=True,allow_partial=True)
    assert partial and not clashes
    assert {rep for _,rep,_ in partial_units}==cells


def test_recovered_partial_product_can_catalyze_next_certificate_without_reusing_stale_authority():
    from scripts.witness.lifecore_kernel.unified_body import complete_policy_units, edit_policy_menu
    from scripts.witness.lifecore_kernel.metered_material import (
        certify_public_tree_metered, rebind_terminal_edit_certificate,
    )
    cell=(0,1,0)
    menu=lambda b: edit_policy_menu(('en','zh'),(F(-1,8),F(-1,8)),b,20,4)
    m=ComputeMeter(100)
    cert=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:5:5','old',m)
    m.spend(1,'policy_singleton_product')
    units,_,partial=complete_policy_units({cell:dict(cert=cert,menu_fn=menu)},set(),set(),
                                          500,20,'ev:5:5',ComputeMeter(0),[],{},partial=True,allow_partial=True)
    assert partial
    parent=units[0][2]
    cold, inherited=ComputeMeter(100),ComputeMeter(100)
    expected=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:6:6','new',cold)
    product=rebind_terminal_edit_certificate(parent,menu,500,20,'ev:6:6','new',inherited,extra_anchor=True)
    assert product==expected
    assert product['evidence_version']!=parent['evidence_version']
    assert 0<inherited.spent<cold.spent
    changed=lambda b: edit_policy_menu(('en','zh'),(F(1,8),F(1,8)),b,20,4)
    assert rebind_terminal_edit_certificate(parent,changed,500,20,'ev:6:6','new',
                                            ComputeMeter(100),extra_anchor=True) is None


@pytest.mark.parametrize('belief', [0,250,500,750,1000])
def test_paid_terminal_law_transfers_without_donor_guard(belief):
    from scripts.witness.lifecore_kernel.metered_material import (
        certify_public_tree_metered, rebind_terminal_edit_certificate,
        terminal_edit_proof_key, terminal_edit_parent,
    )
    from scripts.witness.lifecore_kernel.unified_body import edit_policy_menu
    from scripts.witness.lifecore_kernel.unified_material import Organization, pack
    menu=lambda b: edit_policy_menu(('en','zh'),(F(-1,8),F(-1,4)),b,20,4)
    cold=ComputeMeter(100)
    cert=certify_public_tree_metered(menu,('apply','skip'),belief,20,'ev:1:1','donor',cold)
    assert terminal_edit_proof_key(menu(belief))==pack(cert['value_vector'])
    old=dict(cert,covered_cells=[[0,1,0],[0,1,1]])
    donor=Organization('continuation','donor','body',{},0,20,dict(cert=old),'old',5)
    candidate=(donor,9)
    assert terminal_edit_parent((candidate,),belief,extra_anchor=True)==candidate
    met=ComputeMeter(100)
    received=rebind_terminal_edit_certificate(old,menu,belief,20,'ev:2:2','receiver',met,extra_anchor=True)
    expected=certify_public_tree_metered(menu,('apply','skip'),belief,20,'ev:2:2','receiver',ComputeMeter(100))
    assert received==expected and 'covered_cells' not in received
    assert met.spent<cold.spent
    wrong=lambda b: edit_policy_menu(('other','zh'),(F(-1,8),F(-1,4)),b,20,4)
    if belief!=0:
        assert terminal_edit_proof_key(wrong(belief))!=terminal_edit_proof_key(menu(belief))
        assert rebind_terminal_edit_certificate(old,wrong,belief,20,'ev:2:2','receiver',
                                                ComputeMeter(100),extra_anchor=True) is None


def test_terminal_parent_selection_rejects_missing_endpoint_and_changed_law():
    from scripts.witness.lifecore_kernel.metered_material import (
        certify_public_tree_metered, terminal_edit_parent, terminal_edit_proof_key,
    )
    from scripts.witness.lifecore_kernel.unified_body import edit_policy_menu
    from scripts.witness.lifecore_kernel.unified_material import Organization
    menu=lambda b: edit_policy_menu(('en','zh'),(F(-1,8),F(-1,4)),b,20,4)
    narrow=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:1:1','narrow',ComputeMeter(100),extra_anchor=False)
    wide=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:1:1','wide',ComputeMeter(100))
    def org(k,c):
        return Organization('continuation',k,'body',{},0,20,dict(cert=c),'t',1)
    a,b=(org('a',narrow),1),(org('b',wide),2)
    assert terminal_edit_parent((a,),500,extra_anchor=True) is None
    assert terminal_edit_parent((a,b),500,extra_anchor=True)==b
    assert terminal_edit_parent((a,b),500,extra_anchor=False)==a
    for src,values,floor,fee in [(('en','zh'),(F(-1,8),F(-1,4)),21,4),
                                 (('en','zh'),(F(-1,8),F(-1,4)),20,5),
                                 (('en','zh'),(F(-1,8),F(-1,3)),20,4)]:
        assert terminal_edit_proof_key(edit_policy_menu(src,values,500,floor,fee))!=terminal_edit_proof_key(menu(500))


def test_shared_clash_material_has_one_real_carrier_and_one_parent_per_witness():
    import sqlite3
    from scripts.witness.lifecore_kernel.unified_body import (
        bind_shared_policy_clashes, shared_policy_clash_payload,
        discover_metered_with_clash_hotstart_v6,
    )
    from scripts.witness.lifecore_kernel.unified_material import Material, Organization, digest
    clashes=[[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2]]
    def org(i,witnesses):
        return Organization('continuation',f'policy:{i}','body',{'role':{'eq':'edit_policy'}},
                            0,20,dict(rejected_clashes=witnesses,action='skip'),'t',1)
    replicated=[org(i,clashes) for i in range(12)]
    compact=[org(i,shared_policy_clash_payload(clashes,i)) for i in range(12)]
    def stored(products):
        c=sqlite3.connect(':memory:')
        c.row_factory=sqlite3.Row
        try:
            m=Material(c)
            c.execute('BEGIN')
            for p in products:
                m.publish(p)
            c.commit()
            return m.rows('continuation'), m.payload_bytes('continuation')
        finally:
            c.close()
    original,old_bytes=stored(replicated)
    common,new_bytes=stored(compact)
    assert new_bytes<old_bytes
    a,parents_a=bind_shared_policy_clashes(original)
    b,parents_b=bind_shared_policy_clashes(common)
    assert a==b==clashes
    assert len({p['digest'] for p in parents_a.values()})==1
    assert {p['digest'] for p in parents_b.values()}=={digest(compact[0].content())}
    refuted={(0,1,0),(0,1,1)}
    protected={(1,1,0),(0,0,0),(0,2,1)}
    m0,m1=ComputeMeter(100),ComputeMeter(100)
    assert discover_metered_with_clash_hotstart_v6(refuted,protected,set(),m0,a)==discover_metered_with_clash_hotstart_v6(refuted,protected,set(),m1,b)
    assert m0.spent==m1.spent
    # Removing the common carrier does not authorize an unknown cell.
    # Discover can reconstruct the missing witness from protected support.
    missing,_=bind_shared_policy_clashes(common[1:])  # order is key, first is policy:0
    assert not missing
    guards,_=discover_metered_with_clash_hotstart_v6(refuted,protected,set(),ComputeMeter(100),missing)
    for guard,cell in guards:
        assert all(cell[k]==v for k,v in guard)
        assert not any(all(p[k]==v for k,v in guard) for p in protected)


def test_shared_clash_binding_preserves_order_and_distinct_provenance():
    from scripts.witness.lifecore_kernel.unified_body import bind_shared_policy_clashes
    from scripts.witness.lifecore_kernel.unified_material import Organization, digest
    def org(key,clashes):
        return Organization('continuation',key,'body',{},0,0,dict(rejected_clashes=clashes),'t',1)
    a,b=org('a',[[1],[0]]),org('b',[[1],[2]])
    witnesses,parents=bind_shared_policy_clashes([a,b])
    assert witnesses==[[1],[0],[2]]
    assert parents[(1,)]['digest']==parents[(0,)]['digest']==digest(a.content())
    assert parents[(2,)]['digest']==digest(b.content())


def test_regeneration_equivalence_releases_only_redundant_stale_material():
    from scripts.witness.lifecore_kernel.metered_material import (
        certify_public_tree_metered, rebind_terminal_edit_certificate, terminal_edit_regeneration_key,
    )
    from scripts.witness.lifecore_kernel.unified_body import edit_policy_menu, compact_stale_policy_parents
    from scripts.witness.lifecore_kernel.unified_material import Organization, digest
    menu=lambda b: edit_policy_menu(('en','zh'),(F(-1,8),F(-1,4)),b,20,4)
    a=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:1:1','a',ComputeMeter(100))
    b=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:2:2','b',ComputeMeter(100))
    b['covered_cells']=[[1,0,0]]
    c=certify_public_tree_metered(menu,('apply','skip'),500,20,'ev:3:3','c',ComputeMeter(100),extra_anchor=False)
    invalid=dict(b,menu_sig='invalid')
    assert terminal_edit_regeneration_key(a)==terminal_edit_regeneration_key(b)
    assert terminal_edit_regeneration_key(a)!=terminal_edit_regeneration_key(c)
    assert terminal_edit_regeneration_key(invalid) is None
    def org(k,cert):
        return Organization('continuation',k,'body',{},0,20,dict(cert=cert),'t',1)
    material={k:(org(k,cert),i) for i,(k,cert) in enumerate(zip('abcd',(a,b,c,invalid)),1)}
    keys={k:terminal_edit_regeneration_key(o.payload['cert']) for k,(o,_) in material.items()}
    kept,released=compact_stale_policy_parents(material,keys)
    assert set(kept)=={'a','c','d'}
    assert released==[dict(released=digest(material['b'][0].content()),receipt=2,
                           regenerable_from=digest(material['a'][0].content()),parent_receipt=1)]
    for pt in [0,250,500,750,1000]:
        for anchor in [False,True]:
            x,y=ComputeMeter(100),ComputeMeter(100)
            ra=rebind_terminal_edit_certificate(a,menu,pt,20,'ev:4:4','receiver',x,extra_anchor=anchor)
            rb=rebind_terminal_edit_certificate(b,menu,pt,20,'ev:4:4','receiver',y,extra_anchor=anchor)
            assert ra==rb and x.spent==y.spent


@pytest.mark.parametrize('cash',range(20,121))
def test_common_refinement_never_spends_the_funded_single_route(cash):
    from scripts.witness.lifecore_kernel.unified_body import common_route_fallback, overlap_refinement_tail
    tail=Stock(0,20)
    routes=(('archive',cost(35,uses=1)),('resident',cost(25,uses=1)))
    for rights in (0,1):
        stock=Stock(rights,cash)
        funded=common_route_fallback(stock,tail,routes)
        oracle=solve_renewal_cut(NativeCut(tuple(Action(k,(step,)) for k,step in routes),stock,tail),meter=ComputeMeter(100))
        assert (funded is None)==(not oracle['values'])
        if funded is not None:
            assert funded[2]==oracle['action']
        for paired in (False,True):
            protected=overlap_refinement_tail(stock,tail,routes,18,12,10,paired_possible=paired,compare_escrow=8)
            if protected is None:
                continue
            assert stock.covers(cost(12).pull(protected))
            if funded is not None:
                for actual in range(12, min(18,cash-protected.cash)+1):
                    after=Stock(rights,cash-actual-8)
                    assert after.covers(funded[3].pull(tail))
    # No paired effect, and even the optimistic archive saving cannot repay binding.
    assert overlap_refinement_tail(Stock(1,120),tail,routes,18,12,13,paired_possible=False) is None


def test_overlap_can_open_an_unfunded_route_without_inventing_a_fallback():
    from scripts.witness.lifecore_kernel.unified_body import overlap_refinement_tail
    tail=Stock(0,20)
    routes=(('archive',cost(80,uses=1)),)
    assert overlap_refinement_tail(Stock(1,40),tail,routes,18,12,1,paired_possible=True)==tail
    assert overlap_refinement_tail(Stock(1,31),tail,routes,18,12,1,paired_possible=True) is None


def test_common_optional_population_replacement_and_real_payload_rent():
    import sqlite3
    from scripts.witness.lifecore_kernel.unified_material import Material, Organization
    from scripts.witness.lifecore_kernel.unified_body import payload_rent
    c=sqlite3.connect(':memory:')
    c.row_factory=sqlite3.Row
    try:
        m=Material(c)
        c.execute('BEGIN')
        def org(k,role,size=0):
            return Organization('continuation',k,'body',{'role':{'eq':role}},0,0,
                                dict(role=role,material='a'*size),'t',1)
        a,b=org('a','edit_policy',4000),org('b','alt_state',100)
        assert m.replace_group('continuation',(),(a,b),2)
        assert m.replacement_room('continuation',(),2)==0
        assert m.replacement_room('continuation',('a',),2)==1
        for role in ('relation_rule','interface_plan','use_case','renewal_method','alt_state','edit_policy'):
            proposal=org('x',role)
            old=m.payload_bytes('continuation')
            assert not m.replace_group('continuation',(),(proposal,),2)
            assert m.payload_bytes('continuation')==old
            assert {o.key for o in m.rows('continuation')}=={'a','b'}
        proposal=org('x','use_case',0)
        before,after=m.replacement_payload_bytes('continuation',('a',),(proposal,),meter=ComputeMeter(2))
        assert before==m.payload_bytes('continuation')
        assert m.replace_group('continuation',('a',),(proposal,),2)
        assert after==m.payload_bytes('continuation')
        assert payload_rent(before)==2 and payload_rent(after)==1
        # Grandfather an already occupied historical body without growth.
        assert m.replace_group('continuation',('b',),(org('y','interface_plan'),),1)
        assert not m.replace_group('continuation',(),(org('z','relation_rule'),),1)
        # The actual in-flight product can become an ordinary product in one slot.
        assert m.replace_group('continuation',('y',),(org('future:active','future'),),2)
        assert m.replace_group('continuation',('future:active',),(org('child','use_case'),),2)
        assert {o.key for o in m.rows('continuation')}=={'x','child'}
        c.rollback()
        assert not m.rows('continuation')
    finally:
        c.close()


@pytest.mark.parametrize('scans',[0,1,8,16])
@pytest.mark.parametrize('sizes',[(4095,4096),(4096,4097),(4097,4096)])
@pytest.mark.parametrize('existing',[False,True])
def test_first_use_material_rent_is_paid_in_every_empirical_branch(scans,sizes,existing):
    from scripts.witness.lifecore_kernel.unified_body import first_use_material_menu,payload_rent
    dist=((F(1,2),(F(1),F(scans+1)),1),(F(1,2),(F(0),F(scans)),1))
    menu=first_use_material_menu(dist,40,4,10,*sizes,existing=existing)
    old='keep' if existing else 'release'
    cut=NativeCut(menu,Stock(0,2000),Stock(0,20))
    solved=solve_renewal_cut(cut,meter=ComputeMeter(512))
    assert solved['values']==native_menu_oracle(cut)
    assert solved['values'][old]==-20-(F(scans)+F(1,2))*payload_rent(sizes[0])
    assert solved['values']['publish']==-12-(F(scans)+F(1,2))*payload_rent(sizes[1])
    poor=NativeCut(menu,Stock(0,20),Stock(0,20))
    assert solve_renewal_cut(poor,meter=ComputeMeter(512))['values']==native_menu_oracle(poor)


@pytest.mark.parametrize('cash', [20,31,42,80,200])
def test_mandatory_terminal_contraction_keeps_full_support_and_mixed_branches(cash):
    # A terminal word can have a nontrivial guard, a produced right and
    # negative utility. Mixed nonterminal successors retain their decisions.
    terminal=Action('terminal',(cost(5,guard=11,uses=1,makes=2),cost(6,uses=2)),utility=F(-2))
    other=Action('alternative',(cost(2,uses=1),),utility=F(5))
    recursive=Action('refine',(cost(2,uses=1),),replies=((1,(terminal,other)),))
    actions=(Action('direct',(cost(12,uses=1),)),
             Action('produce',(cost(3,makes=1),),replies=((F(1,3),(terminal,)),(F(2,3),(recursive,other)))))
    for tools in (0,1,3):
        cut=NativeCut(actions,Stock(tools,cash),Stock(0,20))
        old,new=ComputeMeter(1000),ComputeMeter(1000)
        expected=native_menu_oracle(cut)
        assert solve_renewal_cut(cut,meter=old,contract_terminal=False)['values']==expected
        assert solve_renewal_cut(cut,meter=new)['values']==expected
        assert new.spent<=old.spent


def test_first_use_quotients_only_equal_terminal_effects():
    from scripts.witness.lifecore_kernel.unified_body import first_use_material_menu
    # Twelve empirical origins, but only two identical terminal effects.
    dist=tuple((F(1,12),(F(i%2),F(3)),1) for i in range(12))
    menu=first_use_material_menu(dist,40,4,10,4096,4097)
    assert all(len(a.replies)==2 for a in menu)
    assert all(sum(m for m,_ in a.replies)==1 for a in menu)
    cut=NativeCut(menu,Stock(0,200),Stock(0,20))
    assert solve_renewal_cut(cut,meter=ComputeMeter(32))['values']==native_menu_oracle(cut)


def test_regeneration_compaction_cannot_remove_unique_common_witness():
    from scripts.witness.lifecore_kernel.unified_body import compact_stale_policy_parents
    from scripts.witness.lifecore_kernel.unified_material import Organization
    def make(k,clashes):
        return Organization('continuation',k,'body',{},0,0,dict(rejected_clashes=clashes),'t',1)
    material={'a':(make('a',[[0]]),1),'b':(make('b',[[1]]),2),'c':(make('c',[[0]]),3)}
    kept,released=compact_stale_policy_parents(material,dict.fromkeys(material,'same-law'))
    assert set(kept)=={'a','b'} and len(released)==1
    assert released[0]['receipt']==3 and released[0]['parent_receipt']==1


@pytest.mark.parametrize('sizes',[(0,1),(4096,4097),(4097,4096),(4097,8192)])
@pytest.mark.parametrize('existing',[False,True])
def test_paid_first_use_terminal_quote_is_exact_across_all_cash_boundaries(sizes,existing):
    from scripts.witness.lifecore_kernel.unified_body import first_use_material_menu
    dist=((F(1,7),(F(1),F(2)),1),(F(2,7),(F(0),F(0)),1),
          (F(4,7),(F(1),F(12)),1))
    strict=0
    for rights in (0,1):
        tail=Stock(1,17)
        old=first_use_material_menu(dist,40,4,10,*sizes,existing=existing)
        new=first_use_material_menu(dist,40,4,10,*sizes,existing=existing,tail=tail)
        for cash in range(0,110):
            stock=Stock(rights,cash)
            a,b=ComputeMeter(1000),ComputeMeter(1000)
            oracle=native_menu_oracle(NativeCut(old,stock,tail))
            x=solve_renewal_cut(NativeCut(old,stock,tail),meter=a)
            y=solve_renewal_cut(NativeCut(new,stock,tail),meter=b)
            assert x['values']==y['values']==oracle
            assert x['action']==y['action']
            if rights and cash>=100:
                assert b.spent<a.spent
                strict+=1
    assert strict>0


@pytest.mark.parametrize('capacity',range(1,7))
def test_completion_capacity_is_actual_two_cut_population(capacity):
    import sqlite3
    from scripts.witness.lifecore_kernel.unified_material import Material, Organization
    c=sqlite3.connect(':memory:')
    c.row_factory=sqlite3.Row
    try:
        m=Material(c)
        c.execute('BEGIN')
        def org(k):
            return Organization('continuation',k,'body',{},0,0,{},'t',0)
        for other in range(7):
            for managed_n in range(5):
                for o in m.rows('continuation'):
                    m.release('continuation',o.key)
                managed=[f'm:{i}' for i in range(managed_n)]
                for k in [f'o:{i}' for i in range(other)]+managed+['future:active']:
                    m.publish(org(k))
                current,terminal=m.successor_room('continuation',managed,('future:active',),capacity)
                assert terminal-current in (0,1)
                for kept in range(managed_n+1):
                    for method in (0,1):
                        for formed in (0,1):
                            # Literal population at the two transaction cuts.
                            live=other+managed_n+1
                            final=live-1
                            legal=(other+kept+method+1<=max(capacity,live)
                                   and other+kept+method+formed<=max(capacity,final))
                            contracted=kept+method+max(0,formed-(terminal-current))<=current
                            assert contracted==legal
    finally:
        c.close()


@pytest.mark.parametrize('capacity',[0,1,2,3,4,8])
def test_same_generation_word_predicts_and_emits_full_material_effect(capacity):
    import sqlite3
    from itertools import product
    from scripts.witness.lifecore_kernel.unified_material import Material,Organization,pack
    c=sqlite3.connect(':memory:')
    c.row_factory=sqlite3.Row
    try:
        m=Material(c)
        keys=('a','b','c')
        def org(k,v):
            return Organization('continuation',k,'body',{},0,0,dict(value='x'*v),'t',v)
        for flags in product((0,1),repeat=3):
            for effect in product((0,1,2),repeat=3): # unchanged, absent, new version
                c.execute('BEGIN')
                old={k:org(k,i+1) for i,k in enumerate(keys) if flags[i]}
                for o in old.values(): m.publish(o)
                retire=[k for k,a in zip(keys,effect) if a==1]
                births=[org(k,8+i) for i,(k,a) in enumerate(zip(keys,effect)) if a==2]
                expected={k:o for k,o in old.items() if k not in retire}
                expected.update({o.key:o for o in births})
                word=m.word('continuation',retire,births)
                assert m.successor(old,word)==set(expected)
                before,after=m.replacement_payload_bytes('continuation',retire,births)
                assert before==sum(len(pack(o.payload).encode()) for o in old.values())
                assert after==sum(len(pack(o.payload).encode()) for o in expected.values())
                legal=len(expected)<=max(capacity,len(old))
                assert m.replacement_fits('continuation',retire,births,capacity)==legal
                assert m.apply_word('continuation',word,capacity)==legal
                assert {o.key:o.content() for o in m.rows('continuation')}=={
                    k:o.content() for k,o in (expected if legal else old).items()}
                c.rollback()
        c.execute('BEGIN')
        m.publish(org('a',1))
        c.execute("CREATE TRIGGER reject_c BEFORE INSERT ON organization WHEN NEW.key='c' BEGIN SELECT RAISE(ABORT,'injected'); END")
        with pytest.raises(sqlite3.IntegrityError):
            m.replace_group('continuation',('a',),(org('b',2),org('c',3)),capacity=3)
        assert [o.key for o in m.rows('continuation')]==['a']
        c.rollback()
    finally:
        c.close()


@pytest.mark.parametrize('wide', [F(0), F(1,3), F(1)])
def test_common_priced_successor_word_matches_active_program_and_stock(wide):
    from scripts.witness.lifecore_kernel.future_use import (
        native_public_word, public_programs, remaining,
    )

    class Tariff:
        BASE, TRACE, EVAL, BYTE, WORK, EDIT = 3, 2, 1, 1, 1, 4

        @staticmethod
        def reserve(n):
            return 2*n+1

    floor, price = 20, F(1,256)
    rows = [('en',8,2), ('en',24,1), ('zh',16,3)]
    scores = {0:F(-1,3), 1:F(3,4), 2:F(-1,2)}
    words = []
    programs = public_programs(Tariff, rows, wide, 2, True, price, 4, floor,
                               word_sink=words)
    assert len(words) == len(programs)

    # Bind a known full-span score at the successful reveal, never at the
    # early contact or at an unsuccessful/censored span. This is a public
    # fixed-score oracle, not an estimate from a single-byte observation.
    def bind_scores(word, program):
        if not program.edit:
            return word
        _, outer = word
        mark, mass, reward, guard, debit, prepare = outer[0]
        adjusted = []
        for got, p, r, g, d, reveal in prepare[1]:
            edges = []
            for i, q, v, gg, dd, child in reveal[1]:
                src, span, _ = rows[i]
                success = remaining((src,span), program.source, got) is not None
                edges.append([i,q,v+scores[i]*int(success),gg,dd,child])
            adjusted.append([got,p,r,g,d,['reveal',edges]])
        return ['edit', [[mark,mass,reward,guard,debit,['prepare',adjusted]]]]

    actions = []
    for idx, (prog,word) in enumerate(zip(programs,words,strict=True)):
        name = str(idx)
        action = native_public_word(name,bind_scores(word,prog),price)
        actions.append(action)
        at_need = NativeCut((action,),Stock(0,prog.need),Stock(0,floor))
        below = NativeCut((action,),Stock(0,prog.need-1),Stock(0,floor))
        assert native_menu_oracle(at_need) == {name:prog.value(scores)/price}
        assert native_menu_oracle(below) == {}
        result = solve_renewal_cut(at_need,meter=ComputeMeter(4096))
        assert result['values'] == native_menu_oracle(at_need)
    for wallet in sorted({p.need for p in programs}):
        cut = NativeCut(tuple(actions),Stock(0,wallet),Stock(0,floor))
        expected = {str(i):p.value(scores)/price for i,p in enumerate(programs)
                    if p.need <= wallet}
        answer = solve_renewal_cut(cut,meter=ComputeMeter(16384))
        assert answer['values'] == expected == native_menu_oracle(cut)
        assert answer['action'] == max(expected,key=expected.get)


def test_common_priced_successor_word_changes_terminal_edit_with_shared_future_stock():
    from scripts.witness.lifecore_kernel.future_use import native_public_word
    from scripts.witness.lifecore_kernel.unified_body import edit_policy_menu

    # The actual ordinary terminal menu, in its declared 1/256 value units,
    # prefers applying in isolation. The same physical cut may not afford
    # that edit AND a valuable subsequent production.
    floor, fee, price = 20, 4, F(1,256)
    terminal = edit_policy_menu(('en','zh'), (2*price,2*price), 500, floor, fee)
    roots = tuple(native_public_word(k,[k,v],price) for k,v in terminal.items())
    assert solve(roots,wallet=24,reserve=floor)['action'] == 'apply'
    downstream = (Action('stop'), Action('retain',(cost(4),),9))
    joint = tuple(native_public_word(k,[k,v],price,successors=downstream)
                  for k,v in terminal.items())
    assert solve(joint,wallet=24,reserve=floor)['values'] == {'apply':2,'skip':5}
    assert solve(joint,wallet=28,reserve=floor)['values'] == {'apply':7,'skip':5}
    assert solve(joint,wallet=24,reserve=floor)['action'] == 'skip'
    assert solve(joint,wallet=28,reserve=floor)['action'] == 'apply'


def test_common_priced_successor_word_rejects_missing_mass():
    from scripts.witness.lifecore_kernel.future_use import native_public_word
    with pytest.raises(ValueError,match='mass'):
        native_public_word('unbound',['edit',[[0,F(1,2),0,4,4,None]]],F(1))


@pytest.mark.parametrize('floor', [0, 20, 120])
@pytest.mark.parametrize('belief', [0, 1, 500, 999, 1000])
def test_common_public_projection_preserves_paid_certificate_and_native_word(floor, belief):
    from scripts.witness.lifecore_kernel.generative_closure import (
        eval_tree, pull_tree, project_public_word, solve_projected_public_menu,
    )
    from scripts.witness.lifecore_kernel.metered_material import certify_public_tree_metered
    from scripts.witness.lifecore_kernel.future_use import native_public_word

    order = ('apply', 'skip', 'use', 'cold')
    def menu(b):
        p = F(b,1000)
        def successors():
            return {'use': [('x', F(1), F(3), floor+8, 8, None)],
                    'cold': [('x', F(1), F(2), floor+1, 1, None)]}
        return {
            'apply': [(m,w,r,floor+4,4,successors)
                      for m,w,r in [('a',p,F(-4)),('b',1-p,F(-1))] if w],
            'skip': [('x',F(1),F(0),floor,0,None)],
        }

    def exhaustive(m):
        # Independent policy expansion, with original scalar tree
        # evaluation and original backward resource traversal.
        from itertools import product
        out = []
        for action in order:
            if action not in m:
                continue
            branches = m[action]
            children = [exhaustive(fn()) if fn is not None else [None]
                        for _,_,_,_,_,fn in branches]
            for selected in product(*children):
                out.append([action, [[mark,str(w),str(v),g,d,t]
                            for (mark,w,v,g,d,_),t in zip(branches,selected,strict=True)]])
        return out

    all_words = exhaustive(menu(belief))
    expected = max(all_words, key=eval_tree)
    tree, value, need = solve_projected_public_menu(menu(belief),order,floor)
    # A zero-probability child is absent. Each positive branch selects its
    # own earliest maximizer; the independently enumerated tie agrees.
    assert tree == expected
    assert (value,need) == (eval_tree(expected),pull_tree(expected,floor))
    assert project_public_word(tree,floor) == (value,need)
    cert = certify_public_tree_metered(menu,order,belief,floor,'ev:joint','same',
                                       ComputeMeter(256),extra_anchor=False)
    assert cert['tree'] == tree and cert['value'] == str(value) and cert['need'] == need
    action = native_public_word('fixed',tree,F(1))
    cut = NativeCut((action,),Stock(0,need),Stock(0,floor))
    assert native_menu_oracle(cut) == {'fixed':value}
    assert solve_renewal_cut(cut,meter=ComputeMeter(256))['values'] == {'fixed':value}
    if need:
        poor = NativeCut((action,),Stock(0,need-1),Stock(0,floor))
        assert native_menu_oracle(poor) == {}


def test_common_public_projection_keeps_zero_mass_resource_guard_and_earlier_tie():
    from scripts.witness.lifecore_kernel.generative_closure import (
        eval_tree, pull_tree, project_public_word, solve_projected_public_menu,
    )
    word = ['apply', [['present','1','0',4,4,None],['zero','0','100',40,2,None]]]
    assert project_public_word(word,20) == (eval_tree(word),pull_tree(word,20)) == (0,40)
    menu = {k:[['x',F(1),F(0),g,d,None]] for k,g,d in [('apply',8,4),('skip',0,0)]}
    tree,value,need = solve_projected_public_menu(menu,('apply','skip'),20)
    assert tree[0] == 'apply' and (value,need) == (0,24)


def test_common_successor_geometry_whole_family():
    from scripts.witness.lifecore_kernel.future_use import (
        contact_outcome, contact_successor_geometry, public_programs, _post_reveal_step,
    )
    class Tariff:
        BASE,TRACE,EVAL,BYTE,WORK,EDIT=3,2,1,1,1,4
        @staticmethod
        def reserve(n):
            return 2*n+1
    rows=[(src,n,w) for src,w in [('en',2),('zh',3)] for n in (8,16,24)]
    count=0
    for wide in (F(0),F(1,3),F(1,2),F(1)):
        for p in public_programs(Tariff,rows,wide,2,True,F(1,256),4,20):
            marks={}
            for cap,weight in ((1,1-wide),(3,wide)):
                if weight:
                    got=min(p.width,8*cap)
                    marks[got]=marks.get(got,F(0))+weight
            assert p.geometry==contact_successor_geometry(rows,p.source,p.width,wide)
            assert [(got,mass) for got,mass,_ in p.geometry]==list(marks.items())
            suffixes=[]
            for got,mass,branches in p.geometry:
                for idx,late,work in branches:
                    src,n,w=rows[idx]
                    missing=max(0,n-(got if src==p.source else 0))
                    assert late==(missing if missing<=8 else None)
                    expected_work=2*(got+missing)+int(bool(p.width))+int(bool(missing)) if missing<=8 else 0
                    assert work==expected_work
                    if late is not None:
                        suffixes.append((idx,mass*F(w,sum(x[2] for x in rows)),expected_work))
                    cap=1 if got==min(p.width,8) else 3
                    post,completed,formed=_post_reveal_step((),p,src,n,cap,
                        revoke_after_use=False,form_mode='later',birth_dist=((F(1),(F(0),),1),),unit=8)
                    assert completed==formed==(late is not None)
                    if formed:
                        assert post[0][1][0][-1]==(expected_work+7)//8
                    count+=1
            assert p.suffixes==tuple(suffixes)
    assert count==432
    # Actual censored/EOF replies need not belong to the forecast.
    assert contact_outcome('en',24,0,'en',8)==(8,18)
    assert contact_outcome('en',24,7,'en',16)==(None,0)
    with pytest.raises(ValueError,match='outside'):
        contact_outcome('en',8,9,'en',16)


def test_common_observation_formation_joint_resource_and_information():
    from scripts.witness.lifecore_kernel.future_use import observation_formation_words
    from scripts.witness.v_gob.production import Step
    from scripts.witness.v_gob.requirements import Phase
    def cost(name,n):
        return Step(name,0,Phase(n,n),0,None)
    routes=(('single',cost('single',2),0),('joint',cost('joint',5),1))
    samples=[(1,-1,10,1),(2,-1,-10,0),(1,100,100,0)]
    words=observation_formation_words(routes,samples,edit_fee=2,birth_fee=4,
        proof_fee=12,maintenance_fee=1,price=F(1))
    assert len(words)==4
    for wallet in range(10,41):
        cut=NativeCut(words,Stock(0,wallet),Stock(0,10))
        actual=solve_renewal_cut(cut,meter=ComputeMeter(1024))
        assert actual['values']==native_menu_oracle(cut)
        assert actual['action']==max(actual['values'],key=actual['values'].get,default=None)
    poor=solve_renewal_cut(NativeCut(words,Stock(0,20),Stock(0,10)),meter=ComputeMeter(1024))
    rich=solve_renewal_cut(NativeCut(words,Stock(0,40),Stock(0,10)),meter=ComputeMeter(1024))
    assert poor['action']=='single:publish'
    assert rich['action']=='joint:publish'
    assert rich['values']=={'single:release':F(-8),'single:publish':F(-13,2),
                            'joint:release':F(-7),'joint:publish':F(-11,2)}
    assert observation_formation_words(routes,[],edit_fee=2,birth_fee=4,
        proof_fee=12,maintenance_fee=1)==()
    with pytest.raises(ValueError,match='unclosed'):
        observation_formation_words(routes,[(3,1,1,None)],edit_fee=2,birth_fee=4,
            proof_fee=12,maintenance_fee=1)


@pytest.mark.parametrize('refund',[0,2,4,12])
def test_receipt_joint_edit_birth_resource_cut(refund):
    from scripts.witness.lifecore_kernel.future_use import ReceiptSettlement,receipt_formation_words
    receipt=ReceiptSettlement(refund,4,True)
    # 4 realized choices, each from two independent receipt origins.
    samples=[(4*int(edit)+2*int(birth)+k,edit,birth,10 if edit else -10,
              (0 if birth else 9)+k)
             for edit in (False,True) for birth in (False,True) for k in (0,1)]
    words=receipt_formation_words(receipt,samples,birth_fee=3,price=F(1))
    assert len(words)==4
    for wallet in range(20,45):
        cut=NativeCut(words,Stock(0,wallet),Stock(0,20))
        actual=solve_renewal_cut(cut,meter=ComputeMeter(1024))
        assert actual['values']==native_menu_oracle(cut)
        expected={}
        for edit in (False,True):
            for birth in (False,True):
                debit=max(0,4-refund)*edit
                fee=int(birth)*3
                later=0 if birth else 9
                if wallet>=20+debit+fee+later+1:
                    expected[('apply' if edit else 'skip')+(':publish' if birth else ':release')]=(
                        F(6)*edit-fee-later-F(1,2))
        assert actual['values']==expected
    # Even a large confirmed refund cannot purchase a birth before settlement.
    cut=NativeCut(words,Stock(0,22),Stock(0,20))
    assert not any(k.endswith(':publish') for k in native_menu_oracle(cut))
    assert not receipt_formation_words(receipt,samples[:-2],birth_fee=3,price=F(1))
    assert not receipt_formation_words(ReceiptSettlement(refund,4,False),samples,birth_fee=3)
    assert receipt.post_refund_cash(20)==20+refund


def test_current_active_word_same_edit_value_and_receipt_debit():
    from scripts.witness.lifecore_kernel.future_use import public_programs,native_public_word,coverage_signature
    class Tariff:
        BASE,TRACE,EVAL,BYTE,WORK,EDIT=3,2,1,1,1,4
        @staticmethod
        def reserve(n):
            return 2*n+1
    rows=[('en',8,1),('zh',16,2)]
    price=F(1,256)
    old=public_programs(Tariff,rows,F(1,2),2,True,price,F(4),20)
    for debit in range(5):
        words=[]
        current=public_programs(Tariff,rows,F(1,2),2,True,price,F(4),20,
                               receipt_debit=debit,word_sink=words)
        tariff=(3,2,1,1,1,4)
        a_sig=coverage_signature(tariff,2,True,True,F(1,2),rows,old)
        b_sig=coverage_signature(tariff,2,True,True,F(1,2),rows,current)
        assert (a_sig==b_sig)==(debit==4)
        for a,b,tree in zip(old,current,words,strict=True):
            assert a.action()==b.action()
            assert a.value({})==b.value({})
            assert b.need==a.need-(Tariff.EDIT-debit)*int(b.edit)
            action=native_public_word('current',tree,price)
            cut=NativeCut((action,),Stock(0,b.need),Stock(0,20))
            assert native_menu_oracle(cut)=={'current':b.value({})/price}
            assert solve_renewal_cut(cut,meter=ComputeMeter(512))['values']==native_menu_oracle(cut)


def test_receipt_observation_edit_birth_whole_joint_menu():
    from scripts.witness.lifecore_kernel.future_use import ReceiptSettlement,receipt_observation_words
    receipt=ReceiptSettlement(2,4,True)
    routes=(('single',cost(2),0),('joint',cost(5),1))
    samples=[]
    for route in ('single','joint'):
        for edit in (False,True):
            for birth in (False,True):
                for k in (0,1):
                    # Each arm's joint outcome includes actual later cost;
                    # independent cheap-route or high-gain choices lose.
                    later=(0 if (route,edit,birth)==('joint',True,True) else 20)
                    samples.append((route,len(samples),edit,birth,10 if edit else 0,later+k))
    menu=receipt_observation_words(receipt,routes,samples,birth_fee=3,price=F(1))
    assert len(menu)==8
    for wallet in range(20,61):
        cut=NativeCut(menu,Stock(0,wallet),Stock(0,20))
        assert solve_renewal_cut(cut,meter=ComputeMeter(1024))['values']==native_menu_oracle(cut)
    assert solve(menu,wallet=60,reserve=20)['action']=='joint:apply:publish'
    assert not receipt_observation_words(receipt,routes,samples[:-2],birth_fee=3)


@pytest.mark.parametrize('method_value,method_cost,method_forecast,direct_value,expected,status',[
    (2,4,3,8,'direct','separated_surrogate_intervals'),
    (5,2,20,6,'direct','conservative_overlap'),
    (9,2,1,3,'method','separated_surrogate_intervals'),
    (4,1,5,3,'direct','conservative_overlap'),
])
def test_whole_method_successor_competes_not_role_value(method_value,method_cost,method_forecast,
                                                         direct_value,expected,status):
    from scripts.witness.lifecore_kernel.future_use import select_whole_method_successor
    def plan(name,value,cash,forecast):
        return dict(total_value=str(value),value_bounds=[str(value),str(value)],
                    plan_need=20+cash,method=dict(action=name,cash_outlay=cash,res_value=F(forecast)),
                    chosen_program=name,kept_orgs=[name])
    method=plan('method',method_value,method_cost,method_forecast)
    direct=plan('direct',direct_value,0,0)
    got=select_whole_method_successor(method,direct)
    assert got['chosen_program']==expected
    assert got['kept_orgs']==[expected]
    assert got['method_competition']['status']==status
    assert got['method_competition']['method_lower']==str(method_value-method_cost)
    # Unknown remaining search bounds never become a separation claim.
    method['value_bounds'][1]=None
    direct['value_bounds'][1]=None
    assert select_whole_method_successor(method,direct)['method_competition']['status']=='conservative_overlap'


def test_whole_receipt_outcomes_match_tasks_and_count_skip_quality():
    from scripts.witness.lifecore_kernel.future_use import (
        ReceiptSettlement, matched_whole_receipt_samples, receipt_formation_words,
    )
    samples=[]
    outcomes={}
    for e in (False,True):
        for b in (False,True):
            for k in range(3):
                origin=len(samples)+1
                samples.append((origin,e,b,'1000000',0))
                outcomes[origin]=dict(workload='matched',loss=str(1 if not e and b else 9),
                                      cost=2 if b else 10)
    # A superficially impressive different task must not enter any arm.
    samples.insert(0,(999,True,True,'10000000',0))
    outcomes[999]=dict(workload='different',loss='0',cost=0)
    actual,meta=matched_whole_receipt_samples(samples,outcomes)
    assert len(actual)==12 and 999 not in meta['origins']
    assert meta['per_arm']==3
    menu=receipt_formation_words(ReceiptSettlement(0,4,True),actual,birth_fee=3,
                                 price=F(1),whole_outcomes=True)
    result=solve(menu,wallet=60,reserve=20)
    assert result['action']=='skip:publish'
    assert result['values']=={'skip:release':F(-10),'skip:publish':F(3),
                             'apply:release':F(-14),'apply:publish':F(-9)}
    # Remove all matching evidence in one legal arm, even though that arm
    # has a different-workload record: no common estimate is licensed.
    for origin,e,b,*_ in samples:
        if e and b and origin!=999:
            outcomes.pop(origin)
    assert matched_whole_receipt_samples(samples,outcomes)==([],None)


def test_whole_receipt_value_does_not_prepay_unpromised_future_history():
    from scripts.witness.lifecore_kernel.future_use import ReceiptSettlement, receipt_formation_words
    samples=[(len_id,e,b,10 if e else 0,1000 if b else 1200)
             for len_id,(e,b,k) in enumerate((e,b,k) for e in (False,True)
                       for b in (False,True) for k in range(2))]
    settlement=ReceiptSettlement(2,4,True)
    menu=receipt_formation_words(settlement,samples,birth_fee=3,price=F(1),whole_outcomes=True)
    cut=NativeCut(menu,Stock(0,25),Stock(0,20))
    values=native_menu_oracle(cut)
    assert values=={'skip:release':F(-1200),'skip:publish':F(-1003),
                    'apply:release':F(-1194),'apply:publish':F(-997)}
    assert solve_renewal_cut(cut,meter=ComputeMeter(512))['action']=='apply:publish'
    # Current birth and edit still cannot borrow a future grant.
    cut=NativeCut(menu,Stock(0,24),Stock(0,20))
    assert 'apply:publish' not in native_menu_oracle(cut)
    assert 'skip:publish' in native_menu_oracle(cut)


def test_matched_optional_words_common_quality_and_cash_cut():
    from scripts.witness.lifecore_kernel.future_use import matched_successor_words
    quotes={'none':0,'policy':8,'relation':16,'policy:relation':24}
    observations=[]
    for name,quote in quotes.items():
        for k in range(2):
            observations.append((name,len(observations),dict(workload='same',loss='0',
                            cost=1000 if name=='policy:relation' else 1100),quote//2))
    menu,meta=matched_successor_words(quotes,observations,price=F(1))
    assert meta['per_arm']==2
    assert solve(menu,wallet=44,reserve=20)['action']=='policy:relation'
    assert solve(menu,wallet=43,reserve=20)['action']=='none'
    assert not matched_successor_words(quotes,observations[:-2],price=F(1))[0]
    assert not matched_successor_words(quotes,[(*x[:2],dict(x[2],workload=x[0]),x[3])
                                               for x in observations],price=F(1))[0]


def test_complete_receipt_words_common_history_and_physical_tail():
    from scripts.witness.lifecore_kernel.future_use import ReceiptSettlement,complete_receipt_words
    quotes={'none':0,'policy':8,'relation':16,'policy:relation':24}
    observations=[]
    for e in ('skip','apply'):
        for b in ('release','publish'):
            for o,quote in quotes.items():
                name=f'{e}:{b}|{o}'
                for k in range(2):
                    observations.append((name,len(observations),dict(workload='same',loss='0',
                        cost=0 if name=='apply:publish|policy:relation' else 100),quote//2))
    menu,meta=complete_receipt_words(ReceiptSettlement(2,4,True),quotes,observations,
                                    birth_fee=3,price=F(1))
    assert len(menu)==16 and meta['per_arm']==2
    for wallet in range(20,60):
        cut=NativeCut(menu,Stock(0,wallet),Stock(0,20))
        assert solve_renewal_cut(cut,meter=ComputeMeter(1024))['values']==native_menu_oracle(cut)
    full='apply:publish|policy:relation'
    cut=NativeCut(menu,Stock(0,49),Stock(0,20))
    assert native_menu_oracle(cut)[full]==-19 # edit 4 + birth 3 + actual optional 12
    assert solve_renewal_cut(cut,meter=ComputeMeter(1024))['action']==full
    assert full not in native_menu_oracle(NativeCut(menu,Stock(0,48),Stock(0,20)))
    assert not complete_receipt_words(ReceiptSettlement(2,4,True),quotes,observations[:-2],
                                     birth_fee=3,price=F(1))[0]
    # Marginally supported choices from distinct tasks are not a whole word.
    changed=[(n,i,dict(outcome,workload=n),fee) for n,i,outcome,fee in observations]
    assert not complete_receipt_words(ReceiptSettlement(2,4,True),quotes,changed,
                                     birth_fee=3,price=F(1))[0]


def test_native_whole_word_residual_does_not_assume_unknown_or_unfunded_value():
    from scripts.witness.lifecore_kernel.future_use import NativeAction,matched_native_words
    def step(name,n):
        return Step(name,0,Phase(n,n),0,None)
    generators={'incumbent':(NativeAction('incumbent',(step('a',3),)),3),
                'rival':(NativeAction('rival',(step('b',5),)),5),
                'unknown':(NativeAction('unknown'),0),
                'unfunded':(NativeAction('unfunded',(step('c',30),)),30)}
    samples=[(n,i*2+k,dict(workload='same',loss='0',cost=c),fee)
             for i,(n,c,fee) in enumerate([('incumbent',10,3),('rival',1,4),('unfunded',0,0)])
             for k in range(2)]
    stock,tail=Stock(0,30),Stock(0,20)
    assert not matched_native_words(generators,samples,stock=stock,tail=tail)[0]
    words,meta=matched_native_words(generators,samples,stock=stock,tail=tail,incumbent='incumbent')
    assert meta['unknown']==['unknown'] and meta['unfunded']==['unfunded']
    assert meta['scope']=='supported_residual'
    cut=NativeCut(words,stock,tail)
    assert native_menu_oracle(cut)=={'incumbent':F(-13),'rival':F(-5)}
    assert solve_renewal_cut(cut,meter=ComputeMeter(512))['action']=='rival'
    assert not matched_native_words(generators,samples[2:],stock=stock,tail=tail,incumbent='incumbent')[0]


def test_observation_prefix_complete_word_backward_resource_and_value():
    from scripts.witness.lifecore_kernel.future_use import (
        ReceiptSettlement, complete_receipt_generators, matched_native_words,
    )
    quotes={'none':0,'relation':16}
    routes=(('single',cost(2),0),('joint',cost(5,40),1))
    generators=dict(complete_receipt_generators(ReceiptSettlement(2,4,True),quotes,
                                      birth_fee=3,routes=routes))
    target='joint:apply:publish|relation'
    samples=[(name,2*i+k,dict(workload='same',loss='0',
                      cost=0 if name==target else 100),quote//2)
             for i,(name,(_,quote)) in enumerate(generators.items()) for k in range(2)]
    for wallet in range(20,61):
        stock,tail=Stock(0,wallet),Stock(0,20)
        words,meta=matched_native_words(generators,samples,stock=stock,tail=tail)
        # With 20 or 21 units, even the cheapest observation needs
        # two more than the protected tail. No legal word exists.
        if wallet<22:
            assert not words and meta is None
            continue
        assert words
        cut=NativeCut(words,stock,tail)
        values=native_menu_oracle(cut)
        assert solve_renewal_cut(cut,meter=ComputeMeter(1024))['values']==values
        assert (target in values)==(wallet>=46)
        if target in values:
            assert values[target]==-20 # route 5 + birth 3 + edit 4 + actual relation 8
            assert solve_renewal_cut(cut,meter=ComputeMeter(1024))['action']==target


@pytest.mark.parametrize('refund',[0,2,4,20])
def test_receipt_resource_word_same_physical_suffix_at_every_cut(refund):
    from scripts.witness.lifecore_kernel.future_use import (
        ReceiptSettlement,complete_receipt_generators,receipt_formation_words,
        receipt_resource_signature,receipt_resource_tail,
    )
    settlement=ReceiptSettlement(refund,4,True)
    quotes={'none':0,'policy':8,'relation':16,'policy:relation':24}
    tail=Stock(7,20)
    generators=dict(complete_receipt_generators(settlement,quotes,birth_fee=3,birth_right=2))
    for name,(word,quote) in generators.items():
        main,_=name.split('|')
        edit,birth=main.split(':')
        e=max(0,4-refund) if edit=='apply' else 0
        b=3 if birth=='publish' else 0
        sig=receipt_resource_signature(word.steps)
        assert receipt_resource_tail(sig,tail)==Stock(5 if b else 7,20+e+b+quote)
        assert receipt_resource_tail(sig,tail,after=('birth_alt_state',))==Stock(7,20+e+quote)
        assert receipt_resource_tail(sig,tail,after=('birth_alt_state','optional_word'))==Stock(7,20+e)
        assert receipt_resource_tail(sig,tail,after=('birth_alt_state','optional_word','receipt_edit'))==tail
    samples=[(i*2+k,edit,birth,'0',0) for i,(edit,birth) in enumerate(
             (e,b) for e in (False,True) for b in (False,True)) for k in range(2)]
    old=receipt_formation_words(settlement,samples,birth_fee=3,birth_right=2)
    for word in old:
        assert receipt_resource_signature(word.steps)==receipt_resource_signature(
            generators[word.name+'|none'][0].steps)
    with pytest.raises(ValueError,match='invalid receipt resource word'):
        receipt_resource_tail([['receipt_edit',0,1,1,0],['birth_alt_state',0,3,3,2]],tail)


def test_bind_actual_receipt_resource_offer_not_modeled_future():
    from scripts.witness.lifecore_kernel.future_use import bind_receipt_resource_offers
    prefix=Step('observation',0,Phase(5,5),0,None)
    birth=Step('birth_alt_state',0,Phase(3,3),2,None)
    edit=Step('receipt_edit',0,Phase(1,1),0,None)
    future=Step('later_observed_work',0,Phase(9,9),0,None)
    offered={}
    word=Action('joint:apply:publish',(prefix,birth,edit,future))
    bound=bind_receipt_resource_offers(lambda m,d:(word,),offered)
    assert bound(ComputeMeter(20),{})==(word,)
    assert offered=={word.name:[['birth_alt_state',0,3,3,2],['receipt_edit',0,1,1,0]]}
    rival=Action(word.name,(prefix,edit))
    with pytest.raises(ValueError,match='ambiguous receipt resource offer'):
        bind_receipt_resource_offers(lambda m,d:(rival,),offered)(ComputeMeter(20),{})


def test_common_generation_space_composes_conditional_word_and_suffix():
    from scripts.witness.lifecore_kernel.future_use import compose_native_word,native_word_space
    # The same suffix must follow EACH observed branch, and the branch
    # choice must be evaluated with its needs, not chosen before the suffix.
    left=Action('contact',(cost(2),),F(3),(
        (F(1,2),(Action('cheap',(cost(1),)),Action('build',(cost(4,makes=1),),F(7)))),
        (F(1,2),(Action('other',(cost(2,makes=1),)),))))
    suffix=Action('producer',(cost(3,uses=1),),F(9))
    word=compose_native_word('whole',left,suffix)
    explicit=Action('whole',left.steps,left.utility,(
        (F(1,2),(Action('cheap',(cost(1),cost(3,uses=1)),F(9)),
                 Action('build',(cost(4,makes=1),cost(3,uses=1)),F(16)))),
        (F(1,2),(Action('other',(cost(2,makes=1),cost(3,uses=1)),F(9)),))))
    assert word==explicit
    for wallet in range(5,20):
        stock,tail=Stock(0,wallet),Stock(0,5)
        generated=tuple(native_word_space(((left,),(suffix,)),label=lambda _: 'whole',stock=stock,tail=tail))
        assert generated==(word,) # conditional feasibility remains a tree question
        assert native_menu_oracle(NativeCut(generated,stock,tail))==native_menu_oracle(
            NativeCut((explicit,),stock,tail))
        if wallet>=14:
            assert solve(generated,wallet=wallet,reserve=5)['values']=={'whole':F(15,2)}
        else:
            assert not native_menu_oracle(NativeCut(generated,stock,tail))


def test_common_generation_space_funded_product_matches_explicit_order():
    from itertools import product
    from scripts.witness.lifecore_kernel.future_use import native_word_space
    # Semantic labels preserve the old tie order; physical order permits
    # a later-listed producer to make a right for the first factor.
    use=(Action('hold'),Action('use',(cost(2,uses=1),),F(6)))
    make=(Action('keep'),Action('make',(cost(3,makes=1),)))
    extra=(Action('none'),Action('extra',(cost(4),),F(5)))
    tail=Stock(0,3)
    all_words=tuple(Action('|'.join((u.name,m.name,e.name)),m.steps+e.steps+u.steps,
                           u.utility+m.utility+e.utility)
                    for u,m,e in product(use,make,extra))
    for tools in (0,1):
        for wallet in range(3,17):
            stock=Stock(tools,wallet)
            actual=tuple(native_word_space((use,make,extra),label=lambda n:'|'.join(n),
                                            order=(1,2,0),stock=stock,tail=tail))
            expected=native_menu_oracle(NativeCut(all_words,stock,tail))
            assert [w.name for w in actual]==[w.name for w in all_words if w.name in expected]
            assert native_menu_oracle(NativeCut(actual,stock,tail))==expected
            assert solve_renewal_cut(NativeCut(actual,stock,tail),meter=ComputeMeter(1024))['values']==expected
    assert any(w.name=='use|make|none' for w in native_word_space(
        (use,make,extra),label=lambda n:'|'.join(n),order=(1,2,0),stock=Stock(0,8),tail=tail))


def test_common_generation_space_dependent_producer_room():
    """Independent enumeration: a birth may use the last population slot,
    but it does not remove other complete words from the generation space."""
    from itertools import product
    from scripts.witness.lifecore_kernel.future_use import (
        ReceiptSettlement, complete_receipt_generators, native_producer_quotes,
        native_producer_terms, native_word_space,
    )
    quotes=native_producer_quotes(policy_fee=8,relation_fee=16)
    assert list(quotes.items())==[('none',0),('policy',8),('relation',16),('policy:relation',24)]
    assert native_producer_quotes()=={'none':0}
    assert native_producer_quotes(relation_fee=16)=={'none':0,'relation':16}
    assert native_producer_quotes(policy_fee=8)=={'none':0,'policy':8}
    tail=Stock(0,20)
    for room in range(3):
        explicit=[]
        for edit,birth,optional in product((False,True),(False,True),quotes):
            if int(birth)+int('relation' in optional)>room:
                continue
            name=('apply' if edit else 'skip')+':'+('publish' if birth else 'release')+'|'+optional
            steps=(() if not birth else (Step('birth_alt_state',0,Phase(3,3),2,None),))
            if quotes[optional]:
                steps+=(Step('optional_word',0,Phase(quotes[optional],quotes[optional]),0,None),)
            if edit:
                steps+=(Step('receipt_edit',0,Phase(2,2),0,None),)
            explicit.append(Action(name,steps,F(-4*edit-3*birth)))
        for wallet in range(20,53):
            stock=Stock(0,wallet)
            actual=dict(complete_receipt_generators(ReceiptSettlement(2,4,True),quotes,
                birth_fee=3,birth_right=2,room=room,stock=stock,tail=tail))
            expected=native_menu_oracle(NativeCut(tuple(explicit),stock,tail))
            assert list(actual)==[word.name for word in explicit if word.name in expected]
            assert native_menu_oracle(NativeCut(tuple(w for w,_ in actual.values()),stock,tail))==expected
        # The active plan's existing population changes the very same
        # local producer factor; there is no second active slot rule.
        plans=(Action('keep_all'),Action('release_one'))
        room_after={'keep_all':room-1,'release_one':room}
        observed=[]
        def producer(prefix):
            observed.append(prefix[0].name)
            return native_producer_terms(quotes,room_after[prefix[0].name])
        stream=native_word_space((plans,producer),label=lambda names:'|'.join(names))
        assert not observed
        first=next(stream)
        assert first.name=='keep_all|none' and observed==['keep_all']
        names=[first.name]+[word.name for word in stream]
        assert observed==['keep_all','release_one']
        assert names==[p.name+'|'+q for p in plans for q in quotes
                       if 'relation' not in q or room_after[p.name]>=1]


def test_common_generation_closed_addresses_are_balanced_before_outcomes():
    from scripts.witness.lifecore_kernel.future_use import balanced_word_addresses
    groups={'hold':[(9,'x'),(8,'y'),(9,'x'),(7,'z')],
            'produce':[(6,'a'),(5,'b'),(4,'c')],
            'unknown':[(3,'u')]}
    names=tuple(groups)
    assert not balanced_word_addresses(groups,names,100,5)
    assert not balanced_word_addresses(groups,names,100,5,incumbent='unknown')
    assert not balanced_word_addresses(groups,names,19,5,incumbent='hold')
    selected=balanced_word_addresses(groups,names,20,5,incumbent='hold')
    assert selected=={'hold':[(9,'x'),(8,'y')],'produce':[(6,'a'),(5,'b')]}
    assert balanced_word_addresses(groups,('hold','produce'),30,5)=={
        'hold':[(9,'x'),(8,'y'),(7,'z')],'produce':[(6,'a'),(5,'b'),(4,'c')]}
    with pytest.raises(ValueError,match='one closed origin'):
        balanced_word_addresses({'hold':[(1,0),(2,0)],'produce':[(1,0),(3,0)]},
                                ('hold','produce'),100,5,incumbent='hold')
