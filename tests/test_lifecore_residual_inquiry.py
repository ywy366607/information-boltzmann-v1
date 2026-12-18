"""Finite discovery invariants, never used as evidence of life performance."""
from itertools import combinations, product
import json

import pytest

from scripts.witness.lifecore_kernel.future_use import refine_read_program, read_label
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter, BudgetExhausted


def test_joint_conflicts_refine_exactly_the_disputed_fibre():
    meter = ComputeMeter(1000)
    initial = [(1,(0,0),-1),(2,(1,0),1)]
    program, _ = refine_read_program(initial, {}, meter)
    old = json.loads(json.dumps(program))
    more = initial+[(3,(0,1),1)]
    revised, conflicts = refine_read_program(more, old, meter)
    assert conflicts == [[3,1]]
    assert read_label(revised,(1,0),meter)==read_label(old,(1,0),meter)
    assert read_label(revised,(0,1),meter)!=read_label(revised,(0,0),meter)
    latest = more+[(4,(0,3),-1)]
    final, conflicts = refine_read_program(latest, revised, meter)
    assert conflicts == [[4,3]]
    assert len(final)>len(revised)>len(program)
    frozen, _ = refine_read_program(latest, revised, meter, freeze=True)
    assert frozen==revised and old==program


def test_exhaustive_separation_and_noninterference():
    xs = list(product(range(2),repeat=3))
    for signs in product((-1,1),repeat=len(xs)):
        m = ComputeMeter(5000)
        rows = [(i,x,signs[i]) for i,x in enumerate(xs)]
        first,_ = refine_read_program(rows[:4],{},m)
        last,_ = refine_read_program(rows,first,m)
        for (_,x,u),(_,y,v) in combinations(rows,2):
            if u!=v:
                assert read_label(last,x,m)!=read_label(last,y,m)
            assert read_label(last,x,m).startswith(read_label(first,x,m))


def test_no_invented_coordinate_or_duplicate_support():
    m = ComputeMeter(100)
    assert refine_read_program([(0,(0,),1),(1,(1,),0)],{},m)==({},[])
    program, bad = refine_read_program([(0,(0,),1),(1,(0,),-1)],{},m)
    assert bad and not program
    with pytest.raises(ValueError):
        refine_read_program([(1,(1,),1),(1,(0,),-1)],{},m)
    with pytest.raises(BudgetExhausted):
        refine_read_program([(0,(1,),1),(1,(0,),-1)],{},ComputeMeter(1))


def test_program_reopens_changes_a_real_edit_and_reads_its_later_consequence(tmp_path):
    # The pinned historical imports require a fresh process per extraction.
    import subprocess
    import sys
    subprocess.run([sys.executable, '-B', '-c',
                    "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['_native_cut'](pathlib.Path(sys.argv[2]))",
                    __file__, str(tmp_path)], check=True)


def _native_cut(tmp_path):
    from scripts.witness.lifecore_kernel.condition_use_study import arm, unpack, unified_body_type
    root, _ = unpack(tmp_path)
    runtime = unified_body_type(root, share_joint_words=True, native_renewal=True)
    import witness_use as W
    source = 'v2133_use_continuation/README.zh.md'
    with (W.HERE.parent/source).open('rb') as f:
        spans = [len(f.readline(24)) for _ in range(32)]
    schedule = dict(source=source, spans=spans, grant=1024)
    live, cut = [arm(runtime, tmp_path/m, schedule, m) for m in ('live', 'read_only')]
    # Observer cut buys and runs the same term, removing only adoption.
    assert live['signatures']['body:15'] == cut['signatures']['body:15']
    assert live['history'][:14] == cut['history'][:14]
    assert live['credit'][14]=='edit' and cut['credit'][14]=='postgate'
    terms = {r['ticket']: r for r in live['calls']}
    assert terms['body:15']['parent']==terms['body:14']['seq']
    assert terms['body:15']['action']=='apply'
    assert terms['body:16']['parent']==terms['body:15']['seq']
    assert any(reader=='body:21' and edit==15 for reader,edit,_ in live['observed'])
    later = terms['body:22']
    assert any(15 in pair for pair in later['conflicts'])
    assert len(later['program']) > len(terms['body:16']['program'])
    assert terms['body:24']['parent']==later['seq']
    assert live['loss'][0] < cut['loss'][0]

    # A real declined edit has a later, independent reader. The second
    # mask is bought before its suffix is known, and can refute byte one.
    import sqlite3
    import json
    from contextlib import closing
    a = arm(runtime,tmp_path/'audit',schedule,'audit')
    with closing(sqlite3.connect(tmp_path/'audit'/'body')) as db:
        proof = [json.loads(d) for d, in db.execute(
            "SELECT detail FROM lease WHERE kind='post-proof' ORDER BY seq")]
    audits = {d['origin']:d for d in proof if d.get('role')=='read_audit' and 'origin' in d}
    assert audits[10]['action']=='stop' and 'packet_gain' not in audits[10]
    assert audits[15]['ticket']=='body:21' and a['credit'][14]=='postgate'
    assert audits[15]['by_op']['paired_byte']==2*audits[15]['span']
    assert audits[15]['packet_gain']>audits[15]['first']>0
    assert audits[16]['first'] < 0 < audits[16]['packet_gain']
    assert audits[17]['audit_program'] and len(audits[17]['peers'])<2
    assert audits[17]['packet_gain']<0<audits[17]['first']
    tests = {d['audit_origin']:d for d in proof if 'challenge' in d}
    assert tests[15]['training']==[10,8,4,3,2]
    assert tests[15]['challenge']=='confirmed' and 'inherit' in tests[15]['offers']
    from fractions import Fraction
    assert Fraction(tests[16]['challenges']['17']) < 0 < Fraction(tests[16]['challenges']['16'])
    assert tests[16]['challenge']=='no_disagreement' and 'program' not in tests[16]

def _market(rows, prior, *, repeats=0, quota=500, cash=100, target=0):
    from fractions import Fraction
    from scripts.witness.lifecore_kernel.future_use import (
        NativeCut, ReceiptSettlement, read_successors, solve_renewal_cut)
    from scripts.witness.v_gob.requirements import Stock
    samples = [(i,(x,),Fraction(gain,256)) for i,(x,gain) in enumerate(rows)]
    meter, detail = ComputeMeter(quota), {}
    menu, plans = read_successors(samples, (target,), prior, False,
                                   ReceiptSettlement(0,1,True), meter, detail,
                                   repeats=repeats)
    result = solve_renewal_cut(NativeCut(menu, Stock(0,cash), Stock()), meter=meter)
    name = result['action']
    if name in plans:
        meter.spend(plans[name]['write'], 'condition_publish')
    assert meter.reserve_fallback == 0 and meter.spent <= quota
    return name, detail, plans


def test_same_parent_can_survive_refine_or_be_replaced():
    prior = {'':[0,0]}
    stable = [(0,10),(0,10),(1,-1),(1,-1)]
    assert _market(stable,prior)[0]=='inherit'
    assert _market(stable,prior,cash=0)[0]=='direct'
    mixed = [(0,10),(0,10),(2,-1),(2,-1)]
    name, _, plans = _market(mixed+[(1,-1)]*2,prior)
    assert name=='revise' and plans[name]['program']['0']==[0,1]
    name, _, plans = _market(mixed+[(1,10)]*2,prior,repeats=1)
    assert name=='regenerate' and plans[name]['program']=={'':[0,1]}
    assert prior=={'':[0,0]}


def test_use_can_pay_for_formation_even_when_current_edit_stays_put():
    rows = [(0,20),(0,20),(1,-1),(1,-1)]
    assert _market(rows,{},target=1)[0]=='direct'
    name, _, plans = _market(rows,{},target=1,repeats=1)
    assert name=='regenerate' and plans[name]['action']=='skip'
    assert _market([(0,1),(0,1),(1,-1)],{},repeats=0)[1]['dominated']==['regenerate']


def test_partial_search_retains_paid_inheritance_and_never_publishes_a_fragment():
    name, detail, plans = _market([(0,10),(0,10),(1,-1),(1,-1)],{'':[0,0]},quota=20)
    assert name=='inherit' and 'regenerate' in detail['unpriced']
    assert list(plans)==['inherit'] and plans[name]['write']==0


def test_inquiry_uses_one_joint_option_and_refines_its_own_error():
    from fractions import Fraction as F
    from scripts.witness.lifecore_kernel.future_use import inquiry_successors

    def offer(values, prior=None, price=2):
        detail = dict(option='4')
        meter = ComputeMeter(512)
        menu = inquiry_successors(values, (0,1), prior or {}, meter, detail, price=F(price))
        assert meter.reserve_fallback == 0
        return max(menu, key=lambda x: x.utility).name, detail

    assert offer([(1,(0,1),10),(2,(0,1),10)])[0]=='recover'
    assert offer([(1,(0,1),-10),(2,(0,1),-10)])[0]=='stop'
    mixed = [(1,(0,1),10),(2,(0,1),-10)]
    assert offer(mixed)[0]=='inspect'
    assert offer(mixed,price=6)[0]=='stop'
    name, detail = offer([(1,(0,1),10),(2,(0,0),10)])
    assert name=='inspect' and detail['peers']==[1]
    prior=detail['audit_program']
    assert prior=={'':[1,0]}
    name, detail = offer([(1,(0,1),10),(2,(0,0),10),(3,(2,1),-10)],prior)
    assert detail['audit_program']=={'':[1,0],'1':[0,1]} and len(prior)==1
    with pytest.raises(ValueError):
        offer(mixed+mixed)


def test_compilation_labels_agree_with_cold_traversal():
    for signs in product((-1,1),repeat=6):
        samples=[(i,(i%4,i//4),u) for i,u in enumerate(signs)]
        labels={}
        program,_=refine_read_program(samples,{'':[0,0]},ComputeMeter(1000),labels=labels)
        assert labels=={i:read_label(program,x,ComputeMeter(100)) for i,x,_ in samples}
