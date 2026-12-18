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
    runtime = unified_body_type(root, share_joint_words=True, native_renewal=True,
                                endogenous_reads=True)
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
