"""Exact certified-word executor, including non-merge and budget regressions."""
from itertools import product
import pytest
from scripts.witness.lifecore_kernel.paid_program import shared_word_replay
from scripts.witness.lifecore_kernel.strict_budget_partition import ComputeMeter, BudgetExhausted


def check(words, quota):
    calls=[]
    def advance(state,mask,i,meter):
        meter.spend(5,'advance')
        calls.append((mask,i))
        a,b=words[mask][i]
        return state*a+b
    m=ComputeMeter(quota)
    out=shared_word_replay(words,1,advance,m)
    independent={}
    for k,word in words.items():
        x=1
        for a,b in word:x=x*a+b
        independent[k]=x
    assert out==independent
    return m,calls


def test_prefix_and_divergent_suffix():
    a=(2,1); b=(3,2); c=(4,3); d=(5,4)
    words={0:(a,b,d),1:(a,c,d),2:(a,b,d)}
    m,calls=check(words,100)
    assert len(calls)==5
    assert m.by_op['fork_word_compare']==5
    m,calls=check({0:(a,d),1:(b,d),2:(c,d)},100)
    assert len(calls)==6


def test_exhaustive_three_words():
    atoms=((2,1),(3,2)); words=list(product(atoms,repeat=3))
    for group in product(words,repeat=3):
        m,_=check(dict(enumerate(group)),3*3*5+3*3)
        assert m.spent<=54


def test_budget_and_invalid_length():
    words={0:((2,1),),1:((3,2),),2:((4,3),)}
    m=ComputeMeter(0);calls=[]
    def advance(x,k,i,m):m.spend(1,'advance');calls.append(i);return x
    with pytest.raises(BudgetExhausted):
        shared_word_replay(words,1,advance,m)
    assert m.spent==0 and calls==[]
    with pytest.raises(ValueError):
        shared_word_replay({0:(),1:((2,1),)},1,advance,ComputeMeter(100))


def test_certified_quotient_replay_reuses_proof_without_extra_word_search():
    from scripts.witness.lifecore_kernel.paid_program import certified_quotient_replay
    # The common prefix is known from the inert proof; two of the three
    # suffix words have the same exact program ID.
    words={0:((2,1),(3,2),(4,3)),1:((2,1),(5,4),(4,3)),2:((2,1),(3,2),(4,3))}
    ids={0:10,1:20,2:10}
    calls=[]
    def advance(x,k,i,m):
        m.spend(5,'advance')
        calls.append((k,i))
        a,b=words[k][i]
        return x*a+b
    meter=ComputeMeter(28)
    out=certified_quotient_replay(ids,3,1,1,advance,meter)
    expected={}
    for k,word in words.items():
        x=1
        for a,b in word:x=x*a+b
        expected[k]=x
    assert out==expected and meter.spent==28 and len(calls)==5
    assert meter.by_op=={'fork_word_bind':3,'advance':25}
    assert meter.spent < 3*3*5
    calls.clear()
    with pytest.raises(BudgetExhausted):
        certified_quotient_replay(ids,3,1,1,advance,ComputeMeter(2))
    assert calls==[]
    with pytest.raises(BudgetExhausted):
        certified_quotient_replay(ids,3,1,1,advance,ComputeMeter(27))
    # No false merge of different programs with a shared last packet.
    assert out[0]!=out[1] and out[0]==out[2]


def test_paid_intermediate_splits_cover_reordered_exposures_and_reconvergence():
    from scripts.witness.lifecore_kernel.paid_program import (
        prefix_surplus, certified_quotient_replay)
    masks = ((1,0),(0,1),(1,1))
    ids = dict(zip(masks,range(3)))
    hits = 0
    for issued in product(range(3), repeat=4):
        for work in ((1,1,1,1),(9,1,3,5),(17,17,17,17)):
            saving = prefix_surplus(work[0], issued[0], masks, (1,2))
            if not saving:
                continue
            hits += 1
            for collapse in (False,True):
                words = {m: tuple((0 if collapse and i==1 else
                                    2*m[0]*(v>=1)+m[1]*(v>=2))
                                   for i,v in enumerate(issued)) for m in masks}
                meter = ComputeMeter(3+5+3*sum(work)-saving)

                def advance(state, mask, j, meter):
                    meter.spend(work[j-1] if j else 5,'packet')
                    return state+((words[mask][j-1] if j else -1),)

                out = certified_quotient_replay(ids,5,1,(),advance,meter,
                                                suffix_words=words)
                assert out == {m: (-1,)+words[m] for m in masks}
                assert meter.spent <= meter.quota
    assert hits > 0
