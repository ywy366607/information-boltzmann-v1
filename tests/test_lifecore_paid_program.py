"""Semantic tests only. Paid tests use the verified V21.33 file interface."""
from pathlib import Path
import operator
import sys

import numpy as np
import pytest

from scripts.witness.lifecore_kernel.assembly_audit import unpack
from scripts.witness.lifecore_kernel.continuation import first_common, compare
from scripts.witness.lifecore_kernel.paid_program import body_type, common_prefix, contract


def combine(a, b, op):
    return {'&':operator.and_, '|':operator.or_, '-':lambda x,y:x & ~y}[op](a,b)


def test_ties_are_not_individually_decidable():
    # The earlier two alternatives win separate local tie breaks but the
    # last one is the ONLY common maximizer. No privileged history is visible.
    offers = {'left': {1:1, 0:2}, 'right': {0:1, 1:2}, 'both': {1:3}}
    chosen = compare(3, combine, offers)
    assert chosen.program == 'both' and chosen.rejected == (('left',2),('right',1))
    del offers['both']
    assert not compare(3, combine, offers).accepted
    wait = compare(3, combine, {None:{0:3}, 'issue':{0:3}})
    assert wait.accepted and wait.program is None
    with pytest.raises(ValueError, match='empty'):
        first_common(0, combine, [])
    with pytest.raises(ValueError, match='incomplete'):
        compare(3, combine, {'left': {0:2}})
    with pytest.raises(ValueError, match='conflicting'):
        compare(3, combine, {'left': {0:3,1:1}})


def test_version_is_not_a_prefix_and_edit_is_not_factual():
    rows = [{'settled':v} for v in [1,3,2,4]]
    programs = {0:(('a','b','c','d'),None), 1:(('a','b','c','D'),None)}
    paths = {(0,):0, (1,):1}
    choices = [('past',2),('wrong',4),('old',1),('cold',0)]
    v = common_prefix(rows,programs,paths,choices)
    assert v.program == ('old',1)
    assert [r[0] for r in v.rejected] == [('wrong',4),('past',2)]
    assert common_prefix(rows,programs,paths,choices+[('best',3)]).program == ('best',3)
    trimmed = {i:(p[0][3:],None) for i,p in programs.items()}
    assert common_prefix(rows,trimmed,paths,choices,3) == v


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    root,_ = unpack(tmp_path_factory.mktemp('pinned'))
    before = list(sys.path)
    archive_root = (Path(__file__).resolve().parents[1] / 'lean' / '纯粹数学模型').resolve()
    stashed = {}
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, '__file__', None)
        if file and Path(file).resolve().is_relative_to(archive_root):
            stashed[name] = sys.modules.pop(name)
    try:
        yield root, *body_type(root)
    finally:
        sys.path[:] = before
        for name, mod in list(sys.modules.items()):
            file = getattr(mod,'__file__',None)
            if file and Path(file).resolve().is_relative_to(root.resolve()):
                del sys.modules[name]
        sys.modules.update(stashed)


def test_program_composes_on_nonzero_primal_and_tangent(runtime):
    root, _, U, A = runtime
    text = (root/'research/v219_closure/FINAL_CONTRACT.zh.md').read_bytes()
    rows = [dict(ticket=f'body:{i}',request=dict(source='contract',version=i,prev=text[i*8-1]),
                 reply=dict(data=text[i*8:i*8+8].hex())) for i in (1,2,3)]
    theta = [np.array([0.1*i,-0.25*i]) for i in range(3)]
    state = np.ones(U.SHAPE)
    alpha = np.full(U.JSHAPE,0.25)
    expected = contract(A,'dense',rows,theta,state,alpha)
    s,j = contract(A,'factored',rows[:1],theta[:1],state,alpha)
    got = contract(A,'factored',rows[1:],theta[1:],s,j)
    for x,y in zip(expected,got):
        np.testing.assert_allclose(x,y,atol=3e-11,rtol=0)


def test_commit_rollback_reopen_and_corrupt_checkpoint(runtime,tmp_path):
    root, Body, U, A = runtime
    class Fault(Body):
        def postuse_credit(self,*args):
            super().postuse_credit(*args)
            raise RuntimeError('injected')

    bp = tmp_path/'body'
    b,p = Body(bp),U.P.Port(tmp_path/'port')
    b.init('reuse')
    p.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
    try:
        for _ in range(6):
            t = b.issue('contract',8)
            b.dispatch(p,t)
            assert b.commit(p,t)
        assert b.submit('read','contract')=='pending'
        assert b.fulfill('read')[0]=='done'
        assert b.archive_row(6) is not None and b.archive_row(6+U.LEASE+1) is None
        t = b.issue('contract',8)
        b.dispatch(p,t)
        b.c.close()
        b = Fault(bp)
        before = list(b.c.iterdump())
        with pytest.raises(RuntimeError, match='injected'):
            b.commit(p,t)
        assert not b.c.in_transaction and list(b.c.iterdump()) == before
        b.c.close()
        b = Body(bp)
        assert b.commit(p,t) and not b.commit(p,t)
        assert b.submit('second','contract')=='pending'
        req = b.c.execute("SELECT * FROM obligation WHERE id='second'").fetchone()
        assert b.plan_use(req)[1] == 6
        b.c.execute("UPDATE archive SET S=zeroblob(length(S))")
        assert b.plan_use(req)[1] == 0
        assert b.fulfill('second')[0]=='done'
        assert b.archive_row(7) is not None
    finally:
        b.c.close()
        p.c.close()


def test_short_by_one_is_unpaid(runtime,tmp_path):
    root, Body, U, _ = runtime
    b,p = Body(tmp_path/'body'),U.P.Port(tmp_path/'port')
    b.init('reuse')
    p.register('contract',root/'research/v219_closure/FINAL_CONTRACT.zh.md')
    try:
        t = b.issue('contract',8)
        b.dispatch(p,t)
        b.commit(p,t)
        assert b.submit('read','contract')=='pending'
        req = b.c.execute("SELECT * FROM obligation WHERE id='read'").fetchone()
        required = 2*b.plan_use(req)[0]+U.READOUT
        b.c.execute('BEGIN IMMEDIATE')
        b.charge('test',b.state()[0]['wallet']-U.SAFE-required+1,{})
        b.c.commit()
        before = list(b.c.iterdump())
        assert b.fulfill('read') == ('budget',None) and list(b.c.iterdump()) == before
        b.grant(1)
        assert b.fulfill('read')[0]=='done'
        assert b.state()[0]['wallet']==U.SAFE
    finally:
        b.c.close()
        p.c.close()

