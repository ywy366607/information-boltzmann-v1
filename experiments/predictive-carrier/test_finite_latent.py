from fractions import Fraction as Q
from itertools import product
import pytest
from finite_latent import close_tests, cross_chart, mv


def test_probabilistic_closure_and_a_real_edit_new_observability():
    # States 0/1 have identical observations until a particular revision
    # command; state 3 is a duplicate of state 2 even after this command.
    obs = ((1,1,1,1), (0,0,1,1))
    query = ((0,0,0,0),(0,0,0,0),(Q(1,4),Q(1,4),1,1),(0,0,0,0))
    edit = ((1,0,0,0),(0,0,0,0),(0,1,1,1),(0,0,0,0))
    p0,_,_=close_tests(obs,{'query':query})
    p,r,t=close_tests(obs,{'query':query,'edit':edit})
    assert len(p0)==2 and len(p)==3
    with pytest.raises(ValueError,match='cannot descend'):
        cross_chart(p0,edit,p)
    mig=cross_chart(p,edit,p0)
    assert len(mig)==2
    for seq in product(('query','edit'),repeat=5):
        x=(Q(1,4),Q(1,4),Q(1,3),Q(1,6))
        z=mv(p,x)
        for a in seq:
            x=mv(query if a=='query' else edit,x)
            z=mv(t[a],z)
        assert mv(r,z)==mv(obs,x)
