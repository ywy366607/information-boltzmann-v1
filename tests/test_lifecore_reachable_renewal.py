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
