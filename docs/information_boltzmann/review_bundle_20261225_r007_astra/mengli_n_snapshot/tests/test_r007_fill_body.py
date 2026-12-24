"""R007 fill.v1 in the body (GPU trunk): ways keyed in the index, addressed acts in the pool,
issue = replay, the settlement gradient reaches the relation and the trunk through the
situation (I1a), save/restore with the index, per-stage timing (I5)."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mengli_n.body import MengLiN  # noqa: E402
from test_ways_body import World, life  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs the GPU trunk')


def _first_fill(body):
    return next((t for t, e in sorted(body.changes.items()) if e.get('fill') is not None), None)


def test_fill_keys_ways_offers_addressed_acts_and_replays(tmp_path):
    # parameters held still (lr 0), so issue and replay must agree exactly; with learning on the
    # replay is today's probability and differs by design (the ratio is clipped at settlement)
    body = MengLiN(seed=11, ways=True, credit=True, max_output=24, lr=0.0)
    for g in body.index.opt.param_groups:
        g['lr'] = 0.0
    world = World()
    life(body, world, range(0, 3))
    way = body.index.store.get('way.0@1')
    assert way is not None and way['kind'] == 'way'
    params = body.ways.defs['way.0'][0]['origin']['params']
    assert len(way['slot_keys']) == (0 if params == ['go'] else len(params))
    life(body, world, range(3, 24))
    t = _first_fill(body)
    assert t is not None, [c['source'] for c in body.chosen_from]
    entry = body.changes[t]
    # issue = replay over the pinned shortlist, from the state before that tick (must 3, I1a)
    with torch.no_grad():
        again = float(body._fill_replay_logp(entry))
    assert abs(again - entry['logp']) < 1e-4 * max(1., abs(entry['logp'])), (again, entry['logp'])
    # the settlement gradient reaches the relation and the trunk through the situation key (I1a)
    body.opt.zero_grad(set_to_none=True); body.index.opt.zero_grad(set_to_none=True)
    body._fill_replay_logp(entry).backward()
    assert body.index.relation.U.grad is not None and body.index.relation.U.grad.abs().sum() > 0
    enc = body.body.base.layers[0]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters()), 'no trunk gradient'
    # every chosen act carries its marginal seconds; λ follows her `choose` definition (I2)
    assert all('cost_s' in e and e['cost_s'] >= 0 for e in body.changes.values())
    assert body.ways.head('choose') == 1 and body._choose_constants() == (0.0, 0.0)
    # the stages of a tick sum to its wall clock up to the meter's own overhead (I5)
    tm = body.last_timing
    assert {'observe', 'settle', 'learn', 'choose', 'total'} <= set(tm)
    staged = sum(v for k, v in tm.items() if k not in ('total', 'other') and '.' not in k)
    assert staged <= tm['total'] and tm['other'] < 0.05 * tm['total'] + 0.01


def test_cost_share_prices_chosen_acts_at_settlement():
    body = MengLiN(seed=11, ways=True, credit=True, max_output=24, explore=0.1, cost_share=0.1)
    world = World()
    life(body, world, range(0, 20))
    assert body._choose_constants() == (0.1, 0.1) and body._act_cost[1] > 0
    lam = body._lambda(0.1)
    assert lam > 0 and abs(lam * body._act_cost[0] / body._act_cost[1] - 0.1) < 1e-9


@pytest.mark.parametrize('notes', [False, True])
def test_save_restore_with_index_continues_bit_for_bit(tmp_path, notes):
    body = MengLiN(seed=11, ways=True, credit=True, max_output=24, notes=notes)
    world = World()
    life(body, world, range(0, 12))
    path = tmp_path / 'mid.pt.gz'
    body.save(str(path))
    digest = body.state_digest()
    snap = json.dumps({'next': world.next, 'issued': world.issued})
    outs = life(body, world, range(12, 17))
    other = MengLiN(seed=11, ways=True, credit=True, max_output=24, notes=notes)
    other.restore(str(path))
    assert other.state_digest() == digest
    state = json.loads(snap)
    world.next, world.issued = {int(k): v for k, v in state['next'].items()}, [tuple(x) for x in state['issued']]
    assert life(other, world, range(12, 17)) == outs
