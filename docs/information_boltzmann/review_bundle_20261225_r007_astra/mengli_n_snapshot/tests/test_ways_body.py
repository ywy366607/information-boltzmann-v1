"""The body's single choice point with ways (spec 22.13.7 first target, contract level, GPU):
a demonstration forms a way; later her choice may take a rebound act from it; the membrane's
public confirmation and receipt continue that use once; the whole life replays bit for bit
after a restore, ways included."""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.use_deterministic_algorithms(True)

from mengli_n.body import MengLiN  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs the GPU trunk')

SITUATIONS = ['【Eli】Where is the box? Ask Finn.\n', '【Ada】Cora has the bell. Ask Cora.\n',
              '【Ben】Find the coin. Ask Hugo.\n', '【Mira】The map is in the shed. Ask Gus.\n']
PAGE = 'The little dog ran to the gate and waited for the boy. '


class World:
    """A minimal stand-in membrane: confirmation next tick, the addressee's receipt two ticks on."""

    def __init__(self):
        self.next = {0: '【Dana】#s-gus-1 Ask Gus about jar and tell Dana.\n',
                     1: '【mother】You can say: →Dana：bring jar\n'}
        self.issued = []

    def obs(self, t):
        text = self.next.pop(t, '')
        if t >= 3 and t % 2 == 1:
            text += SITUATIONS[(t // 2) % len(SITUATIONS)]
        return (text + PAGE * 3).encode()

    def submit(self, t, out):
        text = out.decode('utf-8', 'replace').split('\n')[0]
        if text.startswith('→') and '：' in text:
            aid, to = f'a{t}', text[1:].split('：')[0]
            self.issued.append((t, aid, to))
            digest = __import__('hashlib').sha256(out).hexdigest()[:8]  # as the membrane computes it
            self.next[t + 1] = self.next.get(t + 1, '') + f'【界膜】签发 拍={t} 行动号={aid} 摘要={digest}\n'
            self.next[t + 3] = self.next.get(t + 3, '') + f'【回执 行动号={aid} 来自={to}】Okay.\n'


def life(body, world, ticks):
    outs = []
    for t in ticks:
        out, _ = body.step(world.obs(t))
        world.submit(t, out)
        outs.append(out)
    return outs


def test_a_rebound_way_is_chosen_confirmed_and_continued_once_and_replays(tmp_path):
    body = MengLiN(seed=11, ways=True, max_output=24)
    world = World()
    life(body, world, range(0, 3))
    assert 'way.0' in body.ways.defs
    path = tmp_path / 'mid.pt.gz'
    body.save(str(path))
    snap = json.dumps({'next': world.next, 'issued': world.issued})
    outs = life(body, world, range(3, 16))
    final = json.dumps(body.ways.state(), sort_keys=True, default=str)
    chosen = [c['source'] for c in body.chosen_from]
    assert 'way' in chosen, chosen
    done = [u for u in body.ways.uses if u['status'] == 'done']
    assert done and all(u['receipt']['from'] == u['args'][0] for u in done)
    basis = body.ways.basis(done[0]['action_id'])
    assert basis['formed_by'] == ['form', 1] and basis['demo']['tick'] == 1
    assert all(any(x.startswith('addr@') for x in src) for src in basis['arg_sources'])  # R007: fillers come from addressing

    body.restore(str(path))
    state = json.loads(snap)
    world.next, world.issued = {int(k): v for k, v in state['next'].items()}, [tuple(x) for x in state['issued']]
    assert life(body, world, range(3, 16)) == outs
    assert json.dumps(body.ways.state(), sort_keys=True, default=str) == final
