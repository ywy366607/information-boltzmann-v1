"""The frozen C_k analysis (v2) on synthetic lives with known answers."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probes import ck_analyze as ck  # noqa: E402

FAM_COST = {f: 40 + 13 * f for f in range(8)}           # families differ in difficulty
NOVEL = [0, 0, 2, 0, 3, 0, 2, 1]


def order(seed):
    return [(seed + j) % 8 for j in range(8)]            # Latin-square rows


def life(seed, world, rate, cap=1e9, noise=0.05, bump=None):
    costs = []
    for k, fam in enumerate(order(seed), start=1):
        t = FAM_COST[fam] * math.exp(rate * k) * math.exp(noise * (((seed * 7 + k * 3) % 5) - 2) / 2)
        if bump and k - 1 in bump:
            t *= bump[k - 1]
        mode = 'fixed' if (world == 'cut' and k - 1 == ck.CUT_SEG) else 'measured'
        costs.append({'family': fam, 'mode': mode, 'ticks': min(t, cap), 'secs': 2.7 * min(t, cap), 'asks': k % 2,
                      'censored': t >= cap})
    return {'seed': seed, 'world': world, 'costs': costs, 'novel': NOVEL, 'cap': cap}


@pytest.fixture(autouse=True)
def fewer_sims(monkeypatch):
    monkeypatch.setattr(ck, 'SIMS', 300)


def test_family_effect_removed_and_slope_recovered():
    lives = {s: life(s, 'shared', -0.1, noise=0.0) for s in range(1, 6)}
    r = ck.residuals(lives)
    assert all(abs(ck.slope(r[s]) + 0.1) < 0.03 for s in lives)


def test_pass_negative_not_detected_extend_unresolved():
    sh = {s: life(s, 'shared', -0.15) for s in range(1, 6)}
    pr = {s: life(s, 'private', 0.0) for s in range(1, 6)}
    assert ck.slope_verdict(sh, pr)['verdict'] == 'pass'
    v = ck.slope_verdict(pr, sh)            # shared is the costlier: no effect, and power is high at -0.08
    assert v['verdict'] == 'negative' and v['power_at'][ck.POWER_AT] >= 0.8
    noisy = {s: life(s, 'private', 0.0, noise=3.0) for s in range(1, 6)}
    assert ck.slope_verdict(noisy, pr)['verdict'] in ('not_detected', 'extend')
    capped = {s: life(s, 'private', 0.0, cap=50) for s in range(1, 6)}
    assert ck.slope_verdict(sh, capped)['verdict'] == 'unresolved'
    floor = {s: life(s, 'private', -2.0) for s in range(1, 6)}
    for l in floor.values():
        for c in l['costs']:
            c['ticks'] = 5
    assert ck.slope_verdict(sh, floor)['verdict'] == 'unresolved'
    assert ck.sign_flip_p([-1] * 5) == 1 / 32
    for l in list(sh.values()) + list(pr.values()):   # nobody asked anything: no verdict from that column
        for c in l['costs']:
            c['asks'] = 0
    assert ck.slope_verdict(sh, pr, 'asks')['verdict'] == 'no_data'


def test_cut_effect_on_novel_components():
    sh = {s: life(s, 'shared', -0.15) for s in range(1, 6)}
    bump = {k: (1.4 if NOVEL[k] >= 1 else 1.0) for k in range(8)}
    cut = {s: life(s, 'cut', -0.15, bump=bump) for s in range(1, 6)}
    v = ck.cut_verdict(sh, cut)
    assert v['verdict'] == 'pass' and abs(v['mean'] - math.log(1.4)) < 0.05
    flat = {s: life(s, 'cut', -0.15) for s in range(1, 6)}
    assert ck.cut_verdict(sh, flat)['verdict'] == 'not_detected'
    even = {s: dict(sh[s], novel=[1] * 8) for s in sh}
    assert ck.cut_verdict(even, cut)['verdict'] == 'unresolved_split'
    assert 'unresolved' in ck.engineering_verdict({'verdict': 'pass'}, ck.cut_verdict(even, cut))
    assert 'verified' in ck.engineering_verdict({'verdict': 'pass'}, v)
    assert 'Not tested by this design' in ck.engineering_verdict({'verdict': 'pass'}, ck.cut_verdict(sh, flat))


def test_ck_life_driver_end_to_end_on_a_g23_world(tmp_path, monkeypatch):
    """The driver on a stand-in body and the G23 w1/w2 worlds: shared and private lives, a cut
    life from the shared one, retention rows, and life.json files the analysis can read."""
    import json
    import pytest
    if not Path('E:/mengli-runs/a2_world_gemini/src/worlds').exists():
        pytest.skip('needs the Gemini world tree')
    from probes import ck_life
    from mengli_n import family_life as fl
    monkeypatch.setattr(ck_life, 'RUNS', tmp_path)
    monkeypatch.setattr(fl, 'greedy_answer', lambda body, prompt, limit=12: b'')

    class Quiet:
        ways, internal_act = None, b''

        def step(self, obs):
            return b'', {}

        def save(self, path):
            Path(path).write_text('{}')

        def restore(self, path):
            pass
    fam = ['clock', 'weekday', 'pitch']
    plan = {'book': 1400, 'tick_bytes': 1600, 'probe_every': 10, 'threshold': 0.9, 'cap': 20, 'body': {},
            'sources': {'shared': {'module': 'w1_cyclic', 'seed': 1}, 'private': {'module': 'w2_kinship', 'seed': 1}},
            'lives': {'s1_shared': {'seed': 1, 'world': 'shared', 'families': fam, 'moduli': [24, 7, 12],
                                    'novel': [0, 1, 0]},
                      's1_cut': {'seed': 1, 'world': 'cut', 'parent': 's1_shared', 'families': fam,
                                 'substitute': 'parent', 'moduli': [24, 7, 12], 'novel': [0, 1, 0]}}}
    a = ck_life.run(plan, 's1_shared', Quiet())
    c = ck_life.run(plan, 's1_cut', Quiet())
    assert [x['ticks'] for x in a['costs']] == [20, 20, 20] and len(a['retention']) == 3
    assert all(x['censored'] and x['lived'] == 20 for x in a['costs'])
    assert [(x['family'], x['mode']) for x in c['costs']][1] == ('parent', 'fixed') and len(c['retention']) == 2
    assert json.loads((tmp_path / 's1_cut' / 'life.json').read_text())['world'] == 'cut'
