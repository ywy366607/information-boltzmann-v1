"""Family life runner (CPU, stand-in bodies): material by address stays aligned between arms that
behave differently; questions to the world are answered by the family rule and logged; mastery
segments end at the threshold or are censored at the cap; fixed segments last exactly their
ticks; checkpoint at a segment start, fork and resume continue the same life."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SRC = Path('E:/mengli-runs/a2_world_gemini/src')
pytestmark = pytest.mark.skipif(not (SRC / 'domains').exists() or not (SRC / 'worlds').exists(),
                                reason='needs the Gemini world tree')


class Asker:
    """Asks the world one question every third tick; otherwise silent."""
    ways = None
    internal_act = b''

    def __init__(self, question=None):
        self.question, self.tick, self.seen = question, 0, []

    def step(self, obs):
        self.seen.append(bytes(obs))
        self.tick += 1
        if self.question and self.tick % 3 == 0:
            return f'→世界：{self.question(self.tick)}\n'.encode('utf-8'), {}
        return b'', {}

    def save(self, path):
        Path(path).write_text(json.dumps({'tick': self.tick}))

    def restore(self, path):
        self.tick = json.loads(Path(path).read_text())['tick']


@pytest.fixture
def answers(monkeypatch):
    """Decoding stand-in: the answer is whatever ``answers.reply`` says (default: nothing)."""
    from mengli_n import family_life

    class A:
        reply = b''
    monkeypatch.setattr(family_life, 'greedy_answer', lambda body, prompt, limit=12: A.reply)
    return A


def sem(d):
    from scripts.exam.ledger import Ledger
    timing = ('secs', 'wall_s')  # wall-clock fields are measurements, not life
    return [(r.kind, r.tick, json.dumps({k: v for k, v in r.det.items() if k not in timing}, sort_keys=True))
            for r in Ledger(d / 'ledger', read_only=True).records]


def test_g21_material_aligned_and_questions_answered(tmp_path, answers):
    from mengli_n import family_life as fl
    src = fl.DomainsSource(7)
    sched = fl.segments(['add'], 'fixed', 40)
    a, b = Asker(lambda t: f'{t % 9} + 3'), Asker()
    ra = fl.live(a, tmp_path / 'a', src, sched, ticks=40, book=1580, log_every=0)
    fl.live(b, tmp_path / 'b', src, sched, ticks=40, book=1580, log_every=0)
    assert ra['asked']['main/add'] > 0 and ra['costs'][0]['asks'] == 13
    assert any('回执'.encode('utf-8') in o for o in a.seen)
    from scripts.exam.ledger import Ledger
    used = {r.tick: r.det['book_bytes'] for r in Ledger(tmp_path / 'a' / 'ledger', read_only=True).records
            if r.kind == 'obs'}
    shortened = 0
    for t, (oa, ob) in enumerate(zip(a.seen, b.seen)):  # same address at the same tick in both arms
        page = src.material('add', t * 1580, 1580)
        assert ob == page and oa.endswith(page[:used[t]]) and used[t] > 0
        shortened += used[t] < len(page)
    assert shortened > 0
    c = ra['costs'][0]
    assert (c['mode'], c['ticks'], c['bytes'], c['censored']) == ('fixed', 40, 40 * 1580, False)


def test_worldspec_mastery_censoring_and_advance(tmp_path, answers):
    from mengli_n import family_life as fl
    src = fl.WorldSpecSource('w1_cyclic', 1)
    sched = fl.segments(['clock', 'weekday'], 'mastery', 20)
    r = fl.live(Asker(), tmp_path / 'never', src, sched, ticks=100, probe_every=10, log_every=0)
    assert [c['censored'] for c in r['costs']] == [True, True] and r['next_tick'] == 40
    assert [p['seg_tick'] for p in r['probes']] == [5, 10, 15, 20] * 2 and r['probes'][0]['n'] > 0  # early probes
    # a body that answers every probe right passes at 5 and 10: mastered at 10, costed at the first pass
    right = {}
    orig = src.grade
    src.grade = lambda fam, item, ans: True
    try:
        r = fl.live(Asker(), tmp_path / 'always', src, sched, ticks=100, probe_every=10, log_every=0)
    finally:
        src.grade = orig
    assert [(c['ticks'], c['lived'], c['censored'], c['start']) for c in r['costs']] == [(5, 10, False, 0),
                                                                                      (5, 10, False, 10)]
    assert r['next_tick'] == 20 and not right


def test_worldspec_ask_answered_and_probe_excluded(tmp_path, answers):
    from mengli_n import family_life as fl
    src = fl.WorldSpecSource('w1_cyclic', 1)
    item, prompt = src.probes('clock')[0]
    import importlib
    question = importlib.import_module('worlds.core').strip_qa_wrapper(prompt.decode('utf-8'))
    assert question
    asker = Asker(lambda t: question)
    r = fl.live(asker, tmp_path / 'a', src, fl.segments(['clock'], 'mastery', 20), ticks=20, probe_every=10,
                log_every=0)
    assert r['costs'][0]['asks'] == 6 and r['probes'][0]['excluded'] >= 1
    assert any(b'A: ' in o for o in asker.seen)  # the world's rule answered her


def test_cut_point_fork_and_resume_continue_the_same_life(tmp_path, answers):
    from mengli_n import family_life as fl
    src = fl.WorldSpecSource('w1_cyclic', 1)
    sched = fl.segments(['clock', 'weekday', 'pitch'], 'mastery', 20)
    straight = tmp_path / 'straight'
    fl.live(Asker(lambda t: 'clock 3 + 4'), straight, src, sched, ticks=200, probe_every=10, log_every=0)
    parent = tmp_path / 'parent'
    r = fl.live(Asker(lambda t: 'clock 3 + 4'), parent, src, sched, ticks=200, probe_every=10,
                checkpoint_at_segments=(1,), stop_after_segment=0, log_every=0)
    assert r['next_tick'] == 20 and (parent / 'checkpoints' / 'seg1' / 'meta.json').exists()
    child = tmp_path / 'child'
    fl.fork(parent, parent / 'checkpoints' / 'seg1', child)
    r2 = fl.live(Asker(lambda t: 'clock 3 + 4'), child, src, sched, ticks=200, probe_every=10,
                 resume_from=parent / 'checkpoints' / 'seg1', log_every=0)
    assert sem(child) == sem(straight) and len(r2['costs']) == 3
    # the cut arm: same prefix, the second segment replaced by another family for matched ticks
    cut = tmp_path / 'cut'
    fl.fork(parent, parent / 'checkpoints' / 'seg1', cut)
    sched_cut = [sched[0], {'family': 'compass', 'mode': 'fixed', 'ticks': 20}, sched[2]]
    rc = fl.live(Asker(lambda t: 'clock 3 + 4'), cut, src, sched_cut, ticks=200, probe_every=10,
                 resume_from=parent / 'checkpoints' / 'seg1', log_every=0)
    assert [(c['family'], c['mode'], c['ticks']) for c in rc['costs'][1:2]] == [('compass', 'fixed', 20)]
    assert sem(cut)[:len(sem(parent))] == sem(parent)  # the shared prefix is the parent's, byte for byte
    # the lived past cannot be rewritten
    bad = tmp_path / 'bad'
    fl.fork(parent, parent / 'checkpoints' / 'seg1', bad)
    with pytest.raises(RuntimeError):
        fl.live(Asker(), bad, src, [{'family': 'month', 'mode': 'mastery', 'ticks': 20}] + sched[1:], ticks=10,
                probe_every=10, resume_from=parent / 'checkpoints' / 'seg1')


def test_cut_from_another_world_and_retention(tmp_path, answers):
    """A cut arm may take its substitute family from another world (the private world in the C_k
    experiment); which world a lived segment came from cannot be rewritten afterwards; the
    retention readout probes every mastery segment lived, on copies."""
    from mengli_n import family_life as fl
    main, other = fl.WorldSpecSource('w1_cyclic', 1), fl.WorldSpecSource('w2_kinship', 1)
    fam2 = other.world.families[0]
    sched = fl.segments(['clock', 'weekday', 'pitch'], 'mastery', 20)
    parent = tmp_path / 'parent'
    fl.live(Asker(), parent, main, sched, ticks=200, probe_every=10, checkpoint_at_segments=(1,),
            stop_after_segment=0, log_every=0)
    cut = tmp_path / 'cut'
    fl.fork(parent, parent / 'checkpoints' / 'seg1', cut)
    sched_cut = [sched[0], {'family': fam2, 'mode': 'fixed', 'ticks': 20, 'source': 'alt'}, sched[2]]
    seen = Asker()
    r = fl.live(seen, cut, {'main': main, 'alt': other}, sched_cut, ticks=200, probe_every=10,
                resume_from=parent / 'checkpoints' / 'seg1', checkpoint_every=50, log_every=0)
    assert [c['family'] for c in r['costs']] == ['clock', fam2, 'pitch'] and r['next_tick'] == 60
    assert other.material(fam2, 0, 1400)[:200] in seen.seen[0]  # page 0 of the substitute family
    st = json.loads((cut / 'checkpoints' / 't50' / 'world.json').read_text(encoding='utf-8'))
    assert st['schedule'][1]['source_tag'] == other.tag
    bad = tmp_path / 'bad'
    fl.fork(cut, cut / 'checkpoints' / 't50', bad)
    with pytest.raises(RuntimeError):  # resuming as if segment 1 had come from the main world
        fl.live(Asker(), bad, {'main': main, 'alt': other}, sched, ticks=5, probe_every=10,
                resume_from=cut / 'checkpoints' / 't50')
    w = fl.FamilyWorld({'main': main, 'alt': other}, sched_cut)
    w.seg = 3
    rows = fl.retention(None, w)
    assert [x['seg'] for x in rows] == [0, 2] and all(x['n'] > 0 for x in rows)


def test_probe_bytes_keep_the_taught_answer_form():
    from mengli_n.family_life import probe_bytes

    class B:
        context = bytearray(b'half a line of materi')
    assert probe_bytes(B, b'Q: zu ka 3?\nA:') == b'\nQ: zu ka 3?\nA:'
    assert probe_bytes(B, b'Q: zu ka 3?\nA: ') == b'\nQ: zu ka 3?\nA: '
    B.context = bytearray(b'line\n')
    assert probe_bytes(B, b'7 + 3?') == b'7 + 3?\n'


def test_g25_source_through_the_opaque_handle(tmp_path, answers):
    """G25 adapter: same address, same bytes; her question answered by the world; probes she
    asked are excluded; a cut arm can take a private family the life never lives (id 8)."""
    if not (SRC / 'worlds' / 'gen_cyclic').exists():
        pytest.skip('needs G25')
    from mengli_n import family_life as fl
    sh, pr = fl.G25Source(1, 'shared'), fl.G25Source(1, 'private')
    assert sh.material(0, 0, 300) == sh.material(0, 0, 300) and pr.material(8, 0, 100)
    item, prompt = sh.probes(0)[0]
    import importlib
    q = importlib.import_module('worlds.core').strip_qa_wrapper(prompt.decode('utf-8'))
    assert sh.query_key(0, prompt) == sh.query_key(0, q.encode('utf-8')) is not None
    r = fl.live(Asker(lambda t: q), tmp_path / 'a', {'main': sh, 'private': pr},
                [{'family': 0, 'mode': 'mastery', 'ticks': 20}, {'family': 8, 'mode': 'fixed', 'ticks': 5,
                                                                  'source': 'private'}],
                ticks=100, probe_every=10, log_every=0)
    assert r['probes'][0]['excluded'] >= 1 and [c['family'] for c in r['costs']] == [0, 8]


def test_one_lucky_pass_is_not_mastery(tmp_path, answers):
    """Pass, fail, pass, pass: mastery is confirmed at the fourth probe and costed at the third."""
    from mengli_n import family_life as fl
    src = fl.WorldSpecSource('w1_cyclic', 1)
    calls = {'n': 0}
    n_per = len(src.probes('clock'))
    def grade(fam, item, ans):
        calls['n'] += 1
        return (calls['n'] - 1) // n_per != 1  # every probe of the second exam fails
    src.grade = grade
    r = fl.live(Asker(), tmp_path / 'l', src, fl.segments(['clock'], 'mastery', 50), ticks=100, probe_every=25,
                log_every=0)
    assert [p['seg_tick'] for p in r['probes']] == [5, 10, 15, 20]
    assert (r['costs'][0]['ticks'], r['costs'][0]['lived'], r['costs'][0]['censored']) == (15, 20, False)


def test_measured_segments_never_end_early(tmp_path, answers):
    """A measured segment lives its full length whatever the probes say; probing stops once
    mastery is confirmed, and the cost is the first of the two passes."""
    from mengli_n import family_life as fl
    src = fl.WorldSpecSource('w1_cyclic', 1)
    src.grade = lambda fam, item, ans: True
    r = fl.live(Asker(), tmp_path / 'm', src, fl.segments(['clock', 'weekday'], 'measured', 50), ticks=500,
                probe_every=25, log_every=0)
    assert [(c['ticks'], c['lived'], c['censored'], c['start']) for c in r['costs']] == [(5, 50, False, 0),
                                                                                      (5, 50, False, 50)]
    assert [p['seg_tick'] for p in r['probes']] == [5, 10, 5, 10]
