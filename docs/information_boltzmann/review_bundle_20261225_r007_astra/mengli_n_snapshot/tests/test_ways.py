"""Contract tests for ways (spec 22.13.3, 22.13.5), CPU only: formation, rebinding, isolation of
unchosen candidates, once-only receipt continuation across a restore, version isolation, revocation,
a way that chains two acts, and the generation basis of an issued act."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mengli_n.ways import FORM_SPLIT, Ways  # noqa: E402


def line(source, text):
    return f'【{source}】{text}\n'.encode('utf-8')


def offer(w, *words, fresh=True):
    """A stand-in for the body's common content addressing (R007): every live way is offered
    with each parameter held at its demonstrated value or bound to one of ``words``, the words
    listed first first. The store's own behaviour (rendering, legality, commit, receipts,
    revocation, reopen) is what these tests check; how fillers are found is the body's."""
    import itertools
    plans = []
    for name, version in w.live_ways():
        origin = w.defs[name][version - 1]['origin']
        if origin['params'] == ['go']:
            plans.append({'way': [name, version], 'args': ['unit'], 'arg_sources': [], 'fill': None})
            continue
        options = [list(dict.fromkeys([*words, *([d] if d is not None else [])])) for d in origin['defaults']]
        for args in itertools.product(*options):
            plans.append({'way': [name, version], 'args': list(args), 'arg_sources': [['test'] for _ in args], 'fill': None})
    return w.propose(plans, fresh=fresh)


def confirm(tick, aid, act):
    digest = __import__('hashlib').sha256(act).hexdigest()[:8]
    return line('界膜', f'签发 拍={tick} 行动号={aid} 摘要={digest}')


def roundtrip(ways):
    other = Ways()
    other.load(json.loads(json.dumps(ways.state())))
    return other


def taught():
    w = Ways()
    w.observe(0, line('Dana', '#s-gus-1 Ask Gus about jar and tell Dana.'))
    w.observe(1, line('mother', 'You can say: →Dana：bring jar'))
    return w


def test_a_demonstration_forms_a_way_with_parameters_where_she_read_the_values():
    w = taught()
    origin = w.defs['way.0'][0]['origin']
    assert origin['labels'] == ['Dana', None, 'jar'] and origin['params'] == ['x0', 'x1']
    assert origin['form'] == ['form', 1] and origin['demo']['tick'] == 1
    assert origin['parts'][2]['source'] == '0:0'  # 'jar' was read at tick 0


def test_bystander_reports_are_not_demonstrations():
    w = Ways()
    w.observe(0, line('bystander', 'Gus→Finn：give box. Finn turned Gus away.'))
    assert not [n for n in w.defs if n.startswith('way.')]


def test_unchosen_candidates_write_nothing():
    w = taught()
    w.observe(5, line('Eli', 'Where is the box? Ask Finn.'))
    cands = offer(w, 'Finn', 'box')
    acts = [c['bytes'] for c in cands]
    assert '→Finn：bring box\n'.encode() in acts
    before = json.dumps({k: v for k, v in w.state().items() if k != 'cost'}, sort_keys=True, default=str)
    offer(w, 'Finn', 'box')
    assert json.dumps({k: v for k, v in w.state().items() if k != 'cost'}, sort_keys=True, default=str) == before  # proposing changed nothing but cost bookkeeping
    chosen = next(c for c in cands if c['bytes'] == '→Finn：bring box\n'.encode())
    w.commit(5, chosen, [{'bytes': c['bytes'].decode()} for c in cands if c is not chosen])
    assert list(w.awaiting) == [5] and not w.pending and len(w.uses) == 1


def test_a_receipt_continues_its_use_once_even_across_a_restore():
    w = taught()
    w.observe(5, line('Eli', 'Where is the box? Ask Finn.'))
    chosen = next(c for c in offer(w, 'Finn', 'box') if b'Finn' in c['bytes'] and b'box' in c['bytes'])
    w.commit(5, chosen, [])
    w.observe(6, confirm(5, 'a5', chosen['bytes']))
    assert list(w.pending) == ['a5']
    w = roundtrip(w)  # a restore while she waits
    w.observe(7, line('回执 行动号=a9 来自=Ben', 'Okay.'))  # someone else's receipt
    assert w.uses[0]['status'] == 'waiting_receipt'
    done = w.observe(8, line('回执 行动号=a5 来自=Finn', 'Okay.'))
    assert [u['use_id'] for u in done] == [0] and w.uses[0]['status'] == 'done'
    assert w.observe(9, line('回执 行动号=a5 来自=Finn', 'Okay.')) == []  # never twice
    basis = w.basis('a5')
    assert basis['way'] == ['way.0', 1] and basis['formed_by'] == ['form', 1]
    assert basis['demo']['tick'] == 1 and basis['receipt']['from'] == 'Finn'


def test_self_talk_with_the_same_text_never_waits_for_a_receipt():
    w = taught()
    w.observe(5, line('Eli', 'Ask Finn.'))
    w.commit(5, offer(w, 'Finn')[0], [])
    w.observe(6, line('界膜', '未签发 拍=5 原因=自语'))
    assert w.uses[0]['status'] == 'not_issued' and not w.pending and not w.awaiting


def test_swapping_form_changes_later_ways_only_and_swapping_back_restores():
    w = Ways()
    w.observe(0, line('Ben', 'Mira wants the map.'))
    w.observe(1, line('mother', 'You can say: →Mira：tell Mira map'))
    assert w.defs['way.0'][0]['origin']['params'] == ['x0', 'x1']  # v1: both Miras share x0
    w.observe(2, line('Ada', 'Ask Cora.'))
    use = next(c for c in offer(w, 'Cora') if c['args'] == ['Cora', 'map'])
    assert use['bytes'] == '→Cora：tell Cora map\n'.encode()  # the shared parameter moves together
    w.commit(2, use, [])
    w.observe(3, line('界膜', '签发 拍=2 行动号=a2 摘要=0'))

    w.define('form', FORM_SPLIT, {'author': 'engineer', 'note': 'isolation contract'})
    w.observe(4, line('Ben', 'Hugo wants the coin.'))
    w.observe(5, line('mother', 'You can say: →Hugo：tell Hugo coin'))
    o1 = w.defs['way.1'][0]['origin']
    assert o1['form'] == ['form', 2] and o1['params'] == ['x0', 'x1', 'x2']  # v2: no merging
    assert w.defs['way.0'][0]['origin']['form'] == ['form', 1]  # earlier way untouched

    done = w.observe(6, line('回执 行动号=a2 来自=Cora', 'Okay.'))  # old wait, old version
    assert done and done[0]['way'] == ['way.0', 1] and done[0]['formed_by'] == ['form', 1]

    w.revoke('form', 2)
    w.observe(7, line('Ben', 'Eli wants the cup.'))
    w.observe(8, line('mother', 'You can say: →Eli：tell Eli cup'))
    # back on v1 the same demonstration shape yields way.0's program again (own evidence, own way)
    assert w.defs['way.2'][0]['source'] == w.defs['way.0'][0]['source']
    assert w.defs['way.2'][0]['origin']['form'] == ['form', 1]


def test_a_revoked_way_is_not_offered_but_its_waiting_use_is_still_continued():
    w = taught()
    w.observe(5, line('Eli', 'Ask Finn.'))
    w.commit(5, offer(w, 'Finn')[0], [])
    w.observe(6, line('界膜', '签发 拍=5 行动号=a5 摘要=0'))
    w.revoke('way.0', 1)
    w.observe(7, line('Eli', 'Ask Gus.'))
    assert offer(w, 'Gus') == []
    assert w.observe(8, line('回执 行动号=a5 来自=Finn', 'Okay.'))


def test_a_way_can_chain_acts_through_its_receipts():
    w = Ways()
    w.define('way.0', '(fn (go) (let r (request "act" (record "to" "Dana" "say" (list "where" "jar"))) '
                      '(request "act" (record "to" "Mira" "say" (list "jar" (get r "text"))))))',
             {'params': ['go'], 'defaults': [None], 'form': None, 'demo': None, 'author': 'engineer'})
    w.observe(0, line('Dana', 'Hello.'))
    first = offer(w)[0]
    assert first['bytes'] == '→Dana：where jar\n'.encode()
    w.commit(0, first, [])
    w.observe(1, line('界膜', '签发 拍=0 行动号=a0 摘要=0'))
    w.observe(3, line('回执 行动号=a0 来自=Dana', 'cellar'))
    assert w.uses[0]['status'] == 'continues'
    second = [c for c in offer(w) if c.get('parent') == 0]
    assert second and second[0]['bytes'] == '→Mira：jar cellar\n'.encode()


def test_review_fixes_revocation_and_legality():
    w = Ways()
    w.revoke('form', 1)  # no live form: nothing is formed, and no older version runs silently
    w.observe(0, line('Dana', 'Ask Gus about jar.'))
    w.observe(1, line('mother', 'You can say: →Dana：bring jar'))
    assert not [n for n in w.defs if n.startswith('way.')] and w.cost['formations_without_live_form'] == 1

    w = taught()
    w.revoke('way.0', 1)  # a revoked way does not swallow the same shape demonstrated again
    w.observe(2, line('Eli', 'Ask Finn about box.'))
    w.observe(3, line('mother', 'You can say: →Finn：bring box'))
    assert 'way.1' in w.defs
    w.observe(5, line('Eli', 'Dana wants jar now.'))
    cands = offer(w, 'Dana', 'jar')
    assert cands and all(Ways.legal(c['bytes']) for c in cands)
    assert next(c for c in cands if c['bytes'] == '→Dana：bring jar\n'.encode() and c['way'][0] == 'way.1')


def test_a_revoked_chain_pauses_before_its_next_act():
    w = Ways()
    w.define('way.0', '(fn (go) (let r (request "act" (record "to" "Dana" "say" (list "where" "jar"))) '
                      '(request "act" (record "to" "Mira" "say" (list "jar" (get r "text"))))))',
             {'params': ['go'], 'defaults': [None], 'form': None, 'demo': {'tick': 0, 'offset': 0}})
    w.observe(0, line('Dana', 'Hello.'))
    w.commit(0, offer(w)[0], [])
    w.observe(1, line('界膜', '签发 拍=0 行动号=a0 摘要=' + __import__('hashlib').sha256('→Dana：where jar\n'.encode()).hexdigest()[:8]))
    w.observe(3, line('回执 行动号=a0 来自=Dana', 'cellar'))
    w.revoke('way.0', 1)
    w.observe(4, line('Dana', 'Hello.'))
    assert w.uses[0]['status'] == 'paused_revoked' and offer(w) == []


def test_a_confirmation_for_other_bytes_is_not_bound():
    w = taught()
    w.observe(5, line('Eli', 'Ask Finn.'))
    w.commit(5, offer(w, 'Finn')[0], [])
    w.observe(6, line('界膜', '签发 拍=5 行动号=a5 摘要=deadbeef'))
    assert w.uses[0]['status'] == 'digest_mismatch' and not w.pending


def test_a_partial_demonstration_keeps_its_hole_open_and_records_the_helpers_decomposition():
    w = Ways()
    w.observe(0, line('Dana', 'Ask Gus about jar.'))
    w.observe(1, line('mother', 'You can say: →…：bring jar'))
    o = w.defs['way.0'][0]['origin']
    assert o['help_holes'] == [0] and o['defaults'][0] is None
    assert [d['kind'] for d in o['decomposition']] == ['open', 'fixed', 'open']
    w.observe(2, line('Eli', 'Finn has the box.'))
    cands = offer(w, 'Finn')
    assert cands and all(not c['bytes'].startswith('→…'.encode()) for c in cands)
    assert any(c['bytes'].startswith('→Finn：'.encode()) for c in cands)


def test_same_program_with_other_evidence_is_not_merged():
    w = taught()  # way.0 from a full demonstration of Dana/jar
    w.observe(2, line('Eli', 'Ask about jar.'))
    w.observe(3, line('mother', 'You can say: →…：bring jar'))  # same program shape, a helper's hole
    holes = {n: v[-1]['origin']['help_holes'] for n, v in w.defs.items() if n.startswith('way.')}
    assert holes == {'way.0': [], 'way.1': [0]}


def test_a_literal_way_can_be_reopened_by_a_paid_recall_and_then_rebound():
    w = Ways()
    w.observe(46, line('Dana', '#s-gus-1 Ask Gus about jar and tell Dana.'))
    w.observe(114, line('mother', 'You can say: →Dana：bring jar'))
    assert w.defs['way.0'][0]['origin']['params'] == ['go']  # nothing read within the window
    w.observe(120, line('Eli', 'Finn has the box.'))
    cands = offer(w, 'Finn')
    reopen = [c for c in cands if c.get('kind') == 'reopen']
    assert reopen and all(c['bytes'].startswith('→我：recall '.encode()) for c in reopen)
    assert len(reopen) <= w.max_reopen
    before = json.dumps({k: v for k, v in w.state().items() if k != 'cost'}, sort_keys=True, default=str)
    offer(w, 'Finn')
    assert json.dumps({k: v for k, v in w.state().items() if k != 'cost'}, sort_keys=True, default=str) == before  # proposing wrote nothing but cost bookkeeping
    dana = next(c for c in reopen if c['query'] == 'Dana')
    child = w.execute_reopen(120, dana)
    assert child == 'way.1' and w.cost['recall_lines'] >= 1
    o = w.defs[child][0]['origin']
    assert o['parent_way'] == ['way.0', 1] and o['reopened_at'] == 120 and o['claim'] == 'seen'
    assert o['reopen']['hits'] and o['reopen']['reopen_by'] == ['reopen', 1]
    acts = [c['bytes'] for c in offer(w, 'Finn') if c.get('kind') != 'reopen' and c['way'][0] == child]
    assert '→Finn：bring jar\n'.encode() in acts
    again = [c for c in offer(w, 'Finn') if c.get('kind') == 'reopen' and c['way'] == ['way.0', 1] and c['index'] == 0]
    assert again == []  # tried once; not retried forever


def test_a_recall_that_finds_nothing_outside_demonstrations_opens_nothing():
    w = Ways()
    w.observe(10, line('mother', 'You can say: →Ada：bring cup'))
    w.observe(12, line('Eli', 'Hello.'))
    cand = next(c for c in offer(w) if c.get('kind') == 'reopen' and c['query'] == 'Ada')
    assert w.execute_reopen(12, cand) is None
    assert w.uses[-1]['status'] == 'not_opened' and 'way.1' not in w.defs


def test_participants_follow_the_actual_chain_not_the_time_window():
    w = Ways()
    w.observe(46, line('Dana', 'Ask Gus about jar and tell Dana.'))
    w.observe(114, line('mother', 'You can say: →Dana：bring jar'))
    w.observe(120, line('Eli', 'Finn has the box.'))
    child = w.execute_reopen(120, next(c for c in offer(w) if c.get('kind') == 'reopen' and c['query'] == 'Dana'))
    w.observe(121, line('Eli', 'Ask Finn.'))
    cand = next(c for c in offer(w, 'Finn') if c['way'][0] == child and c['args'] == ['Finn'])
    w.commit(121, cand, [])
    w.observe(122, confirm(121, 'a121', cand['bytes']))
    w.observe(123, confirm(122, 'a122', b'self talk that was issued\n'))  # another confirmed output
    assert w.participants('a121') == [(121, 'issue'), (120, 'reopen')]  # Finn was read at 121, not recalled
    assert w.participants('a122') == [(122, 'issue')]


def test_chain_credit_two_duties_shared_recall_unrelated_act_and_competition():
    from mengli_n.ways import chain_credit
    w = Ways()
    w.observe(46, line('Dana', 'Ask Gus about jar and tell Dana.'))
    w.observe(114, line('mother', 'You can say: →Dana：bring jar'))
    w.observe(120, line('Eli', 'Finn and Mira wait.'))
    child = w.execute_reopen(120, next(c for c in offer(w) if c.get('kind') == 'reopen' and c['query'] == 'Dana'))
    w.observe(121, line('Eli', 'Ask Finn.'))
    a = next(c for c in offer(w, 'Finn') if c['way'][0] == child and c['args'] == ['Finn'])
    w.commit(121, a, [])
    w.observe(122, confirm(121, 'a121', a['bytes']) + line('Ada', 'Ask Mira.'))
    b = next(c for c in offer(w, 'Mira') if c['way'][0] == child and c['args'] == ['Mira'])
    w.commit(122, b, [])
    w.observe(123, confirm(122, 'a122', b['bytes']))
    w.observe(124, confirm(123, 'a123', b'hello there\\n'))  # an unrelated issued output
    changes = {t: {'out': b'x', 'source': src} for t, src in
               [(120, 'reopen'), (121, 'way'), (122, 'way'), (123, 'speech'), (125, 'speech')]}
    settled, why = set(), {}
    got_a = list(chain_credit({'task_id': 'A', 'action_id': 'a121'}, w, changes, settled, why))
    got_b = list(chain_credit({'task_id': 'B', 'action_id': 'a122'}, w, changes, settled, why))
    assert got_a == [(121, False), (120, False)] and got_b == [(122, False), (120, False)]  # the shared reopen serves both
    assert list(chain_credit({'task_id': 'A', 'action_id': 'a121'}, w, changes, settled, why)) == []  # once
    # an expired duty while she served another: nobody is blamed for having merely read it
    assert list(chain_credit({'task_id': 'C', 'action_id': None}, w, changes, settled, why)) == []
    assert why['C'] == 'no settling act'
    # her own sampled speech that was the settling act carries the policy term
    assert list(chain_credit({'task_id': 'D', 'action_id': 'a123'}, w, changes, settled, why)) == [(123, True)]
    assert all(t != 125 for t, _ in settled)  # an unrelated later output is never touched



def test_reopen_lineage_does_not_explode_and_bad_versions_do_not_crash():
    w = Ways()
    w.observe(46, line('Dana', 'Ask Gus about jar and tell Dana bring.'))
    w.observe(114, line('mother', 'You can say: →Dana：bring jar'))
    recalls = 0
    for t in range(120, 140):
        w.observe(t, line('Eli', f'Note {t}.'))
        for c in [c for c in offer(w) if c.get('kind') == 'reopen']:
            w.execute_reopen(t, c)
            recalls += 1
    assert recalls <= 3  # each part of one demonstration's lineage is looked into once
    assert len([n for n in w.defs if n.startswith('way.')]) <= 4
    w.define('reopen', '(fn (w) (list (record "index" 9 "query" "x" "scope" "archive" "limit" "all")))', {'author': 'test'})
    w.observe(141, line('Eli', 'Hello.'))
    assert [c for c in offer(w) if c.get('kind') == 'reopen'] == []
    assert w.cost['reopen_outputs_rejected'] >= 1
    json.dumps(w.state(), default=str)  # still saveable


def test_value_samples_enter_once_per_outcome_and_choice():
    from mengli_n.ways import settle_samples
    w = Ways()
    w.observe(1, line('Dana', '#s-t-1 Bring the jar to Dana.') + line('Ada', '#s-t-10 Tell Ada.'))
    w.observe(2, line('Eli', 'Hello.'))
    w.observe(3, confirm(2, 'a2', b'\xe2\x86\x92Dana\xef\xbc\x9a#s-t-1 jar\n'))
    changes = {t: {'out': b'x', 'source': 'speech', 'feature': None} for t in (1, 2, 3)}
    settled, est, why = set(), set(), {}
    got = settle_samples({'task_id': 's-t-1', 'action_id': 'a2', 'closed': 3}, w, changes, settled, est, why)
    ticks = [t for t, _, _ in got]
    assert sorted(ticks) == [1, 2, 3] and len(ticks) == len(set(ticks))  # Astra's [1,2,3,2] is gone
    assert [(t, p) for t, p, _ in got if p] == [(2, True)]
    # a second, parallel task shown at tick 1 may use the same choices for its own outcome, once
    got10 = settle_samples({'task_id': 's-t-10', 'action_id': None, 'closed': 3}, w, changes, settled, est, why)
    assert sorted(t for t, _, _ in got10) == [1, 2, 3] and not any(p for _, p, _ in got10)
    # replay after a restore of the same sets adds nothing
    st = (set(settled), set(est))
    assert settle_samples({'task_id': 's-t-1', 'action_id': 'a2', 'closed': 3}, w, changes, st[0], st[1], {}) == []
    # a choice before the task was shown is not an estimate sample (s-t-1 is not matched inside s-t-10)
    changes[0] = {'out': b'y', 'source': 'speech', 'feature': None}
    assert all(t >= 1 for t, _, _ in settle_samples({'task_id': 's-t-1', 'action_id': None, 'closed': 3}, w, changes, set(), set(), {}))


