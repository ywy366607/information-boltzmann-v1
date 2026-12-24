"""R-001: settlement reading v1 reads only what reached her and her own issue records.
Her acts are in the membrane frame ``→name：content`` (world review 12-25: the first fixtures used
a bare ``#T`` that never occurs in the world and hid that no claim was ever recorded)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mengli_n.received import RULE, Received  # noqa: E402


def feed(r, tick, *lines, own=None):
    r.observe(tick, ''.join(f'【{s}】{t}\n' for s, t in lines).encode())
    if own is not None:
        r.issue(tick, own.encode())


def test_verdict_is_timed_at_delivery_and_attributed_from_her_own_confirmed_claim():
    r = Received()
    feed(r, 10, ('Ben', '#s-a-1 Bring the note to Ada.'), own='→Ben：#s-a-1 bring note')
    feed(r, 11, ('界膜', '签发 拍=10 行动号=a00000010'), own='→Ben：#s-a-1 again')
    feed(r, 12, ('界膜', '签发 拍=11 行动号=a00000011'))
    assert r.take() == [] and r.pending_since(default=99) == 10
    feed(r, 30, ('Ben', 'Task s-a-1 done.'))
    [row] = r.take()
    assert row == {'task_id': 's-a-1', 'status': 'done', 'closed': 30, 'opened': 10,
                   'action_id': 'a00000010', 'rule': RULE}
    assert r.take() == [] and r.pending_since(default=99) == 99  # paid once; nothing pending


def test_a_claim_must_be_addressed_to_the_delegator_and_confirmed():
    r = Received()
    feed(r, 1, ('Dana', '#s-b-1 Ask Gus about jar.'), own='→Gus：#s-b-1 ask')  # wrong addressee
    feed(r, 2, ('界膜', '签发 拍=1 行动号=a1'), own='→Dana：#s-b-1 jar')
    feed(r, 3, ('界膜', '未签发 拍=2 原因=解析失败'), own='#s-b-1 no frame')  # not issued; bare text
    feed(r, 4, ('界膜', '未签发 拍=3 原因=自语'), ('mother', 'Task s-b-1 done.'), ('bystander', 'Task s-b-1 done.'))
    feed(r, 5, ('Ben', 'Task s-b-1 done.'))  # not a person who gave it
    assert r.take() == []
    feed(r, 6, ('Dana', 'Task s-b-1 expired.'))
    [row] = r.take()
    assert row['status'] == 'expired' and row['action_id'] is None
    assert row['why'] == 'her record has no act that settled it'


def test_a_claim_after_the_verdict_or_before_the_notice_does_not_count():
    r = Received()
    feed(r, 1, own='→Ada：#s-d-1 early')
    feed(r, 2, ('界膜', '签发 拍=1 行动号=a1'), ('Ada', '#s-d-1 When ... Tell Ada.'))
    feed(r, 5, ('Ada', 'Task s-d-1 wrong.'), own='→Ada：#s-d-1 late')
    feed(r, 6, ('界膜', '签发 拍=5 行动号=a5'))
    [row] = r.take()
    assert row['status'] == 'wrong' and row['action_id'] is None


def test_a_receipt_verdict_names_its_act_and_unshown_verdicts_are_not_read():
    r = Received()
    feed(r, 1, ('Ben', '#s-f-1 Bring cup.'), own='→Ben：#s-f-1 first')
    feed(r, 2, ('界膜', '签发 拍=1 行动号=a1'), own='→Ben：#s-f-1 second')
    feed(r, 3, ('界膜', '签发 拍=2 行动号=a2'), ('mother', 'Task zz done.'))
    feed(r, 90, ('回执 行动号=a2 来自=Ben', 'Task s-f-1 done.'))
    [row] = r.take()
    assert row['action_id'] == 'a2' and row['closed'] == 90 and r.unread == 1


def test_pending_is_never_scored_and_state_round_trips():
    r = Received()
    feed(r, 3, ('Ben', '#s-e-1 Do it.'), own='→Ben：#s-e-1 ok')
    assert r.outstanding() == [{'task_id': 's-e-1', 'shown': 3, 'state': 'pending', 'bound': (-1.0, 1.0)}]
    s = Received()
    s.load(r.state())
    for x in (r, s):
        feed(x, 4, ('界膜', '签发 拍=3 行动号=a3'), ('Ben', 'Task s-e-1 done.'))
    assert r.take() == s.take() and r.state() == s.state()
