"""Language/host integration only. The public byte stream is the sole input."""
from pathlib import Path
import random
import re

import pytest

from scripts.ib_local.lifecore_language import LanguageError, compile_form, parse
from scripts.ib_local.lifecore_language_runtime import LanguageSession


def term(text):
    form, = parse(text)
    return compile_form(form)


def render(port, payload):
    return f"→{port}：{payload}\n".encode()


def test_same_words_interleaved_replies_reopen_and_reuse(tmp_path):
    pytest.importorskip("scripts.exam.membrane")
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder

    db = tmp_path / "life.sqlite"
    example = Path(__file__).resolve().parents[1] / "docs/information_boltzmann/examples/continuation.life"
    with LanguageSession(db) as s:
        for form in parse(example.read_text(encoding="utf8")):
            s.execute(compile_form(form))
        s.execute(term('(define "base" (fn (x) x))'))
        for name in ("left", "right"):
            s.execute(term(f'((head "compose-method") "{name}" "base" "base")'))

    ledger = Ledger(tmp_path / "world")
    membrane = Membrane(ledger)
    partner = Responder(dict(name="reader", relation={"type": "reverse"}, delay={"n": 3}), random.Random(7))
    returned = []
    try:
        for tick in range(4):
            visible, deferred = membrane.compose(tick, partner.events(tick))
            assert not deferred
            # Reopen at every boundary, including between issuance and confirmation.
            with LanguageSession(db) as s:
                obs = visible.decode()
                for t, aid, digest in re.findall(r"【界膜】签发 拍=(\d+) 行动号=(a\d+) 摘要=([0-9a-f]{8})", obs):
                    with pytest.raises(LanguageError, match="conflicting"):
                        s.confirm(int(t), aid, "invalid")
                    s.confirm(int(t), aid, digest)
                for aid, port, data in re.findall(r"【回执 行动号=(a\d+) 来自=(\w+)】([^\n]+)", obs):
                    # This exam contact has one completion per action.
                    result = s.deliver(aid, "reply:"+aid, port, data)
                    assert result == s.deliver(aid, "reply:"+aid, port, data)
                    returned.append(result["name"])
                    assert result["version"] == 2
                    if len(returned) == 1:
                        assert s.execute(term('((head "left") "milk")'))["value"] == "milk"
                if tick < 2:
                    name = ("left", "right")[tick]
                    ask = term(f'((head "ask-and-specialize") "{name}" "reader" "milk")')
                    preview = s.pull(ask, ["milk", "different"])
                    assert "ticket" not in preview["request"]
                    out = s.execute(ask, issue=(tick, render), request_bytes=1800 if not tick else None,
                                    replies=["milk", "different"])
                    with pytest.raises(LanguageError, match="confirmed action"):
                        s.receive(out["ticket"], "early", "reader", "wrong")
                    raw = out["bytes"]
                else:
                    raw = b""
            action = membrane.submit(tick, raw)
            if action:
                partner.spec["delay"] = {"n": 3 if tick == 0 else 1}
                partner.on_action(tick, action)
        assert returned == ["right", "left"]
        with LanguageSession(db) as s:
            first, second = (s.history(n)[-1]["origin"]["receipts"] for n in ("left","right"))
            assert first[0]["action"] != second[0]["action"]
            assert s.db.execute("SELECT count(*) FROM receipts").fetchone()[0] == 2
            s.execute(term('((head "compose-method") "next" "left" "right")'))
            assert s.execute(term('((head "next") "milk")'))["value"] == "klim"
            assert s.execute(term('((head "next") "water")'))["value"] == "water"
            assert s.pull(term('((head "next") "milk")'), withheld=["left"])["request"]["status"] == "open_premise"
            assert s.pull(term('((head "right") "milk")'), withheld=["left"])["request"]["value"] == "klim"
    finally:
        ledger.close()

@pytest.mark.parametrize("case", ["growth", "disagree", "refuted"])
def test_induction(tmp_path, case):
    pytest.importorskip("scripts.exam.membrane")
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder
    from scripts.ib_local.s1 import Inquiry

    q = Inquiry()
    ledger = Ledger(tmp_path / "world")
    membrane = Membrane(ledger)
    partners = {p: Responder(dict(name=p, relation=dict(type="shift", k=i), delay=dict(n=1)),
                             random.Random(7)) for i, p in enumerate(("甲", "乙", "丙", "丁"), 1)}
    def exhaustive(p, x):
        # Independent exhaustive enumeration. Only completed public pairs.
        import itertools
        from scripts.ib_local.s1 import key
        import json
        tables = {}
        for port, result in q.s.db.execute("SELECT port,result FROM receipts"):
            fact = json.loads(result)["value"]
            tables.setdefault(port, {})[fact["input"]] = fact["answer"]
        goal = tables.pop(key("p.", p))
        answers = set()
        for n in (1, 2):
            for word in itertools.product(tables.values(), repeat=n):
                def evaluate(value):
                    for edge in word:
                        value = edge.get(value)
                    return value
                if all(evaluate(i) == y for i, y in goal.items()) and evaluate(x) is not None:
                    answers.add(evaluate(x))
        return answers

    def contact(p, x):
        t = q.tick + 1
        visible, _ = membrane.compose(t, [])
        q.observe(visible)
        q.preview(render(p, x))
        work = dict(q.s.work)
        q.preview(render(p, x))
        assert work == q.s.work
        a = membrane.submit(t, q.issue(render(p, x)))
        partner = partners[p]
        partner.on_action(t, a)
        obs, _ = membrane.compose(t+1, partner.events(t+1))
        result, = q.observe(obs)
        membrane.submit(t+1, b"")
        return result["value"]["answer"]

    try:
        for x in "abcdef":
            contact("甲", x)
        for x in "ab":
            contact("乙", x)
        if case == "disagree":
            partners["丁"].spec["relation"]["k"] = 2
            for x in "ab":
                contact("丁", x)
            partners["丁"].spec["relation"]["k"] = 4
            contact("丁", "c")
            conflict = q.infer("乙", "c")
            assert conflict["status"] == "conflict"
            assert set(conflict["alternatives"]) == exhaustive("乙", "c") == {"e", "g"}
            assert q.infer("乙", "c", withheld=[q.infer("乙", "d")["path"][0]])["answer"] == "g"
            return
        before = q.infer("乙", "c")
        assert set(before["alternatives"]) == exhaustive("乙", "c")
        if case == "refuted":
            partners["乙"].spec["relation"]["k"] = 4
            assert before["answer"] != contact("乙", "c")
            assert not q.s.db.execute("SELECT 1 FROM definitions WHERE name LIKE 'word.%'").fetchone()
            assert q.infer("乙", "d")["status"] == "unknown"
            return
        assert before["answer"] == contact("乙", "c")
        method, = [r[0] for r in q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%'")]
        for x in "ab":
            contact("丙", x)
        def measure(**kwargs):
            start = q.s.work["steps"]
            answer = q.infer("丙", "d", **kwargs)
            return dict(answer, steps=q.s.work["steps"] - start)

        q._basis()
        on = measure()
        assert method in on["path"] and on["shared"] > 0
        cut = [method]
        short = measure(withheld=cut)
        assert short["status"] == "unknown"
        cold = measure(withheld=cut, depth=3)
        print([(r["status"], r["steps"], r["expansions"], r["shared"]) for r in (on, short, cold)])
        assert len(cold["path"]) == 3
        assert cold["answer"] == on["answer"] == contact("丙", "d")
        child, = [r[0] for r in q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%'") if r[0] != method]
        assert [method, 1] in q.s.history(child)[0]["origin"]["definitions"]
        assert q.s.pull(term(f'(((head "{child}") (fn (x) x)) "e")'), withheld=cut)["request"]["status"] == "open_premise"
        assert q.infer("丙", "c", limit=1)["status"] == "unfinished"
        partners["甲"].spec["relation"]["k"] = 5
        contact("甲", "a")
        assert q.infer("丙", "d")["status"] == "unsupported"
        assert q.infer("丙", "e")["status"] == "unknown"
    finally:
        q.s.db.close()
        ledger.close()

def test_s1_runner_roundtrip(tmp_path):
    from scripts.exam.runner import Runner
    book = tmp_path / "book.txt"
    book.write_text("这是一段界膜接续检查。" * 100, encoding="utf8")
    cfg = dict(run_dir=str(tmp_path / "life"), ticks=16,
               world=dict(seed=7, book={"paths": [str(book)]},
                          responders=[dict(name="远方", relation=dict(type="echo"), delay=dict(n=3))]),
               body=dict(factory="scripts.ib_local.s1:S1",
                         kwargs=dict(base="scripts.exam.bodies:TaskBody",
                                     kwargs=dict(ask_to="远方", ask_every=2))),
               restore={"auto": ["after_issue", "after_confirm", "after_receipt"]},
               consistency={"at": [8], "k": 3}, checkpoint_every=8)
    report = Runner(cfg).run()
    assert not report["violations"]
    s = report["summary"]
    assert s["auto_restores_missing"] == []
    assert s["receipts_delivered"] > 0
    assert s["consistency_checks"] and not s["consistency_failures"]
