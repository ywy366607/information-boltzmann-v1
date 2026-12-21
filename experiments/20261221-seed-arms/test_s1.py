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


@pytest.mark.parametrize("case", ["growth", "disagree", "refuted"])
def test_induction(tmp_path, case):
    pytest.importorskip("scripts.exam.membrane")
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder
    from importlib import import_module
    seed = import_module('experiments.20261221-seed-arms.s1')
    class Inquiry(seed.Inquiry):
        witnesses = 128

        def _effects(self, name, inputs, withheld=()):
            term = seed.Apply(seed.Apply(seed.call("effects"), seed.call(name)), seed.Value(list(inputs)))
            return tuple(self.s.pull(term, withheld=withheld)["request"]["value"])

        # Replay the original external-table counterexample only in this test.
        def _roots(self, rows, support, goal, withheld):
            return {n: {n} for n in support if n != goal and n not in withheld}


    q = Inquiry()
    ledger = Ledger(tmp_path / "world")
    membrane = Membrane(ledger)
    partners = {p: Responder(dict(name=p, relation=dict(type="shift", k=i), delay=dict(n=1)),
                             random.Random(7)) for i, p in enumerate(("甲", "乙", "丙", "丁"), 1)}
    def exhaustive(p, x):
        # Independent exhaustive enumeration. Only completed public pairs.
        import itertools
        key = seed.key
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
               body=dict(factory="experiments.20261221-seed-arms.s1:S1",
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

@pytest.mark.parametrize("compose", [False, True])
def test_unseen_and_correction(tmp_path, compose):
    from importlib import import_module
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder

    seed = import_module("experiments.20261221-seed-arms.s1")
    q = seed.Inquiry()
    ledger = Ledger(tmp_path / "trial")
    membrane = Membrane(ledger)
    peer = Responder(dict(name="匿名", relation=dict(type="reverse"), delay=dict(n=1)), random.Random(0))

    def ask(x):
        t = q.tick + 1
        q.observe(membrane.compose(t, [])[0])
        act = membrane.submit(t, q.issue(render(peer.name, x)))
        peer.on_action(t, act)
        result, = q.observe(membrane.compose(t+1, peer.events(t+1))[0])
        membrane.submit(t+1, b"")
        return result["value"]

    try:
        if compose:
            for k, examples in enumerate((("abc", "hijkl"), ("def", "pqrst"), ("ghi", "uvwxy")), 1):
                peer.spec.update(name=f"peer{k}", relation=dict(type="rotate", k=k))
                for x in examples:
                    assert ask(x)["proposal"] is None
                if k == 2:
                    parent, again = q.infer(peer.name, "abcdef")["path"]
                    assert parent == again
                    assert ask("abcdef")["proposal"] == ["cdefab", [parent, parent]]
                    word, = q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%'").fetchone()
            query = "monday"
            result = q.infer(peer.name, query)
            assert word in result["path"] and result["answer"] == "daymon"
            assert q.infer(peer.name, query, withheld=[word])["status"] == "unknown"
            assert q.infer(peer.name, query, withheld=[word], depth=3)["answer"] == "daymon"
            assert ask(query)["answer"] == "daymon"
            child, = q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%' AND name != ?", (word,)).fetchone()
            assert [word, 1] in q.s.history(child)[0]["origin"]["definitions"]
            peer.spec.update(name="peer1", relation=dict(type="echo"))
            ask("revoke")
            rows, support = q._basis()
            assert {parent, word, child}.isdisjoint(q._eligible(rows, support, None))
            return
        ask("aba")
        ask("cdc")
        assert q.infer(peer.name, "xyz")["status"] == "conflict"
        ask("river")
        query = "明天见"
        guess = q.infer(peer.name, query)
        assert guess["status"] == "candidate", guess
        assert guess["answer"] == "见天明"
        parent, = guess["path"]
        assert q.infer(peer.name, query, withheld=[parent])["status"] == "unknown"
        assert ask(query)["proposal"] == ["见天明", [parent]]
        assert not q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%'").fetchone()
        assert q.infer(peer.name, "unseen")["path"] == (parent,)
        peer.spec["relation"] = {"type": "echo"}
        assert ask("change")["answer"] == "change"
        assert q.infer(peer.name, "next")["status"] == "unknown"
        rows, support = q._basis()
        assert parent not in q._eligible(rows, support, None)
    finally:
        q.s.db.close()
        ledger.close()


@pytest.mark.parametrize("verdict", ["完成", "答错", "逾期"])
def test_only_confirmed_scoped_verdict_refines_without_a_reply(tmp_path, verdict):
    from importlib import import_module
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder

    seed = import_module("experiments.20261221-seed-arms.s1")
    q = seed.Inquiry()
    ledger = Ledger(tmp_path / "trial")
    membrane = Membrane(ledger)
    peer = Responder(dict(name="甲", relation=dict(type="reverse"), delay=dict(n=1)), random.Random(0))
    try:
        for t, x in enumerate(("aba", "cdc")):
            q.observe(membrane.compose(2*t, [])[0])
            act = membrane.submit(2*t, q.issue(render("甲", x)))
            peer.on_action(2*t, act)
            q.observe(membrane.compose(2*t+1, peer.events(2*t+1))[0])
            membrane.submit(2*t+1, b"")
        assert q.infer("甲", "xyz")["status"] == "conflict"
        q.observe(membrane.compose(4, [])[0] + "【委托者】任务#9 限20拍 回报甲对xyz的回信\n".encode())
        q.preview(render("甲", "xyz"))
        membrane.submit(4, q.issue(render("委托者", "#9 zyx")))
        notice = f"【委托者】任务#9 {verdict}\n".encode()
        assert not q.observe(notice)
        assert not list(q._constraints(seed.key("p.", "甲")))
        confirmation = membrane.compose(5, [])[0]
        assert not q.observe(confirmation + "【委托者】任务#8 完成\n【书】任务#9 答错\n".encode())
        assert len(q.observe(notice)) == 1
        assert not q.observe(notice)
        assert len(q._basis()[0][seed.key("p.", "甲")]) == 2
        assert not list(q._constraints(seed.key("p.", "乙")))
        after = q.infer("甲", "dog")
        if verdict == "逾期":
            assert after["status"] == "conflict"
        else:
            assert after["answer"] == ("god" if verdict == "完成" else "dog")
        for name in q._eligible(*q._basis(), None):
            xs = ["abcd", "🎐风风", "x", "a"*65]
            original = seed.Apply(seed.Apply(seed.call("effects"), seed.call(name)), seed.Value(xs))
            assert q._effects(name, xs) == tuple(q.s.pull(original)["request"]["value"])
    finally:
        q.s.db.close()
        ledger.close()


def test_rejected_unique_proposal_leaves_no_answer_after_restore(tmp_path):
    from importlib import import_module
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder

    seed = import_module("experiments.20261221-seed-arms.s1")
    body = seed.S1("scripts.exam.bodies:TaskBody")
    q = body.inquiry
    ledger = Ledger(tmp_path / "trial")
    membrane = Membrane(ledger)
    peer = Responder(dict(name="甲", relation=dict(type="reverse"), delay=dict(n=1)), random.Random(0))
    try:
        for t, x in enumerate(("abc", "defg")):
            q.observe(membrane.compose(2*t, [])[0])
            peer.on_action(2*t, membrane.submit(2*t, q.issue(render("甲", x))))
            q.observe(membrane.compose(2*t+1, peer.events(2*t+1))[0])
            membrane.submit(2*t+1, b"")
        q.observe(membrane.compose(4, [])[0] + "【委托者】任务#9 限20拍 回报甲对xyz的回信\n".encode())
        assert q.preview(render("甲", "xyz"))["answer"] == "zyx"
        membrane.submit(4, q.issue(render("委托者", "#9 zyx")))
        body.save(tmp_path / "pending")
        restored = seed.S1("scripts.exam.bodies:TaskBody")
        restored.restore(tmp_path / "pending")
        try:
            other = restored.inquiry
            other.observe(membrane.compose(5, [])[0] + "【委托者】任务#9 答错\n".encode())
            assert other.infer("甲", "xyz")["status"] == "unknown"
            assert other.infer("甲", "uvw")["status"] == "unknown"
            assert q.infer("甲", "uvw")["answer"] == "wvu"
            assert list(other._constraints(seed.key("p.", "甲"))) == [("xyz", "zyx", False)]
        finally:
            restored.inquiry.s.db.close()
    finally:
        q.s.db.close()
        ledger.close()

@pytest.mark.parametrize("mode", ["cut", "full", "mismatch"])
def test_formation_scope(tmp_path, mode):
    """Identical public contacts. Only the transfer edge can form rotate(2)."""
    from importlib import import_module
    import json
    from scripts.exam.ledger import Ledger
    from scripts.exam.membrane import Membrane
    from scripts.exam.world import Responder

    seed = import_module("experiments.20261221-seed-arms.s1")
    plan = json.loads(Path(__file__).with_name("s1_public_preflight.json").read_text())
    donors = plan["arms"][2]["kwargs"]["donors"] if mode == "mismatch" else []
    q = seed.Inquiry(mode, donors)
    ledger = Ledger(tmp_path / "world")
    membrane = Membrane(ledger)
    peer = Responder(dict(name="source", relation=dict(type="rotate", k=2), delay=dict(n=1)), random.Random(0))

    def contact(x):
        t = q.tick + 1
        q.observe(membrane.compose(t, [])[0])
        peer.on_action(t, membrane.submit(t, q.issue(render(peer.name, x))))
        result, = q.observe(membrane.compose(t + 1, peer.events(t + 1))[0])
        membrane.submit(t + 1, b"")
        return result["value"]

    try:
        assert not q.s.db.execute("SELECT 1 FROM receipts").fetchone()
        contact("xyzw")
        contact("hijkl")
        learned = q.infer("source", "abcdef")
        assert learned["answer"] == "cdefab"
        parent, = learned["path"]
        peer.spec.update(name="target", relation=dict(type="rotate", k=4))
        contact("defg")
        contact("pqrst")
        q.audit.clear()
        result = q.infer("target", "abcdef")
        assert q.audit["prior_slots"] == 1
        assert q.audit["admitted"] == int(mode != "cut")
        if mode == "mismatch":
            assert q.audit["matched"] == 1 and q.audit["shortfall"] == 0
            assert q.audit["match_byte_gap"] >= 0
        if mode == "full":
            assert result["path"] == (parent, parent)
        else:
            assert result["status"] == "unknown"
        contact("abcdef")
        words = list(q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%'"))
        assert len(words) == int(mode == "full")
        assert q.infer("source", "abcd")["answer"] == "cdab"
        if words:
            # A cut after formation must preserve even a composed answer.
            q.formation = "cut"
            assert q.infer("target", "uvwxyz")["path"] == (words[0][0],)
        peer.spec.update(name="source", relation=dict(type="echo"))
        contact("revoke")
        assert q.infer("source", "abcd")["status"] != "candidate"
        assert words == list(q.s.db.execute("SELECT name FROM definitions WHERE name LIKE 'word.%'"))
    finally:
        q.s.db.close()
        ledger.close()


def test_offline_pack_and_exclusion():
    import json
    from importlib import import_module
    m = import_module("experiments.20261221-seed-arms.donor_trial")
    pack, report = m.prepare()
    plan = json.loads(Path(__file__).with_name("s1_public_preflight.json").read_text())
    assert pack == plan["arms"][2]["kwargs"]["donors"]
    batch = json.loads(Path(__file__).with_name("s1_public_batch.json").read_text())
    assert pack == batch["arms"][2]["kwargs"]["donors"]
    assert not set(m.exclusions(set(map(m.effect,m.read_registry(m.PUBLIC).values())))) & {
        row["id"] for row in report["slot_gaps"]}
    assert len({tuple(m.gather(x,m.POOL[row["id"]]) for x in m.PROBES)
                for row in report["slot_gaps"]}) == len(pack["slots"]) == 10
    assert m.reversible_audit()["affine_reverse_witnesses"] == 40
    manifest = json.loads(Path(__file__).with_name("donor_manifest.json").read_text())
    assert {**manifest, "host_cpu_ns": 0} == {**json.loads(json.dumps(report)), "host_cpu_ns": 0}
    assert m.exclusions({tuple(x[::-1] for x in m.PROBES)}, {"rev": (-1,-1)}) == ["rev"]
    # Neither donor alone has this effect. Both members of a colliding pair go.
    pair = {"a": (0,2), "b": (1,2)}
    target = tuple(m.gather(m.gather(x, pair["a"]), pair["b"]) for x in m.PROBES)
    assert m.exclusions({target}, pair) == ["a", "b"]
    for first in (True, False):
        a, b = ((0,2), (1,3)) if first else ((1,3), (0,2))
        target = tuple(m.gather(m.gather(x,a),b) for x in m.PROBES)
        assert m.exclusions({target}, {"a": (0,2)}) == ["a"]
    assert m.exclusions({tuple(x[::-1] for x in m.PROBES)}, pair) == []
    with pytest.raises(ValueError, match="invalid donor"):
        m.Inquiry("mismatch", dict(pack, slots=pack["slots"][::-1]))
    q = m.Inquiry("mismatch", pack)
    try:
        for n in q.donors:
            for x,y in zip(m.PROBES,q._effects(n,m.PROBES)):
                assert sorted(x) == sorted(y)
        before = q.s.work.copy()
        assert not q._formation({q.donors[0]: {"other"}}, "goal", ())
        assert q.audit["shortfall"] == 1 and not q.audit["matched"]
        assert q.s.work == before
        with pytest.raises(ValueError, match="depth"):
            q.infer("p", "abcd", depth=3)
    finally:
        q.s.db.close()


def test_formation_contract_restore(tmp_path):
    from importlib import import_module
    seed = import_module("experiments.20261221-seed-arms.s1")
    full, cut = [seed.S1("scripts.exam.bodies:TaskBody", formation=m) for m in ("full", "cut")]
    try:
        full.save(tmp_path)
        with pytest.raises(ValueError, match="formation contract"):
            cut.restore(tmp_path)
    finally:
        full.inquiry.s.db.close()
        cut.inquiry.s.db.close()


def test_transfer_excludes_descendants_and_keeps_independent_sibling():
    from importlib import import_module
    seed = import_module("experiments.20261221-seed-arms.s1")
    deps = {"a": {"goal"}, "b": {"a", "other"}, "c": {"b"}, "d": {"other"}}
    assert seed.Inquiry._transfer(deps, "goal") == ["d"]


def test_batch_seed_and_prior_contract(tmp_path):
    import json
    from importlib import import_module
    from scripts.exam.batch import validate_plan, _build_run_config
    plan = json.loads(Path(__file__).with_name("s1_public_preflight.json").read_text())
    validate_plan(plan)
    identities = set()
    for arm in plan["arms"]:
        config = _build_run_config(plan, arm, 23, tmp_path, Path(plan["registry"]), tmp_path / "book")
        name, factory = config["body"]["factory"].split(":")
        body = getattr(import_module(name), factory)(**config["body"]["kwargs"])
        try:
            identities.add(body.inquiry.contract)
            assert body.inquiry.formation == arm["name"][3:]
            assert config["body"]["kwargs"]["seed"] == 23
            assert body.inquiry.s.db.execute("SELECT count(*) FROM receipts").fetchone()[0] == 0
            if body.inquiry.formation == "mismatch":
                assert len(body.inquiry.donors) == 10
        finally:
            body.inquiry.s.db.close()
    assert len(identities) == 3
