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
