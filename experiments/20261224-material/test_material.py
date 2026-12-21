"""Contracts only. Expires 2026-12-24."""
from importlib import import_module
from hashlib import sha256

m = import_module("experiments.20261224-material.material")
live = import_module("experiments.20261224-material.live")


def test_open():
    assert m.forecast(2,3,1,1)>.25
    assert m.forecast(0,5,1,1)<.25
    for kind in (1,2,3):
        b = m.Problem(m.History(kind,True))
        b.update("x9x9","9x9x")
        assert b.quote("gxcag")[0] is None


def test_rejected_not_label():
    b = m.Problem(m.History(3,False))
    b.update("abcd","abcd")
    b.reject("aaaa","aaaa")
    assert "aaaa" not in b.facts
    assert all(not b.excluded(*law) for law in b.h)


def test_issued_and_restore():
    q = live.Online("cut")
    for i,x in enumerate(("abc1","wq1z3","abcdef","d8a0","cbazf","zdef8f")):
        q.observe(b"")
        raw = f"→甲：{x}\n".encode()
        q.issue(raw)
        q.observe(f"【界膜】签发 拍={q.tick} 行动号=a{i} 摘要={sha256(raw).hexdigest()[:8]}\n【回执 行动号=a{i} 来自=甲】{x}\n".encode())
    result = q.infer("甲","bcde")
    assert result["answer"]=="bcde"
    q.reset()
    assert q.infer("甲","bcde")==result
    q.s.db.close()


def test_prior_excludes_unobserved_coordinate_conflicts():
    h = m.History(3,True)
    b = m.Problem(h)
    b.update("abcd","abcd")
    b.update("abcde","abcde")
    h.count[("values",m.ABC)]=1
    assert b.quote("ghij")[0] is None
    for x in ("d8a0","cbazf","zdef8f"):
        b.update(x,x)
    assert b.quote("ghij")[0]=="ghij"
    b.reject("ghij","ghij")
    assert b.quote("ghij")[0] is None
