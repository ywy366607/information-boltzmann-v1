"""Offline interface tests only. Expires 2026-12-24."""
from importlib import import_module
from itertools import product

c = import_module('experiments.20261223-coordinate.coordinate')


def test_composition():
    for x,g,h in product(("13ab","abcde","abcdef"),[(1,1,2,3),(-1,-1,0,1)],[(2,3,1,1),(0,1,5,2)]):
        assert c.apply(c.compose(g,h),x)==c.apply(h,c.apply(g,x))


def test_actual_receipts_and_cut():
    for arm in ("full","cut"):
        q = c.Coordinate(arm)
        k = 0
        for port,g in (("甲",(1,1,0,1)),("乙",(0,1,4,1)),("丙",(1,1,4,1))):
            for x in (["ac57"] if port=="丙" else ["ab8f","gh3bx"]):
                k += 1
                q.observe(b"")
                raw = f"→{port}：{x}\n".encode()
                q.issue(raw)
                aid = f"a{k}"
                from hashlib import sha256
                digest = sha256(raw).hexdigest()[:8]
                q.observe(f"【界膜】签发 拍={q.tick} 行动号={aid} 摘要={digest}\n【回执 行动号={aid} 来自={port}】{c.apply(g,x)}\n".encode())
        guess = q.infer("丙","j1mabc")
        assert (guess.get("answer")==c.apply(g,"j1mabc"))==(arm=="full")
        assert q.infer("甲","abcd")["answer"]=="bcda"
        assert len(q.facts)==3
        q.s.db.close()
