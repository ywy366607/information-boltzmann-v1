"""Contract tests, no sealed inputs. Expires 2026-12-24."""
from importlib import import_module
from pathlib import Path
import json

import pytest

seed = import_module("experiments.20261221-seed-arms.s1")
trial = import_module("experiments.20261221-seed-arms.information_trial")


def test_width_exclusion():
    cfg = json.loads(Path(__file__).with_name("s1_public_preflight.json").read_text())
    package = cfg["arms"][2]["kwargs"]["donors"]
    q = seed.Inquiry("mismatch", package)
    try:
        prior = q.donors
        for n, single, pairs in [(4,3,11),(5,0,5),(6,0,1)]:
            admitted, forbidden = q._legal(prior, {n}, 0)
            assert len(admitted) == 10-single
            assert q.audit[f"width_{n}_pairs"] == pairs
            assert not any((p,) in forbidden for p in admitted)
        admitted, forbidden = q._legal(prior, {5,6}, 0)
        assert (prior[1],prior[3]) in forbidden
        assert (prior[3],prior[1]) not in forbidden
        assert (prior[9],prior[9]) in forbidden
        assert (prior[4],prior[2]) in forbidden
        assert not q._legal(prior,{7},0)[0]
        assert len(q._legal(prior,{4,5,6},0)[0]) == 7
    finally:
        q.s.db.close()
    with pytest.raises(ValueError, match="invalid donor"):
        seed.Inquiry("mismatch", dict(package, blocks={"4":[]}))


def test_continuation_quotient_and_passive_information():
    laws = [("a","a","a"),("b","a","b"),("c","b","b")]
    args = True, (True,True,True), 3
    wait, ask, i = trial.continuation(laws, *args)
    assert wait > ask == 1 and i == 0
    assert trial.continuation(laws+[laws[0]]*100, *args) == (wait, ask, i)
    assert trial.continuation([], *args) is None
    assert trial.continuation(laws[:1], *args)[:2] == (0,1)
    assert trial.continuation(laws[:1], False, args[1], 3)[:2] == (1,1)
    assert trial.continuation(laws,True,(False,True,True),3)[2] != 0


def test_value_before_action():
    class Offer:
        audit = seed.Counter()
        effects = [("a","a","a"), ("b","a","b"), ("c","b","b")]

        def infer(self, name, x, panel):
            return dict(effects=self.effects, ready=True, fresh=[True]*3)

        def preview(self, raw):
            return dict(status="candidate",answer="a")

    offer = Offer()
    body = trial.JointPractice(device="cpu",d=32,heads=2,layers=1,ctx=320,replay=1)
    body.st.update(seen={"source":[0,2]},tick=10)
    assert body._practice(offer.preview)
    assert body.st["counts"]["practice"] == 1
    assert offer.audit["predicted_saving"] > 0
    body.st.update(sent={},practising={},valued={})
    offer.effects = offer.effects[:1]
    assert not body._practice(offer.preview)

