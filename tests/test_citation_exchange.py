from dataclasses import replace
from types import SimpleNamespace

import pytest

from scripts.ib_local.citation_exchange import Article, check_source
from scripts.ib_local.event_world_ledger import EventReference, WorldEvent
from scripts.ib_local.verified_contact_work import expected_saving, observe
from scripts.run_citation_exchange import promoted_rank


@pytest.mark.parametrize("hint", ["https://a", "https://b/文\n", "No match.", ""])
def test_reconstructed_work_matches_the_pages_actually_opened(hint):
    shelf = [Article(url, str(i).encode(), str(i))
             for i, url in enumerate(["https://a", "https://b/文", "https://a", "https://c"])]
    for rank, source in enumerate(shelf, 1):
        found, reads, _ = check_source(shelf, source.body, hint)
        assert found == source.digest
        assert reads == promoted_rank([a.address for a in shelf], rank, hint)


def exchange():
    start = WorldEvent("origin", "editor", payload_bytes=b"words here\n")
    response = WorldEvent("response", "desk", payload_bytes=b"source\n", reply_to_action_ids=("ask",))
    result = WorldEvent("result", "verifier", payload_bytes=b"ok\n", reply_to_action_ids=("verify",))
    ref = EventReference("origin", 0, 10, b"words here".hex())
    common = dict(actor_id="mengli", decision_id="decision")
    ask = SimpleNamespace(**common, references=(ref,), intended_recipients=("desk",),
                          delivery_receipts=(("desk","delivered"),))
    verify = SimpleNamespace(**common, parent_context_event_ids=("origin","later","response"),
                             delivery_receipts=(("verifier","delivered"),))
    events = {e.event_id:e for e in [start, response, result]}
    store = SimpleNamespace(events=events, actions={"ask":ask, "verify":verify},
                            cursors={("mengli",k):len(v.payload_bytes) for k,v in events.items()},
                            event_order=list(events), credit_receipts={}, clocks=SimpleNamespace(world_time=10))
    args = dict(contract="archive opens", action_id="ask", reply_id="response", verified_id="result",
                direct_work=5, work_with_reply=2, comparison_basis="confirmed rank")
    return SimpleNamespace(store=store), SimpleNamespace(), args


def test_verified_work_credits_complete_quote_once_and_scopes_to_partner():
    adapter, pointer, args = exchange()
    assert observe(adapter,pointer,**args)
    assert not observe(adapter,pointer,**args)
    assert expected_saving(pointer,"archive opens","desk",True)==3
    assert expected_saving(pointer,"archive opens","desk",False) is None
    assert expected_saving(pointer,"archive opens","other",True) is None


@pytest.mark.parametrize("case", ["unread","wrong_material","undelivered","wrong_reply","other_response"])
def test_credit_needs_its_chain_of_consumed_events(case):
    adapter, pointer, args = exchange()
    s = adapter.store
    if case=="unread":
        s.cursors["mengli","response"] -= 1
    elif case=="wrong_material":
        s.actions["verify"].parent_context_event_ids = ("other",)
    elif case=="other_response":
        s.actions["verify"].parent_context_event_ids = ("origin","later","different response")
    elif case=="undelivered":
        s.actions["ask"].delivery_receipts = ()
    else:
        s.events["response"] = replace(s.events["response"],reply_to_action_ids=("other",))
    with pytest.raises(ValueError):
        observe(adapter,pointer,**args)
    assert not s.credit_receipts
    assert not vars(pointer)
