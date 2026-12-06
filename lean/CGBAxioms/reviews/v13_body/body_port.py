"""Shadow-only body interface. No network, I/O, invitations or body mutation."""
from dataclasses import dataclass, replace
from typing import Literal

Kind = Literal["read","ask","answer","defer"]

@dataclass(frozen=True)
class Offer:
    key: str
    kind: Kind
    estimated_cost: int
    capability: str

@dataclass(frozen=True)
class Frame:
    session: str
    version: int
    budget: int
    offers: tuple[Offer,...]
    factual_receipts: tuple[str,...]
    shadow_only: bool = True

@dataclass(frozen=True)
class Proposal:
    session: str
    version: int
    offer: Offer

@dataclass(frozen=True)
class Ticket:
    session: str
    version: int
    offer_key: str
    receipt: str
    lane: str

def bind(frame: Frame, policy_key: str) -> Proposal | None:
    admissible=[o for o in frame.offers if o.key==policy_key]
    if len(admissible)!=1:
        return None
    return Proposal(frame.session,frame.version,admissible[0])

def admit(f: Frame, p: Proposal | None) -> tuple[str,Ticket | None]:
    if not f.shadow_only:
        return "defer:live-mode-not-implemented",None
    if p is None:
        return "defer:no-proposal",None
    if (p.session,p.version)!=(f.session,f.version):
        return "defer:stale",None
    n=bind(f,p.offer.key)
    if n is None or n!=p:
        return "defer:scope",None
    o=p.offer
    if o.estimated_cost<0 or o.estimated_cost>f.budget:
        return "defer:budget",None
    if o.kind=="defer":
        return "defer:policy",None
    if o.kind=="read":
        lane="shadow-read-candidate"
    elif o.kind=="ask":
        lane="shadow-question-draft"
    elif o.kind=="answer":
        if o.capability not in f.factual_receipts:
            return "defer:no-fact",None
        lane="shadow-answer-draft"
    else:
        return "defer:kind",None
    return lane,Ticket(f.session,f.version,o.key,o.capability,lane)

@dataclass(frozen=True)
class ObservedReceipt:
    session: str
    ticket_version: int
    offer_key: str
    receipt: str
    nonce: str
    actual: bool

def settle_shadow(ticket: Ticket, x: ObservedReceipt, seen: frozenset[str]) -> frozenset[str]:
    """Accept an externally marked *actual* matched receipt once; no learning here.

    The body would be the trusted issuer. Shadow runs create no actual receipts.
    """
    if (not x.actual or not x.nonce or x.nonce in seen
        or (x.session,x.ticket_version,x.offer_key,x.receipt) !=
           (ticket.session,ticket.version,ticket.offer_key,ticket.receipt)):
        return seen
    return seen|{x.nonce}

def gate_checks():
    offers=(Offer("catalogue","read",2,"catalogue/v1"),
            Offer("ask","ask",7,"person/clarify"),
            Offer("answer:A","answer",0,"doc:A"))
    f=Frame("turn:s",3,7,offers,())
    a=bind(f,"ask")
    status,t=admit(f,a)
    assert status=="shadow-question-draft" and t is not None
    assert admit(replace(f,version=4),a)[0]=="defer:stale"
    assert admit(replace(f,budget=6),a)[0]=="defer:budget"
    assert admit(replace(f,offers=offers+(offers[1],)),a)[0]=="defer:scope"
    assert admit(replace(f,shadow_only=False),a)[0]=="defer:live-mode-not-implemented"
    assert admit(f,bind(f,"answer:A"))[0]=="defer:no-fact"
    assert admit(replace(f,factual_receipts=("doc:A",)),bind(f,"answer:A"))[0]=="shadow-answer-draft"
    before=frozenset()
    x=ObservedReceipt(f.session,f.version,"ask","person/clarify","demo-nonce",False)
    assert settle_shadow(t,x,before)==before
    observed=replace(x,actual=True)
    assert settle_shadow(t,replace(observed,offer_key="catalogue"),before)==before
    after=settle_shadow(t,observed,before)
    assert after=={"demo-nonce"} and settle_shadow(t,observed,after)==after
    assert f.version==3 and f.budget==7 and f.factual_receipts==()
    return {"stale_budget_scope_live_dispatch":"blocked","ask":"draft only",
            "no_receipt_no_answer":True,"counterfactual_unmatched_duplicate":"blocked"}
