"""Two-party convention synthesis and fault-injection, all local/inert.

Assumes known goal IDs and typed offers on a bound, non-adversarial channel.
A digest binds a schema to its session; it is not peer authentication.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from itertools import product

@dataclass(frozen=True)
class Port:
    meaning: str
    input_ty: str
    output_ty: str
    symbol: str

@dataclass(frozen=True)
class Convention:
    epoch: str
    ports: tuple[Port, ...]

    def digest(self):
        canonical = [self.epoch, [[p.meaning,p.input_ty,p.output_ty,p.symbol] for p in self.ports]]
        return sha256(json.dumps(canonical,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()

def devise(epoch, left, right, requested):
    """Compute new shared names for mutually supported typed meanings."""
    if not epoch or len(requested) != len(set(requested)):
        return None
    catalog = []
    for i, meaning in enumerate(sorted(requested)):
        if meaning not in left or meaning not in right or left[meaning] != right[meaning]:
            return None
        it, ot = left[meaning]
        token = sha256(json.dumps([epoch, i, meaning, it, ot]).encode()).hexdigest()[:16]
        catalog.append(Port(meaning,it,ot,f"sym-{token}"))
    if not catalog or len({p.symbol for p in catalog}) != len(catalog):
        return None
    return Convention(epoch,tuple(catalog))

@dataclass(frozen=True)
class Message:
    kind: str
    tag: str
    offer: Convention | None = None

@dataclass
class Proposer:
    schema: Convention
    phase: str = "offer"

    def emit(self):
        tag = self.schema.digest()
        if self.phase == "offer":
            return Message("offer",tag,self.schema)
        if self.phase == "commit":
            return Message("commit",tag)
        return None

    def receive(self,m):
        if m.tag != self.schema.digest():
            return
        if m.kind == "accept" and self.phase == "offer":
            self.phase = "commit"
        elif m.kind == "ack" and self.phase == "commit":
            self.phase = "active"

@dataclass
class Partner:
    supported: dict[str,tuple[str,str]]
    staged: dict[str,Convention]
    installed: dict[str,Convention]
    events: list[tuple[str,str]]

    def typed(self,s):
        return (bool(s.epoch) and bool(s.ports) and
            len({p.symbol for p in s.ports}) == len(s.ports) and
            len({p.meaning for p in s.ports}) == len(s.ports) and
            all(self.supported.get(p.meaning) == (p.input_ty,p.output_ty) for p in s.ports))

    def receive(self,m):
        if m.kind == "offer" and m.offer and m.offer.digest() == m.tag and self.typed(m.offer):
            self.staged[m.tag] = m.offer
            return Message("accept",m.tag)
        if m.kind == "commit" and m.tag in self.staged:
            if m.tag not in self.installed:
                self.installed[m.tag] = self.staged[m.tag]
                self.events.append(("installed",m.tag))
            return Message("ack",m.tag)
        return None

    def read(self, tag, symbol, value):
        if tag not in self.installed:
            return None
        p = next((x for x in self.installed[tag].ports if x.symbol == symbol), None)
        if p is None or p.input_ty != "Nat" or type(value) is not int or value < 0:
            return None
        implementations = {"lookup":lambda k: f"page:{k}", "summary":lambda k:f"summary:{k}"}
        op = implementations.get(p.meaning)
        if op is None:
            return None
        self.events.append((p.meaning,tag))
        return op(value)

def simulate(schema, supports, decisions):
    s, r = Proposer(schema), Partner(supports,{}, {},[])
    pending = []
    for action in decisions:
        msg = s.emit()
        if action == "drop":
            pass
        elif action == "delay_reply" and msg:
            m = r.receive(msg)
            if m is not None:
                pending.append(m)
        elif action == "late" and pending:
            s.receive(pending.pop(0))
        elif action == "stale":
            s.receive(Message("ack","old-contract"))
            r.receive(Message("commit","old-contract"))
        elif action == "corrupt" and msg:
            s.receive(Message("accept","different-schema"))
            r.receive(replace(msg,tag="corrupted"))
        elif action == "duplicate" and msg:
            p = r.receive(msg)
            q = r.receive(msg)
            if p is not None: s.receive(p)
            if q is not None: s.receive(q)
        elif action == "deliver" and msg:
            p = r.receive(msg)
            if p is not None: s.receive(p)
        assert s.phase != "active" or (r.installed.get(schema.digest()) == schema)
        assert len([e for e in r.events if e[0] == "installed"]) <= 1
        assert all(tag == schema.digest() for _,tag in r.events)
    return s, r

def verify_convention():
    left = {"lookup":("Nat","Text"),"summary":("Nat","Text")}
    right = {"lookup":("Nat","Text"),"summary":("Nat","Text"),"other":("Nat","Bool")}
    schema = devise("document-room-5",left,right,("summary","lookup"))
    assert schema is not None
    revised = devise("document-room-6",left,right,("lookup","summary"))
    assert revised and {p.symbol for p in schema.ports}.isdisjoint({p.symbol for p in revised.ports})
    assert devise("mismatch",left,{"lookup":("Int","Text")},("lookup",)) is None
    assert devise("missing",left,right,("other",)) is None
    scenarios, committed, waiting = 0,0,0
    for steps in product(("drop","deliver","duplicate","delay_reply","late","stale","corrupt"),repeat=5):
        scenarios += 1
        s,r = simulate(schema,right,steps)
        if s.phase != "active":
            waiting += 1
            continue  # client emits no application call
        committed += 1
        for p in schema.ports:
            expected = "page:19" if p.meaning == "lookup" else "summary:19"
            assert r.read(schema.digest(),p.symbol,19) == expected
            assert r.read(schema.digest(),p.symbol,"19") is None
        assert r.read(schema.digest(),"invented-locally",19) is None
        assert r.read(revised.digest(),schema.ports[0].symbol,19) is None
    s,r = simulate(schema,right,("deliver","drop","deliver"))
    assert s.phase == "active"
    s,r = simulate(schema,right,("deliver","delay_reply","drop"))
    assert s.phase == "commit" and r.installed.get(schema.digest()) == schema
    assert committed > 0 and waiting > 0
    return {"network_traces":scenarios,"client_active":committed,"client_waits":waiting,
            "tokens":[p.symbol for p in schema.ports],
            "negative_checks":["unsupported meaning", "type mismatch", "wrong argument",
                               "stale digest", "unknown symbol", "lost ACK does not license client"]}
