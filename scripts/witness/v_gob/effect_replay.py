"""Replay a real mother outbox through the archived read-only V21.29 port."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .conditional_effects import Frame, Reading
from .walk_current import WalkCurrent


def _requests(path: Path):
    """Only positions are indexed here. The model sees the reply at replay time."""
    pending, seen = set(), set()
    with path.open("rb") as stream:
        while line := stream.readline():
            record = json.loads(line)
            key = record["action_id"]
            if record["kind"] == "request" and key not in seen:
                seen.add(key)
                pending.add(key)
            elif record["kind"] == "result" and key in pending:
                pending.remove(key)
                yield key, stream.tell() - len(line), len(line)
            else:
                raise ValueError("duplicate or unbound outbox event")
    if pending:
        raise ValueError("incomplete outbox")


def _read_line(port, runtime, key, start, length):
    data = bytearray()
    for i in range(0, length, runtime.MAX):
        ticket = f"archive:{key}:{i}"
        size = min(runtime.MAX, length - i)
        request = runtime.pack(dict(id=ticket, source="outbox", offset=start + i, n=size))
        wire = port.execute(request)
        if port.execute(request) != wire:
            raise AssertionError("duplicate read changed the response")
        packet = json.loads(wire)
        if (packet["id"] != ticket or packet["status"] != "ok"
                or packet["request_hash"] != runtime.sha(request.encode())):
            raise ValueError("wrong source, changed file or unmatched receipt")
        chunk = bytes.fromhex(packet["data"])
        if len(chunk) != size:
            raise ValueError("partial read")
        data.extend(chunk)
    reply = json.loads(data)
    if reply["action_id"] != key or reply["kind"] != "result":
        raise ValueError("incorrect historical identity")
    return reply["raw_reply"]


def _payload(surplus, support):
    """Actual byte count with identical sorted-edge gap / unsigned LEB128 encoding."""
    previous = -1
    size = 0
    for index, edge in enumerate(sorted(support)):
        value = surplus[edge]
        if value > 0:
            for number in (index - previous, value):
                size += (number.bit_length() + 6) // 7
            previous = index
    return size


def _check(memory, counts, coarse):
    observed = memory.counts()
    if observed != counts:
        raise AssertionError("changed transition counts")
    projected = Counter()
    for (u, mark, v), count in observed.items():
        projected[u[-1:], mark, v[-1:]] += count
    if projected != coarse:
        raise AssertionError("projection and learning failed to commute")


def _revise(prior, total):
    """Compile the changed question after the first competing continuation.

    Entrance bins are earlier occurrences of this context vs all other events.
    One real addition contributes 1/total to the denominator in both bins.
    Only the missing functional is read back from the conserved walk.
    """
    old = Frame.compile({"same": Reading(np.array([[1, 1], [0, 0]]), False)})
    w = 1 / total
    updated = Frame.compile({"same": Reading(np.array([[1 + w, 1], [w, 0]]), False)})
    change = old.transfer(updated)
    if old.basis.shape[1] != 1 or change.missing.shape[1] != 1:
        raise AssertionError("the changed use must open one missing direction")
    recovered = np.array([prior, total - prior]) @ change.missing / total
    new_state = change.apply(np.ones(1), recovered)
    return float(updated.on_mark(new_state, "same")[0])


def replay(path: Path, runtime) -> dict:
    # Audit-only controls. They never feed a count into the carrier.
    counts, coarse = Counter(), Counter()
    successors = defaultdict(Counter)
    unique_next = {}
    memory = WalkCurrent(())
    corrections = []
    max_error = 0.0
    events = steps = byte_count = changed = 0
    with TemporaryDirectory() as folder:
        port = runtime.Port(Path(folder) / "port.db")
        try:
            digest = port.register("outbox", path)
            for key, start, length in _requests(path):
                reply = _read_line(port, runtime, key, start, length)
                events += 1
                byte_count += len(reply.encode("utf8"))
                words = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", reply.casefold())
                for word in words + [""]:
                    u = memory.cursor
                    v = (u + (word,))[-2:] if word else ()
                    # Derived solely from the current graph's support, without a frequency.
                    earlier = unique_next.setdefault(u, word)
                    contrast = earlier is not None and word != earlier
                    if contrast:
                        prior = memory.read(lambda edge: int(edge[0] == u))
                        revised = _revise(prior, steps)
                        unique_next[u] = None
                        if prior != successors[u][earlier]:
                            raise AssertionError("lost old weight before revision")
                    memory.advance(word, v)
                    if contrast:
                        expected = successors[u][earlier] / (sum(successors[u].values()) + 1)
                        max_error = max(max_error, abs(revised - expected))
                        if max_error > 1e-9:
                            raise AssertionError("edited forecast disagrees with the new current")
                        if prior > 1:
                            mass = memory.read(lambda edge: int(edge[0] == u))
                            joint = memory.read(lambda edge: int(edge[:2] == (u, earlier)))
                            if (joint, mass) != (prior, prior + 1):
                                raise AssertionError("incorrect response to counterevidence")
                            corrections.append((prior, steps, key, u, earlier, word))
                    counts[u, word, v] += 1
                    coarse[u[-1:], word, v[-1:]] += 1
                    successors[u][word] += 1
                    steps += 1
                _check(memory, counts, coarse)
                # Priority depends only on public topology, never on the erased counts.
                degree = Counter(x for u, _, v in memory.support for x in (u, v))
                old = memory.tree
                memory.rebase(lambda e: (-min(degree[e[0]], degree[e[2]]), e))
                changed += len(old - memory.tree)
                _check(memory, counts, coarse)
            reads = port.c.execute("SELECT COUNT(*) FROM receipt").fetchone()[0]
        finally:
            port.c.close()
    if not events or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("empty or changed outbox")
    sample = None
    if corrections:
        prior, step, key, u, old, new = max(corrections, key=lambda x: x[0])
        sample = dict(event=key, step=step + 1, context=u, earlier=old, new=new,
                      old_weight=prior, corrected=str(Fraction(prior, prior + 1)),
                      unit_weight_control="1/2")
    raw = Counter({e: k - 1 for e, k in counts.items() if k > 1})
    return dict(sha256=digest, historical_replies=events, reply_bytes=byte_count,
                port_chunks=reads, verified_duplicate_reads=reads, transitions=steps,
                contexts=len(memory.vertices), distinct_edges=len(counts),
                coarse_edges=len(coarse), free_chord_slots=len(counts) - len(memory.tree),
                full_nondefault=len(raw), chord_nondefault=len(memory.surplus),
                full_payload_bytes=_payload(raw, memory.support),
                chord_payload_bytes=_payload(memory.surplus, memory.support - memory.tree),
                rebase_exchanges=changed, snapshots_verified=2 * events,
                expanded_rows=sum(value is None for value in unique_next.values()),
                transferred_readout_max_error=max_error,
                repeated_singleton_contradictions=len(corrections), example=sample)
