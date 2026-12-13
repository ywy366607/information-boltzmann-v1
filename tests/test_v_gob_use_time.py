"""Numerical checks on archived V21.34/35 file histories. No capability claims."""
from pathlib import Path
import json

import numpy as np
import pytest

from scripts.witness.use_time import (Envelope, Packet, SHIFTS, bits, compile_relation,
                                      decide, key, recover)
from scripts.witness.use_time_report import (Reference, contract, module, provenance,
                                             read_trace, replay)
from scripts.witness.use_time_menu import (coefficients, freeze_menu, freeze_two,
                                          loss, resolve_two, select, OUTCOMES)

ROOT = Path(__file__).resolve().parents[1]


def historical():
    rows = read_trace(module("V21.35") / "new_sequential_auto.json.gz")["rows"]
    ticket = rows[14]
    packets = [Packet(x["request"]["source"], x["request"]["prev"],
                      bytes.fromhex(x["reply"]["data"]), tuple(json.loads(x["credit"]["theta_before"])))
               for x in rows[:14]]
    q = ticket["request"]
    return packets, key(q["source"], q["prev"]), int(ticket["reply"]["data"][:2], 16)


def test_declared_model_and_spurious_laws():
    assert set(provenance()) == {"V21.34", "V21.35"}
    law = compile_relation((1,-1,0))
    assert law.polynomials[1] == "2*a**2 - 3*a + 1"
    for c, d in [((0,1,0),0), ((0,0,0),1), ((1,0,-1),1)]:
        with pytest.raises(ValueError):
            compile_relation(c, d)


def test_reverse_compiled_and_uncompiled_exact_against_all_shifts():
    history, k, y = historical()
    dense = Reference()
    for pkt in history:
        dense.advance(pkt)
    initial = contract(dense.s, k)
    fast, previews, remainder = recover(history, k, initial, compile_relation((1,-1,0)))
    generic, _, _ = recover(history, k, initial, None)
    np.testing.assert_allclose(fast, generic, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fast, contract(dense.j, k), atol=1e-12, rtol=0)
    np.testing.assert_allclose(previews, contract(dense.shifted, k), atol=1e-12, rtol=0)
    assert np.max(np.abs(remainder)) < 1e-12
    true = loss(previews, bits(y))
    approx = loss(initial + SHIFTS[:, None]*fast[0], bits(y))
    assert SHIFTS[true.argmin()] == -.5 and SHIFTS[approx.argmin()] == 0.
    assert true[0] < true[3] and approx[0] > approx[3]


def test_decoding_requires_only_authorized_record():
    history, k, _ = historical()
    law = compile_relation((1,-1,0))
    dense = Reference()
    for pkt in history:
        dense.advance(pkt)
    initial = contract(dense.s, k)
    scores = contract(dense.shifted, k)
    table, _ = freeze_menu(*coefficients(history, k, law), scores)
    two = freeze_two(*coefficients(history, k, law, order=2))
    assert len(table) == 96 and len(two) == 136
    for byte, target in enumerate(OUTCOMES):
        oracle = int(loss(scores, target).argmin())
        assert select(table, byte) == oracle
        assert resolve_two(two, initial, byte) in (oracle, None)
    with pytest.raises(ValueError):
        select(table[:-1], 0)
    with pytest.raises(ValueError):
        select(table, 256)


def test_every_prefix_interval_against_independent_history():
    history, k, y = historical()
    law = compile_relation((1,-1,0))
    dense, envelope = Reference(), [Envelope()]
    for pkt in history:
        dense.advance(pkt)
        envelope.append(envelope[-1].push(pkt, law))
    m = contract(dense.s, k)
    r = 1/(1+np.exp(-m)) - bits(y)
    true = contract(dense.j, k)[0] @ r

    def verify(i, left, credit, z):
        for centered in (True, False):
            mid, radius = envelope[i].interval(left, credit, z, r, centered)
            assert abs(mid-true) <= radius+1e-12

    recover(history, k, m, law, check=verify)
    decision = decide(history, envelope, k, m, r, law)
    assert decision[0] == ("large" if abs(true) >= .003 else "small")
    with pytest.raises(ValueError):
        decide(history, envelope[:-1], k, m, r, law)


def test_reverse_arrivals_do_not_rewrite_earlier_tickets():
    result = replay(module("V21.35")/"history_reverse_auto.json.gz", "35")
    assert result["counts"]["stale"] == 24
    assert result["counts"]["eligible_previews"] == 23
    assert result["counts"]["certified_reads"] == 46
    assert max(result["max_errors"].values()) < 3e-11


def test_published_counterexamples_and_payments():
    def published(name):
        return json.loads((ROOT / ("results/published/v_gob_use_"+name+"_20261212.json")).read_bytes())
    data = published("time")
    old = data["34"]["counts"]
    assert old["gates"] == 176 and old["old_misses"] == 111
    assert old["centered_bytes"] < old["plain_bytes"] < old["all_prefixes"]
    assert data["35"]["counts"]["wrong_sign"] > 0
    menu = published("menu")
    assert menu["total"]["tests"] == 35840 and not menu["total"]["unresolved"]
    assert menu["total"]["same_gain"] > 0 > menu["total"]["next_gain"]
    assert sum(d["reopen"] for s in menu["samples"] for d in s["tickets"]) == menu["total"]["reopens"]
    assert 0 < menu["total"]["reopens"] < menu["total"]["count"]
