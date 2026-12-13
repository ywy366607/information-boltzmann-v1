"""V20.6-style deletion at the first read downstream of V21.35's frozen write.

The archive has two schedules, with one or two simultaneous issue tickets.
Only the first eligible prediction per issue batch is scored. Never use a
stale receipt to select an edit. All branches see the same external bytes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .use_time import D, H, Packet, SHIFTS, bits, compile_relation, key, recover
from .use_time_report import advance_state, contract, digest, loss, module, read_trace


@dataclass
class Issue:
    ticket: str
    version: int
    before: np.ndarray
    after: np.ndarray
    state: np.ndarray
    k: np.ndarray
    logits: np.ndarray
    target: np.ndarray
    packets: list[Packet]
    menu: np.ndarray | None
    choice: int | None


def issued_batches(path):
    """Reconstruct in issue order. The original prequential eligibility and
    proof activation are checked against the settlement order in the file.
    """
    rows = read_trace(path)["rows"]
    theta = np.zeros(2)
    state = np.zeros((H, D, D))
    law, history = None, []
    for version, seq in groupby(rows, key=lambda r: r["request"]["version"]):
        group = list(seq)
        primary = group[0]
        c = primary["credit"]
        assert version == len(history) == c["settle_version"]-1
        assert c["reason"] in ("zero", "edit")
        assert all(x["credit"]["reason"] == "stale" for x in group[1:])
        for i, x in enumerate(group):
            q = x["request"]
            assert x["credit"]["settle_version"] == version+i+1
            assert x["ticket"] == q["id"] == x["reply"]["id"]
            p = 1/(1+np.exp(-contract(state, key(q["source"], q["prev"]))))
            np.testing.assert_allclose(x["pred"], p, atol=3e-11, rtol=0)
        q = primary["request"]
        k = key(q["source"], q["prev"])
        logits = contract(state, k)
        np.testing.assert_allclose(theta, json.loads(c["theta_before"]), atol=3e-11, rtol=0)
        menu = None
        # No outcome is used to construct this family's predictions.
        if law is not None:
            _, menu, rem = recover(history, k, logits, law)
            assert np.max(np.abs(rem)) < 3e-11
        target = bits(bytes.fromhex(primary["reply"]["data"])[0])
        choice = int(loss(menu, target).argmin()) if menu is not None else None
        after = np.array(json.loads(c["theta_after"]))
        np.testing.assert_allclose(after, np.clip(theta-.2*np.clip(json.loads(c["grad"]),-1,1),-2,2),
                                   atol=3e-11, rtol=0)
        packets = []
        for x in sorted(group, key=lambda r: int(r["ticket"].split(":")[1])):
            q = x["request"]
            assert q["id"] == f"body:{len(history)+len(packets)+1}"
            packets.append(Packet(q["source"], q["prev"], bytes.fromhex(x["reply"]["data"]), tuple(theta)))
            np.testing.assert_allclose(after, x["report"]["theta"], atol=3e-11, rtol=0)
        yield Issue(primary["ticket"], version, theta, after, state, k, logits, target, packets, menu, choice)
        for packet in packets:
            state = advance_state(state, packet)
        history.extend(packets)
        theta = after
        law = compile_relation(tuple(group[-1]["report"]["compiler"]["rule"]["0"]))


def revalue(packets, query, base, shifts, law):
    """Contract only the suffix. The unresolved prefix read is carried in rem."""
    shifts = np.asarray(shifts, dtype=float)
    _, writes, rem = recover(packets, query, base, law, shifts)
    carry = np.ones(len(shifts))
    for packet in packets:
        a, _ = packet.gates()
        carry *= (1/(a+(1-a)*np.exp(-shifts)))**len(packet.data)
    return writes + carry[:, None]*rem


def direct(s, packets, query, alpha=0., beta=0.):
    """Independent direct edit. The factual pre-cut state is kept fixed."""
    for p in packets:
        moved = np.asarray(p.theta) + [alpha, beta]
        assert np.max(np.abs(moved)) <= 2.
        s = advance_state(s, replace(p, theta=tuple(moved)))
    return contract(s, query)


def audit(path):
    groups = [g for g in issued_batches(path) if g.menu is not None]
    law = compile_relation((1,-1,0))
    comparisons, next_gain, zero_signal, max_err = [], [], 0., 0.
    for i, src in enumerate(groups[:-1]):
        write = groups[i+1]
        np.testing.assert_allclose(src.after, write.before, atol=1e-12, rtol=0)
        assert write.version >= src.version + len(src.packets)
        # The old -0.03876 is a uniform retrospective intervention.
        next_gain.append(float(loss(write.logits, write.target) -
                               loss(write.menu[src.choice], write.target)))
        step = float(SHIFTS[src.choice])
        delta = revalue([], write.k, write.logits, [step], law)[0] - write.logits
        zero_signal = max(zero_signal, float(np.abs(delta).max()))
        if i+2 == len(groups):
            continue
        read = groups[i+2]
        assert read.version == write.version + len(write.packets)
        da, db = src.before-src.after
        shifts = (step, da, da+step)
        responses = revalue(write.packets, read.k, read.logits, shifts, law)
        for computed, shift in zip(responses, shifts):
            alt = direct(write.state, write.packets, read.k, alpha=shift)
            max_err = max(max_err, float(np.max(np.abs(alt-computed))))
        assert max_err < 3e-11
        original = float(loss(read.logits, read.target))
        # The chosen offset is *added* to the baseline schedule only in
        # eligible post-commit writes. Deletion removes the real update.
        post = original - float(loss(responses[0], read.target))
        past = original - float(loss(read.menu[src.choice], read.target))
        without_a = float(loss(responses[1], read.target))
        without_b = float(loss(direct(write.state, write.packets, read.k, beta=db), read.target))
        neither = float(loss(direct(write.state, write.packets, read.k, da, db), read.target))
        # Negative control: assign each OTHER recorded increment from the
        # same stream and source to this pre-update location. Every recorded
        # increment has unit total weight across the stratum. Offline only.
        stratum = [g for g in groups[:-2] if g.packets[-1].source == src.packets[-1].source]
        others = [g for g in stratum if g.ticket != src.ticket]
        assert others and src.ticket == f"body:{src.version+len(src.packets)}"
        swapped, swapped_beta = [], []
        for g in others:
            aa, bb = g.after-g.before
            z = direct(write.state, write.packets, read.k, da+aa, db+bb)
            swapped.append(neither-float(loss(z, read.target)))
            swapped_beta.append(without_b-float(loss(
                direct(write.state, write.packets, read.k, 0., db+bb), read.target)))
        # Same edit size and same beta as the native learner, replacing
        # only the alpha direction by that chosen on the previous receipt.
        match = abs(da)*np.sign(step)
        signed = float(loss(direct(write.state, write.packets, read.k, da+match),read.target))
        comparisons.append(dict(source=src.ticket, first_write=[write.version+1, read.version],
                                port=src.packets[-1].source, donors=len(others),
                                swapped=float(np.mean(swapped)), size_matched=without_a-signed,
                                swapped_beta=float(np.mean(swapped_beta)),
                                replace_alpha=without_a-float(loss(responses[2], read.target)),
                                same_direction=bool(np.sign(step)==np.sign(-da)),
                                next_issue=write.ticket, first_read=read.ticket, offset=step,
                                retrospective=past, prospective=post, native=neither-original,
                                alpha=without_a-original, beta=without_b-original,
                                interaction=without_a+without_b-neither-original))
    return dict(path=path.name, sha256=digest(path.read_bytes()), count=len(groups),
                next_pairs=len(next_gain), next_retrospective=sum(next_gain),
                next_max_change=zero_signal, first_read_pairs=len(comparisons),
                forward_max_error=max_err, comparisons=comparisons)


def aggregate(cases):
    rows = [x for case in cases for x in case["comparisons"]]
    inter = sum(i["interaction"] for i in rows)
    gains = {name: sum(x[name] for x in rows)
             for name in ("retrospective","prospective","native","alpha","beta","swapped",
                          "size_matched","swapped_beta","replace_alpha")}
    assert abs(gains["alpha"] + gains["beta"] - inter - gains["native"]) < 1e-12
    return dict(count=sum(c["count"] for c in cases), next_pairs=sum(c["next_pairs"] for c in cases),
                next_retrospective=sum(c["next_retrospective"] for c in cases),
                next_max_change=max(c["next_max_change"] for c in cases),
                forward_max_error=max(c["forward_max_error"] for c in cases),
                first_read_pairs=len(rows), gains=gains, interaction=inter,
                pairing=gains["native"]-gains["swapped"],
                swapped_evaluations=sum(x["donors"] for x in rows),
                same_direction=sum(x["same_direction"] for x in rows),
                sign_flips=sum(x["retrospective"]*x["prospective"] < 0 and
                               min(abs(x["retrospective"]),abs(x["prospective"])) > 1e-11 for x in rows),
                nonzero_offsets=sum(x["offset"] != 0 for x in rows),
                native_helped=sum(x["native"] > 1e-11 for x in rows),
                native_hurt=sum(x["native"] < -1e-11 for x in rows))


def report():
    cases = [audit(path) for path in sorted(module("V21.35").glob("*_auto.json.gz"))]
    summary = aggregate(cases)
    assert len(cases) == 4 and summary["count"] == 140
    assert abs(summary["next_retrospective"] + .038763774348674396) < 1e-11
    assert summary["next_max_change"] == 0
    return dict(summary=summary, streams={c["path"]: aggregate([c]) for c in cases}, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    payload = report()
    print(payload["summary"])
    for name, data in payload["streams"].items():
        print(name, data["gains"], data["sign_flips"])
    parser.parse_args().output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
                                         +"\n", encoding="utf-8")
