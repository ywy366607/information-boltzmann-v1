"""How much of a response family is needed to choose one finite edit?

No decision sees the held-out outcome before issue. Menu scores for all
possible bytes are an offline audit, never a source of training data.
"""
from __future__ import annotations

import json
from collections import Counter
import numpy as np

from .use_time import Relation, H, D, SHIFTS, bits, compile_relation, key, recover
from .use_time_report import (Packet, advance_state, contract, digest, loss, module,
                              read_trace)

RADIUS = float(np.max(np.abs(1 - np.exp(-SHIFTS))))
DEGREE = 18
OUTCOMES = np.array([bits(y) for y in range(256)])


def freeze_menu(poly, bound, alternatives):
    """Issue-time specialization. Includes an exact fallback for close rankings."""
    levels, actions = certify(poly, bound)
    if np.any(levels < 0):
        scores = np.logaddexp(0, alternatives).sum(1)[None, :] - OUTCOMES @ alternatives.T
        actions[levels < 0] = scores[levels < 0].argmin(1)
    if len(alternatives) != 7 or np.any((actions < 0) | (actions > 6)):
        raise ValueError("expected seven edits")
    code = sum(int(a) << (3*i) for i, a in enumerate(actions))
    return code.to_bytes(96, "little"), levels


def select(blob, outcome):
    if len(blob) != 96 or not 0 <= outcome <= 255:
        raise ValueError("malformed menu or outcome")
    which = (int.from_bytes(blob, "little") >> (3*outcome)) & 7
    if which == 7:
        raise ValueError("unassigned edit")
    return which


def freeze_two(poly, bound):
    # Existing issue logits are common side information.
    return np.array([*poly[1], *poly[2], bound[2]], dtype="<f8").tobytes()


def resolve_two(blob, logits, outcome):
    coeff = np.frombuffer(blob, dtype="<f8")
    if coeff.shape != (2*D+1,):
        raise ValueError("invalid second-order record")
    t = (1-np.exp(-SHIFTS))/RADIUS
    scores = loss(logits + t[:, None]*coeff[:D] + (t*t)[:, None]*coeff[D:2*D], bits(outcome))
    width = coeff[-1]*np.abs(t)**3 + 2e-11
    k = int(scores.argmin())
    lower = scores - width
    lower[k] = np.inf
    return k if scores[k]+width[k] < lower.min() else None


def coefficients(history, query, law: Relation, radius=RADIUS, order=DEGREE):
    """Contract writes once. Return coefficients scaled to |t| <= 1
    and a uniform L1 bound for each omitted positive tail.
    """
    z = query.copy()
    h, tail = np.zeros(order+1), np.zeros(order+1)
    h[0] = 1.
    poly, bound = np.zeros((order+1, D)), np.zeros(order+1)
    for packet in reversed(history):
        a, b = packet.gates()
        f = radius*law.rate(a, b)
        if not 0 <= f < 1:
            raise ValueError("outside absolute convergence range")
        for byte, k in zip(reversed(packet.data), reversed(packet.keys())):
            kz = (k*z).sum(1)
            term = (2/H)*b*kz.sum()*(2*bits(byte)-1)
            poly += h[:, None]*term
            bound += np.abs(term).sum()*tail
            # H' = H/(1-ft). Update increasing degrees, always using
            # the newly updated previous coefficient. No subtraction
            # of two almost equal totals for tiny tails.
            tail[0] = (tail[0]+f*h[0])/(1-f)
            for j in range(1, order+1):
                h[j] += f*h[j-1]
                tail[j] += f*tail[j-1]
            z = a*(z-b*kz[:, None]*k)
    return poly, bound


def certify(poly, bound, shifts=SHIFTS, radius=RADIUS, outcomes=OUTCOMES):
    """Minimum sufficient order under this bound, not an intrinsic rank.
    Verifying 256 possibilities gives an issue-time worst-case comparison.
    """
    t = (1-np.exp(-shifts))/radius
    if np.abs(t).max() > 1+1e-14:
        raise ValueError("shift outside certified range")
    logits = np.zeros((len(t), D))
    n = len(outcomes)
    winner = np.full(n, -1, dtype=int)
    levels = np.full(n, -1, dtype=int)
    ix = np.arange(n)
    for j, coeff in enumerate(poly):
        logits += (t**j)[:, None]*coeff
        # A logit L1 error bounds Bernoulli NLL error for every byte.
        width = bound[j]*np.abs(t)**(j+1) + 2e-11
        nll = np.logaddexp(0, logits).sum(1)[None, :] - outcomes @ logits.T
        best = np.argmin(nll, axis=1)
        upper = nll[ix, best]+width[best]
        lower = nll-width
        lower[ix, best] = np.inf
        ok = (upper < lower.min(1)) & (levels < 0)
        levels[ok], winner[ok] = j, best[ok]
        if np.all(levels >= 0):
            break
    return levels, winner


def audit_menu(path):
    rows = read_trace(path)["rows"]
    source = sorted(rows, key=lambda row: int(row["ticket"].split(":")[1]))
    s = np.zeros((H, D, D))
    history, pending, stack = [], {}, {}
    theta, law, issued = np.zeros(2), None, 0
    costs, by_order, worst_order = Counter(), Counter(), Counter()
    previous = None
    detail = []
    for version, row in enumerate(rows):
        while issued < len(source) and source[issued]["request"]["version"] == version:
            req = source[issued]["request"]
            assert len(history) == version
            issued += 1
            k = key(req["source"], req["prev"])
            # The following working objects are made before the receipt.
            # Both the polynomial and independent dense comparison depend
            # only on the issue prefix. A later receipt selects a test.
            work = None
            if law and version:
                poly, bound = coefficients(history, k, law)
                jac, exact, rem = recover(history, k, contract(s, k), law)
                assert np.max(np.abs(rem)) < 3e-11
                assert np.max(np.abs(poly[1]/RADIUS-jac[0])) < 3e-11
                blob, levels = freeze_menu(poly, bound, exact)
                # Separate low-order execution. High-order audit results and
                # exact alternatives are not inputs to the short record.
                two = freeze_two(*coefficients(history, k, law, order=2))
                initial = contract(s, k)
                p = 1/(1+np.exp(-initial))
                work = (poly, bound, levels, blob, exact, jac, two, np.log(p)-np.log1p(-p))
            pending[req["id"]] = (theta.copy(), work)
        q = row["request"]
        th, work = pending.pop(q["id"])
        data = bytes.fromhex(row["reply"]["data"])
        assert np.max(np.abs(theta-json.loads(row["credit"]["theta_before"]))) < 3e-11
        if work is not None and q["version"] == version:
            poly, bound, levels, blob, exact, jac, two, initial = work
            actions = np.array([select(blob, y) for y in range(256)])
            t = (1-np.exp(-SHIFTS))/RADIUS
            partial = np.zeros_like(exact)
            for j, coeff in enumerate(poly):
                partial += (t**j)[:, None]*coeff
                excess = np.abs(partial-exact).sum(1) - bound[j]*np.abs(t)**(j+1)
                assert excess.max() < 2e-11
            oracle = np.logaddexp(0, exact).sum(1)[None, :] - OUTCOMES @ exact.T
            answer = oracle.argmin(1)
            assert np.all(actions == answer)
            costs["tests"] += len(levels)
            costs["unresolved"] += int((levels < 0).sum())
            y = data[0]
            # Physically decode both frozen forms. If the short expression
            # cannot certify a winner, pay for a second read of that prefix.
            hybrid = resolve_two(two, initial, y)
            costs["packed_bytes"] += len(blob)
            costs["two_bytes"] += len(two)
            costs["dense_extra_bytes"] += (len(SHIFTS)-1)*D*8
            costs["prefix_bytes"] += sum(len(p.data) for p in history)
            reopen = hybrid is None
            if reopen:
                k = key(q["source"], q["prev"])
                _, recovered, _ = recover(history, k, initial, law)
                hybrid = int(loss(recovered, bits(y)).argmin())
                costs["reopens"] += 1
                costs["reopened_prefix_bytes"] += sum(len(p.data) for p in history)
            assert hybrid == select(blob, y)
            after = int(levels[y]) if levels[y] >= 0 else DEGREE+1
            before = int(levels.max()) if min(levels) >= 0 else DEGREE+1
            by_order[after] += 1
            worst_order[before] += 1
            costs["lower_order"] += int(after < before)
            costs["orders_before"] += before
            costs["orders_after"] += after
            costs["post_at_most_two"] += int(after <= 2)
            costs["post_under_six"] += int(after < 6)
            costs["pre_under_six"] += int(before < 6)
            costs["count"] += 1
            # Previous selected shift vs this issue's newly observed outcome.
            # Frozen-history score, not a second optimizer or modified stream.
            linear = poly[0][None, :] + SHIFTS[:, None]*jac[0]
            best_linear = int(loss(linear, bits(y)).argmin())
            base = int(np.flatnonzero(SHIFTS == 0)[0])
            if previous is not None:
                old, linear_old = previous
                costs["next"] += 1
                costs["next_changes"] += int(old != linear_old)
                costs["next_gain"] += float(oracle[y, base]-oracle[y, old])
                costs["next_linear_policy_gain"] += float(oracle[y, base]-oracle[y, linear_old])
            costs["same_gain"] += float(oracle[y, base]-oracle[y, answer[y]])
            previous = (select(blob, y), best_linear)
            detail.append(dict(ticket=q["id"], before=before, after=after, reopen=reopen,
                               exact=float(SHIFTS[answer[y]]), linear=float(SHIFTS[best_linear]),
                               lower_than_all=bool(after < before)))
        stack[int(q["id"].split(":")[1])] = Packet(q["source"], q["prev"], data, tuple(th))
        while len(history)+1 in stack:
            packet = stack.pop(len(history)+1)
            history.append(packet)
            s = advance_state(s, packet)
        theta = np.array(row["report"]["theta"])  # now public
        rule = row["report"]["compiler"]["rule"]
        if rule:
            law = compile_relation(tuple(rule["0"]))
    assert not pending and not stack
    return dict(path=path.name, sha256=digest(path.read_bytes()), costs=dict(costs),
                orders=dict(by_order), worst=dict(worst_order), tickets=detail)


def report():
    samples = [audit_menu(p) for p in sorted(module("V21.35").glob("*_auto.json.gz"))]
    total, before, after = Counter(), Counter(), Counter()
    for row in samples:
        total.update(row["costs"])
        before.update(row["worst"])
        after.update(row["orders"])
    assert len(samples) == 4 and total["count"] == 140
    return dict(shift=SHIFTS.tolist(), radius=RADIUS, degree=DEGREE, total=dict(total),
                worst_histogram=dict(before), actual_histogram=dict(after), samples=samples)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    payload = report()
    print(payload["total"], payload["worst_histogram"], payload["actual_histogram"])
    ap.parse_args().output.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                                allow_nan=False)+"\n", encoding="utf-8")
