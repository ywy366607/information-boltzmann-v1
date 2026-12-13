"""Check delayed use against V21.34/35 issued histories and raw document bytes.

Run from repo root: python -B -m scripts.witness.use_time_report --output FILE
This is a matched-history replay, not a replacement for the SQLite tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .use_time import (D, H, SHIFTS, THRESHOLD, Envelope, Packet, bits,
                       compile_relation, decide, key, recover)

ARCHIVE = Path(__file__).resolve().parents[2] / "lean" / "纯粹数学模型" / "解压"
TOL = 3e-11


def module(version):
    (result,) = (ARCHIVE / version).glob("*/research/*")
    return result


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_files(new):
    if new:
        root = module("V21.34") / "sources"
        return {"contract": root / "organization.md", "history": root / "organization_discussion.txt"}
    return {"contract": module("V21.9") / "FINAL_CONTRACT.zh.md",
            "history": module("V21.28") / "README.zh.md"}


def provenance():
    meta = {}
    for version in ("V21.34", "V21.35"):
        directory = module(version)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if isinstance(manifest, list):
            manifest = {r["path"]: r for r in manifest}
        for path, record in manifest.items():
            raw = (directory / path).read_bytes()
            assert len(raw) == record["bytes"] and digest(raw) == record["sha256"]
        dep, absent = {}, []
        for line in (directory / "dependencies.sha256").read_text(encoding="utf-8").splitlines():
            expected, name = line.split(maxsplit=1)
            if name.startswith("../"):
                _, sub, filename = name.split("/", 2)
                found = list(ARCHIVE.glob(f"*/*/research/{sub}/{filename}"))
            else:
                found = [directory / name]
            if not found:
                absent.append(name)
                continue
            assert any(digest(f.read_bytes()) == expected for f in found), name
            dep[name] = expected
        meta[version] = dict(files=len(manifest)+1, verified_dependencies=dep, absent=absent,
                             manifest=digest((directory / "manifest.json").read_bytes()))
    return meta


def read_trace(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def contract(x, k):
    return (2/H) * np.einsum("...hij,hj->...i", x, k)


class Reference:
    """Independent full matrix recurrence. No values passed to the candidate."""
    def __init__(self):
        self.s = np.zeros((H, D, D))
        self.j = np.zeros((2, H, D, D))
        self.shifted = np.zeros((len(SHIFTS), H, D, D))

    def advance(self, packet):
        # Dense, uncompiled recurrence. Each shift has its own state path.
        a, b = packet.gates()
        shifted = 1/(1+np.exp(-(np.log(.995/.005) + packet.theta[0] + SHIFTS)))
        for byte, k in zip(packet.data, packet.keys()):
            K = np.einsum("hi,hj->hij", k, k)
            V = np.einsum("i,hj->hij", 2*bits(byte)-1, k)
            A = a*(np.eye(D)-b*K)
            B = b*V
            dA = np.stack([a*(1-a)*(np.eye(D)-b*K), -a*b*(1-b)*K])
            self.j = self.j @ A + self.s @ dA
            self.j[1] += b*(1-b)*V
            self.s = self.s @ A + B
            self.shifted = self.shifted @ (shifted[:, None, None, None]*(np.eye(D)-b*K)) + B


def advance_state(s, packet):
    """Only the primal state is live. No derivative updates here."""
    a, b = packet.gates()
    for byte, k in zip(packet.data, packet.keys()):
        sk = np.sum(s*k[:, None, :], axis=-1)
        v = 2*bits(byte)-1
        s = a*(s-b*sk[:, :, None]*k[:, None, :]) + b*v[None, :, None]*k[:, None, :]
    return s


def issued(q, s, theta, history, law):
    assert q["version"] == len(history)
    query = key(q["source"], q["prev"])
    logits = contract(s, query)
    pred = 1/(1+np.exp(-logits))
    # Every value used here is public at issue. History is append-only.
    return (q, theta.copy(), query, np.log(pred) - np.log1p(-pred), pred, law)


def totals_unique(rows):
    return {k: sum(r.get(k, 0) for r in rows) for k in sorted(set().union(*rows))}


def loss(scores, target):
    return np.sum(np.logaddexp(0, scores) - scores*target, axis=-1)


def replay(path, mode, *, keep=False):
    rows = read_trace(path)["rows"]
    new = path.name.startswith("new_")
    raw = {s: p.read_bytes() for s, p in source_files(new).items()}
    clock = 0
    theta, s = np.zeros(2), np.zeros((H, D, D))
    dense = Reference()
    cursor = {name: (0, -1) for name in raw}
    tickets = sorted(rows, key=lambda x: int(x["ticket"].split(":")[1]))
    history, buffer, pending = [], {}, {}
    errors, counts, examples = Counter(), Counter(), []
    # V34 shadow uses the analytic relation. V35 consumes only previously
    # installed certificates, with actual cold/cut arms left uncompiled.
    law = compile_relation((1, -1, 0)) if mode == "34" else None
    envs = [Envelope()]
    gates = mode == "34" and path.name.endswith("_local.json.gz")
    top = None
    details = []

    def check(name, got, expected):
        err = float(np.max(np.abs(np.asarray(got) - np.asarray(expected)), initial=0.))
        if not np.isfinite(err) or err > TOL:
            raise AssertionError((path.name, clock, name, err))
        errors[name] = max(errors[name], err)

    for row in rows:
        # A batch can be issued before either receipt arrives. Never borrow
        # the state at arrival, even when the requested version is stale.
        while clock < len(tickets) and tickets[clock]["request"]["version"] == counts["receipts"]:
            q = tickets[clock]["request"]
            clock += 1
            assert q["id"] == f"body:{clock}" and len(history) == counts["receipts"]
            assert (q["offset"], q["prev"]) == cursor[q["source"]]
            assert q["id"] not in pending
            frozen = issued(q, s, theta, history, law)
            pending[q["id"]] = (frozen, contract(dense.j, frozen[2]), contract(dense.shifted, frozen[2]))
        t = row["ticket"]
        (q, th, query, logits, pred, used), direct, edit_ref = pending.pop(t)
        c, reply, grow = row["credit"], row["reply"], row["growth"]
        assert c["ticket"] == t == reply["id"] and reply["status"] == "ok" and q == row["request"]
        assert c["source_version"] == q["version"] and c["settle_version"] == counts["receipts"]+1
        packed = json.dumps(q, sort_keys=True, separators=(",", ":")).encode()
        assert digest(packed) == reply["request_hash"]
        src, start = q["source"], q["offset"]
        data = bytes.fromhex(reply["data"])
        assert data == raw[src][start:start+q["n"]] and data
        check("issued_probability", pred, row["pred"])
        check("before", theta, json.loads(c["theta_before"]))
        target = bits(data[0])
        residual = pred-target
        n = q["version"]
        # Select exactly the prefix that existed before the request.
        prior = history[:n]
        jac, alternatives, rem = recover(prior, query, logits, used)
        grad = jac @ residual
        check("zero_initial_read", rem, 0.)
        check("jacobian", jac, direct)
        check("alpha_original", grad[0], row["oracle_alpha"])
        counts["receipts"] += 1
        counts["source_bytes"] += len(data)
        counts["prefix_bytes"] += n*8
        if used is not None:
            check("finite_logits", alternatives, edit_ref)
            counts["certified_reads"] += 1
        if mode == "35" and used is not None and n and n == counts["receipts"]-1:
            # Score the finite alternatives only on a *single observed*
            # first byte. No alternate world outcome is substituted.
            tangent = logits[None, :] + SHIFTS[:, None]*jac[0]
            real, linear = loss(alternatives, target), loss(tangent, target)
            best, approx = int(real.argmin()), int(linear.argmin())
            counts["eligible_previews"] += 1
            counts["queries_shared"] += n*8
            counts["reordered"] += int(real[approx] - real[best] > 1e-10)
            counts["wrong_sign"] += int(np.any((real-real[3])*(linear-linear[3]) < -1e-14))
            item = dict(ticket=t, size=n*8, linear_shift=float(SHIFTS[approx]),
                        exact_shift=float(SHIFTS[best]), regret=float(real[approx]-real[best]),
                        nll=real.tolist(), linear_nll=linear.tolist())
            if top is None or item["regret"] > top["regret"]:
                top = item
            if keep:
                details.append(item)
        if gates and grow.get("signal") is not None:
            assert len(prior)+1 == len(envs)
            counts["gates"] += 1
            missed = abs(grow["signal"]) < THRESHOLD <= abs(row["oracle_alpha"])
            counts["old_misses"] += int(missed)
            length = 8*n
            counts["all_prefixes"] += length
            expected = "large" if abs(row["oracle_alpha"]) >= THRESHOLD else "small"
            def audit_cut(i, m, u, z):
                mid, rad = envs[i].interval(m, u, z, residual)
                check("interval_excess", max(0., abs(mid-grad[0])-rad), 0.)
                counts["intervals"] += 1
            recover(prior, query, logits, used, check=audit_cut)
            for centered in (False, True):
                name = "centered" if centered else "plain"
                answer, work, mid, rad = decide(prior, envs, query, logits, residual, used, centered=centered)
                assert answer == expected
                counts[name+"_bytes"] += work
                counts[name+"_early"] += int(work < length)
                counts[name+"_large"] += int(answer == "large")
                if centered and missed and len(examples) < 1:
                    examples.append(dict(ticket=t, prefix=length, inspected=work, signal=grow["signal"],
                                         exact=grad[0], center=mid, radius=rad))
                if keep and centered:
                    details.append(dict(ticket=t, prefix=length, inspected=work, signal=grow["signal"],
                                        exact=grad[0], center=mid, radius=rad, decision=answer))
        # V34 used its own eligibility policy. Compare the published action
        # using exactly that policy mask, never feed the diagnostic into it.
        if mode == "34" and row["report"]["mode"] == "rank1" and grow["reason"] != "recovered":
            grad[0] = 0.
        check("settled_gradient", grad, json.loads(c["grad"]))
        candidate = np.clip(theta-.2*np.clip(grad, -1, 1), -2., 2.)
        if n != counts["receipts"]-1:
            reason = "stale"
        else:
            reason = "zero" if np.array_equal(theta, candidate) else "edit"
            theta = candidate
        assert reason == c["reason"]
        counts[reason] += 1
        check("after", theta, json.loads(c["theta_after"]))
        check("report", theta, row["report"]["theta"])
        cursor[src] = start+len(data), data[-1]
        if mode == "35" and row["report"]["compiler"]["arm"] == "auto":
            installed = row["report"]["compiler"]["rule"]
            if installed is not None:
                law = compile_relation(tuple(installed["0"]))
        buffer[int(t.split(":")[1])] = Packet(src, q["prev"], data, tuple(th))
        while len(history)+1 in buffer:
            packet = buffer.pop(len(history)+1)
            s = advance_state(s, packet)
            dense.advance(packet)
            check("state_at_sealed_prefix", s, dense.s)
            if gates:
                envs.append(envs[-1].push(packet, law))
            history.append(packet)
    assert not buffer and not pending and len(history) == clock == len(rows)
    return dict(path=path.name, sha256=digest(path.read_bytes()), counts=dict(counts),
                max_errors=dict(errors), example=examples, largest_regret=top, details=details)


def generate(keep=False):
    results = {"sources": provenance(), "shifts": SHIFTS.tolist(), "threshold": THRESHOLD,
               "certificate": asdict(compile_relation((1,-1,0)))}
    for v in ("34", "35"):
        items = [replay(p, v, keep=keep) for p in sorted(module("V21."+v).glob("*.json.gz"))]
        stats = totals_unique([i["counts"] for i in items])
        errs = {k: max(i["max_errors"].get(k, 0.) for i in items)
                for k in set().union(*(i["max_errors"] for i in items))}
        assert len(items) == (20 if v == "34" else 12)
        assert stats["receipts"] == (1248 if v == "34" else 576)
        if v == "34":
            assert stats["old_misses"] == 111 and stats["gates"] == 176
        print(v, stats, errs, flush=True)
        results[v] = dict(flows=items, counts=stats, max_errors=errs)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = generate(keep=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True,
                                      allow_nan=False)+"\n", encoding="utf-8")
