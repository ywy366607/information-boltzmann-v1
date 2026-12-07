"""Try protected native GDN state writes on genuine archived mother replies."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from scripts.ib_local.gdn_scoped_write import admitted_write, write_scope
from scripts.ib_local.single_gdn import SingleGDN, digest_file, reply_prefix
from scripts.ib_local.single_gdn_history import History
from scripts.run_single_gdn_life import outbox_pairs, record_action, record_reply


@dataclass(frozen=True)
class Probe:
    action: str
    final_input: torch.Tensor
    carry: torch.Tensor
    query: torch.Tensor
    matrix: torch.Tensor
    logits: torch.Tensor
    next_state: torch.Tensor
    reply: bytes


@torch.no_grad()
def prepare(life, case, offset, tail):
    response = case["reply"].encode("utf-8")
    prefix = reply_prefix(case["context"], case["endpoint"], case["expression"]) + response[:offset]
    _, carry = life.forward(prefix[:-1])
    final_input = life.ids(prefix[-1:])
    trace = {}

    def observe(matrix, query):
        trace.update(matrix=matrix.detach(), query=query[0].detach())
        return matrix

    logits, state, _ = life.model.predict_logits(final_input, carry, terminal_edit=observe)
    return Probe(case["identity"], final_input, carry, trace["query"], trace["matrix"],
                 logits, state, response[offset:offset+1+tail])


def response_gradient(life, probe):
    add = torch.zeros_like(probe.matrix, requires_grad=True)
    logits, _, _ = life.model.predict_logits(
        probe.final_input, probe.carry, terminal_edit=lambda matrix, _: matrix+add)
    error = F.cross_entropy(logits[0], life.ids(probe.reply[:1])[0])
    gradient, = torch.autograd.grad(error, add)
    return -torch.einsum("hkv,hk->hv", gradient[0], probe.query)


def next_read_key(life, probe):
    """Pull the next real read back to the previous native write coordinates."""
    layer = life.model.layers[-1]
    carry = probe.next_state
    matrix = carry[-1, :, :layer.matrix_size].reshape_as(probe.matrix)
    add = torch.zeros_like(matrix, requires_grad=True)
    packed = torch.cat(((matrix+add).flatten(1), carry[-1, :, layer.matrix_size:]), dim=-1)
    state = torch.cat((carry[:-1], packed.unsqueeze(0)))
    read = {}

    def capture(next_matrix, query):
        read["value"] = torch.einsum("bhk,bhk->", query, next_matrix[..., 0])
        return next_matrix

    _, _, diag = life.model.predict_logits(life.ids(probe.reply[:1]), state, terminal_edit=capture)
    last = life.model.num_layers-1
    correction = diag.get(f"l{last}_budget_correction_rms")
    if correction is not None and float(correction) > 1e-8:
        raise ValueError("capacity retraction is active on the protected continuation")
    gradient, = torch.autograd.grad(read["value"], add)
    # Away from admission the delta step acts on the key dimension with
    # the same map for every value column. One column gives the pullback.
    return gradient[0, :, :, 0]


@torch.no_grad()
def evaluate(life, probe, change):
    limit = life.model.layers[-1].content_budget

    def commit(matrix, _):
        candidate = admitted_write(matrix, change, limit)
        if candidate is None:
            raise ValueError("the scoped edit exceeds native capacity")
        return candidate

    if change is None:
        logits, state = probe.logits, probe.next_state
    else:
        logits, state, _ = life.model.predict_logits(probe.final_input, probe.carry, terminal_edit=commit)
    loss = F.cross_entropy(logits[0], life.ids(probe.reply[:1])[0])
    later, next_logits = None, None
    if len(probe.reply) > 1:
        next_logits, _ = life.forward(probe.reply[:-1], state)
        # Neither this suffix nor its labels participated in the write.
        later = float(F.cross_entropy(next_logits[0], life.ids(probe.reply[1:])[0]))
    return float(loss), later, logits, next_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True, help="the single-GDN checkpoint directory")
    parser.add_argument("--outbox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh output folder")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--write-budget", type=float, default=0.5)
    parser.add_argument("--protect-next", action="store_true")
    args = parser.parse_args()
    if args.write_budget <= 0:
        parser.error("write budget must be positive")
    if args.device.startswith("cuda"):
        from scripts.ib_local.gdn_fused import enable
        enable()
    args.output.mkdir()
    begun = time.monotonic()
    archive = (args.body / "history.sqlite").resolve()
    checkpoint = args.body / "body.pt"
    with closing(sqlite3.connect(archive.as_uri()+"?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(args.output / "history.sqlite")) as dst:
            src.backup(dst)
    with closing(History(args.output / "history.sqlite")) as history:
        life = SingleGDN.restore(checkpoint, history, device=args.device, chunk=128)
        life.model.requires_grad_(False)
        pairs = outbox_pairs(args.outbox, context_bytes=384)
        # Same old protected cases and target offsets across all methods.
        old = [prepare(life, case, 40, 5) for case in pairs[4:12]]
        targets = pairs[16:22]
        untouched = [prepare(life, case, 40, 0) for case in pairs[-8:]]
        keys = torch.stack([p.query for p in old])
        if args.protect_next:
            keys = torch.cat((keys, torch.stack([next_read_key(life, p) for p in old])))
        old_baselines = [evaluate(life, p, None) for p in old]
        untouched_baselines = [evaluate(life, p, None)[0] for p in untouched]
        trials = []
        for case in targets:
            new = prepare(life, case, 40, 16)
            sent = record_action(history, case)
            evidence = record_reply(history, case)
            scoped = write_scope(new.query, keys)
            plain = write_scope(new.query, keys[:0])
            direction = response_gradient(life, new)
            direction = F.normalize(direction.flatten(), dim=0).reshape_as(direction)
            direction = direction * scoped.available.to(direction.dtype).unsqueeze(-1)
            changes = [
                torch.einsum("hk,hv->hkv", arm.route, direction.double()).unsqueeze(0)
                for arm in (plain, scoped)
            ]
            costs = [float(change.norm()) for change in changes]
            step = min(1.0, args.write_budget / max(costs + [1e-30]))
            all_probes = [new, *old, *untouched]
            limit = life.model.layers[-1].content_budget
            for _ in range(16):
                if all(admitted_write(p.matrix, step*change, limit) is not None
                       for p in all_probes for change in changes):
                    break
                step /= 2
            else:
                step = 0.0
            base_first, base_later, _, _ = evaluate(life, new, None)
            result = dict(action=sent.identity, evidence=evidence.identity,
                          actual_target_byte=new.reply[0], initial_first_nll=base_first,
                          initial_later_nll=base_later, step=step,
                          free_fraction=scoped.free_fraction.tolist(),
                          protected_rank=scoped.rank.tolist(), arms={})
            for name, change, cost in zip(("unprotected", "scoped"), changes, costs):
                delta = step * change
                first, later, _, _ = evaluate(life, new, delta if step else None)
                readings = [evaluate(life, p, delta if step else None) for p in old]
                unrelated = [evaluate(life, p, delta if step else None)[0] for p in untouched]
                result["arms"][name] = dict(
                    first_nll=first, later_nll=later, edit_norm=cost*step, unit_edit_norm=cost,
                    protected_first_logit_max=max(float((row[2]-base[2]).abs().max())
                                                  for row, base in zip(readings, old_baselines)),
                    protected_next_logit_max=max(float((row[3][:, 0]-base[3][:, 0]).abs().max())
                                                 for row, base in zip(readings, old_baselines)),
                    protected_later_nll_max=max(abs(row[1]-base[1])
                                                for row, base in zip(readings, old_baselines)),
                    untouched_mean_first_nll_delta=sum(v-b for v, b in zip(unrelated, untouched_baselines))
                    / len(unrelated))
            # Controlled obstruction using the same real native coordinates.
            # A budget/protection conflict alone leaves its cause unresolved.
            saturated = write_scope(new.query, torch.cat((keys, new.query.unsqueeze(0))))
            result["protected_conflict"] = dict(
                action=sent.identity, evidence=evidence.identity,
                protected=[p.action for p in old] + [sent.identity],
                available_heads=int(saturated.available.sum()),
                status="unresolved" if not saturated.available.any() else "writable",
                missing="evidence distinguishing revision of the protected conclusion from a narrower condition",
            )
            trials.append(result)
            print(json.dumps(dict(action=sent.identity, step=step,
                                  scoped=result["arms"]["scoped"])), flush=True)
        report = dict(checkpoint_sha256=digest_file(checkpoint), outbox_sha256=digest_file(args.outbox),
                      source=life.source, anchor_ids=[p.action for p in old],
                      untouched_ids=[p.action for p in untouched], trial_mode="independent historical replays",
                      learned_byte_offset=40, remaining_target_bytes=16, write_budget=args.write_budget,
                      protect_next=args.protect_next,
                      trials=trials, sqlite_integrity=history.db.execute("PRAGMA quick_check").fetchone()[0],
                      seconds=time.monotonic()-begun)
    (args.output / "report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
