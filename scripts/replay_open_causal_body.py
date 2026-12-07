"""Replay the 16351 transport archive through the new open body.

The request side uses the exact last child turn recorded by the transport.
The replay commits only historical dispatches and historical receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ib_local.open_causal_body.body import Body, Compile, Compose, Contact, Proposal, Recall, ReplaceGenerator, ReplyPart


def max_delta(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def replay(outbox: Path, storage: Path, source_body: Path | None = None) -> dict:
    if storage.exists():
        raise FileExistsError(f"choose a fresh candidate path: {storage}")
    raw = outbox.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    records = [(hashlib.sha256(line).hexdigest(), json.loads(line)) for line in raw.splitlines() if line.strip()]
    request_count = sum(row["kind"] == "request" for _, row in records)
    if request_count < 3:
        raise ValueError("a natural transport history with at least three requests is required")
    cut_at = request_count // 2
    counts = {"dispatches": 0, "receipts": 0, "receipt_bytes": 0, "actual_parameter_writes": 0}
    storage.parent.mkdir(parents=True, exist_ok=True)
    body = Body(storage, ports=("mother", "book"), width=32, reserve=8, seed=16351)
    seen: dict[str, int] = {}
    responses: list[int] = []
    witness: dict = {}
    try:
        for digest, row in records:
            origin = row["action_id"]
            contact = f"{source_sha}/{origin}"
            if row["kind"] == "request":
                last = row["turn"][-1]
                if last[0] != "child":
                    raise ValueError("expected the actual last child utterance")
                if contact in seen:
                    raise ValueError("duplicate source request identity")
                proposal = Proposal(body.root, "mother", last[1].encode("utf-8"))
                applied, = body.apply(Contact(contact, (proposal,), digest))
                seen[contact] = applied.edge
                counts["dispatches"] += 1
                if counts["dispatches"] == cut_at:
                    old = body.generator()
                    ordered_preview = body.preview(Proposal(body.root, proposal.recipient, proposal.payload))
                    order = tuple(reversed(range(old.width)))
                    edit, = body.apply(ReplaceGenerator(body.root, order, remove_isolated=True))
                    after = body.generator()
                    witness = {
                        "action": origin,
                        "dispatch": applied.edge,
                        "body_edit": edit.edge,
                        "generator_before": applied.body,
                        "generator_after": edit.body,
                        "isolated_coordinates_removed": old.reserve - after.reserve,
                        "state_before": old.activity.numel(),
                        "state_after": after.activity.numel(),
                        "same_continuation_prior": max_delta(old.logits(), after.logits()),
                        "same_conditional_forecast": max_delta(
                            ordered_preview, body.preview(Proposal(body.root, proposal.recipient, proposal.payload))
                        ),
                        "pending_at_edit": body.terminal(contact, "mother") is None,
                    }
                    # Persist with an in-flight receipt across a change of realization.
                    body.__exit__()
                    body = Body(storage)
                continue
            if row["kind"] != "result" or contact not in seen:
                raise ValueError("receipt has no attested request in this source")
            reply = row["raw_reply"].encode("utf-8")
            before = body.generator()
            if origin == witness.get("action"):
                pivot = len(reply) // 2
                first = ReplyPart(f"{source_sha}/{digest}/part:0", contact, "mother", reply[:pivot], 0, 2)
                second = ReplyPart(f"{source_sha}/{digest}/part:1", contact, "mother", reply[pivot:], 1, 2)
                entry, = body.apply(second)
                if entry.completed is not None:
                    raise AssertionError("partial evidence became a complete response")
                body.__exit__()
                body = Body(storage)
                applied, = body.apply(first)
                root = body.root
                duplicate, = body.apply(first)
                witness.update(
                    root_before_receipt=entry.body,
                    root_after_receipt=root,
                    reply_retained_order=body.materialize(applied.completed) == reply,
                    reply_points_to_original=("call", seen[contact]) in body.parents(applied.completed),
                    duplicate_is_noop=duplicate.duplicate and root == body.root,
                    updated_recurrent_weights=max_delta(before.recur, body.generator().recur),
                )
            else:
                applied, = body.apply(ReplyPart(f"{source_sha}/{digest}", contact, "mother", reply))
            if applied.completed is None or ("call", seen[contact]) not in body.parents(applied.completed):
                raise AssertionError("receipt did not close its true originating action")
            counts["receipts"] += 1
            counts["receipt_bytes"] += len(reply)
            counts["actual_parameter_writes"] += int(not torch.equal(before.recur, body.generator().recur))
            responses.append(applied.completed)

        # A generated process can itself be supplied as an operand. The
        # evaluator follows source occurrences and never introduces new facts.
        a, b, c = responses[-3:]
        inner, = body.apply(Compose((a, b)))
        outer, = body.apply(Compose((inner.edge, c)))
        reuse = {
            "outer": outer.edge,
            "inner": inner.edge,
            "retained_ancestry": body.parents(outer.edge) == (("operand", inner.edge), ("operand", c)),
            "matches_three_source_spans": body.materialize(outer.edge) == b"".join(
                body.materialize(ref) for ref in (a, b, c)
            ),
        }
        realized, = body.apply(Compile(outer.edge, byte_budget=4096))
        prior_activity = body.generator().activity.clone()
        pulse, = body.apply(Recall(realized.edge, byte_budget=4096))
        reuse.update(
            compiled_term=realized.edge,
            replaced_nested_evaluation=body.materialize(realized.edge) == body.materialize(outer.edge),
            compilation_kept_causal_identity=body.parents(realized.edge) == (("realizes", outer.edge),),
            entered_live_body=("cause", pulse.edge) in body.parents(body.root),
            changed_recurrent_activity=not torch.equal(prior_activity, body.generator().activity),
        )
        integrity = body.integrity()
        draft = body.propose()
        body.__exit__()
        body = Body(storage)
        restored = body.integrity()
        if not all((witness["pending_at_edit"], witness["reply_retained_order"],
                    witness["reply_points_to_original"], witness["duplicate_is_noop"])):
            raise AssertionError("broken open continuation")
        if max(witness["same_continuation_prior"], witness["same_conditional_forecast"]) > 1e-6:
            raise AssertionError("compiled transfer changed the response forecast")
        if witness["updated_recurrent_weights"] == 0:
            raise AssertionError("compiled transfer or returned learning failed")
        if not all(reuse[k] for k in (
            "retained_ancestry", "matches_three_source_spans", "entered_live_body", "changed_recurrent_activity",
            "replaced_nested_evaluation", "compilation_kept_causal_identity",
        )):
            raise AssertionError("invalid composition")
        if counts["receipts"] != counts["dispatches"] or integrity != restored:
            raise AssertionError("incomplete replay or altered restore")
        report = {
            "source_cycle": 16351,
            "source_outbox_sha256": source_sha,
            "source_outbox_bytes": len(raw),
            "source_checkpoint_sha256": None,
            "actual_transport_replay": counts,
            "open_continuation_witness": witness,
            "nested_process": reuse,
            "persistent_restore_exact": integrity == restored,
            "integrity": restored,
            "native_draft_destination": None if draft is None else draft.recipient,
        }
        if source_body is not None:
            h = hashlib.sha256()
            with source_body.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    h.update(block)
            report["source_checkpoint_sha256"] = h.hexdigest()
        return report
    finally:
        body.__exit__()


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outbox", type=Path, required=True)
    cli.add_argument("--storage", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--report", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    report = replay(args.outbox, args.storage, args.checkpoint)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
