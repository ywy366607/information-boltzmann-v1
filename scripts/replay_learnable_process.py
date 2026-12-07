"""Test one replacement during a genuine 16351 contact, with the old evaluator disabled."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import torch

from ib_local.open_causal_body.generator import END, REPLY, frame

from ib_local.open_causal_body.body import Body, Contact, LowerProcess, Proposal, ReplyPart
from ib_local.open_causal_body.process import Closure


def apply_record(body: Body, archive: str, digest: str, row: dict) -> tuple[dict, dict | None]:
    action = row["action_id"]
    action_key = f"{archive}/{action}"
    if row["kind"] == "request":
        speaker, text = row["turn"][-1]
        if speaker != "child":
            raise ValueError("the recorded request needs an actual final child turn")
        proposal = Proposal(body.root, "mother", text.encode("utf-8"))
        body.apply(Contact(action_key, (proposal,), digest))
        response = None
    elif row["kind"] == "result":
        evidence = row["raw_reply"].encode("utf-8")
        observed = ReplyPart(f"{archive}/{digest}", action_key, "mother", evidence)
        reduction, = body.apply(observed)
        if body.terminal(action_key, "mother") != reduction.completed:
            raise AssertionError("receipt did not fill its recorded action")
        record = body._entry(reduction.completed)
        reply_effect = json.loads(record["info"])
        response = {
            "action": action,
            "receipt": record["identity"],
            "basis": body.parents(reduction.completed),
            "body": reduction.body,
            "stored": reduction.completed,
            **reply_effect,
        }
    else:
        raise ValueError(f"unknown transport record {row['kind']}")
    draft = body.propose(max_bytes=32)
    trace = {
        "learned_body": body.integrity()["body_sha256"],
        "editor_law": body.process().semantic_bytes(),
        "next_action": None if draft is None else (draft.recipient, draft.payload),
        "effect": None if response is None else {
            k: v for k, v in response.items() if k not in ("executor", "basis", "stored", "body")
        },
    }
    return trace, response


def copy_body(source: Path, dest: Path) -> None:
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as origin, sqlite3.connect(dest) as copy:
        origin.backup(copy)


def follow(path: Path, archive: str, records: list, *, lowered: bool) -> tuple[list, list, dict]:
    traces, receipts = [], []
    with ExitStack() as stack:
        if lowered:
            for name in ("scope", "bind_editors", "open", "resume", "replace_scope"):
                stack.enter_context(patch.object(Closure, name, side_effect=AssertionError(f"retired: {name}")))
        body = stack.enter_context(Body(path))
        for digest, row in records:
            trace, response = apply_record(body, archive, digest, row)
            traces.append(trace)
            if response is not None:
                receipts.append(response)
        return traces, receipts, body.integrity()


def replay(outbox: Path, directory: Path) -> dict:
    raw = outbox.read_bytes()
    archive = hashlib.sha256(raw).hexdigest()
    records = [(hashlib.sha256(line).hexdigest(), json.loads(line)) for line in raw.splitlines() if line.strip()]
    if len(records) < 6:
        raise ValueError("expected an ordered archive with at least three contacts")
    directory.mkdir(parents=True, exist_ok=True)
    source, indexed = directory / "closure.sqlite", directory / "indexed.sqlite"
    if source.exists() or indexed.exists():
        raise FileExistsError("use a fresh replay directory")

    # Stop at the third actual request. The stopping rule depends only on
    # event type and position, including neither its content nor its reply.
    with Body(source, ports=("mother", "book"), width=32, reserve=0, seed=16351) as body:
        issued = 0
        for offset, (digest, row) in enumerate(records):
            apply_record(body, archive, digest, row)
            if row["kind"] == "request":
                issued += 1
                if issued == 3:
                    cut = offset + 1
                    open_action = row["action_id"]
                    break
        else:
            raise ValueError("archive has fewer than three requests")
        before = body.process()
        key = f"{archive}/{open_action}"
        if body.terminal(key, "mother") is not None:
            raise AssertionError("checkpoint must contain the original, still open action")
        proposals = tuple(editor for editor in before.scope("mother").editors if editor.counterexample is None)
        if len(proposals) != 1:
            raise AssertionError("replacement must carry the hypothesis learned before its counterexample")

    copy_body(source, indexed)
    with Body(indexed) as body:
        old, original_call = body._contact(key, "mother")
        source_scope = body.process().semantic_bytes()
        root = body.root
        replacement, = body.apply(LowerProcess(root))
        if body.process().semantic_bytes() != source_scope:
            raise AssertionError("replacement changed the law before receiving evidence")
        # The pending call keeps its original identity and issued term.
        same, reopened = body._contact(key, "mother")
        if same["id"] != old["id"] or reopened != original_call or body.terminal(key, "mother") is not None:
            raise AssertionError("the replacement changed an already-issued interface")

    left, _, old_end = follow(source, archive, records[cut:], lowered=False)
    right, witnesses, new_end = follow(indexed, archive, records[cut:], lowered=True)
    if left != right:
        raise AssertionError(f"transition refinement failed at tail record {next(i for i,(a,b) in enumerate(zip(left,right)) if a != b)}")
    first = witnesses[0]
    activated = first["narrowed_editors"]
    if first["action"] != open_action or len(activated) != 1 or ("call", old["id"]) not in first["basis"]:
        raise AssertionError("the actual in-flight counterexample did not narrow the inherited editor")
    edit, = activated
    if proposals[0].prefix.hex() != edit[0]:
        raise AssertionError("the counterexample activated a different learned editor")
    reused = next((row for row in witnesses[1:] if row["used_editor"] == edit), None)
    if reused is None:
        raise AssertionError("the narrowed editor was never executed on another real receipt")
    if reused["executor"] != "indexed":
        raise AssertionError("retired implementation was used for a later response")
    nested = next((row for row in witnesses if row["used_editor"] and row["used_editor"][3]), None)
    if nested is None:
        raise AssertionError("no learned editor generated a further editor that was used in life")
    nested_edit = nested["used_editor"]
    built = next(row["action"] for row in witnesses if row["introduced_editor"] and row["introduced_editor"][0] == nested_edit[0])
    with Body(indexed) as body:
        row = body._entry(reused["stored"])
        if reused["write_target_bytes"] + len(bytes.fromhex(edit[0])) != len(row["payload"]):
            raise AssertionError("the generated editor did not supply the condition/target split")
        old_root = next(ref for role, ref in body.parents(reused["body"]) if role == "previous")
        _, issuing = body._contact(f"{archive}/{reused['action']}", "mother")
        # Re-run the same actual causal evidence with the default editor,
        # keeping the original condition, state, chunk policy and optimizer.
        # This shadow computation writes no occurrence or parameters.
        full = body.generator(old_root).assimilate(
            frame(REPLY, issuing.recipient, row["payload"]), condition=issuing.condition,
            outcome=[*row["payload"], END], condition_basis=body.generator(issuing.basis),
            chunk=body._chunk, rate=body._rate,
        )
        changed = not torch.equal(full.recur, body.generator(reused["body"]).recur)
        if not changed:
            raise AssertionError("the new editor did not take authority over the native write")
        if body.integrity() != new_end:
            raise AssertionError("lowered implementation failed exact restore")

    return {
        "source_outbox_sha256": archive,
        "conditions": "third archived request remained open during one replacement; trace compared transition by transition",
        "replacement_edge": replacement.edge,
        "in_flight_action": open_action,
        "closed_by_original_receipt": first["receipt"],
        "learned_edit": {
            "literal": bytes.fromhex(edit[0]).decode("utf-8"),
            "supports": edit[1],
            "counterexample_that_activated_the_editor": edit[2],
            "used_on_later_action": reused["action"],
            "target_bytes_that_reached_learning": reused["write_target_bytes"],
            "changed_native_write_against_default_on_the_same_receipt": changed,
        },
        "editor_generated_from_existing_editor": {
            "parent": bytes.fromhex(nested_edit[3]).decode("utf-8"),
            "child": bytes.fromhex(nested_edit[0]).decode("utf-8"),
            "introduced_on_action": built,
            "used_on_action": nested["action"],
            "counterexample_that_activated_the_editor": nested_edit[2],
        },
        "closure_execution_forbidden_after_replacement": True,
        "identical_native_proposals_editor_laws_and_neural_successors": len(right),
        "identical_real_receipt_effects": len(witnesses),
        "final_closure": old_end,
        "final_indexed": new_end,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outbox", required=True, type=Path)
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = replay(args.outbox, args.storage)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
