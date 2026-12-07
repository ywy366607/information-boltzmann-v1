"""Continue a native GDN through a durable UTF-8 world interface or a real outbox."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
import time
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.ib_local.contact_policy import Concern
from scripts.ib_local.single_gdn import SingleGDN, digest_file, frame, reply_prefix
from scripts.ib_local.single_gdn_history import History


def legacy_expression(wire_text: str) -> str:
    """Recover the child's actual expression and reference from the old mother envelope."""
    before, marker, spoken = wire_text.rpartition("\n[梦漓]")
    if not marker:
        return wire_text
    _, pointed, reference = before.partition("\n[指向]")
    spoken = spoken.split("\n[语言]", 1)[0].strip()
    if pointed:
        return f"Reference: {reference.strip()}\nSaid: {spoken}"
    return spoken


def outbox_pairs(path: Path, *, context_bytes: int) -> list[dict]:
    pending, pairs = {}, []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["kind"] == "request":
                if not item["turn"] or item["turn"][-1][0] != "child":
                    raise ValueError("a request must end with its actual outbound expression")
                context = "\n".join(f"{who}: {legacy_expression(what) if who == 'child' else what}"
                                    for who, what in item["turn"][:-1])
                context = (context.encode("utf-8")[-context_bytes:].decode("utf-8", "ignore")
                           if context_bytes else "")
                pending[item["action_id"]] = dict(identity=item["action_id"], endpoint="mother",
                                                  context=context, expression=legacy_expression(item["turn"][-1][1]))
            elif item["kind"] == "result" and item.get("raw_reply"):
                pairs.append(dict(pending.pop(item["action_id"]), reply=item["raw_reply"]))
    return pairs


def record_action(history: History, case: dict):
    return history.append(case["identity"], "sent", case["endpoint"], case["expression"],
                          context=case["context"])


def record_reply(history: History, case: dict):
    return history.append("receipt:" + case["identity"], "reply", case["endpoint"],
                          case["reply"], action=case["identity"])


def inherit_history(life: SingleGDN, path: Path, *, context_bytes: int) -> None:
    """Index facts already in the ancestor's lifetime without advancing its weights or carry."""
    pairs = outbox_pairs(path, context_bytes=context_bytes)
    for case in pairs:
        record_action(life.history, case)
        record_reply(life.history, case)
    if life.history.tail != 2 * len(pairs):
        raise ValueError("the destination journal includes facts outside the supplied prior outbox")
    life.cursor = life.history.tail
    life.source["prior_outbox"] = dict(path=str(path.resolve()), sha256=digest_file(path), pairs=len(pairs))


@torch.no_grad()
def compare(life: SingleGDN, holdout: list[dict]) -> list[dict]:
    scores = []
    for case, alternative in zip(holdout, holdout[1:] + holdout[:1]):
        target = case["reply"].encode("utf-8")
        actual = life.loss(reply_prefix(case["context"], case["endpoint"], case["expression"]), target)
        swapped = life.loss(reply_prefix(case["context"], case["endpoint"], alternative["expression"]), target)
        scores.append(dict(action=case["identity"], reply_bytes=len(target), actual_nll=float(actual),
                           swapped_expression_nll=float(swapped)))
    return scores


def replay(life: SingleGDN, snapshot: Path, args) -> None:
    start = time.monotonic()
    pairs = outbox_pairs(args.outbox, context_bytes=args.context_bytes)
    if not 2 <= args.holdout < len(pairs):
        raise ValueError("at least two held-out replies and one training reply are required")
    available_train, holdout = pairs[:-args.holdout], pairs[-args.holdout:]
    train = available_train[:args.limit]
    if life.updates:
        raise ValueError("the before/after replay requires an output with the initial migrated weights")
    initial = [layer.norm.weight.detach().cpu().clone() for layer in life.model.layers]
    before = compare(life, holdout)
    issued_status = {}
    for i, case in enumerate(train):
        action = record_action(life.history, case)
        if action.seq > life.cursor:
            life.learn(action)
        if i == 0 and life.cursor == action.seq:
            old_state = life.state.detach().cpu()
            life.save(snapshot)
            life = SingleGDN.restore(snapshot, life.history, device=args.device, chunk=args.chunk)
            issued_status = dict(action=life.history.get(action.identity).identity,
                                 state_equal=torch.equal(old_state, life.state.detach().cpu()))
        receipt = record_reply(life.history, case)
        if receipt.seq > life.cursor:
            loss = life.learn(receipt)
            print(json.dumps({"learned": receipt.identity, "update": life.updates, "nll": loss}), flush=True)
        if (i+1) % 8 == 0:
            life.save(snapshot)
    after = compare(life, holdout)
    example = holdout[0]
    proposal = life.propose(example["context"], (example["endpoint"],), None, max_bytes=16,
                            samples=1, branches=1, temperature=0.1, seed=42)
    life.save(snapshot)
    restored = SingleGDN.restore(snapshot, life.history, device=args.device, chunk=args.chunk)
    original = compare(life, holdout[:2])
    restored_scores = compare(restored, holdout[:2])
    report = dict(
        source=life.source,
        outbox=dict(path=str(args.outbox.resolve()), sha256=digest_file(args.outbox), pairs=len(pairs)),
        train_replies=len(train), train_reply_bytes=sum(len(row["reply"].encode()) for row in train),
        holdout_before=before, holdout_after=after,
        updates=life.updates, processed_events=life.cursor, saved_with_reply_pending=issued_status,
        restored_exact=original == restored_scores and torch.equal(life.state, restored.state),
        gdn_parameters=sum(p.numel() for p in life.model.parameters()),
        state_shape=list(life.state.shape), chunk=args.chunk, context_bytes=args.context_bytes,
        layer_input_norm_l2=[float((layer.norm.weight.detach().cpu()-start).norm())
                            for layer, start in zip(life.model.layers, initial)],
        journal_integrity=life.history.db.execute("PRAGMA quick_check").fetchone()[0],
        checkpoint=dict(path=str(snapshot.resolve()), sha256=digest_file(snapshot)),
        peak_gpu_bytes=(torch.cuda.max_memory_allocated() if life.device.type == "cuda" else None),
        contact_example=proposal,
        seconds=time.monotonic()-start,
    )
    path = args.output / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"report": str(path), "updates": life.updates, "restored_exact": report["restored_exact"]}),
          flush=True)


def interaction_context(history: History, message: dict, byte_budget: int) -> str:
    if "evidence" not in message and "context" not in message:
        parts, remaining = [], byte_budget
        for event in history.recent():
            if remaining <= 0:
                break
            content = frame(event.kind, event.endpoint, event.content)[-remaining:]
            parts.append(content)
            remaining -= len(content)
        return b"".join(reversed(parts)).decode("utf-8", "ignore")
    evidence = b""
    for identity in message.get("evidence", []):
        event = history.get(identity)
        evidence = (evidence + frame(event.kind, event.endpoint, event.content))[-byte_budget:] if byte_budget else b""
    content = evidence.decode("utf-8", "ignore") + message.get("context", "")
    return content


def interact(life: SingleGDN, snapshot: Path, args) -> None:
    """A connector writes actual sent/received facts and reads proposals independently."""
    for line in sys.stdin:
        message = json.loads(line)
        kind = message["kind"]
        if kind == "lookup":
            result = vars(life.history.get(message["identity"]))
        elif kind == "preview":
            context = interaction_context(life.history, message, args.context_bytes)
            data, _ = life.preview(context, message["endpoint"], message["content"], steps=message["steps"])
            result = dict(preview=data.decode("utf-8", "replace"))
        elif kind == "propose":
            context = interaction_context(life.history, message, args.context_bytes)
            concern = None
            if "alternatives" in message:
                concern = Concern(tuple(message["alternatives"]),
                                  tuple(text.encode("utf-8") for text in message.get("observations", ())))
            result = life.propose(
                context, tuple(message["endpoints"]), concern,
                max_bytes=message.get("max_bytes", 32), samples=message.get("samples", 3),
                branches=message.get("branches", 3), temperature=message.get("temperature", 0.1),
                seed=message.get("seed", uuid.uuid4().int % 2**63),
                contact_cost=message.get("contact_cost", 0.0), trace=message.get("trace", False),
                references=life.history.observations(2),
                use_feedback=message.get("use_feedback", concern is None))
            if result["endpoint"] is not None:
                identity = "contact:" + uuid.uuid4().hex
                life.history.offer(identity, result["endpoint"], result["content"], context)
                result["identity"] = identity
        elif kind in {"observe", "sent", "reply", "confirm"}:
            context = ""
            if kind == "sent":
                try:
                    previous = life.history.get(message["identity"])
                except KeyError:
                    previous = None
                if previous is not None and "context" not in message and "evidence" not in message:
                    context = previous.context
                else:
                    context = interaction_context(life.history, message, args.context_bytes)
            if kind == "confirm":
                event = life.history.confirm(message["identity"])
            else:
                event = life.history.append(message["identity"], kind, message["endpoint"], message["content"],
                                            action=message.get("action"), context=context,
                                            receipt_used=message.get("receipt_used"),
                                            baseline=message.get("baseline"))
            for pending in life.history.since(life.cursor):
                life.learn(pending)
            life.save(snapshot)
            result = dict(seq=event.seq, updates=life.updates)
            if life.last_use is not None and life.last_use["witness"] == event.identity:
                result["use"] = life.last_use
        else:
            raise ValueError(f"unknown event or request: {kind!r}")
        print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--outbox", type=Path)
    parser.add_argument("--prior-outbox", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--holdout", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--context-bytes", type=int, default=384)
    args = parser.parse_args()
    if args.context_bytes < 0 or (args.limit is not None and args.limit < 1):
        parser.error("context bytes must be nonnegative and the replay limit positive")
    if args.device.startswith("cuda"):
        from scripts.ib_local.gdn_fused import enable
        enable()
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output / "body.pt"
    with closing(History(args.output / "history.sqlite")) as history:
        if snapshot.exists():
            life = SingleGDN.restore(snapshot, history, device=args.device, chunk=args.chunk)
        else:
            if args.source is None or args.sha256 is None or (history.tail and args.prior_outbox is None):
                parser.error("initial migration requires --source, --sha256 and any prior journal's --prior-outbox")
            life = SingleGDN.inherit(args.source, args.sha256, history, device=args.device,
                                     chunk=args.chunk, lr=args.lr, spool=args.output)
            if args.prior_outbox is not None:
                inherit_history(life, args.prior_outbox, context_bytes=args.context_bytes)
            life.save(snapshot)
        if life.cursor < history.tail:
            for event in history.since(life.cursor):
                life.learn(event)
            life.save(snapshot)
        if args.outbox:
            replay(life, snapshot, args)
        else:
            sys.stdin.reconfigure(encoding="utf-8")
            sys.stdout.reconfigure(encoding="utf-8")
            interact(life, snapshot, args)


if __name__ == "__main__":
    main()
