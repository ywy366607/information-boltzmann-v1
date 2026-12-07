"""Replay true mother receipts and optionally continue with the real caregiver."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.ib_local.contact_policy import Concern, information, tilted
from scripts.ib_local.single_gdn import SingleGDN, digest_file, frame
from scripts.ib_local.single_gdn_history import History
from scripts.run_single_gdn_life import compare, outbox_pairs, record_action, record_reply


CONCERN = Concern(("The person wants a word explained.",
                   "The person wants the shared story to continue."))


@torch.no_grad()
def fixed_support(life: SingleGDN, cases: list[dict], reference: torch.Tensor | None = None) -> dict:
    """Use the same actual archived expressions before and after a real receipt."""
    context = cases[0]["context"]
    actions = [(case["endpoint"], case["expression"]) for case in cases]
    if reference is None:
        streams = [frame("compose", endpoint, context) + action.encode()
                   for endpoint, action in actions]
        logits = life._batched_logits([stream[:-1] for stream in streams])
        path_prior = []
        for row, (stream, (_, action)) in enumerate(zip(streams, actions)):
            values = logits[row, len(stream)-len(action.encode())-1:len(stream)-1].log_softmax(-1)
            path_prior.append(values.gather(-1, life.ids(action.encode()).T).sum())
        reference = torch.stack(path_prior)
    utility = information(life.reply_views(context, actions, CONCERN))
    policy = tilted(reference, utility / 0.03).exp()
    first = {}
    for (_, expression), mass in zip(actions, policy.tolist()):
        byte = expression.encode()[0]
        first[byte] = first.get(byte, 0) + mass
    return dict(reference=reference.tolist(), utilities=utility.tolist(),
                probabilities=policy.tolist(), first_byte=first)


def take_receipt(life: SingleGDN, case: dict) -> dict:
    action = record_action(life.history, case)
    life.learn(action)
    receipt = record_reply(life.history, case)
    return dict(action=action.identity, receipt=receipt.identity,
                bytes=len(receipt.content.encode()), nll=life.learn(receipt))


def frozen_comparison(life: SingleGDN, context: str, *, seed: int = 114) -> dict:
    """The actual draw has its own seed, held constant across the two policies."""
    settings = dict(max_bytes=14, samples=2, branches=2, temperature=0.03,
                    seed=seed, trace=True)
    variants = {}
    for name, concern in (("base", None), ("conditioned", CONCERN)):
        started = time.monotonic()
        proposal = life.propose(context, ("mother",), concern, **settings)
        variants[name] = dict(proposal, seconds=time.monotonic()-started)
    return variants


def continue_with_mother(life, mother_root: Path, cases: list[dict], output: Path, turns: int):
    sys.path.append(str(mother_root.resolve()))
    from scripts.ib_local.mother_reply_world import StrictToddlerMother

    mother = StrictToddlerMother(policy="responsive_v3")
    anchor = cases[0]
    transcript = [("child", anchor["expression"]), ("mother", anchor["reply"])]
    episodes = []
    for index in range(turns):
        context = "\n".join(f"{role}: {speech}" for role, speech in transcript[-6:])
        context = context.encode()[-640:].decode("utf-8", "ignore")
        started = time.monotonic()
        proposal = life.propose(context, ("mother",), CONCERN, max_bytes=18, samples=2,
                                branches=2, temperature=0.03, seed=114 + index, trace=True)
        proposal["planning_seconds"] = time.monotonic() - started
        episode = dict(proposal=proposal)
        episodes.append(episode)
        if proposal["endpoint"] is None:
            continue
        identity = "contact:" + uuid.uuid4().hex
        life.history.offer(identity, proposal["endpoint"], proposal["content"], context)
        transcript.append(("child", proposal["content"]))
        started = time.monotonic()
        reply = mother.reply(transcript)
        episode.update(action=identity, response_seconds=time.monotonic() - started)
        # A completed provider response establishes that the contact took place.
        if not reply:
            episode["transport"] = "no response"
            transcript.pop()
            continue
        life.learn(life.history.confirm(identity))
        event = life.history.append("receipt:" + identity, "reply", "mother", reply, action=identity)
        started = time.monotonic()
        episode.update(receipt=event.identity, reply=reply, nll=life.learn(event),
                       learning_seconds=time.monotonic() - started)
        transcript.append(("mother", reply))
        life.save(output / "body.pt")
        (output / "live.json").write_text(json.dumps(episodes, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    return dict(provider_calls=mother.delegate.calls, episodes=episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--outbox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mother-root", type=Path)
    parser.add_argument("--turns", type=int, default=0)
    args = parser.parse_args()
    if args.turns < 0 or (args.turns and args.mother_root is None):
        parser.error("live turns need the existing Mother world root")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    from scripts.ib_local.gdn_fused import enable
    enable()
    pairs = outbox_pairs(args.outbox, context_bytes=256)
    train = pairs[16:24]
    held = [case for case in pairs[43:] if "[提示]" not in case["expression"]]
    # No held-out response is used in these forecasts or training updates.
    support = [case for case in held if len(case["expression"].encode()) <= 36][:4]
    print(json.dumps(dict(train=[r["identity"] for r in train],
                          support=[r["identity"] for r in support])), flush=True)
    source_uri = (args.source / "history.sqlite").resolve().as_uri() + "?mode=ro"
    journal = args.output / "history.sqlite"
    with closing(sqlite3.connect(source_uri, uri=True)) as old, closing(sqlite3.connect(journal)) as new:
        old.backup(new)
    with closing(History(journal)) as history:
        life = SingleGDN.restore(args.source / "body.pt", history, device="cuda", chunk=128)
        before = compare(life, held)
        baseline = fixed_support(life, support)
        updates = [take_receipt(life, train[0])]
        prior = torch.tensor(baseline["reference"], device=life.device)
        one_receipt = fixed_support(life, support, prior)
        for case in train[1:]:
            updates.append(take_receipt(life, case))
        after = compare(life, held)
        replay_end = fixed_support(life, support, prior)
        print(json.dumps(dict(replay_receipts=len(updates), seconds=time.monotonic()-started)), flush=True)
        life.save(args.output / "body.pt")
        offline = dict(true_updates=updates, heldout_before=before, heldout_after=after,
                       support=[case["identity"] for case in support], baseline=baseline,
                       after_one_receipt=one_receipt, after_replay=replay_end)
        summary = dict(source_sha256=digest_file(args.source / "body.pt"),
                       outbox_sha256=digest_file(args.outbox), offline=offline)
        report = args.output / "report.json"
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.turns:
            summary["live"] = continue_with_mother(life, args.mother_root, pairs[22:23],
                                                   args.output, args.turns)
        restored = SingleGDN.restore(args.output / "body.pt", history, device="cuda", chunk=128)
        summary.update(restored=(restored.cursor == life.cursor and torch.equal(restored.state, life.state)),
                       journal_integrity=history.db.execute("PRAGMA quick_check").fetchone()[0],
                       parameters=sum(p.numel() for p in life.model.parameters()),
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                       seconds=time.monotonic()-started)
        if args.turns:
            summary["frozen"] = frozen_comparison(restored, pairs[22]["reply"])
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(dict(report=str(report), seconds=summary["seconds"])), flush=True)


if __name__ == "__main__":
    main()
