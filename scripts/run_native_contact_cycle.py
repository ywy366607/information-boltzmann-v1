"""Let a single body read real books, contact Mother and learn from later independent text."""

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

from scripts.ib_local.single_gdn import SingleGDN, digest_file
from scripts.ib_local.single_gdn_history import History


def copy_journal(source: Path, destination: Path):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(destination)) as copied:
            original.backup(copied)


def load_lessons(path: Path) -> list[dict]:
    manifest = json.loads(path.with_suffix(".sections.json").read_text(encoding="utf-8"))
    if manifest["sha256"] != digest_file(path):
        raise ValueError("the source reader differs from its manifest")
    raw = path.read_bytes()
    lessons = []
    for section in manifest["sections"]:
        paragraphs = raw[section["start"]:section["end"]].decode().strip().split("\n\n")
        if len(paragraphs) >= 3:
            lessons.append(dict(identity=section["id"], onset=paragraphs[:2],
                                witness="\n\n".join(paragraphs[2:])))
    return lessons


def open_lesson(life, lesson, *, learn: bool):
    events = tuple(life.history.append(
        f"reader:{lesson['identity']}:{i}", "observe", "book", paragraph)
        for i, paragraph in enumerate(lesson["onset"]))
    if learn:
        for event in events:
            life.learn(event)
    return "\n\n".join(e.content for e in events), events


def propose(life, context, references, seed, *, feedback=True):
    start = time.monotonic()
    action = life.propose(context, ("mother",), None, max_bytes=8, samples=1,
                          branches=2, temperature=0.35, wait_prior=0.15, seed=seed,
                          references=references, use_feedback=feedback, trace=True)
    action["seconds"] = time.monotonic() - start
    return action


def dispatch(life, mother, proposal, context):
    identity = "contact:" + uuid.uuid4().hex
    life.history.offer(identity, proposal["endpoint"], proposal["content"], context)
    # Mother sees only the pages already read and the actual transmitted expression.
    response = mother.reply([("mother", context), ("child", proposal["content"])])
    if not response:
        return None
    sent = life.history.confirm(identity)
    life.learn(sent)
    reply = life.history.append("receipt:" + identity, "reply", "mother", response, action=identity)
    life.learn(reply)
    return reply


def live_cycle(life, mother, lesson, seed, earlier_receipt):
    start = time.monotonic()
    context, cues = open_lesson(life, lesson, learn=True)
    action = propose(life, context, cues, seed)
    reply = dispatch(life, mother, action, context) if action["endpoint"] is not None else None
    witness = life.history.append(
        f"reader:{lesson['identity']}:later", "observe", "book", lesson["witness"],
        receipt_used=reply.identity if reply else None,
        baseline=earlier_receipt if reply else None)
    learning = life.learn(witness)
    return dict(lesson=lesson["identity"], action=action, reply=vars(reply) if reply else None,
                later_bytes=len(witness.content.encode()), later_nll=learning,
                use=life.last_use, total_seconds=time.monotonic()-start)


def evaluate_alternative_contacts(run: Path, output: Path, lessons: list[dict], mother) -> list[dict]:
    """Real parallel contacts. Counterpart replies never enter a body's history."""
    outcomes = []
    for index, lesson in enumerate(lessons):
        start = time.monotonic()
        context = "\n\n".join(lesson["onset"])
        contacts = [{"content": "Reference:\n" + p,
                     "reference": f"reader:{lesson['identity']}:{i}"}
                    for i, p in enumerate(lesson["onset"])]
        for contact in contacts:
            contact["reply"] = mother.reply([("mother", context), ("child", contact["content"])])
        arms = {}
        for arm, db_name, body_name in (("coupled", "history.sqlite", "body.pt"),
                                       ("replies_only", "control.sqlite", "control.pt")):
            evaluation = output / f"probe-{index}-{arm}.sqlite"
            copy_journal(run / db_name, evaluation)
            with closing(History(evaluation)) as history:
                life = SingleGDN.restore(run / body_name, history, device="cuda", chunk=128)
                _, cues = open_lesson(life, lesson, learn=True)
                choice = propose(life, context, cues, 715 + index)
                no_contact = life.witness_nll(context, "book", lesson["witness"])
                for contact in contacts:
                    nll = (life.witness_nll(context, "book", lesson["witness"],
                                            ("mother", contact["reply"])) if contact["reply"] else None)
                    contact.setdefault("later_nll", {})[arm] = nll
                arms[arm] = dict(choice=choice, no_contact_nll=no_contact)
                del life
        outcomes.append(dict(lesson=lesson["identity"], later_text=lesson["witness"],
                             contacts=contacts, arms=arms, seconds=time.monotonic()-start))
    return outcomes


def learn_matched_contacts(source: Path, output: Path, train: dict, heldout: dict) -> dict:
    """Learn the first real intervention pair; leave the second pair untrained."""
    results = {}
    context = "\n\n".join(x["content"].split("\n", 1)[1] for x in train["contacts"])
    other_context = "\n\n".join(x["content"].split("\n", 1)[1] for x in heldout["contacts"])
    for arm in ("matched", "control"):
        journal = output / f"{arm}.sqlite"
        copy_journal(source / "history.sqlite", journal)
        with closing(History(journal)) as history:
            life = SingleGDN.restore(source / "body.pt", history, device="cuda", chunk=128)
            receipts = []
            for i, contact in enumerate(train["contacts"]):
                name = f"paired:{train['lesson']}:{i}"
                text = contact["content"]
                observed = history.append(name + ":page", "observe", "book", text.split("\n", 1)[1])
                life.learn(observed)
            for i, contact in enumerate(train["contacts"]):
                name = f"paired:{train['lesson']}:{i}"
                sent = history.append(name, "sent", "mother", contact["content"], context=context)
                life.learn(sent)
                reply = history.append(name + ":reply", "reply", "mother", contact["reply"],
                                       action=sent.identity)
                life.learn(reply)
                receipts.append(reply)
            tx = {"receipt_used": receipts[1].identity, "baseline": receipts[0].identity}
            witness = history.append(f"paired:{train['lesson']}:later", "observe", "book",
                                     train["later_text"], **(tx if arm == "matched" else {}))
            life.learn(witness)
            credit = life.last_use
            options = [("mother", contact["content"]) for contact in heldout["contacts"]]
            with torch.no_grad():
                values = life._grounded_use_logits(other_context, options).tolist()
                scores = [life.witness_nll(other_context, "book", heldout["later_text"],
                                           ("mother", contact["reply"]))
                          for contact in heldout["contacts"]]
            life.save(output / f"{arm}.pt")
            results[arm] = dict(credit=credit, heldout_use_logits=values,
                                heldout_witness_nll=scores, journal_check=history.db.execute(
                                    "PRAGMA quick_check").fetchone()[0])
    return dict(train=train["lesson"], heldout=heldout["lesson"], arms=results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mother-root", type=Path)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--probe-run", type=Path,
                        help="evaluate the two checkpoints of an already completed run")
    parser.add_argument("--learn-pair", type=Path, help="learn from an already observed real pair")
    args = parser.parse_args()
    if args.source is None and args.probe_run is None:
        parser.error("a continuation needs --source, a contact comparison needs --probe-run")
    if args.mother_root is None and args.learn_pair is None:
        parser.error("live contact needs the existing Mother world root")
    lessons = load_lessons(args.reader)
    if not 1 <= args.cycles < len(lessons):
        parser.error("select at least one cycle and leave an unseen lesson for comparison")
    args.output.mkdir(parents=True, exist_ok=False)
    from scripts.ib_local.gdn_fused import enable
    enable()
    start = time.monotonic()
    if args.learn_pair is not None:
        cases = json.loads(args.learn_pair.read_text(encoding="utf-8"))["lessons"]
        if len(cases) < 2 or not all(c["reply"] for row in cases[:2] for c in row["contacts"]):
            parser.error("paired learning needs two fully observed alternative-contact sets")
        report = learn_matched_contacts(args.source, args.output, *cases[:2])
        report["seconds"] = time.monotonic()-start
        (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
        return
    sys.path.append(str(args.mother_root.resolve()))
    from scripts.ib_local.mother_reply_world import StrictToddlerMother
    mother = StrictToddlerMother(policy="responsive_v3")
    if args.probe_run is not None:
        result = evaluate_alternative_contacts(args.probe_run, args.output,
                                               lessons[args.cycles:args.cycles+2], mother)
        path = args.output / "paired.json"
        path.write_text(json.dumps(dict(lessons=result, calls=mother.delegate.calls,
                                        seconds=time.monotonic()-start), ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(str(path), flush=True)
        return
    snapshot = args.source / "body.pt"
    journal = args.output / "history.sqlite"
    control_journal = args.output / "control.sqlite"
    copy_journal(args.source / "history.sqlite", journal)
    copy_journal(args.source / "history.sqlite", control_journal)
    live, baseline = [], None
    report = args.output / "report.json"
    with closing(History(journal)) as history:
        life = SingleGDN.restore(snapshot, history, device="cuda", chunk=128)
        initial_cursor = life.cursor
        for i, lesson in enumerate(lessons[:args.cycles]):
            step = live_cycle(life, mother, lesson, 613 + i, baseline)
            if step["reply"]:
                baseline = step["reply"]["identity"]
            live.append(step)
            print(json.dumps(step, ensure_ascii=False), flush=True)
            report.write_text(json.dumps(dict(live=live), ensure_ascii=False, indent=2),
                              encoding="utf-8")
        life.save(args.output / "body.pt")
        copied = list(history.since(initial_cursor))
    with closing(History(control_journal)) as history:
        control = SingleGDN.restore(snapshot, history, device="cuda", chunk=128)
        for event in copied:
            observed = history.append(event.identity, event.kind, event.endpoint, event.content,
                                      action=event.action, context=event.context)
            control.learn(observed)
        control.save(args.output / "control.pt")
    del control, life
    lesson = lessons[args.cycles]
    arms = {}
    for arm, path, body_name in (("coupled", journal, "body.pt"),
                                 ("replies_only", control_journal, "control.pt")):
        evaluation = args.output / f"{arm}.heldout.sqlite"
        copy_journal(path, evaluation)
        with closing(History(evaluation)) as history:
            life = SingleGDN.restore(args.output / body_name, history, device="cuda", chunk=128)
            context, cues = open_lesson(life, lesson, learn=True)
            shadow = propose(life, context, cues, 715)
            arms[arm] = dict(lesson=lesson["identity"], action=shadow)
            del life
    result = dict(
        source_sha256=digest_file(snapshot), reader_sha256=digest_file(args.reader),
        live=live, heldout_shadow=arms, total_seconds=time.monotonic()-start,
        provider_calls=mother.delegate.calls, gpu_peak_bytes=torch.cuda.max_memory_allocated())
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(report=str(report), provider_calls=result["provider_calls"],
                          total_seconds=result["total_seconds"])), flush=True)


if __name__ == "__main__":
    main()
