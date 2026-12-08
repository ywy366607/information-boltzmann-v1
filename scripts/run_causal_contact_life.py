"""Run the blueprint contact path on inherited state and real English pages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

import torch

from scripts.ib_local.causal_contact_life import CausalContactLife
from scripts.ib_local.causal_medium import CausalMedium
from scripts.ib_local.contact_episode_archive import ContactEpisodeArchive
from scripts.ib_local.event_world_ledger import (
    EventWorldStore, ParticipantObject, WorldEvent, truncate_utf8_safe,
)
from scripts.ib_local.mother_reply_world import StrictToddlerMother


def deliver(life, port, content, *, action=None, comparison=None, defer_revision=False):
    world = life.world
    event = WorldEvent(world.next_id("event"), port, ("mengli",), "directed_private",
                       payload_bytes=content,
                       reply_to_action_ids=() if action is None else (action.action_id,),
                       causal_link_kind="autonomous" if action is None else "reaction")
    world.commit_event(event)
    report = None
    while world.cursors.get(("mengli", event.event_id), 0) < len(content):
        result = life.consume(event.event_id, comparison=comparison, defer_revision=defer_revision)
        if result is not None:
            report = result
    return event, report


def read_pages(path):
    return [paragraph.encode("utf-8") for paragraph in re.split(r"\n\s*\n", path.read_text("utf-8"))
            if len(paragraph) > 48]


def retrieve(pages, query):
    words = set(re.findall(rb"[A-Za-z]{3,}", query.lower()))
    return max(pages, key=lambda q: len(words.intersection(re.findall(rb"[A-Za-z]{3,}", q.lower()))))


def resume_world(life):
    resumed = EventWorldStore()
    resumed.load_state_dict(json.loads(json.dumps(life.world.state_dict())))
    life.world = resumed


def matched_contacts(life, ports, context, reference, gap, reply, args, *, next_context=None):
    """Issue both interventions from the same body state before any feedback."""
    life.medium.recall_contact(context)
    seed = torch.Generator(device=life.medium.state.device)
    matched_context = uuid4().hex
    decisions = [life.decide((port,), context, generator=seed.manual_seed(args.seed),
                             contact_cost=args.credits_cost, available_bytes=12,
                             reference=reference, recall=False,
                             matched_context=matched_context) for port in ports]
    actions = [action for action, _ in decisions]
    result = dict(values=[values for _, values in decisions], paired=[],
                  context=context.decode("utf-8"))
    if any(action is None for action in actions):
        result["status"] = "one or both proposed contacts chose silence"
        return result
    for action in actions:
        life.dispatch(action)
    replies = []
    for action in actions:
        port, = action.intended_recipients
        expression = action.payload_bytes.decode("utf-8")
        print(json.dumps(dict(utterance=expression, port=port, matched=True)), flush=True)
        replies.append(reply(port, context, action.payload_bytes))
        result["paired"].append(dict(port=port, expression=expression))
    deliver(life, "book", gap)
    resume_world(life)
    events = []
    complete_pair = all(replies)
    for action, received, row in zip(actions, replies, result["paired"], strict=True):
        if not received:
            continue
        event, settlement = deliver(life, row["port"], received, action=action,
                                    defer_revision=complete_pair)
        events.append(event.event_id)
        row.update(received_bytes=len(received), settlement=settlement)
    if len(events) == 2:
        comparison = {}
        result["matched_learning"] = life.revise_matched_receipts(
            tuple(action.action_id for action in actions), tuple(events), comparison=comparison)
        if next_context and comparison:
            deliver(life, "book", next_context, comparison=comparison)
            probes = compare_next(life, comparison, ports, next_context, args)
            result["next_context"] = dict(context=next_context.decode("utf-8"),
                                          before=probes["text_only"], after=probes["retained_state"],
                                          after_with_recall=probes["reactivated"])
    else:
        result["status"] = "the provider returned an incomplete pair"
    return result


def compare_next(life, comparison, ports, context, args):
    """Isolate re-reading the persisted contact from the earlier fast-state write."""
    body = life.medium
    field = body.body.coevolution
    rng = torch.Generator(device=body.state.device)
    state, direction, last_recall = body.state, life.open_direction, life.last_recall
    workspace = state[..., -field.state_size:]
    saved_workspace = workspace.clone()
    field_snapshot = [(buffer, buffer.clone()) for buffer in field.buffers()]

    def probe(recall):
        action, values = life.decide(ports, context, generator=rng.manual_seed(args.seed),
                                     contact_cost=args.credits_cost, available_bytes=4, recall=recall)
        contact = (None if action is None else
                   [action.intended_recipients[0], action.payload_bytes.decode("utf-8")])
        return dict(contact=contact, values=values, recall=life.last_recall)
    try:
        retained_state = probe(False)
        body.state, life.open_direction = comparison["state"], comparison["direction"]
        text_only = probe(False)
        body.state, life.open_direction = state, direction
        reactivated = probe(True)
    finally:
        body.state, life.open_direction, life.last_recall = state, direction, last_recall
        workspace.copy_(saved_workspace)
        for buffer, saved in field_snapshot:
            buffer.copy_(saved)
        field._decode_projection_cache = None
    return dict(reactivated=reactivated, retained_state=retained_state, text_only=text_only)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--book", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--spool", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--mother-root", type=Path)
    p.add_argument("--contact-port", choices=("book", "mother"),
                   help="offer a single contact port while retaining normal book observations")
    p.add_argument("--matched-ports", action="store_true",
                   help="use two controlled, separately generated real contacts per context")
    p.add_argument("--credits-cost", type=float, default=0.00001, help="contact reservation expressed in nats")
    p.add_argument("--gap", type=int, default=2048)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--skip-pages", type=int, default=0)
    p.add_argument("--seed", type=int, default=18)
    args = p.parse_args()
    if args.gap < 512 or args.episodes < 1 or args.skip_pages < 0:
        p.error("episodes require at least one cross-block gap")
    if args.contact_port == "mother" and args.mother_root is None:
        p.error("mother requires the provider's checkout")
    if args.matched_ports and (args.contact_port is not None or args.mother_root is None):
        p.error("matched port trials require both book and mother")
    archive_path = args.output.with_suffix(".contacts.sqlite")
    if args.output.exists() or archive_path.exists():
        p.error("choose a fresh output stem for an independent run")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    body = CausalMedium.inherit(args.source, args.sha256, device=args.device, spool=args.spool)
    body.contacts = ContactEpisodeArchive(archive_path, args.sha256)
    world = EventWorldStore()
    ports = ["book"]
    provider = None
    if args.mother_root is not None:
        sys.path.append(str(args.mother_root.resolve()))
        ports.append("mother")
    for port in ports:
        world.register_object(ParticipantObject(port, port.title()))
    if args.contact_port is not None:
        ports = [args.contact_port]
    life = CausalContactLife(body, world)
    rng = torch.Generator(device=body.state.device).manual_seed(args.seed)
    pages = read_pages(args.book)[args.skip_pages:]
    results = []

    def reply(port, context, expression):
        nonlocal provider
        if port == "book":
            return retrieve(pages[args.episodes:], expression)
        if provider is None:
            provider = StrictToddlerMother(policy="responsive_v3")
        message = provider.reply([("mother", context.decode("utf-8")),
                                  ("child", expression.decode("utf-8"))])
        return message.encode("utf-8") if message else b""

    unread = b"\n\n".join(pages[args.episodes + 5:])
    unread_position = 0
    for episode in range(args.episodes):
        context = truncate_utf8_safe(pages[episode], 132)
        source, _ = deliver(life, "book", context)
        life.world.share_read_passage(source.event_id, 0, len(context))
        ref = life.world.shared_passage
        if args.matched_ports:
            gap = truncate_utf8_safe(unread[unread_position:], args.gap)
            if len(gap) < 512:
                raise ValueError("source exhausted before a complete cross-block gap")
            held_out = truncate_utf8_safe(pages[args.episodes + episode], 132)
            row = matched_contacts(life, ports, context, ref, gap, reply, args, next_context=held_out)
            unread_position += len(gap)
            results.append(row)
            print(json.dumps(row), flush=True)
            continue
        action, values = life.decide(ports, context, generator=rng, reference=ref,
                                     contact_cost=args.credits_cost, available_bytes=12)
        row = dict(values=values, context=context.decode("utf-8"), recall_at_action=life.last_recall)
        results.append(row)
        if action is None:
            print(json.dumps(row), flush=True)
            continue
        life.dispatch(action)
        port, = action.intended_recipients
        print(json.dumps(dict(utterance=action.payload_bytes.decode("utf-8"), port=port,
                              values=values)), flush=True)
        response = reply(port, context, action.payload_bytes)
        if not response:
            row.update(error="provider returned no receipt", source=port,
                       expression=action.payload_bytes.decode("utf-8"))
            continue
        # Work proceeds while the actual reply is unread. The world save/restore
        # keeps the issue-time forecast independently of any full body snapshot.
        gap = truncate_utf8_safe(unread[unread_position:], args.gap)
        if len(gap) < 512:
            raise ValueError("source exhausted before a complete cross-block gap")
        deliver(life, "book", gap)
        unread_position += len(gap)
        resume_world(life)
        comparison = {}
        _, settlement = deliver(life, port, response, action=action, comparison=comparison)
        body.contacts = ContactEpisodeArchive(archive_path, args.sha256)
        held_out = truncate_utf8_safe(pages[args.episodes + episode], 132)
        deliver(life, "book", held_out, comparison=comparison)
        paired = compare_next(life, comparison, ports, held_out, args)
        row.update(port=port, expression=action.payload_bytes.decode("utf-8"),
                   response_bytes=len(response), settlement=settlement, paired=paired)
        print(json.dumps(row), flush=True)
    provider_calls = provider.delegate.calls if provider is not None else 0
    result = dict(source_cycle=body.cycle, device=args.device, offered_ports=ports,
                  elapsed_seconds=time.perf_counter()-started,
                  table_events=body.table.events, provider_calls=provider_calls,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
                  episodes=results)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
