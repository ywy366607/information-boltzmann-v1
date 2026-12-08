"""Run the blueprint contact path on inherited state and real English pages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import torch

from scripts.ib_local.causal_contact_life import CausalContactLife
from scripts.ib_local.causal_medium import CausalMedium
from scripts.ib_local.event_world_ledger import (
    EventWorldStore, ParticipantObject, WorldEvent, truncate_utf8_safe,
)
from scripts.ib_local.mother_reply_world import StrictToddlerMother


def deliver(life, port, content, *, action=None, comparison=None):
    world = life.world
    event = WorldEvent(world.next_id("event"), port, ("mengli",), "directed_private",
                       payload_bytes=content,
                       reply_to_action_ids=() if action is None else (action.action_id,),
                       causal_link_kind="autonomous" if action is None else "reaction")
    world.commit_event(event)
    report = None
    while world.cursors.get(("mengli", event.event_id), 0) < len(content):
        result = life.consume(event.event_id, comparison=comparison)
        if result is not None:
            report = result
    return event, report


def read_pages(path):
    return [paragraph.encode("utf-8") for paragraph in re.split(r"\n\s*\n", path.read_text("utf-8"))
            if len(paragraph) > 48]


def retrieve(pages, query):
    words = set(re.findall(rb"[A-Za-z]{3,}", query.lower()))
    return max(pages, key=lambda q: len(words.intersection(re.findall(rb"[A-Za-z]{3,}", q.lower()))))


def compare_next(life, comparison, ports, context, args):
    """Same next real input and sampling, with and without the attributed write."""
    rng = torch.Generator(device=life.medium.state.device)
    state, direction = life.medium.state, life.open_direction
    def probe():
        action, values = life.decide(ports, context, generator=rng.manual_seed(args.seed),
                                     contact_cost=args.credits_cost, available_bytes=4)
        contact = (None if action is None else
                   [action.intended_recipients[0], action.payload_bytes.decode("utf-8")])
        return dict(contact=contact, values=values)
    coupled = probe()
    try:
        life.medium.state, life.open_direction = comparison["state"], comparison["direction"]
        decoupled = probe()
    finally:
        life.medium.state, life.open_direction = state, direction
    return dict(coupled=coupled, decoupled=decoupled)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--book", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--spool", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--mother-root", type=Path)
    p.add_argument("--credits-cost", type=float, default=0.00001, help="contact reservation expressed in nats")
    p.add_argument("--gap", type=int, default=2048)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--seed", type=int, default=18)
    args = p.parse_args()
    if args.gap < 512 or args.episodes < 1:
        p.error("episodes require at least one cross-block gap")
    started = time.perf_counter()
    body = CausalMedium.inherit(args.source, args.sha256, device=args.device, spool=args.spool)
    world = EventWorldStore()
    ports = ["book"]
    provider = None
    if args.mother_root is not None:
        sys.path.append(str(args.mother_root.resolve()))
        ports.append("mother")
    for port in ports:
        world.register_object(ParticipantObject(port, port.title()))
    life = CausalContactLife(body, world)
    rng = torch.Generator(device=body.state.device).manual_seed(args.seed)
    pages = read_pages(args.book)
    results = []

    unread = b"\n\n".join(pages[args.episodes + 5:])
    unread_position = 0
    for episode in range(args.episodes):
        context = truncate_utf8_safe(pages[episode], 132)
        source, _ = deliver(life, "book", context)
        life.world.share_read_passage(source.event_id, 0, len(context))
        ref = life.world.shared_passage
        action, values = life.decide(ports, context, generator=rng, reference=ref,
                                     contact_cost=args.credits_cost, available_bytes=12)
        row = dict(values=values, context=context.decode("utf-8"))
        results.append(row)
        if action is None:
            print(json.dumps(row), flush=True)
            continue
        life.dispatch(action)
        port, = action.intended_recipients
        print(json.dumps(dict(utterance=action.payload_bytes.decode("utf-8"), port=port,
                              values=values)), flush=True)
        if port == "mother":
            if provider is None:
                provider = StrictToddlerMother(policy="responsive_v3")
            text = action.payload_bytes.decode("utf-8")
            utterance = provider.reply([("mother", context.decode("utf-8")), ("child", text)])
            if not utterance:
                row.update(error="provider returned no receipt", source=port, expression=text)
                continue
            response = utterance.encode("utf-8")
        else:
            response = retrieve(pages[args.episodes:], action.payload_bytes)
        # Work proceeds while the actual reply is unread. The world save/restore
        # keeps the issue-time forecast independently of any full body snapshot.
        gap = truncate_utf8_safe(unread[unread_position:], args.gap)
        if len(gap) < 512:
            raise ValueError("source exhausted before a complete cross-block gap")
        deliver(life, "book", gap)
        unread_position += len(gap)
        resumed = EventWorldStore()
        resumed.load_state_dict(json.loads(json.dumps(life.world.state_dict())))
        life.world = resumed
        comparison = {}
        _, settlement = deliver(life, port, response, action=action, comparison=comparison)
        held_out = truncate_utf8_safe(pages[args.episodes + episode], 132)
        deliver(life, "book", held_out, comparison=comparison)
        paired = compare_next(life, comparison, ports, held_out, args)
        row.update(port=port, expression=action.payload_bytes.decode("utf-8"),
                   response_bytes=len(response), settlement=settlement, paired=paired)
        print(json.dumps(row), flush=True)
    provider_calls = provider.delegate.calls if provider is not None else 0
    result = dict(source_cycle=body.cycle, device=args.device, elapsed_seconds=time.perf_counter()-started,
                  table_events=body.table.events, provider_calls=provider_calls,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
                  episodes=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
