"""Same-source native successor ablation on actual reader text and archived receipts."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import torch
from torch.nn import functional as F

from scripts.ib_local.causal_medium import CausalMedium


HORIZONS = (32, 512)
CONTEXT_BYTES = 64
SPAN_BYTES = 48


def reader_passages(path, count):
    payload = path.read_bytes()
    end = re.search(rb"(?im)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG", payload)
    if end is not None:
        payload = payload[:end.start()]
    lesson = re.search(rb"(?im)^lesson (?:I\.|1[.\r]?$)", payload)
    if lesson is not None:
        payload = payload[lesson.start():]
    else:
        start = re.search(rb"(?im)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", payload)
        if start is not None:
            payload = payload[start.end():]
    span = CONTEXT_BYTES + HORIZONS[-1] + SPAN_BYTES
    if len(payload) < count * span:
        raise ValueError(f"insufficient independent passages in {path}")
    stride = len(payload) // count
    return [(payload[i:i + CONTEXT_BYTES],
             tuple(payload[i + CONTEXT_BYTES + h:i + CONTEXT_BYTES + h + SPAN_BYTES]
                   for h in HORIZONS))
            for i in range(0, count * stride, stride)]


def matched_gap(prediction, target):
    """Positive when the actual horizons win over the same targets swapped."""
    matched = (prediction - target).square().mean()
    swapped = (prediction - target.flip(0)).square().mean()
    return matched, swapped - matched


def nll(model, payload, start):
    logits, _, _ = model.preview(payload[:-1], start, history=0)
    target = torch.tensor(list(payload[1:]), device=logits.device)
    return F.cross_entropy(logits[0], target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--contact-archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-passages", type=int, default=12)
    parser.add_argument("--eval-passages", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--latent-weight", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (args.train.resolve() == args.heldout.resolve()
            or min(args.train_passages, args.eval_passages, args.epochs) < 1
            or min(args.lr, args.latent_weight) <= 0):
        parser.error("a positive study budget and disjoint readers are required")

    total_start = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = CausalMedium.inherit(args.source, args.digest, device=args.device,
                                 spool=args.out.parent, table_storage=args.out.parent / "successor-table")
    start = model.body.initial_state(1).detach()
    cuda = start.is_cuda
    train = reader_passages(args.train, args.train_passages)
    test = reader_passages(args.heldout, args.eval_passages)
    with closing(sqlite3.connect(args.contact_archive.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        contacts = db.execute("""
            SELECT port, context, expression, receipt, action_id, event_id FROM contacts ORDER BY id
        """).fetchall()
    if (len(contacts) != 2 or contacts[0][0] == contacts[1][0]
            or contacts[0][1:3] != contacts[1][1:3]
            or any(not row[3] for row in contacts)):
        raise ValueError("use the archived same-context, same-expression port intervention pair")

    @torch.no_grad()
    def evidence(payload):
        return model.encoder(model.neutral_span(payload))

    train_target = torch.stack([torch.stack([evidence(p) for p in spans]) for _, spans in train])
    center = train_target.mean(dim=(0, 1))
    scale = (train_target - center).square().mean().sqrt().clamp_min(1e-6)
    test_target = torch.stack([torch.stack([evidence(p) for p in spans]) for _, spans in test])
    contact_target = torch.stack([evidence(row[3]) for row in contacts])
    teacher_seconds = time.perf_counter() - total_start

    @torch.no_grad()
    def assess():
        continuations, forecasts = [], []
        for context, _ in test:
            continuations.append(nll(model, context, start))
            forecasts.append(model.future_span(context, HORIZONS, state=start, history=0))
        forecast = (torch.stack(forecasts) - center) / scale
        target = (test_target - center) / scale
        losses = (forecast - target).square().mean(dim=(0, 2))
        horizon_margin = (forecast - target.flip(1)).square().mean() - losses.mean()
        shuffled = (forecast - target.roll(1, 0)).square().mean() - losses.mean()
        predicted = torch.cat([model.future_span(
            context + b"\n" + port.encode() + b"\n" + expression, (512,),
            state=start, history=0) for port, context, expression, *_ in contacts])
        _, port_margin = matched_gap((predicted - center) / scale, (contact_target - center) / scale)
        return dict(nll=float(torch.stack(continuations).mean()), latent_mse=losses.tolist(),
                    horizon_margin=float(horizon_margin), other_context_margin=float(shuffled),
                    receipt_port_margin=float(port_margin),
                    forecast_spread=float(forecast.var(dim=(0, 1), unbiased=False).mean()))

    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    before = assess()
    model.body.requires_grad_(True)
    params = list(model.body.parameters())
    report = dict(
        source_cycle=model.cycle, source_sha256=args.digest, horizons_bytes=HORIZONS,
        training_reader=dict(path=str(args.train), sha256=hashlib.sha256(args.train.read_bytes()).hexdigest()),
        heldout_reader=dict(path=str(args.heldout), sha256=hashlib.sha256(args.heldout.read_bytes()).hexdigest()),
        contact_ids=[list(row[4:]) for row in contacts], provider_calls=0,
        train_passages=len(train), heldout_passages=len(test), epochs=args.epochs,
        unique_train_bytes=len(train) * (CONTEXT_BYTES + len(HORIZONS) * SPAN_BYTES),
        latent_weight=args.latent_weight, lr=args.lr, setup_and_targets_seconds=teacher_seconds,
        shared_initial=before, arms={},
    )
    for name, weight in (("language", 0.0), ("language_and_successor", args.latent_weight)):
        arm_start = time.perf_counter()
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=False)
        if cuda:
            torch.cuda.reset_peak_memory_stats(start.device)
        curve = []
        for epoch in range(args.epochs):
            ce_total, latent_total = 0.0, 0.0
            for i, (condition, targets) in enumerate(train):
                optimizer.zero_grad(set_to_none=True)
                for payload in (condition, *targets):
                    ce = nll(model, payload, start) / (1 + len(targets))
                    ce.backward()
                    ce_total += float(ce.detach())
                if weight:
                    prediction = model.future_span(condition, HORIZONS, state=start, history=0)
                    latent = ((prediction - train_target[i]) / scale).square().mean()
                    (weight * latent).backward()
                    latent_total += float(latent.detach())
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
            metrics = assess()
            curve.append(dict(epoch=epoch + 1, ce=ce_total / len(train),
                              latent=latent_total / len(train) if weight else None, **metrics))
            print(json.dumps(dict(arm=name, **curve[-1])), flush=True)
        report["arms"][name] = dict(
            optimizer_updates=len(train) * args.epochs, curve=curve,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(start.device) if cuda else None,
            wall_seconds=time.perf_counter() - arm_start,
        )
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
