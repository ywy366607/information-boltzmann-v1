"""One recurrent body for actual perception, expression and action consequences."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .compressed_checkpoint import checkpoint_stream
from .contact_policy import END, Concern, byte_prior, information, log_desirability, tilted
from .gated_deltanet import GatedDeltaNetLM
from .single_gdn_history import Event, History


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def frame(kind: str, endpoint: str, content: str) -> bytes:
    """Serialize an interface event without treating spelling as an event identity."""
    fields = json.dumps([kind, endpoint, content], ensure_ascii=False, separators=(",", ":"))
    return (fields + "\n").encode("utf-8")


def reply_prefix(context: str, endpoint: str, expression: str) -> bytes:
    return frame("context", "self", context) + reply_suffix(endpoint, expression)


def reply_suffix(endpoint: str, expression: str) -> bytes:
    return frame("sent", endpoint, expression) + b"Reply: "


def use_prefix(context: str, endpoint: str, expression: str) -> bytes:
    return frame("context", "self", context) + use_suffix(endpoint, expression)


def use_suffix(endpoint: str, expression: str) -> bytes:
    return frame("sent", endpoint, expression) + b"Later usefulness: "


class SingleGDN:
    def __init__(self, model: GatedDeltaNetLM, history: History, *, chunk: int, lr: float,
                 source: dict, state: torch.Tensor | None = None):
        if model.vocab_size != 256 or chunk < 1 or lr <= 0:
            raise ValueError("the body requires a byte vocabulary, positive chunk and learning rate")
        self.model, self.history, self.chunk = model, history, chunk
        self.device = next(model.parameters()).device
        self.state = model.initial_state(1) if state is None else state.detach().to(self.device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=self.device.type == "cuda")
        self.source, self.cursor = source, 0
        self.updates = 0
        self.last_use: dict | None = None

    @classmethod
    def inherit(cls, path: Path, sha256: str, history: History, *, device: str,
                chunk: int, lr: float, spool: Path) -> SingleGDN:
        if digest_file(path) != sha256:
            raise ValueError("trusted local source checkpoint SHA-256 differs")
        with checkpoint_stream(path, spool_directory=spool) as stream:
            saved = torch.load(stream, map_location="cpu", weights_only=False)
        config, engine = saved["config"], saved["engine"]
        backbone = GatedDeltaNetLM(**config["native_body"]["backbone"])
        model = saved["model"]
        prefix = "body.base."
        backbone.load_state_dict({k[len(prefix):]: v for k, v in model.items() if k.startswith(prefix)})
        carry = engine["recurrent"]
        expected = backbone.state_shape(1)
        if carry.shape[:-1] != expected[:-1] or carry.shape[-1] < expected[-1]:
            raise ValueError("legacy state does not begin with the native recurrent coordinates")
        state = carry[..., :expected[-1]].contiguous().clone()
        source = dict(checkpoint=str(path.resolve()), sha256=sha256, cycle=int(saved["cycle"]))
        if archive := config.get("causal_archive"):
            source["legacy_archive"] = dict(archive)
        pending = int(engine["pending"])
        del saved, engine, model, carry
        life = cls(backbone.to(device), history, chunk=chunk, lr=lr, source=source, state=state)
        with torch.no_grad():
            _, life.state = life.forward(bytes([pending]), life.state)
        return life

    def ids(self, data: bytes) -> torch.Tensor:
        return torch.tensor(list(data), dtype=torch.long, device=self.device)[None, :]

    def forward(self, data: bytes, state: torch.Tensor | None = None):
        if not data:
            raise ValueError("a recurrent step needs a nonempty input")
        for offset in range(0, len(data), self.chunk):
            logits, state, _ = self.model.predict_logits(self.ids(data[offset:offset+self.chunk]), state)
        return logits, state

    def loss(self, prefix: bytes, target: bytes, *, rematerialize: bool = True,
             state: torch.Tensor | None = None) -> torch.Tensor:
        """CE only on actual successor bytes. The carry stays differentiable across chunks."""
        if not prefix or not target:
            raise ValueError("a prediction has at least one prefix and one target byte")
        data = self.ids(prefix + target[:-1])
        labels = torch.full_like(data, -100)
        labels[:, len(prefix)-1:] = self.ids(target)
        if state is None:
            state = self.model.initial_state(1)
        total = state.new_zeros(())

        def block(inputs, expected, carry):
            logits, carry, _ = self.model.predict_logits(inputs, carry)
            error = F.cross_entropy(logits.flatten(0, 1), expected.flatten(), reduction="sum")
            return error, carry

        for inputs, expected in zip(data.split(self.chunk, dim=1), labels.split(self.chunk, dim=1)):
            if rematerialize and torch.is_grad_enabled():
                error, state = checkpoint(block, inputs, expected, state, use_reentrant=False)
            else:
                error, state = block(inputs, expected, state)
            total = total + error
        return total / len(target)

    @torch.no_grad()
    def preview(self, context: str, endpoint: str, expression: str, *, steps: int,
                seed: int | None = None) -> tuple[bytes, torch.Tensor]:
        """An arbitrarily long byte forecast can advance across the compute chunks."""
        if steps < 0:
            raise ValueError("preview steps must be nonnegative")
        logits, state = self.forward(reply_prefix(context, endpoint, expression))
        first = logits[0, -1].float().log_softmax(-1)
        distribution = first
        rng = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
        generated = bytearray()
        for step in range(steps):
            token = int(distribution.argmax() if rng is None else
                        torch.multinomial(distribution.exp(), 1, generator=rng))
            generated.append(token)
            if step+1 < steps:
                logits, state = self.forward(bytes([token]), state)
                distribution = logits[0, -1].float().log_softmax(-1)
        return bytes(generated), first

    def _batched_logits(self, streams: list[bytes], carry: torch.Tensor | None = None) -> torch.Tensor:
        width = max(map(len, streams))
        inputs = torch.tensor([list(stream.ljust(width, b"\0")) for stream in streams],
                              dtype=torch.long, device=self.device)
        parts = []
        for block in inputs.split(self.chunk, dim=1):
            logits, carry, _ = self.model.predict_logits(block, carry)
            parts.append(logits.float())
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def reply_views(self, context: str, actions: list[tuple[str, str]],
                    concern: Concern, *, condition_carry: torch.Tensor | None = None) -> torch.Tensor:
        """Read the same native response law used by learn(), under each alternative."""
        if condition_carry is None:
            condition_carry = self._condition_carry(context, concern)
        roots = [reply_suffix(endpoint, expression) for endpoint, expression in actions
                 for _ in concern.alternatives]
        carry = condition_carry.repeat(1, len(actions), 1)
        if not concern.observations:
            logits = self._batched_logits(roots, carry)
            laws = logits[torch.arange(len(roots), device=self.device),
                          [len(root)-1 for root in roots]].softmax(-1)
        else:
            streams = [root + view[:-1] for root in roots for view in concern.observations]
            logits = self._batched_logits(streams, carry.repeat_interleave(len(concern.observations), dim=1))
            masses = []
            for row, (root, view) in enumerate((r, v) for r in roots for v in concern.observations):
                positions = logits[row, len(root)-1:len(root)-1+len(view)].log_softmax(-1)
                masses.append(positions.gather(-1, self.ids(view).T).sum().exp())
            observed = torch.stack(masses).reshape(len(roots), -1)
            laws = torch.cat((observed, (1 - observed.sum(-1, keepdim=True)).clamp_min(0)), -1)
            laws = laws / laws.sum(-1, keepdim=True)
        return laws.reshape(len(actions), len(concern.alternatives), -1)

    def _condition_carry(self, context: str, concern: Concern) -> torch.Tensor:
        return torch.cat([self.forward(frame("context", "self", context + "\n" + alternative))[1]
                          for alternative in concern.alternatives], dim=1)

    def _use_logits(self, streams: list[bytes], carry: torch.Tensor | None = None) -> torch.Tensor:
        logits = self._batched_logits(streams, carry)
        ends = [len(stream)-1 for stream in streams]
        symbols = logits[torch.arange(len(streams), device=self.device), ends][:, [ord("+"), ord("-")]]
        return symbols[:, 0] - symbols[:, 1]

    def _grounded_use_logits(self, context: str, actions: list[tuple[str, str]]) -> torch.Tensor:
        return self._use_logits([use_prefix(context, endpoint, expression)
                                 for endpoint, expression in actions])

    def _rollout(self, logits, carry, prefix: bytes, *, first: list[int] | None,
                 samples: int, limit: int, rng: torch.Generator) -> list[bytes]:
        paths = [prefix] * (samples if first is None else samples * len(first))
        ended = [False] * len(paths)
        carry = carry.repeat(1, len(paths), 1)
        logits = logits.expand(len(paths), -1)
        for step in range(len(prefix), limit + 1):
            if first is not None and step == len(prefix):
                tokens = [byte for byte in first for _ in range(samples)]
            else:
                logp = byte_prior(logits, paths, limit)
                tokens = torch.multinomial(logp.exp(), 1, generator=rng).flatten().tolist()
            for i, byte in enumerate(tokens):
                if byte == END:
                    ended[i] = True
                if not ended[i]:
                    paths[i] += bytes([byte])
            if all(ended) or step == limit - 1:
                return paths
            ids = torch.tensor(tokens, dtype=torch.long, device=self.device)[:, None]
            logits, carry, _ = self.model.predict_logits(ids, carry)
            logits = logits[:, -1]
        return paths

    @torch.no_grad()
    def propose(self, context: str, endpoints: tuple[str, ...], concern: Concern | None, *,
                max_bytes: int, samples: int, branches: int, temperature: float,
                seed: int, contact_cost: float = 0.0, wait_prior: float = 0.25,
                trace: bool = False, references: tuple[Event, ...] = (),
                use_feedback: bool = False, speech: bool = True) -> dict:
        """Generate a joint contact and re-estimate the continuation law at every byte."""
        if not endpoints or len(set(endpoints)) != len(endpoints) or any(not e for e in endpoints):
            raise ValueError("distinct available endpoints are required")
        if min(max_bytes, samples, branches) < 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("generation budgets and temperature must be positive")
        if not math.isfinite(contact_cost) or contact_cost < 0 or not 0 < wait_prior < 1:
            raise ValueError("cost must be nonnegative and waiting must have positive support")
        act_rng = torch.Generator(device=self.device).manual_seed(seed)
        shadow_rng = torch.Generator(device=self.device).manual_seed(seed ^ 0x5A17)
        points = [(event.identity, "Reference:\n" + event.content) for event in references]
        if any(event.kind != "observe" or self.history.get(event.identity) != event for event in references):
            raise ValueError("a point must address an actual observation")
        forms = ([(None, None)] if speech else []) + points
        contacts = [(endpoint, source, text) for endpoint in endpoints for source, text in forms]
        if not contacts:
            return dict(endpoint=None, content=None, reference=None, routes=[None],
                        route_probabilities=[1.0], byte_decisions=[], evaluated_contacts=0)
        base_mass = [wait_prior] + [(1 - wait_prior) / len(contacts)] * len(contacts)
        root = torch.tensor(base_mass, device=self.device).log()
        root_h = torch.zeros_like(root)
        views: dict[tuple[str, str], float] = {}
        condition_carry = self._condition_carry(context, concern) if concern is not None else None
        use_carry = (self.forward(frame("context", "self", context))[1]
                     if use_feedback else None)
        guided = concern is not None or use_feedback

        def utility(endpoint: str, paths: list[bytes]) -> torch.Tensor:
            actions = [(endpoint, path.decode("utf-8")) for path in paths]
            missing = list(dict.fromkeys(a for a in actions if a not in views))
            for offset in range(0, len(missing), 8):
                batch = missing[offset:offset+8]
                values = root.new_zeros(len(batch))
                if concern is not None:
                    profiles = self.reply_views(context, batch, concern, condition_carry=condition_carry)
                    values = values + information(profiles)
                if use_feedback:
                    streams = [use_suffix(target, expression)
                               for target, expression in batch]
                    log_odds = self._use_logits(streams, use_carry.repeat(1, len(batch), 1))
                    values = values + 2 * log_odds.sigmoid() - 1
                views.update(zip(batch, values.tolist()))
            return root.new_tensor([views[a] - contact_cost for a in actions])

        starts = {}
        for index, (endpoint, _, point) in enumerate(contacts, 1):
            if point is not None:
                root_h[index] = (utility(endpoint, [point.encode()])[0] if guided
                                 else -contact_cost) / temperature
                continue
            logits, carry = self.forward(frame("compose", endpoint, context), self.state)
            logits = logits[:, -1]
            starts[index] = (logits, carry)
            if not guided:
                root_h[index] = -contact_cost / temperature
            else:
                paths = self._rollout(logits, carry, b"", first=None, samples=samples,
                                      limit=max_bytes, rng=shadow_rng)
                root_h[index] = log_desirability(utility(endpoint, paths), temperature)
        route = tilted(root, root_h)
        selected = int(torch.multinomial(route.exp(), 1, generator=act_rng))
        result = dict(endpoint=None, content=None, reference=None,
                      routes=[None, *[dict(endpoint=r, reference=src) for r, src, _ in contacts]],
                      route_probabilities=route.exp().tolist(), byte_decisions=[],
                      evaluated_contacts=0)
        if selected == 0:
            result["evaluated_contacts"] = len(views)
            return result
        endpoint, reference, point = contacts[selected-1]
        if point is not None:
            result.update(endpoint=endpoint, content=point, reference=reference,
                          evaluated_contacts=len(views))
            return result
        logits, carry = starts[selected]
        prefix = b""
        while len(prefix) < max_bytes:
            prior = byte_prior(logits, [prefix], max_bytes)[0]
            log_h = prior.new_zeros(prior.shape)
            options = []
            if guided:
                # Branch estimates are conditional on the next byte. Untested
                # branches retain the estimated mean desirability of this prefix.
                supported = int(torch.isfinite(prior).sum())
                options = prior.topk(min(branches, supported)).indices.tolist()
                if torch.isfinite(prior[END]) and END not in options:
                    options.append(END)
                tails = self._rollout(logits, carry, prefix, first=options, samples=samples,
                                      limit=max_bytes, rng=shadow_rng)
                estimates = log_desirability(utility(endpoint, tails).reshape(-1, samples),
                                             temperature)
                mass = prior[options]
                neutral = (mass + estimates).logsumexp(0) - mass.logsumexp(0)
                log_h = neutral.expand_as(prior).clone()
                log_h[options] = estimates
            policy = tilted(prior, log_h)
            byte = int(torch.multinomial(policy.exp(), 1, generator=act_rng))
            if trace:
                contrasts = (policy.exp() - prior.exp()).abs().sum() / 2
                result["byte_decisions"].append(dict(
                    offset=len(prefix), byte=byte, total_variation=float(contrasts),
                    log_probability_shift=float(policy[byte] - prior[byte]),
                    examined=options))
            if byte == END:
                break
            prefix += bytes([byte])
            if len(prefix) < max_bytes:
                values, carry, _ = self.model.predict_logits(self.ids(bytes([byte])), carry)
                logits = values[:, -1]
        result.update(endpoint=endpoint, content=prefix.decode("utf-8"),
                      evaluated_contacts=len(views))
        return result

    @torch.no_grad()
    def witness_nll(self, context: str, endpoint: str, target: str,
                    reply: tuple[str, str] | None = None) -> float:
        """Predict a later read under one evidence condition."""
        prefix = frame("context", "self", context)
        if reply is not None:
            prefix += frame("reply", *reply)
        return float(self.loss(prefix + frame("observe", endpoint, ""), target.encode()))

    @torch.no_grad()
    def _later_use(self, event: Event, receipt: Event, baseline: Event | None) -> dict:
        """Compare predictions of the same independent bytes before training on them."""
        sent = self.history.get(receipt.action)

        def error(reply: Event | None) -> float:
            evidence = (reply.endpoint, reply.content) if reply is not None else None
            return self.witness_nll(sent.context, event.endpoint, event.content, evidence)

        with_reply = error(receipt)
        without_reply = error(None)
        other_reply = error(baseline) if baseline is not None else without_reply
        result = dict(witness=event.identity, receipt=receipt.identity, action=sent.identity,
                      with_reply=with_reply, without_reply=without_reply, other_reply=other_reply,
                      gain=min(without_reply, other_reply)-with_reply)
        if baseline is not None:
            rival = self.history.get(baseline.action)
            if rival.context == sent.context and rival.content != sent.content:
                result["matched_action"] = rival.identity
                result["observed_log_odds"] = (other_reply - with_reply) * len(event.content.encode())
        return result

    def learn(self, event: Event) -> float | None:
        if event.seq != self.cursor + 1:
            raise ValueError("process the real journal in order")
        target = event.content.encode("utf-8")
        self.last_use = None
        error = None
        if event.kind != "sent":
            if event.action is not None:
                sent = self.history.get(event.action)
                prefix = reply_prefix(sent.context, sent.endpoint, sent.content)
                state = None
            else:
                prefix = frame("observe", event.endpoint, "")
                state = self.state
            self.optimizer.zero_grad(set_to_none=True)
            attachment = self.history.contact_use(event.identity)
            if attachment is not None:
                self.last_use = self._later_use(event, *attachment)
            context = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                       if self.device.type == "cuda" else nullcontext())
            with context:
                loss = self.loss(prefix, target, state=state)
                loss.backward()
                if self.last_use is not None:
                    sent = self.history.get(self.last_use["action"])
                    gain = max(-1.0, min(1.0, self.last_use["gain"]))
                    actions = [(sent.endpoint, sent.content)]
                    if "matched_action" in self.last_use:
                        rival = self.history.get(self.last_use["matched_action"])
                        actions.append((rival.endpoint, rival.content))
                    logits = self._grounded_use_logits(sent.context, actions)
                    if len(actions) == 1:
                        value = logits
                        label = value.new_full(value.shape, (1 + gain) / 2)
                    else:
                        value = logits[:1] - logits[1:]
                        label = value.new_full(value.shape, self.last_use["observed_log_odds"]).sigmoid()
                    credit = F.binary_cross_entropy_with_logits(value, label)
                    (0.25 * credit).backward()
                    if gain > 0:
                        expression = self.loss(frame("compose", sent.endpoint, sent.context),
                                               sent.content.encode())
                        (0.25 * gain * expression).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.updates += 1
            error = float(loss.detach())
        with torch.no_grad():
            _, self.state = self.forward(frame(event.kind, event.endpoint, event.content), self.state)
        self.cursor = event.seq
        return error

    def save(self, path: Path):
        snapshot = dict(schema=1, backbone=self.model.config_dict(), model=self.model.state_dict(),
                        optimizer=self.optimizer.state_dict(), state=self.state, source=self.source,
                        journal=self.history.identity, cursor=self.cursor, updates=self.updates)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(snapshot, stream)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temporary.unlink()
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def restore(cls, path: Path, history: History, *, device: str, chunk: int) -> SingleGDN:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["schema"] != 1 or saved["journal"] != history.identity or saved["cursor"] > history.tail:
            raise ValueError("checkpoint and event journal are not a continuation of the same life")
        model = GatedDeltaNetLM(**saved["backbone"])
        model.load_state_dict(saved["model"])
        life = cls(model.to(device), history, chunk=chunk, lr=saved["optimizer"]["param_groups"][0]["lr"],
                   source=saved["source"], state=saved["state"])
        life.optimizer.load_state_dict(saved["optimizer"])
        life.optimizer.param_groups[0]["fused"] = life.device.type == "cuda"
        life.cursor, life.updates = saved["cursor"], saved["updates"]
        return life
