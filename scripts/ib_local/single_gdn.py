"""One recurrent body for actual perception, expression and action consequences."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .compressed_checkpoint import checkpoint_stream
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
    return (frame("context", "self", context) + frame("sent", endpoint, expression)
            + b"Reply: ")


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

    @torch.no_grad()
    def draft(self, endpoint: str, *, steps: int) -> bytes:
        if steps < 0:
            raise ValueError("draft steps must be nonnegative")
        logits, shadow = self.forward(frame("compose", endpoint, ""), self.state)
        data = bytearray()
        for step in range(steps):
            token = int(logits[0, -1].argmax())
            data.append(token)
            if step+1 < steps:
                logits, shadow = self.forward(bytes([token]), shadow)
        return bytes(data)

    @torch.no_grad()
    def choose(self, context: str, candidates: list[tuple[str, str]], *, steps: int) -> dict:
        """Use the tied decoder to read candidate consequences and select, including waiting."""
        if not 1 <= len(candidates) <= 9:
            raise ValueError("choose accepts one to nine candidates, plus the option to wait")
        alternatives = [{"index": 0, "action": "wait"}]
        for index, (endpoint, expression) in enumerate(candidates, 1):
            predicted, _ = self.preview(context, endpoint, expression, steps=steps)
            alternatives.append(dict(index=index, endpoint=endpoint, expression=expression,
                                     predicted=predicted.decode("utf-8", "replace")))
        query = frame("choose", "self", context) + json.dumps(alternatives, ensure_ascii=False).encode()
        logits, _ = self.forward(query + b"\nChoice: ", self.state)
        scores = logits[0, -1, ord("0"):ord("0")+len(alternatives)]
        return {"choice": int(scores.argmax()), "alternatives": alternatives,
                "probabilities": scores.float().softmax(-1).cpu().tolist()}

    def learn(self, event: Event) -> float | None:
        if event.seq != self.cursor + 1:
            raise ValueError("process the real journal in order")
        target = event.content.encode("utf-8")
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
            context = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                       if self.device.type == "cuda" else nullcontext())
            with context:
                loss = self.loss(prefix, target, state=state)
                loss.backward()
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
