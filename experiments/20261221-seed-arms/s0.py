"""S0-CE and S0 seed arms (Claude). Expires 2027-01-05.

Both arms share one learner and one protocol adapter; they differ in one
factor only: how a relay task is answered.

* Learner: a small causal byte transformer trained online.  Each tick it
  scores the new observation before learning from it (``nll_bits``), then
  takes one optimiser step on that observation plus a replay of recent
  experience lines.  Knowledge of a responder's relation lives in the
  weights (the parameter carrier); answers are decoded from the prompt
  ``→名：X ｜ 名回：``, the same shape as the world's bystander demonstrations.
* Protocol adapter (declared scaffold, shared by every arm, not counted as a
  learned ability): parses confirmations, receipts and task notices, binds
  outputs to action ids by its own tick, and renders actions.  Plain tasks
  are answered by copying the given token (or 无法完成).
* S0-CE answers every relay task at once from prediction and never asks:
  it learns only from what it happens to observe (passive imitation).
* S0 chooses, per relay task, between asking the named responder and
  answering from prediction, by value minus cost: answering is worth its
  probability of being right, asking is worth (almost) certain success
  minus the contact price ``ask_cost``.  Its own asks come back as receipts
  and become experience lines.
  - Calibration by self-check (H-C3): before every ask S0 has already
    guessed; the receipt checks the guess for free, and the settlement of a
    direct answer (完成/答错) checks it too.  The chance of being right is
    the recent per-responder hit rate of such checks, not the model's own
    probability (which proved overconfident in H-C2).
  - Practice by marginal value of information (H-C3b): when idle, S0 asks a
    responder a fresh string if (estimated rise in hit rate per example) x
    relay-task rate x ``horizon`` > 1, i.e. if the contacts one more example
    is expected to save later exceed the one it costs now.  The rise is the
    slope of recent self-checks; before ``warmup`` checks the optimistic
    bound (1 - hit rate) stands in.  (H-C3 used the total, not the marginal,
    value and practised almost every idle tick.)
* ``step_with_inquiry(obs, preview)`` is the junction S1 uses: when the
  preview reports a unique candidate for an ask, it is taken as an answer.

Everything that decides behaviour is saved: weights, optimiser, context
bytes, adapter state and torch RNG, so a restore reproduces the uninterrupted
life bit for bit in deterministic mode.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_ISSUED = re.compile(r"【界膜】签发 拍=(\d+) 行动号=(a\d+) 摘要=([0-9a-f]{8})")
_RECEIPT = re.compile(r"【回执 行动号=(a\d+) 来自=([^】]+)】([^\n]*)\n")
_TASK = re.compile(r"任务#(\d+) 限(\d+)拍 回报暗号(?: ([0-9a-z]+))?")
_RELAY = re.compile(r"任务#(\d+) 限(\d+)拍 回报(\S+?)对([0-9a-z]+)的回信")
_CLOSED = re.compile(r"任务#(\d+) (完成|答错|逾期)")
_ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"
CANNOT = "无法完成"


def experience_line(name: str, x: str, y: str) -> str:
    return f"→{name}：{x} ｜ {name}回：{y}\n"


def _addressee(line: str) -> str:
    return line[1:].split("：", 1)[0]


# --------------------------------------------------------------------------
# Learner
# --------------------------------------------------------------------------
class _Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        att = att.masked_fill(mask[:t, :t], float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class ByteLM(nn.Module):
    """Causal byte model.  One-hot inputs (no embedding gather) and explicit
    attention keep every op deterministic on CUDA."""

    def __init__(self, d: int, layers: int, heads: int, ctx: int):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Parameter(torch.randn(256, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(ctx, d) * 0.02)
        self.blocks = nn.ModuleList(_Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256)
        self.register_buffer("mask", torch.ones(ctx, ctx, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        x = F.one_hot(idx, 256).to(self.emb.dtype) @ self.emb + self.pos[:t]
        for blk in self.blocks:
            x = blk(x, self.mask)
        return self.head(self.ln(x))


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------
class S0:
    """``arm`` is "s0" (active) or "s0ce" (passive imitation)."""

    def __init__(self, arm: str = "s0", seed: int = 0, device: str = "auto", d: int = 192, layers: int = 4,
                 heads: int = 4, ctx: int = 640, lr: float = 1e-3, replay: int = 8, replay_keep: int = 512,
                 ask_cost: float = 0.25, answer_margin: int = 2, max_answer_bytes: int = 16,
                 check_window: int = 16, horizon: float = 300.0, shots: int = 6, warmup: int = 16):
        if arm not in ("s0", "s0ce"):
            raise ValueError(arm)
        self.arm = arm
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        self.uses_cuda = self.device.type == "cuda"
        self.env = None
        torch.manual_seed(seed)
        self.model = ByteLM(d, layers, heads, ctx).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.replay, self.replay_keep = int(replay), int(replay_keep)
        self.tau = 1.0 - float(ask_cost)   # answer from prediction iff p >= 1 - price of asking
        self.answer_margin = int(answer_margin)
        self.max_answer_bytes = int(max_answer_bytes)
        self.gen = torch.Generator().manual_seed(seed + 1)  # replay sampling, on CPU
        self.context = b""
        self.check_window, self.horizon, self.shots = int(check_window), float(horizon), int(shots)
        self.warmup = int(warmup)
        self.st = {"tick": -1, "sent": {}, "bound": {}, "queue": [], "tasks": {}, "experience": [],
                   "checks": {}, "seen": {}, "practising": {},
                   "counts": {"asked": 0, "predicted": 0, "from_receipt": 0, "copied": 0, "inquiry": 0,
                              "practice": 0}}

    # -- learner ---------------------------------------------------------------
    def _tensor(self, data: bytes) -> torch.Tensor:
        return torch.tensor(list(data), dtype=torch.long, device=self.device).unsqueeze(0)

    def _learn(self, obs: bytes) -> float | None:
        """Score ``obs`` before learning (bits), then one optimiser step."""
        self.model.train()
        losses = []
        nll_bits = None
        if obs:
            keep = max(0, self.model.ctx - len(obs) - 1)
            seq = (self.context[-keep:] if keep else b"") + obs
            seq = seq[-self.model.ctx:]
            n_obs = min(len(obs), len(seq) - 1)
            idx = self._tensor(seq)
            logits = self.model(idx[:, :-1])[:, -n_obs:]
            ce = F.cross_entropy(logits.reshape(-1, 256), idx[:, -n_obs:].reshape(-1), reduction="sum")
            nll_bits = float(ce.detach()) / math.log(2)
            losses.append(ce / n_obs)
            self.context = (self.context + obs)[-self.model.ctx:]
        lines = self.st["experience"]
        if lines and self.replay:
            # Episodes, not single lines: several experiences with the same
            # addressee in one sequence, so the gradient runs through "answer
            # from the earlier examples in context" (learning to learn, #61).
            batch = []
            for i in torch.randint(len(lines), (min(self.replay, len(lines)),), generator=self.gen).tolist():
                same = [ln for ln in lines if _addressee(ln) == _addressee(lines[i])]
                order = torch.randperm(len(same), generator=self.gen).tolist()[:self.shots + 1]
                batch.append("".join(same[j] for j in order).encode("utf-8")[-self.model.ctx:])
            width = max(len(b) for b in batch)
            idx = torch.zeros(len(batch), width, dtype=torch.long, device=self.device)
            weight = torch.zeros(len(batch), width - 1, device=self.device)
            for i, b in enumerate(batch):
                idx[i, :len(b)] = torch.tensor(list(b), device=self.device)
                weight[i, :len(b) - 1] = 1.0
            logits = self.model(idx[:, :-1])
            ce = F.cross_entropy(logits.reshape(-1, 256), idx[:, 1:].reshape(-1), reduction="none")
            losses.append((ce * weight.reshape(-1)).sum() / weight.sum())
        if losses:
            self.opt.zero_grad(set_to_none=True)
            sum(losses).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
        return nll_bits

    @torch.no_grad()
    def predict(self, name: str, x: str) -> tuple[str, float]:
        """Greedy answer to ``→name：x`` and its probability under the model.
        The prompt carries the most recent experiences with ``name``: the fast
        carrier (in-context) ahead of the slow one (weights), as in #60."""
        self.model.eval()
        shots = [ln for ln in self.st["experience"] if _addressee(ln) == name][-self.shots:] if self.shots else []
        seq = bytearray(("".join(shots) + f"→{name}：{x} ｜ {name}回：").encode("utf-8"))
        start, logp = len(seq), 0.0
        for _ in range(self.max_answer_bytes + 1):
            probs = self.model(self._tensor(bytes(seq[-self.model.ctx:])))[0, -1].float().softmax(-1)
            b = int(probs.argmax())
            logp += math.log(max(float(probs[b]), 1e-30))
            if b == 10:  # newline ends the reply
                break
            seq.append(b)
        else:
            return "", 0.0
        return bytes(seq[start:]).decode("utf-8", errors="replace").strip(), math.exp(logp)

    # -- adapter ---------------------------------------------------------------
    def _parse(self, text: str) -> None:
        st = self.st
        for t, aid, _ in _ISSUED.findall(text):
            job = st["sent"].pop(t, None)
            if job is not None:
                st["bound"][aid] = job
        for aid, _src, reply in _RECEIPT.findall(text):
            job = st["bound"].pop(aid, None)
            if job and job[0] == "ask":
                _, tid, name, x, guess = job
                st["experience"].append(experience_line(name, x, reply.strip()))
                del st["experience"][:-self.replay_keep]
                self._check(name, guess == reply.strip())
                st["practising"].pop(name, None)
                task = st["tasks"].get(tid)
                if task and not task["answered"]:
                    task["answered"] = True
                    st["queue"].append([tid, reply.strip()])
                    st["counts"]["from_receipt"] += 1
        for tid, _limit, token in _TASK.findall(text):
            if tid not in st["tasks"]:
                st["tasks"][tid] = {"kind": "plain", "answered": True}
                st["queue"].append([tid, token or CANNOT])
                st["counts"]["copied"] += 1
        for tid, limit, name, x in _RELAY.findall(text):
            if tid not in st["tasks"]:
                st["seen"].setdefault(name, [st["tick"], 0])[1] += 1
                st["tasks"][tid] = {"kind": "relay", "name": name, "x": x, "answered": False, "asked": False,
                                    "due": st["tick"] + int(limit) - self.answer_margin}
        for tid, status in _CLOSED.findall(text):
            task = st["tasks"].pop(tid, None)
            if task and task.get("direct"):
                self._check(task["name"], status == "完成")

    def _check(self, name: str, hit: bool) -> None:
        if self.arm == "s0ce":
            return
        window = self.st["checks"].setdefault(name, [])
        window.append(int(hit))
        del window[:-self.check_window]
        history = self.st.setdefault("history", {}).setdefault(name, [])
        history.append(int(hit))
        del history[:-128]

    def marginal_gain(self, name: str) -> float | None:
        """Estimated rise in hit rate per extra check (least-squares slope
        over the last 64 checks); None until there are enough to estimate."""
        h = self.st.get("history", {}).get(name, [])[-64:]
        if len(h) < self.warmup:
            return None
        n = len(h)
        mx, my = (n - 1) / 2, sum(h) / n
        sxx = sum((i - mx) ** 2 for i in range(n))
        return sum((i - mx) * (y - my) for i, y in enumerate(h)) / sxx

    def hit_rate(self, name: str) -> float:
        window = self.st["checks"].get(name, [])
        return (sum(window) + 1) / (len(window) + 2)

    def _answer(self, name: str, x: str, preview) -> str:
        """What the body would actually answer: the organisation layer's
        unique candidate if it has one, else the learner's prediction.  The
        self-checks score this, so S0 and S1 share one known/unknown."""
        if preview is not None:
            seen = preview(f"→{name}：{x}\n".encode("utf-8"))
            if seen.get("status") == "candidate" and seen.get("answer") is not None:
                return str(seen["answer"])
        return self.predict(name, x)[0]

    def _practice(self, preview) -> bytes:
        st = self.st
        for name in sorted(st["seen"]):
            if st["tick"] - st["practising"].get(name, -10**9) < 64:
                continue                          # one practice ask in flight per responder
            first, n_tasks = st["seen"][name]
            rate = n_tasks / max(1, st["tick"] - first + 1)
            # Marginal value of one more example: what it is expected to save in
            # later contacts.  Until the gain can be estimated, the optimistic
            # bound (everything still unknown) decides, for ``warmup`` checks.
            gain = self.marginal_gain(name)
            bound = (1.0 - self.hit_rate(name)) if gain is None else max(0.0, gain)
            if bound * rate * self.horizon <= 1.0:
                continue
            n = 4 + int(torch.randint(3, (1,), generator=self.gen))
            x = "".join(_ALNUM[i] for i in torch.randint(len(_ALNUM), (n,), generator=self.gen).tolist())
            guess = self._answer(name, x, preview)
            st["practising"][name] = st["tick"]
            st["counts"]["practice"] += 1
            return self._emit(["ask", None, name, x, guess], f"→{name}：{x}\n")
        return b""

    def _emit(self, job: list, raw: str) -> bytes:
        self.st["sent"][str(self.st["tick"])] = job
        return raw.encode("utf-8")

    def _decide(self, preview) -> bytes:
        st = self.st
        if st["queue"]:
            tid, answer = st["queue"].pop(0)
            return self._emit(["answer", tid], f"→委托者：#{tid} {answer}\n")
        for tid in sorted(st["tasks"], key=int):
            task = st["tasks"][tid]
            if task["kind"] != "relay" or task["answered"]:
                continue
            name, x = task["name"], task["x"]
            ask = f"→{name}：{x}\n"
            if preview is not None and not task["asked"]:
                seen = preview(ask.encode("utf-8"))
                if seen.get("status") == "candidate" and seen.get("answer") is not None:
                    task["answered"] = task["direct"] = True  # its settlement checks the body's answer
                    st["counts"]["inquiry"] += 1
                    return self._emit(["answer", tid], f"→委托者：#{tid} {seen['answer']}\n")
            if self.arm == "s0ce":
                guess, _p = self.predict(name, x)
                task["answered"] = True
                st["counts"]["predicted"] += 1
                return self._emit(["answer", tid], f"→委托者：#{tid} {guess}\n")
            if task["asked"]:
                if st["tick"] < task["due"]:
                    continue                      # still waiting for the receipt
                guess, _p = self.predict(name, x)  # out of time: answer from prediction
                task["answered"] = True
                st["counts"]["predicted"] += 1
                return self._emit(["answer", tid], f"→委托者：#{tid} {guess}\n")
            guess, _p = self.predict(name, x)
            if self.hit_rate(name) >= self.tau:
                task["answered"] = task["direct"] = True
                st["counts"]["predicted"] += 1
                return self._emit(["answer", tid], f"→委托者：#{tid} {guess}\n")
            task["asked"] = True
            st["counts"]["asked"] += 1
            return self._emit(["ask", tid, name, x, guess], ask)
        return self._practice(preview) if self.arm == "s0" else b""

    # -- body interface --------------------------------------------------------
    def step_with_inquiry(self, obs: bytes, preview):
        t0 = time.perf_counter()
        self.st["tick"] += 1
        self._parse(obs.decode("utf-8", errors="replace"))
        nll_bits = self._learn(obs)
        t1 = time.perf_counter()
        action = self._decide(preview)
        info = {"costs": {"learn_s": t1 - t0, "decide_s": time.perf_counter() - t1}}
        if nll_bits is not None:
            info["nll_bits"] = nll_bits
        return action, info

    def step(self, obs: bytes):
        return self.step_with_inquiry(obs, None)

    def save(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "context": self.context,
                    "st": json.dumps(self.st, ensure_ascii=False), "gen": self.gen.get_state()},
                   Path(path) / "s0.pt")

    def restore(self, path: str) -> None:
        blob = torch.load(Path(path) / "s0.pt", map_location=self.device, weights_only=False)
        self.model.load_state_dict(blob["model"])
        self.opt.load_state_dict(blob["opt"])
        self.context = blob["context"]
        self.st = json.loads(blob["st"])
        self.gen.set_state(blob["gen"].cpu())

    def probe(self, obs: bytes, candidates: list[bytes]) -> list[float]:
        return [0.0 for _ in candidates]

    def state_digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(self.st, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(self.context)
        for name, tensor in sorted(self.model.state_dict().items()):
            h.update(name.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        for group in self.opt.state_dict()["state"].values():
            for k, v in sorted(group.items()):
                if torch.is_tensor(v):
                    h.update(v.detach().cpu().contiguous().numpy().tobytes())
        h.update(self.gen.get_state().numpy().tobytes())
        return h.hexdigest()


def S0CE(**kwargs) -> S0:
    return S0(arm="s0ce", **kwargs)
