"""Real Umwelt / Membrane / Horizon Bridge for UnifiedCausalBody (16025-inherited).

Connects `UnifiedCausalBody` cleanly to:
- Real UTF-8 reader books (`early_reader.bin` + section index + topic search);
- Real safe arithmetic calculator (`tool` port);
- Real Mother caregiver port (pluggable live `DshMother` / `MotherReplyWorld` provider,
  with V13 automatic offline presence veto on HTTP 502 / transport failure);
- Streaming multi-span `DO` receipt ingestion (`ingest_receipt_chunk`) and
  Horizon-compatible vitals telemetry (`horizon_vitals.jsonl`).
"""
from __future__ import annotations

import ast
import json
import operator
from pathlib import Path
import re
import time
from typing import Callable

from scripts.ib_local.unified_causal_body import UnifiedCausalBody
from scripts.ib_local.unified_membrane_archive import (
    MembraneAct,
    MembraneObs,
    UmweltMembraneHost,
)


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_arithmetic(text: str) -> str:
    """Safely evaluate simple arithmetic expressions for the real `tool` port."""
    expr_match = re.search(r"([-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*\/\%]\s*[-+]?\d+(?:\.\d+)?)+)", text)
    if not expr_match:
        return "Calculator ready: provide an arithmetic expression such as 3 * 4 + 2."
    expr = expr_match.group(1)

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            right = _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return _SAFE_OPS[type(node.op)](_eval(node.left), right)
        raise ValueError("unsupported arithmetic node")

    try:
        val = _eval(ast.parse(expr, mode="eval"))
        if abs(val - round(val)) < 1e-9:
            return f"Calculation result: {expr} = {int(round(val))}."
        return f"Calculation result: {expr} = {val:.4f}."
    except Exception as exc:
        return f"Calculator error on {expr!r}: {exc}"


class RealBookShelf:
    """Bounded reader over real UTF-8 English book pages with keyword lookup."""

    def __init__(self, reader_dir: Path | None = None, pages: list[bytes] | None = None):
        self.pages: list[bytes] = []
        self.cursor: int = 0
        if pages is not None:
            self.pages = [p for p in pages if p.strip()]
        elif reader_dir is not None:
            bin_path = Path(reader_dir) / "early_reader.bin"
            sec_path = Path(reader_dir) / "early_reader.sections.json"
            raw = bin_path.read_bytes()
            sections = json.loads(sec_path.read_text(encoding="utf-8"))["sections"]
            for sec in sections:
                chunk = raw[sec["start"] : sec["end"]].decode("utf-8", errors="ignore").strip()
                for para in chunk.split("\n\n"):
                    clean = " ".join(para.split())
                    if len(clean) >= 48:
                        self.pages.append(clean.encode("utf-8"))
        if not self.pages:
            self.pages = [b"The garden path runs beside the quiet brook under warm sunlight."]

    def next_page(self) -> bytes:
        pg = self.pages[self.cursor % len(self.pages)]
        self.cursor += 1
        return pg

    def find_topic(self, query: str) -> bytes:
        words = [w.lower() for w in re.findall(r"[a-zA-Z]{3,}", query)]
        if words:
            for offset in range(len(self.pages)):
                idx = (self.cursor + offset) % len(self.pages)
                low = self.pages[idx].decode("utf-8", errors="ignore").lower()
                if any(w in low for w in words):
                    self.cursor = idx + 1
                    return self.pages[idx]
        return self.next_page()


class UnifiedUmweltBridge:
    """Live Umwelt Membrane session runner with Horizon vitals & V13 offline fault tolerance."""

    def __init__(
        self,
        body: UnifiedCausalBody,
        books: RealBookShelf,
        *,
        mother_responder: Callable[[list[tuple[str, str]], bytes], list[str] | str | None] | None = None,
        vitals_path: Path | None = None,
        allowed_ports: tuple[str, ...] = ("mother", "book", "tool"),
    ):
        self.body = body
        self.books = books
        self.host = UmweltMembraneHost(allowed_ports)
        self.mother_responder = mother_responder
        if mother_responder is None:
            # V13 honest presence: if no Mother endpoint is attached, mark `mother` offline!
            self.host.set_port_presence("mother", False)
        self.vitals_path = Path(vitals_path) if vitals_path is not None else None
        if self.vitals_path is not None:
            self.vitals_path.parent.mkdir(parents=True, exist_ok=True)
        self.transcript: list[tuple[str, str]] = []
        self.turn_count: int = 0

    def _emit_vital(self, record: dict) -> None:
        if self.vitals_path is None:
            return
        with self.vitals_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def step_cycle(
        self,
        *,
        read_pages: int = 1,
        delayed_interleave_pages: int = 1,
        idle_ticks: int = 2,
        learn: bool = True,
        seed: int | None = None,
    ) -> dict:
        """Execute one authentic Umwelt life cycle across the Membrane."""
        t0 = time.monotonic()
        self.turn_count += 1
        obs_records = []
        for _ in range(max(1, int(read_pages))):
            pg = self.books.next_page()
            obs = MembraneObs(port="book", payload=pg, tick=self.body.tick + 1)
            obs_records.append(self.body.observe_passive(obs, learn=learn))

        decision = self.body.decide_and_act(
            self.host,
            max_bytes=48,
            fork_k=4,
            fork_horizon=4,
            expiry_horizon=40,
            seed=seed,
        )

        settlement_info = None
        delivery_status = "silent"
        if decision["spoke"]:
            act: MembraneAct = decision["act"]
            child_text = act.utterance.decode("utf-8", errors="ignore")
            self.transcript.append(("child", child_text))
            self.transcript = self.transcript[-16:]

            # Real cross-window delay: interleave real book pages + Block-B folded idle ticks
            for _ in range(max(0, int(delayed_interleave_pages))):
                inter_pg = self.books.next_page()
                self.body.observe_passive(
                    MembraneObs(port="book", payload=inter_pg, tick=self.body.tick + 1),
                    learn=learn,
                )
            if idle_ticks > 0:
                self.body.step_idle_folded(int(idle_ticks))

            spans: list[str] | None = None
            if act.port == "tool":
                spans = [safe_eval_arithmetic(child_text + " " + act.context.decode("utf-8", errors="ignore"))]
                delivery_status = "delivered_tool"
            elif act.port == "book":
                found = self.books.find_topic(child_text).decode("utf-8", errors="ignore")
                spans = [found]
                delivery_status = "delivered_book"
            elif act.port == "mother" and self.mother_responder is not None:
                try:
                    raw_reply = self.mother_responder(list(self.transcript), act.context)
                    if isinstance(raw_reply, str) and raw_reply.strip():
                        spans = [s.strip() for s in raw_reply.strip().split("\n") if s.strip()]
                    elif isinstance(raw_reply, list) and raw_reply:
                        spans = [str(s).strip() for s in raw_reply if str(s).strip()]
                    else:
                        spans = None
                except Exception:
                    # V13 graceful fault handling: HTTP 502 / offline marks mother absent without fabricating DO!
                    self.host.port_registry.record_outcome("mother", delivered=False)
                    self.host.set_port_presence("mother", False)
                    delivery_status = "mother_offline_veto"
                    spans = None

            if spans:
                # Deliver via streaming chunk API so multi-span arrival + completion decoupling is exercised natively
                for idx, sp in enumerate(spans):
                    is_last = idx == len(spans) - 1
                    chunk_res = self.body.ingest_receipt_chunk(
                        self.host,
                        act.action_id,
                        sp,
                        tick=self.body.tick + 1,
                        complete=is_last,
                        learn_chunk=False,
                    )
                    if is_last:
                        settlement_info = chunk_res["settlement"]
                if act.port == "mother":
                    self.transcript.append(("mother", " ".join(spans)))
                    self.transcript = self.transcript[-16:]
                    delivery_status = "delivered_mother"
        elif idle_ticks > 0:
            self.body.step_idle_folded(int(idle_ticks))

        wall_ms = (time.monotonic() - t0) * 1000.0
        vital = dict(
            turn=self.turn_count,
            tick=self.body.tick,
            wall_ms=round(wall_ms, 2),
            bytes_digested=self.body.bytes_digested,
            full_cost_spent=round(self.body.full_cost_spent, 5),
            spoke=bool(decision["spoke"]),
            selected_port=decision.get("selected_port"),
            delivery_status=delivery_status,
            membrane_vetoed=bool(decision.get("membrane_vetoed", False)),
            tension_norm=round(float(self.body.u_tension.norm().item()), 5),
            folding=self.body.causal_head.multi_hop_folding_summary(),
            ports=self.host.port_registry.snapshot_dict(),
            settled=settlement_info is not None and not settlement_info.get("already_settled", False),
            unresolved_sink_mass=(
                settlement_info.get("unresolved_sink_mass") if settlement_info is not None else None
            ),
        )
        self._emit_vital(vital)
        return vital
