"""Real Umwelt / Membrane / Horizon Bridge for UnifiedCausalBody (16025-inherited).

Implements §5.3 of ``LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md``:
- Native `DshMother` (`mengli_world_client.py`) streaming bridge (`on_speech` ->
  `ingest_receipt_chunk(..., complete=False)` -> `commit_turn()` -> `complete=True`);
- Cross-process streaming commit consistency (`dsh_commits` SQLite idempotent
  reconciliation against `checkpoint_ref / step_id` on crash/restart recovery);
- V13 automatic offline presence veto on `DeliveryUnconfirmed` (HTTP 409/502/503/504
  or transport failure) without fabricating receipts;
- Real UTF-8 reader books (`early_reader.bin`) and safe arithmetic `tool` port;
- Horizon-compatible `metrics.jsonl` / `life_card.json` (`schema: 1`) and
  Body-CT-compatible `mengli-ct/1` single-beat audit JSON exporters.
"""
from __future__ import annotations

import ast
import copy
import json
import operator
from pathlib import Path
import re
import time
from typing import Any, Callable

import torch

from scripts.ib_local.mengli_harness.mengli_world_client import (
    DeliveryUnconfirmed,
    DshMother,
)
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
    """Live Umwelt Membrane session runner with DshMother streaming, cross-process reconciliation & Horizon/CT exports."""

    def __init__(
        self,
        body: UnifiedCausalBody,
        books: RealBookShelf,
        *,
        dsh_mother: DshMother | None = None,
        mother_responder: Callable[[list[tuple[str, str]], bytes], list[str] | str | None] | None = None,
        vitals_path: Path | None = None,
        allowed_ports: tuple[str, ...] = ("mother", "book", "tool"),
    ):
        self.body = body
        self.books = books
        self.host = UmweltMembraneHost(allowed_ports)
        self.dsh_mother = dsh_mother
        self.mother_responder = mother_responder
        if dsh_mother is None and mother_responder is None:
            # V13 honest presence: if no Mother endpoint is attached, mark `mother` offline!
            self.host.set_port_presence("mother", False)
        self.vitals_path = Path(vitals_path) if vitals_path is not None else None
        if self.vitals_path is not None:
            self.vitals_path.parent.mkdir(parents=True, exist_ok=True)
        self.transcript: list[tuple[str, str]] = []
        self.mother_transcript: list[tuple[str, str]] = []
        self.turn_count: int = 0
        self.ct_beats: list[dict] = []

    def _emit_vital(self, record: dict) -> None:
        if self.vitals_path is None:
            return
        with self.vitals_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def reconcile_pending_dsh_commits(self) -> list[dict]:
        """§5.3 Cross-process streaming commit consistency: idempotently settle any committed DSH turns
        that survived a crash between `DshMother.commit_turn()` and body settlement/save.
        """
        unsettled = self.body.archive.unsettled_dsh_commits()
        reconciled: list[dict] = []
        for row in unsettled:
            aid = row["action_id"]
            step_id = row["step_id"]
            if self.body.archive.is_action_settled(aid):
                self.body.archive.mark_dsh_commit_settled(step_id)
                reconciled.append(dict(step_id=step_id, action_id=aid, status="already_settled_idempotent"))
                continue
            comm = self.body.archive.recover_commitment(aid, tick=max(self.body.tick + 1, row["committed_tick"]))
            if aid not in self.host._dispatched:
                act_re = MembraneAct(
                    action_id=aid,
                    port=comm["port"],
                    utterance=comm["utterance_bytes"] or b"?",
                    context=comm["context_bytes"],
                    tick=comm["emit_tick"],
                    expiry_tick=max(comm["expiry_tick"], comm["emit_tick"] + 1),
                )
                self.host.register_dispatch(act_re)
            receipt = self.host.mint_receipt(aid, [row["receipt_text"]], tick=max(self.body.tick + 1, row["committed_tick"]))
            settle = self.body.settle_receipt(self.host, receipt)
            self.body.archive.mark_dsh_commit_settled(step_id)
            reconciled.append(dict(step_id=step_id, action_id=aid, status="recovered_and_settled", settle=settle))
        return reconciled

    def _record_ct_beat(self, *, cycle: int, decision: dict, obs_records: list[dict], settlement: dict | None, receipt_text: str | None) -> None:
        """Build a `mengli-ct/1`-compatible single-beat audit entry for `web/body-ct.html`."""
        phase = "express" if decision.get("spoke") else "calm"
        act: MembraneAct | None = decision.get("act")
        action_id = act.action_id if act is not None else None
        calls: list[dict] = [
            dict(
                node="membrane",
                unit="MembraneObs",
                call=1,
                **{"in": dict(pages=len(obs_records)), "out": dict(bytes_digested=self.body.bytes_digested)},
            ),
            dict(
                node="value",
                unit="EndogenousCausalHead.evaluate_modes_and_potential",
                call=1,
                **{
                    "in": dict(ports=list(decision.get("port_potentials", {}).keys())),
                    "out": dict(
                        best_psi=decision.get("best_psi"),
                        best_decision_score=decision.get("best_decision_score"),
                        path_kind=decision.get("path_kind"),
                    ),
                },
            ),
        ]
        if act is not None:
            calls.append(
                dict(
                    node="send",
                    unit="MembraneAct",
                    call=1,
                    **{
                        "in": dict(port=act.port, path_kind=decision.get("path_kind")),
                        "out": dict(action_id=action_id, utterance=act.utterance.decode("utf-8", errors="ignore")),
                    },
                )
            )
        if settlement is not None and not settlement.get("already_settled", False):
            calls.extend(
                [
                    dict(
                        node="restore",
                        unit="UnifiedExperienceArchive.recover_commitment",
                        call=1,
                        **{"in": dict(action_id=action_id), "out": dict(workset=settlement.get("workset"))},
                    ),
                    dict(
                        node="settle",
                        unit="UnifiedCausalBody.settle_receipt",
                        call=1,
                        **{
                            "in": dict(receipt=receipt_text),
                            "out": dict(
                                utility_status=settlement.get("utility_status"),
                                pre_update_llr=settlement.get("pre_update_llr_rich_vs_native"),
                                slot_transfers=settlement.get("slot_transfers"),
                            ),
                        },
                    ),
                    dict(
                        node="revision",
                        unit="ConstrainedRevision+Distill",
                        call=1,
                        **{
                            "in": dict(nll_before=settlement.get("nll_before")),
                            "out": dict(
                                revision=settlement.get("revision"),
                                distillations=len(settlement.get("native_distillations", [])),
                            ),
                        },
                    ),
                ]
            )
        self.ct_beats.append(
            dict(
                cycle=cycle,
                phase=phase,
                links=[dict(event=f"turn:{cycle}", actions=[action_id] if action_id else [])],
                counts={c["node"]: 1 for c in calls},
                calls=calls,
                row=dict(
                    action=action_id,
                    spoke=bool(decision.get("spoke")),
                    path_kind=decision.get("path_kind"),
                    selected_port=decision.get("selected_port"),
                    utterance=decision.get("utterance"),
                    receipt=receipt_text,
                    produced=[action_id] if action_id else [],
                    consumed=[f"do:{action_id}"] if (action_id and settlement is not None) else [],
                ),
            )
        )
        self.ct_beats = self.ct_beats[-128:]

    def export_body_ct_trace(self, path: Path, *, body_id: str = "mengli-unified-16025") -> Path:
        """Export continuous `mengli-ct/1` trace JSON readable directly by `web/body-ct.html`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            schema="mengli-ct/1",
            mode="unified_causal_body_live",
            body=body_id,
            boundary=self.turn_count,
            sha=str(self.body.source_meta.get("sha256", "0" * 64)),
            width=16,
            cycles=self.ct_beats,
        )
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def export_life_card(
        self,
        path: Path,
        *,
        checkpoint_path: Path,
        checkpoint_sha256: str,
        branch_id: str,
        individual_id: str = "mengli-unified-16025",
    ) -> dict:
        """Export `schema: 1` `life_card` compatible with `TrainingObserver` (§5.3)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        card = dict(
            schema=1,
            branch_id=branch_id,
            identity=dict(individual_id=individual_id, body_schema="unified_causal_body_v2"),
            age=dict(cycles=self.turn_count, ticks=self.body.tick),
            source=dict(
                checkpoint=str(Path(checkpoint_path).resolve()),
                cycle=self.turn_count,
                sha256=checkpoint_sha256,
            ),
            mother=dict(
                policy=self.dsh_mother.policy if self.dsh_mother is not None else None,
                checkpoint_ref=copy.deepcopy(self.dsh_mother.checkpoint_ref) if self.dsh_mother is not None else None,
                turn_count=self.dsh_mother.turn_count if self.dsh_mother is not None else None,
            ),
        )
        path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return card

    def save_session(self, snapshot_path: Path) -> str:
        """Atomically persist UnifiedCausalBody together with `DshMother.state_dict()`."""
        extra = dict(
            turn_count=self.turn_count,
            transcript=list(self.transcript),
            dsh_mother=self.dsh_mother.state_dict() if (self.dsh_mother is not None and self.dsh_mother.pending is None) else None,
        )
        return self.body.save_snapshot(snapshot_path, extra_state=extra)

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
            fork_k=2,
            fork_horizon=3,
            expiry_horizon=40,
            seed=seed,
        )

        settlement_info = None
        delivery_status = "silent"
        responder_source = "none_silent"
        receipt_text: str | None = None
        child_text: str | None = None
        mother_telemetry: dict[str, Any] = {}

        if decision["spoke"]:
            act: MembraneAct = decision["act"]
            child_text = act.utterance.decode("utf-8", errors="ignore")
            self.transcript.append(("child", child_text))
            self.transcript = self.transcript[-16:]

            for _ in range(max(0, int(delayed_interleave_pages))):
                inter_pg = self.books.next_page()
                self.body.observe_passive(
                    MembraneObs(port="book", payload=inter_pg, tick=self.body.tick + 1),
                    learn=learn,
                )
            if idle_ticks > 0:
                self.body.step_idle_folded(int(idle_ticks))

            if act.port == "tool":
                ans = safe_eval_arithmetic(child_text + " " + act.context.decode("utf-8", errors="ignore"))
                chunk_res = self.body.ingest_receipt_chunk(
                    self.host, act.action_id, ans, tick=self.body.tick + 1, complete=True, learn_chunk=False
                )
                settlement_info = chunk_res["settlement"]
                receipt_text = ans
                delivery_status = "delivered_tool"
                responder_source = "local_safe_calculator"
            elif act.port == "book":
                found = self.books.find_topic(child_text).decode("utf-8", errors="ignore")
                chunk_res = self.body.ingest_receipt_chunk(
                    self.host, act.action_id, found, tick=self.body.tick + 1, complete=True, learn_chunk=False
                )
                settlement_info = chunk_res["settlement"]
                receipt_text = found
                delivery_status = "delivered_book"
                responder_source = "local_real_bookshelf"
            elif act.port == "mother" and self.dsh_mother is not None:
                # Native streaming DshMother path (§5.3) with cross-process commit consistency!
                t_api = time.monotonic()
                streamed_chunks: list[str] = []

                def _on_speech(delta: str) -> None:
                    if not delta:
                        return
                    streamed_chunks.append(delta)
                    self.body.ingest_receipt_chunk(
                        self.host,
                        act.action_id,
                        delta,
                        tick=self.body.tick + 1,
                        complete=False,
                        learn_chunk=False,
                    )

                try:
                    self.mother_transcript.append(("child", child_text))
                    delivered = self.dsh_mother.reply(list(self.mother_transcript), on_speech=_on_speech)
                    step_id = self.dsh_mother.pending["step_id"] if self.dsh_mother.pending else f"step:{act.action_id}"
                    self.dsh_mother.commit_turn()
                    self.body.external_api_latency_sec += time.monotonic() - t_api
                    mother_telemetry = copy.deepcopy(self.dsh_mother.last_telemetry or {})
                    # Record committed DSH turn into SQLite BEFORE settling body (crash-safe!)
                    self.body.archive.record_dsh_commit(
                        step_id=step_id,
                        action_id=act.action_id,
                        port="mother",
                        checkpoint_ref=self.dsh_mother.checkpoint_ref,
                        receipt_text=delivered,
                        tick=self.body.tick + 1,
                    )
                    final_chunk = "" if streamed_chunks else delivered
                    chunk_res = self.body.ingest_receipt_chunk(
                        self.host,
                        act.action_id,
                        final_chunk,
                        tick=self.body.tick + 1,
                        complete=True,
                        learn_chunk=False,
                    )
                    settlement_info = chunk_res["settlement"]
                    self.body.archive.mark_dsh_commit_settled(step_id)
                    receipt_text = delivered
                    self.transcript.append(("mother", delivered))
                    self.transcript = self.transcript[-16:]
                    self.mother_transcript.append(("mother", delivered))
                    self.mother_transcript = self.mother_transcript[-16:]
                    delivery_status = "delivered_dsh_mother"
                    responder_source = f"dsh_mother:{self.dsh_mother.policy}:{self.dsh_mother.settings.get('model')}"
                except DeliveryUnconfirmed as exc:
                    if self.mother_transcript and self.mother_transcript[-1][0] == "child":
                        self.mother_transcript.pop()
                    # V13 honest offline veto — never fabricate DO or retry half-streamed turn!
                    self.host.port_registry.record_outcome("mother", delivered=False)
                    self.host.set_port_presence("mother", False)
                    delivery_status = "mother_offline_veto"
                    responder_source = f"dsh_mother_delivery_unconfirmed:{exc}"
                except Exception as exc:
                    if self.mother_transcript and self.mother_transcript[-1][0] == "child":
                        self.mother_transcript.pop()
                    self.host.port_registry.record_outcome("mother", delivered=False)
                    self.host.set_port_presence("mother", False)
                    delivery_status = "mother_offline_veto"
                    responder_source = f"dsh_mother_error:{exc}"
            elif act.port == "mother" and self.mother_responder is not None:
                spans: list[str] | None = None
                try:
                    raw_reply = self.mother_responder(list(self.transcript), act.context)
                    if isinstance(raw_reply, str) and raw_reply.strip():
                        spans = [s.strip() for s in raw_reply.strip().split("\n") if s.strip()]
                    elif isinstance(raw_reply, list) and raw_reply:
                        spans = [str(s).strip() for s in raw_reply if str(s).strip()]
                except Exception:
                    self.host.port_registry.record_outcome("mother", delivered=False)
                    self.host.set_port_presence("mother", False)
                    delivery_status = "mother_offline_veto"
                    responder_source = "callable_mother_error"
                    spans = None

                if spans:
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
                    receipt_text = "\n".join(spans)
                    self.transcript.append(("mother", " ".join(spans)))
                    self.transcript = self.transcript[-16:]
                    delivery_status = "delivered_mother"
                    responder_source = "callable_mother_responder"
        elif idle_ticks > 0:
            self.body.step_idle_folded(int(idle_ticks))

        wall_ms = (time.monotonic() - t0) * 1000.0
        peak_vram_mib = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if (self.body.device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        transfers = settlement_info.get("slot_transfers", []) if settlement_info else []
        read_transfer_mean = (
            sum(t["transfer_gain"] for t in transfers) / len(transfers) if transfers else None
        )
        delta_dep = (
            float(settlement_info["nll_before_native"] - settlement_info["nll_before"])
            if (settlement_info and "nll_before_native" in settlement_info and "nll_before" in settlement_info)
            else None
        )
        nl_drift = (
            settlement_info["revision"].get("nonlinear_protected_drift")
            if (settlement_info and isinstance(settlement_info.get("revision"), dict))
            else None
        )

        self._record_ct_beat(
            cycle=self.turn_count,
            decision=decision,
            obs_records=obs_records,
            settlement=settlement_info,
            receipt_text=receipt_text,
        )

        # Horizon-compatible vital record: strictly None = 未测, zero fabricated legacy fields!
        vital = dict(
            body_schema="unified_causal_body_v2",
            cycle=self.turn_count,
            turn=self.turn_count,
            tick=self.body.tick,
            wall_ms=round(wall_ms, 2),
            bytes_digested=self.body.bytes_digested,
            full_cost_spent=round(self.body.full_cost_spent, 5),
            spoke=bool(decision["spoke"]),
            path_kind=decision.get("path_kind", "silent"),
            alpha_copy=decision.get("alpha_copy"),
            selected_port=decision.get("selected_port"),
            utterance=child_text,
            receipt=receipt_text,
            delivery_status=delivery_status,
            responder_source=responder_source,
            membrane_vetoed=bool(decision.get("membrane_vetoed", False)),
            unresolved_sink_mass=(
                settlement_info.get("unresolved_sink_mass") if settlement_info is not None else None
            ),
            read_transfer_mean=read_transfer_mean,
            delta_dependence=delta_dep,
            nonlinear_protected_drift=nl_drift,
            peak_vram_mib=round(peak_vram_mib, 2) if peak_vram_mib is not None else None,
            resident_gpu_state_bytes=self.body.resident_gpu_state_bytes(),
            tension_norm=round(float(self.body.u_tension.norm().item()), 5),
            folding=self.body.causal_head.multi_hop_folding_summary(),
            potential_metabolism=self.body.causal_head.potential_telemetry(),
            ports=self.host.port_registry.snapshot_dict(),
            settled=settlement_info is not None and not settlement_info.get("already_settled", False),
            world=dict(
                child_text=child_text,
                mother_reply=receipt_text if decision.get("selected_port") == "mother" else None,
                mother_harness=mother_telemetry or None,
            ),
        )
        self._emit_vital(vital)
        return vital
