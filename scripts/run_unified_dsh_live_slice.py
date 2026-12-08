"""Iter 7 Step 5: Live Real DSH Mother + early_reader.bin + Horizon + Body-CT Session Slice.

Runs the 16025-inherited `UnifiedCausalBody` against a live local DSH Mother service
(`http://127.0.0.1:8900`, `umwelt_mother_v3_en`, natural unconstrained reply length)
coupled with real `early_reader.bin` pages and the safe arithmetic `tool` port:
- `<= 12` real decision rounds (`H_eval=12`, `gamma=1`, `protection_rounds=48`, `S=2`);
- `<= 6` real DeepSeek Mother API calls (streaming `on_speech` + crash-safe `dsh_commits`);
- Exports `metrics.jsonl` (Horizon), `life_card.json` (`schema: 1`), `body_ct_trace.json`
  (`mengli-ct/1`), atomic snapshot, and full auditable published JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.ib_local.mengli_harness.mengli_world_client import (
    DEFAULT_ENDPOINT,
    DshMother,
    SETTINGS_64K,
)
from scripts.ib_local.unified_causal_body import UnifiedCausalBody
from scripts.ib_local.unified_membrane_archive import MembraneObs
from scripts.ib_local.unified_umwelt_bridge import RealBookShelf, UnifiedUmweltBridge
from scripts.run_unified_causal_life import (
    DEFAULT_16025_CKPT,
    DEFAULT_16025_SHA,
    DEFAULT_READER_DIR,
)


def check_dsh_health(endpoint: str) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{endpoint.rstrip('/')}/health", timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_16025_CKPT)
    parser.add_argument("--sha256", type=str, default=DEFAULT_16025_SHA)
    parser.add_argument("--reader-dir", type=Path, default=DEFAULT_READER_DIR)
    parser.add_argument("--endpoint", type=str, default=DEFAULT_ENDPOINT)
    parser.add_argument("--branch-id", type=str, default="mengli-unified-iter7-live-20261208")
    parser.add_argument("--policy", type=str, default="umwelt_mother_v3_en")
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--max-mother-calls", type=int, default=6)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=16025)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\mengli-wt-language-causal-body\scratch\runs\iter7_dsh_live_20261208"),
    )
    parser.add_argument(
        "--publish-json",
        type=Path,
        default=Path(
            r"D:\mengli-wt-language-causal-body\results\published\cgb_unified_dsh_live_iter7_20261208.json"
        ),
    )
    args = parser.parse_args()

    health = check_dsh_health(args.endpoint)
    print(f"[DSH Health] {json.dumps(health)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    db_path = args.output / "unified_dsh_archive.sqlite"
    if db_path.exists():
        db_path.unlink()
    vitals_path = args.output / "metrics.jsonl"
    if vitals_path.exists():
        vitals_path.unlink()

    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.monotonic()
    body = UnifiedCausalBody.inherit_from_16025(
        args.checkpoint,
        expected_sha256=args.sha256,
        device=args.device,
        archive_db_path=db_path,
        spool_dir=args.output / "spool",
        lr=2.0e-4,
        chunk_bytes=256,
        port_costs={"mother": 0.05, "tool": 0.08, "book": 0.07},
        init_seed=args.seed,
    )
    load_sec = time.monotonic() - t_load0

    books = RealBookShelf(reader_dir=args.reader_dir)
    # Warm calm span-mean baseline on 6 book pages (learn=False)
    for _ in range(6):
        body.observe_passive(MembraneObs(port="book", payload=books.next_page(), tick=body.tick + 1), learn=False)
    body.clean_probe_carry = body.recurrent.detach().clone()
    body.last_episode_obs_bytes = b""

    resident_start = body.resident_gpu_state_bytes()
    init_hash = body.initial_state_hash()

    # Natural unconstrained reply length (4096 tokens, temperature 1.0, 64k prefix KV-cache context)
    dsh_settings = dict(SETTINGS_64K, max_tokens=4096)
    dsh = DshMother(
        endpoint_url=args.endpoint,
        branch_id=args.branch_id,
        policy=args.policy,
        settings=dsh_settings,
    )
    bridge = UnifiedUmweltBridge(
        body,
        books,
        dsh_mother=dsh,
        vitals_path=vitals_path,
        allowed_ports=("mother", "book", "tool"),
    )

    t_run0 = time.monotonic()
    turns_log: list[dict] = []
    mother_calls = 0

    for r_idx in range(1, int(args.max_rounds) + 1):
        body.decision_round = r_idx
        # Advance H_eval at most once per subsequent decision round on the pre-determined next book page
        next_peek_page = books.pages[books.cursor % len(books.pages)]
        round_eval = None
        if len(body.last_episode_obs_bytes) >= 4:
            round_eval = body.advance_decision_round_evaluation(
                r_idx,
                bytes(body.last_episode_obs_bytes),
                next_peek_page,
                port="book",
            )

        if mother_calls >= int(args.max_mother_calls):
            bridge.host.set_port_presence("mother", False)

        vital = bridge.step_cycle(
            read_pages=1,
            delayed_interleave_pages=1 if (r_idx % 2 == 0) else 0,
            idle_ticks=1,
            learn=True,
            seed=args.seed + r_idx * 17,
        )
        if vital["delivery_status"] == "delivered_dsh_mother":
            mother_calls += 1
        vital["decision_round"] = r_idx
        vital["round_eval"] = round_eval
        turns_log.append(vital)
        print(
            json.dumps(
                dict(
                    round=r_idx,
                    spoke=vital["spoke"],
                    port=vital["selected_port"],
                    path=vital["path_kind"],
                    status=vital["delivery_status"],
                    utt=(vital["utterance"] or "")[:60],
                    reply_len=len(vital["receipt"] or ""),
                    mother_calls=mother_calls,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )

    wall_sec = time.monotonic() - t_run0
    resident_end = body.resident_gpu_state_bytes()
    peak_vram_mib = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if (args.device == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    ct_path = bridge.export_body_ct_trace(args.output / "body_ct_trace.json")
    snap_path = args.output / "unified_dsh_last.pt"
    snap_sha = bridge.save_session(snap_path)
    life_card_path = args.output / "life_card.json"
    life_card = bridge.export_life_card(
        life_card_path,
        checkpoint_path=snap_path,
        checkpoint_sha256=snap_sha,
        branch_id=args.branch_id,
    )

    sqlite_ok = body.archive.db.execute("PRAGMA quick_check").fetchone()[0]
    util_status_counts = {
        str(r[0]): int(r[1])
        for r in body.archive.db.execute(
            "SELECT utility_status, COUNT(*) FROM commitments WHERE status='settled' GROUP BY utility_status"
        ).fetchall()
    }
    unsettled_dsh = len(body.archive.unsettled_dsh_commits())
    body.archive.close()

    report = dict(
        experiment="unified_language_causal_body_iter7_dsh_live_slice",
        date="2026-12-08",
        dsh_health=health,
        branch_id=args.branch_id,
        policy=args.policy,
        dsh_settings=dsh.settings,
        initial_state_hash=init_hash,
        load_seconds=load_sec,
        wall_seconds=wall_sec,
        rounds_completed=len(turns_log),
        mother_api_calls=mother_calls,
        dsh_turn_count=dsh.turn_count,
        dsh_usage_totals=dsh.usage_totals,
        dsh_checkpoint_ref=dsh.checkpoint_ref,
        unbundled_physical_costs=dict(
            gpu_wall_seconds=wall_sec,
            external_port_calls=body.external_port_calls,
            external_api_latency_seconds=body.external_api_latency_sec,
            candidate_compute_steps=body.candidate_compute_steps,
            bytes_digested=body.bytes_digested,
            optimizer_updates=body.updates,
            peak_gpu_vram_mib=peak_vram_mib,
            resident_gpu_state_bytes_start=resident_start,
            resident_gpu_state_bytes_end=resident_end,
            o1_exact_byte_invariance=(resident_start == resident_end),
            under_3gb_hard_redline=(peak_vram_mib < 3072.0),
        ),
        archive_summary=dict(
            sqlite_integrity=sqlite_ok,
            utility_status_counts=util_status_counts,
            unsettled_dsh_commits=unsettled_dsh,
            terminated_read_proxy_count=body.causal_head.terminated_read_proxy_count,
            terminated_total_count=body.causal_head.terminated_total_count,
        ),
        exports=dict(
            metrics_jsonl=str(vitals_path),
            body_ct_trace=str(ct_path),
            life_card_json=str(life_card_path),
            snapshot_pt=str(snap_path),
            snapshot_sha256=snap_sha,
        ),
        life_card=life_card,
        turns=turns_log,
    )

    args.publish_json.parent.mkdir(parents=True, exist_ok=True)
    args.publish_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved live DSH Mother session report to {args.publish_json}", flush=True)


if __name__ == "__main__":
    main()
