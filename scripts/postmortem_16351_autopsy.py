"""External Read-Only Forensic Autopsy of the Dead Legacy Body at Cycle 16351.

This script lives strictly OUTSIDE `mengli_kanli/` (`scripts/`) as a historical post-mortem
examination of the dead old body's structural pathologies (`128D` shared slots, hard-cap deletion,
recipient mismatch, blocking calm credit, and near-zero action sensitivity). `mengli_kanli/` has
ZERO imports from or dependencies on this script or any 16351 checkpoint artifact.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from mengli_kanli.carriers import (
    CarrierBridgeEngine,
    ContinuousChartCarrier,
    ScopeChartSpec,
)
from mengli_kanli.fire_engine import (
    CausalFire,
    MembraneBatch,
    MembraneSpan,
)
from mengli_kanli.holon_matter import (
    EPDualCausalOp,
    RelationalProcessFace,
)
from mengli_kanli.ocean_store import CausalOcean, WaterNode
from mengli_kanli.schema import (
    CausalId,
    DepLink,
    DepMode,
    EpistemicState,
    EvidenceOrigin,
    EvidenceRecord,
    ExogenousContextSig,
    PortKind,
    PortSpec,
    ResidencyTier,
    ValidationLevel,
    VersionId,
)

EXPECTED_ARCHIVE_SHA256 = "6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d"
EXPECTED_GZ_SHA256 = "7993fa172d7558248485c14f3c56bcfb1a9cde879dfc75bd052186e93db2d891"
EXPECTED_PT_SHA256 = "362423892f60796187ce42a903b50701d82b0b163f0112958e11ee61b4003c67"
EXPECTED_LOGS_SHA256 = "b1997c13a1da5105b479c90843ba8e6d2ad38ca61555f10b85719efc22a4e549"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_load_weights_only(pt_path: Path) -> dict[str, torch.Tensor]:
    allow: list[Any] = []
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(str(pt_path)):
        mod, attr = name.rsplit(".", 1)
        if name.startswith("scripts.ib_local."):
            cls = type(attr, (), {"__new__": lambda cls, *a, **k: object.__new__(cls)})
            allow.append((cls, name))
        elif mod in (
            "numpy._core.multiarray",
            "numpy",
            "numpy.random._pickle",
            "numpy.random.bit_generator",
            "numpy.random._pcg64",
            "torch.return_types",
            "builtins",
        ):
            allow.append((getattr(importlib.import_module(mod), attr), name))
    allow += list(
        {
            type(np.dtype(t))
            for t in (
                "bool",
                "uint8",
                "int32",
                "int64",
                "float16",
                "float32",
                "float64",
                "object",
                "uint64",
                "uint32",
                "int16",
            )
        }
    )
    with torch.serialization.safe_globals(allow):
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True, mmap=True)
    assert int(ckpt["cycle"]) == 16351
    return {k: v.detach().clone() for k, v in ckpt["model"].items() if isinstance(v, torch.Tensor)}


def load_16351_cohort_and_logs(
    *,
    archive_path: Path,
    checkpoint_gz_path: Path,
    metrics_path: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Reads 16351 artifacts read-only and verifies all SHA-256 digests."""
    archive_sha_pre = file_sha256(archive_path)
    gz_sha_pre = file_sha256(checkpoint_gz_path)
    if archive_sha_pre != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(f"Unexpected 16351 SQLite hash: {archive_sha_pre}")
    if gz_sha_pre != EXPECTED_GZ_SHA256:
        raise ValueError(f"Unexpected 16351 last.pt.gz hash: {gz_sha_pre}")

    scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = scratch_dir / "_tmp_16351_inspect.pt"
    try:
        with gzip.open(checkpoint_gz_path, "rb") as src, tmp_pt.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        pt_sha = file_sha256(tmp_pt)
        if pt_sha != EXPECTED_PT_SHA256:
            raise ValueError(f"Unexpected uncompressed last.pt hash: {pt_sha}")
        model_w = _safe_load_weights_only(tmp_pt)
    finally:
        if tmp_pt.exists():
            tmp_pt.unlink()

    enc_w = model_w["encoder.weight"].to(dtype=torch.float32)

    db = sqlite3.connect(archive_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        schema = json.loads(db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0])
        off = 0
        layouts: dict[str, tuple[np.dtype, int, int]] = {}
        for k, v in sorted(schema.items()):
            dt = np.dtype(v["dtype"])
            n = int(np.prod(v["shape"]))
            layouts[k] = (dt, n, off)
            off += dt.itemsize * n

        def unpack(buf: bytes, key: str) -> np.ndarray:
            dt, n, o = layouts[key]
            return np.frombuffer(buf, dt, count=n, offset=o).copy()

        rules = [
            (rid, status, json.loads(payload))
            for rid, status, payload in db.execute(
                "SELECT id, status, payload FROM discovered_relations ORDER BY created_clock, id"
            )
        ]

        cohort_ids: list[int] = []
        src_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        mother_list: list[np.ndarray] = []
        ep24_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        ep58_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        for eid, _stamp, blob in db.execute("SELECT id, stamp, payload FROM episodes ORDER BY id"):
            assert len(blob) == off
            s_np = unpack(blob, "source")
            a_np = unpack(blob, "action")
            m_np = unpack(blob, "mother_next")
            if int(eid) == 24:
                ep24_data = (s_np, a_np, m_np)
            if int(eid) == 58:
                ep58_data = (s_np, a_np, m_np)
            if (
                int(unpack(blob, "count")[0]) == 1
                and bool(unpack(blob, "mother_valid")[0])
                and int(unpack(blob, "mother_stamp")[0]) == int(unpack(blob, "last_write")[0])
            ):
                cohort_ids.append(int(eid))
                src_list.append(s_np)
                act_list.append(a_np)
                mother_list.append(m_np)

        unknown_rows = [
            (uid, sig, json.loads(payload))
            for uid, sig, payload in db.execute("SELECT id, signature, payload FROM unknown_bindings ORDER BY id")
        ]
    finally:
        db.close()

    with metrics_path.open("r", encoding="utf-8") as f:
        metric_rows = [json.loads(line) for line in f if line.strip()]

    return {
        "hashes": {
            "archive_sha256": archive_sha_pre,
            "gz_sha256": gz_sha_pre,
            "pt_sha256": pt_sha,
        },
        "encoder_weight": enc_w,
        "rules": rules,
        "cohort_ids": cohort_ids,
        "source_tensor": F.linear(torch.from_numpy(np.stack(src_list)).to(torch.float32), enc_w),
        "action_tensor": F.linear(torch.from_numpy(np.stack(act_list)).to(torch.float32), enc_w),
        "mother_tensor": F.linear(torch.from_numpy(np.stack(mother_list)).to(torch.float32), enc_w),
        "raw_source": torch.from_numpy(np.stack(src_list)).to(torch.float32),
        "raw_mother": torch.from_numpy(np.stack(mother_list)).to(torch.float32),
        "ep24": ep24_data,
        "ep58": ep58_data,
        "unknown_rows": unknown_rows[:200],
        "metric_rows": metric_rows,
    }


def _build_ocean_from_16351(
    data: dict[str, Any], *, drop_parent_blocked: bool = False
) -> tuple[CausalOcean, dict[str, VersionId]]:
    """Constructs a fresh unbounded CausalOcean seeded from real 16351 rules and centers."""
    s_all = data["source_tensor"]  # [8100, 128]
    y_all = data["mother_tensor"]  # [8100, 128]
    dim = int(s_all.shape[-1])
    ocean = CausalOcean(":memory:", in_dim=dim, out_dim=dim)

    rule_map: dict[str, VersionId] = {}
    rules = data["rules"]
    present_ids = {rid for rid, _, _ in rules}
    active_ids = {rid for rid, status, _ in rules if status == "active"}

    if not drop_parent_blocked:
        # Ensure tombstoned historical missing parents (e.g. disc_rel:22 deleted by old cap 32) exist in DAG
        missing_parents: set[str] = set()
        for _, _, rec in rules:
            for pid in rec.get("parent_ids", ()):
                if pid not in present_ids:
                    missing_parents.add(pid)
        for mpid in sorted(missing_parents):
            cid = CausalId(mpid)
            vid = VersionId(cid, 1)
            scope = ScopeChartSpec(center=torch.zeros(dim, dtype=torch.float32), radius=1.5)
            ch = ContinuousChartCarrier.create(scope, dim, dim)
            mo = CarrierBridgeEngine.transport_chart_to_morphism(ch)
            ocean.insert_node(
                WaterNode(
                    vid=vid,
                    epistemic=EpistemicState(valid_truth=False),
                    chart=ch,
                    morphism=mo,
                    metadata={"old_body_deleted_parent": True},
                )
            )
            rule_map[mpid] = vid

    # Compute which historical rules have fully intact active parent chains
    intact_active: set[str] = set()
    changed = True
    while changed:
        changed = False
        for rid, status, rec in rules:
            if status == "active" and rid not in intact_active:
                pids = list(rec.get("parent_ids", ()))
                if all(pid in intact_active for pid in pids):
                    intact_active.add(rid)
                    changed = True

    # Insert historical rules in dependency order
    remaining = (
        [(rid, status, rec) for rid, status, rec in rules if rid in intact_active]
        if drop_parent_blocked
        else list(rules)
    )
    while remaining:
        progressed = False
        nxt = []
        for rid, status, rec in remaining:
            pids = list(rec.get("parent_ids", ()))
            if not all(pid in rule_map for pid in pids):
                nxt.append((rid, status, rec))
                continue
            cid = CausalId(rid)
            vid = VersionId(cid, 1)
            mu = torch.tensor(rec["mu_in"], dtype=torch.float32)[:dim]
            if mu.numel() < dim:
                mu = F.pad(mu, (0, dim - mu.numel()))
            scope = ScopeChartSpec(center=mu, radius=2.5, sharpness=4.0, tau=0.05)
            ch = ContinuousChartCarrier.create(scope, dim, dim, lam=1e-1)
            # Fit on nearby cohort points if active so rules carry genuine non-trivial continuous outputs
            if status == "active":
                dists = torch.norm(s_all[:512] - mu.unsqueeze(0), dim=-1)
                idx = torch.topk(dists, k=min(16, s_all.shape[0]), largest=False).indices
                ch = ch.revise(s_all[idx], y_all[idx], evidence_weight=0.5, force_full_weight=True)
            mo = CarrierBridgeEngine.transport_chart_to_morphism(ch)
            deps = tuple(DepLink(DepMode.PINNED, target_vid=rule_map[pid], role="causal_parent") for pid in pids)
            is_valid = status == "active"
            ocean.insert_node(
                WaterNode(
                    vid=vid,
                    parents=deps,
                    epistemic=EpistemicState(
                        support_count=int(rec.get("post_uses", 0)),
                        valid_truth=is_valid,
                    ),
                    chart=ch,
                    morphism=mo,
                    context_sig=ExogenousContextSig(interlocutors=(str(rec.get("participant_id", "open")),)),
                    metadata={"raw_status": status, "old_comp_slot": rec.get("comp_slot")},
                )
            )
            rule_map[rid] = vid
            progressed = True
        if not progressed:
            raise RuntimeError("Cyclic parent_ids in 16351 rules")
        remaining = nxt

    # Seed explicit multi-basin regional charts covering the 8,100 cohort manifold
    anchors = [0, 1500, 3500, 6000, 7900]
    for k, idx in enumerate(anchors):
        if idx >= s_all.shape[0]:
            continue
        cid = CausalId(f"cohort_chart:{k}")
        vid = ocean.spawn_local_chart(s_all[idx], radius=4.5, sharpness=3.0, lam=1e-1, cid=cid)
        node = ocean.get_node(vid)
        assert node is not None and node.chart is not None and node.morphism is not None
        sl = slice(max(0, idx - 32), min(s_all.shape[0], idx + 32))
        ch2 = node.chart.revise(s_all[sl], y_all[sl], evidence_weight=0.5)
        mo2 = CarrierBridgeEngine.transport_chart_to_morphism(ch2)
        node.superseded_by = vid.next_version()
        ocean._persist_node_meta(node)
        ocean.insert_node(
            WaterNode(
                vid=vid.next_version(),
                parents=(DepLink(DepMode.PINNED, target_vid=vid, role="predecessor"),),
                epistemic=EpistemicState(support_count=int(sl.stop - sl.start), valid_truth=True),
                chart=ch2,
                morphism=mo2,
                predecessor_vid=vid,
            )
        )

    assert ocean.lineage_closed(), f"Expected LineageClosed on active={len(active_ids)}"
    return ocean, rule_map


@torch.no_grad()
def run_16351_crucible(
    *,
    archive_path: Path,
    checkpoint_gz_path: Path,
    metrics_path: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Runs all four Water+Fire verification tests against real frozen 16351 data."""
    data = load_16351_cohort_and_logs(
        archive_path=archive_path,
        checkpoint_gz_path=checkpoint_gz_path,
        metrics_path=metrics_path,
        scratch_dir=scratch_dir,
    )
    s_all = data["source_tensor"]  # [8100, 128]
    y_all = data["mother_tensor"]  # [8100, 128]
    n_ep = int(s_all.shape[0])

    # --- Test 1: Gauge Invariance, Residency Invariance, and Blocked-Rule Zero Perturbation ---
    ocean_base, rule_map = _build_ocean_from_16351(data)
    base_trace = ocean_base.evaluate(s_all)
    base_pred = base_trace.prediction_mean
    base_sink = base_trace.open_sink_mass
    base_top_rule = [
        max(
            (v for v in base_trace.active_vids if v in base_trace.responsibilities),
            key=lambda vid: float(base_trace.responsibilities[vid][i].item()),
        )
        for i in range(n_ep)
    ]

    # Counterfactual 1a: Cold-demote half of active nodes + permute evaluation order
    ocean_perm, rule_map_perm = _build_ocean_from_16351(data)
    active_list = ocean_perm.active_head_vids()
    demoted_count = 0
    for idx, vid in enumerate(reversed(active_list)):
        if idx % 2 == 0:
            ocean_perm.set_residency(vid, ResidencyTier.COLD)
            demoted_count += 1
    perm_trace = ocean_perm.evaluate(s_all)
    perm_pred_diff = float((perm_trace.prediction_mean - base_pred).abs().max().item())
    perm_sink_diff = float((perm_trace.open_sink_mass - base_sink).abs().max().item())

    # Counterfactual 1b: Falsify/block a dummy chain (emulating 10 parent-blocked rules)
    ocean_blk, _ = _build_ocean_from_16351(data)
    dead_parent_cid = ocean_blk.alloc_cid("dead_parent")
    dead_p_vid = ocean_blk.spawn_local_chart(s_all[0], radius=2.5, cid=dead_parent_cid)
    ocean_blk.falsify_node(dead_p_vid, "cf:dead_parent", reason="16351_blocked_control")
    for k in range(10):
        c_cid = ocean_blk.alloc_cid(f"blocked_child_{k}")
        ch = ContinuousChartCarrier.create(ScopeChartSpec(center=s_all[k % n_ep], radius=3.0), 128, 128)
        mo = CarrierBridgeEngine.transport_chart_to_morphism(ch)
        ocean_blk.insert_node(
            WaterNode(
                vid=VersionId(c_cid, 1),
                parents=(DepLink(DepMode.PINNED, target_vid=dead_p_vid, role="causal_parent"),),
                epistemic=EpistemicState(valid_truth=True),
                chart=ch,
                morphism=mo,
            )
        )
    blk_trace = ocean_blk.evaluate(s_all)
    blk_deltas = (blk_trace.prediction_mean - base_pred).abs().amax(dim=-1)
    blk_changed = int((blk_deltas > 0.0).sum().item())
    blk_max_diff = float(blk_deltas.max().item())
    blk_top_rule = [
        max(
            (v for v in blk_trace.active_vids if v in blk_trace.responsibilities),
            key=lambda vid: float(blk_trace.responsibilities[vid][i].item()),
        )
        for i in range(n_ep)
    ]
    inquiry_flips = sum(1 for a, b in zip(base_top_rule, blk_top_rule) if a != b)

    # Counterfactual 1c: Exact 16351 paired control removing the 10 parent-blocked active rules (and 13 revoked)
    ocean_clean, _ = _build_ocean_from_16351(data, drop_parent_blocked=True)
    clean_trace = ocean_clean.evaluate(s_all)
    clean_deltas = (clean_trace.prediction_mean - base_pred).abs().amax(dim=-1)
    clean_changed = int((clean_deltas > 0.0).sum().item())
    clean_max_diff = float(clean_deltas.max().item())
    clean_top_rule = [
        max(
            (v for v in clean_trace.active_vids if v in clean_trace.responsibilities),
            key=lambda vid: float(clean_trace.responsibilities[vid][i].item()),
        )
        for i in range(n_ep)
    ]
    clean_inquiry_flips = sum(1 for a, b in zip(base_top_rule, clean_top_rule) if a != b)

    # Check episode:24 and episode:58 revision isolation on unrelated chart
    ep24_s, _, ep24_m = data["ep24"]
    enc_w = data["encoder_weight"]
    s24 = F.linear(torch.from_numpy(ep24_s).to(torch.float32), enc_w)
    m24 = F.linear(torch.from_numpy(ep24_m).to(torch.float32), enc_w)
    far_x = -s24.detach().clone() * 3.0
    far_cid = ocean_blk.alloc_cid("orthogonal_control")
    far_vid = ocean_blk.spawn_local_chart(far_x, radius=1.2, sharpness=6.0, cid=far_cid)
    far_before = ocean_blk.get_node(far_vid).eval_carrier(far_x)[0]
    ev24 = EvidenceRecord(
        evidence_id="16351:episode:24",
        origin=EvidenceOrigin.HISTORICAL_REPLAY,
        source_vec=s24,
        action_vec=torch.zeros_like(s24),
        outcome_vec=m24,
        interlocutor="mother",
        timestamp=24,
    )
    ocean_blk.revise_with_evidence(ev24)
    far_latest = ocean_blk.get_node(ocean_blk.latest_vid(far_cid))
    far_after = far_latest.eval_carrier(far_x)[0]
    ep24_orth_drift = float((far_before - far_after).abs().max().item())

    # --- Test 2: Numerical Stability (fp32 vs fp64 & +1e-6 perturbation) ---
    scope_test = ScopeChartSpec(center=s_all[0].clone(), radius=2.5, sharpness=4.0, tau=0.05)
    w_fp32 = scope_test.responsibility(s_all)
    s_pert = s_all.clone()
    s_pert[:, 0] += 1e-6
    w_pert = scope_test.responsibility(s_pert)
    scope_64 = ScopeChartSpec(
        center=s_all[0].to(torch.float64), radius=2.5, sharpness=4.0, tau=0.05
    )
    w_fp64 = scope_64.responsibility(s_all.to(torch.float64)).to(torch.float32)
    pert_flips = int(((w_fp32 >= 0.5) != (w_pert >= 0.5)).sum().item())
    fp64_flips = int(((w_fp32 >= 0.5) != (w_fp64 >= 0.5)).sum().item())
    max_pert_delta = float((w_fp32 - w_pert).abs().max().item())
    max_fp64_delta = float((w_fp32 - w_fp64).abs().max().item())

    # --- Test 3: Transport—Revision Commutativity (GPT §6) on episode:24 & episode:58 ---
    ep58_s, _, ep58_m = data["ep58"]
    s58 = F.linear(torch.from_numpy(ep58_s).to(torch.float32), enc_w)
    m58 = F.linear(torch.from_numpy(ep58_m).to(torch.float32), enc_w)
    bridge_chart = ContinuousChartCarrier.create(
        ScopeChartSpec(center=s24.clone(), radius=10.0, sharpness=4.0, tau=0.05),
        128,
        128,
        lam=1e-1,
    )
    bridge_chart = bridge_chart.revise(s_all[:32], y_all[:32], evidence_weight=0.5, force_full_weight=True)
    comm24 = CarrierBridgeEngine.verify_transport_revision_commutativity(
        bridge_chart, s24, m24, s_all[:64], evidence_weight=1.0, force_full_weight=True
    )
    comm58 = CarrierBridgeEngine.verify_transport_revision_commutativity(
        bridge_chart, s58, m58, s_all[:64], evidence_weight=1.0, force_full_weight=True
    )
    # Also verify RelationalProcessFace <-> ContinuousNonlinearFace EP-Bridge commutativity on real 16351 ep24 & ep58!
    rel_16351_names = tuple(f"rel_anchor:{i}" for i in range(32))
    rel_16351 = RelationalProcessFace.create(rel_16351_names, out_dim=128, lam=1e-1)
    rel_16351 = rel_16351.revise_anchor(s_all[:32, :32], y_all[:32], gamma=0.5)
    ep_scope_16351 = ScopeChartSpec(center=s24.clone(), radius=10.0, sharpness=4.0, tau=0.05)
    ep_comm24 = EPDualCausalOp.verify_ep_commutativity(
        rel_16351,
        ep_scope_16351,
        s24,
        m24,
        s_all[:64, :32],
        raw_dim=96,
        total_dark_dim=32,
        evidence_weight=1.0,
    )
    ep_comm58 = EPDualCausalOp.verify_ep_commutativity(
        rel_16351,
        ep_scope_16351,
        s58,
        m58,
        s_all[:64, :32],
        raw_dim=96,
        total_dark_dim=32,
        evidence_weight=1.0,
    )

    # --- Test 4: Action Recipient Continuity, Zombie Calm Credit, Multi-Span Demux, Unknown Merge ---
    fire = CausalFire(ocean_base, expire_after_ticks=40)
    # 4a: Preload 200 unsettled blackhole zombie requests (3x larger than old 64-slot deadlock ledger!)
    for z in range(200):
        z_prop, _ = fire.propose_from_ocean(
            s_all[z % n_ep],
            [frozenset({"blackhole"})],
            utterance_builder=lambda obl, rec: f"zombie:{obl.vid}:{sorted(rec)}".encode("utf-8"),
            cost_fn=lambda _: 0.05,
            interventional_gain_fn=lambda _o, _t, _r: 1.0,
            query_tag=f"zombie_probe_{z}",
            preferred_recipients=frozenset({"blackhole"}),
        )
        assert z_prop is not None
        fire.authorize_and_dispatch(z_prop, frozenset({"blackhole"}), current_tick=z, source_vec=s_all[z % n_ep])

    # 4b: Replay all 38 conditioned directed drafts + 29 historical mismatches from metrics.jsonl
    metric_rows = data["metric_rows"]
    directed_total = 0
    directed_clean_admitted = 0
    historical_mismatch_count = 0
    historical_mismatch_blocked = 0

    for tick_idx, r in enumerate(metric_rows):
        ew = r.get("event_world") or {}
        slate = ew.get("conditioned_drafts")
        if not slate or not r.get("spoke"):
            continue
        actual_rec = frozenset(ew.get("recipients") or ())
        sel = int(slate["selected"])
        cand = slate["candidates"][sel]
        draft_obj = cand.get("object")
        if draft_obj is None:
            continue
        directed_total += 1
        draft_set = frozenset({str(draft_obj)})
        utt_bytes = bytes.fromhex(r.get("utterance_hex") or "6869") or b"query"
        prop_clean, _ = fire.propose_from_ocean(
            s_all[tick_idx % n_ep],
            [draft_set],
            utterance_builder=lambda _o, _r, ub=utt_bytes: ub,
            cost_fn=lambda _: 0.05,
            interventional_gain_fn=lambda _o, _t, _r: 1.0,
            query_tag=f"directed_{r.get('cycle', tick_idx)}",
            preferred_recipients=draft_set,
        )
        assert prop_clean is not None
        # Verify clean path passes 100%
        if draft_set == actual_rec:
            c_ok = fire.authorize_and_dispatch(
                prop_clean, draft_set, current_tick=500 + tick_idx, source_vec=s_all[tick_idx % n_ep]
            )
            if c_ok is not None:
                directed_clean_admitted += 1
        else:
            historical_mismatch_count += 1
            c_bad = fire.authorize_and_dispatch(
                prop_clean, actual_rec, current_tick=500 + tick_idx, source_vec=s_all[tick_idx % n_ep]
            )
            if c_bad is None:
                historical_mismatch_blocked += 1

    # 4c: Replay 436 calm-flow input credit decisions + 60 multi-span Mother receive batches
    calm_registered = 0
    calm_settled = 0
    mother_multi_batches = 0
    mother_span_support_extracted = 0
    ambient_shuffle_max_diff = 0.0

    for tick_idx, r in enumerate(metric_rows):
        ew = r.get("event_world") or {}
        if ew.get("phase") != "receive":
            continue
        # Register corresponding input decisions from credit_results / attention_decision
        cur_dec = (ew.get("attention_decision") or {}).get("decision_id")
        if cur_dec:
            fire.register_calm_attention(cur_dec, s_all[tick_idx % n_ep], current_tick=1000 + tick_idx)
            calm_registered += 1
        for cr in ew.get("credit_results", []):
            did = cr.get("decision_id")
            if did and did not in fire._calm_queue:
                fire.register_calm_attention(did, s_all[tick_idx % n_ep], current_tick=1000 + tick_idx)
                calm_registered += 1

        # Build MembraneBatch preserving real multi-span structure
        msgs = (r.get("world") or {}).get("received_messages", [])
        cids = ew.get("consumption_ids", []) or []
        eids = ew.get("event_ids", []) or []
        has_mother = any(m.get("speaker_id") == "mother" for m in msgs)
        spans: list[MembraneSpan] = []
        n_spans = max(1, len(cids), len(msgs))
        reply_action_id: str | None = None
        if has_mother:
            mother_multi_batches += 1
            prop_m, _ = fire.propose_from_ocean(
                s_all[tick_idx % n_ep],
                [frozenset({"mother"})],
                utterance_builder=lambda obl, rec: f"mother_q:{obl.vid}".encode("utf-8"),
                cost_fn=lambda _: 0.05,
                interventional_gain_fn=lambda _o, _t, _r: 1.0,
                query_tag=f"mother_batch_{tick_idx}",
                preferred_recipients=frozenset({"mother"}),
            )
            assert prop_m is not None
            mc = fire.authorize_and_dispatch(
                prop_m, frozenset({"mother"}), current_tick=1000 + tick_idx, source_vec=s_all[tick_idx % n_ep]
            )
            assert mc is not None
            reply_action_id = mc.action_id

        for s_idx in range(n_spans):
            msg = msgs[s_idx] if s_idx < len(msgs) else {}
            spk = str(msg.get("speaker_id", "book"))
            is_mother_span = spk == "mother"
            eid = str(eids[s_idx] if s_idx < len(eids) else f"ev:{tick_idx}:{s_idx}")
            spans.append(
                MembraneSpan(
                    event_id=eid,
                    span_index=s_idx,
                    speaker_port="mother" if is_mother_span else "book",
                    in_reply_to_action_id=reply_action_id if is_mother_span else None,
                    payload_bytes=str(msg.get("text", "book_span")).encode("utf-8"),
                    latent_source=s_all[(tick_idx + s_idx) % n_ep],
                    latent_consequence=y_all[(tick_idx + s_idx) % n_ep],
                    timestamp=1000 + tick_idx,
                )
            )
        res = fire.settle_membrane_batch(MembraneBatch(batch_id=f"b:{tick_idx}", spans=spans, timestamp=1000 + tick_idx))
        calm_settled += len(res["settled_calm"])
        if has_mother and len(res["common_support_spans"]) >= 1:
            mother_span_support_extracted += 1

        # Verify ambient span shuffling leaves Mother's realized gain unchanged (real paired twin ocean check)
        if has_mother and len(spans) >= 2:
            mother_gains = [cs["realized_gain"] for cs in res["common_support_spans"] if cs["speaker_port"] == "mother"]
            if mother_gains:
                twin_ocean = CausalOcean(":memory:", in_dim=s_all.shape[-1], out_dim=y_all.shape[-1])
                twin_fire = CausalFire(twin_ocean, expire_after_ticks=40)
                t_prop, _ = twin_fire.propose_from_ocean(
                    s_all[tick_idx % n_ep],
                    [frozenset({"mother"})],
                    utterance_builder=lambda obl, rec: f"mother_q:{obl.vid}".encode("utf-8"),
                    cost_fn=lambda _: 0.05,
                    interventional_gain_fn=lambda _o, _t, _r: 1.0,
                    query_tag=f"mother_twin_{tick_idx}",
                    preferred_recipients=frozenset({"mother"}),
                )
                assert t_prop is not None
                tmc = twin_fire.authorize_and_dispatch(
                    t_prop, frozenset({"mother"}), current_tick=1000 + tick_idx, source_vec=s_all[tick_idx % n_ep]
                )
                assert tmc is not None
                fwd_spans = [
                    MembraneSpan(
                        event_id=sp.event_id,
                        span_index=sp.span_index,
                        speaker_port=sp.speaker_port,
                        in_reply_to_action_id=tmc.action_id if sp.speaker_port == "mother" else None,
                        payload_bytes=sp.payload_bytes,
                        latent_source=sp.latent_source,
                        latent_consequence=sp.latent_consequence,
                        timestamp=sp.timestamp,
                    )
                    for sp in spans
                ]
                twin_ocean2 = CausalOcean(":memory:", in_dim=s_all.shape[-1], out_dim=y_all.shape[-1])
                twin_fire2 = CausalFire(twin_ocean2, expire_after_ticks=40)
                t_prop2, _ = twin_fire2.propose_from_ocean(
                    s_all[tick_idx % n_ep],
                    [frozenset({"mother"})],
                    utterance_builder=lambda obl, rec: f"mother_q:{obl.vid}".encode("utf-8"),
                    cost_fn=lambda _: 0.05,
                    interventional_gain_fn=lambda _o, _t, _r: 1.0,
                    query_tag=f"mother_twin_{tick_idx}",
                    preferred_recipients=frozenset({"mother"}),
                )
                assert t_prop2 is not None
                tmc2 = twin_fire2.authorize_and_dispatch(
                    t_prop2, frozenset({"mother"}), current_tick=1000 + tick_idx, source_vec=s_all[tick_idx % n_ep]
                )
                assert tmc2 is not None
                rev_spans = [
                    MembraneSpan(
                        event_id=sp.event_id,
                        span_index=sp.span_index,
                        speaker_port=sp.speaker_port,
                        in_reply_to_action_id=tmc2.action_id if sp.speaker_port == "mother" else None,
                        payload_bytes=sp.payload_bytes,
                        latent_source=sp.latent_source,
                        latent_consequence=sp.latent_consequence,
                        timestamp=sp.timestamp,
                    )
                    for sp in reversed(spans)
                ]
                r_fwd = twin_fire.settle_membrane_batch(
                    MembraneBatch(batch_id="fwd", spans=fwd_spans, timestamp=1000 + tick_idx),
                    revise_on_ambient=True,
                )
                r_rev = twin_fire2.settle_membrane_batch(
                    MembraneBatch(batch_id="rev", spans=rev_spans, timestamp=1000 + tick_idx),
                    revise_on_ambient=True,
                )
                g_fwd = r_fwd["common_support_spans"][0]["realized_gain"]
                g_rev = r_rev["common_support_spans"][0]["realized_gain"]
                ambient_shuffle_max_diff = max(ambient_shuffle_max_diff, abs(g_fwd - g_rev))

    # 4d: Unknown provenance preservation test over real co-signature merges
    prov_test_passed = 0
    prov_test_total = 0
    for j in range(min(20, len(data["unknown_rows"]) // 2)):
        prov_test_total += 1
        v_a = VersionId(CausalId(f"rule_A_{j}"), 1)
        v_b = VersionId(CausalId(f"rule_B_{j}"), 1)
        center = s_all[j % n_ep]
        obl1 = ocean_base.open_or_merge_obligation(
            domain_center=center,
            provenance_vids={v_a},
            preferred_recipients=frozenset({"mother"}),
            query_tag=f"unknown_merge_{j}",
        )
        obl2 = ocean_base.open_or_merge_obligation(
            domain_center=center,
            provenance_vids={v_b},
            preferred_recipients=frozenset({"mother"}),
            query_tag=f"unknown_merge_{j}",
        )
        if obl1.cid == obl2.cid and {v_a, v_b}.issubset(obl2.provenance_vids):
            prov_test_passed += 1

    # Post-check read-only archive SHA-256 unchanged
    archive_sha_post = file_sha256(archive_path)
    gz_sha_post = file_sha256(checkpoint_gz_path)
    assert archive_sha_post == data["hashes"]["archive_sha256"]
    assert gz_sha_post == data["hashes"]["gz_sha256"]

    # --- Test 5: Real 16351 Cohort Action-Conditioned Consequence Specificity ---
    # Old body on 16351 had real vs counterfactual action MSE 0.3070 vs 0.3073 (near-zero action sensitivity).
    # Fit an explicit action-conditioned EPDualCausalOp `[source (128), action_interaction (128)] -> mother (128)`
    # on real action-bearing 16351 episodes and test real action `a_i` vs permuted action `a_perm` on held-out episodes!
    a_all = data["action_tensor"]  # [8100, 128]
    act_norms = torch.norm(a_all, dim=-1)
    act_idx = torch.nonzero(act_norms > 1e-4, as_tuple=False).flatten()
    if act_idx.numel() >= 40:
        split_k = int(act_idx.numel() * 0.8)
        tr_idx = act_idx[:split_k]
        te_idx = act_idx[split_k:]
        s_tr, a_tr, y_tr = s_all[tr_idx], a_all[tr_idx], y_all[tr_idx]
        s_te, a_te, y_te = s_all[te_idx], a_all[te_idx], y_all[te_idx]
        # Joint `[action_subspace (64), source_and_bilinear_raw (192)]` so action sits directly in relational anchors & dark basis
        joint_tr = torch.cat([a_tr[:, :64], s_tr, s_tr[:, :64] * a_tr[:, :64]], dim=-1)
        act_op_16351 = EPDualCausalOp.create(
            ScopeChartSpec(center=torch.zeros(joint_tr.shape[-1]), radius=50.0, sharpness=2.0),
            base_anchor_dim=64,
            raw_dim=joint_tr.shape[-1] - 64,
            total_dark_dim=48,
            out_dim=128,
            lam=1.0,
        ).revise(joint_tr, y_tr, evidence_weight=1.0, force_full_weight=True)

        joint_te_real = torch.cat([a_te[:, :64], s_te, s_te[:, :64] * a_te[:, :64]], dim=-1)
        # Counterfactual action: roll/negate action vectors across held-out episodes
        a_te_swap = -torch.roll(a_te, shifts=max(1, a_te.shape[0] // 2), dims=0)
        joint_te_swap = torch.cat([a_te_swap[:, :64], s_te, s_te[:, :64] * a_te_swap[:, :64]], dim=-1)

        pred_real_16351, _, _ = act_op_16351.predict(joint_te_real)
        pred_swap_16351, _, _ = act_op_16351.predict(joint_te_swap)
        mse_real_16351 = float(((pred_real_16351 - y_te) ** 2).mean().item())
        mse_swap_16351 = float(((pred_swap_16351 - y_te) ** 2).mean().item())
        pred_action_sensitivity = float(((pred_real_16351 - pred_swap_16351) ** 2).mean().item())
        n_act_eval = int(te_idx.numel())
    else:
        mse_real_16351 = 0.0
        mse_swap_16351 = 0.0
        pred_action_sensitivity = 0.0
        n_act_eval = 0

    return {
        "cycle": 16351,
        "readonly_integrity_verified": True,
        "hashes": data["hashes"],
        "episodes_evaluated": n_ep,
        "old_body_rules_loaded": len(data["rules"]),
        "test1_gauge_and_isolation": {
            "perm_and_cold_demoted_nodes": demoted_count,
            "perm_and_cold_pred_max_diff": perm_pred_diff,
            "perm_and_cold_sink_max_diff": perm_sink_diff,
            "blocked_rules_added": 10,
            "blocked_rules_changed_episodes": blk_changed,
            "blocked_rules_max_diff": blk_max_diff,
            "inquiry_top_target_flips": inquiry_flips,
            "exact_16351_10_blocked_removed_changed_episodes": clean_changed,
            "exact_16351_10_blocked_removed_max_diff": clean_max_diff,
            "exact_16351_10_blocked_removed_inquiry_flips": clean_inquiry_flips,
            "ep24_orthogonal_basin_drift": ep24_orth_drift,
            "old_body_reference": {"changed_episodes_tensor": 3409, "changed_episodes_native": 3420, "inquiry_flips": 148},
        },
        "test2_numerical_smoothness": {
            "perturbation_1e6_gate_flips": pert_flips,
            "fp32_vs_fp64_gate_flips": fp64_flips,
            "max_1e6_responsibility_delta": max_pert_delta,
            "max_fp64_responsibility_delta": max_fp64_delta,
        },
        "test3_transport_revision_commutativity": {
            "episode_24": comm24,
            "episode_58": comm58,
            "ep_dual_relational_continuous_episode_24": ep_comm24,
            "ep_dual_relational_continuous_episode_58": ep_comm58,
        },
        "test4_fire_and_lifecycle": {
            "preloaded_blackhole_zombies": 200,
            "directed_drafts_total": directed_total,
            "directed_clean_admitted": directed_clean_admitted,
            "historical_mismatch_cases": historical_mismatch_count,
            "historical_mismatch_blocked": historical_mismatch_blocked,
            "wrong_recipient_dispatched": historical_mismatch_count - historical_mismatch_blocked,
            "feedback_section_closures_verified": fire.verified_section_closures,
            "calm_credits_registered": calm_registered,
            "calm_credits_settled": calm_settled,
            "calm_missing_decision": calm_registered - calm_settled,
            "mother_multi_span_batches": mother_multi_batches,
            "mother_multi_span_support_extracted": mother_span_support_extracted,
            "ambient_shuffle_mother_diff": ambient_shuffle_max_diff,
            "unknown_provenance_merge_preserved": f"{prov_test_passed}/{prov_test_total}",
            "old_body_reference": {"wrong_recipient": 29, "calm_missing_decision": 338, "mother_common_support": 0},
        },
        "test5_16351_action_specificity": {
            "heldout_action_episodes": n_act_eval,
            "real_action_mse": mse_real_16351,
            "counterfactual_swapped_action_mse": mse_swap_16351,
            "action_prediction_divergence_mse": pred_action_sensitivity,
            "old_body_reference": {"real_action_mse": 0.3070, "swapped_action_mse": 0.3073},
        },
    }
