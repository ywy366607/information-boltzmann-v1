"""G0 acceptance tests: zero-perturbation membrane-provenance shadow gate & 16025 copy A/A + A/B."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local.lifecore_shadow_gate import (
    Frame,
    LifecoreShadowGate,
    ObservedReceipt,
    Offer,
    Proposal,
    Ticket,
    admit,
    attach_shadow_gate,
    bind,
    detach_shadow_gate,
    get_shadow_gate,
    settle_shadow,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_16025 = Path(r"F:\mengli-context-compositional-15957-20261205\body\last.pt.gz")
SQLITE_16025 = Path(r"F:\mengli-context-compositional-15957-20261205\causal\working_7bcb1878eed744af9b26a282c832a001.sqlite")
SHA_16025 = "9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83"


def _load_v13_body_port():
    spec = importlib.util.spec_from_file_location(
        "v13_body_port", ROOT / "lean/CGBAxioms/reviews/v13_body/body_port.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_g0_matches_v13_contract_and_enforces_membrane_provenance():
    v13 = _load_v13_body_port()
    assert v13.gate_checks()["no_receipt_no_answer"] is True

    offers = (
        Offer("catalogue", "read", 2, "catalogue/v1"),
        Offer("ask", "ask", 7, "person/clarify"),
        Offer("answer:A", "answer", 0, "doc:A"),
    )
    frame = Frame("turn:s", 3, 7, offers, ())
    prop = bind(frame, "ask")
    status, ticket = admit(frame, prop)
    assert status == "shadow-question-draft" and ticket is not None
    assert admit(Frame("turn:s", 4, 7, offers, ()), prop)[0] == "defer:stale"
    assert admit(Frame("turn:s", 3, 6, offers, ()), prop)[0] == "defer:budget"
    assert admit(Frame("turn:s", 3, 7, offers + (offers[1],), ()), prop)[0] == "defer:scope"
    assert admit(Frame("turn:s", 3, 7, offers, (), shadow_only=False), prop)[0] == "defer:live-mode-not-implemented"
    assert admit(frame, bind(frame, "answer:A"))[0] == "defer:no-fact"

    gate = LifecoreShadowGate()
    # Reject internal committed=True flag when membrane provenance is absent
    r_sim = gate.verify_and_settle_receipt(
        ticket,
        event_id="",
        action_id="",
        responder="mother",
        intended_recipients=("mother",),
        first_exposure_consumed=True,
        issued_version=3,
        payload_nonempty=True,
        internal_committed=True,
        membrane_backed=False,
    )
    assert r_sim["accepted"] is False and r_sim["reason"] == "reject:no-membrane-provenance"

    # Reject wrong responder
    r_wrong = gate.verify_and_settle_receipt(
        ticket,
        event_id="event:2900",
        action_id="action:1192",
        responder="book",
        intended_recipients=("mother",),
        first_exposure_consumed=True,
        issued_version=3,
        payload_nonempty=True,
    )
    assert r_wrong["accepted"] is False and r_wrong["reason"] == "reject:wrong-responder"

    # Reject stale version
    r_stale = gate.verify_and_settle_receipt(
        ticket,
        event_id="event:2900",
        action_id="action:1192",
        responder="mother",
        intended_recipients=("mother",),
        first_exposure_consumed=True,
        issued_version=2,
        payload_nonempty=True,
    )
    assert r_stale["accepted"] is False and r_stale["reason"] == "reject:stale-version"

    # Accept genuine membrane arrival once; block duplicate nonce replay
    r_ok = gate.verify_and_settle_receipt(
        ticket,
        event_id="event:2900",
        action_id="action:1192",
        responder="mother",
        intended_recipients=("mother",),
        first_exposure_consumed=True,
        issued_version=3,
        payload_nonempty=True,
    )
    assert r_ok["accepted"] is True
    assert "mother/event:event:2900" in gate.factual_receipts
    r_dup = gate.verify_and_settle_receipt(
        ticket,
        event_id="event:2900",
        action_id="action:1192",
        responder="mother",
        intended_recipients=("mother",),
        first_exposure_consumed=True,
        issued_version=3,
        payload_nonempty=True,
    )
    assert r_dup["accepted"] is False and r_dup["reason"] == "reject:duplicate-nonce"

    # Zero pollution on attached engine vars(engine), preserves pending action:1192
    eng = SimpleNamespace(
        _joint_selection={"selected": 0, "relation_identity": 12, "relation_version": 5, "budget": 4},
        _event_output_decision={
            "intended_recipients": ("mother",),
            "conditioned_drafts": {"candidates": [{"object": "mother", "words": "6869"}]},
        },
        event_horizon_ledger={
            "pending": {
                "action:1192": {
                    "action_id": "action:1192",
                    "concern_id": "unknown:7554",
                    "recipients": ["book", "mother", "tool:calculator"],
                    "body_sequence": 4901,
                    "issued_ext_bytes": 19411610,
                }
            }
        },
    )
    before_keys = set(vars(eng).keys())
    attach_shadow_gate(eng, gate)
    out = gate.record_post_selection(eng)
    assert out["admitted"] is True
    assert set(vars(eng).keys()) == before_keys
    assert "action:1192" in gate.pinned_pending_actions
    assert gate.pinned_pending_actions["action:1192"]["concern_id"] == "unknown:7554"
    # Reject unannounced arriving action_id without fallback Ticket synthesis
    unreg = gate.record_post_receive(
        eng,
        shared_targets=[(("event:9999", "action:unregistered", "mother", 1), {"recipients": ("mother",)}, "mother", b"hello")],
        pending_list=[],
    )
    assert len(unreg) == 1
    assert unreg[0]["accepted"] is False and unreg[0]["reason"] == "reject:unregistered-ticket"
    detach_shadow_gate(eng)
    assert get_shadow_gate(eng) is None


def _run_16025_offline_slice(run_dir: Path, src_ckpt: Path, *, enable_shadow: bool):
    from scripts.ib_local import alif_executive as alif
    from scripts.ib_local import gaze_pointer as gaze_mod
    from scripts.ib_local import hnet_chunking as hnet_mod
    from scripts.ib_local import learnable_alif_rhythm as lar
    from scripts.ib_local import phase_space_boltzmann as psb
    from scripts.ib_local import question_evidence_chain as qchain_mod
    from scripts.ib_local import root_latent_planning as rlp
    from scripts.ib_local.life_runtime import load_strict_engine
    from scripts.ib_local.mother_checkpoint import save as save_ckpt
    from scripts.ib_local.unified_world_port import UnifiedWorldPort

    work = run_dir / "work"
    temp = run_dir / "tmp"
    work.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=True)

    loaded = load_strict_engine(src_ckpt, work, temp_dir=temp, warm_runtime=True)
    engine, config = loaded.engine, loaded.config
    def _configure_loaded(cur_engine, cur_config):
        cur_engine.training_chunk_bytes = 480
        alif.configure(cur_engine, cur_config, piece_bytes=1600, calm_lr_scale=1.0, extra_hippocampal_steps=1)
        lar.configure(cur_engine, cur_config)
        psb.configure(cur_engine, cur_config, initialize=not psb.enabled(cur_engine))
        rlp.configure(cur_engine, cur_config)
        hnet_mod.configure(cur_engine, cur_config, enc_layers=4, dec_layers=4, target_ratio=4.0, ratio_loss_weight=0.25)
        gaze_mod.configure(cur_engine, cur_config, enable_other_world=False)
        qchain_mod.configure(cur_engine, cur_config)

        eng_corpus = ROOT / "data/cgb_english_clean_prose_20261125/train.bin"
        dlg_corpus = ROOT / "data/cgb_english_dialogue_20261128/dialogues.jsonl"
        port = UnifiedWorldPort(
            cur_engine.world,
            caregiver=None,
            english_corpus=eng_corpus if eng_corpus.exists() else None,
            dialogue_demo_corpus=dlg_corpus if dlg_corpus.exists() else None,
            dialogue_demo_ratio=0.3 if dlg_corpus.exists() else 0.0,
        )
        port.attach_engine(cur_engine)
        event_adapter = port.attach_event_world_v21()
        event_adapter.store.clocks.mode = "explicit"
        cur_engine.world = port

    _configure_loaded(engine, config)
    gate = attach_shadow_gate(engine) if enable_shadow else None

    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    torch.manual_seed(20261206)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20261206)
        torch.cuda.reset_peak_memory_stats()

    rows = []
    # 1 calm step + 2 forced executive spikes -> save & real reload -> 1 post-reload step
    for step_idx in range(4):
        if step_idx in (1, 2):
            engine.alif_executive_state["pending_spike"] = True
        _, row = alif.step_body(engine)
        rows.append(
            {
                "kind": row.get("kind"),
                "choice": row.get("choice"),
                "update": row.get("update"),
                "ext": int(engine.alif_executive_state["total_external_bytes"]),
                "selection": dict(getattr(engine, "_joint_selection", {}) or {}),
                "out_rec": tuple(
                    (getattr(engine, "_event_output_decision", {}) or {}).get("intended_recipients", ())
                ),
            }
        )
        if step_idx == 2:
            body_out = work / "ckpt_out"
            save_ckpt(engine, body_out, loaded.cycle + 3, config)
            # Capture pre-reload shadow observations across reload boundary
            prev_shadow_log_len = len(gate.shadow_log) if gate is not None else 0
            prev_pinned_1192 = gate.pinned_pending_actions.get("action:1192") if gate is not None else None
            engine.model._causal_archive.close()
            if gate is not None:
                detach_shadow_gate(engine)
            work_reload = run_dir / "work_reload"
            temp_reload = run_dir / "tmp_reload"
            work_reload.mkdir(parents=True, exist_ok=True)
            temp_reload.mkdir(parents=True, exist_ok=True)
            if (work / "causal").exists():
                shutil.copytree(work / "causal", work_reload / "causal", dirs_exist_ok=True)
            loaded = load_strict_engine(body_out / "last.pt.gz", work_reload, temp_dir=temp_reload, warm_runtime=True)
            engine, config = loaded.engine, loaded.config
            _configure_loaded(engine, config)
            gate = attach_shadow_gate(engine) if enable_shadow else None
            reloaded_step3 = True

    param_hash = hashlib.sha256()
    param_count = 0
    for pname, ptensor in sorted(engine.model.named_parameters()):
        param_hash.update(pname.encode("utf-8"))
        param_hash.update(ptensor.detach().contiguous().cpu().numpy().tobytes())
        param_count += int(ptensor.numel())

    opt_hash = hashlib.sha256()
    for gid, group in enumerate(engine.optimizer.param_groups):
        for pidx, p in enumerate(group["params"]):
            st = engine.optimizer.state.get(p)
            if not isinstance(st, dict):
                continue
            opt_hash.update(f"g{gid}:p{pidx}".encode("utf-8"))
            for sk in sorted(st.keys()):
                sv = st[sk]
                opt_hash.update(str(sk).encode("utf-8"))
                if torch.is_tensor(sv):
                    opt_hash.update(sv.detach().contiguous().cpu().numpy().tobytes())
                else:
                    opt_hash.update(str(sv).encode("utf-8"))

    after_vars = sorted(vars(engine).keys())
    snap = {
        "after_vars": after_vars,
        "reloaded_step3": locals().get("reloaded_step3", False),
        "param_count": param_count,
        "param_bytes_sha256": param_hash.hexdigest(),
        "opt_state_bytes_sha256": opt_hash.hexdigest(),
        "rows": rows,
        "opt_steps": [
            int(st.get("step", 0))
            for st in engine.optimizer.state.values()
            if isinstance(st, dict)
        ],
        "torch_rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        "np_rng": json.dumps(engine.rng.bit_generator.state, sort_keys=True, default=str),
        "cursor": int(engine.world.base.cursor) if hasattr(engine.world.base, "cursor") else -1,
        "pending_1192": json.dumps(
            (getattr(engine, "event_horizon_ledger", {}) or {}).get("pending", {}).get("action:1192"),
            sort_keys=True,
        ),
        "archive_counts": (
            int(engine.model._causal_archive.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]),
            int(engine.model._causal_archive.db.execute("SELECT COUNT(*) FROM relations").fetchone()[0]),
            int(engine.model._causal_archive.db.execute("SELECT COUNT(*) FROM discovered_relations").fetchone()[0]),
        ),
        "peak_vram_gib": (
            torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        ),
        "shadow_log_len": (
            locals().get("prev_shadow_log_len", 0) + (len(gate.shadow_log) if gate is not None else 0)
        ),
        "pinned_1192": (
            (gate.pinned_pending_actions.get("action:1192") if gate is not None else None)
            or locals().get("prev_pinned_1192")
        ),
    }
    engine.model._causal_archive.close()
    if gate is not None:
        detach_shadow_gate(engine)
    return snap


@pytest.mark.skipif(not CKPT_16025.exists(), reason="16025 local checkpoint not mounted")
def test_g0_16025_copy_aa_and_ab_shadow_exact_parity(tmp_path):
    # Verify original 16025 SHA-256 is untouched before & after copying
    assert hashlib.sha256(CKPT_16025.read_bytes()).hexdigest() == SHA_16025

    copy_dir = tmp_path / "src_16025_copy"
    (copy_dir / "body").mkdir(parents=True)
    (copy_dir / "causal").mkdir(parents=True)
    src_ckpt = copy_dir / "body" / "last.pt.gz"
    shutil.copy2(CKPT_16025, src_ckpt)
    if SQLITE_16025.exists():
        shutil.copy2(SQLITE_16025, copy_dir / "causal" / SQLITE_16025.name)

    a1 = _run_16025_offline_slice(tmp_path / "run_a1", src_ckpt, enable_shadow=False)
    a2 = _run_16025_offline_slice(tmp_path / "run_a2", src_ckpt, enable_shadow=False)
    b1 = _run_16025_offline_slice(tmp_path / "run_b1", src_ckpt, enable_shadow=True)

    # A/A deterministic reproducibility check, then A/B shadow equivalence check
    for key in (
        "after_vars",
        "reloaded_step3",
        "param_count",
        "param_bytes_sha256",
        "opt_state_bytes_sha256",
        "rows",
        "opt_steps",
        "torch_rng",
        "np_rng",
        "cursor",
        "pending_1192",
        "archive_counts",
    ):
        assert a1[key] == a2[key], f"A/A mismatch on {key}"
        assert a1[key] == b1[key], f"A/B shadow perturbation on {key}"
    assert a1["reloaded_step3"] is True
    assert a1["param_count"] == 31574872
    assert b1["peak_vram_gib"] <= 2.8
    assert b1["shadow_log_len"] + (1 if b1["pinned_1192"] else 0) >= 1
    assert b1["pinned_1192"] is not None and b1["pinned_1192"]["concern_id"] == "unknown:7554"
    assert hashlib.sha256(CKPT_16025.read_bytes()).hexdigest() == SHA_16025
