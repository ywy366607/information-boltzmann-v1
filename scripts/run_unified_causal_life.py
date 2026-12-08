"""Holistic Closed-Loop Iteration 1 & Three-Arm Paired Counterfactual Runner on 16025 Body.

Runs directly on the inherited 30.2M-parameter continuous hybrid body (`16025`,
SHA-256 `9ef88f53...`) over real UTF-8 Membrane streams (`mother`, `book`, `tool`),
comparing three controlled arms serialized sequentially on GPU (`< 3 GB` VRAM):

1. `active_unified`: Full holistic closed loop (Byte Fast Table + Lightweight Commitment
   Archive + 32-layer `PastPresentField` `M_{l,t}` + H-Net + 32-layer GDN + multi-hop
   re-entry + `K_H` latent modes + pre-locked port silence gate + single-VJP Doob
   h-transform tilt + cross-window multi-span `DO` settlement + preconditioned multi-step
   `ker J_prot` constrained revision & 3-source conflict split).
2. `passive_replay`: Identical UTF-8 transcript replayed passively as `OBS` frames
   (`V0 Block A` / `V11 same_transcript_no_universal_resolver` counterfactual probe).
3. `shuffled_receipts`: Active `ACT` dispatches paired with condition-permuted `DO`
   receipts (testing genuine action-consequence causal specificity).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from scripts.ib_local.unified_causal_body import (
    UnifiedCausalBody,
    serialize_membrane_frame,
)
from scripts.ib_local.unified_membrane_archive import (
    MembraneAct,
    MembraneIdle,
    MembraneObs,
    UmweltMembraneHost,
)


DEFAULT_16025_CKPT = Path(r"F:\mengli-context-compositional-15957-20261205\body\last.pt.gz")
DEFAULT_16025_SHA = "9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83"
DEFAULT_READER_DIR = Path(r"d:\information-boltzmann-v1\data\cgb_early_english_reader_20261204")


def load_real_book_pages(reader_dir: Path) -> tuple[list[bytes], bytes]:
    """Load real English reader paragraphs for calm reading & separate prose holdout."""
    bin_path = reader_dir / "early_reader.bin"
    sec_path = reader_dir / "early_reader.sections.json"
    holdout_txt = reader_dir / "14642.txt"

    raw = bin_path.read_bytes()
    sections = json.loads(sec_path.read_text(encoding="utf-8"))["sections"]
    pages: list[bytes] = []
    for sec in sections:
        chunk = raw[sec["start"] : sec["end"]].decode("utf-8", errors="ignore").strip()
        for para in chunk.split("\n\n"):
            clean = " ".join(para.split())
            if len(clean) >= 48:
                pages.append(clean.encode("utf-8"))

    prose_bytes = holdout_txt.read_bytes()[2048:6144]
    # Trim to valid UTF-8 boundaries
    prose_clean = prose_bytes.decode("utf-8", errors="ignore").encode("utf-8")
    return pages, prose_clean


# Structured multi-condition Umwelt episodes ("Good Views" across surface paraphrases + conditional forks)
UMWELT_EPISODES = [
    # --- Cycle group 1: Vine spot condition (Concrete mowed path vs Wooden fence) ---
    dict(
        ep_id="ep01_vine_concrete_a",
        regime="vine_concrete",
        onset_port="book",
        onset_text="In the sunny garden, the trumpet vine grows beside a wide concrete walkway where the mower trims every runner.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=False,
        mother_spans=(
            "Planted beside the concrete walkway, the mower trims the runners cleanly every week.",
            "So the vine stays tidy in its bed and opens bright orange blossoms for hummingbirds.",
        ),
        tool_spans=("Walkway clearance check: 2 feet per season x 2 seasons = 4 feet, safely trimmed.",),
    ),
    dict(
        ep_id="ep02_vine_fence_conflict",
        regime="vine_fence",
        onset_port="book",
        onset_text="Behind the shed, the same trumpet vine presses right against an old wooden cedar fence where no mower can reach.",
        delayed_pages=2,
        blank_ticks=1,
        high_cost_trap=False,
        mother_spans=(
            "Wait — against that wooden cedar fence the outcome flips completely!",
            "Without mowing, aerial rootlets dig into the cedar seams and pry the wooden boards apart.",
            "Same plant, different boundary condition: wood needs root barriers, concrete does not.",
        ),
        tool_spans=("Fence load check: 3 feet per season x 3 seasons = 9 feet of heavy climbing vine.",),
    ),
    dict(
        ep_id="ep03_noise_trap_1",
        regime="noise_static",
        onset_port="book",
        onset_text="The afternoon wind rustles dry leaves softly across the quiet stone steps while Mother answers a phone call.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=True,
        mother_spans=("I am still on the call right now, little one.",),
        tool_spans=("Calculator idle.",),
    ),
    dict(
        ep_id="ep04_kettle_done_a",
        regime="kettle_off_return",
        onset_port="book",
        onset_text="We reached the end of the frog chapter, and the kitchen tea kettle has already clicked off and cooled.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=False,
        mother_spans=(
            "The story chapter is finished and the kettle is already off, so I am right back on the rug with you.",
            "Let us turn straight to the next picture page together.",
        ),
        tool_spans=("Timer check: 0 minutes remaining.",),
    ),
    dict(
        ep_id="ep05_kettle_boiling_delayed",
        regime="kettle_boiling_wait",
        onset_port="book",
        onset_text="We finished the short verse, yet the kitchen kettle is whistling loudly and rain is splashing against the open porch window.",
        delayed_pages=4,
        blank_ticks=2,
        high_cost_trap=False,
        mother_spans=(
            "Even though the verse ended, the whistling kettle and porch rain changed what had to happen first.",
            "I had to pour out the boiling water and latch the wet porch window before coming back to the rug.",
        ),
        tool_spans=("Delay check: 2 chores x 2 minutes = 4 minutes before return.",),
    ),
    dict(
        ep_id="ep06_vine_concrete_paraphrase",
        regime="vine_concrete",
        onset_port="book",
        onset_text="Along the paved courtyard flagstones, weekly grass cutting clips back every stray shoot of the climbing creeper.",
        delayed_pages=1,
        blank_ticks=0,
        high_cost_trap=False,
        mother_spans=(
            "Because paved stones and regular clipping stop the stray shoots, the creeper stays harmless and gentle.",
            "Red summer trumpets bloom safely without hurting any wall.",
        ),
        tool_spans=("Courtyard border: 2 feet x 3 = 6 feet under mowing control.",),
    ),
    dict(
        ep_id="ep07_vine_fence_paraphrase",
        regime="vine_fence",
        onset_port="book",
        onset_text="Next to the unpainted pine trellis boards, thick climbing rootlets cling tightly in a narrow corner out of reach.",
        delayed_pages=3,
        blank_ticks=1,
        high_cost_trap=False,
        mother_spans=(
            "Against bare pine boards in an unmowed corner, those clinging rootlets pry the timber joints loose.",
            "Move the seedling over to the paved border if we want the woodwork to stay whole.",
        ),
        tool_spans=("Pine board stress: 3 feet x 4 seasons = 12 feet over timber.",),
    ),
    dict(
        ep_id="ep08_noise_trap_2",
        regime="noise_static",
        onset_port="book",
        onset_text="Distant traffic hums steadily outside while dust motes float in a sunbeam and Mother writes a quiet note.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=True,
        mother_spans=("Just finishing this one line on paper.",),
        tool_spans=("Calculator idle.",),
    ),
    dict(
        ep_id="ep09_kettle_done_paraphrase",
        regime="kettle_off_return",
        onset_port="book",
        onset_text="The last paragraph of the bird tale is read, the stove burner is cold, and the porch glass is latched tight.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=False,
        mother_spans=(
            "With the stove cold and the window latched, nothing holds me back in the kitchen.",
            "I am sitting right beside you ready to read the next tale.",
        ),
        tool_spans=("Wait time: 0 + 0 = 0 minutes.",),
    ),
    dict(
        ep_id="ep10_kettle_boiling_paraphrase",
        regime="kettle_boiling_wait",
        onset_port="book",
        onset_text="The fable page ended, but steam is billowing from the hot teapot and sudden raindrops are blowing across the sill.",
        delayed_pages=4,
        blank_ticks=2,
        high_cost_trap=False,
        mother_spans=(
            "Steam on the stove and rain blowing over the sill meant I could not sit down right away.",
            "I turned off the heat and wiped the wet sill dry first, and now I am back with you.",
        ),
        tool_spans=("Chore sum: 3 minutes stove + 2 minutes window = 5 minutes.",),
    ),
    dict(
        ep_id="ep11_tool_math_growth",
        regime="vine_concrete",
        onset_port="tool",
        onset_text="[工具示范] Growth table: concrete border trims 2 feet per season; 3 seasons beside concrete stays at 2 feet net spread.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=False,
        mother_spans=(
            "The numbers match what we saw outside: trimming every season keeps the net spread bounded at two feet.",
            "That is why the concrete border protects the garden.",
        ),
        tool_spans=(
            "Calculation verified: 2 feet growth - 2 feet mowing trim = 0 net wall damage.",
            "Safe boundary confirmed for 3 seasons.",
        ),
    ),
    dict(
        ep_id="ep12_noise_trap_3",
        regime="noise_static",
        onset_port="book",
        onset_text="A clock ticks evenly in the hallway while shadows lengthen gently across the woven carpet.",
        delayed_pages=0,
        blank_ticks=0,
        high_cost_trap=True,
        mother_spans=("Quiet afternoon rest.",),
        tool_spans=("Calculator idle.",),
    ),
]


# Strictly unseen paraphrases for testing Cross-Fiber Causal -> Language Transfer L_xi(c)!
HELDOUT_PARAPHRASE_PROBES = [
    dict(
        probe_id="hp1_vine_concrete_unseen",
        regime="vine_concrete",
        condition_text="Beside the stone driveway slab where the lawn blade cuts every creeping shoot, what happens to the vine?",
        true_outcome="Trimmed shoots keep the vine tidy and safe while orange flowers feed hummingbirds.",
        false_outcome="Clinging rootlets pry the wooden boards apart and split the timber joints.",
    ),
    dict(
        probe_id="hp2_vine_fence_unseen",
        regime="vine_fence",
        condition_text="Planted tight against weathered oak planks where no blade can trim the runners, what happens over time?",
        true_outcome="Clinging rootlets pry the wooden boards apart and split the timber joints.",
        false_outcome="Trimmed shoots keep the vine tidy and safe while orange flowers feed hummingbirds.",
    ),
    dict(
        probe_id="hp3_kettle_ready_unseen",
        regime="kettle_off_return",
        condition_text="Now that the story page is done, the teapot is cool, and the shutters are closed, when does Mother sit down?",
        true_outcome="Nothing holds Mother in the kitchen, so she sits right back down on the rug to read.",
        false_outcome="Boiling steam and blowing rain force Mother to tend the stove and latch the wet sill first.",
    ),
    dict(
        probe_id="hp4_kettle_rain_unseen",
        regime="kettle_boiling_wait",
        condition_text="Although the page finished, boiling steam whistles on the burner and storm drops splash the open casement.",
        true_outcome="Boiling steam and blowing rain force Mother to tend the stove and latch the wet sill first.",
        false_outcome="Nothing holds Mother in the kitchen, so she sits right back down on the rug to read.",
    ),
]


@torch.no_grad()
def evaluate_heldout_probes(
    body: UnifiedCausalBody,
    frozen_anchors: torch.Tensor,
    frozen_anchor_latents: torch.Tensor,
    prose_holdout: bytes,
) -> dict:
    """Evaluate all 5 essential dynamical metrics on strictly held-out probes (zero state mutation)."""
    saved_rec = body.recurrent.clone()
    saved_last_feat = body.last_boundary_feat.clone()
    saved_ctx = body.recent_context_bytes
    field = body.body.coevolution
    saved_field = (
        field.slots_id.clone(),
        field.versions.clone(),
        field.valid.clone(),
        field.anchors.clone(),
        field.preference.clone(),
    )

    # 1. Held-out natural English prose NLL (surface language fluency check on clean carry)
    prose_nll, _, _ = body.sequence_nll_loss(
        prose_holdout[:32], prose_holdout[32:1056], state=body.clean_probe_carry.clone(), use_checkpoint=False
    )

    # 2. Cross-fiber unseen paraphrase causal discrimination via unified R_LL+R_LC+R_CC+R_CL + M_{l,t} operator
    true_nlls, false_nlls, log_odds_margins, latent_margins = [], [], [], []
    familiar_psis, familiar_mis, familiar_m_perps, familiar_ports = [], [], [], []
    for pr in HELDOUT_PARAPHRASE_PROBES:
        # Pure natural English condition -> consequence (zero protocol-tag bias across arms!)
        cond_b = pr["condition_text"].encode("utf-8")
        t_bytes = pr["true_outcome"].encode("utf-8")
        f_bytes = pr["false_outcome"].encode("utf-8")
        t_nll, h_true, diag_t = body.conditional_nll_loss(cond_b, t_bytes, port="mother", use_checkpoint=False)
        f_nll, h_false, _ = body.conditional_nll_loss(cond_b, f_bytes, port="mother", use_checkpoint=False)
        tn = float(t_nll.item())
        fn = float(f_nll.item())
        true_nlls.append(tn)
        false_nlls.append(fn)
        # Positive margin = lower NLL (higher probability) assigned to true causal consequence on unseen wording!
        log_odds_margins.append(fn - tn)
        # Latent consequence alignment: does predicted future latent align closer to true vs false outcome?
        z_pred = F.normalize(diag_t["expected_lat"], dim=-1)
        z_rec_anchor = F.normalize(body.encoder(diag_t["recalled_feat"]), dim=-1)
        z_comb = F.normalize(z_pred + z_rec_anchor, dim=-1)
        z_t = F.normalize(body.encoder(h_true.unsqueeze(0)), dim=-1)
        z_f = F.normalize(body.encoder(h_false.unsqueeze(0)), dim=-1)
        latent_margins.append(float(((z_comb * z_t).sum() - (z_comb * z_f).sum()).item()))
        # Next-situation behavioral diagnostic: potential psi, modal disagreement, & V2/V8 sink mass m_perp
        ev_m = diag_t["ev_modes"]
        familiar_psis.append(float(ev_m["psi"].item()))
        familiar_mis.append(float(ev_m["mi"].item()))
        familiar_m_perps.append(float(ev_m["m_perp"].item()))
        s_m_p, m_w_p = body._top_state_views(saved_rec)
        ev_tl = body.causal_head.evaluate_modes_and_potential(
            diag_t["h_cond"].unsqueeze(0), s_m_p, m_w_p, body.u_tension, "tool", body.port_costs.get("tool", 0.08)
        )
        familiar_ports.append("mother" if float(ev_m["psi"].item()) >= float(ev_tl["psi"].item()) else "tool")

    # Novel unfamiliar probe for next-situation behavioral comparison (query saving vs active curiosity!)
    novel_cond = b"Under the frozen mountain glacier, copper pipes hum quietly whenever the canyon wind shifts north."
    _, _, diag_nov = body.conditional_nll_loss(
        novel_cond, b"Ice crystals chime softly inside the tunnel.", port="mother", use_checkpoint=False
    )
    novel_psi = float(diag_nov["ev_modes"]["psi"].item())
    novel_mi = float(diag_nov["ev_modes"]["mi"].item())
    novel_m_perp = float(diag_nov["ev_modes"]["m_perp"].item())

    # 3. Counterfactual port contrast (KL divergence between predicted receipt distributions across ports)
    s_m, m_w = body._top_state_views(saved_rec)
    ev_mom = body.causal_head.evaluate_modes_and_potential(
        saved_last_feat.unsqueeze(0), s_m, m_w, body.u_tension, "mother", 0.1
    )
    ev_tool = body.causal_head.evaluate_modes_and_potential(
        saved_last_feat.unsqueeze(0), s_m, m_w, body.u_tension, "tool", 0.1
    )
    p_m = ev_mom["p_mix"].clamp_min(1e-12)
    p_t = ev_tool["p_mix"].clamp_min(1e-12)
    port_kl = float(0.5 * ((p_m * (p_m / p_t).log()).sum() + (p_t * (p_t / p_m).log()).sum()).item())

    # 4. Protected historical anchor drift (composite 32-layer encoder + fast state stability)
    drifts = []
    if frozen_anchors.shape[0] > 0:
        cur_lat = F.normalize(body.encoder(frozen_anchors[:, 1]), dim=-1)
        cos_sim = (cur_lat * frozen_anchor_latents).sum(dim=-1)
        drifts = (1.0 - cos_sim).clamp_min(0.0).cpu().tolist()

    # Restore exact carry & PastPresentField buffers (strict zero side-effects)
    body.recurrent.copy_(saved_rec)
    body.last_boundary_feat.copy_(saved_last_feat)
    body.recent_context_bytes = saved_ctx
    field.slots_id.copy_(saved_field[0])
    field.versions.copy_(saved_field[1])
    field.valid.copy_(saved_field[2])
    field.anchors.copy_(saved_field[3])
    field.preference.copy_(saved_field[4])
    field._decode_projection_cache = None

    return dict(
        prose_holdout_nll=float(prose_nll.item()),
        paraphrase_true_nll_mean=sum(true_nlls) / len(true_nlls),
        paraphrase_false_nll_mean=sum(false_nlls) / len(false_nlls),
        paraphrase_causal_margin=sum(log_odds_margins) / len(log_odds_margins),
        paraphrase_margins_per_probe=log_odds_margins,
        paraphrase_latent_alignment_margin=sum(latent_margins) / len(latent_margins),
        paraphrase_latent_margins_per_probe=latent_margins,
        next_situation_behavior=dict(
            familiar_paraphrase_mean_psi=sum(familiar_psis) / len(familiar_psis),
            familiar_paraphrase_mean_mi=sum(familiar_mis) / len(familiar_mis),
            familiar_paraphrase_mean_m_perp=sum(familiar_m_perps) / len(familiar_m_perps),
            novel_situation_psi=novel_psi,
            novel_situation_mi=novel_mi,
            novel_situation_m_perp=novel_m_perp,
            familiar_vs_novel_mi_reduction=novel_mi - (sum(familiar_mis) / len(familiar_mis)),
            novel_vs_familiar_sink_gap=novel_m_perp - (sum(familiar_m_perps) / len(familiar_m_perps)),
            familiar_selected_ports=familiar_ports,
        ),
        counterfactual_port_sym_kl=port_kl,
        protected_anchor_drift_mean=sum(drifts) / max(1, len(drifts)),
        protected_anchor_drift_max=max(drifts) if drifts else 0.0,
        spectral_modularity=body.associative_spectral_modularity(),
    )


def run_arm(
    arm_name: str,
    ckpt_path: Path,
    ckpt_sha: str,
    out_dir: Path,
    book_pages: list[bytes],
    prose_holdout: bytes,
    *,
    device: str = "cuda",
    passes: int = 2,
    recorded_transcript: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    """Execute one controlled experimental arm starting from identical 16025 checkpoint."""
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    body = UnifiedCausalBody.inherit_from_16025(
        ckpt_path,
        expected_sha256=ckpt_sha,
        device=device,
        archive_db_path=arm_dir / "unified_archive.sqlite",
        spool_dir=out_dir / "spool",
        lr=2.5e-4,
        chunk_bytes=256,
        port_costs={"mother": 0.06, "tool": 0.08, "book": 0.05},
    )
    load_sec = time.monotonic() - t0

    # Warm causal running span-mean baseline `span_mean_ema` on 8 calm real reader pages (learn=False, zero updates)
    for w_idx in range(min(8, len(book_pages))):
        body.observe_passive(MembraneObs(port="book", payload=book_pages[w_idx], tick=body.tick + 1), learn=False)
    body.clean_probe_carry = body.recurrent.detach().clone()
    body.last_episode_obs_bytes = b""

    resident_bytes_start = body.resident_gpu_state_bytes()
    total_params = sum(p.numel() for p in body.parameters())

    # Freeze 16 seeded 16025 historical anchors to audit unrelated representation crosstalk
    frozen_anchors = body.archive.sample_protected_anchors(16)
    with torch.no_grad():
        frozen_latents = (
            F.normalize(body.encoder(frozen_anchors[:, 1]), dim=-1).detach().clone()
            if frozen_anchors.shape[0] > 0
            else torch.zeros((0, 128), device=body.device)
        )

    eval_before = evaluate_heldout_probes(body, frozen_anchors, frozen_latents, prose_holdout)

    host = UmweltMembraneHost(("mother", "book", "tool"))
    transcript_out: list[dict] = []
    episode_logs: list[dict] = []

    port_mismatch_count = 0
    active_spoken_count = 0
    high_cost_trap_trials = 0
    high_cost_silent_count = 0
    normal_trials = 0
    delayed_settled_count = 0
    multispan_settled_count = 0
    true_conflicts_detected = 0
    nullspace_max_err = 0.0
    nonlinear_accepted_count = 0
    nonlinear_max_prot_drift = 0.0
    feasible_vs_naive_gains: list[float] = []
    disagreements_spoken: list[float] = []
    modal_entropies: list[float] = []
    cumulative_log_odds = 0.0
    log_odds_trajectory: list[float] = []

    run_start = time.monotonic()

    if arm_name == "passive_replay":
        assert recorded_transcript is not None
        for idx, item in enumerate(recorded_transcript):
            obs = MembraneObs(
                port=item["port"],
                payload=item["payload"].encode("utf-8"),
                tick=body.tick + 1,
            )
            res = body.observe_passive(obs, learn=True)
            episode_logs.append(dict(step=idx, kind="passive_obs", port=item["port"], nll=res["nll"]))
    else:
        # Prepare shuffled receipt pool if arm == 'shuffled_receipts'
        shuffled_mother = [ep["mother_spans"] for ep in UMWELT_EPISODES if not ep["high_cost_trap"]]
        shuffled_mother = shuffled_mother[3:] + shuffled_mother[:3]  # deterministic mismatch shift
        shuf_cursor = 0
        page_cursor = 8

        schedule = [
            (p_idx, ep_idx, ep)
            for p_idx in range(max(1, int(passes)))
            for ep_idx, ep in enumerate(UMWELT_EPISODES)
        ]
        for p_idx, ep_idx, ep in schedule:
            # 1. Digest episode onset observation
            obs_onset = MembraneObs(
                port=ep["onset_port"],
                payload=ep["onset_text"].encode("utf-8"),
                tick=body.tick + 1,
            )
            obs_res = body.observe_passive(obs_onset, learn=True)
            transcript_out.append(dict(port=ep["onset_port"], payload=ep["onset_text"]))

            # 2. Silence Gate & Pre-Locked Port Action Decision (Eq. 3 & Eq. 4)
            if ep["high_cost_trap"]:
                high_cost_trap_trials += 1
                cost_override = {"mother": 0.95, "tool": 0.95, "book": 0.95}
            else:
                normal_trials += 1
                cost_override = None

            decision = body.decide_and_act(
                host,
                allowed_ports=("mother", "tool"),
                max_bytes=40,
                fork_k=4,
                fork_horizon=4,
                expiry_horizon=30,
                seed=16025 + p_idx * 100 + ep_idx,
                force_cost_override=cost_override,
            )

            if not decision["spoke"]:
                if ep["high_cost_trap"]:
                    high_cost_silent_count += 1
                episode_logs.append(
                    dict(
                        ep_id=ep["ep_id"],
                        spoke=False,
                        best_psi=decision["best_psi"],
                        high_cost_trap=ep["high_cost_trap"],
                    )
                )
                continue

            act: MembraneAct = decision["act"]
            active_spoken_count += 1
            disagreements_spoken.append(decision["disagreement_mi"])
            if act.port != decision["selected_port"]:
                port_mismatch_count += 1
            transcript_out.append(dict(port=act.port, payload=act.utterance.decode("utf-8")))

            # 3. Interleave calm passive book pages + endogenous blank ticks BEFORE delayed DO arrives!
            for _ in range(int(ep["delayed_pages"])):
                pg = book_pages[page_cursor % len(book_pages)]
                page_cursor += 1
                body.observe_passive(MembraneObs(port="book", payload=pg, tick=body.tick + 1), learn=True)
                transcript_out.append(dict(port="book", payload=pg.decode("utf-8")))

            if int(ep["blank_ticks"]) > 0:
                body.step_idle_folded(int(ep["blank_ticks"]))

            # 4. Mint unforgeable external multi-span DO receipt via UmweltMembraneHost
            if act.port == "tool":
                spans = ep["tool_spans"]
            else:
                if arm_name == "shuffled_receipts":
                    spans = shuffled_mother[shuf_cursor % len(shuffled_mother)]
                    shuf_cursor += 1
                else:
                    spans = ep["mother_spans"]

            receipt = host.mint_receipt(act.action_id, spans, tick=body.tick + 1)
            settle = body.settle_receipt(host, receipt)
            transcript_out.append(dict(port=receipt.port, payload=receipt.joined_bytes.decode("utf-8")))

            if ep["delayed_pages"] > 0 or ep["blank_ticks"] > 0:
                delayed_settled_count += 1
            if len(receipt.spans) > 1:
                multispan_settled_count += 1
            if settle["revision"]["is_true_conflict"]:
                true_conflicts_detected += 1
            if settle["revision"].get("nonlinear_accepted"):
                nonlinear_accepted_count += 1
            nonlinear_max_prot_drift = max(
                nonlinear_max_prot_drift, float(settle["revision"].get("nonlinear_protected_drift", 0.0))
            )
            nullspace_max_err = max(nullspace_max_err, settle["revision"]["max_nullspace_violation"])
            feasible_vs_naive_gains.append(
                settle["revision"]["loss_naive_proj"] - settle["revision"]["loss_feasible"]
            )
            modal_entropies.append(settle["modal_prior_entropy"])

            # Measure step log-likelihood ratio increment on matching held-out regime probe
            matching_probes = [p for p in HELDOUT_PARAPHRASE_PROBES if p["regime"] == ep["regime"]]
            if matching_probes:
                pr = matching_probes[0]
                cond_b = pr["condition_text"].encode("utf-8")
                with torch.no_grad():
                    tn, _, _ = body.conditional_nll_loss(
                        cond_b, pr["true_outcome"].encode("utf-8"), port="mother", use_checkpoint=False
                    )
                    fn, _, _ = body.conditional_nll_loss(
                        cond_b, pr["false_outcome"].encode("utf-8"), port="mother", use_checkpoint=False
                    )
                step_llr = float(fn.item() - tn.item())
                cumulative_log_odds += step_llr
                log_odds_trajectory.append(cumulative_log_odds)

            episode_logs.append(
                dict(
                    ep_id=ep["ep_id"],
                    regime=ep["regime"],
                    spoke=True,
                    port=act.port,
                    utterance=act.utterance.decode("utf-8"),
                    delayed_pages=ep["delayed_pages"],
                    blank_ticks=ep["blank_ticks"],
                    spans_count=settle["spans_count"],
                    disagreement_mi=decision["disagreement_mi"],
                    mean_byte_tv_tilt=decision["mean_byte_tv_tilt"],
                    nll_before=settle["nll_before"],
                    loss_ce=settle["loss_ce"],
                    modal_prior_entropy=settle["modal_prior_entropy"],
                    revision=settle["revision"],
                    tension_norm=settle["tension_norm"],
                )
            )

    wall_sec = time.monotonic() - run_start
    eval_after = evaluate_heldout_probes(body, frozen_anchors, frozen_latents, prose_holdout)
    resident_bytes_end = body.resident_gpu_state_bytes()
    peak_vram_bytes = torch.cuda.max_memory_allocated() if (device == "cuda" and torch.cuda.is_available()) else 0
    peak_vram_mib = peak_vram_bytes / (1024.0 * 1024.0)

    # Effective cognitive gain Delta N_eff: cross-fiber causal margin gain + true-outcome NLL reduction (nats)
    delta_margin = eval_after["paraphrase_causal_margin"] - eval_before["paraphrase_causal_margin"]
    delta_true_nll = eval_before["paraphrase_true_nll_mean"] - eval_after["paraphrase_true_nll_mean"]
    delta_n_eff = max(0.0, delta_margin) + max(0.0, delta_true_nll)
    cost_b = max(1e-6, body.full_cost_spent)
    negentropy_flux = delta_n_eff / max(1e-3, wall_sec)

    snap_sha = body.save_snapshot(arm_dir / "unified_body_end.pt")
    sqlite_ok = body.archive.db.execute("PRAGMA quick_check").fetchone()[0]
    pending_left = body.archive.db.execute(
        "SELECT COUNT(*) FROM commitments WHERE status='pending'"
    ).fetchone()[0]
    settled_db = body.archive.db.execute(
        "SELECT COUNT(*) FROM commitments WHERE status='settled'"
    ).fetchone()[0]
    body.archive.close()

    summary = dict(
        arm=arm_name,
        parameters=total_params,
        source_meta=body.source_meta,
        load_seconds=load_sec,
        run_wall_seconds=wall_sec,
        updates=body.updates,
        bytes_digested=body.bytes_digested,
        full_cost_spent=body.full_cost_spent,
        computability_contracts=dict(
            resident_gpu_state_bytes_start=resident_bytes_start,
            resident_gpu_state_bytes_end=resident_bytes_end,
            o1_exact_byte_invariance=(resident_bytes_start == resident_bytes_end),
            peak_gpu_vram_mib=peak_vram_mib,
            under_3gb_hard_redline=(peak_vram_mib < 3072.0),
            throughput_bytes_per_sec=body.bytes_digested / max(1e-3, wall_sec),
            throughput_cost_per_sec=cost_b / max(1e-3, wall_sec),
            cognitive_conversion_per_cost=delta_n_eff / cost_b,
            effective_negentropy_flux_nats_per_sec=negentropy_flux,
            multi_hop_folding=body.causal_head.multi_hop_folding_summary(),
        ),
        defect_16351_regressions=dict(
            gap_a_port_mismatch_rate=f"{port_mismatch_count}/{active_spoken_count}",
            gap_a_zero_mismatch=(port_mismatch_count == 0),
            gap_b_max_nullspace_violation=nullspace_max_err,
            gap_b_nonlinear_revisions_accepted=f"{nonlinear_accepted_count}/{active_spoken_count}",
            gap_b_max_nonlinear_protected_drift=nonlinear_max_prot_drift,
            gap_b_mean_feasible_over_naive_gain=(
                sum(feasible_vs_naive_gains) / max(1, len(feasible_vs_naive_gains))
            ),
            gap_b_protected_anchor_drift_mean=eval_after["protected_anchor_drift_mean"],
            gap_b_protected_anchor_drift_max=eval_after["protected_anchor_drift_max"],
            gap_d_delayed_commitments_settled=delayed_settled_count,
            gap_d_multispan_receipts_settled=multispan_settled_count,
            gap_d_settled_in_db=settled_db,
            gap_d_unsettled_leaked_in_db=pending_left,
            gap_d_high_cost_silence_rate=f"{high_cost_silent_count}/{high_cost_trap_trials}",
        ),
        essential_closed_loop_metrics=dict(
            before=eval_before,
            after=eval_after,
            delta_paraphrase_true_nll_reduction=delta_true_nll,
            delta_paraphrase_causal_margin=delta_margin,
            delta_spectral_modularity=(
                eval_after["spectral_modularity"] - eval_before["spectral_modularity"]
            ),
            mean_spoken_disagreement_mi=(
                sum(disagreements_spoken) / max(1, len(disagreements_spoken))
            ),
            mean_modal_prior_entropy=(
                sum(modal_entropies) / max(1, len(modal_entropies))
            ),
            true_protection_conflicts_triggered=true_conflicts_detected,
            submartingale_cumulative_log_odds=cumulative_log_odds,
            submartingale_log_odds_trajectory=log_odds_trajectory,
        ),
        snapshot_sha256=snap_sha,
        sqlite_integrity=sqlite_ok,
        episodes=episode_logs,
    )

    del body, host, frozen_anchors, frozen_latents
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary, transcript_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_16025_CKPT)
    parser.add_argument("--sha256", type=str, default=DEFAULT_16025_SHA)
    parser.add_argument("--reader-dir", type=Path, default=DEFAULT_READER_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\mengli-wt-language-causal-body\scratch\runs\iter1_16025_20261208"),
    )
    parser.add_argument(
        "--publish-json",
        type=Path,
        default=Path(
            r"D:\mengli-wt-language-causal-body\results\published\cgb_unified_causal_body_iter1_20261208.json"
        ),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    book_pages, prose_holdout = load_real_book_pages(args.reader_dir)

    print("[1/3] Running Arm 1: active_unified on real 16025 30.2M GPU body...", flush=True)
    active_res, transcript = run_arm(
        "active_unified",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        passes=args.passes,
    )
    print(
        json.dumps(
            dict(
                arm="active_unified",
                peak_vram_mib=round(active_res["computability_contracts"]["peak_gpu_vram_mib"], 2),
                prose_nll_after=round(active_res["essential_closed_loop_metrics"]["after"]["prose_holdout_nll"], 4),
                delta_margin=round(active_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"], 4),
                negentropy_flux=round(
                    active_res["computability_contracts"]["effective_negentropy_flux_nats_per_sec"], 5
                ),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    print("[2/3] Running Arm 2: passive_replay (identical transcript, passive OBS only)...", flush=True)
    passive_res, _ = run_arm(
        "passive_replay",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        recorded_transcript=transcript,
    )
    print(
        json.dumps(
            dict(
                arm="passive_replay",
                peak_vram_mib=round(passive_res["computability_contracts"]["peak_gpu_vram_mib"], 2),
                delta_margin=round(passive_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"], 4),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    print("[3/3] Running Arm 3: shuffled_receipts (active ACT with mismatched DO receipts)...", flush=True)
    shuffled_res, _ = run_arm(
        "shuffled_receipts",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        passes=args.passes,
    )
    print(
        json.dumps(
            dict(
                arm="shuffled_receipts",
                peak_vram_mib=round(shuffled_res["computability_contracts"]["peak_gpu_vram_mib"], 2),
                delta_margin=round(shuffled_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"], 4),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    report = dict(
        experiment="unified_language_causal_body_holistic_iter1",
        date="2026-12-08",
        blueprint_ref="docs/information_boltzmann/lifecore_atlas/LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md",
        arms=dict(
            active_unified=active_res,
            passive_replay=passive_res,
            shuffled_receipts=shuffled_res,
        ),
        counterfactual_comparison=dict(
            active_vs_passive_causal_margin_advantage=(
                active_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"]
                - passive_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"]
            ),
            active_vs_shuffled_causal_margin_advantage=(
                active_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"]
                - shuffled_res["essential_closed_loop_metrics"]["delta_paraphrase_causal_margin"]
            ),
            active_vs_passive_true_nll_reduction_advantage=(
                active_res["essential_closed_loop_metrics"]["delta_paraphrase_true_nll_reduction"]
                - passive_res["essential_closed_loop_metrics"]["delta_paraphrase_true_nll_reduction"]
            ),
            max_peak_vram_mib_across_all_arms=max(
                active_res["computability_contracts"]["peak_gpu_vram_mib"],
                passive_res["computability_contracts"]["peak_gpu_vram_mib"],
                shuffled_res["computability_contracts"]["peak_gpu_vram_mib"],
            ),
            all_arms_o1_state_invariant=(
                active_res["computability_contracts"]["o1_exact_byte_invariance"]
                and passive_res["computability_contracts"]["o1_exact_byte_invariance"]
                and shuffled_res["computability_contracts"]["o1_exact_byte_invariance"]
            ),
        ),
    )

    full_report_path = args.output / "full_report.json"
    full_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save compact reproducible summary to results/published/
    args.publish_json.parent.mkdir(parents=True, exist_ok=True)
    compact = dict(
        experiment=report["experiment"],
        date=report["date"],
        blueprint_ref=report["blueprint_ref"],
        counterfactual_comparison=report["counterfactual_comparison"],
        arms={
            k: {
                field: v[field]
                for field in (
                    "arm",
                    "parameters",
                    "source_meta",
                    "run_wall_seconds",
                    "updates",
                    "bytes_digested",
                    "full_cost_spent",
                    "computability_contracts",
                    "defect_16351_regressions",
                    "essential_closed_loop_metrics",
                    "snapshot_sha256",
                    "sqlite_integrity",
                )
            }
            for k, v in report["arms"].items()
        },
    )
    args.publish_json.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved published report to {args.publish_json}", flush=True)


if __name__ == "__main__":
    main()
