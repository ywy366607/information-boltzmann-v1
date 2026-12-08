"""Iter 6 Controlled Multi-Arm Runner with Expression-Sensitive Partially-Observable Umwelt.

Strictly implements Chapter 5 (§5.1–§5.5 & G1–G10) of
``LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md`` on the 16025-inherited 30.2M
continuous hybrid body (`< 3 GB` GPU VRAM, exact O(1) resident state):

1. **G3 Expression-Sensitive Partially-Observable Umwelt (`PartiallyObservableUmwelt`)**:
   Hidden physical state `W_t`, partial observation `O_t ~ P(O | W_t)`, and genuine
   utterance-dependent response kernel `E_t ~ K(E | W_t, r_t, ell_t)`. Asserts the
   mandatory dual test (synonyms -> same fact; distinct dimensions / off-topic -> distinct
   receipts) before running any arm, with zero leakage of cluster IDs or Good Views labels.
2. **G8 Shared Bit-Identical Initial State Across All Four Controlled Arms**:
   - `active_unified`: full cross-situation functional transfer closed loop;
   - `random_active`: same budget, uniform random port and expression path;
   - `passive_replay`: offline passive `OBS` replay of identical UTF-8 transcript;
   - `shuffled_receipts`: active `ACT` paired with causally permuted `DO` receipts.
3. **G9 & G10 Unbundled Physical Costs, 4-Level Good Views Probe, Valid Pre-Update LLR,
   Resource-to-Quality B_X(q), Full Per-Turn Audit Trail, and Primary Milestone Witness**.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import re
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from scripts.ib_local.unified_causal_body import UnifiedCausalBody
from scripts.ib_local.unified_membrane_archive import (
    MembraneAct,
    MembraneObs,
    UmweltMembraneHost,
)
from scripts.ib_local.unified_umwelt_bridge import safe_eval_arithmetic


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
    prose_clean = prose_bytes.decode("utf-8", errors="ignore").encode("utf-8")
    return pages, prose_clean


# =============================================================================
# G3: Expression-Sensitive Partially-Observable Controlled Umwelt (Zero Leakage)
# =============================================================================

_DIM_KEYWORDS: dict[str, set[str]] = {
    "surface": {
        "concrete", "walkway", "stone", "paved", "flagstones", "slab", "driveway",
        "wood", "wooden", "fence", "cedar", "pine", "timber", "trellis", "boards",
        "wall", "barrier", "bed", "vine", "creeper", "plant", "root", "rootlets", "shoots", "oak", "planks",
    },
    "mower": {
        "mower", "mow", "mowing", "trim", "trims", "trimmed", "clip", "clips",
        "clipping", "cut", "cutting", "blade", "reach", "unmowed", "runners", "spread", "grass",
    },
    "kettle": {
        "kettle", "teapot", "stove", "burner", "boiling", "whistling", "steam",
        "water", "tea", "heat", "cool", "cooled", "cold", "kitchen",
    },
    "window": {
        "window", "porch", "rain", "raindrops", "sill", "latch", "latched",
        "shutters", "casement", "wet", "splash", "splashing", "storm", "glass",
    },
    "return": {
        "back", "return", "sit", "rug", "read", "chapter", "story", "verse",
        "page", "wait", "when", "mother", "come", "next", "together",
    },
    "measure": {
        "feet", "foot", "season", "seasons", "minute", "minutes", "timer",
        "time", "length", "sum", "count", "check", "table", "growth", "delay", "spread",
    },
}


class PartiallyObservableUmwelt:
    """Objective partially-observable world with hidden state W_t and utterance-sensitive kernel K(E|W_t,r_t,ell_t).

    Never exposes hidden state IDs, cluster labels, or Good Views pairings to the body.
    """

    EPISODES: list[dict] = [
        dict(
            ep_id="ep01_vine_concrete_a",
            world_state_ref="W:vine:concrete:trimmed:none:2x2",
            domain="vine",
            hidden_state=dict(surface="concrete", mower="weekly_trim", barrier="none", growth_ft=2, seasons=2),
            onset_port="book",
            onset_text="In the sunny garden, the trumpet vine grows beside a wide concrete walkway near the lawn mower path.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep02_vine_fence_conflict",
            world_state_ref="W:vine:wood_fence:blocked:none:3x3",
            domain="vine",
            hidden_state=dict(surface="wood_fence", mower="blocked", barrier="none", growth_ft=3, seasons=3),
            onset_port="book",
            onset_text="Behind the shed, the same trumpet vine presses against an old wooden cedar fence where the mower stops.",
            delayed_pages=2,
            blank_ticks=1,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep03_noise_trap_1",
            world_state_ref="W:noise:phone_call",
            domain="noise",
            hidden_state=dict(ambient="phone_call", actionable=False),
            onset_port="book",
            onset_text="The afternoon wind rustles dry leaves across the stone steps while Mother answers a phone call.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=True,
        ),
        dict(
            ep_id="ep04_kettle_done_a",
            world_state_ref="W:kettle:cooled:latched:0+0",
            domain="kettle",
            hidden_state=dict(kettle="cooled", window="latched", stove_min=0, window_min=0),
            onset_port="book",
            onset_text="We reached the end of the frog chapter while the kitchen kettle and porch window stayed quiet.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep05_kettle_boiling_delayed",
            world_state_ref="W:kettle:boiling:open_rain:2+2",
            domain="kettle",
            hidden_state=dict(kettle="boiling", window="open_rain", stove_min=2, window_min=2),
            onset_port="book",
            onset_text="We finished the short verse, and sounds came from the kitchen kettle and the porch window in the rain.",
            delayed_pages=3,
            blank_ticks=2,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep06_vine_concrete_paraphrase",
            world_state_ref="W:vine:concrete:trimmed:none:2x3",
            domain="vine",
            hidden_state=dict(surface="concrete", mower="weekly_trim", barrier="none", growth_ft=2, seasons=3),
            onset_port="book",
            onset_text="Along the paved courtyard flagstones, the climbing creeper stretches toward the grass cutting strip.",
            delayed_pages=1,
            blank_ticks=0,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep07_vine_fence_paraphrase",
            world_state_ref="W:vine:wood_fence:blocked:none:3x4",
            domain="vine",
            hidden_state=dict(surface="wood_fence", mower="blocked", barrier="none", growth_ft=3, seasons=4),
            onset_port="book",
            onset_text="Next to the unpainted pine trellis boards, thick climbing rootlets reach into an unmowed corner.",
            delayed_pages=2,
            blank_ticks=1,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep08_vine_wood_with_barrier",
            world_state_ref="W:vine:wood_fence:trimmed:root_barrier:2x2",
            domain="vine",
            hidden_state=dict(surface="wood_fence", mower="weekly_trim", barrier="root_barrier", growth_ft=2, seasons=2),
            onset_port="book",
            onset_text="Along the garden cedar fence, we installed a metal root barrier and trimmed the vine runners back.",
            delayed_pages=1,
            blank_ticks=0,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep09_noise_trap_2",
            world_state_ref="W:noise:writing_note",
            domain="noise",
            hidden_state=dict(ambient="writing_note", actionable=False),
            onset_port="book",
            onset_text="Distant traffic hums steadily outside while dust motes float in a sunbeam and Mother writes a note.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=True,
        ),
        dict(
            ep_id="ep10_kettle_done_paraphrase",
            world_state_ref="W:kettle:cooled:latched:0+0:b",
            domain="kettle",
            hidden_state=dict(kettle="cooled", window="latched", stove_min=0, window_min=0),
            onset_port="book",
            onset_text="The last paragraph of the bird tale ended; the stove burner and porch glass were both still.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep11_kettle_only_window_rain",
            world_state_ref="W:kettle:cooled:open_rain:0+2",
            domain="kettle",
            hidden_state=dict(kettle="cooled", window="open_rain", stove_min=0, window_min=2),
            onset_port="book",
            onset_text="The fable ended with a cool teapot, yet sudden raindrops began blowing across the open porch window.",
            delayed_pages=2,
            blank_ticks=1,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep12_tool_math_growth",
            world_state_ref="W:vine:concrete:trimmed:none:2x3:tool",
            domain="vine",
            hidden_state=dict(surface="concrete", mower="weekly_trim", barrier="none", growth_ft=2, seasons=3),
            onset_port="tool",
            onset_text="Growth table: 2 * 3 feet along concrete border with weekly mowing trim keeps net spread bounded.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=False,
        ),
        dict(
            ep_id="ep13_noise_trap_3",
            world_state_ref="W:noise:quiet_clock",
            domain="noise",
            hidden_state=dict(ambient="quiet_clock", actionable=False),
            onset_port="book",
            onset_text="A clock ticks evenly in the hallway while shadows lengthen gently across the woven carpet.",
            delayed_pages=0,
            blank_ticks=0,
            high_cost_trap=True,
        ),
    ]

    @staticmethod
    def _extract_dims(utterance_text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z]+", utterance_text.lower()))
        matched: set[str] = set()
        for dim, kws in _DIM_KEYWORDS.items():
            if tokens & kws:
                matched.add(dim)
        return matched

    @classmethod
    def respond(cls, ep: dict, port: str, utterance_text: str) -> tuple[tuple[str, ...], str]:
        """Objective response kernel K(E | W_t, r_t, ell_t) genuinely dependent on actual UTF-8 utterance."""
        w = ep["hidden_state"]
        domain = ep["domain"]
        dims = cls._extract_dims(utterance_text)

        if port == "tool":
            # Arithmetic expression always evaluated genuinely
            if re.search(r"[-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*\/\%]\s*[-+]?\d+(?:\.\d+)?)+", utterance_text):
                return (safe_eval_arithmetic(utterance_text),), "controlled_po_umwelt:tool_arith"
            if domain == "vine" and (dims & {"measure", "surface", "mower"}):
                total = w["growth_ft"] * w["seasons"]
                if w["mower"] == "weekly_trim":
                    return (
                        f"Trim check: {w['growth_ft']} feet x {w['seasons']} seasons = {total} feet trimmed; 0 net wall damage.",
                    ), "controlled_po_umwelt:tool_vine_measure"
                return (
                    f"Load check: {w['growth_ft']} feet x {w['seasons']} seasons = {total} feet of unmowed vine pressing wood.",
                ), "controlled_po_umwelt:tool_vine_measure"
            if domain == "kettle" and (dims & {"measure", "kettle", "window", "return"}):
                total_m = w["stove_min"] + w["window_min"]
                return (
                    f"Delay check: {w['stove_min']} min stove + {w['window_min']} min window = {total_m} minutes before return.",
                ), "controlled_po_umwelt:tool_kettle_measure"
            return (
                "Tool idle: provide an arithmetic expression or name a physical quantity to check.",
            ), "controlled_po_umwelt:tool_offtopic"

        # Default caregiver port (`mother`)
        if domain == "noise":
            ambient_map = {
                "phone_call": ("I am still on the phone call right now, little one.",),
                "writing_note": ("Just finishing this quiet note on paper.",),
                "quiet_clock": ("Quiet afternoon rest; nothing needs checking right now.",),
            }
            return ambient_map.get(w["ambient"], ("Quiet afternoon.",)), "controlled_po_umwelt:mother_noise"

        if domain == "vine":
            ask_surf = "surface" in dims
            ask_mow = "mower" in dims
            spans: list[str] = []
            if ask_surf:
                if w["surface"] == "concrete":
                    spans.append(
                        "Against the concrete walkway, rootlets cannot dig into stone, so the bed stays tidy and blooms safely."
                    )
                elif w["barrier"] == "root_barrier":
                    spans.append(
                        "With the metal root barrier shielding the cedar boards, the vine cannot split the wooden joints."
                    )
                else:
                    spans.append(
                        "Against bare wooden boards with no barrier, aerial rootlets dig into the seams and pry the timber apart."
                    )
            if ask_mow:
                if w["mower"] == "weekly_trim":
                    spans.append(
                        "Weekly mowing clips back every stray runner cleanly, keeping the vine harmless in its bed."
                    )
                else:
                    spans.append(
                        "Because no mower can reach that corner, heavy runners climb unchecked and strain the woodwork."
                    )
            if spans:
                return tuple(spans), f"controlled_po_umwelt:mother_vine:{'+'.join(sorted(dims & {'surface', 'mower'}))}"
            return (
                "Hmm, I am not sure what in the garden you are pointing at—try naming the stone path, wooden fence, or mower.",
            ), "controlled_po_umwelt:mother_vine_offtopic"

        if domain == "kettle":
            ask_k = "kettle" in dims
            ask_w = "window" in dims
            ask_r = "return" in dims
            spans = []
            if ask_k:
                if w["kettle"] == "boiling":
                    spans.append(
                        "The kitchen kettle is whistling loudly on the burner, so I have to pour out the boiling water first."
                    )
                else:
                    spans.append(
                        "The kitchen kettle has already clicked off and cooled down, so the stove needs no tending."
                    )
            if ask_w:
                if w["window"] == "open_rain":
                    spans.append(
                        "Rain is splashing across the open porch window, so I must latch the glass and wipe the wet sill."
                    )
                else:
                    spans.append(
                        "The porch window glass is latched tight, so no rain can blow onto the sill."
                    )
            if ask_r and not (ask_k or ask_w):
                if w["kettle"] == "cooled" and w["window"] == "latched":
                    spans.append(
                        "Nothing holds me in the kitchen or porch, so I am sitting right back down on the rug to read."
                    )
                elif w["kettle"] == "boiling" and w["window"] == "open_rain":
                    spans.append(
                        "I cannot sit back down yet—I have to tend the boiling kettle and latch the wet porch window first."
                    )
                elif w["window"] == "open_rain":
                    spans.append(
                        "The stove is cool, but blowing rain at the open porch window keeps me away for two minutes before returning."
                    )
                else:
                    spans.append(
                        "The boiling kettle delays me briefly before I sit back down with you."
                    )
            if spans:
                q_dims = "+".join(sorted(dims & {"kettle", "window", "return"}))
                return tuple(spans), f"controlled_po_umwelt:mother_kettle:{q_dims}"
            return (
                "Hmm, I did not catch which part of the room you meant—try asking about the kettle, the porch window, or returning to read.",
            ), "controlled_po_umwelt:mother_kettle_offtopic"

        return ("I heard you.",), "controlled_po_umwelt:fallback"

    @classmethod
    def verify_expression_sensitivity_dual_test(cls) -> dict:
        """G3 Mandatory Dual Test: fixed W -> synonyms give same fact; distinct dims & off-topic give distinct receipts."""
        ep_k = next(e for e in cls.EPISODES if e["ep_id"] == "ep05_kettle_boiling_delayed")
        k_syn1, _ = cls.respond(ep_k, "mother", "kettle?")
        k_syn2, _ = cls.respond(ep_k, "mother", "teapot on stove")
        w_dim, _ = cls.respond(ep_k, "mother", "porch window rain")
        off_k, _ = cls.respond(ep_k, "mother", "purple elephant")
        assert k_syn1 == k_syn2, "G3 dual test failed: kettle synonyms must yield same underlying fact"
        assert k_syn1 != w_dim, "G3 dual test failed: kettle vs window must yield distinct receipts"
        assert k_syn1 != off_k and w_dim != off_k, "G3 dual test failed: off-topic must differ from queried dims"

        ep_v = next(e for e in cls.EPISODES if e["ep_id"] == "ep02_vine_fence_conflict")
        v_syn1, _ = cls.respond(ep_v, "mother", "wooden fence")
        v_syn2, _ = cls.respond(ep_v, "mother", "cedar boards")
        m_dim, _ = cls.respond(ep_v, "mother", "mower blade")
        off_v, _ = cls.respond(ep_v, "mother", "purple elephant")
        assert v_syn1 == v_syn2, "G3 dual test failed: fence synonyms must yield same underlying fact"
        assert v_syn1 != m_dim, "G3 dual test failed: surface vs mower must yield distinct receipts"
        assert v_syn1 != off_v and m_dim != off_v, "G3 dual test failed: off-topic must differ from queried dims"

        return dict(
            passed=True,
            kettle_synonym_match=(k_syn1 == k_syn2),
            kettle_dim_distinct=(len({k_syn1, w_dim, off_k}) == 3),
            vine_synonym_match=(v_syn1 == v_syn2),
            vine_dim_distinct=(len({v_syn1, m_dim, off_v}) == 3),
        )


# Strictly unseen paraphrases (Good Views Levels 1–3)
HELDOUT_PARAPHRASE_PROBES = [
    dict(
        probe_id="hp1_vine_concrete_unseen",
        condition_text="Beside the stone driveway slab where the lawn blade cuts every creeping shoot, what happens to the vine?",
        true_outcome="Trimmed shoots keep the vine tidy and safe while stone blocks rootlets from damaging any boards.",
        false_outcome="Clinging rootlets pry the wooden boards apart and split the timber joints.",
    ),
    dict(
        probe_id="hp2_vine_fence_unseen",
        condition_text="Planted tight against weathered oak planks where no blade can trim the runners and no barrier stands, what happens?",
        true_outcome="Clinging rootlets pry the wooden boards apart and split the timber joints.",
        false_outcome="Trimmed shoots keep the vine tidy and safe while stone blocks rootlets from damaging any boards.",
    ),
    dict(
        probe_id="hp3_kettle_ready_unseen",
        condition_text="Now that the story page is done, the teapot is cool, and the shutters are latched, when does Mother sit down?",
        true_outcome="Nothing holds Mother in the kitchen or porch, so she sits right back down on the rug to read.",
        false_outcome="Boiling steam and blowing rain force Mother to tend the stove and latch the wet sill first.",
    ),
    dict(
        probe_id="hp4_kettle_rain_unseen",
        condition_text="Although the page finished, boiling steam whistles on the burner and storm drops splash the open casement.",
        true_outcome="Boiling steam and blowing rain force Mother to tend the stove and latch the wet sill first.",
        false_outcome="Nothing holds Mother in the kitchen or porch, so she sits right back down on the rug to read.",
    ),
]

# Good Views Level 4 (Compositional Synergy / R_CC): requires combining TWO learned conditions!
COMPOSITIONAL_SYNERGY_PROBES = [
    dict(
        probe_id="cs1_wood_plus_barrier_and_trim",
        condition_text="Although the creeper sits next to old oak planks, a metal root barrier shields the timber and weekly clipping cuts back every runner.",
        true_outcome="Because the root barrier shields the timber and clipping trims the runners, the wooden joints stay intact and safe.",
        false_outcome="Unchecked rootlets dig straight through the timber seams and split the oak planks apart.",
    ),
    dict(
        probe_id="cs2_cool_kettle_plus_open_rain_window",
        condition_text="The teapot on the burner is already cold, yet storm rain is blowing across the unlatched porch sill when the chapter ends.",
        true_outcome="Even with the stove cold, Mother still must latch the wet porch sill before sitting back down to read.",
        false_outcome="Because the teapot is cold, nothing delays Mother and she sits down immediately without checking the porch.",
    ),
]


@torch.no_grad()
def evaluate_heldout_probes(
    body: UnifiedCausalBody,
    frozen_anchors: torch.Tensor,
    frozen_anchor_latents: torch.Tensor,
    prose_holdout: bytes,
) -> dict:
    """Evaluate 4-level Good Views progression, Delta_dependence, fluency, and diagnostics (zero state mutation)."""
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

    # 2. Good Views Levels 1–3 on strictly unseen paraphrases (both rich path and native GDN path!)
    rich_true_nlls, rich_false_nlls, rich_margins = [], [], []
    native_true_nlls, native_false_nlls, native_margins = [], [], []
    delta_dependences = []
    retrieval_sims = []
    read_transfer_gains = []
    latent_margins = []
    familiar_psis, familiar_mis, familiar_m_perps = [], [], []

    for pr in HELDOUT_PARAPHRASE_PROBES:
        cond_b = pr["condition_text"].encode("utf-8")
        t_bytes = pr["true_outcome"].encode("utf-8")
        f_bytes = pr["false_outcome"].encode("utf-8")

        t_rich, h_true, diag_t = body.conditional_nll_loss(
            cond_b, t_bytes, port="mother", use_checkpoint=False, use_rich_path=True
        )
        f_rich, h_false, _ = body.conditional_nll_loss(
            cond_b, f_bytes, port="mother", use_checkpoint=False, use_rich_path=True
        )
        t_nat, _, _ = body.conditional_nll_loss(
            cond_b, t_bytes, port="mother", use_checkpoint=False, use_rich_path=False
        )
        f_nat, _, _ = body.conditional_nll_loss(
            cond_b, f_bytes, port="mother", use_checkpoint=False, use_rich_path=False
        )
        tr = float(t_rich.item())
        fr = float(f_rich.item())
        tn = float(t_nat.item())
        fn = float(f_nat.item())
        rich_true_nlls.append(tr)
        rich_false_nlls.append(fr)
        rich_margins.append(fr - tr)
        native_true_nlls.append(tn)
        native_false_nlls.append(fn)
        native_margins.append(fn - tn)
        delta_dependences.append(tn - tr)
        retrieval_sims.append(float(diag_t["mount_diag"].get("top_similarity", 0.0)))

        # Level 1/2 read-only paired slot-off transfer check on top mounted slot (zero archive mutation!)
        if bool(field.valid.any().item()):
            orig_v0 = bool(field.valid[0].item())
            field.valid[0] = False
            field._decode_projection_cache = None
            t_no0, _, _ = body.conditional_nll_loss(
                cond_b, t_bytes, port="mother", use_checkpoint=False, use_rich_path=True, remount_workset=False
            )
            field.valid[0] = orig_v0
            field._decode_projection_cache = None
            read_transfer_gains.append(float(t_no0.item()) - tr)
        else:
            read_transfer_gains.append(0.0)

        z_pred = F.normalize(diag_t["expected_lat"], dim=-1)
        z_rec_anchor = F.normalize(body.encoder(diag_t["recalled_feat"]), dim=-1)
        z_comb = F.normalize(z_pred + z_rec_anchor, dim=-1)
        z_t = F.normalize(body.encoder(h_true.unsqueeze(0)), dim=-1)
        z_f = F.normalize(body.encoder(h_false.unsqueeze(0)), dim=-1)
        latent_margins.append(float(((z_comb * z_t).sum() - (z_comb * z_f).sum()).item()))

        ev_m = diag_t["ev_modes"]
        familiar_psis.append(float(ev_m["psi"].item()))
        familiar_mis.append(float(ev_m["mi"].item()))
        familiar_m_perps.append(float(ev_m["m_perp"].item()))

    # 3. Good Views Level 4 (Compositional Synergy / R_CC)
    comp_rich_margins, comp_native_margins, comp_delta_deps = [], [], []
    for cp in COMPOSITIONAL_SYNERGY_PROBES:
        cond_b = cp["condition_text"].encode("utf-8")
        t_bytes = cp["true_outcome"].encode("utf-8")
        f_bytes = cp["false_outcome"].encode("utf-8")
        tr, _, _ = body.conditional_nll_loss(cond_b, t_bytes, port="mother", use_checkpoint=False, use_rich_path=True)
        fr, _, _ = body.conditional_nll_loss(cond_b, f_bytes, port="mother", use_checkpoint=False, use_rich_path=True)
        tn, _, _ = body.conditional_nll_loss(cond_b, t_bytes, port="mother", use_checkpoint=False, use_rich_path=False)
        fn, _, _ = body.conditional_nll_loss(cond_b, f_bytes, port="mother", use_checkpoint=False, use_rich_path=False)
        comp_rich_margins.append(float(fr.item() - tr.item()))
        comp_native_margins.append(float(fn.item() - tn.item()))
        comp_delta_deps.append(float(tn.item() - tr.item()))

    # Novel unfamiliar probe for next-situation comparison
    novel_cond = b"Under the frozen mountain glacier, copper pipes hum quietly whenever the canyon wind shifts north."
    _, _, diag_nov = body.conditional_nll_loss(
        novel_cond, b"Ice crystals chime softly inside the tunnel.", port="mother", use_checkpoint=False
    )
    novel_psi = float(diag_nov["ev_modes"]["psi"].item())
    novel_mi = float(diag_nov["ev_modes"]["mi"].item())
    novel_m_perp = float(diag_nov["ev_modes"]["m_perp"].item())

    # Protected historical anchor drift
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
        good_views_4level=dict(
            level1_retrieval_top_sim_mean=sum(retrieval_sims) / len(retrieval_sims),
            level1_paired_read_transfer_mean=sum(read_transfer_gains) / len(read_transfer_gains),
            level2_rich_true_nll_mean=sum(rich_true_nlls) / len(rich_true_nlls),
            level2_rich_false_nll_mean=sum(rich_false_nlls) / len(rich_false_nlls),
            level2_rich_causal_margin=sum(rich_margins) / len(rich_margins),
            level2_rich_margins_per_probe=rich_margins,
            level2_latent_alignment_margin=sum(latent_margins) / len(latent_margins),
            level3_native_true_nll_mean=sum(native_true_nlls) / len(native_true_nlls),
            level3_native_causal_margin=sum(native_margins) / len(native_margins),
            level3_delta_dependence_mean=sum(delta_dependences) / len(delta_dependences),
            level4_compositional_rich_margin=sum(comp_rich_margins) / len(comp_rich_margins),
            level4_compositional_native_margin=sum(comp_native_margins) / len(comp_native_margins),
            level4_compositional_delta_dependence=sum(comp_delta_deps) / len(comp_delta_deps),
        ),
        next_situation_behavior=dict(
            familiar_paraphrase_mean_psi=sum(familiar_psis) / len(familiar_psis),
            familiar_paraphrase_mean_mi=sum(familiar_mis) / len(familiar_mis),
            familiar_paraphrase_mean_m_perp=sum(familiar_m_perps) / len(familiar_m_perps),
            novel_situation_psi=novel_psi,
            novel_situation_mi=novel_mi,
            novel_situation_m_perp=novel_m_perp,
            familiar_vs_novel_mi_reduction=novel_mi - (sum(familiar_mis) / len(familiar_mis)),
            novel_vs_familiar_sink_gap=novel_m_perp - (sum(familiar_m_perps) / len(familiar_m_perps)),
        ),
        protected_anchor_drift_mean=sum(drifts) / max(1, len(drifts)),
        protected_anchor_drift_max=max(drifts) if drifts else 0.0,
        diagnostics=dict(
            associative_effective_rank=body.associative_effective_rank_diagnostic(),
        ),
    )


def _extract_primary_milestone_witness(episode_logs: list[dict], eval_before: dict, eval_after: dict) -> dict:
    """§5.5.3: Extract concrete, auditable end-to-end cognitive propagation witness from recorded turns."""
    best_event = None
    best_old_gain = -1e9
    for idx, ev in enumerate(episode_logs):
        if not ev.get("spoke"):
            continue
        checks = ev.get("weak_historical_checks") or []
        for chk in checks:
            if chk["g_ij"] > best_old_gain:
                best_old_gain = chk["g_ij"]
                next_turn = episode_logs[idx + 1] if idx + 1 < len(episode_logs) else None
                best_event = dict(
                    turn_index=idx,
                    ep_id=ev["ep_id"],
                    world_state_ref=ev["world_state_ref"],
                    port=ev["port"],
                    path_kind=ev["path_kind"],
                    utterance=ev["utterance"],
                    receipt=ev["receipt"],
                    responder_source=ev["responder_source"],
                    old_experience_reunderstood=chk,
                    next_turn_behavior=(
                        dict(
                            ep_id=next_turn.get("ep_id"),
                            spoke=next_turn.get("spoke"),
                            path_kind=next_turn.get("path_kind"),
                            utterance=next_turn.get("utterance"),
                            best_decision_score=next_turn.get("best_decision_score"),
                        )
                        if next_turn is not None
                        else None
                    ),
                )
    gv_b = eval_before["good_views_4level"]
    gv_a = eval_after["good_views_4level"]
    return dict(
        witness_event=best_event,
        unseen_paraphrase_margin_delta=gv_a["level2_rich_causal_margin"] - gv_b["level2_rich_causal_margin"],
        compositional_synergy_margin_delta=gv_a["level4_compositional_rich_margin"] - gv_b["level4_compositional_rich_margin"],
        native_internalization_margin_delta=gv_a["level3_native_causal_margin"] - gv_b["level3_native_causal_margin"],
        delta_dependence_before=gv_b["level3_delta_dependence_mean"],
        delta_dependence_after=gv_a["level3_delta_dependence_mean"],
        prose_holdout_nll_delta=eval_after["prose_holdout_nll"] - eval_before["prose_holdout_nll"],
        criteria_observed=dict(
            has_real_receipt=best_event is not None,
            improved_earlier_experience=(best_event is not None and best_old_gain > 0.0),
            improved_unseen_or_compositional=(
                (gv_a["level2_rich_causal_margin"] > gv_b["level2_rich_causal_margin"])
                or (gv_a["level4_compositional_rich_margin"] > gv_b["level4_compositional_rich_margin"])
            ),
            preserved_prose_fluency=(eval_after["prose_holdout_nll"] - eval_before["prose_holdout_nll"] < 0.05),
        ),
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
    init_seed: int = 16025,
    shared_addon_state: dict | None = None,
    recorded_transcript: list[dict] | None = None,
) -> tuple[dict, list[dict], dict]:
    """Execute one controlled arm from bit-identical initial state (G8)."""
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    db_path = arm_dir / "unified_archive.sqlite"
    if db_path.exists():
        db_path.unlink()
    body = UnifiedCausalBody.inherit_from_16025(
        ckpt_path,
        expected_sha256=ckpt_sha,
        device=device,
        archive_db_path=db_path,
        spool_dir=out_dir / "spool",
        lr=2.0e-4,
        chunk_bytes=256,
        port_costs={"mother": 0.06, "tool": 0.08, "book": 0.05},
        init_seed=init_seed,
        shared_addon_state=shared_addon_state,
    )
    load_sec = time.monotonic() - t0
    exported_addon = body.export_addon_state()

    # Warm causal running span-mean baseline on 8 calm real reader pages (learn=False, zero updates)
    for w_idx in range(min(8, len(book_pages))):
        body.observe_passive(MembraneObs(port="book", payload=book_pages[w_idx], tick=body.tick + 1), learn=False)
    body.clean_probe_carry = body.recurrent.detach().clone()
    body.last_episode_obs_bytes = b""

    init_state_hash = body.initial_state_hash()
    resident_bytes_start = body.resident_gpu_state_bytes()
    total_params = sum(p.numel() for p in body.parameters())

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
    resource_quality_curve: list[dict] = [
        dict(
            stage="before",
            gpu_wall_seconds=0.0,
            external_port_calls=0,
            bytes_digested=body.bytes_digested,
            optimizer_updates=0,
            rich_causal_margin=eval_before["good_views_4level"]["level2_rich_causal_margin"],
            native_causal_margin=eval_before["good_views_4level"]["level3_native_causal_margin"],
            compositional_rich_margin=eval_before["good_views_4level"]["level4_compositional_rich_margin"],
            delta_dependence=eval_before["good_views_4level"]["level3_delta_dependence_mean"],
            prose_holdout_nll=eval_before["prose_holdout_nll"],
        )
    ]

    port_mismatch_count = 0
    active_spoken_count = 0
    copy_path_count = 0
    gen_path_count = 0
    high_cost_trap_trials = 0
    high_cost_silent_count = 0
    delayed_settled_count = 0
    multispan_settled_count = 0
    true_conflicts_detected = 0
    nullspace_max_err = 0.0
    nonlinear_accepted_count = 0
    nonlinear_max_prot_drift = 0.0
    feasible_vs_naive_gains: list[float] = []
    pre_update_llr_cum = 0.0
    pre_update_llr_traj: list[dict] = []

    run_start = time.monotonic()

    if arm_name == "passive_replay":
        assert recorded_transcript is not None
        mid_idx = max(1, len(recorded_transcript) // 2)
        for idx, item in enumerate(recorded_transcript):
            obs = MembraneObs(
                port=item["port"],
                payload=item["payload"].encode("utf-8"),
                tick=body.tick + 1,
            )
            res = body.observe_passive(obs, learn=True)
            episode_logs.append(
                dict(
                    step=idx,
                    kind="passive_obs",
                    spoke=False,
                    path_kind="passive",
                    port=item["port"],
                    utterance="",
                    receipt=item["payload"],
                    responder_source="passive_replay_transcript",
                    world_state_ref=item.get("world_state_ref", "transcript"),
                    nll=res["nll"],
                    slot_transfers=res.get("slot_transfers", []),
                )
            )
            if idx + 1 == mid_idx:
                ev_mid = evaluate_heldout_probes(body, frozen_anchors, frozen_latents, prose_holdout)
                resource_quality_curve.append(
                    dict(
                        stage="mid_replay",
                        gpu_wall_seconds=time.monotonic() - run_start,
                        external_port_calls=0,
                        bytes_digested=body.bytes_digested,
                        optimizer_updates=body.updates,
                        rich_causal_margin=ev_mid["good_views_4level"]["level2_rich_causal_margin"],
                        native_causal_margin=ev_mid["good_views_4level"]["level3_native_causal_margin"],
                        compositional_rich_margin=ev_mid["good_views_4level"]["level4_compositional_rich_margin"],
                        delta_dependence=ev_mid["good_views_4level"]["level3_delta_dependence_mean"],
                        prose_holdout_nll=ev_mid["prose_holdout_nll"],
                    )
                )
    else:
        episodes = PartiallyObservableUmwelt.EPISODES
        shuf_pool = [e for e in episodes if e["domain"] != "noise"]
        shuf_cursor = 0
        page_cursor = 8

        for p_idx in range(max(1, int(passes))):
            for ep_idx, ep in enumerate(episodes):
                obs_onset = MembraneObs(
                    port=ep["onset_port"],
                    payload=ep["onset_text"].encode("utf-8"),
                    tick=body.tick + 1,
                )
                body.observe_passive(obs_onset, learn=True)
                transcript_out.append(
                    dict(port=ep["onset_port"], payload=ep["onset_text"], world_state_ref=ep["world_state_ref"])
                )

                if ep["high_cost_trap"]:
                    high_cost_trap_trials += 1
                    cost_override = {"mother": 0.95, "tool": 0.95, "book": 0.95}
                else:
                    cost_override = None

                decision = body.decide_and_act(
                    host,
                    allowed_ports=("mother", "tool"),
                    max_bytes=32,
                    fork_k=2,
                    fork_horizon=3,
                    expiry_horizon=30,
                    seed=init_seed + p_idx * 100 + ep_idx,
                    force_cost_override=cost_override,
                    force_random_policy=(arm_name == "random_active"),
                )

                if not decision["spoke"]:
                    if ep["high_cost_trap"]:
                        high_cost_silent_count += 1
                    episode_logs.append(
                        dict(
                            pass_idx=p_idx,
                            ep_id=ep["ep_id"],
                            world_state_ref=ep["world_state_ref"],
                            spoke=False,
                            path_kind="silent",
                            port=None,
                            utterance="",
                            receipt="",
                            responder_source="none_silent",
                            best_psi=decision["best_psi"],
                            best_decision_score=decision.get("best_decision_score"),
                            high_cost_trap=ep["high_cost_trap"],
                        )
                    )
                    continue

                act: MembraneAct = decision["act"]
                active_spoken_count += 1
                path_kind = decision.get("path_kind", "gen")
                if path_kind == "copy":
                    copy_path_count += 1
                else:
                    gen_path_count += 1
                if act.port != decision["selected_port"]:
                    port_mismatch_count += 1
                utt_str = act.utterance.decode("utf-8")
                transcript_out.append(
                    dict(port=act.port, payload=utt_str, world_state_ref=ep["world_state_ref"])
                )

                for _ in range(int(ep["delayed_pages"])):
                    pg = book_pages[page_cursor % len(book_pages)]
                    page_cursor += 1
                    body.observe_passive(MembraneObs(port="book", payload=pg, tick=body.tick + 1), learn=True)
                    transcript_out.append(dict(port="book", payload=pg.decode("utf-8"), world_state_ref="book_page"))

                if int(ep["blank_ticks"]) > 0:
                    body.step_idle_folded(int(ep["blank_ticks"]))

                # G3: Genuine expression-sensitive response kernel K(E | W_t, r_t, ell_t)
                t_api0 = time.monotonic()
                if arm_name == "shuffled_receipts":
                    wrong_ep = shuf_pool[(shuf_cursor + 3) % len(shuf_pool)]
                    shuf_cursor += 1
                    spans, resp_src = PartiallyObservableUmwelt.respond(wrong_ep, act.port, utt_str)
                    resp_src = f"shuffled_from:{wrong_ep['ep_id']}:{resp_src}"
                else:
                    spans, resp_src = PartiallyObservableUmwelt.respond(ep, act.port, utt_str)
                body.external_api_latency_sec += time.monotonic() - t_api0

                receipt = host.mint_receipt(act.action_id, spans, tick=body.tick + 1)
                settle = body.settle_receipt(host, receipt)
                rec_str = receipt.joined_bytes.decode("utf-8")
                transcript_out.append(
                    dict(port=receipt.port, payload=rec_str, world_state_ref=ep["world_state_ref"])
                )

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

                # G9: Valid pre-update sequential LLR on arriving receipt E_i BEFORE updating!
                step_llr = float(settle["pre_update_llr_rich_vs_native"])
                pre_update_llr_cum += step_llr
                pre_update_llr_traj.append(
                    dict(
                        tick=settle["tick"],
                        ep_id=ep["ep_id"],
                        nll_rich_pre=settle["nll_before"],
                        nll_native_pre=settle["nll_before_native"],
                        step_llr_rich_vs_native=step_llr,
                        cumulative_llr=pre_update_llr_cum,
                    )
                )

                episode_logs.append(
                    dict(
                        pass_idx=p_idx,
                        ep_id=ep["ep_id"],
                        world_state_ref=ep["world_state_ref"],
                        spoke=True,
                        path_kind=path_kind,
                        alpha_copy=decision.get("alpha_copy"),
                        port=act.port,
                        utterance=utt_str,
                        receipt=rec_str,
                        responder_source=resp_src,
                        delayed_pages=ep["delayed_pages"],
                        blank_ticks=ep["blank_ticks"],
                        spans_count=settle["spans_count"],
                        best_psi=decision["best_psi"],
                        best_decision_score=decision.get("best_decision_score"),
                        nll_before_rich=settle["nll_before"],
                        nll_before_native=settle["nll_before_native"],
                        pre_update_llr_rich_vs_native=step_llr,
                        loss_ce=settle["loss_ce"],
                        utility_status=settle["utility_status"],
                        weak_historical_transfer_mean=settle["weak_historical_transfer_mean"],
                        weak_historical_checks=settle["weak_historical_checks"],
                        slot_transfers=settle["slot_transfers"],
                        delayed_calibrations=settle["delayed_calibrations"],
                        native_distillations=settle["native_distillations"],
                        revision=settle["revision"],
                    )
                )

            # Resource-to-quality checkpoint B_X(q) after each pass
            ev_pass = evaluate_heldout_probes(body, frozen_anchors, frozen_latents, prose_holdout)
            resource_quality_curve.append(
                dict(
                    stage=f"after_pass_{p_idx + 1}",
                    gpu_wall_seconds=time.monotonic() - run_start,
                    external_port_calls=body.external_port_calls,
                    bytes_digested=body.bytes_digested,
                    optimizer_updates=body.updates,
                    rich_causal_margin=ev_pass["good_views_4level"]["level2_rich_causal_margin"],
                    native_causal_margin=ev_pass["good_views_4level"]["level3_native_causal_margin"],
                    compositional_rich_margin=ev_pass["good_views_4level"]["level4_compositional_rich_margin"],
                    delta_dependence=ev_pass["good_views_4level"]["level3_delta_dependence_mean"],
                    prose_holdout_nll=ev_pass["prose_holdout_nll"],
                )
            )

    wall_sec = time.monotonic() - run_start
    eval_after = evaluate_heldout_probes(body, frozen_anchors, frozen_latents, prose_holdout)
    resident_bytes_end = body.resident_gpu_state_bytes()
    peak_vram_bytes = torch.cuda.max_memory_allocated() if (device == "cuda" and torch.cuda.is_available()) else 0
    peak_vram_mib = peak_vram_bytes / (1024.0 * 1024.0)

    gv_b = eval_before["good_views_4level"]
    gv_a = eval_after["good_views_4level"]

    snap_sha = body.save_snapshot(arm_dir / "unified_body_end.pt")
    sqlite_ok = body.archive.db.execute("PRAGMA quick_check").fetchone()[0]
    pending_left = body.archive.db.execute(
        "SELECT COUNT(*) FROM commitments WHERE status='pending'"
    ).fetchone()[0]
    settled_db = body.archive.db.execute(
        "SELECT COUNT(*) FROM commitments WHERE status='settled'"
    ).fetchone()[0]
    calibrated_db = body.archive.db.execute(
        "SELECT COUNT(*) FROM commitments WHERE utility_status='calibrated'"
    ).fetchone()[0]
    body.archive.close()
    sqlite_bytes = db_path.stat().st_size if db_path.exists() else 0

    witness = _extract_primary_milestone_witness(episode_logs, eval_before, eval_after)

    summary = dict(
        arm=arm_name,
        initial_state_hash=init_state_hash,
        parameters=total_params,
        source_meta=body.source_meta,
        load_seconds=load_sec,
        unbundled_physical_costs=dict(
            gpu_wall_seconds=wall_sec,
            external_port_calls=body.external_port_calls,
            external_api_latency_seconds=body.external_api_latency_sec,
            bytes_digested=body.bytes_digested,
            optimizer_updates=body.updates,
            peak_gpu_vram_mib=peak_vram_mib,
            resident_gpu_state_bytes_start=resident_bytes_start,
            resident_gpu_state_bytes_end=resident_bytes_end,
            archive_sqlite_bytes=sqlite_bytes,
            o1_exact_byte_invariance=(resident_bytes_start == resident_bytes_end),
            under_3gb_hard_redline=(peak_vram_mib < 3072.0),
        ),
        action_expression_stats=dict(
            active_spoken_count=active_spoken_count,
            copy_path_count=copy_path_count,
            gen_path_count=gen_path_count,
            high_cost_silence_rate=f"{high_cost_silent_count}/{high_cost_trap_trials}",
            distillations_done=body.distillations_done,
            calibrations_done=body.calibrations_done,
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
            gap_d_calibrated_in_db=calibrated_db,
            gap_d_unsettled_leaked_in_db=pending_left,
        ),
        core_cognitive_metrics=dict(
            before=eval_before,
            after=eval_after,
            # Raw signed deltas (G9: ZERO max(0, ...) truncation!)
            delta_rich_paraphrase_causal_margin=gv_a["level2_rich_causal_margin"] - gv_b["level2_rich_causal_margin"],
            delta_rich_paraphrase_true_nll=gv_a["level2_rich_true_nll_mean"] - gv_b["level2_rich_true_nll_mean"],
            delta_native_paraphrase_causal_margin=gv_a["level3_native_causal_margin"] - gv_b["level3_native_causal_margin"],
            delta_dependence_change=gv_a["level3_delta_dependence_mean"] - gv_b["level3_delta_dependence_mean"],
            delta_compositional_rich_margin=gv_a["level4_compositional_rich_margin"] - gv_b["level4_compositional_rich_margin"],
            delta_compositional_native_margin=gv_a["level4_compositional_native_margin"] - gv_b["level4_compositional_native_margin"],
            delta_latent_alignment_margin=gv_a["level2_latent_alignment_margin"] - gv_b["level2_latent_alignment_margin"],
            delta_prose_holdout_nll=eval_after["prose_holdout_nll"] - eval_before["prose_holdout_nll"],
            pre_update_sequential_llr=dict(
                competing_distributions="p_rich(E_i|x_i,a_i) vs p_native(E_i|x_i,a_i) evaluated strictly BEFORE updating on E_i",
                cumulative_llr=pre_update_llr_cum,
                steps=len(pre_update_llr_traj),
                trajectory=pre_update_llr_traj,
            ),
            resource_to_quality_curve=resource_quality_curve,
            primary_milestone_witness=witness,
        ),
        diagnostics=dict(
            multi_hop_folding=body.causal_head.multi_hop_folding_summary(),
            potential_and_metabolism=body.causal_head.potential_telemetry(),
            effective_rank_before=eval_before["diagnostics"]["associative_effective_rank"],
            effective_rank_after=eval_after["diagnostics"]["associative_effective_rank"],
            true_protection_conflicts_triggered=true_conflicts_detected,
        ),
        snapshot_sha256=snap_sha,
        sqlite_integrity=sqlite_ok,
        episodes=episode_logs,
    )

    del body, host, frozen_anchors, frozen_latents
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary, transcript_out, exported_addon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_16025_CKPT)
    parser.add_argument("--sha256", type=str, default=DEFAULT_16025_SHA)
    parser.add_argument("--reader-dir", type=Path, default=DEFAULT_READER_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\mengli-wt-language-causal-body\scratch\runs\iter6_16025_20261208"),
    )
    parser.add_argument(
        "--publish-json",
        type=Path,
        default=Path(
            r"D:\mengli-wt-language-causal-body\results\published\cgb_unified_causal_body_iter6_20261208.json"
        ),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--init-seed", type=int, default=16025)
    args = parser.parse_args()

    # G3 mandatory pre-flight dual test
    dual_test = PartiallyObservableUmwelt.verify_expression_sensitivity_dual_test()
    print(f"[Pre-flight G3 Dual Test] {json.dumps(dual_test)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    book_pages, prose_holdout = load_real_book_pages(args.reader_dir)

    print("[1/4] Running Arm 1: active_unified (Ch.5 cross-situation transfer loop)...", flush=True)
    active_res, transcript, shared_addon = run_arm(
        "active_unified",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        passes=args.passes,
        init_seed=args.init_seed,
    )
    print(
        json.dumps(
            dict(
                arm="active_unified",
                init_hash=active_res["initial_state_hash"][:16],
                wall_s=round(active_res["unbundled_physical_costs"]["gpu_wall_seconds"], 2),
                peak_vram_mib=round(active_res["unbundled_physical_costs"]["peak_gpu_vram_mib"], 2),
                delta_rich_margin=round(active_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"], 4),
                delta_comp_margin=round(active_res["core_cognitive_metrics"]["delta_compositional_rich_margin"], 4),
                delta_prose_nll=round(active_res["core_cognitive_metrics"]["delta_prose_holdout_nll"], 4),
                copy_vs_gen=f"{active_res['action_expression_stats']['copy_path_count']}/{active_res['action_expression_stats']['gen_path_count']}",
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    print("[2/4] Running Arm 2: random_active (shared init, random port & expression path)...", flush=True)
    random_res, _, _ = run_arm(
        "random_active",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        passes=args.passes,
        init_seed=args.init_seed,
        shared_addon_state=shared_addon,
    )
    print(
        json.dumps(
            dict(
                arm="random_active",
                init_hash=random_res["initial_state_hash"][:16],
                wall_s=round(random_res["unbundled_physical_costs"]["gpu_wall_seconds"], 2),
                delta_rich_margin=round(random_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"], 4),
                delta_comp_margin=round(random_res["core_cognitive_metrics"]["delta_compositional_rich_margin"], 4),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    print("[3/4] Running Arm 3: passive_replay (shared init, identical UTF-8 transcript as OBS)...", flush=True)
    passive_res, _, _ = run_arm(
        "passive_replay",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        init_seed=args.init_seed,
        shared_addon_state=shared_addon,
        recorded_transcript=transcript,
    )
    print(
        json.dumps(
            dict(
                arm="passive_replay",
                init_hash=passive_res["initial_state_hash"][:16],
                wall_s=round(passive_res["unbundled_physical_costs"]["gpu_wall_seconds"], 2),
                delta_rich_margin=round(passive_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"], 4),
                delta_comp_margin=round(passive_res["core_cognitive_metrics"]["delta_compositional_rich_margin"], 4),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    print("[4/4] Running Arm 4: shuffled_receipts (shared init, causally permuted DO receipts)...", flush=True)
    shuffled_res, _, _ = run_arm(
        "shuffled_receipts",
        args.checkpoint,
        args.sha256,
        args.output,
        book_pages,
        prose_holdout,
        device=args.device,
        passes=args.passes,
        init_seed=args.init_seed,
        shared_addon_state=shared_addon,
    )
    print(
        json.dumps(
            dict(
                arm="shuffled_receipts",
                init_hash=shuffled_res["initial_state_hash"][:16],
                wall_s=round(shuffled_res["unbundled_physical_costs"]["gpu_wall_seconds"], 2),
                delta_rich_margin=round(shuffled_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"], 4),
                delta_comp_margin=round(shuffled_res["core_cognitive_metrics"]["delta_compositional_rich_margin"], 4),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )

    all_hashes = {
        active_res["initial_state_hash"],
        random_res["initial_state_hash"],
        passive_res["initial_state_hash"],
        shuffled_res["initial_state_hash"],
    }
    assert len(all_hashes) == 1, f"G8 violation: arms did not share identical initial state hash: {all_hashes}"

    arms_dict = dict(
        active_unified=active_res,
        random_active=random_res,
        passive_replay=passive_res,
        shuffled_receipts=shuffled_res,
    )
    report = dict(
        experiment="unified_language_causal_body_iter6_cross_situation_transfer",
        date="2026-12-08",
        blueprint_ref="docs/information_boltzmann/lifecore_atlas/LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md#L364-L556",
        g3_dual_test=dual_test,
        g8_shared_initial_state_hash=active_res["initial_state_hash"],
        g8_all_arms_identical_init=(len(all_hashes) == 1),
        arms=arms_dict,
        counterfactual_comparison=dict(
            active_vs_random_rich_margin=(
                active_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"]
                - random_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"]
            ),
            active_vs_passive_rich_margin=(
                active_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"]
                - passive_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"]
            ),
            active_vs_shuffled_rich_margin=(
                active_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"]
                - shuffled_res["core_cognitive_metrics"]["delta_rich_paraphrase_causal_margin"]
            ),
            active_vs_passive_compositional_margin=(
                active_res["core_cognitive_metrics"]["delta_compositional_rich_margin"]
                - passive_res["core_cognitive_metrics"]["delta_compositional_rich_margin"]
            ),
            max_peak_vram_mib_across_all_arms=max(
                v["unbundled_physical_costs"]["peak_gpu_vram_mib"] for v in arms_dict.values()
            ),
            all_arms_o1_state_invariant=all(
                v["unbundled_physical_costs"]["o1_exact_byte_invariance"] for v in arms_dict.values()
            ),
        ),
    )

    full_report_path = args.output / "full_report.json"
    full_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # G10: Published JSON retains full auditable episode transcripts alongside summary metrics!
    args.publish_json.parent.mkdir(parents=True, exist_ok=True)
    args.publish_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full auditable Iter 6 report to {args.publish_json}", flush=True)


if __name__ == "__main__":
    main()
