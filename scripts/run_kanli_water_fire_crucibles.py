"""Runner for MengLi Kan-Li New World Organism (and optional read-only 16351 forensic autopsy)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mengli_kanli.umwelt_arena import run_320_tick_zero_prior_umwelt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--checkpoint-gz", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--ticks", type=int, default=320)
    args = parser.parse_args()

    res_umwelt = run_320_tick_zero_prior_umwelt(total_ticks=args.ticks)
    # Negative control: book asserts the base law inside the exception region (contradicts mother).
    res_conflict = run_320_tick_zero_prior_umwelt(total_ticks=args.ticks, book_mislabels_exceptions=True)

    report: dict[str, object] = {
        "foundation": "KanLi_Water_Fire_Cycle1",
        "pure_new_world_standalone": True,
        "umwelt_320_clean": res_umwelt,
        "umwelt_320_conflicting_source_control": {
            k: res_conflict[k]
            for k in (
                "book_mislabels_exceptions",
                "shielded_observational_conflicts",
                "contradiction_splits_triggered",
                "heldout_mse_trajectory",
                "role_order_and_negation",
                "cross_tick_temporal_state",
                "dark_water_crystallization",
                "self_learned_routing",
                "ocean_active_world_heads",
                "ocean_total_versions",
            )
        },
    }

    if args.archive is not None and args.checkpoint_gz is not None and args.metrics is not None:
        from scripts.postmortem_16351_autopsy import run_16351_crucible

        res_16351 = run_16351_crucible(
            archive_path=args.archive,
            checkpoint_gz_path=args.checkpoint_gz,
            metrics_path=args.metrics,
            scratch_dir=ROOT / "scratch",
        )
        report["historical_postmortem_16351"] = res_16351

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
