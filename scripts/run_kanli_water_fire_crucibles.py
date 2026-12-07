"""Runner for both Kan-Li Water+Fire crucibles (16351 archive/logs + zero-prior 320-tick Umwelt)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mengli_kanli.crucible_16351 import run_16351_crucible
from mengli_kanli.umwelt_arena import run_320_tick_zero_prior_umwelt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--checkpoint-gz", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=320)
    args = parser.parse_args()

    res_16351 = run_16351_crucible(
        archive_path=args.archive,
        checkpoint_gz_path=args.checkpoint_gz,
        metrics_path=args.metrics,
        scratch_dir=ROOT / "scratch",
    )
    res_umwelt = run_320_tick_zero_prior_umwelt(total_ticks=args.ticks)
    # Negative control: book asserts the base law inside the exception region (contradicts mother).
    res_conflict = run_320_tick_zero_prior_umwelt(total_ticks=args.ticks, book_mislabels_exceptions=True)

    report = {
        "foundation": "KanLi_Water_Fire_Cycle1",
        "crucible_1_16351": res_16351,
        "crucible_2_umwelt_320": res_umwelt,
        "crucible_2_conflicting_source_control": {
            k: res_conflict[k]
            for k in (
                "book_mislabels_exceptions",
                "contradiction_splits_triggered",
                "heldout_mse_trajectory",
                "ocean_active_world_heads",
                "ocean_total_versions",
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
