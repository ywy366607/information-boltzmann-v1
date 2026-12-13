#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c dependencies.sha256
for v in v2133_use_continuation v2132_paid_continuation v2131_causal_continuation; do (cd ../$v; sha256sum -c dependencies.sha256); done
python test_growth.py
python compare.py
(cd ../v2133_use_continuation; python test_use.py)
(cd ../v2132_paid_continuation; python test_paid.py)
(cd ../v2131_causal_continuation; python -m unittest test_causal.Test.test_forward_backward_composition test_causal.Test.test_late_refinement_and_immutable_history test_causal.Test.test_multiple_holes_do_not_merge test_causal.Test.test_reserved_commit_without_new_budget test_causal.Test.test_merged_tail_keeps_future test_causal.Test.test_bounded_tail_and_empty_resolution)
