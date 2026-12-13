#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c dependencies.sha256
for v in v2134_generated_credit v2133_use_continuation v2132_paid_continuation v2131_causal_continuation; do (cd ../$v; sha256sum -c dependencies.sha256); done
python test_discover.py
(cd ../v2134_generated_credit; python test_growth.py)
