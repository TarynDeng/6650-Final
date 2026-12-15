#!/usr/bin/env bash
# Every stage of the extension, in order (resumable: finished jobs are skipped).
# Usage: bash experiments/run_all_extension.sh [results_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
R=${1:-results_ext}
run() { echo "== $(date '+%F %T') $*"; "$PY" experiments/run_extension.py --results-dir "$R" "$@"; }
run --exp pre --stage train
run --exp pre --stage baselines
run --exp pre --stage ensembles
run --exp pre --stage fixed
run --exp exp1 --stage train
run --exp exp1 --stage baselines
run --exp exp1 --stage fixed
for b in per_model total; do
  run --exp exp2 --budget "$b" --stage train
  run --exp exp2 --budget "$b" --stage fixed
done
run --exp exp1 --stage fees  # robustness: trained models re-evaluated at other fees
for b in per_model total; do
  run --exp exp2 --budget "$b" --stage fees
done
run --stage report
echo "== $(date '+%F %T') done"
