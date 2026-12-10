#!/usr/bin/env bash
# Error-analysis figures + statistics for every evaluated method, then refresh README blocks.
set -euo pipefail
cd "$(dirname "$0")/.."
for f in results/metrics/*_per_case.csv; do
  m=$(basename "$f" _per_case.csv)
  python -m src.viz.error_analysis --method "$m" --workers "${EVAL_WORKERS:-2}"
done
python -m src.report
