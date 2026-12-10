#!/usr/bin/env bash
# Evaluate every method that has predictions, then build tables + Wilcoxon tests.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUTPUT_DIR:-outputs}"
METHODS=()
for m in unet_baseline nnunet unet_cldice unet_green_clahe; do
  if [ -d "$OUT/preds/$m" ]; then
    python -m src.eval.evaluate --method "$m" --workers "${EVAL_WORKERS:-2}"
    METHODS+=("$m")
  fi
done
python -m src.eval.compare --methods "${METHODS[@]}" \
  --pairs unet_baseline:nnunet unet_baseline:unet_cldice unet_baseline:unet_green_clahe
