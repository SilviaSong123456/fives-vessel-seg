#!/usr/bin/env bash
# Train + predict the MONAI U-Net. Resumes from last.pt if interrupted.
#   bash scripts/03_train_unet.sh configs/unet_baseline.yaml [--set train.epochs=2 exp_name=smoke]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/unet_baseline.yaml}"; shift || true
python -m src.train --config "$CONFIG" "$@"
python -m src.predict --config "$CONFIG" --split test "$@"
