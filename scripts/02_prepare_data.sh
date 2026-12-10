#!/usr/bin/env bash
# Build / reuse data/splits/fives_split.csv and cache resized images (image_size in configs/data.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.data.prepare --config configs/data.yaml "$@"
