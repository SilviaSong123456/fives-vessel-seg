#!/usr/bin/env bash
# Full pipeline. Each step is idempotent / resumable, so re-running after a disconnect continues where it stopped.
#   ABLATION=1 also trains the clDice ablation.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/01_download_data.sh
bash scripts/02_prepare_data.sh
bash scripts/03_train_unet.sh configs/unet_baseline.yaml
bash scripts/04_nnunet.sh
[ "${ABLATION:-0}" = "1" ] && bash scripts/03_train_unet.sh configs/unet_cldice.yaml
bash scripts/05_evaluate.sh
bash scripts/06_figures.sh
mkdir -p results/env && pip freeze > results/env/pip_freeze.txt
python -c "from src.utils import env_info, save_json; save_json(env_info(), 'results/env/env_info.json')"
