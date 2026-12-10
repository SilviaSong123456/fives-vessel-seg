#!/usr/bin/env bash
# nnU-Net v2, default 2D configuration: convert -> plan & preprocess -> fixed split -> train -> predict -> export.
# Env: nnUNet_raw / nnUNet_preprocessed / nnUNet_results (defaults under outputs/), NNUNET_EPOCHS (default 50), FOLDS ("0" or "0 1 2 3 4")
set -euo pipefail
cd "$(dirname "$0")/.."
export nnUNet_raw="${nnUNet_raw:-$PWD/outputs/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$PWD/outputs/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$PWD/outputs/nnUNet_results}"
export nnUNet_compile="${nnUNet_compile:-f}"          # torch.compile off: avoids long compile / T4 issues
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-$(nproc)}"
NNUNET_EPOCHS="${NNUNET_EPOCHS:-50}"
export NNUNET_TRAINER="nnUNetTrainer_FIVES_${NNUNET_EPOCHS}ep"
TRAINER="$NNUNET_TRAINER"
FOLDS="${FOLDS:-0}"
DID=501; CONF=2d
KFOLD_ARGS=""; [ "$FOLDS" != "0" ] && KFOLD_ARGS="--set kfold=5"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

if [ ! -f "$nnUNet_raw/Dataset501_FIVES/dataset.json" ]; then
  python -m src.nnunet_tools convert
fi
if [ ! -f "$nnUNet_preprocessed/Dataset501_FIVES/nnUNetPlans.json" ] || [ ! -d "$nnUNet_preprocessed/Dataset501_FIVES/nnUNetPlans_2d" ]; then
  nnUNetv2_plan_and_preprocess -d $DID -c $CONF --verify_dataset_integrity -np 2
fi
python -m src.nnunet_tools install-trainer --epochs "$NNUNET_EPOCHS" --save-every 10
python -m src.nnunet_tools splits $KFOLD_ARGS
python -m src.nnunet_tools dump-plans

RUN_DIR="$nnUNet_results/Dataset501_FIVES/${TRAINER}__nnUNetPlans__${CONF}"
for F in $FOLDS; do
  if [ -f "$RUN_DIR/fold_$F/checkpoint_final.pth" ]; then
    echo "fold $F already trained"
  elif [ -f "$RUN_DIR/fold_$F/checkpoint_latest.pth" ]; then
    nnUNetv2_train $DID $CONF $F -tr "$TRAINER" --c
  else
    nnUNetv2_train $DID $CONF $F -tr "$TRAINER"
  fi
done
python -m src.nnunet_tools train-meta
mkdir -p results/figures
[ -f "$RUN_DIR/fold_0/progress.png" ] && cp "$RUN_DIR/fold_0/progress.png" results/figures/curve_nnunet_fold0.png

PRED_DIR="${NNUNET_PRED_DIR:-/tmp/nnunet_pred_test}"   # large raw softmax files: keep off Google Drive
nnUNetv2_predict -i "$nnUNet_raw/Dataset501_FIVES/imagesTs" -o "$PRED_DIR" -d $DID -c $CONF \
  -tr "$TRAINER" -f $FOLDS -chk "${NNUNET_CHK:-checkpoint_final.pth}" --save_probabilities
python -m src.nnunet_tools export-preds --pred-dir "$PRED_DIR"
