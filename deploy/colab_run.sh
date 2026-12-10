#!/usr/bin/env bash
# One-shot deployment run on Colab (GPU runtime). Everything is written to local disk first; the caller copies
# the results to Google Drive and waits for the sync. Safe to re-run: finished steps are skipped.
set -euo pipefail
DRIVE=/content/drive/MyDrive
OLD=$DRIVE/fives-vessel-seg                 # holds outputs/nnUNet_results (trained nnU-Net) from the training run
cd "$(dirname "$0")/.."
export ARCHIVE_DIR=$DRIVE/fives_data FIVES_RAW=/content/data/raw FIVES_CACHE=/content/data/processed OUTPUT_DIR=/content/out
export nnUNet_raw=/content/nnunet/raw nnUNet_preprocessed=/content/nnunet/preprocessed nnUNet_results=$OLD/outputs/nnUNet_results
export nnUNet_compile=f
TR=nnUNetTrainer_FIVES_50ep
CHK=${NNUNET_CHK:-checkpoint_best.pth}
MODEL_DIR=$nnUNet_results/Dataset501_FIVES/${TR}__nnUNetPlans__2d
ls "$MODEL_DIR/fold_0/$CHK" >/dev/null

echo "=== 1/8 install"
pip install -q -r requirements.txt onnx onnxscript gradio fastapi uvicorn python-multipart
pip uninstall -y -q onnxruntime 2>/dev/null || true
pip install -q "onnxruntime-gpu[cuda,cudnn]" || pip install -q onnxruntime-gpu

echo "=== 2/8 data"
bash scripts/01_download_data.sh
bash scripts/02_prepare_data.sh --workers 4
[ -f $nnUNet_raw/Dataset501_FIVES/dataset.json ] || python -m src.nnunet_tools convert
python -m src.nnunet_tools install-trainer --epochs 50 --save-every 10

echo "=== 3/8 official nnU-Net predictions (PyTorch), with and without mirror TTA"
TS=$nnUNet_raw/Dataset501_FIVES/imagesTs
[ "$(ls /content/out/off_tta/*.npz 2>/dev/null | wc -l)" = 200 ] || \
  nnUNetv2_predict -i $TS -o /content/out/off_tta -d 501 -c 2d -tr $TR -f 0 -chk $CHK --save_probabilities
[ "$(ls /content/out/off_notta/*.npz 2>/dev/null | wc -l)" = 200 ] || \
  nnUNetv2_predict -i $TS -o /content/out/off_notta -d 501 -c 2d -tr $TR -f 0 -chk $CHK --save_probabilities --disable_tta
python -m src.nnunet_tools export-preds --pred-dir /content/out/off_tta --set exp_name=nnunet_pt_tta
python -m src.nnunet_tools export-preds --pred-dir /content/out/off_notta --set exp_name=nnunet_pt_notta

echo "=== 4/8 export ONNX"
python deploy/export_onnx.py --model-dir "$MODEL_DIR" --checkpoint $CHK

echo "=== 5/8 consistency ONNX vs nnUNetv2_predict"
GPU_OK=$(python -c "
import sys; sys.path.insert(0, 'deploy')
from infer import make_session
s = make_session('deploy/models/fives_vessel.onnx', ['CUDAExecutionProvider', 'CPUExecutionProvider'])
print(int(s.get_providers()[0] == 'CUDAExecutionProvider'))" | tail -1)
if [ "$GPU_OK" = 1 ]; then GPU=--gpu; LIMIT=0; else GPU=; LIMIT=20; echo "[warn] onnxruntime GPU unavailable -> CPU, first 20 cases only"; fi
python deploy/check_consistency.py --official /content/out/off_tta   --tta    --method nnunet_onnx       $GPU --limit $LIMIT
python deploy/check_consistency.py --official /content/out/off_notta --no-tta --method nnunet_onnx_notta $GPU --limit $LIMIT

echo "=== 6/8 Dice with the repo's evaluation code"
METHODS="nnunet_pt_tta nnunet_pt_notta"   # re-run of the official predictor; the main results keep their own CSV
[ "$LIMIT" = 0 ] && METHODS="$METHODS nnunet_onnx nnunet_onnx_notta"
for m in $METHODS; do python -m src.eval.evaluate --method $m --workers 4; done

echo "=== 7/8 latency"
IMG=$(python -c "import pandas as pd, os; t = pd.read_csv('data/splits/fives_split.csv').query('split==\"test\"').iloc[0]; print(os.path.join(os.environ['FIVES_RAW'], t.image))")
python deploy/benchmark.py --image "$IMG" $GPU
python deploy/benchmark_torch.py --image "$IMG" --model-dir "$MODEL_DIR" --checkpoint $CHK
python deploy/infer.py --image "$IMG" --out results/figures/deploy_demo_mask.png --overlay results/figures/deploy_demo_overlay.png $GPU

echo "=== 8/8 report"
python deploy/make_report.py
rm -f /content/deploy_results.zip
zip -qr /content/deploy_results.zip README.md results deploy -x "deploy/models/*.onnx" "*/__pycache__/*"
ls -lh /content/deploy_results.zip deploy/models/
