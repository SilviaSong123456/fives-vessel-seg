"""PyTorch / nnU-Net baseline latency for the same end-to-end task as deploy/benchmark.py.

Timed: resize 2048->1024 (cv2) -> nnUNetPredictor.predict_single_npy_array (crop, normalise, sliding window,
optional mirror TTA, softmax; fp16 autocast on GPU as nnU-Net does by default) -> upsample prob -> threshold.

    export nnUNet_compile=f
    python deploy/benchmark_torch.py --image <2048.png> --model-dir <...__nnUNetPlans__2d> --checkpoint checkpoint_best.pth
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

os.environ.setdefault("nnUNet_compile", "f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--input-size", type=int, default=1024)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--cpu-runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "deploy" / "benchmark_torch.json"))
    a = ap.parse_args()
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    rgb = cv2.cvtColor(cv2.imread(a.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    rows = []
    devices = [torch.device("cuda")] if torch.cuda.is_available() else []
    devices.append(torch.device("cpu"))
    for dev in devices:
        for tta in (False, True):
            pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=tta, device=dev,
                                   perform_everything_on_device=dev.type == "cuda", verbose=False,
                                   verbose_preprocessing=False, allow_tqdm=False)
            pred.initialize_from_trained_model_folder(a.model_dir, use_folds=(a.fold,), checkpoint_name=a.checkpoint)

            def run():
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                small = cv2.resize(rgb, (a.input_size, a.input_size), interpolation=cv2.INTER_AREA)
                x = small.transpose(2, 0, 1)[:, None].astype(np.float32)   # (C, 1, H, W) like NaturalImage2DIO
                _, probs = pred.predict_single_npy_array(x, {"spacing": [999, 1, 1]}, None, None, True)
                prob = np.squeeze(probs[1]).astype(np.float32)
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
                _ = prob >= 0.5
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                return time.perf_counter() - t0

            n = a.runs if dev.type == "cuda" else a.cpu_runs
            for _ in range(a.warmup):
                run()
            ts = [run() for _ in range(n)]
            name = f"PyTorch nnU-Net {dev.type.upper()}, {'TTA x4' if tta else 'no TTA'}"
            rows.append({"config": name, "tta": tta, "runs": n, "median_s": float(np.median(ts)),
                         "p90_s": float(np.percentile(ts, 90))})
            print(f"{name:34s} median {np.median(ts):.3f}s  p90 {np.percentile(ts, 90):.3f}s  (n={n})")
    res = {"image": Path(a.image).name, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cpu_threads": torch.get_num_threads(), "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
