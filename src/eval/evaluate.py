"""Per-image evaluation on the test set at the ORIGINAL resolution (2048x2048).

Probability maps (any resolution) are bilinearly upsampled to the ground-truth size, thresholded at 0.5
and compared with the original annotation inside an estimated field-of-view mask.

Usage:
    python -m src.eval.evaluate --method unet_baseline [--config configs/data.yaml] [--no-fov]
Writes results/metrics/<method>_per_case.csv
"""
from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.eval.metrics import all_metrics
from src.utils import fov_mask, load_config, read_mask, read_rgb, resolve


def load_prob(pred_dir: Path, case_id: str, shape) -> np.ndarray:
    prob = np.load(pred_dir / f"{case_id}.npz")["prob"].astype(np.float32)
    if prob.shape != tuple(shape):
        prob = cv2.resize(prob, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return prob


def eval_case(row: dict, raw_root: Path, pred_dir: Path, use_fov: bool, threshold: float) -> dict:
    gt = read_mask(raw_root / row["label"])
    rgb = read_rgb(raw_root / row["image"])
    roi = fov_mask(rgb) if use_fov else np.ones_like(gt)
    prob = load_prob(pred_dir, row["case_id"], gt.shape)
    m = all_metrics(prob, gt, roi, threshold)
    return {"case_id": row["case_id"], "category": row["category"], **m, "fov_fraction": float(roi.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="name of the folder under <output_dir>/preds/")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-fov", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    raw_root = resolve(cfg["raw_root"])
    pred_dir = resolve(cfg["output_dir"]) / "preds" / args.method
    df = pd.read_csv(resolve(cfg["split_csv"]))
    rows = df[df.split == args.split].to_dict("records")
    fn = partial(eval_case, raw_root=raw_root, pred_dir=pred_dir, use_fov=not args.no_fov, threshold=args.threshold)
    out = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap(fn, rows), 1):
            out.append(r)
            if i % 20 == 0 or i == len(rows):
                print(f"{args.method}: {i}/{len(rows)}")
    res = pd.DataFrame(out)
    out_csv = resolve(cfg["results_dir"]) / "metrics" / f"{args.method}_per_case.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False, float_format="%.6f")
    cols = ["dice", "iou", "sensitivity", "specificity", "auc", "cldice"]
    print(res[cols].agg(["mean", "std"]).round(4).to_string())
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
