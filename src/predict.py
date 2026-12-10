"""Predict probability maps for a split with a trained MONAI model.

Saves <output_dir>/preds/<exp_name>/<case_id>.npz with key `prob` (float16, working resolution).
Evaluation (src.eval.evaluate) upsamples them to the original 2048x2048 resolution.

Usage:
    python -m src.predict --config configs/unet_baseline.yaml [--split test] [--ckpt path]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from src.data.transforms import color_preprocess, to_chw_float
from src.inference import load_model, predict_prob
from src.utils import load_config, read_rgb, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = args.ckpt or resolve(cfg["output_dir"]) / "checkpoints" / cfg["exp_name"] / "best.pt"
    model = load_model(cfg, ckpt, device)
    out_dir = resolve(cfg["output_dir"]) / "preds" / cfg["exp_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(resolve(cfg["split_csv"]))
    df = df[df.split == args.split]
    cache_dir = resolve(cfg["cache_root"]) / str(cfg["image_size"])
    for i, row in enumerate(df.itertuples(), 1):
        rgb = read_rgb(cache_dir / "images" / f"{row.case_id}.png")
        x = torch.from_numpy(to_chw_float(color_preprocess(rgb, cfg["input_mode"], cfg["clahe"])))[None].to(device)
        prob = predict_prob(model, x, cfg)[0, 0].cpu().numpy().astype(np.float16)
        np.savez_compressed(out_dir / f"{row.case_id}.npz", prob=prob)
        if i % 20 == 0 or i == len(df):
            print(f"{i}/{len(df)}")
    print(f"Saved predictions to {out_dir}")


if __name__ == "__main__":
    main()
