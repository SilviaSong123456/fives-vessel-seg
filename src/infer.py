"""Single-image inference: fundus image in, binary vessel mask PNG out (same size as the input).

Usage:
    python -m src.infer --image path/to/fundus.png --out mask.png \
        --ckpt outputs/checkpoints/unet_baseline/best.pt [--config configs/unet_baseline.yaml] [--prob prob.png] [--overlay overlay.png]

The config is read from the checkpoint if --config is omitted.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.inference import load_model, predict_rgb
from src.utils import load_config, read_rgb, write_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--prob", default=None, help="optional path for the probability map (8-bit PNG)")
    ap.add_argument("--overlay", default=None, help="optional path for a red overlay on the input image")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = torch.load(args.ckpt, map_location="cpu", weights_only=False)["config"]
    model = load_model(cfg, args.ckpt, device)

    rgb = read_rgb(args.image)
    t0 = time.time()
    prob = predict_rgb(model, rgb, cfg, device)
    thr = args.threshold if args.threshold is not None else cfg["infer"]["threshold"]
    mask = (prob >= thr).astype(np.uint8) * 255
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, mask)
    if args.prob:
        cv2.imwrite(args.prob, np.clip(prob * 255, 0, 255).astype(np.uint8))
    if args.overlay:
        ov = rgb.copy()
        ov[mask > 0] = (0.4 * ov[mask > 0] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        write_rgb(args.overlay, ov)
    print(f"{args.image} -> {args.out}  ({rgb.shape[1]}x{rgb.shape[0]}, {time.time() - t0:.2f}s on {device})")


if __name__ == "__main__":
    main()
