"""Sliding-window inference shared by validation, test prediction and single-image inference."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from monai.inferers import sliding_window_inference

from src.data.transforms import color_preprocess, to_chw_float
from src.models.unet import build_model


@torch.no_grad()
def predict_prob(model, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """x: (B,C,H,W) normalised tensor on device -> (B,1,H,W) probabilities."""
    ic = cfg["infer"]
    amp = cfg["train"].get("amp", True) and x.is_cuda
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        logits = sliding_window_inference(
            x, roi_size=(ic["roi"], ic["roi"]), sw_batch_size=ic["sw_batch_size"],
            predictor=model, overlap=ic["overlap"], mode="gaussian",
        )
    return torch.sigmoid(logits.float())


def load_model(cfg: dict, ckpt: str | Path, device):
    model = build_model(cfg).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    return model


def predict_rgb(model, rgb: np.ndarray, cfg: dict, device) -> np.ndarray:
    """Full-resolution RGB uint8 image -> probability map at the same resolution (float32)."""
    h, w = rgb.shape[:2]
    s = int(cfg["image_size"])
    small = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA) if (h, w) != (s, s) else rgb
    x = torch.from_numpy(to_chw_float(color_preprocess(small, cfg["input_mode"], cfg["clahe"])))[None].to(device)
    prob = predict_prob(model, x, cfg)[0, 0].cpu().numpy()
    if (h, w) != (s, s):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob
