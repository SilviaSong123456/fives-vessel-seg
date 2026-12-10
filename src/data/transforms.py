"""Numpy preprocessing / augmentation shared by training, validation and single-image inference."""
from __future__ import annotations

import cv2
import numpy as np


def apply_clahe(rgb: np.ndarray, mode: str, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    out = rgb.copy()
    if mode == "green":
        out[..., 1] = clahe.apply(rgb[..., 1])
    else:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out


def color_preprocess(rgb: np.ndarray, mode: str, clahe: bool) -> np.ndarray:
    """uint8 HxWx3 -> uint8 HxWxC (C=3 for rgb, 1 for green). Applied to the whole image before cropping."""
    if clahe:
        rgb = apply_clahe(rgb, mode)
    if mode == "green":
        return rgb[..., 1:2]
    if mode == "rgb":
        return rgb
    raise ValueError(f"unknown input_mode {mode}")


def to_chw_float(img: np.ndarray) -> np.ndarray:
    """uint8/float HxWxC in [0,255] -> float32 CxHxW in [-1, 1] (fixed normalisation, same at train and test)."""
    x = img.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def in_channels(mode: str) -> int:
    return 1 if mode == "green" else 3


def augment(img: np.ndarray, mask: np.ndarray, patch: int, aug: dict, rng: np.random.Generator):
    """Random rotation (whole image), random crop, flips, brightness/contrast.

    img: HxWxC uint8, mask: HxW uint8 {0,1}. Returns float32 img in [0,255] and uint8 mask.
    """
    h, w = mask.shape
    if rng.random() < aug.get("p_rotate", 0.0):
        ang = rng.uniform(-aug["rotate_deg"], aug["rotate_deg"])
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if img.ndim == 2:
            img = img[..., None]
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if patch < h or patch < w:
        y0 = int(rng.integers(0, h - patch + 1))
        x0 = int(rng.integers(0, w - patch + 1))
        img = img[y0:y0 + patch, x0:x0 + patch]
        mask = mask[y0:y0 + patch, x0:x0 + patch]
    if rng.random() < aug.get("hflip", 0.0):
        img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < aug.get("vflip", 0.0):
        img, mask = img[::-1], mask[::-1]
    img = img.astype(np.float32)
    if rng.random() < aug.get("p_color", 0.0):
        c = 1.0 + rng.uniform(-aug["contrast"], aug["contrast"])
        b = rng.uniform(-aug["brightness"], aug["brightness"]) * 255.0
        mean = img.mean()
        img = np.clip((img - mean) * c + mean + b, 0, 255)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)
