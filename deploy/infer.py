"""Stand-alone inference for the FIVES nnU-Net v2 (2D) vessel model exported to ONNX.

Depends only on numpy, scipy, opencv-python-headless and onnxruntime (no torch, no nnunetv2).
It reproduces the exact pipeline that produced the numbers in the main README:

    2048x2048 RGB ──resize (cv2 INTER_AREA)──▶ 1024x1024        # same as src/data/prepare.py
      ──crop to non-zero bbox (+fill holes)──▶ per-channel z-score  # nnU-Net DefaultPreprocessor
      ──sliding window, Gaussian weighting, optional mirror TTA──▶ logits  # nnUNetPredictor
      ──softmax, vessel channel, un-crop──▶ prob @1024
      ──resize (cv2 INTER_LINEAR)──▶ prob @2048 ──threshold 0.5──▶ mask     # same as src/eval/evaluate.py

Usage:
    python infer.py --image fundus.png --out mask.png [--overlay overlay.png] [--no-tta] [--gpu]
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from scipy.ndimage import binary_fill_holes, gaussian_filter

HERE = Path(__file__).resolve().parent
DEFAULT_ONNX = HERE / "models" / "fives_vessel.onnx"
DEFAULT_META = HERE / "models" / "preprocess.json"


def make_session(onnx_path, providers=None) -> ort.InferenceSession:
    providers = providers or ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
        # onnxruntime-gpu[cuda,cudnn] ships its own CUDA/cuDNN wheels; load them before creating the session
        ort.preload_dlls()
    return ort.InferenceSession(str(onnx_path), providers=providers)


class VesselSegmenter:
    def __init__(self, onnx_path=DEFAULT_ONNX, meta_path=DEFAULT_META, providers=None,
                 use_tta: bool = True, batch_tta: bool = True, session=None):
        self.meta = json.load(open(meta_path, encoding="utf-8"))
        self.patch = tuple(int(p) for p in self.meta["patch_size"])
        self.input_size = int(self.meta["input_size"])
        self.step = float(self.meta.get("tile_step_size", 0.5))
        self.threshold = float(self.meta.get("threshold", 0.5))
        self.vessel_channel = int(self.meta.get("vessel_channel", 1))
        # nnU-Net stores mirror axes for the spatial dims; +2 -> axes of a (B, C, H, W) array
        self.mirror_combos = [tuple(a + 2 for a in c)
                              for r in range(1, len(self.meta.get("mirror_axes", [0, 1])) + 1)
                              for c in itertools.combinations(self.meta.get("mirror_axes", [0, 1]), r)]
        self.use_tta = use_tta
        self.batch_tta = batch_tta
        self.sess = session or make_session(onnx_path, providers)
        self.in_name = self.sess.get_inputs()[0].name
        self.gauss = self.gaussian(self.patch)

    # ------------------------------------------------------------------ preprocessing
    @staticmethod
    def load_rgb(path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # (H, W, 3) uint8, RGB

    def resize_input(self, rgb: np.ndarray) -> np.ndarray:
        s = self.input_size
        if rgb.shape[:2] == (s, s):
            return rgb
        return cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA)

    @staticmethod
    def crop_to_nonzero(chw: np.ndarray):
        """nnU-Net crop_to_nonzero: bbox of pixels that are non-zero in any channel, after hole filling."""
        nonzero = np.any(chw != 0, axis=0)
        nonzero = binary_fill_holes(nonzero)
        if not nonzero.any():
            return chw, (0, chw.shape[1], 0, chw.shape[2])
        ys, xs = np.where(nonzero)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return chw[:, y0:y1, x0:x1], (int(y0), int(y1), int(x0), int(x1))

    def normalize(self, chw: np.ndarray) -> np.ndarray:
        out = np.empty_like(chw, dtype=np.float32)
        for c, scheme in enumerate(self.meta["normalization_schemes"]):
            x = chw[c].astype(np.float32)
            if scheme == "ZScoreNormalization":
                out[c] = (x - x.mean()) / max(float(x.std()), 1e-8)
            elif scheme in ("RGBTo0_1Normalization", "RGBTo01Normalization"):
                out[c] = x / 255.0
            else:
                raise NotImplementedError(f"normalization scheme {scheme} not reproduced")
        return out

    # ------------------------------------------------------------------ sliding window (nnU-Net semantics)
    @staticmethod
    def gaussian(patch, sigma_scale=1.0 / 8, value_scaling_factor=10.0) -> np.ndarray:
        g = np.zeros(patch, np.float32)
        g[tuple(p // 2 for p in patch)] = 1
        g = gaussian_filter(g, sigma=[p * sigma_scale for p in patch], mode="constant", cval=0)
        g = g / (g.max() / value_scaling_factor)
        g[g == 0] = g[g != 0].min()
        return g.astype(np.float32)

    def steps(self, size: int, patch: int):
        n = int(np.ceil((size - patch) / (patch * self.step))) + 1
        if n <= 1:
            return [0]
        actual = (size - patch) / (n - 1)
        return [int(np.round(actual * i)) for i in range(n)]

    def _run(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.in_name: np.ascontiguousarray(x, dtype=np.float32)})[0]

    def forward_tile(self, tile: np.ndarray) -> np.ndarray:
        """tile (1, C, h, w) -> logits (K, h, w); mirror TTA averages logits like nnU-Net."""
        if not self.use_tta:
            return self._run(tile)[0]
        variants = [tile] + [np.flip(tile, ax) for ax in self.mirror_combos]
        if self.batch_tta:
            outs = self._run(np.concatenate(variants, axis=0))
            outs = [outs[0:1]] + [np.flip(outs[i + 1:i + 2], ax) for i, ax in enumerate(self.mirror_combos)]
        else:
            outs = [self._run(variants[0])] + [np.flip(self._run(v), ax) for v, ax in zip(variants[1:], self.mirror_combos)]
        return (sum(outs) / len(outs))[0]

    def sliding_window(self, chw: np.ndarray) -> np.ndarray:
        C, H, W = chw.shape
        ph, pw = self.patch
        pad_h, pad_w = max(0, ph - H), max(0, pw - W)
        pads = ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2))
        x = np.pad(chw, pads, mode="constant", constant_values=0)
        _, Hp, Wp = x.shape
        logits, weight = None, np.zeros((Hp, Wp), np.float32)
        for y in self.steps(Hp, ph):
            for xx in self.steps(Wp, pw):
                o = self.forward_tile(x[None, :, y:y + ph, xx:xx + pw])
                if logits is None:
                    logits = np.zeros((o.shape[0], Hp, Wp), np.float32)
                logits[:, y:y + ph, xx:xx + pw] += o * self.gauss
                weight[y:y + ph, xx:xx + pw] += self.gauss
        logits /= weight
        return logits[:, pads[1][0]:pads[1][0] + H, pads[2][0]:pads[2][0] + W]

    # ------------------------------------------------------------------ public API
    def predict_prob_lowres(self, rgb: np.ndarray) -> np.ndarray:
        """RGB uint8 (any size) -> vessel probability at the network input size (input_size x input_size)."""
        small = self.resize_input(rgb)
        chw = small.transpose(2, 0, 1).astype(np.float32)
        cropped, (y0, y1, x0, x1) = self.crop_to_nonzero(chw)
        logits = self.sliding_window(self.normalize(cropped))
        e = np.exp(logits - logits.max(axis=0, keepdims=True))
        prob_c = (e[self.vessel_channel] / e.sum(axis=0)).astype(np.float32)
        prob = np.zeros(small.shape[:2], np.float32)              # outside the crop: background
        prob[y0:y1, x0:x1] = prob_c
        return prob

    def predict(self, rgb: np.ndarray):
        """RGB uint8 (H, W, 3) -> (mask uint8 {0,1} at H x W, prob float32 at H x W, seconds).

        FIVES images are square. A non-square photo is zero-padded to a square first (black, like the area
        outside the fundus) so that resizing to input_size x input_size keeps its aspect ratio; the padding is
        cropped off again at the end. For square inputs this is a no-op.
        """
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        s = max(h, w)
        top, left = (s - h) // 2, (s - w) // 2
        if (h, w) != (s, s):
            sq = np.zeros((s, s, 3), dtype=rgb.dtype)
            sq[top:top + h, left:left + w] = rgb
        else:
            sq = rgb
        prob = self.predict_prob_lowres(sq)
        if prob.shape != (s, s):
            prob = cv2.resize(prob, (s, s), interpolation=cv2.INTER_LINEAR)
        prob = prob[top:top + h, left:left + w]
        mask = (prob >= self.threshold).astype(np.uint8)
        return mask, prob, time.perf_counter() - t0

    @property
    def provider(self) -> str:
        return self.sess.get_providers()[0]


def overlay(rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.6) -> np.ndarray:
    out = rgb.copy()
    m = mask.astype(bool)
    out[m] = ((1 - alpha) * out[m] + alpha * np.array(color)).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="binary mask PNG (0/255), same size as the input")
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--onnx", default=str(DEFAULT_ONNX))
    ap.add_argument("--meta", default=str(DEFAULT_META))
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="use CUDAExecutionProvider (needs onnxruntime-gpu)")
    a = ap.parse_args()
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else ["CPUExecutionProvider"]
    seg = VesselSegmenter(a.onnx, a.meta, providers=prov, use_tta=not a.no_tta)
    rgb = seg.load_rgb(a.image)
    mask, _, sec = seg.predict(rgb)
    cv2.imwrite(a.out, mask * 255)
    if a.overlay:
        cv2.imwrite(a.overlay, cv2.cvtColor(overlay(rgb, mask), cv2.COLOR_RGB2BGR))
    print(f"{a.image} ({rgb.shape[1]}x{rgb.shape[0]}) -> {a.out} | {sec:.2f}s on {seg.provider} | TTA {'on' if seg.use_tta else 'off'}")


if __name__ == "__main__":
    main()
