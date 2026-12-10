"""Create a tiny synthetic dataset with the FIVES folder layout, for testing the pipeline without the real data.

python tests/make_fake_fives.py /tmp/fake_fives [--size 256]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def make(rng, size):
    img = np.zeros((size, size, 3), np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.47), (170, 80, 40), -1)
    cv2.circle(img, (int(size * 0.7), size // 2), size // 14, (250, 220, 160), -1)  # "optic disc"
    gt = np.zeros((size, size), np.uint8)
    for _ in range(12):
        p = rng.integers(size * 0.1, size * 0.9, 4)
        t = int(rng.integers(1, 4))
        cv2.line(gt, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), 255, t)
    img[gt > 0] = (110, 40, 20)
    img = np.clip(img.astype(int) + rng.integers(-8, 8, img.shape), 0, 255).astype(np.uint8)
    return img, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    root = Path(a.out) / "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
    for split, n in [("train", 600), ("test", 200)]:
        (root / split / "Original").mkdir(parents=True, exist_ok=True)
        (root / split / "Ground truth").mkdir(parents=True, exist_ok=True)
        letters = "ADGN"
        for i in range(n):
            name = f"{i + 1}_{letters[i // (n // 4)]}.png"
            img, gt = make(rng, a.size)
            cv2.imwrite(str(root / split / "Original" / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root / split / "Ground truth" / name), cv2.merge([gt, gt, gt]))  # RGB GT like some FIVES files
    print("fake FIVES written to", root)


if __name__ == "__main__":
    main()
