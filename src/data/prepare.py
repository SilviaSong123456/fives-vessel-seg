"""Discover the extracted FIVES files, build the fixed split CSV and cache resized copies.

Usage:
    python -m src.data.prepare --config configs/data.yaml [--overwrite-split] [--no-strict]

The split CSV (data/splits/fives_split.csv) is the single source of truth for which image
is train / val / test. It is committed to git and re-used if it already exists.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import CATEGORY_MAP, load_config, read_mask, read_rgb, resolve, write_rgb

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
_CAT_RE = re.compile(r"_([ANDG])$", re.IGNORECASE)


def _split_of(parts: list[str]) -> str | None:
    for s in parts:
        if s.startswith("train"):
            return "train"
        if s.startswith("test"):
            return "test"
    return None


def _kind_of(parts: list[str]) -> str | None:
    for s in reversed(parts):
        if "ground" in s or "label" in s or "mask" in s or s in {"gt", "manual"}:
            return "label"
        if "original" in s or "image" in s:
            return "image"
    return None


def _sort_key(stem: str):
    m = re.match(r"(\d+)", stem)
    return (int(m.group(1)) if m else 10**9, stem)


def discover(raw_root: Path) -> pd.DataFrame:
    """Pair images with labels. Expected FIVES layout (folder names matched case-insensitively):
    <...>/train/Original/1_A.png  +  <...>/train/Ground truth/1_A.png ; same for test.
    The letter after the underscore encodes the category: N/A/D/G.
    """
    images, labels = {}, {}
    for p in raw_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        parts = [s.lower() for s in p.relative_to(raw_root).parts[:-1]]
        if any(s.startswith("__macosx") for s in parts):
            continue
        split, kind = _split_of(parts), _kind_of(parts)
        if split is None or kind is None:
            continue
        key = (split, p.stem.lower())
        (images if kind == "image" else labels)[key] = p

    rows = []
    for key in sorted(images, key=lambda k: (k[0], _sort_key(k[1]))):
        if key not in labels:
            print(f"[warn] no label for image {images[key]}")
            continue
        split, stem = key
        m = _CAT_RE.search(images[key].stem)
        if not m:
            raise ValueError(f"Cannot parse category from file name {images[key].name} (expected e.g. 12_D.png)")
        rows.append({
            "case_id": f"{split}_{images[key].stem}",
            "official_split": split,
            "category": CATEGORY_MAP[m.group(1).upper()],
            "image": images[key].relative_to(raw_root).as_posix(),
            "label": labels[key].relative_to(raw_root).as_posix(),
        })
    for key in labels:
        if key not in images:
            print(f"[warn] no image for label {labels[key]}")
    if not rows:
        raise RuntimeError(f"No FIVES image/label pairs found under {raw_root}. Did the archive extract correctly?")
    return pd.DataFrame(rows)


def make_split(df: pd.DataFrame, val_fraction: float, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["split"] = df["official_split"]
    tr = df[df["official_split"] == "train"]
    _, val_idx = train_test_split(
        tr.index.to_numpy(), test_size=val_fraction, random_state=seed, stratify=tr["category"].to_numpy()
    )
    df.loc[val_idx, "split"] = "val"
    return df[["case_id", "split", "official_split", "category", "image", "label"]]


def check_counts(df: pd.DataFrame, strict: bool) -> None:
    c = Counter(zip(df["official_split"], df["category"]))
    print("pairs found:", dict(sorted(c.items())))
    print("final split:", dict(Counter(df["split"])))
    expected_ok = (df["official_split"] == "train").sum() == 600 and (df["official_split"] == "test").sum() == 200
    if not expected_ok:
        msg = "Expected 600 official train and 200 official test images (FIVES)."
        if strict:
            raise RuntimeError(msg + " Use --no-strict to continue anyway.")
        print("[warn]", msg)


def _cache_one(args):
    raw_root, cache_dir, size, case_id, img_rel, lab_rel = args
    img_out = cache_dir / "images" / f"{case_id}.png"
    lab_out = cache_dir / "labels" / f"{case_id}.png"
    if img_out.exists() and lab_out.exists():
        return case_id, None
    rgb = read_rgb(raw_root / img_rel)
    mask = read_mask(raw_root / lab_rel)
    if rgb.shape[:2] != mask.shape:
        return case_id, f"shape mismatch image {rgb.shape} vs label {mask.shape}"
    rgb_s = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) >= 0.5
    write_rgb(img_out, rgb_s)
    lab_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(lab_out), (mask_s * 255).astype(np.uint8))
    return case_id, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. image_size=512")
    ap.add_argument("--overwrite-split", action="store_true")
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    raw_root = resolve(cfg["raw_root"])
    split_csv = resolve(cfg["split_csv"])
    if split_csv.exists() and not args.overwrite_split:
        df = pd.read_csv(split_csv)
        print(f"Re-using existing split {split_csv} ({len(df)} cases)")
        missing = [r for r in df["image"] if not (raw_root / r).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images in the split CSV are missing under {raw_root}, e.g. {missing[0]}")
    else:
        df = make_split(discover(raw_root), cfg["val_fraction"], cfg["seed"])
        check_counts(df, strict=not args.no_strict)
        split_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(split_csv, index=False)
        print(f"Wrote {split_csv}")
    print(df.groupby(["split", "category"]).size().unstack(fill_value=0))

    size = int(cfg["image_size"])
    cache_dir = resolve(cfg["cache_root"]) / str(size)
    jobs = [(raw_root, cache_dir, size, r.case_id, r.image, r.label) for r in df.itertuples()]
    errors = []
    with Pool(args.workers) as pool:
        for i, (cid, err) in enumerate(pool.imap_unordered(_cache_one, jobs), 1):
            if err:
                errors.append(f"{cid}: {err}")
            if i % 100 == 0 or i == len(jobs):
                print(f"cached {i}/{len(jobs)} -> {cache_dir}")
    if errors:
        raise RuntimeError("Problems while caching:\n" + "\n".join(errors))


if __name__ == "__main__":
    main()
