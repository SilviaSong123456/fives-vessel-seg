"""Error analysis figures and statistics for one method.

Produces (under results/figures/<method>/ and results/analysis/):
  worst/rank{k}_<case>.png        5 lowest-Dice test images: original / GT / prediction / error map
                                  (error map: white = TP, red = FP, blue = FN)
  caliber_recall.png + .csv       centerline recall by vessel radius (thin vs thick vessels), per category
  example_thin_vessel_miss.png    zoom on the region with the most missed thin vessels
  example_optic_disc_fp.png       zoom on the (heuristically located) optic disc of the image with most FP there
  example_isolated_fp.png         zoom on the largest false-positive blob far from any true vessel
                                  (typically haemorrhage / exudate / lesion borders)
  <method>_error_stats.json/csv   numbers behind the figures

Usage:
    python -m src.viz.error_analysis --method nnunet [--n-worst 5]
"""
from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402

from src.eval.evaluate import load_prob  # noqa: E402
from src.utils import CATEGORIES, fov_mask, load_config, read_mask, read_rgb, resolve, save_json  # noqa: E402

# vessel radius bins in pixels at the original 2048x2048 resolution
RADIUS_BINS = [0, 2, 3, 5, np.inf]
RADIUS_LABELS = ["r<2 (thin)", "2≤r<3", "3≤r<5", "r≥5 (thick)"]
ISOLATED_MIN_DIST = 10   # px from the nearest true vessel
ISOLATED_MIN_AREA = 50   # px


def error_rgb(pred, gt):
    out = np.zeros(gt.shape + (3,), np.uint8)
    out[pred & gt] = (255, 255, 255)
    out[pred & ~gt] = (255, 40, 40)
    out[~pred & gt] = (40, 120, 255)
    return out


def locate_optic_disc(rgb, roi):
    """Heuristic: brightest smooth blob inside the eroded FOV. Returns (cy, cx, radius)."""
    h, w = roi.shape
    gray = rgb.astype(np.float32).mean(axis=2)
    sigma = w / 60.0
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(w * 0.06) | 1, int(w * 0.06) | 1))
    inner = cv2.erode(roi.astype(np.uint8), k).astype(bool)
    blur[~inner] = -1
    cy, cx = np.unravel_index(np.argmax(blur), blur.shape)
    diam = np.sqrt(roi.sum() / np.pi) * 2
    return int(cy), int(cx), int(0.09 * diam)


def analyse_case(row, raw_root: Path, pred_dir: Path, thr: float):
    rgb = read_rgb(raw_root / row["image"])
    gt = read_mask(raw_root / row["label"]).astype(bool)
    roi = fov_mask(rgb).astype(bool)
    prob = load_prob(pred_dir, row["case_id"], gt.shape)
    pred = (prob >= thr) & roi
    gt = gt & roi

    # 1) centerline recall by vessel radius
    skel = skeletonize(gt)
    radius = distance_transform_edt(gt)[skel]
    hit = pred[skel]
    b = np.digitize(radius, RADIUS_BINS[1:-1])
    cal = {f"n_bin{i}": int((b == i).sum()) for i in range(len(RADIUS_LABELS))}
    cal.update({f"hit_bin{i}": int(hit[b == i].sum()) for i in range(len(RADIUS_LABELS))})
    thin_missed = np.zeros_like(gt)
    ys, xs = np.nonzero(skel)
    sel = (b == 0) & ~hit
    thin_missed[ys[sel], xs[sel]] = True
    dens = cv2.boxFilter(thin_missed.astype(np.float32), -1, (256, 256), normalize=False)
    ty, tx = np.unravel_index(np.argmax(dens), dens.shape)

    # 2) optic disc false positives
    cy, cx, r = locate_optic_disc(rgb, roi)
    yy, xx = np.ogrid[:gt.shape[0], :gt.shape[1]]
    disc = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2) & roi
    fp = pred & ~gt
    fp_disc, fp_out = int((fp & disc).sum()), int((fp & ~disc).sum())

    # 3) isolated FP blobs (far from any true vessel, outside the disc) - lesion-like errors
    dist_to_vessel = distance_transform_edt(~gt)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((fp & ~disc).astype(np.uint8), 8)
    iso_area, iso_count, best = 0, 0, None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < ISOLATED_MIN_AREA:
            continue
        comp = lab == i
        if dist_to_vessel[comp].min() >= ISOLATED_MIN_DIST:
            iso_area += int(area); iso_count += 1
            if best is None or area > best[0]:
                ys_, xs_ = np.nonzero(comp)
                best = (int(area), int(ys_.mean()), int(xs_.mean()))
    return {
        "case_id": row["case_id"], "category": row["category"], **cal,
        "thin_missed_center": [int(ty), int(tx)], "thin_missed_count": int(sel.sum()),
        "disc": [cy, cx, r], "fp_disc_px": fp_disc, "disc_area_px": int(disc.sum()),
        "fp_disc_rate": fp_disc / max(int(disc.sum()), 1),
        "fp_outside_rate": fp_out / max(int((roi & ~disc).sum()), 1),
        "isolated_fp_count": iso_count, "isolated_fp_area_px": iso_area,
        "isolated_fp_largest": best,
    }


def crop(arr, cy, cx, half):
    h, w = arr.shape[:2]
    y0, x0 = max(0, min(h - 2 * half, cy - half)), max(0, min(w - 2 * half, cx - half))
    return arr[y0:y0 + 2 * half, x0:x0 + 2 * half], (y0, x0)


def panel(rgb, gt, pred, title, path, center=None, half=None, circle=None):
    imgs = [rgb, gt, pred, error_rgb(pred, gt)]
    if center is not None:
        out = []
        for a in imgs:
            c, (y0, x0) = crop(a, center[0], center[1], half)
            out.append(c)
        imgs = out
        if circle is not None:
            rgb_c = imgs[0].copy()
            cv2.circle(rgb_c, (circle[1] - x0, circle[0] - y0), circle[2], (255, 255, 0), max(2, half // 100))
            imgs[0] = rgb_c
    names = ["Image", "Ground truth", "Prediction", "Error (red FP, blue FN)"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, im, nm in zip(axes, imgs, names):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, interpolation="nearest")
        ax.set_title(nm, fontsize=11); ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def load_case(row, raw_root, pred_dir, thr):
    rgb = read_rgb(raw_root / row["image"])
    gt = read_mask(raw_root / row["label"]).astype(bool)
    roi = fov_mask(rgb).astype(bool)
    pred = (load_prob(pred_dir, row["case_id"], gt.shape) >= thr) & roi
    return rgb, gt & roi, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--n-worst", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    raw_root = resolve(cfg["raw_root"])
    results = resolve(cfg["results_dir"])
    pred_dir = resolve(cfg["output_dir"]) / "preds" / args.method
    fig_dir = results / "figures" / args.method
    metrics = pd.read_csv(results / "metrics" / f"{args.method}_per_case.csv")
    split = pd.read_csv(resolve(cfg["split_csv"])).set_index("case_id")
    rows = [{"case_id": c, **split.loc[c][["category", "image", "label"]].to_dict()} for c in metrics.case_id]
    by_id = {r["case_id"]: r for r in rows}

    # --- worst-k panels
    worst = metrics.nsmallest(args.n_worst, "dice")
    for k, m in enumerate(worst.itertuples(), 1):
        rgb, gt, pred = load_case(by_id[m.case_id], raw_root, pred_dir, args.threshold)
        panel(rgb, gt, pred, f"#{k} lowest Dice | {m.case_id} ({m.category}) | Dice {m.dice:.3f} | clDice {m.cldice:.3f} "
              f"| Sens {m.sensitivity:.3f}", fig_dir / "worst" / f"rank{k}_{m.case_id}.png")
    print(f"worst-{args.n_worst} panels -> {fig_dir / 'worst'}")

    # --- statistics over all test images
    fn = partial(analyse_case, raw_root=raw_root, pred_dir=pred_dir, thr=args.threshold)
    with Pool(args.workers) as pool:
        stats = list(pool.imap(fn, rows))
    st = pd.DataFrame(stats)

    cal_rows = []
    for cat in ["All"] + CATEGORIES:
        d = st if cat == "All" else st[st.category == cat]
        for i, lab in enumerate(RADIUS_LABELS):
            n, h = d[f"n_bin{i}"].sum(), d[f"hit_bin{i}"].sum()
            cal_rows.append({"category": cat, "radius_bin": lab, "centerline_px": int(n), "recall": h / n if n else np.nan})
    cal = pd.DataFrame(cal_rows)
    (results / "analysis").mkdir(parents=True, exist_ok=True)
    cal.to_csv(results / "analysis" / f"{args.method}_caliber_recall.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(8, 4))
    cats = ["All"] + CATEGORIES
    wbar = 0.8 / len(cats)
    for j, cat in enumerate(cats):
        d = cal[cal.category == cat]
        ax.bar(np.arange(len(RADIUS_LABELS)) + j * wbar, d.recall, wbar, label=cat)
    ax.set_xticks(np.arange(len(RADIUS_LABELS)) + wbar * (len(cats) - 1) / 2, RADIUS_LABELS)
    ax.set_ylabel("Centerline recall"); ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=5)
    ax.set_title(f"{args.method}: recall of GT centerline pixels by vessel radius (px @ original res.)")
    fig.tight_layout(); fig.savefig(fig_dir / "caliber_recall.png", dpi=130); plt.close(fig)

    st_out = st.drop(columns=["thin_missed_center", "disc", "isolated_fp_largest"])
    st_out.to_csv(results / "analysis" / f"{args.method}_error_stats_per_case.csv", index=False, float_format="%.6f")
    per_cat = st_out.groupby("category")[["fp_disc_rate", "fp_outside_rate", "isolated_fp_count", "isolated_fp_area_px"]].mean()

    # --- example: thin vessel misses
    t = st.loc[st.thin_missed_count.idxmax()]
    rgb, gt, pred = load_case(by_id[t.case_id], raw_root, pred_dir, args.threshold)
    panel(rgb, gt, pred, f"Thin-vessel misses | {t.case_id} ({t.category}) | {t.thin_missed_count} missed thin centerline px",
          fig_dir / "example_thin_vessel_miss.png", center=t.thin_missed_center, half=192)

    # --- example: optic disc FP
    o = st.loc[st.fp_disc_px.idxmax()]
    rgb, gt, pred = load_case(by_id[o.case_id], raw_root, pred_dir, args.threshold)
    cy, cx, r = o.disc
    panel(rgb, gt, pred, f"Optic-disc region (heuristic, yellow) | {o.case_id} ({o.category}) | FP rate in disc "
          f"{o.fp_disc_rate:.3f} vs outside {o.fp_outside_rate:.3f}",
          fig_dir / "example_optic_disc_fp.png", center=(cy, cx), half=int(r * 1.6), circle=(cy, cx, r))

    # --- example: isolated FP blob (lesion-like)
    iso = st[st.isolated_fp_largest.notna()]
    iso_case = None
    if len(iso):
        s = iso.loc[iso.isolated_fp_area_px.idxmax()]
        iso_case = s.case_id
        area, by, bx = s.isolated_fp_largest
        rgb, gt, pred = load_case(by_id[s.case_id], raw_root, pred_dir, args.threshold)
        panel(rgb, gt, pred, f"Isolated FP blob ≥{ISOLATED_MIN_DIST}px from any vessel | {s.case_id} ({s.category}) | "
              f"largest blob {area}px", fig_dir / "example_isolated_fp.png", center=(by, bx), half=192)

    summary = {
        "method": args.method,
        "worst_cases": worst[["case_id", "category", "dice", "cldice", "sensitivity"]].to_dict("records"),
        "caliber_recall_all": cal[cal.category == "All"][["radius_bin", "recall"]].to_dict("records"),
        "mean_fp_rate_in_disc": float(st.fp_disc_rate.mean()),
        "mean_fp_rate_outside_disc": float(st.fp_outside_rate.mean()),
        "per_category": per_cat.reset_index().to_dict("records"),
        "examples": {"thin_vessel_miss": t.case_id, "optic_disc_fp": o.case_id, "isolated_fp": iso_case},
        "notes": "Optic disc located heuristically (brightest blob); isolated FP = FP component >= "
                 f"{ISOLATED_MIN_AREA}px whose nearest true-vessel pixel is >= {ISOLATED_MIN_DIST}px away. "
                 "Radius bins are in pixels at the original 2048x2048 resolution.",
    }
    save_json(summary, results / "analysis" / f"{args.method}_error_stats.json")
    print(per_cat.round(4).to_string())
    print(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
