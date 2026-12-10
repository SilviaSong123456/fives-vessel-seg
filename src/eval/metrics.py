"""Per-image segmentation metrics (numpy only)."""
from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize


def confusion(pred: np.ndarray, gt: np.ndarray, roi: np.ndarray):
    p, g, r = pred.astype(bool), gt.astype(bool), roi.astype(bool)
    tp = np.count_nonzero(p & g & r)
    fp = np.count_nonzero(p & ~g & r)
    fn = np.count_nonzero(~p & g & r)
    tn = np.count_nonzero(~p & ~g & r)
    return tp, fp, fn, tn


def _div(a, b):
    return float(a) / float(b) if b > 0 else float("nan")


def auc_binned(prob: np.ndarray, gt: np.ndarray, roi: np.ndarray, n_bins: int = 10000) -> float:
    """ROC-AUC via a 10k-bin histogram of probabilities (exact up to ties within a bin, ~1e-4).

    AUC = P(score_pos > score_neg) + 0.5 * P(tie). Much faster than sorting ~3M pixels per image.
    """
    r = roi.astype(bool)
    p = np.clip(prob[r].astype(np.float32), 0, 1)
    g = gt[r].astype(bool)
    if g.all() or (~g).all():
        return float("nan")
    idx = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    pos = np.bincount(idx[g], minlength=n_bins).astype(np.float64)
    neg = np.bincount(idx[~g], minlength=n_bins).astype(np.float64)
    neg_below = np.cumsum(neg) - neg
    return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def cldice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Centerline Dice (Shit et al. 2021): harmonic mean of topology precision and topology sensitivity.

    Tprec = |skel(P) ∩ G| / |skel(P)|   (predicted centerlines that lie inside true vessels)
    Tsens = |skel(G) ∩ P| / |skel(G)|   (true centerlines that are covered by the prediction)
    """
    p, g = pred.astype(bool), gt.astype(bool)
    sp, sg = skeletonize(p), skeletonize(g)
    tprec = _div(np.count_nonzero(sp & g), np.count_nonzero(sp))
    tsens = _div(np.count_nonzero(sg & p), np.count_nonzero(sg))
    if np.isnan(tprec) or np.isnan(tsens) or tprec + tsens == 0:
        return 0.0
    return 2 * tprec * tsens / (tprec + tsens)


def all_metrics(prob: np.ndarray, gt: np.ndarray, roi: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold) & roi.astype(bool)
    tp, fp, fn, tn = confusion(pred, gt, roi)
    return {
        "dice": _div(2 * tp, 2 * tp + fp + fn),
        "iou": _div(tp, tp + fp + fn),
        "sensitivity": _div(tp, tp + fn),
        "specificity": _div(tn, tn + fp),
        "auc": auc_binned(prob, gt, roi),
        "cldice": cldice(pred, gt.astype(bool) & roi.astype(bool)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
