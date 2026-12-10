"""Summary tables (overall + per disease category) and paired Wilcoxon tests between methods.

Usage:
    python -m src.eval.compare --methods unet_baseline nnunet [unet_cldice] \
        --pairs unet_baseline:nnunet unet_baseline:unet_cldice
Writes results/tables/{summary_overall.csv, summary_by_category.csv, wilcoxon.csv, summary.md}
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.utils import CATEGORIES, load_config, resolve

METRICS = ["dice", "iou", "sensitivity", "specificity", "auc", "cldice"]
NAMES = {"dice": "Dice", "iou": "IoU", "sensitivity": "Sens", "specificity": "Spec", "auc": "AUC", "cldice": "clDice"}


def fmt(mean, std):
    return f"{mean:.4f} ± {std:.4f}"


def load(results_dir, methods):
    frames = {}
    for m in methods:
        f = results_dir / "metrics" / f"{m}_per_case.csv"
        if not f.exists():
            print(f"[skip] {f} not found")
            continue
        frames[m] = pd.read_csv(f)
    return frames


def summarize(frames):
    overall, bycat = [], []
    for m, df in frames.items():
        row = {"method": m, "n": len(df)}
        for k in METRICS:
            row[f"{k}_mean"], row[f"{k}_std"] = df[k].mean(), df[k].std(ddof=1)
        overall.append(row)
        for c in CATEGORIES:
            d = df[df.category == c]
            row = {"method": m, "category": c, "n": len(d)}
            for k in METRICS:
                row[f"{k}_mean"], row[f"{k}_std"] = d[k].mean(), d[k].std(ddof=1)
            bycat.append(row)
    return pd.DataFrame(overall), pd.DataFrame(bycat)


def paired_tests(frames, pairs):
    rows = []
    for a, b in pairs:
        if a not in frames or b not in frames:
            continue
        df = frames[a].merge(frames[b], on=["case_id", "category"], suffixes=("_a", "_b"))
        for metric in ["dice", "cldice"]:
            for subset in ["All"] + CATEGORIES:
                d = df if subset == "All" else df[df.category == subset]
                x, y = d[f"{metric}_a"].to_numpy(), d[f"{metric}_b"].to_numpy()
                diff = y - x
                try:
                    stat, p = wilcoxon(x, y, alternative="two-sided")
                except ValueError:
                    stat, p = np.nan, np.nan
                rows.append({"a": a, "b": b, "metric": metric, "subset": subset, "n": len(d),
                             "mean_diff_b_minus_a": diff.mean(), "median_diff_b_minus_a": np.median(diff),
                             "b_better_count": int((diff > 0).sum()), "statistic": stat, "p_value": p})
    return pd.DataFrame(rows)


def to_markdown(overall, bycat, tests) -> str:
    lines = ["**Overall (test set, mean ± std over images)**", "",
             "| Method | n | " + " | ".join(NAMES[k] for k in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for r in overall.itertuples():
        lines.append(f"| {r.method} | {r.n} | " + " | ".join(fmt(getattr(r, f'{k}_mean'), getattr(r, f'{k}_std')) for k in METRICS) + " |")
    lines += ["", "**By disease category**", "",
              "| Category | Method | n | " + " | ".join(NAMES[k] for k in METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
    for c in CATEGORIES:
        for r in bycat[bycat.category == c].itertuples():
            lines.append(f"| {c} | {r.method} | {r.n} | " + " | ".join(fmt(getattr(r, f'{k}_mean'), getattr(r, f'{k}_std')) for k in METRICS) + " |")
    if len(tests):
        lines += ["", "**Paired Wilcoxon signed-rank test (per-image, two-sided)**", "",
                  "| A | B | Metric | Subset | n | mean(B−A) | median(B−A) | #B>A | p |", "|---|---|---|---|---|---|---|---|---|"]
        for r in tests.itertuples():
            p = "n/a" if np.isnan(r.p_value) else (f"{r.p_value:.2e}" if r.p_value < 1e-3 else f"{r.p_value:.4f}")
            lines.append(f"| {r.a} | {r.b} | {r.metric} | {r.subset} | {r.n} | {r.mean_diff_b_minus_a:+.4f} | "
                         f"{r.median_diff_b_minus_a:+.4f} | {r.b_better_count} | {p} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B pairs for Wilcoxon tests")
    args = ap.parse_args()
    cfg = load_config(args.config)
    results_dir = resolve(cfg["results_dir"])
    frames = load(results_dir, args.methods)
    if not frames:
        raise SystemExit("No metrics found - run src.eval.evaluate first.")
    overall, bycat = summarize(frames)
    tests = paired_tests(frames, [tuple(p.split(":")) for p in args.pairs])
    out = results_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    overall.to_csv(out / "summary_overall.csv", index=False, float_format="%.6f")
    bycat.to_csv(out / "summary_by_category.csv", index=False, float_format="%.6f")
    tests.to_csv(out / "wilcoxon.csv", index=False, float_format="%.6g")
    md = to_markdown(overall, bycat, tests)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
