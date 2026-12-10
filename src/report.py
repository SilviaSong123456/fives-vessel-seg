"""Fill the auto-generated blocks of README.md from files in results/ (no number is typed by hand).

Blocks are delimited by <!-- AUTO:<NAME>:BEGIN --> ... <!-- AUTO:<NAME>:END -->.
Also plots the MONAI training curves.

Usage:
    python -m src.report [--readme README.md] [--primary nnunet]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import ROOT, load_config, load_json, resolve  # noqa: E402


def replace_block(text: str, name: str, content: str) -> str:
    pat = re.compile(rf"(<!-- AUTO:{name}:BEGIN -->)(.*?)(<!-- AUTO:{name}:END -->)", re.S)
    if not pat.search(text):
        print(f"[warn] block {name} not found in README")
        return text
    return pat.sub(lambda m: m.group(1) + "\n" + content.strip() + "\n" + m.group(3), text)


def plot_curves(results: Path):
    for log in sorted((results / "train_logs").glob("*/train_log.csv")):
        df = pd.read_csv(log)
        fig, ax1 = plt.subplots(figsize=(7, 3.5))
        ax1.plot(df.epoch + 1, df.train_loss, label="train loss", color="tab:blue")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss")
        ax2 = ax1.twinx()
        v = df.dropna(subset=["val_dice"])
        ax2.plot(v.epoch + 1, v.val_dice, "o-", ms=3, label="val Dice", color="tab:orange")
        ax2.set_ylabel("val Dice (1024px)")
        ax1.set_title(f"{log.parent.name} training curve")
        fig.tight_layout()
        out = results / "figures" / f"curve_{log.parent.name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120); plt.close(fig)


def training_block(results: Path) -> str:
    lines = ["| Method | GPU | Iterations / epochs | Train time (h) | Best val | Params |", "|---|---|---|---|---|---|"]
    for meta_f in sorted((results / "train_logs").glob("*/meta.json")):
        m = load_json(meta_f)
        if "folds" in m:  # nnU-Net
            for fold, f in m["folds"].items():
                lines.append(f"| nnunet ({m['trainer']}, {fold}) | {m['env']['gpu']} | {f['epochs_logged']} epochs × 250 it | "
                             f"{f['train_time_hours']} | EMA pseudo-Dice {f['best_ema_pseudo_dice_val']:.4f} | – |")
        else:
            lines.append(f"| {m['exp_name']} | {m['env']['gpu']} | {m['iterations']} it ({m['epochs']} epochs) | "
                         f"{m['train_time_hours']} | Dice {m['best_val_dice']:.4f} (epoch {m['best_epoch']}) | "
                         f"{m['n_params'] / 1e6:.1f}M |")
    return "\n".join(lines)


def plans_block(results: Path) -> str:
    f = results / "nnunet" / "plans_2d_summary.json"
    if not f.exists():
        return "_(run scripts/04_nnunet.sh first)_"
    s = load_json(f)
    return "\n".join(["| Key | Value |", "|---|---|"] + [f"| {k} | `{v}` |" for k, v in s.items()])


def errors_block(results: Path, methods) -> str:
    out = []
    for m in methods:
        f = results / "analysis" / f"{m}_error_stats.json"
        if not f.exists():
            continue
        s = load_json(f)
        out.append(f"**{m}**\n")
        out.append("Centerline recall by vessel radius (all test images): " + ", ".join(
            f"{r['radius_bin']}: {r['recall']:.3f}" for r in s["caliber_recall_all"]))
        out.append(f"\nFP rate inside heuristic optic-disc region: {s['mean_fp_rate_in_disc']:.4f} "
                   f"vs. elsewhere in FOV: {s['mean_fp_rate_outside_disc']:.4f}\n")
        out.append("| Category | FP rate in disc | FP rate outside | isolated FP blobs / img | isolated FP area (px) / img |")
        out.append("|---|---|---|---|---|")
        for r in s["per_category"]:
            out.append(f"| {r['category']} | {r['fp_disc_rate']:.4f} | {r['fp_outside_rate']:.4f} | "
                       f"{r['isolated_fp_count']:.2f} | {r['isolated_fp_area_px']:.0f} |")
        out.append("\nLowest-Dice images: " + ", ".join(
            f"{w['case_id']} ({w['category']}, Dice {w['dice']:.3f})" for w in s["worst_cases"]) + "\n")
    return "\n".join(out) if out else "_(run scripts/06_figures.sh first)_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--primary", default=None, help="method reported in the headline (default: best mean Dice)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    results = resolve(cfg["results_dir"])
    plot_curves(results)

    readme = ROOT / args.readme
    text = readme.read_text(encoding="utf-8")
    overall_f = results / "tables" / "summary_overall.csv"
    if overall_f.exists():
        ov = pd.read_csv(overall_f)
        main_methods = ov[ov.method.isin(["unet_baseline", "nnunet"])]
        best = (ov[ov.method == args.primary] if args.primary else (main_methods if len(main_methods) else ov).nlargest(1, "dice_mean")).iloc[0]
        head = (f"**测试集（FIVES 官方 200 张）最佳结果：{best.method}，Dice = {best.dice_mean:.4f} ± {best.dice_std:.4f}，"
                f"clDice = {best.cldice_mean:.4f}**（原始 2048×2048 分辨率、视野 FOV 内计算，见下方结果表）")
        text = replace_block(text, "HEADLINE", head)
        text = replace_block(text, "RESULTS", (results / "tables" / "summary.md").read_text(encoding="utf-8"))
        text = replace_block(text, "ERRORS", errors_block(results, ov.method.tolist()))
    text = replace_block(text, "TRAINING", training_block(results))
    text = replace_block(text, "NNUNET_PLANS", plans_block(results))
    readme.write_text(text, encoding="utf-8")
    print(f"Updated {readme}")


if __name__ == "__main__":
    main()
