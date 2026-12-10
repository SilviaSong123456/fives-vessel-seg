"""Build results/deploy/summary.md from the deploy JSON/CSV files and put it into README (AUTO:DEPLOY block).

    python deploy/make_report.py [--docker-image-mb 1234]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report import replace_block  # noqa: E402

RES = ROOT / "results"
DEP = RES / "deploy"
METHODS = [("nnunet_pt_tta", "nnUNetv2_predict (PyTorch)", "on"), ("nnunet_onnx", "ONNX + numpy (deploy/infer.py)", "on"),
           ("nnunet_pt_notta", "nnUNetv2_predict (PyTorch)", "off"), ("nnunet_onnx_notta", "ONNX + numpy (deploy/infer.py)", "off")]


def load(p):
    return json.load(open(p, encoding="utf-8")) if Path(p).exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docker-image-mb", type=float, default=None, help="from `docker images fives-demo`")
    a = ap.parse_args()
    L = []

    # 1) consistency
    L += ["**ONNX 推理与 nnU-Net 官方推理的一致性**（测试集 200 张，在 1024×1024 网络分辨率上比较）", "",
          "| 设置 | 掩膜逐像素一致率（均值 / 最差一张） | 不一致像素 / 张 | 不一致像素占血管像素 | 概率最大绝对差 |", "|---|---|---|---|---|"]
    for m, tta in [("nnunet_onnx", "TTA 开"), ("nnunet_onnx_notta", "TTA 关")]:
        s = load(DEP / f"consistency_{m}.json")
        if s:
            L.append(f"| {tta}（{s['provider']}） | {s['pixel_agreement_mean'] * 100:.4f}% / {s['pixel_agreement_min'] * 100:.4f}% | "
                     f"{s['disagreeing_px_per_image_mean']:.1f} | {s['disagreeing_px_as_fraction_of_vessel_px'] * 100:.3f}% | "
                     f"{s['max_abs_prob_diff_max']:.2e} |")
    meta = load(ROOT / "deploy" / "models" / "preprocess.json")
    if meta:
        L += ["", f"单个 patch 的 logits：ONNX 与 PyTorch 最大绝对差 {meta['export_check_max_abs_logit_diff']:.2e}"
                  f"（`export_onnx.py` 导出时检查，checkpoint `{meta['source']['checkpoint']}`，fold {meta['source']['fold']}）。"]

    # 2) Dice with the repo's evaluation code
    rows = []
    for m, impl, tta in METHODS:
        f = RES / "metrics" / f"{m}_per_case.csv"
        if f.exists():
            d = pd.read_csv(f)
            rows.append((m, impl, tta, d))
    if rows:
        L += ["", "**测试集指标（同一套评估代码：2048 原分辨率、FOV 内）**", "",
              "| 推理实现 | 镜像 TTA | Dice | clDice | Sens | Spec |", "|---|---|---|---|---|---|"]
        for m, impl, tta, d in rows:
            L.append(f"| {impl} | {tta} | {d.dice.mean():.4f} ± {d.dice.std():.4f} | {d.cldice.mean():.4f} | "
                     f"{d.sensitivity.mean():.4f} | {d.specificity.mean():.4f} |")
        by = {m: d.set_index("case_id") for m, _, _, d in rows}
        for a_, b_ in [("nnunet_pt_tta", "nnunet_onnx"), ("nnunet_pt_notta", "nnunet_onnx_notta")]:
            if a_ in by and b_ in by:
                diff = (by[b_].dice - by[a_].dice).abs()
                L.append(f"\n{b_} vs {a_}：逐张 |ΔDice| 均值 {diff.mean():.2e}，最大 {diff.max():.2e}。")
        if "nnunet_pt_tta" in by and "nnunet_pt_notta" in by:
            dd = by["nnunet_pt_tta"].dice - by["nnunet_pt_notta"].dice
            L.append(f"镜像 TTA 带来的 Dice 变化（官方实现）：均值 {dd.mean():+.4f}，中位数 {dd.median():+.4f}。")

    # 3) latency
    on, tc = load(DEP / "benchmark_onnx.json"), load(DEP / "benchmark_torch.json")
    if on or tc:
        L += ["", "**单张 2048×2048 端到端推理耗时**（缩放→裁剪→归一化→网络→softmax→上采样→阈值，不含读图；预热后取中位数）", "",
              "| 实现 | 配置 | 硬件 | 中位数 (s) | P90 (s) | 次数 |", "|---|---|---|---|---|---|"]
        for r in (tc or {}).get("rows", []):
            hw = tc["gpu"] if "CUDA" in r["config"] else f"CPU（{tc['cpu_threads']} 线程）"
            L.append(f"| PyTorch + nnU-Net | {r['config'].replace('PyTorch nnU-Net ', '')} | {hw} | {r['median_s']:.3f} | {r['p90_s']:.3f} | {r['runs']} |")
        for r in (on or {}).get("rows", []):
            hw = on["gpu"] if r["provider"] == "CUDAExecutionProvider" else on["cpu"]
            L.append(f"| ONNX Runtime {on['onnxruntime']} | {r['config'].replace('ORT ', '')} | {hw} | {r['median_s']:.3f} | {r['p90_s']:.3f} | {r['runs']} |")
    onnx_f = ROOT / "deploy" / "models" / "fives_vessel.onnx"
    extra = []
    if onnx_f.exists():
        extra.append(f"ONNX 模型 {onnx_f.stat().st_size / 1e6:.1f} MB")
    if a.docker_image_mb:
        extra.append(f"Docker 镜像（CPU）{a.docker_image_mb:.0f} MB")
    if extra:
        L += ["", "；".join(extra) + "。"]

    md = "\n".join(L) + "\n"
    DEP.mkdir(parents=True, exist_ok=True)
    (DEP / "summary.md").write_text(md, encoding="utf-8")
    readme = ROOT / "README.md"
    readme.write_text(replace_block(readme.read_text(encoding="utf-8"), "DEPLOY", md), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
