"""End-to-end latency of deploy/infer.py on one 2048x2048 fundus image (onnxruntime only, no torch).

Timed: resize -> crop -> normalise -> network (+TTA) -> softmax -> upsample -> threshold. Not timed: reading the file.
Each configuration: warm-up runs, then N timed runs; median and P90 are reported.

    python deploy/benchmark.py --image <2048x2048.png> [--gpu] [--cpu-runs 5] [--gpu-runs 30]
The PyTorch / nnU-Net baseline is measured separately by deploy/benchmark_torch.py (keeps CUDA libraries of
torch and onnxruntime-gpu in separate processes).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import DEFAULT_META, DEFAULT_ONNX, VesselSegmenter  # noqa: E402


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return f"{line.split(':', 1)[1].strip()} ({os.cpu_count()} vCPU)"
    except OSError:
        pass
    return f"{platform.processor() or platform.machine()} ({os.cpu_count()} vCPU)"


def gpu_name() -> str:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        return out.stdout.strip().splitlines()[0]
    except Exception:
        return "n/a"


def time_config(name, seg, rgb, runs, warmup):
    for _ in range(warmup):
        seg.predict(rgb)
    ts = [seg.predict(rgb)[2] for _ in range(runs)]
    row = {"config": name, "provider": seg.provider, "tta": seg.use_tta, "batch_tta": seg.batch_tta,
           "runs": runs, "median_s": float(np.median(ts)), "p90_s": float(np.percentile(ts, 90))}
    print(f"{name:34s} {row['provider']:24s} median {row['median_s']:.3f}s  p90 {row['p90_s']:.3f}s  (n={runs})")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cpu-runs", type=int, default=5)
    ap.add_argument("--gpu-runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "deploy" / "benchmark_onnx.json"))
    a = ap.parse_args()

    rgb = VesselSegmenter.load_rgb(a.image)
    rows = []
    cpu = ["CPUExecutionProvider"]
    seg = VesselSegmenter(DEFAULT_ONNX, DEFAULT_META, providers=cpu, use_tta=False)
    rows.append(time_config("ORT CPU, no TTA", seg, rgb, a.cpu_runs, a.warmup))
    seg.use_tta = True
    rows.append(time_config("ORT CPU, TTA x4 (batched)", seg, rgb, a.cpu_runs, a.warmup))
    if a.gpu:
        gseg = VesselSegmenter(DEFAULT_ONNX, DEFAULT_META, providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                               use_tta=False)
        if gseg.provider != "CUDAExecutionProvider":
            print("[warn] CUDAExecutionProvider not active - onnxruntime fell back to CPU; GPU rows skipped")
        else:
            rows.append(time_config("ORT GPU, no TTA", gseg, rgb, a.gpu_runs, a.warmup))
            gseg.use_tta, gseg.batch_tta = True, False
            rows.append(time_config("ORT GPU, TTA x4 (sequential)", gseg, rgb, a.gpu_runs, a.warmup))
            gseg.batch_tta = True
            rows.append(time_config("ORT GPU, TTA x4 (batched)", gseg, rgb, a.gpu_runs, a.warmup))

    result = {"image": Path(a.image).name, "image_size": list(rgb.shape[:2]), "cpu": cpu_name(), "gpu": gpu_name(),
              "onnxruntime": ort.__version__, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
