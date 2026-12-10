"""Check that deploy/infer.py (ONNX + numpy) reproduces nnUNetv2_predict on the FIVES test set.

For every test image the RAW 2048x2048 PNG goes through VesselSegmenter (resize -> crop -> z-score ->
sliding window -> softmax) and the 1024x1024 vessel probability is compared with the probability map
written by `nnUNetv2_predict --save_probabilities` for the same case:
    * max / mean |p_onnx - p_official|
    * pixel agreement of the thresholded masks (p >= 0.5)
The ONNX probabilities are also saved in the repo's prediction format (<OUTPUT_DIR>/preds/<method>/<case>.npz)
so that src.eval.evaluate can compute Dice etc. exactly like for the other methods.

Run from the repo root:
    python deploy/check_consistency.py --official outputs/nnunet_pred_test --tta --method nnunet_onnx --gpu
    python deploy/check_consistency.py --official outputs/nnunet_pred_notta --no-tta --method nnunet_onnx_notta --gpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from infer import DEFAULT_META, DEFAULT_ONNX, VesselSegmenter  # noqa: E402
from src.utils import load_config, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True, help="nnUNetv2_predict output dir with FIVES_xxxx.npz probabilities")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tta", action="store_true")
    g.add_argument("--no-tta", action="store_true")
    ap.add_argument("--method", required=True, help="name for <OUTPUT_DIR>/preds/<method>/")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test cases (0 = all 200)")
    ap.add_argument("--onnx", default=str(DEFAULT_ONNX))
    ap.add_argument("--meta", default=str(DEFAULT_META))
    a = ap.parse_args()

    cfg = load_config("configs/nnunet.yaml")
    raw_root = resolve(cfg["raw_root"])
    split = pd.read_csv(resolve(cfg["split_csv"])).set_index("case_id")
    mp = pd.read_csv(resolve(cfg["split_csv"]).parent / "nnunet_case_mapping.csv")
    mp = mp[mp.split == "test"].reset_index(drop=True)
    if a.limit:
        mp = mp.head(a.limit)
    out_dir = resolve(cfg["output_dir"]) / "preds" / a.method
    out_dir.mkdir(parents=True, exist_ok=True)

    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else ["CPUExecutionProvider"]
    seg = VesselSegmenter(a.onnx, a.meta, providers=prov, use_tta=a.tta)
    print(f"provider: {seg.provider} | TTA: {a.tta} | cases: {len(mp)}")

    rows, t0 = [], time.time()
    for i, r in enumerate(mp.itertuples(), 1):
        rgb = seg.load_rgb(raw_root / split.loc[r.case_id, "image"])
        p_onnx = seg.predict_prob_lowres(rgb)
        p_off = np.squeeze(np.load(Path(a.official) / f"{r.nnunet_id}.npz")["probabilities"][seg.vessel_channel]).astype(np.float32)
        if p_off.shape != p_onnx.shape:
            raise ValueError(f"{r.case_id}: official {p_off.shape} vs onnx {p_onnx.shape}")
        d = np.abs(p_onnx - p_off)
        m_onnx, m_off = p_onnx >= 0.5, p_off >= 0.5
        rows.append({"case_id": r.case_id, "category": r.category,
                     "max_abs_prob_diff": float(d.max()), "mean_abs_prob_diff": float(d.mean()),
                     "pixel_agreement": float((m_onnx == m_off).mean()),
                     "n_disagree_px": int((m_onnx != m_off).sum()),
                     "vessel_px_official": int(m_off.sum())})
        np.savez_compressed(out_dir / f"{r.case_id}.npz", prob=p_onnx.astype(np.float16))
        if i % 20 == 0 or i == len(mp):
            print(f"{i}/{len(mp)}  ({(time.time() - t0) / i:.2f}s/img)")

    df = pd.DataFrame(rows)
    res = resolve(cfg["results_dir"]) / "deploy"
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / f"consistency_{a.method}.csv", index=False, float_format="%.6g")
    summary = {
        "method": a.method, "tta": a.tta, "provider": seg.provider, "n_cases": len(df),
        "pixel_agreement_mean": float(df.pixel_agreement.mean()),
        "pixel_agreement_min": float(df.pixel_agreement.min()),
        "disagreeing_px_per_image_mean": float(df.n_disagree_px.mean()),
        "disagreeing_px_as_fraction_of_vessel_px": float(df.n_disagree_px.sum() / max(df.vessel_px_official.sum(), 1)),
        "max_abs_prob_diff_max": float(df.max_abs_prob_diff.max()),
        "mean_abs_prob_diff_mean": float(df.mean_abs_prob_diff.mean()),
        "note": "compared at the 1024x1024 network resolution; official = nnUNetv2_predict (PyTorch, fp16 autocast on GPU)",
    }
    json.dump(summary, open(res / f"consistency_{a.method}.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
