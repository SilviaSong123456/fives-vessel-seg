"""Export the trained nnU-Net v2 (2D) network to ONNX + write preprocess.json.

Run in the TRAINING environment (needs torch + nnunetv2 + onnx + onnxruntime), from the repo root:
    export nnUNet_compile=f
    python deploy/export_onnx.py --model-dir $nnUNet_results/Dataset501_FIVES/nnUNetTrainer_FIVES_50ep__nnUNetPlans__2d \
        --checkpoint checkpoint_best.pth

Only the network goes into ONNX. Cropping, normalisation, sliding window, Gaussian weighting and mirror TTA
live in nnU-Net's Python code and are re-implemented in deploy/infer.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("nnUNet_compile", "f")
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="<nnUNet_results>/Dataset501_FIVES/<trainer>__nnUNetPlans__2d")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--input-size", type=int, default=1024, help="resolution the nnU-Net dataset was built at")
    ap.add_argument("--out-dir", default=str(HERE / "models"))
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictor = nnUNetPredictor(device=torch.device("cpu"), perform_everything_on_device=False)
    predictor.initialize_from_trained_model_folder(a.model_dir, use_folds=(a.fold,), checkpoint_name=a.checkpoint)
    net = predictor.network
    net = getattr(net, "_orig_mod", net)                     # unwrap torch.compile if present
    net.load_state_dict(predictor.list_of_parameters[0])     # explicit: make sure trained weights are loaded
    if hasattr(net, "decoder") and hasattr(net.decoder, "deep_supervision"):
        net.decoder.deep_supervision = False                 # single full-resolution output
    net.eval()

    cfg = predictor.configuration_manager
    patch = tuple(int(p) for p in cfg.patch_size)
    n_in = len(predictor.dataset_json["channel_names"])
    torch.manual_seed(0)
    dummy = torch.randn(2, n_in, *patch)
    with torch.no_grad():
        ref = net(dummy)
    assert not isinstance(ref, (list, tuple)), "deep supervision is still on"
    print("logits shape:", tuple(ref.shape))

    onnx_path = out / "fives_vessel.onnx"
    kw = dict(opset_version=a.opset, input_names=["image"], output_names=["logits"],
              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    try:   # TorchScript-based exporter: simple and reliable for plain conv nets
        torch.onnx.export(net, (dummy,), str(onnx_path), dynamo=False, **kw)
    except Exception as e:   # newer torch may only offer the dynamo exporter (needs `pip install onnxscript`)
        print(f"[info] legacy exporter unavailable ({type(e).__name__}: {e}); trying dynamo=True")
        torch.onnx.export(net, (dummy,), str(onnx_path), dynamo=True, external_data=False, **kw)

    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": dummy.numpy()})[0]
    diff = float(np.abs(got - ref.numpy()).max())
    print(f"ONNX vs PyTorch, max |logit diff| on a random batch of 2 patches: {diff:.2e}")

    labels = predictor.dataset_json["labels"]
    meta = {
        "patch_size": list(patch),
        "input_size": a.input_size,
        "channel_names": predictor.dataset_json["channel_names"],
        "labels": labels,
        "vessel_channel": int(labels.get("vessel", 1)),
        "normalization_schemes": list(cfg.normalization_schemes),
        "use_mask_for_norm": list(cfg.use_mask_for_norm),
        "tile_step_size": 0.5,
        "mirror_axes": list(predictor.allowed_mirroring_axes or []),
        "threshold": 0.5,
        "source": {"model_dir": str(a.model_dir), "fold": a.fold, "checkpoint": a.checkpoint,
                   "torch": torch.__version__, "onnx_opset": a.opset},
        "export_check_max_abs_logit_diff": diff,
    }
    json.dump(meta, open(out / "preprocess.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k != "source"}, indent=2, ensure_ascii=False))
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) and {out / 'preprocess.json'}")


if __name__ == "__main__":
    main()
