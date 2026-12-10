"""Glue between this repo and nnU-Net v2 (does not import nnunetv2 itself).

Sub-commands:
  convert       cached 1024px PNGs -> nnUNet_raw/Dataset501_FIVES (imagesTr/labelsTr/imagesTs, dataset.json)
  splits        write splits_final.json so fold 0 == our fixed train/val split (or stratified 5-fold)
  dump-plans    save the 2D configuration nnU-Net chose to results/nnunet/
  export-preds  nnU-Net softmax .npz -> <output_dir>/preds/nnunet/<case_id>.npz (key `prob`, vessel class)
  train-meta    parse nnU-Net training logs -> results/train_logs/nnunet/meta.json (epochs, time, GPU)
  install-trainer  add nnUNetTrainer_FIVES_<N>ep (N epochs, checkpoint every 5 epochs) to the nnunetv2 package
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.utils import env_info, load_config, load_json, read_mask, resolve, save_json


def _paths(cfg):
    ds = cfg["dataset_name"]
    return (resolve(cfg["nnunet_raw"]) / ds, resolve(cfg["nnunet_preprocessed"]) / ds,
            resolve(cfg["nnunet_results"]) / ds)


def _mapping_path(cfg) -> Path:
    return resolve(cfg["split_csv"]).parent / "nnunet_case_mapping.csv"


def convert(cfg):
    raw_ds, _, _ = _paths(cfg)
    df = pd.read_csv(resolve(cfg["split_csv"]))
    cache = resolve(cfg["cache_root"]) / str(cfg["image_size"])
    for sub in ["imagesTr", "labelsTr", "imagesTs"]:
        (raw_ds / sub).mkdir(parents=True, exist_ok=True)
    df = df.sort_values("case_id", key=lambda s: s.map(lambda c: (c.split("_")[0], int(re.findall(r"\d+", c)[0]) if re.findall(r"\d+", c) else 0, c)))
    df = df.reset_index(drop=True)
    df["nnunet_id"] = [f"FIVES_{i + 1:04d}" for i in range(len(df))]
    n_tr = 0
    for r in df.itertuples():
        src_img = cache / "images" / f"{r.case_id}.png"
        if r.split == "test":
            shutil.copyfile(src_img, raw_ds / "imagesTs" / f"{r.nnunet_id}_0000.png")
        else:
            # one RGB PNG holds all three channels (nnU-Net NaturalImage2DIO), labels must be 0/1
            shutil.copyfile(src_img, raw_ds / "imagesTr" / f"{r.nnunet_id}_0000.png")
            m = read_mask(cache / "labels" / f"{r.case_id}.png")
            cv2.imwrite(str(raw_ds / "labelsTr" / f"{r.nnunet_id}.png"), m.astype(np.uint8))
            n_tr += 1
    dataset_json = {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "vessel": 1},
        "numTraining": n_tr,
        "file_ending": ".png",
        "name": "FIVES",
        "reference": "Jin et al., Sci Data 9, 475 (2022), doi:10.1038/s41597-022-01564-3",
        "description": f"FIVES resized to {cfg['image_size']}x{cfg['image_size']}; train+val in imagesTr, official test in imagesTs",
    }
    with open(raw_ds / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)
    df[["case_id", "nnunet_id", "split", "category"]].to_csv(_mapping_path(cfg), index=False)
    print(f"Wrote {raw_ds} ({n_tr} training cases, {(df.split == 'test').sum()} test cases)")


def splits(cfg):
    _, pre_ds, _ = _paths(cfg)
    mp = pd.read_csv(_mapping_path(cfg))
    tr = mp[mp.split != "test"].reset_index(drop=True)
    if int(cfg.get("kfold", 1)) <= 1:
        folds = [{"train": tr[tr.split == "train"].nnunet_id.tolist(), "val": tr[tr.split == "val"].nnunet_id.tolist()}]
    else:
        skf = StratifiedKFold(n_splits=int(cfg["kfold"]), shuffle=True, random_state=cfg["seed"])
        folds = [{"train": tr.nnunet_id[a].tolist(), "val": tr.nnunet_id[b].tolist()}
                 for a, b in skf.split(tr.nnunet_id, tr.category)]
    pre_ds.mkdir(parents=True, exist_ok=True)
    with open(pre_ds / "splits_final.json", "w") as f:
        json.dump(folds, f, indent=2)
    print(f"Wrote {pre_ds / 'splits_final.json'}: " + ", ".join(f"fold{i} {len(s['train'])}/{len(s['val'])}" for i, s in enumerate(folds)))


def dump_plans(cfg):
    _, pre_ds, _ = _paths(cfg)
    plans = load_json(pre_ds / "nnUNetPlans.json")
    c = plans["configurations"][cfg["configuration"]]
    arch = c.get("architecture", {})
    kw = arch.get("arch_kwargs", {})
    summary = {
        "configuration": cfg["configuration"],
        "patch_size": c.get("patch_size"),
        "batch_size": c.get("batch_size"),
        "median_image_size_in_voxels": c.get("median_image_size_in_voxels"),
        "spacing": c.get("spacing"),
        "normalization_schemes": c.get("normalization_schemes"),
        "network_class": arch.get("network_class_name", c.get("UNet_class_name")),
        "n_stages": kw.get("n_stages"),
        "features_per_stage": kw.get("features_per_stage", c.get("unet_max_num_features")),
        "strides": kw.get("strides", c.get("pool_op_kernel_sizes")),
        "kernel_sizes": kw.get("kernel_sizes", c.get("conv_kernel_sizes")),
        "n_conv_per_stage": kw.get("n_conv_per_stage", c.get("n_conv_per_stage_encoder")),
        "trainer": cfg["trainer"],
    }
    out = resolve(cfg["results_dir"]) / "nnunet"
    save_json(summary, out / "plans_2d_summary.json")
    save_json(c, out / "plans_2d_full.json")
    print(json.dumps(summary, indent=2))


def export_preds(cfg, pred_dir: Path):
    mp = pd.read_csv(_mapping_path(cfg))
    mp = mp[mp.split == "test"]
    out = resolve(cfg["output_dir"]) / "preds" / cfg["exp_name"]
    out.mkdir(parents=True, exist_ok=True)
    for r in mp.itertuples():
        f = pred_dir / f"{r.nnunet_id}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing - run nnUNetv2_predict with --save_probabilities")
        p = np.load(f)["probabilities"]          # (n_classes, 1, H, W) for 2D natural images
        prob = np.squeeze(p[1]).astype(np.float16)
        np.savez_compressed(out / f"{r.case_id}.npz", prob=prob)
    print(f"Exported {len(mp)} probability maps to {out}")


def install_trainer(epochs: int, save_every: int) -> str:
    """Write a trainer variant into the installed nnunetv2 package (that is where nnU-Net looks for trainers).

    Same as nnUNetTrainer except num_epochs and save_every. The stock variants (e.g. nnUNetTrainer_50epochs)
    only write checkpoint_latest.pth every 50 epochs, so a Colab disconnect would lose the whole run.
    The constructor signature is copied from the installed nnUNetTrainer because it differs between versions.
    """
    import inspect

    import nnunetv2.training.nnUNetTrainer as pkg
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    params = list(inspect.signature(nnUNetTrainer.__init__).parameters.values())[1:]
    sig, call = [], []
    for p in params:
        if p.name == "device":
            sig.append("device=torch.device('cuda')")
        elif p.default is inspect.Parameter.empty:
            sig.append(p.name)
        else:
            sig.append(f"{p.name}={p.default!r}")
        call.append(p.name)
    name = f"nnUNetTrainer_FIVES_{epochs}ep"
    src = (
        "import torch\n"
        "from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\n"
        f"class {name}(nnUNetTrainer):\n"
        f"    def __init__(self, {', '.join(sig)}):\n"
        f"        super().__init__({', '.join(call)})\n"
        f"        self.num_epochs = {epochs}\n"
        f"        self.save_every = {save_every}\n"
    )
    target = Path(pkg.__file__).parent / f"{name}.py"
    target.write_text(src)
    print(f"Installed {name} -> {target}")
    return name


def train_meta(cfg):
    _, _, res_ds = _paths(cfg)
    run_dir = res_ds / f"{cfg['trainer']}__nnUNetPlans__{cfg['configuration']}"
    folds = {}
    for fold_dir in sorted(run_dir.glob("fold_*")):
        times, epochs, ema = [], 0, None
        for log in sorted(glob.glob(str(fold_dir / "training_log_*.txt"))):
            txt = open(log, encoding="utf-8", errors="ignore").read()
            times += [float(x) for x in re.findall(r"Epoch time: ([\d.]+) s", txt)]
            ep = re.findall(r"Epoch (\d+)\s*$", txt, flags=re.M)
            if ep:
                epochs = max(epochs, int(ep[-1]) + 1)
            e = re.findall(r"Yayy! New best EMA pseudo Dice: ([\d.]+)", txt)
            if e:
                ema = float(e[-1])
        folds[fold_dir.name] = {"epochs_logged": epochs, "train_time_hours": round(sum(times) / 3600, 3),
                                "mean_epoch_time_s": round(float(np.mean(times)), 1) if times else None,
                                "best_ema_pseudo_dice_val": ema}
    save_json({"trainer": cfg["trainer"], "configuration": cfg["configuration"], "folds": folds, "env": env_info()},
              resolve(cfg["results_dir"]) / "train_logs" / "nnunet" / "meta.json")
    print(json.dumps(folds, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "splits", "dump-plans", "export-preds", "train-meta", "install-trainer"])
    ap.add_argument("--config", default="configs/nnunet.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.cmd == "install-trainer":
        install_trainer(args.epochs, args.save_every)
    elif args.cmd == "convert":
        convert(cfg)
    elif args.cmd == "splits":
        splits(cfg)
    elif args.cmd == "dump-plans":
        dump_plans(cfg)
    elif args.cmd == "export-preds":
        export_preds(cfg, Path(args.pred_dir))
    elif args.cmd == "train-meta":
        train_meta(cfg)


if __name__ == "__main__":
    main()
