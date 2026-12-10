"""Train the MONAI U-Net baseline (or an ablation config). Resumes automatically from last.pt.

Usage:
    python -m src.train --config configs/unet_baseline.yaml [--set train.epochs=2 exp_name=smoke]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FivesDataset, worker_init_fn
from src.inference import predict_prob
from src.losses import build_loss
from src.models.unet import build_model
from src.utils import env_info, load_config, resolve, save_json, seed_everything


def lr_lambda_factory(warmup: int, total: int, min_ratio: float):
    def f(epoch: int):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        t = (epoch - warmup) / max(1, total - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return f


@torch.no_grad()
def validate(model, loader, cfg, device) -> float:
    """Mean per-image Dice at the working resolution, threshold 0.5 (used only for model selection)."""
    model.eval()
    thr = cfg["infer"]["threshold"]
    dices = []
    for b in loader:
        x, y = b["image"].to(device), b["label"].to(device)
        pred = (predict_prob(model, x, cfg) >= thr).float()
        inter = (pred * y).sum(dim=(1, 2, 3))
        denom = pred.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
        dices += (2 * inter / denom.clamp(min=1)).tolist()
    return float(sum(dices) / len(dices))


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    tc = cfg["train"]
    seed_everything(cfg["seed"], tc.get("deterministic", False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[warn] CUDA not available - training on CPU will be extremely slow.")

    out_dir = resolve(cfg["output_dir"]) / "checkpoints" / cfg["exp_name"]
    log_dir = resolve(cfg["results_dir"]) / "train_logs" / cfg["exp_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(resolve(cfg["split_csv"]))
    cache_dir = resolve(cfg["cache_root"]) / str(cfg["image_size"])
    train_ds = FivesDataset(df[df.split == "train"], cache_dir, cfg, train=True)
    val_ds = FivesDataset(df[df.split == "val"], cache_dir, cfg, train=False)
    g = torch.Generator().manual_seed(cfg["seed"])
    nw = tc["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, num_workers=nw,
                              pin_memory=True, drop_last=True, worker_init_fn=worker_init_fn,
                              generator=g, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=nw, pin_memory=True)
    print(f"train {len(train_ds)} | val {len(val_ds)} | iters/epoch {len(train_loader)}")

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = build_loss(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(tc["warmup_epochs"], tc["epochs"], tc["min_lr_ratio"]))
    amp = tc["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, best, best_epoch, elapsed = 0, -1.0, -1, 0.0
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if last_path.exists() and not args.no_resume:
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_epoch, best, best_epoch, elapsed = st["epoch"] + 1, st["best"], st["best_epoch"], st["elapsed"]
        print(f"Resumed from epoch {start_epoch} (best val Dice {best:.4f} @ {best_epoch})")
        if start_epoch >= tc["epochs"]:
            print("Training already finished.")

    log_path = log_dir / "train_log.csv"
    new_log = not log_path.exists() or start_epoch == 0
    log_f = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(log_f)
    if new_log:
        writer.writerow(["epoch", "train_loss", "val_dice", "lr", "epoch_time_s"])

    for epoch in range(start_epoch, tc["epochs"]):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for b in train_loader:
            x, y = b["image"].to(device, non_blocking=True), b["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tot += loss.item(); n += 1
        lr = opt.param_groups[0]["lr"]
        sched.step()

        val_dice = float("nan")
        if (epoch + 1) % tc["val_every"] == 0 or epoch + 1 == tc["epochs"]:
            val_dice = validate(model, val_loader, cfg, device)
            if val_dice > best:
                best, best_epoch = val_dice, epoch
                atomic_save({"model": model.state_dict(), "epoch": epoch, "val_dice": val_dice, "config": cfg}, best_path)
        dt = time.time() - t0
        elapsed += dt
        writer.writerow([epoch, f"{tot / max(n, 1):.5f}", f"{val_dice:.5f}", f"{lr:.3e}", f"{dt:.1f}"])
        log_f.flush()
        print(f"epoch {epoch + 1}/{tc['epochs']} loss {tot / max(n, 1):.4f} val_dice {val_dice:.4f} "
              f"best {best:.4f}@{best_epoch + 1} lr {lr:.2e} {dt:.0f}s")
        # full resume state (~80 MB): written every `ckpt_every` epochs to keep Google Drive uploads small
        if (epoch + 1) % tc.get("ckpt_every", 10) == 0 or epoch + 1 == tc["epochs"]:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                         "elapsed": elapsed}, last_path)
    log_f.close()

    save_json({
        "exp_name": cfg["exp_name"],
        "best_val_dice": best, "best_epoch": best_epoch + 1, "epochs": tc["epochs"],
        "iterations": tc["epochs"] * len(train_loader),
        "train_time_hours": round(elapsed / 3600, 3),
        "n_params": n_params,
        "env": env_info(),
        "config": cfg,
    }, log_dir / "meta.json")
    print(f"Done. best val Dice {best:.4f} at epoch {best_epoch + 1}; checkpoint {best_path}")


if __name__ == "__main__":
    main()
