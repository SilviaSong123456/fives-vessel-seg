"""Dice + BCE loss, optionally with soft-clDice (Shit et al., CVPR 2021)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Batch-level soft Dice on sigmoid probabilities (stable when a patch contains few vessels)."""
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    return 1.0 - (2.0 * inter + eps) / (p.sum() + target.sum() + eps)


def _soft_erode(x):
    p1 = -F.max_pool2d(-x, (3, 1), 1, (1, 0))
    p2 = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def _soft_open(x):
    return _soft_dilate(_soft_erode(x))


def soft_skeleton(x: torch.Tensor, iters: int) -> torch.Tensor:
    x1 = _soft_open(x)
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = _soft_erode(x)
        x1 = _soft_open(x)
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(logits: torch.Tensor, target: torch.Tensor, iters: int = 10, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    sp, st = soft_skeleton(p, iters), soft_skeleton(target, iters)
    tprec = ((sp * target).sum() + eps) / (sp.sum() + eps)
    tsens = ((st * p).sum() + eps) / (st.sum() + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


class SegLoss(nn.Module):
    def __init__(self, dice_weight=1.0, bce_weight=1.0, cldice_weight=0.0, cldice_iters=10):
        super().__init__()
        self.wd, self.wb, self.wc, self.iters = dice_weight, bce_weight, cldice_weight, cldice_iters
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        logits = logits.float()  # losses in fp32 even under AMP
        loss = self.wd * soft_dice_loss(logits, target) + self.wb * self.bce(logits, target)
        if self.wc > 0:
            loss = loss + self.wc * soft_cldice_loss(logits, target, self.iters)
        return loss


def build_loss(cfg: dict) -> SegLoss:
    lc = cfg["loss"]
    return SegLoss(lc["dice_weight"], lc["bce_weight"], lc.get("cldice_weight", 0.0), lc.get("cldice_iters", 10))
