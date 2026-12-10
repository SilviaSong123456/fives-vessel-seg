"""PyTorch dataset reading the resized cache written by src.data.prepare."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.transforms import augment, color_preprocess, to_chw_float
from src.utils import read_mask, read_rgb


class FivesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache_dir: Path, cfg: dict, train: bool):
        self.df = df.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.cfg = cfg
        self.train = train
        self.rng = np.random.default_rng(cfg["seed"])  # re-seeded per worker in worker_init_fn

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        rgb = read_rgb(self.cache_dir / "images" / f"{row.case_id}.png")
        mask = read_mask(self.cache_dir / "labels" / f"{row.case_id}.png")
        img = color_preprocess(rgb, self.cfg["input_mode"], self.cfg["clahe"])
        if self.train:
            img, mask = augment(img, mask, self.cfg["train"]["patch_size"], self.cfg["aug"], self.rng)
        x = to_chw_float(img)
        y = mask[None].astype(np.float32)
        return {"image": torch.from_numpy(x), "label": torch.from_numpy(y), "case_id": row.case_id}


def worker_init_fn(worker_id: int):
    info = torch.utils.data.get_worker_info()
    seed = int(torch.initial_seed() % 2**32)
    info.dataset.rng = np.random.default_rng(seed)
