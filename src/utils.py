"""Shared helpers: config loading, seeding, image IO, FOV mask, environment info."""
from __future__ import annotations

import copy
import json
import os
import platform
import random
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CATEGORY_MAP = {"N": "Normal", "A": "AMD", "D": "DR", "G": "Glaucoma"}
CATEGORIES = ["Normal", "AMD", "DR", "Glaucoma"]

# --------------------------------------------------------------------------- config

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value):
    """Expand ${VAR} and ${VAR:-default} inside strings (recursively)."""
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_by_dotted(cfg: dict, key: str, value):
    cur = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML with optional `_base_` inheritance, env-var expansion and `a.b=value` overrides."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set_by_dotted(cfg, k.strip(), yaml.safe_load(v))
    return _expand_env(cfg)


def resolve(p: str | Path) -> Path:
    """Relative paths in configs are relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------- seeding

def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
    except ImportError:
        pass


# --------------------------------------------------------------------------- image IO

def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: str | Path, rgb: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def read_mask(path: str | Path) -> np.ndarray:
    """Read a vessel mask as uint8 {0,1}. Handles 0/1, 0/255, RGB(A) and palette PNGs."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if m.ndim == 3:
        m = m[..., :3].max(axis=2)
    thr = 127 if m.max() > 1 else 0
    return (m > thr).astype(np.uint8)


def fov_mask(rgb: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Estimate the circular field of view (FIVES ships no FOV masks).

    Pixels whose brightest channel exceeds `thresh` after a median blur, cleaned
    with morphology, largest connected component kept and holes filled.
    Falls back to an all-ones mask if the estimate looks implausible.
    """
    h, w = rgb.shape[:2]
    v = cv2.medianBlur(rgb.max(axis=2).astype(np.uint8), 5)
    m = (v > thresh).astype(np.uint8)
    k = max(3, (min(h, w) // 100) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.ones((h, w), np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == largest).astype(np.uint8)
    # fill holes: flood fill background from the border
    inv = (1 - m).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])).tolist())
    holes = np.isin(lab2, [i for i in range(1, n2) if i not in border])
    m[holes] = 1
    if m.mean() < 0.2:
        return np.ones((h, w), np.uint8)
    return m


# --------------------------------------------------------------------------- environment

def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "cpu"


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "gpu": gpu_name()}
    from importlib import metadata

    for mod in ["torch", "monai", "nnunetv2", "numpy", "opencv-python", "scikit-image"]:
        try:
            info[mod] = metadata.version(mod)
        except metadata.PackageNotFoundError:
            info[mod] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    except ImportError:
        pass
    return info


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
