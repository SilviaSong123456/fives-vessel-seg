"""MONAI 2D U-Net factory."""
from __future__ import annotations

from monai.networks.nets import UNet

from src.data.transforms import in_channels


def build_model(cfg: dict):
    m = cfg["model"]
    return UNet(
        spatial_dims=2,
        in_channels=in_channels(cfg["input_mode"]),
        out_channels=1,                       # one logit per pixel (vessel vs background)
        channels=tuple(m["channels"]),
        strides=tuple(m["strides"]),
        num_res_units=m["num_res_units"],
        dropout=m.get("dropout", 0.0),
        norm="INSTANCE",
    )
