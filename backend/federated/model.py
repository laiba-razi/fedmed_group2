"""
FedMed - 3D U-Net (MONAI) for 4-class BraTS segmentation.
"""

import torch
from monai.networks.nets import UNet

from backend.federated.config import (
    IMAGE_SIZE,
    IN_CHANNELS,
    MODEL_CHANNELS,
    MODEL_STRIDES,
    NUM_RES_UNITS,
    OUT_CHANNELS,
    RANDOM_SEED,
)


def create_model(seed: int = RANDOM_SEED) -> torch.nn.Module:
    """3D U-Net with residual units and instance norm (MONAI defaults).

    Seeded so that every hospital and the server start from identical weights.
    """
    torch.manual_seed(seed)
    return UNet(
        spatial_dims=3,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        channels=MODEL_CHANNELS,
        strides=MODEL_STRIDES,
        num_res_units=NUM_RES_UNITS,
    )


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def head_module(model: torch.nn.Module) -> torch.nn.Module:
    """The final output block of MONAI's UNet: last up-convolution + output conv (3,897 params)."""
    return model.model[-1]


def apply_trainable(model: torch.nn.Module, mode: str = "all") -> int:
    """Freeze everything except the chosen part. Returns the number of trainable parameters."""
    if mode not in ("all", "head"):
        raise ValueError(f"trainable must be 'all' or 'head', got {mode!r}")
    for p in model.parameters():
        p.requires_grad = mode == "all"
    if mode == "head":
        for p in head_module(model).parameters():
            p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(model: torch.nn.Module, path) -> torch.nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model


if __name__ == "__main__":
    model = create_model()
    x = torch.randn(1, IN_CHANNELS, *IMAGE_SIZE)
    print(f"Input {tuple(x.shape)} -> output {tuple(model(x).shape)}")
    print(f"Parameters: {count_parameters(model):,}")
