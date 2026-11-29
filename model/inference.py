"""Load a trusted project checkpoint for read-only inference."""

from pathlib import Path

import torch
from torch import nn

from .network import GGPNet, GGPNetConfig


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return selected


def restore_model(checkpoint: dict, device: str | torch.device = "auto") -> nn.Module:
    target = resolve_device(device)
    model = GGPNet(GGPNetConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(target).eval()


def load_model(checkpoint_path: str | Path, device: str | torch.device = "auto") -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return restore_model(checkpoint, device)
