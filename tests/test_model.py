from dataclasses import asdict

import torch

from model import GGPNet, GGPNetConfig
from model.inference import load_model


def test_forward_and_backward() -> None:
    config = GGPNetConfig(
        ms_channels=8,
        feature_channels=16,
        iterations=2,
        blocks_per_stage=2,
    )
    model = GGPNet(config)
    msi = torch.rand(1, 8, 32, 32, requires_grad=True)
    pan = torch.rand(1, 1, 32, 32)

    output = model(msi, pan)
    assert output.shape == msi.shape
    output.mean().backward()
    assert msi.grad is not None
    gradient = model.gradient_guidance.gradient_projection.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_paired_guidance_uses_same_weight_layout_and_legacy_checkpoint_defaults(tmp_path) -> None:
    settings = {"feature_channels": 4, "iterations": 1, "blocks_per_stage": 1}
    sobel = GGPNet(GGPNetConfig(**settings)).eval()
    raw = GGPNet(GGPNetConfig(**settings, guidance="raw_pan")).eval()
    raw.load_state_dict(sobel.state_dict(), strict=True)
    assert tuple(raw.state_dict()) == tuple(sobel.state_dict())

    legacy = asdict(sobel.config)
    del legacy["guidance"]
    path = tmp_path / "legacy.pt"
    torch.save({"model_config": legacy, "model_state": sobel.state_dict()}, path)
    restored = load_model(path, "cpu")
    assert not restored.training and next(restored.parameters()).device.type == "cpu"

    lms = torch.full((1, 8, 6, 6), 0.3)
    pan = torch.arange(36, dtype=torch.float32).reshape(1, 1, 6, 6) / 36
    with torch.inference_mode():
        assert not torch.allclose(raw(lms, pan), sobel(lms, pan))
        torch.testing.assert_close(restored(lms, pan), sobel(lms, pan))
