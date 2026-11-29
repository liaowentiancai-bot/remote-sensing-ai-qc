from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from .blocks import (
    GradientGuidance,
    MultiReceptiveFieldResidualBlock,
    SobelGradient,
)


@dataclass(frozen=True)
class GGPNetConfig:
    ms_channels: int = 8
    feature_channels: int = 64
    iterations: int = 4
    blocks_per_stage: int = 4
    guidance: Literal["sobel", "raw_pan"] = "sobel"

    def __post_init__(self) -> None:
        if self.guidance not in {"sobel", "raw_pan"}:
            raise ValueError("guidance must be sobel or raw_pan")


class GGPNet(nn.Module):
    """Cascaded multi-receptive-field pansharpening network."""

    def __init__(self, config: GGPNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or GGPNetConfig()
        channels = self.config.feature_channels

        self.input_projection = nn.Conv2d(
            self.config.ms_channels + 1,
            channels,
            3,
            padding=1,
        )
        self.gradient_extractor = SobelGradient()
        self.gradient_guidance = GradientGuidance(channels)

        self.input_gate = self._gate(channels, nn.Sigmoid())
        self.forget_gate = self._gate(channels, nn.Sigmoid())
        self.candidate_gate = self._gate(channels, nn.Tanh())
        self.output_gate = self._gate(channels, nn.Sigmoid())

        self.refinement = nn.Sequential(
            *[
                MultiReceptiveFieldResidualBlock(channels)
                for _ in range(self.config.blocks_per_stage)
            ]
        )
        self.output_projection = nn.Conv2d(
            channels,
            self.config.ms_channels,
            3,
            padding=1,
        )

    @staticmethod
    def _gate(channels: int, activation: nn.Module) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            activation,
        )

    def forward(
        self,
        msi: torch.Tensor,
        pan: torch.Tensor,
    ) -> torch.Tensor:
        if msi.ndim != 4 or pan.ndim != 4:
            raise ValueError("msi and pan must be NCHW tensors")
        if msi.shape[0] != pan.shape[0] or msi.shape[2:] != pan.shape[2:]:
            raise ValueError("msi and pan batch/spatial dimensions must match")
        if msi.shape[1] != self.config.ms_channels or pan.shape[1] != 1:
            raise ValueError("unexpected MSI or PAN channel count")

        features = self.input_projection(torch.cat((msi, pan), dim=1))
        guidance = self.gradient_extractor(pan) if self.config.guidance == "sobel" else pan
        hidden = torch.zeros_like(features)
        cell = torch.zeros_like(features)

        for _ in range(self.config.iterations):
            combined = torch.cat((features, hidden), dim=1)
            input_gate = self.input_gate(combined)
            forget_gate = self.forget_gate(combined)
            candidate = self.candidate_gate(combined)
            output_gate = self.output_gate(combined)

            cell = forget_gate * cell + input_gate * candidate
            hidden = output_gate * torch.tanh(cell)
            hidden = self.gradient_guidance(hidden, guidance)
            hidden = self.refinement(hidden)

        residual = self.output_projection(hidden)
        return residual + msi
