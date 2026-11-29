import torch
from torch import nn
import torch.nn.functional as F


class SobelGradient(nn.Module):
    """Extract per-channel Sobel gradient magnitude."""

    def __init__(self) -> None:
        super().__init__()
        kernel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        kernel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("kernel_x", kernel_x)
        self.register_buffer("kernel_y", kernel_y)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        channels = image.shape[1]
        kernel_x = self.kernel_x.expand(channels, 1, 3, 3)
        kernel_y = self.kernel_y.expand(channels, 1, 3, 3)
        grad_x = F.conv2d(image, kernel_x, padding=1, groups=channels)
        grad_y = F.conv2d(image, kernel_y, padding=1, groups=channels)
        return torch.sqrt(grad_x.square() + grad_y.square() + 1e-12)


class MultiReceptiveFieldResidualBlock(nn.Module):
    """Fuse local 3x3 and dilated 5x5-equivalent receptive fields."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("channels must be even")
        branch_channels = channels // 2
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, branch_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.context_branch = nn.Sequential(
            nn.Conv2d(
                channels,
                branch_channels,
                3,
                padding=2,
                dilation=2,
            ),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Conv2d(channels, channels, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        local = self.local_branch(features)
        context = self.context_branch(features)
        fused = self.fusion(torch.cat((local, context), dim=1))
        return fused + features


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features * self.attention(features)


class GradientGuidance(nn.Module):
    """Project one-channel PAN gradients into the feature space."""

    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.gradient_projection = nn.Conv2d(1, feature_channels, 3, padding=1)
        self.attention = ChannelAttention(feature_channels)

    def forward(
        self,
        features: torch.Tensor,
        pan_gradient: torch.Tensor,
    ) -> torch.Tensor:
        guided = features + self.gradient_projection(pan_gradient)
        return guided + self.attention(guided)
