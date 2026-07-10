"""Reusable convolutional building blocks.

Design choices follow the CycleGAN reference implementation:
  * ``InstanceNorm2d`` rather than BatchNorm — image translation performs
    better with per-sample statistics because the batch dimension is small.
  * Reflection padding on the outer convolutions to avoid boundary artefacts
    that vanilla zero-padding produces on translated images.
  * ReLU (or LeakyReLU 0.2 inside discriminators) with in-place activations
    to keep memory usage down on CPU-only demo runs.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _norm_layer(kind: str, num_features: int) -> nn.Module:
    kind = kind.lower()
    if kind == "instance":
        return nn.InstanceNorm2d(num_features, affine=True, track_running_stats=False)
    if kind == "batch":
        return nn.BatchNorm2d(num_features)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm kind: {kind}")


class ConvBlock(nn.Module):
    """Conv2d → Norm → Activation.

    Uses reflection padding by default because it removes the "border seam"
    pattern that ordinary zero-padded convolutions leave on generated images.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm: str = "instance",
        activation: str = "relu",
        use_reflection: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if use_reflection and padding > 0:
            layers.append(nn.ReflectionPad2d(padding))
            conv_padding = 0
        else:
            conv_padding = padding
        layers.append(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=conv_padding,
                bias=(norm == "none"),
            )
        )
        layers.append(_norm_layer(norm, out_channels))
        if activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif activation == "leaky":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == "tanh":
            layers.append(nn.Tanh())
        elif activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif activation != "none":
            raise ValueError(f"Unknown activation: {activation}")
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Two-layer residual block from Johnson et al. (perceptual losses paper).

    The identity skip connection stabilises gradient flow, and the pair of 3x3
    convolutions expand the effective receptive field without shrinking the
    spatial map (crucial for translation, which must preserve resolution).
    """

    def __init__(self, channels: int, norm: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(channels, channels, kernel_size=3, padding=1, norm=norm, activation="relu"),
            ConvBlock(channels, channels, kernel_size=3, padding=1, norm=norm, activation="none"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DownsampleBlock(nn.Module):
    """Strided conv (factor-2 downsample) + norm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, norm: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            _norm_layer(norm, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpsampleBlock(nn.Module):
    """Fractionally-strided (transposed) conv upsampling by factor 2.

    Transposed convolutions can produce checkerboard artefacts; an alternative
    is nearest-neighbour upsample + conv. We keep the transposed variant for
    parity with the original CycleGAN reference and rely on instance-norm
    smoothing to suppress the worst of the artefacts.
    """

    def __init__(self, in_channels: int, out_channels: int, norm: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                bias=False,
            ),
            _norm_layer(norm, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
