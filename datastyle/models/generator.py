"""ResNet-style generator for CycleGAN.

Architecture (following Johnson et al. / CycleGAN):
    c7s1-K → d2K → d4K → R4K × n → u2K → uK → c7s1-3

Where ``cKsS-C`` = kernel K, stride S, output channels C, and ``dC``/``uC``
are downsampling / upsampling blocks. The final ``Tanh`` maps to ``[-1, 1]``
which matches our data normalisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import (
    ConvBlock,
    DownsampleBlock,
    ResidualBlock,
    UpsampleBlock,
)


class ResnetGenerator(nn.Module):
    """CycleGAN residual generator.

    Args:
        input_channels: number of channels in the source image (3 for RGB).
        output_channels: number of channels in the produced image.
        base_channels: width of the first conv layer; deeper stages use 2x/4x.
        n_residual_blocks: number of residual bottleneck blocks.
        use_reflection_pad: use reflection padding on the boundary convs.
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        base_channels: int = 64,
        n_residual_blocks: int = 9,
        use_reflection_pad: bool = True,
    ) -> None:
        super().__init__()

        # Initial c7s1-K — large receptive field on the input, no downsampling.
        layers: list[nn.Module] = [
            ConvBlock(
                input_channels,
                base_channels,
                kernel_size=7,
                padding=3,
                use_reflection=use_reflection_pad,
                norm="instance",
                activation="relu",
            )
        ]

        # Two downsampling stages: base_channels → 2x → 4x.
        c = base_channels
        for _ in range(2):
            layers.append(DownsampleBlock(c, c * 2))
            c *= 2

        # Residual bottleneck stack at 4x width.
        for _ in range(n_residual_blocks):
            layers.append(ResidualBlock(c))

        # Two upsampling stages, mirroring the downsampling.
        for _ in range(2):
            layers.append(UpsampleBlock(c, c // 2))
            c //= 2

        # Final c7s1-3 with Tanh to project back to image space.
        layers.append(
            ConvBlock(
                c,
                output_channels,
                kernel_size=7,
                padding=3,
                use_reflection=use_reflection_pad,
                norm="none",
                activation="tanh",
            )
        )

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
