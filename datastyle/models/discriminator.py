"""PatchGAN discriminator.

Rather than classifying an image as "real" or "fake" globally, PatchGAN
outputs a small NxN grid of real/fake decisions — each covering a receptive
field of ~70x70 pixels of the input. This encourages sharper local textures
(exactly what image translation needs) and provides a denser supervisory
signal than a scalar decision.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN (Isola et al., Pix2Pix / CycleGAN).

    Layers:
        Conv(4x4, s=2)  → 64  → LeakyReLU
        Conv(4x4, s=2)  → 128 → InstanceNorm → LeakyReLU
        Conv(4x4, s=2)  → 256 → InstanceNorm → LeakyReLU
        Conv(4x4, s=1)  → 512 → InstanceNorm → LeakyReLU
        Conv(4x4, s=1)  →   1
    """

    def __init__(
        self,
        input_channels: int = 3,
        base_channels: int = 64,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        kw = 4
        pad = 1
        layers: list[nn.Module] = [
            nn.Conv2d(input_channels, base_channels, kernel_size=kw, stride=2, padding=pad),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        c_in = base_channels
        c_out = base_channels
        for n in range(1, n_layers):
            c_in = c_out
            c_out = min(base_channels * (2 ** n), 512)
            layers.extend(
                [
                    nn.Conv2d(c_in, c_out, kernel_size=kw, stride=2, padding=pad, bias=False),
                    nn.InstanceNorm2d(c_out, affine=True, track_running_stats=False),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )

        # One more layer with stride 1 (widens the receptive field to ~70).
        c_in = c_out
        c_out = min(base_channels * (2 ** n_layers), 512)
        layers.extend(
            [
                nn.Conv2d(c_in, c_out, kernel_size=kw, stride=1, padding=pad, bias=False),
                nn.InstanceNorm2d(c_out, affine=True, track_running_stats=False),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c_out, 1, kernel_size=kw, stride=1, padding=pad),
            ]
        )

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the raw NxN patch-decision map (no sigmoid — losses handle that)."""
        return self.model(x)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Expose intermediate feature maps for feature-matching losses."""
        feats: list[torch.Tensor] = []
        h = x
        for layer in self.model:
            h = layer(h)
            if isinstance(layer, nn.LeakyReLU):
                feats.append(h)
        return feats
