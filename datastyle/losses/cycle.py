"""Cycle-consistency and identity losses (Zhu et al., 2017).

Cycle consistency:
    L_cyc = ||F(G(x)) - x||_1 + ||G(F(y)) - y||_1
It enforces that translating x → G(x) → F(G(x)) recovers the original x, and
symmetrically for y. Without it the generator would be free to hallucinate a
plausible-but-arbitrary output for each input, so the mapping would not be
one-to-one.

Identity loss (optional, but often stabilising):
    L_id = ||G(y) - y||_1 + ||F(x) - x||_1
It penalises the generator for altering an image that already lives in the
target domain — a strong regulariser for colour preservation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CycleConsistencyLoss(nn.Module):
    """L1 cycle-consistency reconstruction loss."""

    def __init__(self, criterion: str = "l1") -> None:
        super().__init__()
        self.loss = nn.L1Loss() if criterion.lower() == "l1" else nn.MSELoss()

    def forward(self, reconstructed: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        return self.loss(reconstructed, real)


class IdentityLoss(nn.Module):
    """L1 loss between a real image and its self-translation."""

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, translated: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        return self.loss(translated, real)
