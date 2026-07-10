"""Feature-matching loss (pix2pixHD).

Matches intermediate discriminator activations for real and fake samples.
This gives the generator a denser gradient signal than the terminal patch
decision alone and is known to stabilise adversarial training.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class FeatureMatchingLoss(nn.Module):
    """L1 distance between intermediate discriminator activations."""

    def __init__(self) -> None:
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(
        self,
        fake_features: Sequence[torch.Tensor],
        real_features: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if len(fake_features) != len(real_features):
            raise ValueError("Feature list length mismatch between fake and real.")
        loss = fake_features[0].new_zeros(())
        for f, r in zip(fake_features, real_features):
            loss = loss + self.criterion(f, r.detach())
        return loss / max(len(fake_features), 1)
