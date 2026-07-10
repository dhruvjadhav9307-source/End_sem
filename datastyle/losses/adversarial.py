"""Adversarial loss variants.

Two common choices:
    * **vanilla** — binary cross-entropy on a sigmoid discriminator output.
      Matches the original GAN paper.
    * **lsgan**   — mean-squared error on raw discriminator outputs.
      Introduced by Mao et al. 2017 and adopted by CycleGAN because it
      produces smoother gradients and dampens mode collapse.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """Unified adversarial loss over LSGAN and vanilla variants.

    ``real_label`` and ``fake_label`` are broadcast to the discriminator's
    output shape at call time so this works for both scalar and PatchGAN
    outputs.
    """

    def __init__(self, mode: str = "lsgan", real_label: float = 1.0, fake_label: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("real_label", torch.tensor(real_label))
        self.register_buffer("fake_label", torch.tensor(fake_label))
        mode = mode.lower()
        if mode == "lsgan":
            self.loss: nn.Module = nn.MSELoss()
        elif mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unknown GAN mode: {mode}")
        self.mode = mode

    def _target(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        label = self.real_label if target_is_real else self.fake_label
        return label.expand_as(prediction)

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        return self.loss(prediction, self._target(prediction, target_is_real))
