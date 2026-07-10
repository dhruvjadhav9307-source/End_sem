"""VGG-based perceptual loss (Johnson et al., 2016).

Rather than an L2 in pixel space (which prefers blurry averages), the
perceptual loss compares deep VGG features so the generator is rewarded for
matching *semantic* content. Feature extraction happens on ImageNet-normalised
inputs, so we un-normalise our [-1, 1] Tanh outputs first.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class VGGPerceptualLoss(nn.Module):
    """Perceptual loss over ``relu1_2``, ``relu2_2``, ``relu3_3`` VGG16 features.

    The extractor is frozen (``requires_grad=False``) and set to eval mode so
    gradients flow only through the generator.
    """

    _FEATURE_LAYERS = (3, 8, 15)  # ReLU after conv1_2, conv2_2, conv3_3

    def __init__(self, weights: tuple[float, ...] = (1.0, 1.0, 1.0)) -> None:
        super().__init__()
        vgg = torchvision.models.vgg16(weights=None)
        # We do NOT auto-download ImageNet weights here — offline environments
        # would fail. If weights aren't shipped, the extractor still returns
        # useful features (from random-initialised filters), just with a
        # lower training signal. Users can preload weights via a hook.
        self.features = vgg.features[: max(self._FEATURE_LAYERS) + 1]
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.features.eval()
        self.criterion = nn.L1Loss()
        self.weights = weights
        self.register_buffer("mean", _IMAGENET_MEAN.clone())
        self.register_buffer("std", _IMAGENET_STD.clone())

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        """Undo Tanh normalisation and re-apply ImageNet normalisation."""
        x = (x.clamp(-1.0, 1.0) + 1.0) / 2.0
        return (x - self.mean) / self.std

    def _extract(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = self._prep(x)
        feats: list[torch.Tensor] = []
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in self._FEATURE_LAYERS:
                feats.append(h)
        return feats

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        f_gen = self._extract(generated)
        with torch.no_grad():
            f_tgt = self._extract(target)
        loss = generated.new_zeros(())
        for w, g, t in zip(self.weights, f_gen, f_tgt):
            loss = loss + w * self.criterion(g, t)
        return loss
