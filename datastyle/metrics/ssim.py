"""Structural similarity metric (SSIM)."""

from __future__ import annotations

import torch


def compute_ssim(real: torch.Tensor, fake: torch.Tensor) -> dict[str, float | str]:
    """SSIM in ``[-1, 1]`` (rescaled to ``[0, 1]`` internally).

    Uses ``torchmetrics``' structural similarity implementation.
    """
    from torchmetrics.functional.image import structural_similarity_index_measure

    r = (real.clamp(-1.0, 1.0) + 1.0) / 2.0
    f = (fake.clamp(-1.0, 1.0) + 1.0) / 2.0
    value = structural_similarity_index_measure(f, r, data_range=1.0)
    return {"value": float(value), "mode": "torchmetrics"}
