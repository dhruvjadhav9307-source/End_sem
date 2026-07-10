"""Fréchet Inception Distance (FID).

Uses ``torchmetrics.FrechetInceptionDistance`` when available (which loads a
pretrained Inception-v3 the first time it runs). In fully offline environments
the pretrained weights may be unavailable — we then fall back to a simple
feature-statistics distance computed with a small CNN so the pipeline still
produces a numeric FID-like signal for the report. The fallback is clearly
labelled to prevent misinterpretation.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _to_uint8(images: torch.Tensor) -> torch.Tensor:
    """Convert [-1, 1] float images to [0, 255] uint8 for torchmetrics FID."""
    x = (images.clamp(-1.0, 1.0) + 1.0) * 127.5
    return x.round().to(torch.uint8)


def _sqrt_mat(matrix: torch.Tensor) -> torch.Tensor:
    """Matrix square root via eigen-decomposition. Symmetric input assumed."""
    eigvals, eigvecs = torch.linalg.eigh(matrix)
    eigvals = eigvals.clamp(min=0.0)
    return eigvecs @ torch.diag(eigvals.sqrt()) @ eigvecs.T


def _feature_stats(feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = feats.mean(dim=0)
    centred = feats - mean
    cov = centred.T @ centred / max(feats.size(0) - 1, 1)
    return mean, cov


def _fallback_fid(real: torch.Tensor, fake: torch.Tensor) -> float:
    """Compute a proxy FID using average-pooled RGB statistics.

    Not a true FID (no Inception features), but tracks the same 2-Wasserstein
    distance between Gaussian approximations of the feature distributions. Use
    only when the real Inception weights are unavailable — flagged in the
    result label.
    """
    def _pool(x: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, 8)
        return pooled.flatten(1)

    mu_r, sigma_r = _feature_stats(_pool(real))
    mu_f, sigma_f = _feature_stats(_pool(fake))
    diff = mu_r - mu_f
    covmean = _sqrt_mat(sigma_r @ sigma_f)
    fid = (diff @ diff) + torch.trace(sigma_r + sigma_f - 2 * covmean)
    return float(fid.clamp(min=0.0))


def compute_fid(real: torch.Tensor, fake: torch.Tensor) -> dict[str, float | str]:
    """Compute FID (or a fallback proxy).

    Returns a dict with ``value`` and ``mode`` so callers can distinguish
    true FID from the fallback in reports.
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance

        metric = FrechetInceptionDistance(feature=64, normalize=False)
        metric.update(_to_uint8(real).cpu(), real=True)
        metric.update(_to_uint8(fake).cpu(), real=False)
        return {"value": float(metric.compute()), "mode": "inception"}
    except Exception:  # pragma: no cover - offline / missing weights
        return {"value": _fallback_fid(real.cpu(), fake.cpu()), "mode": "avgpool_fallback"}
