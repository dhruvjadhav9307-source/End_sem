"""LPIPS perceptual similarity (Zhang et al., 2018)."""

from __future__ import annotations

import torch


def compute_lpips(real: torch.Tensor, fake: torch.Tensor) -> dict[str, float | str]:
    """Batchwise LPIPS between two aligned image tensors in ``[-1, 1]``.

    Uses AlexNet backbone by default. Falls back to the mean absolute
    per-pixel distance if the LPIPS model / weights can't be loaded.
    """
    try:
        import lpips  # noqa: WPS433 — optional dependency

        model = lpips.LPIPS(net="alex", verbose=False).eval()
        with torch.no_grad():
            score = model(real, fake).mean()
        return {"value": float(score), "mode": "alex"}
    except Exception:  # pragma: no cover - offline / missing weights
        with torch.no_grad():
            score = (real - fake).abs().mean()
        return {"value": float(score), "mode": "l1_fallback"}
