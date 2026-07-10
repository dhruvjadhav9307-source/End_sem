"""Device resolution helpers."""

from __future__ import annotations

import torch


def resolve_device(preference: str = "auto") -> torch.device:
    """Pick a torch device from a user preference string.

    ``"auto"`` returns CUDA when available, otherwise CPU. ``"cuda"`` and
    ``"cpu"`` are respected verbatim (with a warning downgrade if CUDA is
    unavailable but requested).
    """
    preference = (preference or "auto").lower()
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            print("[device] CUDA requested but unavailable — falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
