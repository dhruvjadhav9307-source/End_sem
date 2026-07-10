"""Inference-time and memory measurement helpers."""

from __future__ import annotations

import time
from typing import Callable

import torch


def measure_inference(
    forward: Callable[[torch.Tensor], torch.Tensor],
    sample_input: torch.Tensor,
    n_warmup: int = 3,
    n_repeat: int = 10,
) -> dict[str, float]:
    """Average inference time (ms) and peak memory (MiB) for a forward function.

    Runs ``n_warmup`` untimed passes to prime kernels, then averages ``n_repeat``
    timed passes. On CUDA we synchronise around each pass; on CPU we simply
    use wall-clock time.
    """
    is_cuda = sample_input.is_cuda
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(sample_input.device)

    with torch.no_grad():
        for _ in range(n_warmup):
            forward(sample_input)
            if is_cuda:
                torch.cuda.synchronize()

        durations: list[float] = []
        for _ in range(n_repeat):
            if is_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            forward(sample_input)
            if is_cuda:
                torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000.0)

    avg_ms = sum(durations) / max(len(durations), 1)
    peak_mib = 0.0
    if is_cuda:
        peak_mib = torch.cuda.max_memory_allocated(sample_input.device) / (1024**2)
    return {"avg_ms": avg_ms, "peak_mib": peak_mib, "n_repeat": float(n_repeat)}
