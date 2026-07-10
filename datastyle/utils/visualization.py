"""Publication-quality plots and image grids.

All plotting uses Matplotlib with a consistent style so figures across the
report share a look. Image tensors are assumed to be in [-1, 1] (Tanh output
range) and are un-normalised to [0, 1] before being written to disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.utils as vutils

_STYLE_APPLIED = False


def _apply_style() -> None:
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )
    _STYLE_APPLIED = True


def _denorm(x: torch.Tensor) -> torch.Tensor:
    """Map Tanh outputs from [-1, 1] to [0, 1] for display."""
    return (x.detach().clamp(-1.0, 1.0) + 1.0) / 2.0


def make_sample_grid(images: torch.Tensor, nrow: int = 4) -> torch.Tensor:
    """Stack a batch of images into a single grid tensor."""
    return vutils.make_grid(_denorm(images), nrow=nrow, padding=2)


def save_image_tensor(images: torch.Tensor, path: str | Path, nrow: int = 4) -> None:
    """Save a batch of images as a grid PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = make_sample_grid(images, nrow=nrow)
    vutils.save_image(grid, str(path))


def save_loss_plot(
    history: dict[str, Sequence[float]],
    path: str | Path,
    title: str = "Training losses",
    xlabel: str = "Iteration",
) -> None:
    """Plot a dict of ``{loss_name: series}`` as a line plot."""
    _apply_style()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, series in history.items():
        if not len(series):
            continue
        ax.plot(series, label=name, linewidth=1.4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Loss")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_metric_plot(
    history: dict[str, Sequence[float]],
    path: str | Path,
    title: str,
    ylabel: str,
    xlabel: str = "Epoch",
) -> None:
    """Line plot of one or more metric series over epochs."""
    _apply_style()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, series in history.items():
        if not len(series):
            continue
        ax.plot(range(1, len(series) + 1), series, marker="o", linewidth=1.4, label=name)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(history) > 1:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_comparison_grid(
    rows: Sequence[tuple[str, torch.Tensor]],
    path: str | Path,
    title: str | None = None,
) -> None:
    """Save a labelled grid where each row is a domain / stage.

    ``rows`` is a list of ``(label, batch_of_images)`` pairs. All batches must
    have the same first dimension. Useful for "input → translated → cycled"
    style figures.
    """
    _apply_style()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("`rows` must be non-empty")
    n_cols = rows[0][1].size(0)
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.1, n_rows * 2.3))
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes.reshape(-1, 1)
    for r, (label, batch) in enumerate(rows):
        imgs = _denorm(batch).cpu().numpy()
        for c in range(n_cols):
            ax = axes[r, c]
            img = np.transpose(imgs[c], (1, 2, 0))
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=10)
    if title is not None:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
