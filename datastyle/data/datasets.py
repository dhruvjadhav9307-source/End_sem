"""Unpaired image datasets for CycleGAN training.

The primary dataset (``UnpairedImageDataset``) samples independently from two
image directories (``trainA``/``trainB`` for training or ``testA``/``testB``
for evaluation). The synthetic dataset generates procedural summer-like and
winter-like textures so the pipeline can be exercised without network access.
The synthetic fallback is intentionally deterministic (seeded per index) so
that reruns produce identical figures.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..utils.config import Config
from .transforms import build_transforms


_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")


def _list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTS)


class UnpairedImageDataset(Dataset):
    """Yield unpaired ``(image_A, image_B)`` samples from two folders.

    The two domains generally have different sizes; the shorter side is
    tiled (with modulo indexing) so each epoch sees every image from the
    larger domain at least once.
    """

    def __init__(
        self,
        root_a: str | Path,
        root_b: str | Path,
        transform,
        unaligned: bool = True,
        seed: int = 0,
    ) -> None:
        self.root_a = Path(root_a)
        self.root_b = Path(root_b)
        self.files_a = _list_images(self.root_a)
        self.files_b = _list_images(self.root_b)
        if not self.files_a or not self.files_b:
            raise FileNotFoundError(
                f"Empty domain folder(s): A={self.root_a} ({len(self.files_a)}), "
                f"B={self.root_b} ({len(self.files_b)})"
            )
        self.transform = transform
        self.unaligned = unaligned
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return max(len(self.files_a), len(self.files_b))

    def _load(self, path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            return self.transform(img.convert("RGB"))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        a_idx = index % len(self.files_a)
        if self.unaligned:
            b_idx = int(self._rng.integers(0, len(self.files_b)))
        else:
            b_idx = index % len(self.files_b)
        return {"A": self._load(self.files_a[a_idx]), "B": self._load(self.files_b[b_idx])}


class SyntheticSummerWinterDataset(Dataset):
    """Procedurally generated summer/winter textures.

    Summer images use warm colour palettes (greens/yellows) with radial
    sunlight gradients; winter images use cool palettes (blues/whites) with
    speckled "snow". This is only good enough to prove the training loop and
    metrics wire up correctly — it does **not** produce visually convincing
    photographs. The dataset is deterministic w.r.t. ``seed`` and ``index``.
    """

    def __init__(
        self,
        n_a: int,
        n_b: int,
        image_size: int = 128,
        transform=None,
        seed: int = 0,
    ) -> None:
        self.n_a = n_a
        self.n_b = n_b
        self.image_size = image_size
        self.transform = transform
        self.seed = seed

    def __len__(self) -> int:
        return max(self.n_a, self.n_b)

    def _synth(self, index: int, domain: str) -> Image.Image:
        rng = np.random.default_rng(self.seed * 1_000_003 + index * 17 + (0 if domain == "A" else 1))
        size = int(self.image_size * 1.2)  # a little larger than target so transforms can crop
        y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
        if domain == "A":  # summer palette
            r = 0.85 - 0.5 * y + 0.05 * rng.standard_normal((size, size))
            g = 0.75 + 0.1 * np.sin(6 * x + rng.uniform(0, 2 * math.pi))
            b = 0.35 + 0.15 * (1 - y)
            sun_cx, sun_cy = rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.35)
            sun = np.exp(-((x - sun_cx) ** 2 + (y - sun_cy) ** 2) / 0.03)
            r = np.clip(r + 0.35 * sun, 0.0, 1.0)
            g = np.clip(g + 0.30 * sun, 0.0, 1.0)
            b = np.clip(b + 0.05 * sun, 0.0, 1.0)
        else:  # winter palette
            base = 0.85 + 0.10 * y
            r = base - 0.15 * (1 - y) + 0.03 * rng.standard_normal((size, size))
            g = base - 0.05 * (1 - y) + 0.03 * rng.standard_normal((size, size))
            b = np.minimum(base + 0.05, 1.0)
            snow_mask = rng.random((size, size)) > 0.985
            r = np.where(snow_mask, 1.0, r)
            g = np.where(snow_mask, 1.0, g)
            b = np.where(snow_mask, 1.0, b)
        arr = np.stack([r, g, b], axis=-1)
        arr = np.clip(arr, 0.0, 1.0)
        return Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        a_idx = index % self.n_a
        b_idx = int(np.random.default_rng(index * 31 + self.seed).integers(0, self.n_b))
        img_a = self._synth(a_idx, "A")
        img_b = self._synth(b_idx, "B")
        if self.transform is not None:
            return {"A": self.transform(img_a), "B": self.transform(img_b)}
        return {"A": img_a, "B": img_b}


def _dataset_layout_ok(root: Path, split_a: str, split_b: str) -> bool:
    return (root / split_a).is_dir() and (root / split_b).is_dir()


def build_dataset(cfg: Config, split: str = "train") -> Dataset:
    """Instantiate the dataset described by ``cfg.dataset`` for the given split.

    Falls back to ``SyntheticSummerWinterDataset`` when the real image folders
    are missing and ``cfg.dataset.synthetic_fallback`` is set.
    """
    ds_cfg = cfg.dataset
    aug = ds_cfg.get("augmentation", {}) or {}
    transform = build_transforms(
        image_size=ds_cfg.image_size,
        aug=aug if isinstance(aug, dict) else aug.to_dict(),
        train=(split == "train"),
    )

    root = Path(ds_cfg.root)
    split_a = "trainA" if split == "train" else "testA"
    split_b = "trainB" if split == "train" else "testB"

    if _dataset_layout_ok(root, split_a, split_b):
        return UnpairedImageDataset(root / split_a, root / split_b, transform=transform)

    if not ds_cfg.get("synthetic_fallback", False):
        raise FileNotFoundError(
            f"Dataset root '{root}' missing '{split_a}'/'{split_b}' folders "
            f"and synthetic_fallback=False."
        )

    n_a = ds_cfg.get("synthetic_num_train", 60) if split == "train" else ds_cfg.get("synthetic_num_test", 12)
    n_b = n_a
    return SyntheticSummerWinterDataset(
        n_a=n_a,
        n_b=n_b,
        image_size=ds_cfg.image_size,
        transform=transform,
        seed=cfg.experiment.get("seed", 42) + (0 if split == "train" else 999),
    )
