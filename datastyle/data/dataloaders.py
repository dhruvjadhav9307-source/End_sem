"""Dataset → DataLoader assembly used by the training pipeline."""

from __future__ import annotations

from torch.utils.data import DataLoader

from ..utils.config import Config
from .datasets import build_dataset


def build_dataloaders(cfg: Config) -> dict[str, DataLoader]:
    """Build ``train`` and ``test`` DataLoaders from a config.

    On CPU we default to ``num_workers=0``: multi-worker overhead on a small
    demo dataset is worse than serial loading. On GPU users can bump the value
    via ``cfg.dataset.num_workers``.
    """
    train_ds = build_dataset(cfg, split="train")
    test_ds = build_dataset(cfg, split="test")

    common = dict(
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.get("num_workers", 0),
        pin_memory=False,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common)
    return {"train": train_loader, "test": test_loader}
