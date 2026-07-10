"""Image transform pipelines for CycleGAN training and evaluation.

Training uses random crops + horizontal flips (the augmentations from the
original CycleGAN paper). Evaluation is a deterministic resize so metrics are
computed on a consistent grid.
"""

from __future__ import annotations

from typing import Mapping

import torchvision.transforms as T


IMAGENET_STATS = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # match Tanh output range


def build_transforms(image_size: int, aug: Mapping[str, bool], train: bool = True) -> T.Compose:
    """Compose a training or evaluation transform.

    Args:
        image_size: side length of the square crop fed to the network.
        aug: mapping with keys ``random_crop`` and ``horizontal_flip``.
        train: whether to include stochastic augmentations.
    """
    mean, std = IMAGENET_STATS
    resize_size = int(image_size * 1.12)  # small extra room for random crops

    if train:
        ops: list = [T.Resize(resize_size, antialias=True)]
        if aug.get("random_crop", True):
            ops.append(T.RandomCrop(image_size))
        else:
            ops.append(T.CenterCrop(image_size))
        if aug.get("horizontal_flip", True):
            ops.append(T.RandomHorizontalFlip(p=0.5))
        ops.extend([T.ToTensor(), T.Normalize(mean, std)])
        return T.Compose(ops)

    return T.Compose(
        [
            T.Resize(image_size, antialias=True),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
