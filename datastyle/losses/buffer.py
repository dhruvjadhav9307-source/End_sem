"""Historical image replay buffer for training the discriminator.

Introduced by Shrivastava et al. (2016) and used in CycleGAN: instead of
always feeding the discriminator the freshest generator output, we sometimes
resample an older image from a fixed-size buffer. This reduces oscillation
and helps prevent the discriminator from over-fitting to the latest
generator distribution.
"""

from __future__ import annotations

import random
from collections import deque

import torch


class ImageBuffer:
    """Fixed-capacity replay buffer of previously generated images."""

    def __init__(self, capacity: int = 50) -> None:
        self.capacity = capacity
        self._buffer: deque[torch.Tensor] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._buffer)

    def push_and_sample(self, images: torch.Tensor) -> torch.Tensor:
        """Insert new images and return a batch drawn from the buffer.

        With probability 0.5 for each image, we return the freshly generated
        image directly; otherwise we return a random image from the buffer and
        replace it with the new one. The buffer effectively decouples the D
        update from the very latest G output.
        """
        if self.capacity == 0:
            return images
        output: list[torch.Tensor] = []
        for img in images:
            img = img.detach().unsqueeze(0)
            if len(self._buffer) < self.capacity:
                self._buffer.append(img.clone())
                output.append(img)
            elif random.random() < 0.5:
                idx = random.randrange(len(self._buffer))
                sampled = self._buffer[idx].clone()
                self._buffer[idx] = img.clone()
                output.append(sampled)
            else:
                output.append(img)
        return torch.cat(output, dim=0)
