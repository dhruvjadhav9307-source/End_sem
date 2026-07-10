"""Learning-rate schedulers used in CycleGAN training."""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


class LinearDecayLR(LambdaLR):
    """Linear decay after a warm-up plateau.

    LR stays constant for ``n_epochs`` epochs, then decays linearly to zero
    over the next ``n_epochs_decay`` epochs. This is the schedule from the
    original CycleGAN reference implementation.
    """

    def __init__(self, optimizer: Optimizer, n_epochs: int, n_epochs_decay: int) -> None:
        self.n_epochs = max(n_epochs, 0)
        self.n_epochs_decay = max(n_epochs_decay, 1)
        super().__init__(optimizer, lr_lambda=self._lambda)

    def _lambda(self, epoch: int) -> float:
        if epoch < self.n_epochs:
            return 1.0
        progress = (epoch - self.n_epochs) / float(self.n_epochs_decay)
        return max(0.0, 1.0 - progress)
