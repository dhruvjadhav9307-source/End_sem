"""CycleGAN training loop.

Two generators (``G: A → B`` and ``F: B → A``) and two discriminators
(``D_A``, ``D_B``) are optimised alternately. Per step:

1. Generator update: fool both discriminators + preserve cycle + optional
   identity / perceptual regularisers.
2. Discriminator update: distinguish real samples from generator outputs
   drawn from an image replay buffer.

The loop is config-driven so ablations (identity toggle, AdaIN generator,
perceptual weight) reuse the same code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import build_dataloaders
from ..losses import (
    CycleConsistencyLoss,
    FeatureMatchingLoss,
    GANLoss,
    IdentityLoss,
    ImageBuffer,
    VGGPerceptualLoss,
)
from ..models import build_discriminator, build_generator, count_parameters
from ..utils.config import Config
from ..utils.device import resolve_device
from ..utils.logging import get_logger
from ..utils.seed import seed_everything
from ..utils.visualization import save_comparison_grid, save_image_tensor
from .checkpoint import load_checkpoint, save_checkpoint
from .scheduler import LinearDecayLR


@dataclass
class TrainingHistory:
    """Rolling record of per-iteration losses and per-epoch metrics."""

    G: list[float] = field(default_factory=list)
    G_adv: list[float] = field(default_factory=list)
    G_cycle: list[float] = field(default_factory=list)
    G_identity: list[float] = field(default_factory=list)
    G_perceptual: list[float] = field(default_factory=list)
    D_A: list[float] = field(default_factory=list)
    D_B: list[float] = field(default_factory=list)
    epoch_G: list[float] = field(default_factory=list)
    epoch_D: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in self.__dict__.items()}


class CycleGANTrainer:
    """Config-driven CycleGAN trainer with AdaIN support."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.experiment.get("device", "auto"))
        seed_everything(cfg.experiment.get("seed", 42))

        self.exp_name: str = cfg.experiment.name
        self.results_dir = Path(cfg.experiment.output_dir) / self.exp_name
        self.checkpoint_dir = Path(cfg.experiment.checkpoint_dir) / self.exp_name
        self.log_dir = Path(cfg.experiment.log_dir) / self.exp_name
        for d in (self.results_dir, self.checkpoint_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger(self.exp_name, self.log_dir)

        # Data.
        loaders = build_dataloaders(cfg)
        self.train_loader: DataLoader = loaders["train"]
        self.test_loader: DataLoader = loaders["test"]

        # Models.
        self.variant = cfg.model.get("variant", "cyclegan")
        self.G_AB = build_generator(cfg).to(self.device)
        self.G_BA = build_generator(cfg).to(self.device)
        self.D_A = build_discriminator(cfg).to(self.device)
        self.D_B = build_discriminator(cfg).to(self.device)

        # Losses.
        self.criterion_gan = GANLoss(mode=cfg.losses.get("gan", "lsgan")).to(self.device)
        self.criterion_cycle = CycleConsistencyLoss().to(self.device)
        self.criterion_identity = IdentityLoss().to(self.device)
        self.lambda_cycle = float(cfg.losses.lambda_cycle)
        self.lambda_identity = float(cfg.losses.lambda_identity)
        self.lambda_perceptual = float(cfg.losses.get("lambda_perceptual", 0.0))
        self.lambda_feature_match = float(cfg.losses.get("lambda_feature_match", 0.0))
        self.criterion_perceptual: VGGPerceptualLoss | None = None
        if self.lambda_perceptual > 0:
            self.criterion_perceptual = VGGPerceptualLoss().to(self.device)
        self.criterion_fm = FeatureMatchingLoss().to(self.device) if self.lambda_feature_match > 0 else None

        # Replay buffers (one per discriminator).
        self.buffer_A = ImageBuffer(cfg.optim.get("buffer_size", 50))
        self.buffer_B = ImageBuffer(cfg.optim.get("buffer_size", 50))

        # Optimisers.
        lr = float(cfg.optim.lr)
        betas = (float(cfg.optim.beta1), float(cfg.optim.beta2))
        self.opt_G = torch.optim.Adam(
            list(self.G_AB.parameters()) + list(self.G_BA.parameters()), lr=lr, betas=betas
        )
        self.opt_D = torch.optim.Adam(
            list(self.D_A.parameters()) + list(self.D_B.parameters()), lr=lr, betas=betas
        )

        # Schedulers (linear decay).
        n_epochs = int(cfg.optim.n_epochs)
        n_decay = int(cfg.optim.n_epochs_decay)
        self.scheduler_G = LinearDecayLR(self.opt_G, n_epochs, n_decay)
        self.scheduler_D = LinearDecayLR(self.opt_D, n_epochs, n_decay)
        self.total_epochs = n_epochs + n_decay

        # AMP scaler (no-op on CPU).
        self.amp_enabled = bool(cfg.experiment.get("amp", False) and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.history = TrainingHistory()
        self.epoch = 0

        # Persist config alongside artefacts for provenance.
        (self.results_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    # -------------------- helpers --------------------

    def _forward_G(self, x: torch.Tensor, direction: str) -> torch.Tensor:
        """Run the appropriate generator, handling AdaIN's domain-id argument."""
        gen = self.G_AB if direction == "AB" else self.G_BA
        if self.variant == "cyclegan_adain":
            domain_id = 1 if direction == "AB" else 0
            return gen(x, domain_id=domain_id)
        return gen(x)

    def _set_requires_grad(self, nets: list[nn.Module], flag: bool) -> None:
        for net in nets:
            for p in net.parameters():
                p.requires_grad_(flag)

    # -------------------- optimiser steps --------------------

    def _step_generators(
        self, real_a: torch.Tensor, real_b: torch.Tensor
    ) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
        self._set_requires_grad([self.D_A, self.D_B], False)
        self.opt_G.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
            fake_b = self._forward_G(real_a, "AB")
            fake_a = self._forward_G(real_b, "BA")
            recovered_a = self._forward_G(fake_b, "BA")
            recovered_b = self._forward_G(fake_a, "AB")

            adv_g = 0.5 * (
                self.criterion_gan(self.D_B(fake_b), True)
                + self.criterion_gan(self.D_A(fake_a), True)
            )
            cyc = 0.5 * (
                self.criterion_cycle(recovered_a, real_a)
                + self.criterion_cycle(recovered_b, real_b)
            )
            loss = adv_g + self.lambda_cycle * cyc

            identity_loss = fake_b.new_zeros(())
            if self.lambda_identity > 0:
                id_b = self._forward_G(real_b, "AB")
                id_a = self._forward_G(real_a, "BA")
                identity_loss = 0.5 * (
                    self.criterion_identity(id_b, real_b) + self.criterion_identity(id_a, real_a)
                )
                loss = loss + self.lambda_identity * identity_loss

            perceptual_loss = fake_b.new_zeros(())
            if self.criterion_perceptual is not None:
                perceptual_loss = 0.5 * (
                    self.criterion_perceptual(recovered_a, real_a)
                    + self.criterion_perceptual(recovered_b, real_b)
                )
                loss = loss + self.lambda_perceptual * perceptual_loss

            if self.criterion_fm is not None:
                fm = 0.5 * (
                    self.criterion_fm(self.D_A.features(fake_a), self.D_A.features(real_a))
                    + self.criterion_fm(self.D_B.features(fake_b), self.D_B.features(real_b))
                )
                loss = loss + self.lambda_feature_match * fm

        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt_G)
        self.scaler.update()

        return (
            {
                "G": float(loss.detach()),
                "G_adv": float(adv_g.detach()),
                "G_cycle": float(cyc.detach()),
                "G_identity": float(identity_loss.detach()),
                "G_perceptual": float(perceptual_loss.detach()),
            },
            fake_a.detach(),
            fake_b.detach(),
        )

    def _step_discriminators(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        fake_a: torch.Tensor,
        fake_b: torch.Tensor,
    ) -> dict[str, float]:
        self._set_requires_grad([self.D_A, self.D_B], True)
        self.opt_D.zero_grad(set_to_none=True)

        sampled_a = self.buffer_A.push_and_sample(fake_a).to(self.device)
        sampled_b = self.buffer_B.push_and_sample(fake_b).to(self.device)

        with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
            loss_d_a = 0.5 * (
                self.criterion_gan(self.D_A(real_a), True)
                + self.criterion_gan(self.D_A(sampled_a), False)
            )
            loss_d_b = 0.5 * (
                self.criterion_gan(self.D_B(real_b), True)
                + self.criterion_gan(self.D_B(sampled_b), False)
            )
            loss_d = loss_d_a + loss_d_b

        self.scaler.scale(loss_d).backward()
        self.scaler.step(self.opt_D)
        self.scaler.update()

        return {"D_A": float(loss_d_a.detach()), "D_B": float(loss_d_b.detach())}

    # -------------------- epoch loop --------------------

    def train_one_epoch(self) -> dict[str, float]:
        self.G_AB.train()
        self.G_BA.train()
        self.D_A.train()
        self.D_B.train()

        epoch_sums = {"G": 0.0, "D": 0.0}
        n_batches = len(self.train_loader)
        log_every = int(self.cfg.logging.get("log_every", 20))

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}/{self.total_epochs}", leave=False)
        for step, batch in enumerate(pbar):
            real_a = batch["A"].to(self.device, non_blocking=True)
            real_b = batch["B"].to(self.device, non_blocking=True)

            g_stats, fake_a, fake_b = self._step_generators(real_a, real_b)
            d_stats = self._step_discriminators(real_a, real_b, fake_a, fake_b)

            for k, v in g_stats.items():
                getattr(self.history, k).append(v)
            self.history.D_A.append(d_stats["D_A"])
            self.history.D_B.append(d_stats["D_B"])
            epoch_sums["G"] += g_stats["G"]
            epoch_sums["D"] += d_stats["D_A"] + d_stats["D_B"]

            if (step + 1) % log_every == 0 or step + 1 == n_batches:
                pbar.set_postfix(
                    {
                        "G": f"{g_stats['G']:.3f}",
                        "D_A": f"{d_stats['D_A']:.3f}",
                        "D_B": f"{d_stats['D_B']:.3f}",
                        "cyc": f"{g_stats['G_cycle']:.3f}",
                    }
                )

        avg = {
            "G": epoch_sums["G"] / max(n_batches, 1),
            "D": epoch_sums["D"] / max(n_batches, 1),
        }
        self.history.epoch_G.append(avg["G"])
        self.history.epoch_D.append(avg["D"])
        return avg

    # -------------------- outer loop --------------------

    def _sample_images(self, filename: str) -> None:
        self.G_AB.eval()
        self.G_BA.eval()
        with torch.no_grad():
            batch = next(iter(self.test_loader))
            real_a = batch["A"].to(self.device)
            real_b = batch["B"].to(self.device)
            fake_b = self._forward_G(real_a, "AB")
            fake_a = self._forward_G(real_b, "BA")
            recovered_a = self._forward_G(fake_b, "BA")
            recovered_b = self._forward_G(fake_a, "AB")
        save_comparison_grid(
            rows=[
                ("real A (summer)", real_a),
                ("A → B (winter)", fake_b),
                ("cycle A", recovered_a),
                ("real B (winter)", real_b),
                ("B → A (summer)", fake_a),
                ("cycle B", recovered_b),
            ],
            path=self.results_dir / "samples" / filename,
            title=f"Epoch {self.epoch + 1}",
        )

    def save(self, tag: str = "latest") -> Path:
        path = self.checkpoint_dir / f"{tag}.pt"
        save_checkpoint(
            {
                "epoch": self.epoch,
                "G_AB": self.G_AB.state_dict(),
                "G_BA": self.G_BA.state_dict(),
                "D_A": self.D_A.state_dict(),
                "D_B": self.D_B.state_dict(),
                "opt_G": self.opt_G.state_dict(),
                "opt_D": self.opt_D.state_dict(),
                "scheduler_G": self.scheduler_G.state_dict(),
                "scheduler_D": self.scheduler_D.state_dict(),
                "history": self.history.to_dict(),
                "config": self.cfg.to_dict(),
            },
            path,
        )
        return path

    def resume(self, path: str | Path) -> None:
        state = load_checkpoint(path, map_location=self.device)
        self.G_AB.load_state_dict(state["G_AB"])
        self.G_BA.load_state_dict(state["G_BA"])
        self.D_A.load_state_dict(state["D_A"])
        self.D_B.load_state_dict(state["D_B"])
        self.opt_G.load_state_dict(state["opt_G"])
        self.opt_D.load_state_dict(state["opt_D"])
        self.scheduler_G.load_state_dict(state["scheduler_G"])
        self.scheduler_D.load_state_dict(state["scheduler_D"])
        self.epoch = int(state.get("epoch", 0)) + 1
        for k, v in state.get("history", {}).items():
            if hasattr(self.history, k):
                setattr(self.history, k, list(v))

    def train(self) -> TrainingHistory:
        self.logger.info(
            f"[{self.exp_name}] variant={self.variant} device={self.device} "
            f"params: G_AB={count_parameters(self.G_AB):,} D_A={count_parameters(self.D_A):,}"
        )
        self.logger.info(
            f"Dataset: train={len(self.train_loader.dataset)}, "
            f"test={len(self.test_loader.dataset)}, batches/epoch={len(self.train_loader)}"
        )
        sample_every = int(self.cfg.logging.get("sample_every", 1))
        save_every = int(self.cfg.logging.get("save_every", 4))

        while self.epoch < self.total_epochs:
            avg = self.train_one_epoch()
            self.scheduler_G.step()
            self.scheduler_D.step()
            self.logger.info(
                f"Epoch {self.epoch + 1}/{self.total_epochs}  G={avg['G']:.4f}  D={avg['D']:.4f}  "
                f"lr={self.opt_G.param_groups[0]['lr']:.2e}"
            )
            if (self.epoch + 1) % sample_every == 0:
                self._sample_images(f"epoch_{self.epoch + 1:03d}.png")
            if (self.epoch + 1) % save_every == 0:
                self.save(f"epoch_{self.epoch + 1:03d}")
            self.epoch += 1

        self.save("final")
        (self.results_dir / "history.json").write_text(json.dumps(self.history.to_dict(), indent=2))
        return self.history
