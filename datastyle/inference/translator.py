"""Lightweight translation API for post-training inference."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from PIL import Image

from ..data.transforms import build_transforms
from ..models import build_generator
from ..training.checkpoint import load_checkpoint
from ..utils.config import Config, load_config


class Translator:
    """Wrap two trained generators for A ↔ B translation.

    Loads a checkpoint saved by :class:`CycleGANTrainer` and exposes a
    ``translate`` method that accepts either a single image or a batch of
    tensors.
    """

    def __init__(self, checkpoint_path: str | Path, config_path: str | Path | None = None) -> None:
        checkpoint_path = Path(checkpoint_path)
        state = load_checkpoint(checkpoint_path)
        cfg_dict = state.get("config")
        if cfg_dict is None:
            if config_path is None:
                raise ValueError(
                    "Checkpoint has no embedded config; pass config_path explicitly."
                )
            self.cfg = load_config(config_path)
        else:
            self.cfg = Config(cfg_dict)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.variant = self.cfg.model.get("variant", "cyclegan")
        self.G_AB = build_generator(self.cfg).to(self.device).eval()
        self.G_BA = build_generator(self.cfg).to(self.device).eval()
        self.G_AB.load_state_dict(state["G_AB"])
        self.G_BA.load_state_dict(state["G_BA"])
        self.transform = build_transforms(
            image_size=self.cfg.dataset.image_size,
            aug={"random_crop": False, "horizontal_flip": False},
            train=False,
        )

    def _forward(self, x: torch.Tensor, direction: Literal["AB", "BA"]) -> torch.Tensor:
        gen = self.G_AB if direction == "AB" else self.G_BA
        if self.variant == "cyclegan_adain":
            domain_id = 1 if direction == "AB" else 0
            return gen(x, domain_id=domain_id)
        return gen(x)

    @torch.no_grad()
    def translate(self, images: torch.Tensor, direction: Literal["AB", "BA"] = "AB") -> torch.Tensor:
        """Translate a batch tensor in the requested direction."""
        images = images.to(self.device)
        return self._forward(images, direction).cpu()


def translate_single_image(
    checkpoint_path: str | Path,
    image_path: str | Path,
    output_path: str | Path,
    direction: Literal["AB", "BA"] = "AB",
) -> Path:
    """Translate a single on-disk image and save the result."""
    from torchvision.utils import save_image

    translator = Translator(checkpoint_path)
    with Image.open(image_path) as img:
        tensor = translator.transform(img.convert("RGB")).unsqueeze(0)
    out = translator.translate(tensor, direction=direction)[0]
    out = (out.clamp(-1.0, 1.0) + 1.0) / 2.0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(out, str(output_path))
    return output_path
