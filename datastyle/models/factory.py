"""Factory helpers for constructing generators/discriminators from config."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.config import Config
from .adain import AdaINGenerator
from .discriminator import PatchDiscriminator
from .generator import ResnetGenerator


def weights_init(module: nn.Module) -> None:
    """Kaiming-style initialisation matching the CycleGAN reference.

    Conv/Linear weights get ``N(0, 0.02)``; norm layers are initialised to
    ``gamma=1, beta=0``.
    """
    classname = module.__class__.__name__
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias.data)
    elif "InstanceNorm" in classname or "BatchNorm" in classname:
        if getattr(module, "weight", None) is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias.data)


def build_generator(cfg: Config) -> nn.Module:
    """Instantiate the generator matching ``cfg.model.variant``."""
    gen_cfg = cfg.model.generator
    variant = cfg.model.get("variant", "cyclegan")
    if variant == "cyclegan":
        net = ResnetGenerator(
            input_channels=gen_cfg.input_channels,
            output_channels=gen_cfg.output_channels,
            base_channels=gen_cfg.base_channels,
            n_residual_blocks=gen_cfg.n_residual_blocks,
            use_reflection_pad=gen_cfg.get("use_reflection_pad", True),
        )
    elif variant == "cyclegan_adain":
        adain_cfg = cfg.model.adain
        net = AdaINGenerator(
            input_channels=gen_cfg.input_channels,
            output_channels=gen_cfg.output_channels,
            base_channels=gen_cfg.base_channels,
            n_residual_blocks=gen_cfg.n_residual_blocks,
            style_dim=adain_cfg.style_dim,
            n_style_layers=adain_cfg.n_style_layers,
            use_reflection_pad=gen_cfg.get("use_reflection_pad", True),
        )
    else:
        raise ValueError(f"Unknown model variant: {variant}")
    net.apply(weights_init)
    return net


def build_discriminator(cfg: Config) -> nn.Module:
    """Instantiate the PatchGAN discriminator."""
    d_cfg = cfg.model.discriminator
    net = PatchDiscriminator(
        input_channels=d_cfg.input_channels,
        base_channels=d_cfg.base_channels,
        n_layers=d_cfg.get("n_layers", 3),
    )
    net.apply(weights_init)
    return net


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable parameters in a module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
