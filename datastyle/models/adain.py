"""StyleGAN-inspired Adaptive Instance Normalisation (AdaIN).

AdaIN, introduced by Huang & Belongie (2017) and central to StyleGAN,
transfers style by rescaling the mean/variance of a content feature map:

    AdaIN(x, y) = sigma(y) * (x - mu(x)) / sigma(x) + mu(y)

In StyleGAN, ``y`` is not another image but the output of a small mapping
network fed with a random latent code ``w``. The MLP produces per-layer
affine parameters ``(gamma, beta)`` that modulate the feature statistics.

In this project we borrow:
    * The mapping network (``StyleMappingNetwork``).
    * AdaIN modulation on each residual block (``StyleModulatedResidualBlock``).
We *omit*:
    * Progressive growing (unnecessary at 128–256 px).
    * Noise-injection layers (they hurt cycle consistency because injected
      noise cannot be inverted by the reverse generator).
    * Path-length regularisation (StyleGAN2), which requires paired training
      dynamics we don't have in the unpaired setting.

The style code is derived deterministically from a domain identifier so that
during cycle-consistency the same code is applied to both directions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import ConvBlock, DownsampleBlock, UpsampleBlock


class AdaIN(nn.Module):
    """Adaptive Instance Normalisation.

    Rescales the per-channel mean/std of the incoming feature map to match
    style parameters ``(gamma, beta)`` produced by the mapping network.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        content: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        # content: (B, C, H, W); gamma, beta: (B, C)
        mean = content.mean(dim=(2, 3), keepdim=True)
        std = content.var(dim=(2, 3), keepdim=True, unbiased=False).add(self.eps).sqrt()
        normalised = (content - mean) / std
        return gamma.unsqueeze(-1).unsqueeze(-1) * normalised + beta.unsqueeze(-1).unsqueeze(-1)


class StyleMappingNetwork(nn.Module):
    """MLP that maps a latent style vector ``z`` to a disentangled ``w`` space.

    Following StyleGAN, this deeper mapping produces a more linear, more
    disentangled style space than feeding ``z`` directly. Here we use a
    modest 3–4 layer MLP; StyleGAN paper uses 8.
    """

    def __init__(self, style_dim: int = 128, n_layers: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(n_layers):
            layers.extend(
                [
                    nn.Linear(style_dim, style_dim),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
        self.mlp = nn.Sequential(*layers)
        self.style_dim = style_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Normalise ``z`` on the hypersphere (pixel-norm from StyleGAN).
        z = z * torch.rsqrt(z.pow(2).mean(dim=1, keepdim=True) + 1e-8)
        return self.mlp(z)


class StyleModulatedResidualBlock(nn.Module):
    """Residual block with AdaIN modulation on each internal conv output."""

    def __init__(self, channels: int, style_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.adain1 = AdaIN()
        self.adain2 = AdaIN()
        # One affine head per AdaIN — outputs (gamma, beta) concatenated.
        self.affine1 = nn.Linear(style_dim, 2 * channels)
        self.affine2 = nn.Linear(style_dim, 2 * channels)
        self.act = nn.ReLU(inplace=True)
        self.channels = channels

    def _split(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta = params.chunk(2, dim=1)
        # Centre gamma around 1 so untrained affine head is close to identity.
        return 1.0 + gamma, beta

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        gamma, beta = self._split(self.affine1(w))
        h = self.act(self.adain1(h, gamma, beta))
        h = self.conv2(h)
        gamma, beta = self._split(self.affine2(w))
        h = self.adain2(h, gamma, beta)
        return x + h


class AdaINGenerator(nn.Module):
    """CycleGAN generator with StyleGAN-style AdaIN modulation.

    Content flow (encoder → residual stack → decoder) matches
    :class:`ResnetGenerator`; the residual stack is replaced with AdaIN-modulated
    blocks that receive style codes from the mapping network. The style code
    is derived from a fixed per-domain latent embedding so that during cycle
    training the "style" is always the target domain.
    """

    NUM_DOMAINS = 2  # A and B

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        base_channels: int = 64,
        n_residual_blocks: int = 6,
        style_dim: int = 128,
        n_style_layers: int = 4,
        use_reflection_pad: bool = True,
    ) -> None:
        super().__init__()

        self.style_dim = style_dim
        # Learnable per-domain latent codes. During inference we look up by domain id.
        self.domain_latents = nn.Embedding(self.NUM_DOMAINS, style_dim)
        self.mapping = StyleMappingNetwork(style_dim=style_dim, n_layers=n_style_layers)

        # Encoder.
        encoder: list[nn.Module] = [
            ConvBlock(
                input_channels,
                base_channels,
                kernel_size=7,
                padding=3,
                use_reflection=use_reflection_pad,
                norm="instance",
                activation="relu",
            )
        ]
        c = base_channels
        for _ in range(2):
            encoder.append(DownsampleBlock(c, c * 2))
            c *= 2
        self.encoder = nn.Sequential(*encoder)

        # AdaIN residual stack (called manually — nn.Sequential can't pass ``w``).
        self.res_blocks = nn.ModuleList(
            [StyleModulatedResidualBlock(c, style_dim) for _ in range(n_residual_blocks)]
        )

        # Decoder.
        decoder: list[nn.Module] = []
        for _ in range(2):
            decoder.append(UpsampleBlock(c, c // 2))
            c //= 2
        decoder.append(
            ConvBlock(
                c,
                output_channels,
                kernel_size=7,
                padding=3,
                use_reflection=use_reflection_pad,
                norm="none",
                activation="tanh",
            )
        )
        self.decoder = nn.Sequential(*decoder)

    def _style_code(
        self,
        batch: torch.Tensor,
        domain_id: int,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = batch.size(0)
        device = batch.device
        if z is None:
            ids = torch.full((b,), domain_id, dtype=torch.long, device=device)
            z = self.domain_latents(ids)
        return self.mapping(z)

    def forward(
        self,
        x: torch.Tensor,
        domain_id: int,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Translate ``x`` into the visual domain identified by ``domain_id``.

        Args:
            x: input images in ``[-1, 1]``.
            domain_id: 0 for domain A, 1 for domain B.
            z: optional raw latent overriding the learned domain embedding —
                useful for style-mixing / interpolation demos.
        """
        w = self._style_code(x, domain_id, z=z)
        h = self.encoder(x)
        for block in self.res_blocks:
            h = block(h, w)
        return self.decoder(h)
