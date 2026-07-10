"""Style-mixing / latent-interpolation figure for the AdaIN generator.

Given a trained ``cyclegan_adain`` checkpoint, we sample two style codes
``w_a`` (from the summer embedding) and ``w_b`` (from the winter embedding),
then interpolate between them and translate the same content image with each
mixed style. Only meaningful when the ``AdaINGenerator`` was trained.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from datastyle.data import build_dataloaders  # noqa: E402
from datastyle.models import build_generator  # noqa: E402
from datastyle.training.checkpoint import load_checkpoint  # noqa: E402
from datastyle.utils.config import Config  # noqa: E402
from datastyle.utils.visualization import save_comparison_grid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/style_mixing.png")
    parser.add_argument("--n_steps", type=int, default=6)
    args = parser.parse_args()

    state = load_checkpoint(args.checkpoint)
    cfg = Config(state["config"])
    if cfg.model.get("variant") != "cyclegan_adain":
        raise SystemExit("Checkpoint is not an AdaIN generator variant.")

    gen = build_generator(cfg).eval()
    gen.load_state_dict(state["G_AB"])

    loaders = build_dataloaders(cfg)
    batch = next(iter(loaders["test"]))
    x = batch["A"][:1]  # single content image, summer

    z_a = gen.domain_latents(torch.tensor([0]))
    z_b = gen.domain_latents(torch.tensor([1]))
    rows = []
    with torch.no_grad():
        for i in range(args.n_steps):
            alpha = i / max(args.n_steps - 1, 1)
            z_mix = (1.0 - alpha) * z_a + alpha * z_b
            translated = gen(x, domain_id=1, z=z_mix)
            rows.append((f"α={alpha:.2f}", translated))
    save_comparison_grid(rows, args.output, title="Style-mixing interpolation")
    print(f"[style_mixing] wrote {args.output}")


if __name__ == "__main__":
    main()
