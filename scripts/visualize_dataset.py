"""Save a preview grid of the raw training samples (before any augmentation)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from datastyle.data import build_dataloaders  # noqa: E402
from datastyle.utils.config import load_config  # noqa: E402
from datastyle.utils.visualization import save_comparison_grid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/demo.yaml")
    parser.add_argument("--output", type=str, default="results/dataset_preview.png")
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    loaders = build_dataloaders(cfg)
    batches = []
    for i, batch in enumerate(loaders["train"]):
        batches.append(batch)
        if (i + 1) * batch["A"].size(0) >= args.n:
            break
    a = torch.cat([b["A"] for b in batches], dim=0)[: args.n]
    b = torch.cat([b["B"] for b in batches], dim=0)[: args.n]
    save_comparison_grid(
        rows=[("Domain A (summer)", a), ("Domain B (winter)", b)],
        path=args.output,
        title="Training samples",
    )
    print(f"[visualize_dataset] wrote {args.output}")


if __name__ == "__main__":
    main()
