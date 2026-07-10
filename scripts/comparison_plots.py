"""Overlaid loss / metric plots across the four ablation runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402


PRETTY_NAMES = {
    "cyclegan_summer2winter_demo": "CycleGAN (baseline)",
    "ablation_no_identity": "no identity loss",
    "ablation_adain": "CycleGAN + AdaIN",
    "ablation_perceptual": "CycleGAN + perceptual",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    histories = {}
    for exp in PRETTY_NAMES:
        hist_path = results_dir / exp / "history.json"
        if hist_path.exists():
            histories[exp] = json.loads(hist_path.read_text())

    # Overlaid epoch generator loss.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for exp, h in histories.items():
        epochs = h.get("epoch_G", [])
        ax.plot(range(1, len(epochs) + 1), epochs, marker="o", linewidth=1.5, label=PRETTY_NAMES[exp])
    ax.set_title("Generator loss per epoch (all ablations)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("G loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "compare_generator_loss.png", dpi=200)
    plt.close(fig)

    # Overlaid iteration cycle-consistency component.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for exp, h in histories.items():
        series = h.get("G_cycle", [])
        ax.plot(series, linewidth=1.2, label=PRETTY_NAMES[exp])
    ax.set_title("Cycle-consistency component (per iteration)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("L1 cycle loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "compare_cycle_loss.png", dpi=200)
    plt.close(fig)

    print(f"[comparison] wrote overlaid loss figures to {out_dir}")


if __name__ == "__main__":
    main()
