"""Unified CLI entrypoint.

Sub-commands:
    train      — launch training for a config.
    evaluate   — compute FID / LPIPS / SSIM / timing for a checkpoint.
    translate  — translate a single image and save the result.

The individual scripts in ``scripts/`` wrap the same code paths for users who
prefer explicit script names in their command history.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _cmd_train(args: argparse.Namespace) -> None:
    from datastyle.training.trainer import CycleGANTrainer
    from datastyle.utils.config import load_config
    from datastyle.utils.visualization import save_loss_plot

    cfg = load_config(args.config)
    trainer = CycleGANTrainer(cfg)
    if args.resume:
        trainer.resume(args.resume)
    history = trainer.train()

    plots_dir = Path(cfg.experiment.output_dir) / cfg.experiment.name / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_loss_plot(
        {"G": history.G, "D_A": history.D_A, "D_B": history.D_B},
        plots_dir / "loss_iter.png",
        title=f"{cfg.experiment.name} — iteration losses",
    )
    save_loss_plot(
        {"G_adv": history.G_adv, "G_cycle": history.G_cycle, "G_identity": history.G_identity},
        plots_dir / "loss_components.png",
        title=f"{cfg.experiment.name} — generator loss components",
    )
    save_loss_plot(
        {"epoch_G": history.epoch_G, "epoch_D": history.epoch_D},
        plots_dir / "loss_epoch.png",
        title=f"{cfg.experiment.name} — epoch-averaged losses",
        xlabel="Epoch",
    )
    print(f"[main] training finished — plots in {plots_dir}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from datastyle.inference.evaluator import Evaluator

    ev = Evaluator(args.checkpoint, config_path=args.config)
    output_dir = Path(args.output) if args.output else None
    result = ev.run(output_dir=output_dir)
    print("[main] evaluation:")
    for k, v in result.to_dict().items():
        print(f"  {k}: {v}")


def _cmd_translate(args: argparse.Namespace) -> None:
    from datastyle.inference.translator import translate_single_image

    out = translate_single_image(args.checkpoint, args.image, args.output, direction=args.direction)
    print(f"[main] translated image saved to {out}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Domain-Style Image Translator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train a model")
    p_train.add_argument("--config", type=str, required=True)
    p_train.add_argument("--resume", type=str, default=None, help="Path to a checkpoint")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a checkpoint")
    p_eval.add_argument("--checkpoint", type=str, required=True)
    p_eval.add_argument("--config", type=str, default=None)
    p_eval.add_argument("--output", type=str, default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_tx = sub.add_parser("translate", help="Translate a single image")
    p_tx.add_argument("--checkpoint", type=str, required=True)
    p_tx.add_argument("--image", type=str, required=True)
    p_tx.add_argument("--output", type=str, required=True)
    p_tx.add_argument("--direction", type=str, choices=("AB", "BA"), default="AB")
    p_tx.set_defaults(func=_cmd_translate)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
