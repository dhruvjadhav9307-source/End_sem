"""Run every ablation config and emit a comparison table + figure.

Usage:
    python scripts/run_ablation.py \
        --configs configs/demo.yaml configs/ablation_identity.yaml \
        --output results/ablation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datastyle.inference.evaluator import Evaluator, EvaluationResult  # noqa: E402
from datastyle.training.trainer import CycleGANTrainer  # noqa: E402
from datastyle.utils.config import load_config  # noqa: E402
from datastyle.utils.visualization import save_metric_plot, save_loss_plot  # noqa: E402


def _train_one(config_path: Path) -> tuple[str, Path]:
    cfg = load_config(config_path)
    trainer = CycleGANTrainer(cfg)
    history = trainer.train()

    plots_dir = Path(cfg.experiment.output_dir) / cfg.experiment.name / "plots"
    save_loss_plot(
        {"G": history.G, "D_A": history.D_A, "D_B": history.D_B},
        plots_dir / "loss_iter.png",
        title=f"{cfg.experiment.name} — losses",
    )
    save_metric_plot(
        {"G_epoch": history.epoch_G, "D_epoch": history.epoch_D},
        plots_dir / "loss_epoch.png",
        title=f"{cfg.experiment.name} — epoch losses",
        ylabel="Loss",
    )

    checkpoint = Path(cfg.experiment.checkpoint_dir) / cfg.experiment.name / "final.pt"
    return cfg.experiment.name, checkpoint


def _evaluate_one(checkpoint: Path, output_dir: Path) -> EvaluationResult:
    ev = Evaluator(checkpoint)
    return ev.run(output_dir=output_dir)


def _to_markdown(results: list[EvaluationResult]) -> str:
    header = (
        "| Experiment | Variant | FID (A→B) | FID (B→A) | LPIPS cyc A | LPIPS cyc B | "
        "SSIM cyc A | SSIM cyc B | Inference (ms) | Params (G) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for r in results:
        rows.append(
            f"| {r.experiment} | {r.variant} | "
            f"{r.fid_ab['value']:.3f} | {r.fid_ba['value']:.3f} | "
            f"{r.lpips_cycle_a['value']:.4f} | {r.lpips_cycle_b['value']:.4f} | "
            f"{r.ssim_cycle_a['value']:.4f} | {r.ssim_cycle_b['value']:.4f} | "
            f"{r.inference_ms:.2f} | {r.param_count_G:,} |"
        )
    return header + "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True, help="Config paths")
    parser.add_argument("--output", type=str, default="results/ablation")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[EvaluationResult] = []
    for path in args.configs:
        cfg_path = Path(path)
        print(f"\n[ablation] === {cfg_path.name} ===")
        exp_name, checkpoint = _train_one(cfg_path)
        result = _evaluate_one(checkpoint, output_dir)
        results.append(result)
        print(f"[ablation] {exp_name}: FID(A→B)={result.fid_ab['value']:.3f}, "
              f"SSIM cyc A={result.ssim_cycle_a['value']:.4f}")

    (output_dir / "ablation_results.json").write_text(
        json.dumps([r.to_dict() for r in results], indent=2)
    )
    (output_dir / "ablation_table.md").write_text(_to_markdown(results))
    print(f"\n[ablation] wrote comparison table to {output_dir / 'ablation_table.md'}")


if __name__ == "__main__":
    main()
