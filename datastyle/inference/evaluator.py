"""Quantitative and qualitative evaluation of a trained CycleGAN."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from ..data import build_dataloaders
from ..metrics import compute_fid, compute_lpips, compute_ssim, measure_inference
from ..models import build_generator, count_parameters
from ..training.checkpoint import load_checkpoint
from ..utils.config import Config, load_config
from ..utils.device import resolve_device
from ..utils.visualization import save_comparison_grid


@dataclass
class EvaluationResult:
    """Container for the numbers produced by :class:`Evaluator.run`."""

    experiment: str
    variant: str
    n_images: int
    fid_ab: dict[str, Any]
    fid_ba: dict[str, Any]
    lpips_cycle_a: dict[str, Any]
    lpips_cycle_b: dict[str, Any]
    ssim_cycle_a: dict[str, Any]
    ssim_cycle_b: dict[str, Any]
    inference_ms: float
    peak_mib: float
    param_count_G: int
    param_count_D: int
    notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Evaluator:
    """Compute FID / LPIPS / SSIM / timing on a checkpoint."""

    def __init__(self, checkpoint_path: str | Path, config_path: str | Path | None = None) -> None:
        checkpoint_path = Path(checkpoint_path)
        state = load_checkpoint(checkpoint_path)
        cfg_dict = state.get("config")
        if cfg_dict is None:
            if config_path is None:
                raise ValueError("Checkpoint has no embedded config; pass config_path.")
            self.cfg = load_config(config_path)
        else:
            self.cfg = Config(cfg_dict)

        self.device = resolve_device(self.cfg.experiment.get("device", "auto"))
        self.variant = self.cfg.model.get("variant", "cyclegan")
        self.G_AB = build_generator(self.cfg).to(self.device).eval()
        self.G_BA = build_generator(self.cfg).to(self.device).eval()
        self.G_AB.load_state_dict(state["G_AB"])
        self.G_BA.load_state_dict(state["G_BA"])
        self.exp_name = self.cfg.experiment.name

        loaders = build_dataloaders(self.cfg)
        self.test_loader = loaders["test"]

    def _forward(self, x: torch.Tensor, direction: str) -> torch.Tensor:
        gen = self.G_AB if direction == "AB" else self.G_BA
        if self.variant == "cyclegan_adain":
            domain_id = 1 if direction == "AB" else 0
            return gen(x, domain_id=domain_id)
        return gen(x)

    @torch.no_grad()
    def _collect(self, max_images: int) -> dict[str, torch.Tensor]:
        real_a, real_b, fake_a, fake_b, cyc_a, cyc_b = [], [], [], [], [], []
        collected = 0
        for batch in tqdm(self.test_loader, desc=f"eval[{self.exp_name}]"):
            a = batch["A"].to(self.device)
            b = batch["B"].to(self.device)
            f_b = self._forward(a, "AB")
            f_a = self._forward(b, "BA")
            c_a = self._forward(f_b, "BA")
            c_b = self._forward(f_a, "AB")
            real_a.append(a.cpu())
            real_b.append(b.cpu())
            fake_a.append(f_a.cpu())
            fake_b.append(f_b.cpu())
            cyc_a.append(c_a.cpu())
            cyc_b.append(c_b.cpu())
            collected += a.size(0)
            if collected >= max_images:
                break
        return {
            "real_a": torch.cat(real_a, dim=0)[:max_images],
            "real_b": torch.cat(real_b, dim=0)[:max_images],
            "fake_a": torch.cat(fake_a, dim=0)[:max_images],
            "fake_b": torch.cat(fake_b, dim=0)[:max_images],
            "cyc_a": torch.cat(cyc_a, dim=0)[:max_images],
            "cyc_b": torch.cat(cyc_b, dim=0)[:max_images],
        }

    def run(self, output_dir: str | Path | None = None) -> EvaluationResult:
        eval_cfg = self.cfg.evaluation
        max_images = int(eval_cfg.get("fid_max_images", 60))
        pool = self._collect(max_images)

        # FID (unpaired distribution distance).
        fid_ab = compute_fid(pool["real_b"], pool["fake_b"]) if eval_cfg.get("compute_fid", True) else {"value": float("nan"), "mode": "disabled"}
        fid_ba = compute_fid(pool["real_a"], pool["fake_a"]) if eval_cfg.get("compute_fid", True) else {"value": float("nan"), "mode": "disabled"}

        # LPIPS / SSIM on cycle reconstructions (paired real vs recovered).
        lpips_a = compute_lpips(pool["real_a"], pool["cyc_a"]) if eval_cfg.get("compute_lpips", True) else {"value": float("nan"), "mode": "disabled"}
        lpips_b = compute_lpips(pool["real_b"], pool["cyc_b"]) if eval_cfg.get("compute_lpips", True) else {"value": float("nan"), "mode": "disabled"}
        ssim_a = compute_ssim(pool["real_a"], pool["cyc_a"]) if eval_cfg.get("compute_ssim", True) else {"value": float("nan"), "mode": "disabled"}
        ssim_b = compute_ssim(pool["real_b"], pool["cyc_b"]) if eval_cfg.get("compute_ssim", True) else {"value": float("nan"), "mode": "disabled"}

        # Timing on a single-batch forward.
        sample = pool["real_a"][:1].to(self.device)
        timing = measure_inference(lambda x: self._forward(x, "AB"), sample)

        # Qualitative grid.
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            grid_n = min(4, pool["real_a"].size(0))
            save_comparison_grid(
                rows=[
                    ("real A", pool["real_a"][:grid_n]),
                    ("A → B", pool["fake_b"][:grid_n]),
                    ("cycle A", pool["cyc_a"][:grid_n]),
                    ("real B", pool["real_b"][:grid_n]),
                    ("B → A", pool["fake_a"][:grid_n]),
                    ("cycle B", pool["cyc_b"][:grid_n]),
                ],
                path=output_dir / f"{self.exp_name}_qualitative.png",
                title=f"{self.exp_name} — qualitative results",
            )

        result = EvaluationResult(
            experiment=self.exp_name,
            variant=self.variant,
            n_images=pool["real_a"].size(0),
            fid_ab=fid_ab,
            fid_ba=fid_ba,
            lpips_cycle_a=lpips_a,
            lpips_cycle_b=lpips_b,
            ssim_cycle_a=ssim_a,
            ssim_cycle_b=ssim_b,
            inference_ms=timing["avg_ms"],
            peak_mib=timing["peak_mib"],
            param_count_G=count_parameters(self.G_AB),
            param_count_D=0,
        )
        if output_dir is not None:
            (output_dir / f"{self.exp_name}_metrics.json").write_text(
                json.dumps(result.to_dict(), indent=2)
            )
        return result
