"""Collect per-experiment metrics JSONs into a single ablation table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, default="results/eval")
    parser.add_argument("--out-dir", type=str, default="results/ablation")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in sorted(eval_dir.glob("*_metrics.json")):
        rows.append(json.loads(p.read_text()))

    header = (
        "| Experiment | Variant | FID (A→B) | FID (B→A) | LPIPS cyc A | LPIPS cyc B | "
        "SSIM cyc A | SSIM cyc B | Infer (ms) | Params G |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = []
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['variant']} | "
            f"{r['fid_ab']['value']:.4f} | {r['fid_ba']['value']:.4f} | "
            f"{r['lpips_cycle_a']['value']:.4f} | {r['lpips_cycle_b']['value']:.4f} | "
            f"{r['ssim_cycle_a']['value']:.4f} | {r['ssim_cycle_b']['value']:.4f} | "
            f"{r['inference_ms']:.2f} | {r['param_count_G']:,} |"
        )
    md = header + "\n".join(lines) + "\n"
    (out_dir / "ablation_table.md").write_text(md)
    (out_dir / "ablation_results.json").write_text(json.dumps(rows, indent=2))
    print(md)
    print(f"[aggregate] wrote {out_dir/'ablation_table.md'} and ablation_results.json")


if __name__ == "__main__":
    main()
