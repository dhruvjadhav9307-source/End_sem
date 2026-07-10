# Domain-Style Image Translator

An unpaired image-to-image translation system built with PyTorch. Trains a CycleGAN (Zhu et al., 2017) on a summer ↔ winter photograph domain and adds a StyleGAN-inspired AdaIN generator for controllable style transfer. Designed as the capstone deliverable of the *Pixels to Images* Summer of Code programme.

The repository is structured as a proper research codebase — modular models, config-driven training, ablation runner, evaluation pipeline, and an accompanying markdown / LaTeX report.

## Features

- **CycleGAN core** — two generators (`G: A→B`, `F: B→A`), two PatchGAN discriminators, residual generator with reflection padding and instance normalisation, LSGAN adversarial loss, cycle-consistency and identity losses, image replay buffer, linear-decay LR schedule.
- **StyleGAN-inspired extension** — AdaIN-modulated residual blocks driven by a small style-mapping MLP with per-domain learnable latents. Includes a style-mixing / interpolation demo script.
- **Losses** — LSGAN / vanilla GAN, cycle-consistency, identity, VGG perceptual, feature-matching.
- **Metrics** — FID (torchmetrics with a graceful average-pool fallback for offline runs), LPIPS (AlexNet backbone), SSIM, per-batch inference timing, parameter count.
- **Ablation runner** — trains four configurations back-to-back and emits a comparison table + overlaid loss plots.
- **Reproducibility** — deterministic seeding, config-embedded checkpoints, atomic checkpoint writes, resume support.
- **Offline-friendly** — a procedural summer/winter synthetic dataset is generated when the real image folders are missing, so the pipeline runs end-to-end without any network access.

## Repository layout

```
project/
├── configs/                     # YAML configs (defaults + ablation overrides)
├── datastyle/
│   ├── data/                    # datasets, transforms, loaders
│   ├── models/                  # blocks, generators, discriminators, AdaIN
│   ├── losses/                  # adversarial, cycle, identity, perceptual, buffer
│   ├── metrics/                 # FID, LPIPS, SSIM, timing
│   ├── training/                # trainer, scheduler, checkpoint I/O
│   ├── inference/               # translator + evaluator
│   └── utils/                   # config, seed, device, logging, visualisation
├── scripts/                     # thin CLI wrappers (train, evaluate, ablation, …)
├── checkpoints/                 # written by the trainer (git-ignored)
├── logs/                        # per-experiment log files
├── results/                     # samples, plots, evaluation JSONs
├── reports/                     # markdown + LaTeX report
├── main.py                      # unified CLI entrypoint
├── requirements.txt
└── README.md
```

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The demo runs on CPU. GPU is optional — set `experiment.device: cuda` in the config to use it.

## Dataset

The default target is **`summer2winter_yosemite`** (2,193 training + 547 test images). The dataset is chosen because:

1. It is a colour / lighting / seasonal transfer task where cycle consistency is expected to generalise cleanly (foreground shape mostly preserved).
2. It is small enough to finish a demo run on CPU while still being one of the canonical CycleGAN benchmarks.
3. It exercises the AdaIN extension — season is naturally a "style" attribute.

To use the real images, download the dataset (Zhu et al. 2017 mirror) and place it under `datasets/summer2winter_yosemite/{trainA,trainB,testA,testB}`. If any of those folders are missing, the loader falls back to `SyntheticSummerWinterDataset`, which generates procedural summer/winter textures so the pipeline still runs end-to-end. The shipped demo figures use the synthetic loader (this is stated explicitly in the report).

Preprocessing (in `datastyle/data/transforms.py`):

- Resize to `1.12 × image_size`, random crop to `image_size × image_size`.
- Random horizontal flip.
- Convert to tensor and normalise to `[-1, 1]` (matches the generator's `tanh` output).

## Training

Baseline demo run (finishes in <30s on CPU):

```bash
python main.py train --config configs/demo.yaml
```

Full run at 128 px with 20 epochs (default config, still CPU-friendly):

```bash
python main.py train --config configs/default.yaml
```

Resume from a checkpoint:

```bash
python main.py train --config configs/demo.yaml \
    --resume checkpoints/cyclegan_summer2winter_demo/final.pt
```

Each run writes:

- Loss / sample / cycle grids to `results/<experiment_name>/`.
- Per-iteration loss curves and epoch-averaged loss plots to `results/<experiment_name>/plots/`.
- Checkpoints to `checkpoints/<experiment_name>/`.
- A structured log file to `logs/<experiment_name>/<experiment_name>.log`.

## Evaluation

```bash
python main.py evaluate \
    --checkpoint checkpoints/cyclegan_summer2winter_demo/final.pt \
    --output results/eval
```

Emits a JSON summary (FID, LPIPS, SSIM, inference latency, parameter counts) and a qualitative comparison grid.

## Inference on a single image

```bash
python main.py translate \
    --checkpoint checkpoints/cyclegan_summer2winter_demo/final.pt \
    --image path/to/summer.jpg \
    --output path/to/winter.png \
    --direction AB
```

## Reproducing the ablation study

```bash
python main.py train --config configs/demo.yaml
python main.py train --config configs/ablation_identity.yaml
python main.py train --config configs/ablation_adain.yaml
python main.py train --config configs/ablation_perceptual.yaml
for cfg in cyclegan_summer2winter_demo ablation_no_identity ablation_adain ablation_perceptual; do
    python main.py evaluate --checkpoint checkpoints/$cfg/final.pt --output results/eval
done
python scripts/aggregate_results.py --eval-dir results/eval --out-dir results/ablation
python scripts/comparison_plots.py
```

The final table is written to `results/ablation/ablation_table.md`; overlaid loss curves land in `results/figures/`.

## Results

Demo-run numbers (six epochs, 24 synthetic training images, 64 px):

| Experiment | Variant | FID (A→B) | FID (B→A) | LPIPS cyc A | LPIPS cyc B | SSIM cyc A | SSIM cyc B | Infer (ms) | Params G |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cyclegan_summer2winter_demo | cyclegan | 0.0618 | 2.9778 | 0.0632 | 0.1151 | 0.7089 | 0.7374 | 87.50 | 273,059 |
| ablation_no_identity | cyclegan | 0.0693 | 3.2920 | 0.0678 | 0.1268 | 0.6927 | 0.7396 | 22.15 | 273,059 |
| ablation_adain | cyclegan_adain | 0.0725 | 4.0028 | 0.0539 | 0.1193 | 0.6927 | 0.7384 | 23.06 | 334,819 |
| ablation_perceptual | cyclegan | 0.0672 | 3.5708 | 0.0686 | 0.0972 | 0.6941 | 0.7235 | 9.18 | 273,059 |

FID is reported using the average-pool feature fallback because the demo runs offline (see the report for the explanation). Full-run numbers require the real dataset and Inception weights.

Qualitative samples: `results/eval/*_qualitative.png`, `results/figures/style_mixing.png`, `results/*/samples/epoch_XXX.png`.

## Reports

- Markdown: [`reports/report.md`](reports/report.md)
- LaTeX (compiles to PDF with any TeX Live install): [`reports/report.tex`](reports/report.tex)
- Slide deck: [`reports/presentation.md`](reports/presentation.md) (renders with Marp)

## Citation

If you use this code, please cite the underlying CycleGAN and StyleGAN papers:

```bibtex
@inproceedings{zhu2017unpaired,
  title={Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks},
  author={Zhu, Jun-Yan and Park, Taesung and Isola, Phillip and Efros, Alexei A.},
  booktitle={ICCV},
  year={2017}
}
@inproceedings{karras2019style,
  title={A Style-Based Generator Architecture for Generative Adversarial Networks},
  author={Karras, Tero and Laine, Samuli and Aila, Timo},
  booktitle={CVPR},
  year={2019}
}
```

## License

MIT.

## Future work

- Train on the real `summer2winter_yosemite` images at 256 px with 200 epochs.
- Substitute the AlexNet LPIPS backbone with VGG for better perceptual scoring.
- Add a Weights & Biases logger next to the existing TensorBoard support.
- Explore CUT (Contrastive Unpaired Translation) as a stronger CycleGAN alternative.
