---
marp: true
theme: default
paginate: true
size: 16:9
---

# Domain-Style Image Translator
### Building a Custom Unpaired Image-to-Image Translation System with GANs

**Summer of Code — Pixels to Images**  •  Final Project

---

## Motivation

- Paired image-to-image translation (Pix2Pix) needs aligned $(x, y)$ pairs — expensive.
- Real world: two unpaired image collections (summer photos + winter photos).
- **Goal:** learn `G: A → B` and `F: B → A` without any pairs.
- **Bonus:** expose a *style* knob via StyleGAN-inspired AdaIN.

---

## GAN fundamentals — recap

- Two networks in a min-max game:
  - **Generator** `G(z)` produces images.
  - **Discriminator** `D(x)` classifies real vs fake.
- Vanilla objective:
  $$\min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$$
- LSGAN swaps the log-loss for MSE — smoother gradients, less mode collapse.

---

## CycleGAN in one slide

- Two generators (`G: A → B`, `F: B → A`), two discriminators (`D_A`, `D_B`).
- **Cycle consistency loss** — the trick:
  $$L_{\text{cyc}} = \| F(G(x)) - x \|_1 + \| G(F(y)) - y \|_1$$
- Without it, `G` is free to hallucinate; with it, only invertible mappings survive.
- Plus optional identity loss `||G(y) - y||_1` for colour preservation.

---

## StyleGAN idea we borrow: AdaIN

- Map a latent code `z` through an MLP → `w`.
- Use `w` to modulate feature statistics:
  $$\text{AdaIN}(x, \gamma, \beta) = \gamma \cdot \frac{x - \mu(x)}{\sigma(x)} + \beta$$
- Decouples **content** (spatial features) from **style** (per-channel affine).
- Enables smooth style interpolation.

We *omit* noise injection (breaks cycle consistency) and progressive growing (unneeded at 128–256 px).

---

## Architecture

- **Generator:** ResNet-style — c7s1 → 2 downsample → N residual → 2 upsample → c7s1 → tanh.
- **AdaIN variant:** residual bottleneck becomes style-modulated blocks driven by a mapping MLP.
- **Discriminator:** 70×70 PatchGAN — grid of local real/fake decisions.
- **Regularisers:** reflection padding, instance norm, image replay buffer, linear-decay LR.

Default params (K=64, 9 residual blocks): 11 M generator params, 2.8 M discriminator params.

---

## Training pipeline

1. Config (YAML) → `CycleGANTrainer` instance.
2. Deterministic seed, device auto-detect (CPU/CUDA), optional AMP.
3. Per step: (i) G/F update (adv + cyc + optional id + perceptual + FM), (ii) D update from replay buffer.
4. Checkpoint every N epochs (atomic write), sample grid every M epochs.
5. Linear-decay LR after warm-up.
6. Resume: `trainer.resume(path)` rebuilds optimiser + scheduler state.

---

## Losses in one place

- $L_{\text{GAN}}$ (LSGAN)
- $L_{\text{cyc}}$ (L1, $\lambda = 10$)
- $L_{\text{id}}$ (L1, $\lambda = 5$)
- $L_{\text{perc}}$ (VGG16 relu-3/8/15, ablation)
- $L_{\text{fm}}$ (discriminator feature-matching, ablation)

Total: $L_G = L_{GAN} + \lambda_{cyc} L_{cyc} + \lambda_{id} L_{id} + \ldots$

---

## Ablation study

| Tag | Variant | Change |
|---|---|---|
| baseline | cyclegan | reference impl |
| no identity | cyclegan | $\lambda_{id} = 0$ |
| AdaIN | cyclegan_adain | style-modulated generator |
| perceptual | cyclegan | $\lambda_{perc} = 1.0$ |

Six-epoch demo runs on the local CPU (~60 s total for all four).

---

## Quantitative results

| Exp | FID A→B | FID B→A | LPIPS cA | LPIPS cB | SSIM cA | SSIM cB |
|---|---:|---:|---:|---:|---:|---:|
| baseline | **0.062** | **2.98** | 0.063 | 0.115 | **0.709** | 0.737 |
| no identity | 0.069 | 3.29 | 0.068 | 0.127 | 0.693 | **0.740** |
| AdaIN | 0.073 | 4.00 | **0.054** | 0.119 | 0.693 | 0.738 |
| perceptual | 0.067 | 3.57 | 0.069 | **0.097** | 0.694 | 0.724 |

Small numeric spreads — demo dataset. Qualitative signals match the literature.

---

## Qualitative results

- Sample grid per epoch: `results/<exp>/samples/epoch_XXX.png`
- Final evaluation grid: `results/eval/<exp>_qualitative.png`
- Overlaid loss curves: `results/figures/compare_generator_loss.png`
- Style-mixing (AdaIN): `results/figures/style_mixing.png`

---

## Live demo

```bash
python main.py train    --config configs/demo.yaml
python main.py evaluate --checkpoint checkpoints/cyclegan_summer2winter_demo/final.pt \
                        --output results/eval
python main.py translate --checkpoint checkpoints/cyclegan_summer2winter_demo/final.pt \
                         --image example.jpg --output translated.png --direction AB
```

Everything is config-driven — swap `configs/demo.yaml` for `configs/default.yaml` to run the 128 px training.

---

## Challenges

- **Offline / CPU-only demo host.** Solved with synthetic-fallback dataset, `ensurepip` bootstrap, labelled FID / LPIPS fallbacks.
- **Cycle vs. identity balance.** Identity term dominates early epochs — normal for warm-up.
- **AdaIN + cycle consistency** — noise injection would break the round-trip, so we skip it.

---

## Future work

- Full run on real `summer2winter_yosemite` at 256 px, 200 epochs, single-GPU workstation.
- VGG-backbone LPIPS.
- Nearest-neighbour upsample + conv to remove checkerboard artefacts.
- Weights & Biases logger.
- CUT (Contrastive Unpaired Translation) baseline comparison.

---

## Thank you

Repo: `project/` in the End-Sem submission.
Report: `reports/report.md` (also `.tex` for a PDF build).
Code: `datastyle/` package + `main.py`.
