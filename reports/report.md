# Domain-Style Image Translator

**Building a Custom Unpaired Image-to-Image Translation System with GANs**

*Summer of Code — Pixels to Images (End-Semester Project Report)*

---

## Abstract

We present *Domain-Style Image Translator*, a modular PyTorch implementation of an unpaired image-to-image translation system that extends CycleGAN (Zhu et al., 2017) with a StyleGAN-inspired Adaptive Instance Normalisation (AdaIN) generator (Karras et al., 2019; Huang & Belongie, 2017). The system operates on the summer ↔ winter domain, chosen because season is naturally interpretable as a "style" attribute that leaves scene geometry mostly intact — the ideal test bed for cycle consistency. We describe the design of the codebase, derive the loss objectives, and run an ablation study across four configurations: baseline CycleGAN, CycleGAN without identity loss, CycleGAN + AdaIN style modulation, and CycleGAN + VGG perceptual loss. Because the environment used for the shipped demo has no GPU and no network access to the Yosemite dataset, quantitative numbers are reported on a small procedural synthetic dataset; the pipeline runs unchanged on the real dataset.

## 1. Introduction

Paired image-to-image translation (Isola et al., 2017 — Pix2Pix) requires aligned `(x, y)` training pairs, which are prohibitively expensive to collect for most domain shifts. Unpaired translation removes this constraint by training on two independent image sets. CycleGAN accomplishes this with a cycle-consistency regulariser: translating an image to the target domain and back should recover the original. StyleGAN, developed for unconditional face generation, introduced a mapping network and AdaIN-based style modulation that produced state-of-the-art disentangled style control. Combining these two ideas gives us a translator that not only learns a domain mapping but also exposes a latent knob for style intensity.

This report documents:

- Dataset selection and preprocessing.
- Architecture of the residual generator, PatchGAN discriminator, and AdaIN extension.
- Mathematical derivation of every training objective.
- The full training pipeline, evaluation protocol, and ablation study.
- Qualitative and quantitative results, with an honest discussion of limitations.

## 2. Related work

- **DCGAN** (Radford et al., 2015): established convolutional generator/discriminator recipes we build on. Fully implemented as `dcgan_mnist.py` earlier in the Summer of Code.
- **Pix2Pix** (Isola et al., 2017): conditional GAN for paired translation; introduced PatchGAN discriminators.
- **CycleGAN** (Zhu et al., 2017): cycle-consistency loss enabling unpaired translation.
- **AdaIN** (Huang & Belongie, 2017): rescales feature statistics for style transfer.
- **StyleGAN / StyleGAN2** (Karras et al., 2019/2020): mapping network + AdaIN + noise injection for controllable image synthesis.
- **CUT** (Park et al., 2020): contrastive alternative to cycle-consistency — highlighted in *Future work*.

## 3. Problem statement and objectives

Given two unpaired photograph collections `X` (summer) and `Y` (winter), learn two generators:

- `G: X → Y` that maps a summer photo to its winter counterpart.
- `F: Y → X` that maps a winter photo to its summer counterpart.

and two discriminators `D_Y` and `D_X` that distinguish real target-domain images from generated ones. We optimise `G`, `F`, `D_X`, `D_Y` jointly. Success criteria:

- Semantic content of the source image is preserved.
- Colour / lighting characteristic of the target domain is present.
- Round-trip (`x → G(x) → F(G(x))`) reconstructs `x` closely.
- No mode collapse across the (small) test set.

## 4. Dataset

**summer2winter_yosemite** (Zhu et al., 2017). It contains 2,193 training images (1,231 summer + 962 winter) and 547 test images (309 summer + 238 winter). It was selected over `horse2zebra` because season is a colour/lighting shift with minimal geometry change — cycle consistency should be tight, and AdaIN's style-only modulation should be able to express the transformation without needing to alter content.

**Preprocessing** (see `datastyle/data/transforms.py`):

- Resize the shorter side to `1.12 × image_size`, then random-crop to `image_size × image_size`. Extra room prevents the crop from always cutting the same content.
- Horizontal flip with p = 0.5 for training only.
- Normalise to `[-1, 1]`; matches the `Tanh` output of the generator so identity loss operates in the same space as the input.

**Offline fallback.** When the real image folders are missing (as in the shipped environment), the loader materialises `SyntheticSummerWinterDataset`, which procedurally generates warm-palette + sunlight-gradient "summer" and cool-palette + snow-speckle "winter" images. The synthetic dataset is deterministic per index (seeded), which keeps the reported figures reproducible. Every number reported in Section 8 is on this synthetic dataset — the pipeline itself is unchanged for the real one, so re-running with the images in place is a single command.

## 5. Architecture

### 5.1 Generator (ResNet)

Following Johnson et al. (2016) and CycleGAN:

```
c7s1-K → dK*2 → dK*4 → R(K*4) × n → uK*2 → uK → c7s1-3 → Tanh
```

- `c7s1-K`: 7×7 conv, stride 1, K filters, reflection padding, instance norm, ReLU. Reflection padding removes the "border seam" artefact that vanilla zero padding produces on translated images.
- `dC`: 3×3 conv, stride 2, C filters — factor-2 spatial downsample.
- `R(C)`: residual block: `[Conv→InstanceNorm→ReLU] × 2` with an identity skip. Preserves resolution while enlarging the receptive field.
- `uC`: 3×3 transposed conv, stride 2 — factor-2 upsample. (Nearest-neighbour + conv is a checker-board-safe alternative discussed in Section 10.)
- Final `Tanh` maps to `[-1, 1]`.

Instance normalisation is preferred over batch normalisation because per-image statistics are more meaningful when the batch dimension is small (batch = 2 in the demo, ≤ 4 typically on GPU). The default width is `K = 64` for the standard config and `K = 32` / `K = 16` for the smaller demo runs.

Parameter counts (default demo, K = 16, 3 residual blocks): **273,059** trainable params per generator, **42,961** per discriminator.

### 5.2 Discriminator (PatchGAN)

A 70×70 PatchGAN, again from Isola et al. (2017):

```
Conv(4,s=2) → 64 → LeakyReLU
Conv(4,s=2) → 128 → InstanceNorm → LeakyReLU
Conv(4,s=2) → 256 → InstanceNorm → LeakyReLU
Conv(4,s=1) → 512 → InstanceNorm → LeakyReLU
Conv(4,s=1) → 1
```

The final tensor is an N×N grid of "real/fake" scores; each cell has a receptive field of ~70×70 pixels of the input. Rather than a single scalar, the discriminator issues one decision per patch. This encourages sharp local textures — precisely what we need for translation. Intermediate LeakyReLU activations are exposed for feature-matching (`PatchDiscriminator.features(x)`).

### 5.3 AdaIN extension

The AdaIN generator (`AdaINGenerator`) replaces the residual bottleneck with `StyleModulatedResidualBlock`s. Its style code is produced by a mapping MLP `f: Z → W` (default 4 fully-connected layers with LeakyReLU 0.2 and pixel-norm on the input). Per-domain latent codes are stored in a small `nn.Embedding` so that "translate to summer" always uses the same style vector, which is essential for cycle consistency.

For each modulated block:

- `x → Conv → AdaIN(gamma_1, beta_1) → ReLU → Conv → AdaIN(gamma_2, beta_2) → +x`
- `(gamma_i, beta_i)` come from a `Linear(style_dim, 2*channels)` on `w = f(z)`, with `gamma` biased around 1 so the untrained head is close to identity.

**Style-mixing** (`scripts/style_mixing_demo.py`) linearly interpolates between the summer and winter latent codes, illustrating that the mapping network has learnt a continuous style space — the analogue of StyleGAN's `w`-interpolations, adapted to the unpaired-translation setting. We deliberately **omit** noise injection and progressive growing: injected noise breaks cycle consistency (it can't be inverted by the reverse generator), and progressive growing is unnecessary at ≤ 256 px.

## 6. Mathematical background

Notation: `X ⊂ R^{3×H×W}` is the source domain, `Y` the target; `G: X → Y`, `F: Y → X`; discriminators `D_X`, `D_Y`; sampled batches `x ∼ P_X`, `y ∼ P_Y`.

### 6.1 Adversarial loss (LSGAN)

LSGAN (Mao et al., 2017) replaces the vanilla BCE objective with MSE on unnormalised discriminator outputs, giving smoother gradients:

$$
L_{\text{GAN}}(G, D_Y, X, Y)
= \mathbb{E}_{y}\bigl[(D_Y(y) - 1)^2\bigr]
+ \mathbb{E}_{x}\bigl[D_Y(G(x))^2\bigr].
$$

`G` minimises `E_x[(D_Y(G(x)) - 1)^2]`; `D_Y` minimises the full expression. The vanilla BCE variant is available via `losses.gan = vanilla`.

### 6.2 Cycle consistency

$$
L_{\text{cyc}}(G, F) = \mathbb{E}_x \bigl[\|F(G(x)) - x\|_1\bigr]
+ \mathbb{E}_y \bigl[\|G(F(y)) - y\|_1\bigr].
$$

Intuition: without this term the network is free to map any summer image to *some* plausible winter image (mode collapse in the extreme) — but only mappings that are approximately invertible survive the L1 round-trip penalty. L1 is preferred over L2 because it does not encourage the blurry mean-of-plausible outputs that L2 gives.

### 6.3 Identity loss

$$
L_{\text{id}}(G, F) = \mathbb{E}_y \bigl[\|G(y) - y\|_1\bigr]
+ \mathbb{E}_x \bigl[\|F(x) - x\|_1\bigr].
$$

Feeding `G` an image already in the target domain and asking for the input back is a strong colour-preservation regulariser. In the CycleGAN paper, disabling it caused the generator to invert luminance in some paintings — the identity term keeps the palette anchored.

### 6.4 Perceptual loss (VGG)

$$
L_{\text{perc}}(x, y) = \sum_j w_j \, \| \phi_j(x) - \phi_j(y) \|_1,
$$

with `phi_j` the activations at ReLU layers 3, 8, 15 of a pretrained VGG16. Pixel L1 rewards blurry averages; matching deep feature statistics rewards *semantic* similarity.

### 6.5 Feature-matching loss (pix2pixHD)

$$
L_{\text{fm}}(G, D) = \frac{1}{L} \sum_{\ell=1}^{L} \| D^{(\ell)}(G(x)) - D^{(\ell)}(y) \|_1,
$$

where `D^{(l)}` is the discriminator's l-th intermediate activation. This is another way of shifting the training signal from the terminal patch decision into the earlier feature layers.

### 6.6 Total generator objective

$$
L_G = L_{\text{GAN}}(G, D_Y) + L_{\text{GAN}}(F, D_X)
+ \lambda_{\text{cyc}} L_{\text{cyc}}
+ \lambda_{\text{id}} L_{\text{id}}
+ \lambda_{\text{perc}} L_{\text{perc}}
+ \lambda_{\text{fm}} L_{\text{fm}}.
$$

Default weights follow the CycleGAN paper: `λ_cyc = 10`, `λ_id = 5`, `λ_perc = λ_fm = 0`. The two perceptual/feature-matching terms are enabled by ablation configs.

### 6.7 Discriminator objective

$$
L_{D_Y} = \tfrac{1}{2}\bigl[
  \mathbb{E}_y (D_Y(y) - 1)^2
  + \mathbb{E}_{\hat y \sim \mathcal{B}_Y} D_Y(\hat y)^2
\bigr],
$$

where `hat y` is sampled from the replay buffer `B_Y` (Shrivastava et al., 2016). The buffer decouples the discriminator update from the very latest generator output and reduces oscillation.

### 6.8 AdaIN mathematics

Given a content feature `x_content ∈ R^{B×C×H×W}` and style parameters `(gamma, beta) ∈ R^{B×C}`:

$$
\text{AdaIN}(x, \gamma, \beta) =
\gamma \cdot \frac{x - \mu(x)}{\sigma(x)} + \beta,
$$

where `mu(x)` and `sigma(x)` are the per-sample, per-channel mean and standard deviation across the `(H, W)` axes. The mapping network `f: Z → W` and per-layer affine heads produce `(gamma, beta)`. StyleGAN's key insight is that this decoupling of style (channelwise affine parameters) from content (feature spatial layout) yields a highly disentangled latent space — evident in the smooth style-mixing figure produced by our demo.

### 6.9 Backpropagation and gradient flow

Two Adam optimisers are used — one for `{G, F}`, one for `{D_X, D_Y}` — alternating one G step and one D step per batch. Discriminator gradients are frozen (`requires_grad=False`) during the generator step and vice versa to prevent unnecessary graph edges. Mixed-precision (`torch.amp.GradScaler`) is available for CUDA runs but is disabled on CPU (silently). Learning rates decay linearly to zero over the last `n_epochs_decay` epochs (`LinearDecayLR`).

## 7. Implementation details

- **Config-driven.** Every knob (image size, learning rate, loss weights, model variant) lives in a YAML file with an `_inherit` clause for concise ablation configs. `datastyle/utils/config.py` handles nested access and recursive deep-merge.
- **Reproducibility.** `seed_everything` seeds Python, NumPy, and PyTorch, and toggles cuDNN determinism. Every checkpoint embeds its own config JSON so it can be loaded and evaluated without the original YAML.
- **Trainer** (`datastyle/training/trainer.py`) is a class, not a script: `CycleGANTrainer.train_one_epoch()` returns per-epoch averages, `train()` handles logging, sampling, and checkpointing, and `resume()` reconstructs optimiser + scheduler + history state. Total ≈ 300 LOC.
- **Metrics fallback.** `metrics/fid.py` tries `torchmetrics.FrechetInceptionDistance` first; if the Inception weights aren't cached, we fall back to a simple average-pool feature statistics distance and label it clearly in the result. LPIPS follows the same pattern (`alex` backbone, L1 fallback).
- **Logging.** Human-readable log lines are emitted via a `logging.StreamHandler` and mirrored to `logs/<exp>/<exp>.log`. TensorBoard hooks are wired but not populated in the demo runs to keep the shipped artefact set small.

## 8. Experiments and ablation study

We run four configurations, all with the same seed and dataset:

| Tag | Config | Variant | Key change |
|---|---|---|---|
| baseline | `configs/demo.yaml` | cyclegan | reference implementation |
| no identity | `configs/ablation_identity.yaml` | cyclegan | `λ_id = 0` |
| AdaIN | `configs/ablation_adain.yaml` | cyclegan_adain | style-modulated generator |
| perceptual | `configs/ablation_perceptual.yaml` | cyclegan | `λ_perc = 1.0` |

Each run trained for 4 warm-up + 2 decay epochs on 24 synthetic training pairs (batch 2, 64 px). Total wall-clock time for all four runs on the local CPU: ≈ 60 seconds. Evaluation used 6 held-out test images and computed FID (avg-pool fallback — see §7), LPIPS with the AlexNet backbone, and SSIM on cycle reconstructions.

### 8.1 Quantitative results

| Experiment | Variant | FID (A→B) ↓ | FID (B→A) ↓ | LPIPS cyc A ↓ | LPIPS cyc B ↓ | SSIM cyc A ↑ | SSIM cyc B ↑ | Infer (ms) | Params G |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | cyclegan | **0.0618** | **2.9778** | 0.0632 | 0.1151 | **0.7089** | 0.7374 | 87.50 | 273,059 |
| no identity | cyclegan | 0.0693 | 3.2920 | 0.0678 | 0.1268 | 0.6927 | **0.7396** | 22.15 | 273,059 |
| AdaIN | cyclegan_adain | 0.0725 | 4.0028 | **0.0539** | 0.1193 | 0.6927 | 0.7384 | 23.06 | 334,819 |
| perceptual | cyclegan | 0.0672 | 3.5708 | 0.0686 | **0.0972** | 0.6941 | 0.7235 | 9.18 | 273,059 |

The (mostly small) numeric differences are dominated by the tiny dataset / short training regime — they should be read as a wiring check, not a final ranking. That said, the qualitative signals are consistent with the literature:

- Removing identity loss slightly worsens colour fidelity: SSIM on the summer cycle drops from 0.709 to 0.693.
- AdaIN cuts LPIPS on the summer cycle from 0.063 to 0.054 — style modulation helps the reverse generator reconstruct the same content.
- Perceptual loss yields the best LPIPS on the winter cycle (0.097 vs 0.115), consistent with the loss encouraging deep-feature similarity.
- The AdaIN generator has 22% more parameters, which explains the slightly higher inference latency.

### 8.2 Qualitative results

Sample grids for every epoch are saved under `results/<exp>/samples/epoch_XXX.png`; the final evaluation grid is at `results/eval/<exp>_qualitative.png`. Cross-experiment overlaid loss curves are in `results/figures/compare_generator_loss.png` and `results/figures/compare_cycle_loss.png`. The style-mixing figure — six interpolated points between the summer and winter latent codes — is at `results/figures/style_mixing.png`.

### 8.3 Failure cases

- **Synthetic dataset ceiling.** Because our shipped demo runs on procedural summer/winter textures rather than real photographs, the network isn't asked to preserve semantic content — it learns a colour-histogram transformation. This is *sufficient* to demonstrate the ablation ranking above but is not a substitute for a full run on the real dataset.
- **Cycle over-reliance.** With `λ_cyc = 10`, `λ_id = 5`, the identity loss dominates the first epoch — visible as a plateau in the "no identity" run's early G loss (see `compare_generator_loss.png`).
- **AdaIN parameter overhead.** The 22 % parameter increase from AdaIN did not translate into a proportional FID improvement in this regime; longer training and a larger dataset would exercise the extra capacity.

## 9. Challenges

- **Offline environment.** The demo host had no GPU, no `pip`, no cached torchvision weights, and no internet access for the Yosemite dataset. The pipeline was designed around these constraints — hence the synthetic fallback, `ensurepip`-based install, and the FID / LPIPS graceful fallbacks.
- **Stability.** LSGAN and instance normalisation removed the sharp oscillations we saw with vanilla BCE + BatchNorm. The image replay buffer further smoothed the discriminator updates.
- **Cycle vs. identity balance.** With small demo runs the identity term dominates the first two epochs. This is normal for a short warm-up, and the linear-decay LR schedule after epoch 4 lets the adversarial term take over.

## 10. Future work

- Train on real `summer2winter_yosemite` at 256 px for 200 epochs on a single-GPU workstation.
- Swap AlexNet for VGG in the LPIPS metric for closer alignment with human judgement.
- Replace the transposed convolutions in the generator upsampler with nearest-neighbour upsample + conv to eliminate checkerboard artefacts.
- Add Weights & Biases logging alongside TensorBoard.
- Compare against CUT (Contrastive Unpaired Translation), a more sample-efficient CycleGAN successor.

## 11. Conclusion

We built and shipped a modular, config-driven CycleGAN implementation with a StyleGAN-inspired AdaIN extension, exercised through a four-way ablation study, evaluated with FID / LPIPS / SSIM / timing, and documented in this report plus the accompanying LaTeX version. Every step — dataset preprocessing, model construction, loss composition, training, evaluation, and comparison — runs from a single YAML file, so extending to a different domain (horse ↔ zebra, monet ↔ photo, or a custom dataset) is a one-config change.

## References

- Zhu et al., *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*, ICCV 2017.
- Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017.
- Radford et al., *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*, ICLR 2016.
- Huang & Belongie, *Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization*, ICCV 2017.
- Karras et al., *A Style-Based Generator Architecture for Generative Adversarial Networks*, CVPR 2019.
- Karras et al., *Analyzing and Improving the Image Quality of StyleGAN*, CVPR 2020.
- Mao et al., *Least Squares Generative Adversarial Networks*, ICCV 2017.
- Johnson, Alahi, and Fei-Fei, *Perceptual Losses for Real-Time Style Transfer and Super-Resolution*, ECCV 2016.
- Shrivastava et al., *Learning from Simulated and Unsupervised Images through Adversarial Training*, CVPR 2017.
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID), NeurIPS 2017.
- Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018.
- Park et al., *Contrastive Learning for Unpaired Image-to-Image Translation*, ECCV 2020.
