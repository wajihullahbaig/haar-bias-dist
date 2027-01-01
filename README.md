# haar-bias-dit

Experimental PyTorch testbed combining a **deterministic 2D Haar DWT frequency-split pyramid** and **classical edge-affinity attention bias** inside a **weight-tied Looped Transformer**. Supports CPU and GPU via YAML configs.

## Architecture

![Haar-Bias-DiT Architecture](docs/architecture.svg)

### 2D Haar DWT Filter & Sub-Band Components

Before any learned layer runs, `HaarDWT2D` applies a single-level **2D Haar Discrete Wavelet Transform** independently to every image channel via a fixed, non-trainable grouped `conv2d` with kernel size `2×2` and `stride=2`. This reduces spatial area by **4×** ($H \times W \rightarrow \frac{H}{2} \times \frac{W}{2}$) with **zero trainable parameters**.

The four normalized $2 \times 2$ orthonormal kernels are:

$$
K_{LL} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}, \quad
K_{LH} = \frac{1}{2}\begin{bmatrix} -1 & -1 \\ 1 & 1 \end{bmatrix}, \quad
K_{HL} = \frac{1}{2}\begin{bmatrix} -1 & 1 \\ -1 & 1 \end{bmatrix}, \quad
K_{HH} = \frac{1}{2}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}
$$

| Sub-Band | Kernel Operation | Visual Feature Captured | Destination in Network |
| --- | --- | --- | --- |
| **$X_{LL}$** | $2\times 2$ local average | Coarse global structure & intensities (low-pass) | `PatchEmbed` → Looped Transformer Core |
| **$X_{LH}$** | Top-vs-bottom difference | Horizontal edges, bars, and strokes | `EdgeBiasBuilder` + `HighFreqBranch` |
| **$X_{HL}$** | Left-vs-right difference | Vertical stems and contours | `EdgeBiasBuilder` + `HighFreqBranch` |
| **$X_{HH}$** | Cross-diagonal difference | Corners, curves, and diagonal textures | `EdgeBiasBuilder` + `HighFreqBranch` |

![2D Haar DWT Sub-Bands on MNIST Digit 7](docs/haar_digit7.jpg)

**Why Haar works well here:** Stacking the four flattened kernels forms an orthonormal matrix ($W^\top W = I_4$), so the transform preserves signal energy (Parseval's theorem) and is **exactly invertible** via `HaarIDWT2D` (reconstruction error $< 10^{-6}$ in fp32, verified in [test_wavelet.py](tests/test_wavelet.py)). That keeps the low-frequency semantic stream compact while preserving crisp directional edge information for both attention guidance and future dense/DiT reconstruction heads.

### Attention Formulation & Parameters

Inside the weight-tied `LoopedTransformerCore`, a single shared Pre-Norm Transformer block $f_\theta$ runs for $K$ loop steps. At each step $\ell \in \lbrace 1, \dots, K \rbrace$ and attention head $h \in \lbrace 1, \dots, n_h \rbrace$, the static pairwise edge-affinity bias $\mathcal{B}$ is modulated by a **learnable scalar gate** $\alpha_{\ell, h}$:

$$
\mathrm{Attn}_{\ell, h}\left(Z^{(\ell-1)}\right) = \mathrm{softmax}\left(\frac{Q_h K_h^\top}{\sqrt{d_h}} + \alpha_{\ell, h} \mathcal{B}\right) V_h, \qquad \ell \in \lbrace 1, \dots, K \rbrace, \quad h \in \lbrace 1, \dots, n_h \rbrace
$$

$$
Z_{\mathrm{in}}^{(\ell)} = Z^{(\ell-1)} + \beta Z^{(0)} \quad (\ell > 1), \qquad Z^{(\ell)} = f_\theta\left(Z_{\mathrm{in}}^{(\ell)}; \alpha_\ell, \mathcal{B}\right)
$$

The static bias $\mathcal{B} \in \mathbb{R}^{B \times 1 \times N \times N}$ is computed **once** before the loop from the Haar detail sub-bands $(X_{LH}, X_{HL}, X_{HH})$:

$$
E = \frac{1}{C}\sum_{c=1}^{C}\sqrt{X_{LH,c}^2 + X_{HL,c}^2 + X_{HH,c}^2 + \epsilon}
$$

After pooling $E$ to the token grid $(H_t, W_t)$ and flattening to $e \in \mathbb{R}^{B \times N}$, two parameter-free options are supported:

- **Contrast (`mode: contrast`)**: $\mathcal{B}_{ij} = -\lvert e_i - e_j \rvert$ — penalizes attention between tokens with mismatched edge strength (e.g., flat background vs. stroke contour).
- **Barrier (`mode: barrier`)**: $\mathcal{B}_{ij} = -\gamma \frac{e_i + e_j}{2} \lVert p_i - p_j \rVert_2$ — penalizes long-range jumps across strong boundaries using normalized 2D coordinates $p_i, p_j \in [0, 1]^2$.

Why $\alpha_{\ell, h}$ works: it adds only $K \times n_h$ trainable floats (e.g., **24 floats** for $K=6, n_h=4$), yet lets the same shared weights behave like a coarse-to-fine solver—early loops respect classical edge boundaries while later loops relax toward global semantic reasoning.

#### Attention & Edge-Bias Parameter Reference

| Symbol | YAML Key | Default (MNIST) | Shape / Values | Role |
| --- | --- | --- | --- | --- |
| $d$ | `model.embed_dim` | `64` | int | Token embedding width |
| $n_h$ | `model.num_heads` | `4` | int ($d \bmod n_h = 0$) | Number of attention heads ($d_h = d / n_h = 16$) |
| $K$ | `model.num_loops` | `6` | int | Loop iterations of shared block $f_\theta$ (or unique layers in `Baseline ViT`) |
| — | `model.mlp_ratio` | `4.0` | float | Hidden width multiplier for the Pre-Norm GELU FFN |
| — | `model.dropout` | `0.0` | float | Attention and projection dropout probability |
| $\beta$ | `model.input_injection_beta` | `0.0` | float | Residual anchor weight on $Z^{(0)}$ for $\ell > 1$ (stabilizes deep loops) |
| — | `model.bias.mode` | `contrast` | `contrast \| barrier` | Pairwise edge-affinity formula for $\mathcal{B}_{ij}$ |
| — | `model.bias.pool` | `avg` | `avg \| max` | Pooling used to downsample $E$ onto the $(H_t, W_t)$ token grid |
| $\gamma$ | `model.bias.gamma` | `1.0` | float | Spatial-barrier penalty scale (`barrier` mode only) |
| — | `model.bias.clamp_min` / `clamp_max` | `-5.0` / `0.0` | float | Clamps $\mathcal{B}$ to keep softmax logits stable early in training |
| — | `model.bias.normalize` | `false` | bool | Per-sample rescaling of $\mathcal{B}$ to `[clamp_min, 0]` before clamping |
| — | `model.bias.alpha_init` | `decay` | `decay \| const` | Linear decay (`alpha_start` → `alpha_end`) or uniform `alpha_const` |
| $\alpha_{\ell, h}$ | `model.bias.alpha_start` / `alpha_end` / `alpha_const` | `1.0` / `0.1` / `0.5` | `(K, n_h, 1, 1)` | Learnable per-loop, per-head edge-bias gate (Haar-Bias ViT only) |

*(Under CUDA AMP, `TransformerBlock` casts `attn_bias` to `q.dtype` before calling `F.scaled_dot_product_attention` so half/bfloat16 autocast works without dtype mismatches.)*

### 3-Way Iso-Token Variants (MNIST `28×28` → `7×7 = 49` tokens)

| Variant | Name | YAML `model.variant` | Tokenization | Params (MNIST) | What It Isolates |
| --- | --- | --- | --- | --- | --- |
| **A** | **Baseline ViT** | `baseline` | Raw image, `patch_size=4`, 6 unique blocks | ~304.9K | Reference accuracy & wall-clock speed |
| **B** | **Haar-Looped ViT** | `haar_looped` | `HaarDWT2D` → $X_{LL}$, `patch_size=2`, $K=6$ loops ($\alpha \equiv 0$) | ~55.4K | Frequency split + weight-tied looping |
| **C** | **Haar-Bias ViT** | `haar_bias` | Same as B + `EdgeBiasBuilder` & learnable $\alpha_{\ell, h}$ | ~55.4K + $K\cdot n_h$ | Classical edge-affinity attention bias |

### Core Module Map

- [wavelet.py](src/haar_bias_dit/wavelet.py) — Fixed orthonormal `HaarDWT2D` / `HaarIDWT2D` (`< 1e-6` reconstruction error).
- [edge_bias.py](src/haar_bias_dit/edge_bias.py) — `EdgeBiasBuilder` (`contrast`, `barrier`, `avg`/`max` pool, clamping).
- [blocks.py](src/haar_bias_dit/blocks.py) — `PatchEmbed`, AMP-safe `TransformerBlock`, `LoopedTransformerCore`, and `HighFreqBranch`.
- [models.py](src/haar_bias_dit/models.py) — `BaselineViT`, `HaarLoopedViT`, and `build_model`.

## Benchmark Results

> *Updated in place as longer trainings and GPU/multi-dataset ablations complete.*

### MNIST (CPU, 5 Epochs, 3-Way Split, `7×7 = 49` Iso-Token)

| Experiment | Variant | Params | Val Acc | Val Loss | **Test Acc** | **Test Loss** | Train Time | Infer (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline ViT** | `baseline` | `304,906` (`1.00×`) | `96.52%` | `0.1146` | **`96.86%`** | `0.0983` | `8m 11s` | `24.6 ms/batch` |
| **Haar-Looped ViT** | `haar_looped` ($\alpha \equiv 0$) | `55,403` (**`5.50×` fewer**) | `95.77%` | `0.1404` | **`96.14%`** | `0.1292` | `9m 13s` | `31.9 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` (`+24` floats) | `55,427` (**`5.50×` fewer**) | `96.20%` | `0.1161` | **`96.83%`** | `0.1042` | `9m 11s` | `31.7 ms/batch` |

- **Pure edge-bias lift:** Adding just **24 learnable floats** ($\alpha_{\ell, h}$) boosts held-out Test Acc by **`+0.69%`** (`96.14% → 96.83%`) and cuts Test Loss by **`−19.3%`** (`0.1292 → 0.1042`) with zero latency overhead.
- **Parameter efficiency:** `Haar-Bias ViT` matches the 6-unique-layer `Baseline ViT` within **`0.03%`** on Test using **`5.5×` fewer parameters** (`55.4K` vs. `304.9K`).
- **Coarse-to-fine gate trajectory:** Loop 1 mean $\alpha$ remained high (`~0.85`), while Loop 6 relaxed to `~0.08` (Head 2 dropped to `0.008`).

## Environment Setup

Local Python environment selection is stored in `.env` (see [.env.example](.env.example)):

```dotenv
CONDA_ENV_PATH=C:\Users\Precision\anaconda3\envs\audio_signal_processing
PYTHON_EXE=C:\Users\Precision\anaconda3\envs\audio_signal_processing\python.exe
```

Use the PowerShell helper [scripts/run_with_env.ps1](scripts/run_with_env.ps1) so commands automatically load `.env` and set `PYTHONPATH=src`:

```powershell
.\scripts\run_with_env.ps1 -m pytest -v
```

## Quick Start (MNIST on CPU)

Training uses a strict **3-way Train / Val / Test split** (`val_fraction: 0.1` carved deterministically from `train=True` using clean eval transforms on Val; official `train=False` is reserved as untouched **Test** and scored once with the best-val weights).

```powershell
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\mnist_cpu_baseline.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\mnist_cpu_haar_looped.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\mnist_cpu_haar_bias.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\mnist_cpu_haar_bias_alpha05.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\mnist_cpu_haar_bias_alpha00.yaml
```

For quick sanity checks, pass `--epochs` or `--device`:

```powershell
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\mnist_cpu_haar_bias.yaml --epochs 1
```

Visualize the Haar edge-strength map $E$ and a single row of the bias matrix $\mathcal{B}_{i,:}$:

```powershell
.\scripts\run_with_env.ps1 scripts\visualize_bias.py --config configs\mnist_cpu_haar_bias.yaml
.\scripts\run_with_env.ps1 scripts\visualize_bias.py --config configs\mnist_cpu_haar_bias.yaml --synthetic
```

## Moving to GPU / Other Datasets

Set `device: cuda` (or `device: auto`) and update `data` in a YAML config. A CIFAR-100 template is included at [configs/cifar100_gpu_haar_bias.yaml](configs/cifar100_gpu_haar_bias.yaml):

```powershell
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar100_gpu_haar_bias.yaml
```

## Outputs

Each run writes under `outputs/<experiment.name>/`:

- `train.log` — timestamped console + file logs (step, epoch, elapsed/total train time, and final test score).
- `step_metrics.csv` — step-level train loss/acc/LR/`elapsed_sec` appended every `log_every_n_steps`.
- `step_metrics.jpg` — live 1×2 JPEG chart with elapsed time in header, refreshed every `plot_every_n_steps` (and at epoch end).
- `metrics.csv` — per-epoch loss, accuracy, LR, `epoch_sec`, `total_train_sec`, inference latency (`ms/batch`), and peak VRAM (`MB`).
- `alpha_trajectory.csv` — per-epoch learned $\alpha_{\ell, h}$ values (Haar-Bias ViT only).
- `summary.csv` — latest run summary including `test_loss`, `test_acc`, and `total_train_sec`.
- `metrics_overview.jpg` — 2×2 multi-metric JPEG chart showing total training time in the header and time panel.
- `alpha_trajectory.jpg` — 1×2 learned $\alpha_{\ell, h}$ JPEG chart (Haar-Bias ViT only).
- `snapshots/epoch_XXX_*.jpg` — periodic visual snapshots every `output_every_n_epochs`.
- `checkpoints/` — optional `epoch_XXX.pt` and `best_model.pt` when `save_checkpoints: true`.

All completed runs append a row to `outputs/experiments_summary.csv`.
