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

### MNIST (CPU, 10 Epochs, 3-Way Split, `7×7 = 49` Iso-Token)

| Experiment | Variant | Alpha Init | Params | Best Val Acc | **Test Acc** | **Test Loss** | Train Time | Infer (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline ViT** | `baseline` | — | `304,906` (`1.00×`) | `97.53%` | **`97.95%`** | `0.0674` | `15m 39s` | `25.7 ms/batch` |
| **Haar-Looped ViT** | `haar_looped` | $\alpha \equiv 0$ | `55,403` (**`5.50×` fewer**) | `97.22%` | **`97.14%`** | `0.0861` | `16m 33s` | `31.8 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` | `decay (1.0 → 0.1)` | `55,427` (**`5.50×` fewer**) | `97.30%` | **`97.18%`** | `0.0866` | `17m 37s` | `30.8 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` | **`const (0.5)`** | `55,427` (**`5.50×` fewer**) | **`97.35%`** | **`97.22%`** | `0.0882` | `17m 46s` | `31.1 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` | `const (0.0)` | `55,427` (**`5.50×` fewer**) | `96.97%` | **`97.09%`** | `0.0896` | `17m 41s` | `32.5 ms/batch` |

*Earlier 5-epoch snapshot (`outputs/archive_5ep/`): `Baseline ViT` `96.86%`, `Haar-Looped ViT` `96.14%`, `Haar-Bias ViT (decay)` `96.83%` (`+0.69%` test acc & `−19.3%` test loss over `Haar-Looped`).*

#### Alpha Gate Self-Organization (`early > late` Verified Across All Inits)

Mean learned $\alpha_\ell$ across the 4 heads at **Epoch 10**:

| Loop Step | `decay (1.0 → 0.1)` | `const = 0.5` | `const = 0.0` |
| --- | :---: | :---: | :---: |
| **Loop 1** | **`+0.764`** | **`+0.369`** | `+0.043` |
| **Loop 2** | **`+0.637`** | **`+0.369`** | **`+0.160`** |
| **Loop 3** | `+0.297` | `+0.346` | `+0.060` |
| **Loop 4** | `+0.195` | `+0.332` | `−0.048` |
| **Loop 5** | `+0.153` | `+0.267` | `−0.112` |
| **Loop 6** | **`+0.083`** | **`+0.266`** | **`−0.151`** |

- **Hypothesis confirmed independently of init:** Starting identically at `0.5` **or** `0.0`, gradient descent spontaneously pushed **early loops above late loops** — even inverting Loops 4–6 **negative** from `const = 0.0` so late loops bridge across edge/background boundaries while early loops stay positive to group matching-edge regions.
- **Sample-efficiency vs. capacity:** Edge bias gives its largest boost early in training (5 epochs: `+0.69%` over `Haar-Looped`, matching `Baseline` within `0.03%`). By 10 epochs on MNIST, `Haar-Bias (const=0.5)` still leads all 55K-param models (`97.35%` Val / `97.22%` Test), while the `5.5×` larger `Baseline ViT` (`305K` params) pulls ahead to `97.95%`.

| `decay (1.0 → 0.1)` | `const = 0.5` | `const = 0.0` |
| :---: | :---: | :---: |
| ![Alpha Decay](docs/alpha_decay.jpg) | ![Alpha Const 0.5](docs/alpha_const05.jpg) | ![Alpha Const 0.0](docs/alpha_const00.jpg) |

### CIFAR-10 (CPU, 10 Epochs, 3-Way Split, `8×8 = 64` Iso-Token, `embed_dim=64`)

| Experiment | Variant | Params | Best Val Acc | Val Loss | **Test Acc** | **Test Loss** | Train Time | Infer (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline ViT** | `baseline` | `307,914` (`1.00×`) | `71.28%` | `0.8273` | **`70.06%`** | `0.8617` | `20m 41s` | `36.1 ms/batch` |
| **Haar-Looped ViT** | `haar_looped` ($\alpha \equiv 0$) | `57,037` (**`5.40×` fewer**) | `66.62%` | `0.9399` | **`65.74%`** | `0.9617` | `21m 25s` | `39.1 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` (`const=0.5`, `+24` floats) | `57,061` (**`5.40×` fewer**) | **`67.16%`** | **`0.9342`** | **`65.70%`** | **`0.9515`** | `23m 46s` | `42.7 ms/batch` |

- **Fast early convergence:** With `5.4×` fewer parameters, `Haar-Bias ViT` led `Baseline ViT` by **`+4.5%` Val Acc at Epoch 1** (`47.66%` vs. `43.18%`) and **`+3.9%` at Epoch 3** (`58.76%` vs. `54.88%`) before the larger model's capacity took over at Epoch 5.
- **Pure edge-bias effect:** Over `Haar-Looped ViT`, adding 24 scalar gates improved Best Val Acc (`+0.54%`), Val Loss (`0.9342` vs. `0.9399`), and Test Loss (`0.9515` vs. `0.9617`), while Test Acc was tied (`65.70%` vs. `65.74%`) under simple `contrast` mode.
- **RGB head specialization:** Starting identically at `0.5`, **Head 3** surged to **`+1.72`** at Loop 1 and decayed to **`+0.96`** at Loop 6 (edge-grouping), **Head 1** stayed positive (`+0.59 → +0.96 → +0.84`), and **Heads 0 & 2** went negative (`−0.33`, `−0.26`) in early/mid loops to bridge object/background boundaries.

![CIFAR-10 Haar-Bias Alpha Trajectory](docs/cifar10_alpha_const05.jpg)

### CIFAR-100 (CPU, 10 Epochs, 3-Way Split, `8×8 = 64` Iso-Token, `embed_dim=64`)

| Experiment | Variant | Bias Mode | Params | Best Val Acc | Val Loss | **Test Acc** | **Test Loss** | Train Time | Infer (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline ViT** | `baseline` | — | `313,764` (`1.00×`) | `41.20%` | `2.2631` | **`40.59%`** | `2.2634` | `20m 37s` | `33.1 ms/batch` |
| **Haar-Looped ViT** | `haar_looped` | $\alpha \equiv 0$ | `65,767` (**`4.77×` fewer**) | `36.06%` | `2.4425` | **`35.76%`** | `2.4769` | `21m 19s` | `41.7 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` | `contrast` (`const=0.5`, `+24` floats) | `65,791` (**`4.77×` fewer**) | **`36.54%`** | **`2.4365`** | **`36.02%`** | **`2.4722`** | `25m 33s` | `70.0 ms/batch` |
| **Haar-Bias ViT** | `haar_bias` | `barrier + norm` (`const=0.5`, `+24` floats) | `65,791` (**`4.77×` fewer**) | `36.46%` | `2.4550` | **`35.90%`** | `2.4832` | `23m 57s` | `47.2 ms/batch` |

- **Both edge-bias modes beat `Haar-Looped` ($\alpha \equiv 0$):** `contrast` gained **`+0.48%` Val / `+0.26%` Test Acc** and achieved the lowest 65K Test Loss (`2.4722`); `barrier + norm` gained **`+0.40%` Val / `+0.14%` Test Acc** and hit the fastest Epoch-1 Val Acc (`16.20%` vs. `Baseline` `14.30%`).
- **Textbook monotonic `early > late` ramp from uniform `const = 0.5`:** On `contrast`, mean learned $\alpha_\ell$ separated cleanly across all 6 loops in exact order: `Loop 1 (+0.465) > Loop 2 (+0.404) > Loop 3 (+0.334) > Loop 4 (+0.147) > Loop 5 (−0.089) > Loop 6 (−0.308)` (Head 3 reached **`+2.011`** at Loop 1); `barrier + norm` independently learned the same positive-to-negative schedule (`+0.353 / +0.418 → −0.326`).
- **Capacity vs. efficiency:** On 100 fine-grained classes, the `4.77×` larger `Baseline ViT` (`313.8K` vs. `65.8K`) opens a `+4.6%` Test gap by Epoch 10 — confirming that weight-tying trades peak capacity for parameter efficiency, while `+24` edge-bias floats consistently lift the parameter-matched looped core.

| `contrast` (`const = 0.5`) | `barrier + normalize` (`const = 0.5`) |
| :---: | :---: |
| ![CIFAR-100 Alpha Contrast](docs/cifar100_alpha_contrast.jpg) | ![CIFAR-100 Alpha Barrier](docs/cifar100_alpha_barrier.jpg) |

### STL-10 (`96×96` RGB, CPU, 15 Epochs, Matched-Patch Speedup Benchmark)

> *First matched-patch benchmark: `Baseline ViT` (`patch_size=6`) runs **`256` tokens**; 2-level Haar DWT (`96→48→24`, `patch_size=3`) runs **`64` tokens** (`4×` shorter sequence, `~16×` fewer attention FLOPs).*

| Experiment | Tokens | Params | Train Time | Infer (CPU) | Best Val Acc | **Test Acc** | **Test Loss** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline ViT** (`baseline`, `p=6`) | `256` (`1.0×`) | `324,042` (`1.00×`) | `20m 31s` (`1.00×`) | `207.8 ms` (`1.00×`) | `48.00%` | **`51.09%`** | `1.3242` |
| **Haar-Looped ViT** (`dwt=2`, `p=3`) | **`64` (`4×` ↓)** | **`57,997` (`5.59×` ↓)** | **`4m 23s` (`4.68×` faster)** | **`45.3 ms` (`4.59×` faster)** | **`51.20%`** | `50.88%` | `1.3230` |
| **Haar-Bias ViT** (`dwt=2`, `p=3`, `+24` floats) | **`64` (`4×` ↓)** | **`58,021` (`5.59×` ↓)** | **`5m 01s` (`4.09×` faster)** | **`52.1 ms` (`3.99×` faster)** | `49.40%` | `51.04%` | **`1.3213`** |

- **4×–4.7× real wall-clock speedup at matched accuracy:** 2-level Haar DWT cuts training from **`20m 31s` → `4m 23s`–`5m 01s`** and CPU inference from **`207.8 ms` → `45.3–52.1 ms`** using **`5.59×` fewer parameters** while **matching Baseline Test Acc (`51.04%` vs. `51.09%`)** and achieving the **lowest Test Loss (`1.3213`)** and higher Best Val Acc (`49.40%` / `51.20%` vs. `48.00%`).
- **2-level DWT changes what $\alpha_{\ell, h}$ learns:** Unlike 1-level DWT (where early > late decayed monotonically on MNIST, CIFAR-10, and CIFAR-100), after aggressive `16×` smoothing on `96×96` STL-10 images, late loops **climbed upward** from `0.5` (`Loop 2: +0.435 → Loop 6: +0.591`), re-injecting edge structure before final pooling.

![STL-10 2-Level Haar-Bias Alpha Trajectory](docs/stl10_alpha_dwt2.jpg)

## Environment Setup

Local Python environment selection is stored in `.env` (see [.env.example](.env.example)):

```dotenv
CONDA_ENV_PATH=C:\Users\Precision\anaconda3\envs\audio_signal_processing
PYTHON_EXE=C:\Users\Precision\anaconda3\envs\audio_signal_processing\python.exe
DATA_DIR=C:\Users\Precision\Onus\Data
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

Compact CIFAR-10 on CPU (`8×8 = 64` iso-token, `embed_dim=64`, `dropout=0.1`):

```powershell
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar10_cpu_baseline.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar10_cpu_haar_looped.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar10_cpu_haar_bias.yaml
```

Compact CIFAR-100 on CPU (`8×8 = 64` iso-token, `embed_dim=64`, `dropout=0.1`):

```powershell
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar100_cpu_baseline.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar100_cpu_haar_looped.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar100_cpu_haar_bias.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\cifar100_cpu_haar_bias_barrier.yaml
```

STL-10 (`96×96` RGB) matched-patch speedup benchmark on CPU (`Baseline` `256` tokens vs. 2-level Haar DWT `64` tokens):

```powershell
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\stl10_cpu_baseline.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\stl10_cpu_haar_looped_dwt2.yaml
.\scripts\run_with_env.ps1 scripts\run_experiment.py --config configs\stl10_cpu_haar_bias_dwt2.yaml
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
