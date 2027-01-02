# System Design

## Architecture Overview

`haar-bias-dit` compares **Baseline ViT** (`variant: baseline`), **Haar-Looped ViT** (`variant: haar_looped`, 2D Haar DWT frequency split + weight-tied looping), and **Haar-Bias ViT** (`variant: haar_bias`, adding classical edge-affinity attention bias with progressive per-loop, per-head scalar gates $\alpha_{\ell, h}$).

![Haar-Bias-DiT Architecture](docs/architecture.svg)

## Module Boundaries

| Module | Responsibility |
| --- | --- |
| `src/haar_bias_dit/wavelet.py` | Non-trainable orthonormal `HaarDWT2D` and `HaarIDWT2D` via grouped `conv2d` / `conv_transpose2d`. |
| `src/haar_bias_dit/edge_bias.py` | Computes edge strength $E$ and pairwise bias $\mathcal{B}$ (Option A `contrast`, Option B `barrier`), pooling (`avg`/`max`), optional per-sample normalization, and clamping. |
| `src/haar_bias_dit/config.py` | Typed YAML dataclasses (`RunConfig`), validation, and `resolve_device`. |
| `src/haar_bias_dit/blocks.py` | `PatchEmbed`, Pre-Norm `TransformerBlock` (SDPA with dtype-safe `attn_mask`), `LoopedTransformerCore`, `DepthwiseSeparableBlock`, and `HighFreqBranch`. |
| `src/haar_bias_dit/models.py` | `BaselineViT` (Baseline ViT), `HaarLoopedViT` (Haar-Looped ViT & Haar-Bias ViT), and `build_model`. |
| `src/haar_bias_dit/data.py` | Dataset registry (`mnist`, `cifar10`, `cifar100`, `stl10`) and DataLoader construction with optional subset limits. |
| `src/haar_bias_dit/logging_utils.py` | File + console `logging` setup and flushing `CsvLogger`. |
| `src/haar_bias_dit/profiling.py` | Parameter counting and eval-mode latency / peak VRAM benchmarking (`torch.cuda.synchronize` on CUDA). |
| `src/haar_bias_dit/plotting.py` | Headless Matplotlib (`Agg`) JPEG exporters for metrics, $\alpha_{\ell, h}$ trajectories, and edge-bias visualizations. |
| `src/haar_bias_dit/train.py` | Seed control, AMP-capable epoch training, evaluation, periodic snapshot/CSV emission, and experiment orchestration. |
| `scripts/run_experiment.py` | Thin CLI entrypoint loading `.env` and running a YAML config. |
| `scripts/visualize_bias.py` | Thin CLI sanity-check script rendering $E$ and one bias row $\mathcal{B}_{i,:}$. |
| `scripts/run_with_env.ps1` | PowerShell wrapper selecting `PYTHON_EXE` from `.env` and configuring `PYTHONPATH=src`. |

## Key Design Decisions

- **Dtype-safe attention bias**: `F.scaled_dot_product_attention` casts `attn_bias` to `q.dtype` before adding it to attention logits so CUDA AMP (`fp16`/`bf16`) runs without dtype mismatches.
- **Iso-token MNIST comparison**: Baseline uses `patch_size=4` on `28x28`; Haar variants use `patch_size=2` on `14x14` $X_{LL}$. All three yield `7x7 = 49` tokens.
- **Single-source experiment control**: Every run parameter (device, dataset, architecture, bias mode, periodic output cadence) lives in YAML configs, enabling identical code paths across CPU MNIST and GPU CIFAR-100.
