# Data Contract

## Inputs

- **Configuration (`.env`)**: Defines `CONDA_ENV_PATH`, `PYTHON_EXE`, and `DATA_DIR` (expanded in YAML via `${DATA_DIR:-data}`).
- **Experiment YAML (`configs/*.yaml`)**: Required top-level sections:
  - `experiment`: `name`, `output_dir`, `seed`, `device` (`auto | cpu | cuda | cuda:<idx>`).
  - `data`: `dataset` (`mnist | cifar10 | cifar100 | stl10`), `data_dir` (supports `${DATA_DIR:-data}` env expansion), `image_size`, `in_channels`, `num_classes`, `batch_size`, `num_workers`, `val_fraction` (default `0.1`, must be in `(0, 1)`), optional `train_subset`, `val_subset`, `test_subset`.
  - `model`: `variant` (`baseline | haar_looped | haar_bias`), `dwt_levels` (`1 | 2`, default `1`), `patch_size`, `embed_dim`, `num_heads`, `num_loops`, `mlp_ratio`, `dropout`, `high_freq_dim`, `input_injection_beta`, `bias` (`mode`, `pool`, `gamma`, `clamp_min`, `clamp_max`, `normalize`, `alpha_init`, `alpha_start`, `alpha_end`, `alpha_const`).
  - `train`: `epochs`, `lr`, `weight_decay`, `grad_clip`, `use_amp`, `log_every_n_steps`, `plot_every_n_steps`, `output_every_n_epochs`, `save_checkpoints`, `bench_warmup`, `bench_iters`.
- **Image Tensors**: `(B, C, H, W)` float tensors normalized with standard dataset mean/std. `H` and `W` must be divisible by `2 ** dwt_levels` for `HaarDWT2D`, and `image_size` (or `image_size // (2 ** dwt_levels)` after DWT) must be divisible by `patch_size`.

## Internal Tensor Shapes

- `HaarDWT2D`: `(B, C, H, W)` → four sub-bands `(ll, lh, hl, hh)` each `(B, C, H/2, W/2)`.
- `EdgeBiasBuilder`: `(lh, hl, hh)` → `edge_map` `(B, 1, H/2, W/2)` and `bias` `(B, 1, N, N)` where `N = grid_h * grid_w`, clamped to `[clamp_min, clamp_max]`.
- `LoopedTransformerCore.alpha`: `(K, num_heads, 1, 1)` learnable parameter (only when `variant == "haar_bias"`).
- `HaarLoopedViT` head input: `[mean(Z^(K)), mean(H_feat)]` of shape `(B, embed_dim + high_freq_dim)`.

## 3-Way Data Split

- **Train**: `(1 - val_fraction)` deterministic subset of official `train=True` (with training transforms).
- **Val**: `val_fraction` deterministic disjoint subset of official `train=True` using a separate dataset instance with clean eval transforms (no augmentation leakage).
- **Test**: official `train=False`, untouched during training and evaluated **once** at the end using the best-validation weights (`best_state`).

## Outputs

Per run under `<output_dir>/<experiment.name>/`:

- `train.log`: structured text log (`asctime | level | logger | message`).
- `step_metrics.csv`: columns `global_step,epoch,step,train_loss,train_acc,lr,elapsed_sec` (written every `log_every_n_steps`).
- `step_metrics.jpg`: atomically updated 1×2 live JPEG with elapsed time in the header, refreshed every `plot_every_n_steps` and at epoch end (`0` disables mid-epoch refresh).
- `metrics.csv`: columns `epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_sec,total_train_sec,infer_ms,peak_vram_mb`.
- `alpha_trajectory.csv`: columns `epoch,loop,head,alpha` (rows emitted for `haar_bias`).
- `summary.csv`: single-row latest snapshot with `experiment,variant,dataset,device,params,epochs,best_val_acc,final_val_loss,final_val_acc,test_loss,test_acc,total_train_sec,infer_ms,peak_vram_mb`.
- `metrics_overview.jpg` & `snapshots/epoch_XXX_metrics.jpg`: 2×2 JPEG charts showing total training time in the title and time panel.
- `alpha_trajectory.jpg` & `snapshots/epoch_XXX_alpha.jpg`: 1×2 JPEG charts (`haar_bias` only).
- `checkpoints/epoch_XXX.pt` & `checkpoints/best_model.pt`: `state_dict` files when `save_checkpoints: true`.

Global ledger at `<output_dir>/experiments_summary.csv` appends one row per finished run using the same columns as `summary.csv`.
