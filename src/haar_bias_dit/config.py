from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re

from dotenv import load_dotenv
import torch
import yaml

VALID_VARIANTS = {"baseline", "haar_looped", "haar_bias"}
VALID_ALPHA_INITS = {"decay", "const"}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_str(value: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        var, default = match.group(1), match.group(2)
        env_val = os.getenv(var)
        if env_val:
            return env_val
        if default is not None:
            return default
        raise ValueError(f"Environment variable '{var}' is not set and has no default")

    return _ENV_PATTERN.sub(_replace, value)


@dataclass
class ExperimentConfig:
    name: str
    output_dir: str = "outputs"
    seed: int = 42
    device: str = "auto"


@dataclass
class DataConfig:
    dataset: str = "mnist"
    data_dir: str = "data"
    image_size: int = 28
    in_channels: int = 1
    num_classes: int = 10
    batch_size: int = 64
    num_workers: int = 0
    val_fraction: float = 0.1
    train_subset: int | None = None
    val_subset: int | None = None
    test_subset: int | None = None


@dataclass
class BiasConfig:
    mode: str = "contrast"
    pool: str = "avg"
    gamma: float = 1.0
    clamp_min: float = -5.0
    clamp_max: float = 0.0
    normalize: bool = False
    alpha_init: str = "decay"
    alpha_start: float = 1.0
    alpha_end: float = 0.1
    alpha_const: float = 0.5


@dataclass
class ModelConfig:
    variant: str = "haar_bias"
    patch_size: int = 2
    embed_dim: int = 64
    num_heads: int = 4
    num_loops: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    high_freq_dim: int = 32
    dwt_levels: int = 1
    input_injection_beta: float = 0.0
    bias: BiasConfig = field(default_factory=BiasConfig)


@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    use_amp: bool = False
    log_every_n_steps: int = 100
    plot_every_n_steps: int = 300
    output_every_n_epochs: int = 1
    save_checkpoints: bool = False
    bench_warmup: int = 5
    bench_iters: int = 20


@dataclass
class RunConfig:
    experiment: ExperimentConfig
    data: DataConfig
    model: ModelConfig
    train: TrainConfig


def load_config(path: str | Path) -> RunConfig:
    load_dotenv()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file '{path}' must contain a YAML mapping")
    for section in ("experiment", "data", "model", "train"):
        if section not in raw or not isinstance(raw[section], dict):
            raise ValueError(f"Config file '{path}' is missing required section '{section}'")
    data_cfg = DataConfig(**raw["data"])
    data_cfg.data_dir = _expand_env_str(data_cfg.data_dir)
    if not (0.0 < data_cfg.val_fraction < 1.0):
        raise ValueError(f"data.val_fraction must be in (0, 1), got {data_cfg.val_fraction}")
    model_raw = dict(raw["model"])
    bias_cfg = BiasConfig(**model_raw.pop("bias", {}))
    model_cfg = ModelConfig(**model_raw, bias=bias_cfg)
    if model_cfg.dwt_levels not in {1, 2}:
        raise ValueError(f"model.dwt_levels must be 1 or 2, got {model_cfg.dwt_levels}")
    if model_cfg.variant not in VALID_VARIANTS:
        raise ValueError(
            f"Unsupported model variant '{model_cfg.variant}', expected one of {VALID_VARIANTS}"
        )
    if model_cfg.bias.alpha_init not in VALID_ALPHA_INITS:
        raise ValueError(
            f"Unsupported alpha_init '{model_cfg.bias.alpha_init}', "
            f"expected one of {VALID_ALPHA_INITS}"
        )
    return RunConfig(
        experiment=ExperimentConfig(**raw["experiment"]),
        data=data_cfg,
        model=model_cfg,
        train=TrainConfig(**raw["train"]),
    )


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{device_spec}', but CUDA is unavailable")
    return device
