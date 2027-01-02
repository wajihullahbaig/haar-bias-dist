from __future__ import annotations

import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import torch
from torch.utils.data import TensorDataset

from haar_bias_dit.config import _expand_env_str, load_config, resolve_device
from haar_bias_dit.data import _split_train_val
from haar_bias_dit.edge_bias import EdgeBiasBuilder
from haar_bias_dit.logging_utils import CsvLogger
from haar_bias_dit.plotting import (
    format_duration,
    save_alpha_jpeg,
    save_edge_bias_jpeg,
    save_haar_subbands_jpeg,
    save_metrics_jpeg,
    save_step_metrics_jpeg,
)
from haar_bias_dit.wavelet import HaarDWT2D

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.mark.parametrize(
    "filename",
    [
        "mnist_cpu_baseline.yaml",
        "mnist_cpu_haar_looped.yaml",
        "mnist_cpu_haar_bias.yaml",
        "mnist_cpu_haar_bias_alpha05.yaml",
        "mnist_cpu_haar_bias_alpha00.yaml",
        "cifar10_cpu_baseline.yaml",
        "cifar10_cpu_haar_looped.yaml",
        "cifar10_cpu_haar_bias.yaml",
        "cifar100_cpu_baseline.yaml",
        "cifar100_cpu_haar_looped.yaml",
        "cifar100_cpu_haar_bias.yaml",
        "cifar100_cpu_haar_bias_barrier.yaml",
        "cifar100_gpu_haar_bias.yaml",
        "stl10_cpu_baseline.yaml",
        "stl10_cpu_haar_looped_dwt2.yaml",
        "stl10_cpu_haar_bias_dwt2.yaml",
    ],
)
def test_load_yaml_configs(filename: str) -> None:
    cfg = load_config(CONFIG_DIR / filename)
    assert cfg.experiment.name
    assert cfg.model.variant in {"baseline", "haar_looped", "haar_bias"}
    assert cfg.data.val_fraction == 0.1
    assert cfg.train.plot_every_n_steps > 0


def test_resolve_device_cpu() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_expand_env_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", r"C:\Shared\Data")
    assert _expand_env_str("${DATA_DIR:-data}") == r"C:\Shared\Data"
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert _expand_env_str("${DATA_DIR:-data}") == "data"
    with pytest.raises(ValueError, match="DATA_DIR"):
        _expand_env_str("${DATA_DIR}")


def test_csv_logger_and_jpeg_plots(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    logger = CsvLogger(csv_path, ["epoch", "loss"])
    logger.log_row({"epoch": 1, "loss": 0.5})
    logger.log_row({"epoch": 2, "loss": 0.3})
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2

    history = [
        {
            "epoch": 1.0,
            "train_loss": 0.5,
            "val_loss": 0.4,
            "train_acc": 80.0,
            "val_acc": 85.0,
            "epoch_sec": 1.2,
            "total_train_sec": 125.4,
            "infer_ms": 2.5,
            "lr": 0.001,
            "peak_vram_mb": 0.0,
        }
    ]
    metrics_jpg = tmp_path / "metrics.jpg"
    save_metrics_jpeg(history, metrics_jpg, "Test Metrics")
    assert metrics_jpg.read_bytes()[:2] == b"\xff\xd8"

    step_jpg = tmp_path / "step_metrics.jpg"
    save_step_metrics_jpeg(
        [{"global_step": 100.0, "train_loss": 0.9, "train_acc": 55.0, "elapsed_sec": 42.3}],
        step_jpg,
        "Test Steps",
    )
    assert step_jpg.read_bytes()[:2] == b"\xff\xd8"

    alpha_jpg = tmp_path / "alpha.jpg"
    save_alpha_jpeg([(1, [[1.0, 0.9], [0.5, 0.4]])], alpha_jpg, "Test Alpha")
    assert alpha_jpg.read_bytes()[:2] == b"\xff\xd8"

    img = torch.randn(1, 1, 28, 28)
    ll, lh, hl, hh = HaarDWT2D()(img)
    edge_map, bias = EdgeBiasBuilder()(lh, hl, hh, 7, 7)
    bias_jpg = tmp_path / "bias.jpg"
    save_edge_bias_jpeg(img, edge_map, bias, 7, 7, bias_jpg)
    assert bias_jpg.read_bytes()[:2] == b"\xff\xd8"
    subbands_jpg = tmp_path / "subbands.jpg"
    save_haar_subbands_jpeg(img, ll, lh, hl, hh, edge_map, subbands_jpg)
    assert subbands_jpg.read_bytes()[:2] == b"\xff\xd8"


def test_split_train_val_disjoint_and_transforms() -> None:
    x = torch.arange(100, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(100, dtype=torch.long)
    train_full = TensorDataset(x, y)
    val_full = TensorDataset(-x, y)

    tr_a, va_a = _split_train_val(train_full, val_full, val_fraction=0.1, seed=7)
    tr_b, va_b = _split_train_val(train_full, val_full, val_fraction=0.1, seed=7)

    assert len(tr_a) == 90 and len(va_a) == 10
    assert set(tr_a.indices).isdisjoint(set(va_a.indices))
    assert tr_a.indices == tr_b.indices and va_a.indices == va_b.indices
    assert tr_a.dataset is train_full and va_a.dataset is val_full


def test_format_duration() -> None:
    assert format_duration(42.3) == "42.3s"
    assert format_duration(125.4) == "2m 05.4s"
    assert format_duration(3723.0) == "1h 02m 03s"


def test_architecture_svg_valid_xml() -> None:
    svg_path = Path(__file__).resolve().parent.parent / "docs" / "architecture.svg"
    root = ET.parse(svg_path).getroot()
    assert root.tag.endswith("svg")
    assert "viewBox" in root.attrib
