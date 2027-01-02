from __future__ import annotations

import pytest
import torch

from haar_bias_dit.config import BiasConfig, DataConfig, ModelConfig
from haar_bias_dit.models import build_model


@pytest.mark.parametrize("variant", ["baseline", "haar_looped", "haar_bias"])
def test_mnist_variants_forward_backward(variant: str) -> None:
    data_cfg = DataConfig(dataset="mnist", image_size=28, in_channels=1, num_classes=10)
    patch = 4 if variant == "baseline" else 2
    model_cfg = ModelConfig(
        variant=variant,
        patch_size=patch,
        embed_dim=32,
        num_heads=4,
        num_loops=4,
        high_freq_dim=16,
        bias=BiasConfig(mode="contrast", alpha_init="decay", alpha_start=1.0, alpha_end=0.1),
    )
    model = build_model(model_cfg, data_cfg)
    x = torch.randn(4, 1, 28, 28)
    y = torch.randint(0, 10, (4,))
    logits = model(x)
    assert logits.shape == (4, 10)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()

    if variant == "haar_bias":
        alpha_mat = model.alpha_matrix()
        assert alpha_mat is not None
        assert len(alpha_mat) == 4 and len(alpha_mat[0]) == 4
        assert model.core.alpha.grad is not None
        assert torch.isfinite(model.core.alpha.grad).all()
    else:
        assert model.alpha_matrix() is None


def test_cifar_haar_bias_forward() -> None:
    data_cfg = DataConfig(dataset="cifar100", image_size=32, in_channels=3, num_classes=100)
    model_cfg = ModelConfig(
        variant="haar_bias",
        patch_size=2,
        embed_dim=32,
        num_heads=4,
        num_loops=3,
        high_freq_dim=16,
        bias=BiasConfig(mode="barrier", pool="max"),
    )
    model = build_model(model_cfg, data_cfg)
    logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 100)


@pytest.mark.parametrize("variant", ["haar_looped", "haar_bias"])
def test_stl10_dwt2_forward_backward(variant: str) -> None:
    data_cfg = DataConfig(dataset="stl10", image_size=96, in_channels=3, num_classes=10)
    model_cfg = ModelConfig(
        variant=variant,
        dwt_levels=2,
        patch_size=3,
        embed_dim=32,
        num_heads=4,
        num_loops=3,
        high_freq_dim=16,
    )
    model = build_model(model_cfg, data_cfg)
    logits = model(torch.randn(2, 3, 96, 96))
    assert logits.shape == (2, 10)
    loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 10, (2,)))
    loss.backward()
    if variant == "haar_bias":
        assert model.core.alpha.grad is not None
        assert torch.isfinite(model.core.alpha.grad).all()
    else:
        assert model.alpha_matrix() is None
