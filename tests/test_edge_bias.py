from __future__ import annotations

import pytest
import torch

from haar_bias_dit.edge_bias import EdgeBiasBuilder


@pytest.mark.parametrize("mode", ["contrast", "barrier"])
@pytest.mark.parametrize("pool", ["avg", "max"])
def test_edge_bias_shape_bounds_and_diagonal(mode: str, pool: str) -> None:
    torch.manual_seed(1)
    lh = torch.randn(2, 3, 16, 16)
    hl = torch.randn(2, 3, 16, 16)
    hh = torch.randn(2, 3, 16, 16)
    builder = EdgeBiasBuilder(mode=mode, pool=pool, gamma=1.0, clamp_min=-5.0, clamp_max=0.0)

    edge_map, bias = builder(lh, hl, hh, grid_h=8, grid_w=8)
    assert edge_map.shape == (2, 1, 16, 16)
    assert bias.shape == (2, 1, 64, 64)
    assert bias.min().item() >= -5.0
    assert bias.max().item() <= 0.0
    diag = torch.diagonal(bias, dim1=-2, dim2=-1)
    assert diag.abs().max().item() < 1e-6


def test_edge_bias_normalization() -> None:
    lh = torch.randn(2, 1, 14, 14) * 10.0
    hl = torch.randn(2, 1, 14, 14) * 10.0
    hh = torch.randn(2, 1, 14, 14) * 10.0
    builder = EdgeBiasBuilder(mode="contrast", normalize=True, clamp_min=-5.0, clamp_max=0.0)

    _, bias = builder(lh, hl, hh, grid_h=7, grid_w=7)
    assert bias.min().item() >= -5.0 - 1e-5
    assert bias.max().item() <= 0.0
